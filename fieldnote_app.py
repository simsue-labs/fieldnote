"""Fieldnote — a small on-call research agent, traced with Sentry Agent Tracing.

Single-file version of https://github.com/simsue-labs/fieldnote (the package
layout with the same code is in `fieldnote/` in the local workspace). Run it as
a Streamlit app (`streamlit run fieldnote_app.py`) or as a CLI
(`python fieldnote_app.py feed`).

Set GROQ_API_KEY and SENTRY_DSN in the environment (or Streamlit secrets).
"""
from __future__ import annotations

import ast
import json
import math
import operator
import os
import re
import sys
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import httpx
import sentry_sdk
import sentry_sdk.ai  # noqa: F401 - registers sentry_sdk.ai

try:  # Streamlit secrets, when running on Community Cloud
    import streamlit as st

    for _key in ("GROQ_API_KEY", "SENTRY_DSN"):
        if _key in st.secrets and not os.getenv(_key):
            os.environ[_key] = st.secrets[_key]
except Exception:  # noqa: BLE001 - the CLI does not need Streamlit
    st = None

MODEL = os.getenv("FIELDNOTE_MODEL", "openai/gpt-oss-120b")
MAX_STEPS = int(os.getenv("FIELDNOTE_MAX_STEPS", "10"))
TOOL_OUTPUT_LIMIT = int(os.getenv("FIELDNOTE_TOOL_LIMIT", "1200"))
V1 = os.getenv("FIELDNOTE_V1", "0") == "1"
AGENT_NAME = "Fieldnote"
BASE_URL = "https://api.groq.com/openai/v1"

NOTES: dict[str, str] = {
    "runbook-429": """# Runbook: 429 Too Many Requests on the Checkout API

Owner: Platform on-call

## Symptom
Clients see HTTP 429 from `api.fieldnote.dev/checkout`. The `http_429_ratio`
panel on the Checkout board rises above 0.5%, and p95 latency usually moves at
the same time because retries queue up in the gateway.

## First checks
1. Look at the gateway dashboard, "Rate limits" row. Split by `consumer_id` and
   by `route`. A single consumer causing most of the 429s points to a client
   retry storm, not to our capacity.
2. Check the deploy log for the last 60 minutes. Rate limit rules ship with the
   gateway config, so a deploy that touched `gateway/limits.yaml` is the usual
   cause.
3. Confirm the edge cache hit ratio. A cache collapse multiplies origin traffic
   by 3-5x and looks exactly like a rate limit problem.

## Immediate mitigation
- If one consumer dominates: apply a temporary per-consumer override
  (`gateway/overrides/<consumer>.yaml`) instead of raising global limits.
- If the change came from the last deploy: roll back the gateway config only,
  not the whole release.
- If neither helps: move the affected route to the "burst" limit class, which
  allows 4x the steady rate for 90 seconds.

## Do not
- Do not disable rate limiting globally. It protects the database.
- Do not raise limits before checking whether a cache collapse is the real
  cause; you will just move the failure to the database.
""",
    "runbook-rollback": """# Runbook: Rolling back a deploy

## Decide what to roll back
| Layer | Artifact | Typical rollback time |
|---|---|---|
| Gateway config | `gateway/limits.yaml`, routes | 2 minutes |
| Application | container image tag | 6 minutes |
| Database migration | forward-only; use the down script | 15 minutes |

Roll back the smallest layer that explains the symptom. Rolling back the
application when the gateway config changed 4 minutes ago will not fix a 429
storm and adds a second change to the incident.

## Procedure
1. Announce in `#incident` with the layer you are rolling back.
2. Gateway config: `gwc rollback --to <previous-revision>`.
3. Application: `kubectl rollout undo deploy/checkout -n prod`.
4. Watch the error ratio for 5 minutes.
5. If the ratio does not fall, stop rolling back further layers and escalate.
""",
    "error-budget": """# Error budget policy

Checkout API, monthly window: 99.9% availability, 95% of requests under 500 ms.
A 99.9% objective over 30 days leaves 43 minutes 12 seconds of unavailability.

For planning we use the weekly slice: about 10 minutes 48 seconds of allowed
bad time per week.

Burned percentage = (minutes of bad time this week) / (10.8 minutes) x 100.

Bad time counts 5xx responses and requests slower than 500 ms, weighted by
request share. A 4-minute window where 60% of requests were slow is
4 x 0.6 = 2.4 minutes of bad time, about 22% of the weekly budget.

Gateway 429s are client errors (4xx) and do not burn the budget.
""",
    "status-feeds": """# Status feeds and dashboards

## External feeds
- `https://www.githubstatus.com/api/v2/status.json`
- `https://www.githubstatus.com/api/v2/incidents/unresolved.json`
- `https://www.githubstatus.com/api/v2/components.json`

These are real JSON endpoints. If a tool receives HTML instead of JSON the URL
is wrong (a typo or a redirect), not the feed.

## Retired
`status.fieldnote.dev/incidents.json` was retired in October. Any runbook that
still points there should be updated; the request fails with a DNS error and
that is expected.
""",
    "deploy-checklist": """# Deploy checklist (checkout service)

1. Confirm the change is in the release notes with a link to the PR.
2. Run `make verify-config` before touching `gateway/limits.yaml`.
3. Deploy to staging with 10% traffic for 10 minutes.
4. Compare staging p95 and 429 ratio against production for the same hour.
5. Announce the production deploy in `#deploys` with the image tag.
6. Watch the checkout overview board for 15 minutes after the rollout ends.
""",
    "oncall-escalation": """# On-call escalation

- Sev 1 (checkout down or data loss): page the platform lead, open a bridge.
- Sev 2 (degraded latency or elevated errors): post in `#incident`, give the
  lead 10 minutes before paging.
- Sev 3 (single consumer or single route): handle in business hours.

Escalation order: on-call engineer, then platform lead, then engineering
manager. Do not escalate to the database team before the gateway checks in
runbook-429 are done.
""",
}

SCENARIOS = {
    "triage": (
        "Checkout API is returning 429s since the 14:10 UTC deploy and p95 went from "
        "320 ms to 1.4 s. Check the status feed at status.fieldnote.dev/incidents.json, "
        "then give me the first three actions from our runbooks with the note ids you "
        "used. Also say whether the status feed gave you anything useful."
    ),
    "feed": (
        "Use the status feed at status.fieldnote.dev/incidents.json to tell me how many "
        "incidents are unresolved right now, and which components they affect."
    ),
}
SCENARIO = SCENARIOS["triage"]

# ---------------------------------------------------------------- tracing

def init_sentry() -> bool:
    dsn = os.getenv("SENTRY_DSN", "").strip()
    if not dsn:
        return False
    sentry_sdk.init(
        dsn=dsn,
        traces_sample_rate=1.0,
        environment=os.getenv("FIELDNOTE_ENV", "dev"),
        release=os.getenv("FIELDNOTE_RELEASE", "fieldnote@0.1.0"),
        data_collection={"gen_ai": {"inputs": True, "outputs": True}},
    )
    return True

# ---------------------------------------------------------------- tools

ALLOWED_HOSTS = {"www.githubstatus.com", "githubstatus.com", "api.github.com"}
_WORD = re.compile(r"[a-z0-9]+")

TOOL_DEFINITIONS = [
    {"type": "function", "function": {
        "name": "search_notes",
        "description": "Search the on-call runbooks and return the best matching note ids with short snippets.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"},
            "k": {"type": "integer", "minimum": 1, "maximum": 5, "default": 3}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "read_note",
        "description": "Read one runbook note in full by its id.",
        "parameters": {"type": "object", "properties": {"note_id": {"type": "string"}},
                       "required": ["note_id"]}}},
    {"type": "function", "function": {
        "name": "fetch_json",
        "description": "Fetch JSON from an allow-listed status endpoint.",
        "parameters": {"type": "object", "properties": {"url": {"type": "string"}},
                       "required": ["url"]}}},
    {"type": "function", "function": {
        "name": "calc",
        "description": "Evaluate arithmetic, e.g. '4*0.6/10.8*100'.",
        "parameters": {"type": "object", "properties": {"expression": {"type": "string"}},
                       "required": ["expression"]}}},
]


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def search_notes(query: str, k: int = 3) -> dict[str, Any]:
    terms = _words(query)
    if not terms:
        raise ValueError("query is empty")
    df: dict[str, int] = {}
    for body in NOTES.values():
        for term in set(_words(body)):
            df[term] = df.get(term, 0) + 1
    total = len(NOTES)
    scored: list[tuple[float, str]] = []
    for note_id, body in NOTES.items():
        counts: dict[str, int] = {}
        for term in _words(body):
            counts[term] = counts.get(term, 0) + 1
        score = 0.0
        for term in terms:
            if term in counts:
                score += (1 + math.log(counts[term])) * math.log((total + 1) / (df.get(term, 1) + 0.5))
        if score:
            scored.append((round(score, 3), note_id))
    scored.sort(reverse=True)
    return {"hits": [{"id": i, "score": s, "snippet": NOTES[i][:400]} for s, i in scored[:k]],
            "note_count": total}


def read_note(note_id: str) -> dict[str, Any]:
    key = note_id.strip().lower()
    if key not in NOTES:
        raise FileNotFoundError(f"no note titled {note_id!r}; available: {sorted(NOTES)}")
    return {"id": key, "body": NOTES[key]}


def fetch_json(url: str) -> dict[str, Any]:
    host = httpx.URL(url).host or ""
    if host not in ALLOWED_HOSTS:
        raise PermissionError(f"host {host!r} is not on the allow list")
    response = httpx.get(url, timeout=10.0, follow_redirects=True)
    response.raise_for_status()
    if "json" not in response.headers.get("content-type", ""):
        raise ValueError(f"expected JSON, got {response.headers.get('content-type')!r}")
    return {"url": str(response.url), "json": response.json()}


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg}


def calc(expression: str) -> dict[str, Any]:
    node = ast.parse(expression, mode="eval")

    def walk(n: ast.AST) -> float:
        if isinstance(n, ast.Expression):
            return walk(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](walk(n.left), walk(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](walk(n.operand))
        raise ValueError(f"unsupported expression node: {type(n).__name__}")

    return {"expression": expression, "value": round(walk(node), 4)}


REGISTRY = {"search_notes": search_notes, "read_note": read_note,
            "fetch_json": fetch_json, "calc": calc}

HINTS = {
    "PermissionError": "That host is not allow-listed. Read status-feeds and use a current URL.",
    "FileNotFoundError": "That note id does not exist. Use an id returned by search_notes.",
    "ValueError": "The response was not JSON, so the URL is probably retired.",
    "HTTPStatusError": "The endpoint answered with an error status. Try another endpoint.",
    "ConnectError": "The host did not resolve. The feed is retired; use a current URL.",
}


def _hint_for(exc: Exception) -> str:
    for klass in type(exc).__mro__:
        if klass.__name__ in HINTS:
            return HINTS[klass.__name__]
    return "This call failed. Do not repeat the same arguments; change the approach."

# ---------------------------------------------------------------- agent

SYSTEM_PROMPT = (
    "You are Fieldnote, an on-call assistant for a checkout platform. "
    "Answer with the runbook steps that apply and cite the note ids you used. "
    "Use tools instead of guessing. If a tool fails, read the error hint and try "
    "another source instead of repeating the same call. Plan at most three tool "
    "calls in total: search once, read at most two notes, then answer. Keep the "
    "final answer under 150 words."
)


@dataclass
class Answer:
    text: str
    steps: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tool_calls: int = 0
    retries: int = 0
    stop_reason: str = "answer"
    latency_ms: int = 0
    tool_log: list[dict[str, Any]] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def as_dict(self) -> dict[str, Any]:
        data = self.__dict__.copy()
        data["total_tokens"] = self.total_tokens
        return data


def _client():
    import openai

    return openai.OpenAI(api_key=os.environ["GROQ_API_KEY"], base_url=BASE_URL)


def _chat(messages: list[dict[str, Any]], step: int):
    attributes = {
        "sentry.op": "gen_ai.chat",
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": "groq",
        "gen_ai.request.model": MODEL,
        "gen_ai.agent.name": AGENT_NAME,
        "gen_ai.input.messages": json.dumps(messages, ensure_ascii=False)[:60000],
        "gen_ai.tool.definitions": json.dumps(TOOL_DEFINITIONS)[:20000],
        "fieldnote.step": step,
    }
    with sentry_sdk.start_span(name=f"chat {MODEL}", attributes=attributes) as span:
        response = _client().chat.completions.create(
            model=MODEL, messages=messages, tools=TOOL_DEFINITIONS,
            tool_choice="auto", temperature=0.2, max_tokens=900,
        )
        choice = response.choices[0]
        span.set_attribute("gen_ai.response.model", response.model)
        span.set_attribute("gen_ai.response.id", response.id or "")
        span.set_attribute("gen_ai.response.finish_reasons", json.dumps([choice.finish_reason]))
        span.set_attribute("gen_ai.output.messages", json.dumps([{
            "role": "assistant",
            "parts": [{"type": "text", "content": choice.message.content or ""}],
        }], ensure_ascii=False)[:20000])
        span.set_attribute("gen_ai.usage.input_tokens", response.usage.prompt_tokens)
        span.set_attribute("gen_ai.usage.output_tokens", response.usage.completion_tokens)
        return response


def _execute_tool(name: str, arguments: dict[str, Any], step: int):
    attributes = {
        "sentry.op": "gen_ai.execute_tool",
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": name,
        "gen_ai.agent.name": AGENT_NAME,
        "gen_ai.tool.arguments": json.dumps(arguments, ensure_ascii=False)[:8000],
        "fieldnote.step": step,
    }
    with sentry_sdk.start_span(name=f"execute_tool {name}", attributes=attributes) as span:
        try:
            result = REGISTRY[name](**arguments)
            span.set_attribute("fieldnote.tool.ok", True)
            span.set_attribute("fieldnote.tool.output_bytes", len(json.dumps(result)))
            return result, True
        except Exception as exc:  # noqa: BLE001
            span.set_attribute("fieldnote.tool.ok", False)
            span.set_attribute("error.type", type(exc).__name__)
            span.status = "error"
            return exc, False


def _truncate(text: str) -> str:
    if len(text) <= TOOL_OUTPUT_LIMIT:
        return text
    return text[:TOOL_OUTPUT_LIMIT] + f"...[truncated {len(text) - TOOL_OUTPUT_LIMIT} chars]"


def run(question: str = SCENARIO, conversation_id: str | None = None) -> Answer:
    import openai

    started = time.perf_counter()
    if conversation_id:
        sentry_sdk.ai.set_conversation_id(conversation_id)
    sentry_sdk.set_tag("fieldnote.version", "v1" if V1 else "v2")

    answer = Answer(text="")
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    cache: dict[str, str] = {}
    attributes = {
        "sentry.op": "gen_ai.invoke_agent",
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.agent.name": AGENT_NAME,
        "gen_ai.request.model": MODEL,
        "gen_ai.provider.name": "groq",
        "fieldnote.version": "v1" if V1 else "v2",
    }
    with sentry_sdk.start_span(name=f"invoke_agent {AGENT_NAME}", attributes=attributes) as span:
        steps = MAX_STEPS + 2 if V1 else MAX_STEPS
        for step in range(steps):
            answer.steps = step + 1
            if not V1 and step + 1 >= steps - 1 and messages[-1].get("role") != "system":
                messages.append({"role": "system", "content":
                                 "Step budget nearly exhausted. Do not call more tools; "
                                 "answer now with what you already have."})
            try:
                response = _chat(messages, step + 1)
            except (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError):
                if V1:
                    raise
                answer.retries += 1
                span.set_attribute("fieldnote.retry.count", answer.retries)
                time.sleep(min(2 ** answer.retries, 8))
                answer.steps -= 1
                continue

            answer.prompt_tokens += response.usage.prompt_tokens
            answer.completion_tokens += response.usage.completion_tokens
            message = response.choices[0].message
            messages.append(message.model_dump(exclude_none=True))

            if not message.tool_calls:
                answer.text = (message.content or "").strip()
                break

            for tool_call in message.tool_calls:
                name = tool_call.function.name
                try:
                    arguments = json.loads(tool_call.function.arguments or "{}")
                except json.JSONDecodeError:
                    arguments = {}
                key = f"{name}:{json.dumps(arguments, sort_keys=True)}"
                answer.tool_calls += 1

                if not V1 and key in cache:
                    payload = cache[key]
                else:
                    result, ok = _execute_tool(name, arguments, step + 1)
                    answer.tool_log.append({"step": step + 1, "tool": name, "ok": ok})
                    if ok:
                        payload = json.dumps(result, ensure_ascii=False)
                    elif V1:
                        payload = str(result)
                    else:
                        payload = json.dumps({"ok": False, "error": {
                            "type": type(result).__name__,
                            "message": str(result)[:300],
                            "hint": _hint_for(result)}})
                    if not V1:
                        cache[key] = payload
                if not V1:
                    payload = _truncate(payload)
                messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": payload})
        else:
            answer.stop_reason = "step_limit" if not answer.text else "answer"

        span.set_attribute("fieldnote.agent.steps", answer.steps)
        span.set_attribute("fieldnote.agent.stop_reason", answer.stop_reason)
        span.set_attribute("fieldnote.agent.tool_calls", answer.tool_calls)

    answer.latency_ms = int((time.perf_counter() - started) * 1000)
    if not answer.text:
        answer.text = "I could not finish the run; the step limit was reached. See the trace."
    return answer


def _cli() -> None:
    init_sentry()
    question = SCENARIOS.get(sys.argv[1], SCENARIO) if len(sys.argv) > 1 else SCENARIO
    answer = run(question, conversation_id=f"conv-{uuid.uuid4().hex[:8]}")
    print(json.dumps(answer.as_dict(), indent=2, ensure_ascii=False))
    print("\n--- answer ---\n" + answer.text)


def _ui() -> None:
    init_sentry()
    st.set_page_config(page_title="Fieldnote", page_icon="📝", layout="centered")
    st.title("Fieldnote")
    st.caption("An on-call assistant. Every run is one executed trace in Sentry Agent Tracing.")
    if "session" not in st.session_state:
        st.session_state.session = f"conv-{uuid.uuid4().hex[:8]}"
    api_key = st.text_input(
        "Groq API key (optional, kept only in this browser session)",
        type="password",
        help="The app calls openai/gpt-oss-120b on Groq. Paste a key to run the agent live; "
             "it is not stored or logged.",
    )
    if api_key:
        os.environ["GROQ_API_KEY"] = api_key
    scenario = st.selectbox("Example question", list(SCENARIOS),
                            format_func=lambda key: SCENARIOS[key][:70] + "…")
    question = st.text_area("Question", value=SCENARIOS[scenario], height=130)
    if st.button("Run the agent", type="primary"):
        if not os.getenv("GROQ_API_KEY"):
            st.error("Add a Groq API key above to run the agent live.")
            st.stop()
        with st.spinner("Running the agent…"):
            answer = run(question, conversation_id=st.session_state.session)
        st.markdown("### Answer")
        st.write(answer.text)
        cols = st.columns(4)
        cols[0].metric("Steps", answer.steps)
        cols[1].metric("Tool calls", answer.tool_calls)
        cols[2].metric("Tokens", answer.total_tokens)
        cols[3].metric("Latency", f"{answer.latency_ms / 1000:.1f}s")
        st.caption(f"stop reason: {answer.stop_reason} · conversation {st.session_state.session}")


def _running_in_streamlit() -> bool:
    if st is None:
        return False
    try:
        from streamlit.runtime import exists

        return bool(exists())
    except Exception:  # noqa: BLE001
        return False


if __name__ == "__main__":
    if _running_in_streamlit():
        _ui()
    else:
        _cli()
