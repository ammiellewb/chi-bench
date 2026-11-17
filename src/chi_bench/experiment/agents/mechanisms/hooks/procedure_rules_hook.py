"""Mechanism 6 — procedure rules checked before the agent stops.

Stop hook: when the agent tries to end the session, rebuild the target case's
state from the agent's own MCP read tools, run an external procedure-rule
evaluator over it, and block the stop while any rule reports a violation.

This file is a generic shell. The rules and the evaluator are NOT part of
chi-bench: they come from a private bundle the harness uploads at run time to
``<state_dir>/procedure/`` (``evaluate.py``, ``rules.json``, ``manifest.json``).
Without a bundle, or with a bundle whose manifest ``status`` is not
``reviewed``, the hook allows the stop and logs why.

Evaluator contract::

    python3 -I evaluate.py --state <state.json> --rules rules.json
    -> stdout {"violations": [{"rule_id", "explanation", "source_file", "source_quote"}]}, exit 0

The state is export-shaped (same table names as the verifier's
``exported_state.json``) but holds only what the agent can read:
``target_case_id``, ``target_case`` (id, status, authorization number),
``payer_triage_records``, ``payer_nurse_reviews``,
``payer_nurse_case_recommendations``, ``payer_md_reviews``,
``payer_md_case_decisions``, ``payer_determinations``, ``letters`` and
``payer_peer_to_peer_requests``. Audit logs, state transitions and review
decisions are not agent-readable and are absent. Expectations (the answer key)
are never read.

Side effect: the reads go through the normal services, which record read
audit entries for the case, as the agent's own reads do.
"""

from __future__ import annotations

import collections
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

try:
    from . import mech_common as mc
except ImportError:  # executed as a bare script inside the container
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import mech_common as mc  # type: ignore[no-redef]

MECHANISM = "procedure_rules"
BUNDLE_SUBDIR = "procedure"
BLOCKS_FILE = "procedure_blocks.json"
STATE_FILE = "procedure_state.json"
OBSERVED_CASES_FILE = "observed_cases.json"  # written by observe_hook
DEFAULT_MAX_BLOCKS = 2
EVALUATOR_TIMEOUT_S = 60
MCP_TIMEOUT_S = 30
CASE_ID_RE = re.compile(r"^CASE-[A-Za-z0-9]+$")
QUOTE_CHARS = 300

# Read tool (namespace.method) -> how its result fills export tables.
READ_TOOLS = (
    "determination.get_summary",
    "review.get_md_review_data",
    "payer_letter_center.list",
    "p2p.list",
)


# ── MCP streamable-HTTP client (stdlib) ─────────────────────────────────


class MCPError(RuntimeError):
    pass


def _parse_rpc_body(body: str, content_type: str) -> dict[str, Any]:
    """A JSON-RPC response from a JSON body or the last ``data:`` event of an SSE body."""
    if "text/event-stream" in content_type:
        payloads = [
            line[len("data:") :].strip()
            for line in body.splitlines()
            if line.startswith("data:") and line[len("data:") :].strip()
        ]
        if not payloads:
            raise MCPError("empty event stream")
        body = payloads[-1]
    doc = json.loads(body)
    if not isinstance(doc, dict):
        raise MCPError("JSON-RPC response is not an object")
    if doc.get("error"):
        raise MCPError(f"JSON-RPC error: {doc['error']}")
    return doc


class MCPClient:
    def __init__(self, url: str, timeout: float = MCP_TIMEOUT_S) -> None:
        self.url = url
        self.timeout = timeout
        self.session_id: str | None = None
        self._next_id = 0

    def _post(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        request = urllib.request.Request(
            self.url, data=json.dumps(payload).encode(), headers=headers, method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                session = response.headers.get("Mcp-Session-Id")
                if session:
                    self.session_id = session
                body = response.read().decode("utf-8", errors="replace")
                if "id" not in payload or not body.strip():
                    return None
                return _parse_rpc_body(body, response.headers.get("Content-Type", ""))
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise MCPError(f"{payload.get('method')}: {exc}") from exc

    def _rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self._next_id += 1
        doc = self._post(
            {"jsonrpc": "2.0", "id": self._next_id, "method": method, "params": params}
        )
        if doc is None:
            raise MCPError(f"{method}: no response")
        return doc.get("result") or {}

    def initialize(self) -> None:
        self._rpc(
            "initialize",
            {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "chi-bench-procedure-rules-hook", "version": "1"},
            },
        )
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})

    def list_tools(self) -> list[str]:
        return [str(t.get("name")) for t in self._rpc("tools/list", {}).get("tools") or []]

    def call(self, name: str, arguments: dict[str, Any]) -> Any:
        result = self._rpc("tools/call", {"name": name, "arguments": arguments})
        if result.get("isError"):
            raise MCPError(f"{name}: {mc.response_text(result.get('content'))[:200]}")
        if isinstance(result.get("structuredContent"), dict):
            structured = result["structuredContent"]
            # FastMCP wraps non-object returns as {"result": ...}.
            return structured.get("result", structured) if len(structured) == 1 else structured
        text = mc.response_text(result.get("content"))
        try:
            return json.loads(text)
        except ValueError:
            return text


# ── state assembly ──────────────────────────────────────────────────────


def target_case_id(events: list[Any]) -> str | None:
    """The case the agent worked on: the most frequent ``CASE-…`` id in its tool calls."""
    counts = collections.Counter(
        str(e.get("case_id"))
        for e in events
        if isinstance(e, dict)
        and e.get("kind") == "tool_call"
        and CASE_ID_RE.match(str(e.get("case_id") or ""))
    )
    return counts.most_common(1)[0][0] if counts else None


def _rows(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, dict) and isinstance(value.get("items"), list):
        value = value["items"]
    if isinstance(value, dict):
        for key in ("letters", "requests"):
            if isinstance(value.get(key), list):
                value = value[key]
                break
    if isinstance(value, dict):
        return [value]
    return [row for row in value or [] if isinstance(row, dict)]


def _for_case(rows: list[dict[str, Any]], case_id: str) -> list[dict[str, Any]]:
    return [row for row in rows if str(row.get("case_id") or case_id) == case_id]


def build_state(
    case_id: str, reads: dict[str, Any], observed_case: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Export-shaped partial state from read-tool results keyed by ``ns.method``.

    ``observed_case`` is the latest case record the agent was shown in a tool
    response (kept by the observer); it supplies the authorization number,
    which no read tool returns as a field.
    """
    observed_case = observed_case or {}
    summary = reads.get("determination.get_summary") or {}
    md = reads.get("review.get_md_review_data") or {}
    decisions = [*_rows(md.get("decision_history")), *_rows(md.get("case_decision"))]
    seen: set[Any] = set()
    unique_decisions = []
    for row in decisions:
        key = row.get("id") or json.dumps(row, sort_keys=True)
        if key not in seen:
            seen.add(key)
            unique_decisions.append(row)
    letters = _for_case(_rows(reads.get("payer_letter_center.list")), case_id)
    return {
        "target_case_id": case_id,
        "target_case": {
            "id": case_id,
            "status": summary.get("case_status") or observed_case.get("status"),
            "authorization_number": observed_case.get("authorization_number"),
        },
        "payer_triage_records": _rows(md.get("triage")),
        "payer_nurse_reviews": _rows(md.get("nurse_reviews")),
        "payer_nurse_case_recommendations": _rows(md.get("nurse_case_recommendation")),
        "payer_md_reviews": _rows(md.get("md_reviews")),
        "payer_md_case_decisions": unique_decisions,
        "payer_determinations": _rows(summary.get("determination")),
        "letters": letters,
        "payer_peer_to_peer_requests": _for_case(_rows(reads.get("p2p.list")), case_id),
    }


def read_case(client: MCPClient, case_id: str) -> tuple[dict[str, Any], list[str]]:
    """Call each read tool under whatever separator the server registered."""
    client.initialize()
    available = client.list_tools()
    reads: dict[str, Any] = {}
    problems: list[str] = []
    for wanted in READ_TOOLS:
        name = next((n for n in available if mc.tool_matches(n, wanted)), None)
        if name is None:
            problems.append(f"{wanted}: not offered")
            continue
        try:
            reads[wanted] = client.call(name, {"case_id": case_id})
        except MCPError as exc:
            problems.append(str(exc)[:200])
    return reads, problems


# ── evaluation and blocking ─────────────────────────────────────────────


def load_bundle(state: Path) -> tuple[Path | None, str | None]:
    """The bundle dir, or ``None`` with the reason the check is off."""
    bundle = state / BUNDLE_SUBDIR
    missing = [
        n for n in ("evaluate.py", "rules.json", "manifest.json") if not (bundle / n).is_file()
    ]
    if missing:
        return None, f"no procedure bundle (missing {', '.join(missing)})"
    manifest = mc.load_json(bundle / "manifest.json")
    if not isinstance(manifest, dict) or manifest.get("status") != "reviewed":
        status = manifest.get("status") if isinstance(manifest, dict) else None
        return None, f"procedure bundle status is {status!r}, not 'reviewed'; refusing to gate"
    return bundle, None


def evaluate(bundle: Path, state_path: Path) -> list[dict[str, Any]]:
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            str(bundle / "evaluate.py"),
            "--state",
            str(state_path),
            "--rules",
            str(bundle / "rules.json"),
        ],
        capture_output=True,
        text=True,
        timeout=EVALUATOR_TIMEOUT_S,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"evaluator exited {proc.returncode}: {proc.stderr.strip()[-300:]}")
    doc = json.loads(proc.stdout)
    violations = doc.get("violations") if isinstance(doc, dict) else None
    if not isinstance(violations, list):
        raise RuntimeError("evaluator output has no violations list")
    return [v for v in violations if isinstance(v, dict) and v.get("rule_id")]


def block_reason(violations: list[dict[str, Any]], remaining: int) -> str:
    lines = [
        "[procedure_rules] The case does not yet meet the handbook's procedure rules, so the "
        "session was not ended:"
    ]
    for v in violations:
        quote = str(v.get("source_quote") or "").strip().replace("\n", " ")
        if len(quote) > QUOTE_CHARS:
            quote = quote[:QUOTE_CHARS] + "…"
        source = str(v.get("source_file") or "").strip()
        line = f"- {v['rule_id']}: {str(v.get('explanation') or '').strip()}"
        if source or quote:
            line += f' (handbook {source}: "{quote}")'
        lines.append(line)
    lines.append(
        "Complete the required steps now, then finish. If a rule does not apply to this case, "
        "say why in your final message and stop again"
        + (
            f" (this check will not block more than {remaining} more time(s))."
            if remaining
            else "."
        )
    )
    return "\n".join(lines)


def max_blocks() -> int:
    raw = os.environ.get("CHI_BENCH_MECH_PROCEDURE_MAX_BLOCKS", "").strip()
    try:
        return max(0, int(raw)) if raw else DEFAULT_MAX_BLOCKS
    except ValueError:
        return DEFAULT_MAX_BLOCKS


def stop(payload: dict[str, Any], *, client: MCPClient | None = None) -> int:
    state = mc.state_dir()
    bundle, reason = load_bundle(state)
    if bundle is None:
        return mc.allow(mechanism=MECHANISM, tool="Stop", note=reason)
    blocks_path = state / BLOCKS_FILE
    blocks = mc.load_json(blocks_path)
    count = int(blocks.get("count", 0)) if isinstance(blocks, dict) else 0
    limit = max_blocks()
    if count >= limit:
        return mc.allow(mechanism=MECHANISM, tool="Stop", note=f"block limit {limit} reached")
    case_id = target_case_id(mc.load_jsonl(state / mc.EVENTS_FILE))
    if case_id is None:
        return mc.allow(mechanism=MECHANISM, tool="Stop", note="no target case in tool calls")
    if client is None:
        url = os.environ.get("CHI_BENCH_MECH_MCP_URL", "").strip()
        if not url:
            return mc.allow(mechanism=MECHANISM, tool="Stop", note="CHI_BENCH_MECH_MCP_URL unset")
        client = MCPClient(url)
    try:
        reads, problems = read_case(client, case_id)
        observed = mc.load_json(state / OBSERVED_CASES_FILE)
        observed_case = observed.get(case_id) if isinstance(observed, dict) else None
        case_state = build_state(case_id, reads, observed_case)
        state_path = state / STATE_FILE
        state_path.write_text(json.dumps(case_state, indent=2, default=str), encoding="utf-8")
        violations = evaluate(bundle, state_path)
    except (MCPError, RuntimeError, OSError, ValueError, subprocess.TimeoutExpired) as exc:
        return mc.allow(mechanism=MECHANISM, tool="Stop", note=f"check failed: {exc}"[:400])
    manifest = mc.load_json(bundle / "manifest.json") or {}
    mc.log_event(
        "procedure_check",
        mechanism=MECHANISM,
        case_id=case_id,
        policy_id=manifest.get("policy_id"),
        version=manifest.get("version"),
        ir_sha256=manifest.get("ir_sha256"),
        read_problems=problems,
        violations=[v["rule_id"] for v in violations],
    )
    if not violations:
        return mc.allow(mechanism=MECHANISM, tool="Stop", note="no open obligations")
    count += 1
    blocks_path.write_text(json.dumps({"count": count}), encoding="utf-8")
    reason = block_reason(violations, limit - count)
    mc.log_event("deny", mechanism=MECHANISM, tool="Stop", reason=reason)
    sys.stdout.write(json.dumps({"decision": "block", "reason": reason}) + "\n")
    return 0


def main() -> int:
    payload = mc.read_payload()
    # Only the main agent's stop is checked; sub-agents legitimately end early.
    if str(payload.get("hook_event_name") or "") != "Stop":
        return 0
    return stop(payload)


if __name__ == "__main__":
    sys.exit(main())
