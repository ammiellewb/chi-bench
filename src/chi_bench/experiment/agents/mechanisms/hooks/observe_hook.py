"""Always-on observer (PostToolUse on every tool).

Writes one line per tool call to ``events.jsonl`` (tool, ok flag, case id)
and captures outreach turns to ``outreach_capture.jsonl`` so the consent
gate can verify quotes. Never blocks and never prompts.
"""

from __future__ import annotations

import json
import sys
from typing import Any

try:
    from . import mech_common as mc
except ImportError:
    import os

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import mech_common as mc  # type: ignore[no-redef]

MECHANISM = "observe"
CAPTURE_FILE = "outreach_capture.jsonl"
CASES_FILE = "observed_cases.json"
CASE_FIELDS = ("id", "status", "authorization_number", "urgency")
MAX_PARSE_CHARS = 500_000
OUTREACH_TOOLS = ("cm_outreach.send_message", "cm_outreach.get_transcript")


def post_tool_use(payload: dict[str, Any]) -> int:
    tool_name = str(payload.get("tool_name") or "")
    tool_input = payload.get("tool_input")
    response = payload.get("tool_response")
    canonical = mc.canonical_tool_name(tool_name, tool_input)
    args = mc.tool_args(tool_name, tool_input)
    mc.log_event(
        "tool_call",
        mechanism=MECHANISM,
        tool=canonical or tool_name,
        native=tool_name,
        ok=not mc.looks_like_error(response),
        case_id=mc.extract_case_id(args),
    )
    if canonical:
        record_cases(response)
    if mc.match_any(canonical, OUTREACH_TOOLS):
        mc.append_jsonl(
            mc.state_dir() / CAPTURE_FILE,
            {"tool": canonical, "text": mc.response_text(response)[:20000]},
        )
    return 0


def _is_case(node: dict[str, Any]) -> bool:
    """A prior-auth case record: a ``CASE-…`` id plus a status (any key it sits under)."""
    return str(node.get("id") or "").startswith("CASE-") and "status" in node


def _case_records(node: Any, depth: int = 0) -> list[dict[str, Any]]:
    """Case records anywhere in a tool response, decoding JSON nested in strings."""
    if depth > 8:
        return []
    if isinstance(node, str):
        stripped = node.strip()
        if not stripped.startswith(("{", "[")) or len(stripped) > MAX_PARSE_CHARS:
            return []
        try:
            # Leading JSON value only: harnesses may append feedback text after it.
            node, _end = json.JSONDecoder().raw_decode(stripped)
        except ValueError:
            return []
    found: list[dict[str, Any]] = []
    if isinstance(node, dict):
        if _is_case(node):
            found.append(node)
        for value in node.values():
            found.extend(_case_records(value, depth + 1))
    elif isinstance(node, list):
        for value in node:
            found.extend(_case_records(value, depth + 1))
    return found


def merge_case(previous: Any, case: dict[str, Any]) -> dict[str, Any]:
    """Latest value per field, but a later null never erases a known value.

    Some responses embed an older snapshot of the case (e.g. without the
    authorization number generated since).
    """
    merged = dict(previous) if isinstance(previous, dict) else {}
    for key in CASE_FIELDS:
        if case.get(key) is not None or key not in merged:
            merged[key] = case.get(key)
    return merged


def record_cases(response: Any) -> None:
    """Keep the latest case fields the agent was shown (e.g. the finalize response).

    The procedure_rules hook needs the case's authorization number, which no
    read tool returns as a field; the agent sees it in action responses.
    """
    text = mc.response_text(response)
    if "CASE-" not in text or len(text) > MAX_PARSE_CHARS:
        return
    cases = _case_records(text)
    if not cases:
        return
    path = mc.state_dir() / CASES_FILE
    known = mc.load_json(path)
    known = known if isinstance(known, dict) else {}
    for case in cases:
        known[str(case["id"])] = merge_case(known.get(str(case["id"])), case)
    try:
        path.write_text(json.dumps(known, indent=2), encoding="utf-8")
    except OSError:
        pass


def main() -> int:
    payload = mc.read_payload()
    if str(payload.get("hook_event_name") or "") != "PostToolUse":
        return 0
    return post_tool_use(payload)


if __name__ == "__main__":
    sys.exit(main())
