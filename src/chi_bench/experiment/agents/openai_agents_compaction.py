"""Context compaction for the ``openai-agents`` runner and the SFT exporter.

One pure function, :func:`compact_request`, turns the Chat Completions request the SDK
builds (its full, uncompacted history and tool list) into the request the policy sees.
The runner applies it on the wire (:class:`CompactingTransport`) and the exporter
applies it to the uncompacted history recorded in ``exchanges.jsonl``, so a training
sample is the policy's inference context by construction. The exchange log stores the
SHA-256 of every compacted request; the exporter recomputes it and refuses a mismatch.

Four knobs, all off by default (an inactive spec leaves the request untouched):

- ``tool_menu``: the tool names sent to the model. Calls to a tool outside the menu still
  execute; the menu only shrinks the schema block.
- ``trim_schemas``: tool descriptions cut to their summary paragraph; JSON-schema
  ``title`` keys, ``default: null`` and ``strict: false`` removed; ``anyOf [T, null]``
  of a plain type collapsed to ``type: [T, "null"]``.
- ``output_cap``: tool results longer than this many characters keep their head plus a
  marker naming ``local-read_tool_output``, which pages the full text by character offset.
- ``keep_last_turns``: tool results older than the last N tool-calling turns are replaced
  by a one-line stub naming the tool, its arguments and the same re-read path.
- ``search``: the re-read tool also takes a ``pattern`` and returns the matching lines with
  their offsets, and markers and stubs say so. Paging alone cannot find one case in a
  72k-character queue listing without reading all of it.

Tool-message content given as text parts is joined with ``"\\n"`` (vLLM's rendering of a
text-only part list) whenever the spec is active, so the inference server and the trainer
render the same string. This module imports nothing from ``chi_bench`` because it ships
in the agent image's closed runner copy.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field
from typing import Any

import httpx

COMPACTION_ENV = "OPENAI_AGENTS_COMPACTION"
READ_OUTPUT_TOOL = "local-read_tool_output"
SPEC_VERSION = 1

# Teacher-only system-prompt addendum, used when a stronger model samples distillation data.
# The runner appends it to the system prompt as one exact suffix; the exporter removes that
# suffix after the digest check, so the student trains on the system prompt it is served with.
TEACHER_ADDENDUM_ENV = "OPENAI_AGENTS_TEACHER_ADDENDUM"
TEACHER_ADDENDUM_SEPARATOR = "\n\n"


def with_teacher_addendum(instructions: str, addendum: str) -> str:
    addendum = addendum.strip()
    return f"{instructions}{TEACHER_ADDENDUM_SEPARATOR}{addendum}" if addendum else instructions


def without_teacher_addendum(messages: list[dict[str, Any]], addendum: str) -> list[dict[str, Any]]:
    """``messages`` with the addendum removed from the system prompt; raises if it is absent."""
    suffix = f"{TEACHER_ADDENDUM_SEPARATOR}{addendum.strip()}"
    out = [dict(message) for message in messages]
    for message in out:
        content = message.get("content")
        if message.get("role") == "system" and isinstance(content, str):
            if not content.endswith(suffix):
                break
            message["content"] = content[: -len(suffix)]
            return out
    raise ValueError("the system prompt does not end with the recorded teacher addendum")


# Tool-calling turns whose results stay verbatim under ``keep_last_turns``, and outputs
# shorter than this stay verbatim at any age: a stub would be about as long.
DEFAULT_STUB_MIN_CHARS = 400
_ARGS_PREVIEW_CHARS = 160
_DESCRIPTION_MAX_CHARS = 400


@dataclass(frozen=True)
class CompactionSpec:
    """What the policy sees of the tool list and the history; all fields off by default."""

    tool_menu: tuple[str, ...] | None = None
    trim_schemas: bool = False
    output_cap: int = 0
    keep_last_turns: int | None = None
    stub_min_chars: int = DEFAULT_STUB_MIN_CHARS
    search: bool = False
    version: int = SPEC_VERSION
    label: str = field(default="", compare=False)

    def __post_init__(self) -> None:
        if self.version != SPEC_VERSION:
            raise ValueError(f"compaction spec version {self.version} is not {SPEC_VERSION}")
        if self.output_cap < 0 or (self.keep_last_turns is not None and self.keep_last_turns < 1):
            raise ValueError("output_cap must be >= 0 and keep_last_turns >= 1")
        # The re-read tool is the only way back to hidden output, so a menu always offers it.
        if self.tool_menu is not None and self.rereads and READ_OUTPUT_TOOL not in self.tool_menu:
            object.__setattr__(self, "tool_menu", (*self.tool_menu, READ_OUTPUT_TOOL))

    @property
    def active(self) -> bool:
        return bool(
            self.tool_menu is not None
            or self.trim_schemas
            or self.output_cap
            or self.keep_last_turns is not None
        )

    @property
    def rereads(self) -> bool:
        """Whether outputs can be hidden from the model, so the re-read tool is needed."""
        return bool(self.output_cap or self.keep_last_turns is not None)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["tool_menu"] = list(self.tool_menu) if self.tool_menu is not None else None
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> CompactionSpec:
        data = dict(data or {})
        menu = data.get("tool_menu")
        keep = data.get("keep_last_turns")
        return cls(
            tool_menu=tuple(menu) if menu is not None else None,
            trim_schemas=bool(data.get("trim_schemas", False)),
            output_cap=int(data.get("output_cap") or 0),
            keep_last_turns=int(keep) if keep is not None else None,
            stub_min_chars=int(data.get("stub_min_chars", DEFAULT_STUB_MIN_CHARS)),
            search=bool(data.get("search", False)),
            version=int(data.get("version", SPEC_VERSION)),
            label=str(data.get("label", "")),
        )

    @classmethod
    def from_env(cls) -> CompactionSpec:
        raw = os.environ.get(COMPACTION_ENV, "").strip()
        return cls.from_dict(json.loads(raw)) if raw else cls()

    def sha256(self) -> str:
        payload = {k: v for k, v in self.to_dict().items() if k != "label"}
        return _sha(payload)


def _sha(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def request_sha256(messages: list[dict[str, Any]], tools: list[Any] | None) -> str:
    """Digest of what the policy was sent: the compacted messages and tool list."""
    return _sha({"messages": messages, "tools": tools})


# ---------------------------------------------------------------------------
# Stage-scoped tool menus
# ---------------------------------------------------------------------------
# A UM task starts at one stage and carries the case through every later stage to the
# determination and the letter, so a menu drops only the write tools of earlier stages and
# the peer-to-peer tools outside P2P. Read tools, every letter type and determination stay
# in all menus: hiding ``generate_pend`` or ``generate_denial`` would steer the decision.
_LOCAL = (
    "local-fs-read",
    "local-fs-list",
    "local-fs-write",
    "local-fs-edit",
    "local-bash",
    "local-python-execute",
    "local-claim_done",
)
_UM_READ = (
    "payer_intake_hub__list_intake_queue",
    "payer_intake_hub__get_intake_case",
    "payer_intake_hub__list_documents",
    "triage__get",
    "review__get_nurse_review_data",
    "review__get_md_review_data",
    "determination__get_summary",
    "p2p__list",
    "payer_letter_center__list",
    "payer_letter_center__get",
)
_UM_INTAKE_WRITE = (
    "payer_intake_hub__create_intake_case",
    "payer_intake_hub__save_auth_header",
    "payer_intake_hub__save_requesting_provider",
    "payer_intake_hub__save_diagnoses",
    "payer_intake_hub__add_line_item",
    "payer_intake_hub__update_line_item",
    "payer_intake_hub__remove_line_item",
    "payer_intake_hub__confirm_decisions",
)
_UM_TRIAGE_WRITE = (
    "triage__check_gold_card",
    "triage__calculate_sla",
    "triage__set_disposition",
    "triage__route_case",
)
_UM_REVIEW_WRITE = (
    "review__save_criteria_evaluation",
    "review__submit_nurse_case_recommendation",
    "review__save_md_review",
    "review__submit_md_case_decision",
)
_UM_P2P = (
    "p2p__offer_slots",
    "p2p__schedule",
    "p2p__record_outcome",
    "p2p_session__get_context",
    "p2p_session__send_turn",
    "p2p_session__submit_summary",
)
_UM_DECIDE = (
    "determination__finalize",
    "payer_letter_center__generate_approval",
    "payer_letter_center__generate_denial",
    "payer_letter_center__generate_partial_approval",
    "payer_letter_center__generate_pend",
    "payer_letter_center__generate_notification",
    "payer_letter_center__audit_completeness",
    "payer_letter_center__deliver",
    "payer_letter_center__reissue",
)
_CM = (
    "cm_intake__list_referral_queue",
    "cm_intake__get_referral",
    "cm_intake__open_case",
    "cm_intake__disenroll_case",
    "cm_chart__get_chart_data",
    "cm_chart__submit_chart_review",
    "cm_outreach__start_outreach_call",
    "cm_outreach__send_message",
    "cm_outreach__end_outreach_call",
    "cm_outreach__get_transcript",
    "cm_assessment__start_assessment",
    "cm_assessment__save_section",
    "cm_assessment__complete_assessment",
    "cm_care_plan__create_draft",
    "cm_care_plan__save_care_plan",
    "cm_care_plan__finalize",
)
_PROVIDER = (
    "chart__search_patients",
    "chart__list_candidate_orders",
    "chart__get_patient_chart_by_patient",
    "cases__list_cases",
    "cases__get_case",
    "cases__create_from_order",
    "people__list_ordering_providers",
    "people__list_contacts",
    "people__list_reviewer_contacts",
    "forms__list_required_forms",
    "forms__save_form_response",
    "forms__validate_form",
    "docs__list_case_documents",
    "docs__get_document",
    "docs__upload_evidence",
    "docs__upload_evidence_file",
    "docs__create_submission_bundle",
    "inbox__list_messages",
    "inbox__read_message",
    "auth__submit_authorization",
    "auth__check_status",
    "auth__finalize_provider_determination",
    "auth__respond_to_pend",
    "auth__request_peer_to_peer",
    "auth__respond_to_peer_to_peer",
    "auth__file_appeal",
    "auth__file_external_appeal",
)
STAGE_TOOL_MENUS: dict[str, tuple[str, ...]] = {
    "intake": (*_UM_READ, *_UM_INTAKE_WRITE, *_UM_TRIAGE_WRITE, *_UM_REVIEW_WRITE, *_UM_DECIDE),
    "triage": (*_UM_READ, *_UM_TRIAGE_WRITE, *_UM_REVIEW_WRITE, *_UM_DECIDE),
    "nurse_review": (*_UM_READ, *_UM_REVIEW_WRITE, *_UM_DECIDE),
    "mdreview": (
        *_UM_READ,
        "review__save_md_review",
        "review__submit_md_case_decision",
        "p2p__offer_slots",
        *_UM_DECIDE,
    ),
    "p2p": (*_UM_READ, *_UM_P2P, *_UM_DECIDE),
    "cm": _CM,
    "new_referral": _PROVIDER,
}
STAGE_TOOL_MENUS = {stage: (*tools, *_LOCAL) for stage, tools in STAGE_TOOL_MENUS.items()}


def stage_menu(stratum: str) -> tuple[str, ...]:
    """Menu for a UM stage, ``cm`` (any CM difficulty) or ``new_referral`` (provider)."""
    key = "cm" if stratum in {"low", "moderate", "hard"} else stratum
    if key not in STAGE_TOOL_MENUS:
        raise ValueError(f"no tool menu for stratum {stratum!r}")
    return STAGE_TOOL_MENUS[key]


# ---------------------------------------------------------------------------
# Tool schemas
# ---------------------------------------------------------------------------
def _trim_description(text: str) -> str:
    summary = (text or "").strip().split("\n\n", 1)[0].strip()
    if len(summary) > _DESCRIPTION_MAX_CHARS:
        cut = summary[:_DESCRIPTION_MAX_CHARS]
        summary = cut[: cut.rfind(" ")] if " " in cut else cut
        summary = summary.rstrip(" ,;:") + " ..."
    return summary


def _trim_schema(node: Any) -> Any:
    if isinstance(node, list):
        return [_trim_schema(item) for item in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key == "title" and isinstance(value, str):
            continue
        if key == "default" and value is None:
            continue
        if key == "properties" and isinstance(value, dict):
            # Property names are data here, not schema keywords: keep every one.
            out[key] = {name: _trim_schema(prop) for name, prop in value.items()}
            continue
        out[key] = _trim_schema(value)
    options = out.get("anyOf")
    if isinstance(options, list) and len(options) == 2:
        plain = [o for o in options if isinstance(o, dict) and set(o) == {"type"}]
        nulls = [o for o in plain if o["type"] == "null"]
        others = [o for o in plain if o["type"] != "null" and isinstance(o["type"], str)]
        if len(plain) == 2 and len(nulls) == 1 and len(others) == 1:
            del out["anyOf"]
            out["type"] = [others[0]["type"], "null"]
    return out


def compact_tools(tools: list[Any] | None, spec: CompactionSpec) -> list[Any] | None:
    if tools is None or (spec.tool_menu is None and not spec.trim_schemas):
        return tools
    allowed = set(spec.tool_menu) if spec.tool_menu is not None else None
    out: list[Any] = []
    for tool in tools:
        function = tool.get("function") if isinstance(tool, dict) else None
        name = function.get("name") if isinstance(function, dict) else None
        if allowed is not None and name not in allowed:
            continue
        if spec.trim_schemas and isinstance(function, dict):
            trimmed = {
                key: value
                for key, value in function.items()
                if not (key == "strict" and value is False)
            }
            if "description" in trimmed:
                trimmed["description"] = _trim_description(str(trimmed["description"]))
            if "parameters" in trimmed:
                trimmed["parameters"] = _trim_schema(trimmed["parameters"])
            tool = {**tool, "function": trimmed}
        out.append(tool)
    return out


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------
def content_text(content: Any) -> str | None:
    """Text of a tool message: a string, or text parts joined as vLLM renders them."""
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(
        isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str)
        for p in content
    ):
        return "\n".join(p["text"] for p in content)
    return None


def _args_preview(arguments: Any) -> str:
    if not isinstance(arguments, str):
        arguments = canonical_json(arguments)
    try:
        arguments = canonical_json(json.loads(arguments))
    except (TypeError, ValueError):
        pass
    if len(arguments) > _ARGS_PREVIEW_CHARS:
        arguments = arguments[: _ARGS_PREVIEW_CHARS - 3] + "..."
    return arguments


def _reread_hint(output_id: str, *, offset: int | None, search: bool) -> str:
    where = f" and offset {offset}" if offset is not None else ""
    verb = "to read more" if offset is not None else "to read it again"
    if search:
        return (
            f'Call {READ_OUTPUT_TOOL} with output_id "{output_id}"{where} {verb}, or with a '
            "pattern to find the lines that contain it."
        )
    return f'Call {READ_OUTPUT_TOOL} with output_id "{output_id}"{where} {verb}.'


def cap_text(text: str, *, cap: int, output_id: str, search: bool = False) -> str:
    """Head of ``text`` cut at a line break near ``cap``, plus the re-read marker."""
    if len(text) <= cap:
        return text
    head = text[:cap]
    newline = head.rfind("\n")
    cut = newline + 1 if newline >= cap * 3 // 4 else cap
    return (
        text[:cut]
        + f"\n[Tool output truncated: showing characters 1-{cut} of {len(text)}. "
        + _reread_hint(output_id, offset=cut, search=search)
        + "]"
    )


def stub_text(
    *, name: str, arguments: Any, length: int, output_id: str, search: bool = False
) -> str:
    return (
        f"[Earlier tool result removed from context: {name}({_args_preview(arguments)}) "
        f"returned {length} characters. "
        + _reread_hint(output_id, offset=None, search=search)
        + "]"
    )


def compact_messages(messages: list[dict[str, Any]], spec: CompactionSpec) -> list[dict[str, Any]]:
    """The message list the policy sees; ``messages`` is not modified."""
    if not spec.active:
        return messages
    calls: dict[str, tuple[str, Any]] = {}
    turn_of_result: dict[int, int] = {}
    turn = -1
    for index, message in enumerate(messages):
        role = message.get("role")
        if role == "assistant" and message.get("tool_calls"):
            turn += 1
            for call in message["tool_calls"]:
                function = call.get("function") or {}
                calls[str(call.get("id"))] = (
                    str(function.get("name") or "unknown_tool"),
                    function.get("arguments"),
                )
        elif role == "tool":
            turn_of_result[index] = turn
    stub_before = turn - spec.keep_last_turns + 1 if spec.keep_last_turns is not None else None
    out: list[dict[str, Any]] = []
    for index, message in enumerate(messages):
        if message.get("role") != "tool":
            out.append(message)
            continue
        text = content_text(message.get("content"))
        if text is None:
            out.append(message)
            continue
        output_id = str(message.get("tool_call_id"))
        name, arguments = calls.get(output_id, ("unknown_tool", ""))
        if (
            stub_before is not None
            and turn_of_result[index] < stub_before
            and len(text) >= spec.stub_min_chars
        ):
            text = stub_text(
                name=name,
                arguments=arguments,
                length=len(text),
                output_id=output_id,
                search=spec.search,
            )
        elif spec.output_cap and name != READ_OUTPUT_TOOL:
            text = cap_text(text, cap=spec.output_cap, output_id=output_id, search=spec.search)
        if text != message.get("content"):
            message = {**message, "content": text}
        out.append(message)
    return out


def compact_request(
    messages: list[dict[str, Any]], tools: list[Any] | None, spec: CompactionSpec
) -> tuple[list[dict[str, Any]], list[Any] | None]:
    return compact_messages(messages, spec), compact_tools(tools, spec)


# ---------------------------------------------------------------------------
# Runner side: the re-read store and the HTTP transport
# ---------------------------------------------------------------------------
class ToolOutputStore:
    """Full text of every tool result the runner has sent, by tool-call id."""

    def __init__(self) -> None:
        self._texts: dict[str, str] = {}

    def observe(self, messages: list[dict[str, Any]]) -> None:
        for message in messages:
            if message.get("role") != "tool":
                continue
            output_id = str(message.get("tool_call_id"))
            if output_id in self._texts:
                continue
            text = content_text(message.get("content"))
            if text is not None:
                self._texts[output_id] = text

    def get(self, output_id: str) -> str | None:
        return self._texts.get(output_id)


READ_OUTPUT_DESCRIPTION = (
    "Read a tool result that was truncated or removed from the context, by character "
    "offset. output_id is the id quoted in the truncation marker or the stub."
)


def read_output_parameters(page_chars: int, *, search: bool = False) -> dict[str, Any]:
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "output_id": {
                "type": "string",
                "description": "The output_id quoted in the marker or stub.",
            },
            "offset": {
                "type": "integer",
                "description": "0-based character offset to start from. Default 0.",
                "minimum": 0,
            },
            "length": {
                "type": "integer",
                "description": f"Characters to return, at most {page_chars}. Default {page_chars}.",
                "minimum": 1,
                "maximum": page_chars,
            },
        },
        "required": ["output_id"],
        "additionalProperties": False,
    }
    if search:
        parameters["properties"]["pattern"] = {
            "type": "string",
            "description": "Case-insensitive regular expression or text to find, such as "
            "'rotator|shoulder'. Returns each matching line with its character offset "
            "instead of a page; read around a match with offset.",
        }
    return parameters


def page_chars(spec: CompactionSpec) -> int:
    """Page size of the re-read tool: the output cap, or 4,000 characters without one."""
    return spec.output_cap or 4000


def read_output_tool_schema(spec: CompactionSpec) -> dict[str, Any]:
    """The re-read tool as the SDK sends it in a Chat Completions ``tools`` list."""
    return {
        "type": "function",
        "function": {
            "name": READ_OUTPUT_TOOL,
            "description": READ_OUTPUT_DESCRIPTION,
            "parameters": read_output_parameters(page_chars(spec), search=spec.search),
            "strict": False,
        },
    }


_MATCH_LINE_CHARS = 300


def search_output(text: str, output_id: str, pattern: str, limit: int) -> str:
    """Lines of ``text`` matching ``pattern``, with character offsets.

    The pattern is a case-insensitive regular expression, because models write grep-style
    alternations (``rotator|shoulder``); one that does not compile is matched literally.
    """
    try:
        matcher = re.compile(pattern, re.IGNORECASE)
    except re.error:
        matcher = re.compile(re.escape(pattern), re.IGNORECASE)
    lines, offset, shown, total = [], 0, 0, 0
    for line in text.splitlines(keepends=True):
        if matcher.search(line):
            total += 1
            entry = f"@{offset}: {line.strip()[:_MATCH_LINE_CHARS]}"
            if shown + len(entry) <= limit:
                lines.append(entry)
                shown += len(entry) + 1
        offset += len(line)
    head = (
        f'[Output {output_id}: {total} line(s) match "{pattern}"'
        + (f", first {len(lines)} shown" if len(lines) < total else "")
        + f"; {len(text)} characters in all. @N is the line's character offset.]"
    )
    if not total:
        return head
    return head + "\n" + "\n".join(lines)


def read_output_page(
    store: ToolOutputStore,
    output_id: str,
    offset: int,
    length: int,
    *,
    pattern: str | None = None,
) -> str:
    text = store.get(output_id)
    if text is None:
        return (
            f'ERROR: no tool output with output_id "{output_id}". Use the id quoted in a '
            "truncation marker or an earlier-result stub."
        )
    if pattern:
        return search_output(text, output_id, pattern, max(1, length))
    offset = max(0, offset)
    if offset >= len(text):
        return f'ERROR: offset {offset} is past the end of output "{output_id}" ({len(text)} characters).'
    end = min(len(text), offset + max(1, length))
    page = text[offset:end]
    footer = (
        f'\n[More: call {READ_OUTPUT_TOOL} with output_id "{output_id}" and offset {end}.]'
        if end < len(text)
        else "\n[End of output.]"
    )
    return f"[Output {output_id}, characters {offset + 1}-{end} of {len(text)}]\n{page}{footer}"


EXTENSION_KEY = "chi_bench_compaction"


class CompactingTransport(httpx.AsyncBaseTransport):
    """httpx async transport that compacts ``/chat/completions`` requests before sending.

    The original request keeps the SDK's uncompacted body, which the exchange recorder logs;
    ``request.extensions[EXTENSION_KEY]`` carries the spec and the digest of what was sent.
    """

    def __init__(
        self,
        spec: CompactionSpec,
        store: ToolOutputStore,
        inner: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.inner = inner or httpx.AsyncHTTPTransport()
        self.spec = spec
        self.store = store

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.method != "POST" or not request.url.path.endswith("/chat/completions"):
            return await self.inner.handle_async_request(request)
        body = json.loads(request.content or b"{}")
        messages = body.get("messages") or []
        self.store.observe(messages)
        sent_messages, sent_tools = compact_request(messages, body.get("tools"), self.spec)
        body["messages"] = sent_messages
        if sent_tools is not None:
            body["tools"] = sent_tools
        request.extensions[EXTENSION_KEY] = {
            "spec_sha256": self.spec.sha256(),
            "sent_sha256": request_sha256(sent_messages, sent_tools),
        }
        headers = [(k, v) for k, v in request.headers.raw if k.lower() != b"content-length"]
        sent = httpx.Request(
            request.method,
            request.url,
            headers=headers,
            content=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            extensions=request.extensions,
        )
        return await self.inner.handle_async_request(sent)

    async def aclose(self) -> None:
        await self.inner.aclose()


__all__ = [
    "COMPACTION_ENV",
    "EXTENSION_KEY",
    "READ_OUTPUT_TOOL",
    "STAGE_TOOL_MENUS",
    "TEACHER_ADDENDUM_ENV",
    "TEACHER_ADDENDUM_SEPARATOR",
    "CompactingTransport",
    "CompactionSpec",
    "ToolOutputStore",
    "canonical_json",
    "cap_text",
    "compact_messages",
    "compact_request",
    "compact_tools",
    "content_text",
    "page_chars",
    "read_output_page",
    "read_output_parameters",
    "read_output_tool_schema",
    "search_output",
    "READ_OUTPUT_DESCRIPTION",
    "request_sha256",
    "stage_menu",
    "stub_text",
    "with_teacher_addendum",
    "without_teacher_addendum",
]
