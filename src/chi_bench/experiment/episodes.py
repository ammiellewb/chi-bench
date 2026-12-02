"""Read back episodes recorded by ``scripts/run_episodes.py``.

An episode directory holds the runner's wire-level exchange log
(``agent/exchanges.jsonl``, written by ``openai_agents_runner.ExchangeRecorder``) and the
conversation rebuilt from it (``messages.json``): the tool schemas plus the full OpenAI
Chat Completions message list the policy saw on its last call, followed by its last reply.
That is the input a training exporter needs; it does not depend on the SDK's item model.
"""

from __future__ import annotations

import json
import re
from enum import StrEnum
from pathlib import Path
from typing import Any


class Track(StrEnum):
    UM = "um"
    CM = "cm"
    PROVIDER = "provider"


_UM_STAGE = re.compile(r"_p\d+_(intake|triage|nurse_review|mdreview|p2p)_payer$")
_CM_ID = re.compile(r"^cm_(?P<condition>.+?)_(?P<difficulty>low|moderate|hard)_")


def task_track(task_id: str) -> Track:
    if task_id.startswith("cm_"):
        return Track.CM
    if task_id.endswith("_payer"):
        return Track.UM
    if task_id.endswith("_provider"):
        return Track.PROVIDER
    raise ValueError(f"cannot tell the track of {task_id!r}")


def task_stratum(task_id: str) -> str:
    """UM stage, CM difficulty, or the provider task kind, read from the task id."""
    track = task_track(task_id)
    if track is Track.UM:
        match = _UM_STAGE.search(task_id)
        return match.group(1) if match else "unknown"
    if track is Track.CM:
        match = _CM_ID.match(task_id)
        return match.group("difficulty") if match else "unknown"
    return "new_referral"


def task_case(task_id: str) -> str:
    """The shared PA case (``t008``) behind a UM or provider task; the task id for CM."""
    match = re.match(r"^pa_(t\d+)_", task_id)
    return match.group(1) if match else task_id


def load_exchanges(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def request_messages(exchanges: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Expand the prefix-compressed log into the full message list of every request."""
    full: list[list[dict[str, Any]]] = []
    previous: list[dict[str, Any]] = []
    for record in exchanges:
        messages = previous[: record.get("prefix", 0)] + list(record.get("messages") or [])
        full.append(messages)
        previous = messages
    return full


def _reply_message(record: dict[str, Any]) -> dict[str, Any] | None:
    choices = (record.get("response") or {}).get("choices") or []
    if not choices:
        return None
    message = dict(choices[0].get("message") or {})
    kept: dict[str, Any] = {"role": "assistant", "content": message.get("content")}
    if message.get("tool_calls"):
        kept["tool_calls"] = message["tool_calls"]
    reasoning = message.get("reasoning") or message.get("reasoning_content")
    if reasoning:
        kept["reasoning_content"] = reasoning
    return kept


def reconstruct_messages(exchanges: list[dict[str, Any]]) -> dict[str, Any]:
    """Final conversation (last request + last reply), tool schemas and length statistics.

    Token counts come from the server's ``usage``: ``final_context_tokens`` is the last
    call's prompt plus completion, i.e. the length of the whole episode as one sequence.
    """
    tools: list[Any] | None = None
    for record in exchanges:
        if "tools" in record:
            tools = record["tools"]
    ok = [r for r in exchanges if r.get("status") == 200]
    full = request_messages(exchanges)
    messages: list[dict[str, Any]] = []
    if exchanges:
        messages = list(full[-1])
        reply = _reply_message(exchanges[-1])
        if reply is not None:
            messages.append(reply)
    prompt = [int((r.get("response") or {}).get("usage", {}).get("prompt_tokens") or 0) for r in ok]
    completion = [
        int((r.get("response") or {}).get("usage", {}).get("completion_tokens") or 0) for r in ok
    ]
    tool_outputs = [m for m in messages if m.get("role") == "tool"]
    names_by_id = {
        call.get("id"): (call.get("function") or {}).get("name")
        for m in messages
        if m.get("role") == "assistant"
        for call in m.get("tool_calls") or []
    }
    largest = max(tool_outputs, key=lambda m: len(_text(m.get("content"))), default=None)
    tool_calls = sum(
        len(m.get("tool_calls") or []) for m in messages if m.get("role") == "assistant"
    )
    stats = {
        "turns": len(ok),
        "model_calls_failed": len(exchanges) - len(ok),
        "tool_calls": tool_calls,
        "sum_prompt_tokens": sum(prompt),
        "sum_completion_tokens": sum(completion),
        "total_tokens": sum(prompt) + sum(completion),
        "max_prompt_tokens": max(prompt, default=0),
        "final_context_tokens": (prompt[-1] + completion[-1]) if ok else 0,
        "largest_tool_output_chars": len(_text(largest.get("content"))) if largest else 0,
        "largest_tool_output_tool": names_by_id.get(largest.get("tool_call_id"))
        if largest
        else None,
        "tool_output_chars": sum(len(_text(m.get("content"))) for m in tool_outputs),
        "messages": len(messages),
    }
    return {"tools": tools, "messages": messages, "stats": stats}


def _text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return json.dumps(content, ensure_ascii=False)


def load_episode(episode_dir: Path) -> dict[str, Any]:
    """Summary row, conversation and code checks of one recorded episode."""
    row = json.loads((episode_dir / "episode.json").read_text())
    conversation = json.loads((episode_dir / "messages.json").read_text())
    checks_path = episode_dir / "verifier" / "code_checks.json"
    checks = json.loads(checks_path.read_text()) if checks_path.is_file() else None
    return {"row": row, "conversation": conversation, "code_checks": checks}


__all__ = [
    "Track",
    "load_episode",
    "load_exchanges",
    "reconstruct_messages",
    "request_messages",
    "task_case",
    "task_stratum",
    "task_track",
]
