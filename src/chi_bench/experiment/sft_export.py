"""SFT samples from recorded episodes, in the exact context the policy saw.

The runner logs the SDK's uncompacted request history (``agent/exchanges.jsonl``) and, when
a compaction spec is active, the spec and the SHA-256 of every compacted request it sent.
This module rebuilds each request, applies the same
:func:`~chi_bench.experiment.agents.openai_agents_compaction.compact_request`, and checks the
digest, so a sample whose context differs from inference by one byte is an error, not a
silent drift.

Two sample units:

- ``turn``: one sample per model call: the compacted context of that call as the prompt
  and the reply as the completion. Loss falls on that reply only. Valid for every spec.
- ``episode``: the whole conversation as one sequence, loss on every assistant turn. Valid
  only when no history stubbing is on: stubbing rewrites earlier tool results as the
  episode grows, so the final context is not what earlier turns were generated from.

Rows use prime-rl's SFT columns: ``prompt`` / ``completion`` / ``tools`` /
``message_loss_mask`` (turn), or ``messages`` / ``tools`` (episode). ``meta`` carries the
server's token counts for the call, which ``scripts/check_sft_render.py`` compares with the
trainer's rendering.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from chi_bench.experiment.agents.openai_agents_compaction import (
    READ_OUTPUT_TOOL,
    CompactionSpec,
    compact_request,
    content_text,
    read_output_tool_schema,
    request_sha256,
    without_teacher_addendum,
)
from chi_bench.experiment.episodes import load_exchanges, request_messages


class ContextMismatch(ValueError):
    """A rebuilt compacted request differs from the one the runner sent."""


@dataclass
class Turn:
    index: int
    messages: list[dict[str, Any]]
    tools: list[Any] | None
    reply: dict[str, Any] | None
    prompt_tokens: int
    completion_tokens: int
    sent_sha256: str | None = None


@dataclass
class Episode:
    turns: list[Turn]
    spec: CompactionSpec | None
    meta: dict[str, Any] = field(default_factory=dict)
    # Teacher-only system-prompt text the episode was sampled with (``run_episodes
    # --teacher-addendum``). Samples drop it unless the caller keeps it explicitly.
    teacher_addendum: str | None = None

    def student_messages(
        self, messages: list[dict[str, Any]], *, keep_teacher_addendum: bool = False
    ) -> list[dict[str, Any]]:
        if not self.teacher_addendum or keep_teacher_addendum:
            return messages
        return without_teacher_addendum(messages, self.teacher_addendum)


def reply_message(record: dict[str, Any]) -> dict[str, Any] | None:
    choices = (record.get("response") or {}).get("choices") or []
    if not choices:
        return None
    message = dict(choices[0].get("message") or {})
    kept: dict[str, Any] = {"role": "assistant", "content": message.get("content")}
    if message.get("tool_calls"):
        kept["tool_calls"] = [
            {"id": c.get("id"), "type": c.get("type", "function"), "function": c.get("function")}
            for c in message["tool_calls"]
        ]
    reasoning = message.get("reasoning") or message.get("reasoning_content")
    if reasoning:
        kept["reasoning_content"] = reasoning
    return kept


def read_episode(exchanges: list[dict[str, Any]]) -> Episode:
    """Every successful model call of an episode, with its uncompacted request."""
    spec: CompactionSpec | None = None
    tools: list[Any] | None = None
    turns: list[Turn] = []
    for record, messages in zip(exchanges, request_messages(exchanges), strict=True):
        if "tools" in record:
            tools = record["tools"]
        if "compaction_spec" in record:
            spec = CompactionSpec.from_dict(record["compaction_spec"])
        if record.get("status") != 200:
            continue
        usage = (record.get("response") or {}).get("usage") or {}
        turns.append(
            Turn(
                index=int(record.get("index", len(turns))),
                messages=messages,
                tools=tools,
                reply=reply_message(record),
                prompt_tokens=int(usage.get("prompt_tokens") or 0),
                completion_tokens=int(usage.get("completion_tokens") or 0),
                sent_sha256=(record.get("compaction") or {}).get("sent_sha256"),
            )
        )
    return Episode(turns=turns, spec=spec)


def with_read_tool(tools: list[Any] | None, spec: CompactionSpec) -> list[Any] | None:
    """Add the re-read tool to a tool list recorded without it (simulation on old runs)."""
    if tools is None or not spec.rereads:
        return tools
    names = {(t.get("function") or {}).get("name") for t in tools if isinstance(t, dict)}
    return tools if READ_OUTPUT_TOOL in names else [*tools, read_output_tool_schema(spec)]


def compacted_turns(
    episode: Episode, spec: CompactionSpec | None = None, *, verify: bool = True
) -> list[tuple[Turn, list[dict[str, Any]], list[Any] | None]]:
    """(turn, sent messages, sent tools) for every call.

    ``spec`` defaults to the recorded one. A different spec on a recorded compacted episode
    is refused: the agent acted on the recorded context, not on a re-compacted one. On an
    episode recorded without compaction, ``spec`` simulates it (sizing only, no digest).
    """
    recorded = episode.spec
    if spec is None:
        spec = recorded or CompactionSpec()
    elif recorded is not None and recorded.active and spec != recorded:
        raise ValueError("an episode recorded with compaction can only be exported with its spec")
    simulated = recorded is None or not recorded.active
    out = []
    for turn in episode.turns:
        tools = with_read_tool(turn.tools, spec) if simulated else turn.tools
        messages, sent_tools = compact_request(turn.messages, tools, spec)
        if verify and turn.sent_sha256 is not None:
            digest = request_sha256(messages, sent_tools)
            if digest != turn.sent_sha256:
                raise ContextMismatch(
                    f"call {turn.index}: rebuilt context {digest[:12]} != sent {turn.sent_sha256[:12]}"
                )
        out.append((turn, messages, sent_tools))
    return out


def template_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Messages as both vLLM and the trainer feed them to the chat template.

    Text-part lists become the ``"\\n"``-joined string vLLM renders, a null assistant content
    becomes empty, and tool-call arguments stay JSON strings (both sides parse them).
    """
    out = []
    for message in messages:
        message = dict(message)
        content = message.get("content")
        if isinstance(content, list):
            text = content_text(content)
            if text is not None:
                message["content"] = text
        if message.get("role") == "assistant" and message.get("content") is None:
            message["content"] = ""
        out.append(message)
    return out


def turn_rows(
    episode: Episode,
    spec: CompactionSpec | None = None,
    *,
    drop_reasoning: bool = False,
    keep_teacher_addendum: bool = False,
) -> list[dict[str, Any]]:
    rows = []
    for turn, messages, tools in compacted_turns(episode, spec):
        if turn.reply is None:
            continue
        reply = dict(turn.reply)
        if drop_reasoning:
            reply.pop("reasoning_content", None)
        messages = episode.student_messages(messages, keep_teacher_addendum=keep_teacher_addendum)
        prompt = template_messages(messages)
        rows.append(
            {
                "prompt": prompt,
                "completion": template_messages([reply]),
                "tools": tools,
                # prime-rl trains every assistant message a row resolves to unless masked;
                # earlier turns in the prompt were generated from other contexts.
                "message_loss_mask": [0] * len(prompt) + [1],
                "meta": {
                    **episode.meta,
                    "call": turn.index,
                    "server_prompt_tokens": turn.prompt_tokens,
                    "server_completion_tokens": turn.completion_tokens,
                },
            }
        )
    return rows


def episode_row(
    episode: Episode,
    spec: CompactionSpec | None = None,
    *,
    drop_reasoning: bool = False,
    keep_teacher_addendum: bool = False,
) -> dict[str, Any] | None:
    spec = spec or episode.spec or CompactionSpec()
    if spec.keep_last_turns is not None:
        raise ValueError("whole-episode samples are not faithful under history stubbing")
    turns = compacted_turns(episode, spec)
    if not turns or turns[-1][0].reply is None:
        return None
    last, messages, tools = turns[-1]
    reply = dict(last.reply or {})
    messages = episode.student_messages(messages, keep_teacher_addendum=keep_teacher_addendum)
    conversation = [*messages, reply]
    if drop_reasoning:
        conversation = [
            {k: v for k, v in m.items() if k != "reasoning_content"} for m in conversation
        ]
    return {
        "messages": template_messages(conversation),
        "tools": tools,
        "meta": {**episode.meta, "calls": len(turns)},
    }


def load_recorded_episode(episode_dir: Path) -> Episode:
    episode = read_episode(load_exchanges(episode_dir / "agent" / "exchanges.jsonl"))
    row_path = episode_dir / "episode.json"
    if row_path.is_file():
        row = json.loads(row_path.read_text())
        episode.meta = {
            key: row.get(key)
            for key in ("task", "attempt", "track", "stratum", "split", "model", "label")
        }
        episode.meta["code_reward"] = row.get("code_reward")
        addendum = row.get("teacher_addendum") or {}
        episode.teacher_addendum = addendum.get("text") or None
        episode.meta["teacher_addendum_sha256"] = addendum.get("sha256")
    return episode


__all__ = [
    "ContextMismatch",
    "Episode",
    "Turn",
    "compacted_turns",
    "episode_row",
    "load_recorded_episode",
    "read_episode",
    "reply_message",
    "template_messages",
    "turn_rows",
    "with_read_tool",
]
