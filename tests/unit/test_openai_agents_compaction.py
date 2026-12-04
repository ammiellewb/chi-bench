"""Context compaction: the runner's wire transform and the SFT exporter's rebuild agree."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import httpx
import pytest

from chi_bench.experiment.agents.openai_agents_compaction import (
    READ_OUTPUT_TOOL,
    CompactionSpec,
    ToolOutputStore,
    compact_messages,
    compact_tools,
    read_output_page,
    stage_menu,
    with_teacher_addendum,
)
from chi_bench.experiment.agents.openai_agents_runner import build_openai_client
from chi_bench.experiment.episodes import load_exchanges
from chi_bench.experiment.sft_export import (
    ContextMismatch,
    compacted_turns,
    episode_row,
    read_episode,
    turn_rows,
)


def _call(call_id: str, name: str, **arguments: Any) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def _history(*turns: list[tuple[str, str, str]]) -> list[dict[str, Any]]:
    """System + user, then per turn an assistant message with calls and their results."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
    ]
    for turn in turns:
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [_call(cid, name, q=cid) for cid, name, _ in turn],
            }
        )
        messages += [{"role": "tool", "tool_call_id": cid, "content": out} for cid, _, out in turn]
    return messages


BIG = "x" * 1000


def test_inactive_spec_leaves_the_request_untouched() -> None:
    messages = _history([("c1", "a", [{"type": "text", "text": BIG}])])  # type: ignore[list-item]
    tools = [{"type": "function", "function": {"name": "a", "description": "d\n\nArgs: x"}}]
    assert compact_messages(messages, CompactionSpec()) is messages
    assert compact_tools(tools, CompactionSpec()) is tools


def test_stubbing_keeps_whole_recent_turns_and_short_outputs() -> None:
    messages = _history(
        [("c1", "read", BIG), ("c2", "read", BIG)],
        [("c3", "read", "short")],
        [("c4", "read", BIG)],
        [("c5", "read", BIG), ("c6", "read", BIG)],
    )
    before = copy.deepcopy(messages)
    out = compact_messages(messages, CompactionSpec(keep_last_turns=2))
    assert messages == before  # the SDK's history is never modified
    content = {m["tool_call_id"]: m["content"] for m in out if m["role"] == "tool"}
    assert content["c1"].startswith("[Earlier tool result removed") and '"c1"' in content["c1"]
    assert content["c2"].startswith("[Earlier tool result removed")
    assert content["c3"] == "short"  # older than the window, but shorter than a stub
    # The last two tool-calling turns stay verbatim, including every parallel call.
    assert content["c4"] == content["c5"] == content["c6"] == BIG
    assert 'read({"q":"c1"}) returned 1000 characters' in content["c1"]


def test_cap_marker_offset_resumes_exactly_where_the_head_stops() -> None:
    text = "".join(f"line {i:04d} " + "y" * 40 + "\n" for i in range(400))
    messages = _history([("c1", "chart", [{"type": "text", "text": text}])])  # type: ignore[list-item]
    spec = CompactionSpec(output_cap=2000)
    shown = compact_messages(messages, spec)[-1]["content"]
    head, marker = shown.split("\n[Tool output truncated", 1)
    offset = int(re.search(r"offset (\d+)", marker).group(1))  # type: ignore[union-attr]
    assert len(head) == offset <= 2000 and head.endswith("y" * 40 + "\n")  # cut at a line break
    store = ToolOutputStore()
    store.observe(messages)
    pages, cursor = [], offset
    while True:
        page = read_output_page(store, "c1", cursor, 2000)
        body = page.split("\n", 1)[1].rsplit("\n[", 1)[0]
        pages.append(body)
        cursor += len(body)
        if page.endswith("[End of output.]"):
            break
    assert text[:offset] + "".join(pages) == text
    assert read_output_page(store, "nope", 0, 10).startswith("ERROR")


def test_reread_output_is_never_capped_again() -> None:
    page = "z" * 5000
    messages = _history([("c1", READ_OUTPUT_TOOL, page)])
    assert compact_messages(messages, CompactionSpec(output_cap=2000))[-1]["content"] == page


def test_text_parts_are_joined_as_vllm_renders_them() -> None:
    parts = [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
    messages = _history([("c1", "t", parts)])  # type: ignore[list-item]
    out = compact_messages(messages, CompactionSpec(output_cap=100))
    assert out[-1]["content"] == "a\nb"


def test_schema_trim_is_lossless_for_arguments() -> None:
    tool = {
        "type": "function",
        "function": {
            "name": "save",
            "description": "Save the thing.\n\nArgs:\n    case_id: the case.\n",
            "strict": False,
            "parameters": {
                "title": "saveArguments",
                "type": "object",
                "properties": {
                    "title": {"title": "Title", "type": "string"},
                    "note": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
                    "item": {"anyOf": [{"$ref": "#/$defs/Item"}, {"type": "null"}]},
                },
                "required": ["title"],
            },
        },
    }
    (trimmed,) = compact_tools([tool], CompactionSpec(trim_schemas=True))  # type: ignore[misc]
    function = trimmed["function"]
    assert function["description"] == "Save the thing." and "strict" not in function
    params = function["parameters"]
    assert "title" not in params and params["properties"]["title"] == {"type": "string"}
    assert params["properties"]["note"] == {"type": ["string", "null"]}
    assert "anyOf" in params["properties"]["item"]  # a $ref stays a union
    assert params["required"] == ["title"]


def test_menu_keeps_listed_tools_and_always_the_reread_tool() -> None:
    spec = CompactionSpec(tool_menu=("a",), keep_last_turns=2)
    assert spec.tool_menu == ("a", READ_OUTPUT_TOOL)
    tools = [{"type": "function", "function": {"name": n}} for n in ("a", "b", READ_OUTPUT_TOOL)]
    names = [t["function"]["name"] for t in compact_tools(tools, spec) or []]
    assert names == ["a", READ_OUTPUT_TOOL]
    assert "payer_intake_hub__save_auth_header" not in stage_menu("nurse_review")
    assert "payer_letter_center__generate_pend" in stage_menu("mdreview")
    assert stage_menu("hard") == stage_menu("low")


# ── inference vs training: one SDK run against a fake vLLM ──────────────


def _completion(message: dict[str, Any], prompt_tokens: int) -> dict[str, Any]:
    return {
        "id": "cmpl",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 1, "total_tokens": 1},
    }


async def test_exporter_rebuilds_every_sent_context_byte_for_byte(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agents = pytest.importorskip("agents")
    monkeypatch.setenv("OPENAI_API_KEY", "EMPTY")
    from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel

    from chi_bench.experiment.agents.openai_agents_local_tools import build_local_tools

    chart = tmp_path / "chart.txt"
    chart.write_text("".join(f"row {i}: " + "v" * 60 + "\n" for i in range(300)))
    small = tmp_path / "small.txt"
    small.write_text("ok\n")
    spec = CompactionSpec(output_cap=3000, keep_last_turns=1, trim_schemas=True)
    sent: list[dict[str, Any]] = []

    def vllm(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sent.append(body)
        step = len(sent)
        last = body["messages"][-1]["content"] if body["messages"] else ""
        if step == 1:
            reply = {"role": "assistant", "content": "", "tool_calls": [
                _call("r1", "local-fs-read", path=str(chart))]}  # fmt: skip
        elif step == 2:
            offset = int(re.search(r"offset (\d+)", last).group(1))
            reply = {"role": "assistant", "content": "", "tool_calls": [
                _call("r2", READ_OUTPUT_TOOL, output_id="r1", offset=offset)]}  # fmt: skip
        elif step == 3:
            reply = {"role": "assistant", "content": "", "tool_calls": [
                _call("r3", "local-fs-read", path=str(small))]}  # fmt: skip
        else:
            reply = {"role": "assistant", "content": "done"}
        return httpx.Response(200, json=_completion(reply, prompt_tokens=10 * step))

    log = tmp_path / "exchanges.jsonl"
    store = ToolOutputStore()
    client = build_openai_client(
        exchange_log=log, spec=spec, store=store, inner_transport=httpx.MockTransport(vllm)
    )
    tools = build_local_tools(tmp_path, read_output=(store, spec))
    addendum = "Read every document before judging.\n1. Teacher-only guidance."
    agent = agents.Agent(
        name="t",
        instructions=with_teacher_addendum("sys", addendum),
        tools=tools,
        model=OpenAIChatCompletionsModel(model="m", openai_client=client),
    )
    result = await agents.Runner.run(
        agent, input="go", max_turns=6, run_config=agents.RunConfig(tracing_disabled=True)
    )
    assert result.final_output == "done" and len(sent) == 4

    # What the model saw: a capped chart, the next page on request, then a stub.
    assert "[Tool output truncated" in sent[1]["messages"][-1]["content"]
    assert sent[2]["messages"][-1]["content"].startswith("[Output r1, characters")
    chart_now = [m for m in sent[3]["messages"] if m.get("tool_call_id") == "r1"][0]
    assert chart_now["content"].startswith("[Earlier tool result removed")
    tool_names = {t["function"]["name"] for t in sent[0]["tools"]}
    assert READ_OUTPUT_TOOL in tool_names

    exchanges = load_exchanges(log)
    assert exchanges[0]["compaction_spec"] == spec.to_dict()
    # The log keeps the SDK's full chart text; the export reproduces each sent request.
    raw_chart = [m for m in exchanges[1]["messages"] if m.get("role") == "tool"][0]
    assert "[Tool output truncated" not in json.dumps(raw_chart)
    episode = read_episode(exchanges)
    rebuilt = compacted_turns(episode)
    assert len(rebuilt) == 4
    for (_turn, messages, tools_sent), body in zip(rebuilt, sent, strict=True):
        assert json.dumps(messages, sort_keys=True) == json.dumps(body["messages"], sort_keys=True)
        assert json.dumps(tools_sent, sort_keys=True) == json.dumps(body["tools"], sort_keys=True)
    rows = turn_rows(episode)
    assert [r["completion"][0].get("content") for r in rows][-1] == "done"

    # The teacher saw the addendum (and the digests above cover it); the student's samples
    # drop exactly that suffix, unless asked to keep it, and a different text is refused.
    assert sent[0]["messages"][0]["content"] == f"sys\n\n{addendum}"
    episode.teacher_addendum = addendum
    assert {r["prompt"][0]["content"] for r in turn_rows(episode)} == {"sys"}
    kept = turn_rows(episode, keep_teacher_addendum=True)
    assert kept[0]["prompt"][0]["content"] == f"sys\n\n{addendum}"
    episode.teacher_addendum = "Something else."
    with pytest.raises(ValueError, match="teacher addendum"):
        turn_rows(episode)
    episode.teacher_addendum = None
    with pytest.raises(ValueError, match="stubbing"):
        episode_row(episode)
    with pytest.raises(ValueError, match="its spec"):
        compacted_turns(episode, CompactionSpec(output_cap=100))

    # A one-character drift in what the model was shown is caught.
    tampered = copy.deepcopy(exchanges)
    for message in tampered[1]["messages"]:
        if message.get("role") == "tool":
            message["content"] = [{"type": "text", "text": "R" + chart.read_text()[1:]}]
    with pytest.raises(ContextMismatch):
        compacted_turns(read_episode(tampered))


async def test_no_compaction_and_no_log_keeps_the_sdk_default_client(tmp_path: Path) -> None:
    assert (
        build_openai_client(exchange_log=None, spec=CompactionSpec(), store=ToolOutputStore())
        is None
    )


def test_search_finds_the_needle_a_cap_hides_and_the_markers_say_so() -> None:
    queue = "".join(
        f'  "case_id": "CASE-{i:04d}",\n  "procedure": "{"shoulder arthroscopy" if i == 230 else "cataract"}",\n'
        for i in range(400)
    )
    messages = _history([("c1", "payer_intake_hub__list_intake_queue", queue)])
    plain = compact_messages(messages, CompactionSpec(output_cap=2000))[-1]["content"]
    searchable = compact_messages(messages, CompactionSpec(output_cap=2000, search=True))
    assert "pattern" not in plain and "or with a pattern" in searchable[-1]["content"]
    assert "shoulder" not in searchable[-1]["content"]  # the needle is past the cap
    store = ToolOutputStore()
    store.observe(messages)
    found = read_output_page(store, "c1", 0, 2000, pattern="rotator|SHOULDER")
    assert found.startswith('[Output c1: 1 line(s) match "rotator|SHOULDER"')
    assert "0 line(s)" in read_output_page(store, "c1", 0, 2000, pattern="(shoulder")  # no re.error
    offset = int(found.split("\n")[1].split(":")[0].lstrip("@"))
    assert queue[offset:].startswith('  "procedure": "shoulder arthroscopy"')
    stub = compact_messages(
        _history([("c1", "read", BIG)], [("c2", "read", BIG)]),
        CompactionSpec(keep_last_turns=1, search=True),
    )
    assert "or with a pattern" in [m for m in stub if m.get("tool_call_id") == "c1"][0]["content"]
