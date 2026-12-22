"""The frontier-policy proxy: Gemini thought signatures survive the SDK's history rebuild, the
per-episode and total caps refuse before spending, and metering prices cached input apart."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx
import pytest

from scripts.policy_proxy import BudgetRefused, Prices, Proxy


def _proxy(tmp_path: Path, *, total_cap: float = 25.0, episode_cap: float = 5.0) -> Proxy:
    gemini_env = tmp_path / "gemini.env"
    gemini_env.write_text("GEMINI_API_KEY=k-test\n")
    args = argparse.Namespace(
        gemini_env=gemini_env,
        gemini_model="gemini-4-carbon",
        gemini_prices=(4.0, 0.2, 20.0),
        foundry_env=None,
        foundry_deployment="dep",
        foundry_prices=(2.0, 0.1, 10.0),
        foundry_api="responses",
        foundry_reasoning_effort=None,
        ledger=tmp_path / "ledger.jsonl",
        total_cap=total_cap,
        episode_cap=episode_cap,
    )
    return Proxy(args)


def _reply(call_id: str, signature: str | None) -> dict:
    call = {"id": call_id, "type": "function", "function": {"name": "get_case", "arguments": "{}"}}
    if signature is not None:
        call["extra_content"] = {"google": {"thought_signature": signature}}
    return {
        "model": "gemini-4-carbon",
        "choices": [{"message": {"role": "assistant", "tool_calls": [call]}}],
        "usage": {
            "prompt_tokens": 1_000_000,
            "completion_tokens": 10_000,
            "total_tokens": 1_010_000,
            "prompt_tokens_details": {"cached_tokens": 900_000},
        },
    }


def test_signature_is_stripped_from_the_reply_and_reattached_on_replay(tmp_path: Path) -> None:
    proxy = _proxy(tmp_path)
    sent: list[dict] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=_reply("call-1", "sig-1"))

    proxy.client = httpx.Client(transport=httpx.MockTransport(upstream))
    gemini = proxy.upstreams["gemini"]
    first = {"messages": [{"role": "user", "content": "go"}]}
    proxy.admit(gemini, first, 100)
    reply = proxy.forward(gemini, first).json()
    proxy.meter(gemini, 200, reply, 0.1)
    assert "extra_content" not in reply["choices"][0]["message"]["tool_calls"][0]

    # the SDK rebuilds the assistant turn without the unknown field
    replay = {
        "messages": [
            {"role": "user", "content": "go"},
            {"role": "assistant", "tool_calls": [{"id": "call-1", "type": "function",
                                                   "function": {"name": "get_case", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "call-1", "content": "{}"},
        ]
    }  # fmt: skip
    proxy.admit(gemini, replay, 100)
    proxy.forward(gemini, replay)
    assert sent[1]["messages"][1]["tool_calls"][0]["extra_content"] == {
        "google": {"thought_signature": "sig-1"}
    }
    assert sent[1]["model"] == "gemini-4-carbon"


def test_cached_input_is_priced_apart_and_unreported_thinking_is_billed(tmp_path: Path) -> None:
    assert Prices(4.0, 0.2, 20.0).cost(1_000_000, 900_000, 10_000) == pytest.approx(
        0.4 + 0.18 + 0.2
    )
    proxy = _proxy(tmp_path)
    reply = _reply("c", None)
    reply["usage"]["total_tokens"] += 5_000  # thinking counted in total_tokens only
    row = proxy.meter(proxy.upstreams["gemini"], 200, reply, 0.1)
    assert row["unreported_output_tokens"] == 5_000
    assert row["cost"] == pytest.approx(0.78 + 0.1)


def test_episode_cap_refuses_and_a_fresh_history_starts_a_new_episode(tmp_path: Path) -> None:
    proxy = _proxy(tmp_path, episode_cap=1.0)
    gemini = proxy.upstreams["gemini"]
    start = {"messages": [{"role": "user", "content": "go"}]}
    proxy.admit(gemini, start, 100)
    proxy.meter(gemini, 200, _reply("c", None), 0.1)  # $0.78
    later = {"messages": [{"role": "user", "content": "go"}, {"role": "assistant", "content": "x"}]}
    with pytest.raises(BudgetRefused, match="per-episode cap"):
        proxy.admit(gemini, later, 90_000)  # 30k tokens + 8k output guess pushes past $1
    proxy.admit(gemini, start, 100)  # next episode: the episode spend resets
    assert gemini.episode == 2 and gemini.episode_cost == 0.0


def test_total_cap_survives_a_restart(tmp_path: Path) -> None:
    proxy = _proxy(tmp_path, total_cap=1.0, episode_cap=5.0)
    gemini = proxy.upstreams["gemini"]
    proxy.admit(gemini, {"messages": []}, 100)
    proxy.meter(gemini, 200, _reply("c", None), 0.1)  # $0.78
    restarted = _proxy(tmp_path, total_cap=1.0, episode_cap=5.0)
    assert restarted.total == pytest.approx(0.78)
    with pytest.raises(BudgetRefused, match="total"):
        restarted.admit(restarted.upstreams["gemini"], {"messages": []}, 90_000)
