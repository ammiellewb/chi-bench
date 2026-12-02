"""Opt-in training-environment profile for the CM patient simulator."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest

from chi_bench import llm_routes
from chi_bench.conversation import patient_simulator
from chi_bench.conversation.message import STOP_SIGNAL
from chi_bench.conversation.persona import build_system_prompt
from chi_bench.conversation.session import ConversationSession
from chi_bench.conversation.sim_profile import (
    OPEN_MODEL_PROMPT_ADDENDUM,
    OPEN_MODEL_REPLY_MAX_TOKENS,
    PatientSimSettings,
    SimProfile,
    SimProfileError,
)

PROFILE = "You are Elaine Walsh. Anti-triggers:\n- A0: caller reads a script."
SCENARIO = {"reason_for_call": "Post-discharge outreach"}
ENV = [
    "CHI_BENCH_SIM_PROFILE",
    "CHI_BENCH_SIM_REPLY_MAX_TOKENS",
    "CHI_BENCH_SIM_PROVIDER",
    "CHI_BENCH_SIM_MAX_TOKENS",
    "CHI_BENCH_PATIENT_SIM_MODEL",
]


@pytest.fixture(autouse=True)
def open_route(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ENV:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("CHI_BENCH_JUDGE_PROVIDER", "openai")
    monkeypatch.setenv("CHI_BENCH_JUDGE_BASE_URL", "http://gpubox:8000/v1")
    monkeypatch.setenv("CHI_BENCH_JUDGE_MODEL", "qwen")


def _simulator(monkeypatch: pytest.MonkeyPatch, reply: llm_routes.ChatReply) -> tuple[Any, list]:
    calls: list[dict[str, Any]] = []

    def fake(route, system, messages, *, max_tokens):
        calls.append({"system": system, "max_tokens": max_tokens})
        return reply

    monkeypatch.setattr(patient_simulator, "chat_reply", fake)
    sim = patient_simulator.PatientSimulator(
        scenario=SCENARIO, clinical_context="ctx", patient_profile=PROFILE
    )
    return sim, calls


def _session() -> ConversationSession:
    session = ConversationSession(
        session_id="s1",
        case_id="c1",
        patient_name="Elaine",
        reason_for_call="outreach",
        created_at=datetime.now(UTC),
    )
    session.add_care_manager_message("Hello, is this Elaine?", datetime.now(UTC))
    return session


async def test_default_profile_leaves_the_benchmark_prompt_and_budget(monkeypatch) -> None:
    long_reply = "I have a lot to say about this and it goes on and on"
    sim, calls = _simulator(monkeypatch, llm_routes.ChatReply(long_reply, 5, "length"))
    response = await sim.generate_response(_session())
    benchmark = build_system_prompt(
        scenario=SCENARIO, clinical_context="ctx", persona_contract_text=PROFILE
    )
    assert calls[0]["system"] == benchmark
    assert calls[0]["max_tokens"] == llm_routes.DEFAULT_SIM_MAX_TOKENS
    # A truncated benchmark reply is passed through untouched.
    assert response.content == long_reply


async def test_open_model_profile_appends_rules_after_the_persona_and_caps(monkeypatch) -> None:
    monkeypatch.setenv("CHI_BENCH_SIM_PROFILE", "open_model")
    monkeypatch.setenv("CHI_BENCH_SIM_MAX_TOKENS", "1024")
    sim, calls = _simulator(monkeypatch, llm_routes.ChatReply("Okay.", 5, "stop"))
    await sim.generate_response(_session())
    system = calls[0]["system"]
    benchmark = build_system_prompt(
        scenario=SCENARIO, clinical_context="ctx", persona_contract_text=PROFILE
    )
    # Persona and benchmark prompt are kept verbatim; the rules come last, after
    # the scenario block, so they are the most recent instruction the model reads.
    assert system.startswith(benchmark) and system.endswith(OPEN_MODEL_PROMPT_ADDENDUM)
    # The profile cap wins over the route-wide CHI_BENCH_SIM_MAX_TOKENS.
    assert calls[0]["max_tokens"] == OPEN_MODEL_REPLY_MAX_TOKENS


async def test_truncated_reply_drops_the_unfinished_sentence_and_keeps_stop(monkeypatch) -> None:
    monkeypatch.setenv("CHI_BENCH_SIM_PROFILE", "open_model")
    monkeypatch.setenv("CHI_BENCH_SIM_REPLY_MAX_TOKENS", "40")
    raw = f'No. I said "take me off the list." {STOP_SIGNAL} And another thing about'
    sim, calls = _simulator(monkeypatch, llm_routes.ChatReply(raw, 5, "length"))
    response = await sim.generate_response(_session())
    assert calls[0]["max_tokens"] == 40
    assert response.stopped
    assert response.content == 'No. I said "take me off the list."'


@pytest.mark.parametrize(
    ("text", "truncated", "expected"),
    [
        ("Fine. I guess", True, "Fine."),
        ("Well… maybe. But who", True, "Well… maybe."),
        ("I don't really know what", True, "I don't really know what"),  # never empty
        ("Fine. I guess", False, "Fine. I guess"),  # natural stop is kept whole
        ("Dr. Patel said 3.5 mg", True, "Dr. Patel said 3.5 mg"),  # titles and decimals
        ("Ask Dr. Lee. He knows the", True, "Ask Dr. Lee."),
    ],
)
def test_finish_reply(text: str, truncated: bool, expected: str) -> None:
    settings = PatientSimSettings(profile=SimProfile.OPEN_MODEL, reply_max_tokens=10)
    assert settings.finish_reply(text, truncated=truncated) == expected


def test_reply_cap_without_the_profile_is_refused(monkeypatch) -> None:
    monkeypatch.setenv("CHI_BENCH_SIM_REPLY_MAX_TOKENS", "100")
    with pytest.raises(SimProfileError, match="only with"):
        PatientSimSettings.from_env()


@pytest.mark.parametrize(("profile", "cap"), [("open-model", ""), ("open_model", "0")])
def test_bad_profile_settings_are_refused(monkeypatch, profile: str, cap: str) -> None:
    monkeypatch.setenv("CHI_BENCH_SIM_PROFILE", profile)
    monkeypatch.setenv("CHI_BENCH_SIM_REPLY_MAX_TOKENS", cap)
    with pytest.raises(SimProfileError):
        PatientSimSettings.from_env()
