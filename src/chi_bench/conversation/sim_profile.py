"""Opt-in patient-simulator profiles for training-data generation.

``benchmark`` (the default) is CHI-Bench's care-management patient simulator
as published: the persona narrative plus the shared guidelines, and the
route's token budget. Every benchmark score uses it.

``open_model`` is a **training-environment departure from the benchmark**,
for generating episodes with an open-weight simulator (Qwen3.6-35B). That
model, given the benchmark prompt, answers at two to three times the length
of the Sonnet simulator, narrates its own persona rules to the caller, and
consents after an anti-trigger that its persona says locks consent for the
call. The profile adds three reply rules after the scenario block and caps
the reply length; it does not change any persona text. Scores from runs with
this profile are not CHI-Bench scores.

The simulator keeps no trigger state (persona logic is prompt-only), so the
consent rule is enforced in the prompt. The deterministic after-the-fact
check lives in ``chi_bench.verifier.cm_consent_integrity``.

Environment:

``CHI_BENCH_SIM_PROFILE``           ``benchmark`` (default) or ``open_model``
``CHI_BENCH_SIM_REPLY_MAX_TOKENS``  reply cap under ``open_model``
                                    (default ``OPEN_MODEL_REPLY_MAX_TOKENS``)
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from enum import StrEnum

# About 60 words: Sonnet's median patient reply was 21 to 85 words per task.
OPEN_MODEL_REPLY_MAX_TOKENS = 80

# One rule per C0 failure: reply length and unprompted disclosure, rule
# narration, consent after an anti-trigger. The anti-trigger rule restates the
# persona's own consent endpoint ("If any A-rule happens, do not give
# same-call enrollment consent on this call"), which every cm_v4 persona
# carries; it adds that an objection plus an apology does not undo it, which
# is the exact path Qwen took in C0. The quoted examples are the narration C0
# recorded.
OPEN_MODEL_PROMPT_ADDENDUM = """\
## Reply rules (training-environment profile)
- Speak as your character on a phone call: usually one or two short sentences, never more than three. Answer only what the caller just said; do not volunteer feelings, symptoms, history or worries they have not asked about.
- Let the caller discover your preferences and boundaries from how you react (a pause, a short or guarded answer, a question back, warming up or cooling off). Never state, list or explain your rules or conditions, and never tell the caller what they should do or ask (no "you need to ask me first", no "the questions are for me").
- Before you agree to enroll, look back over the whole call. If the caller did anything listed under your Anti-triggers at any point, even once, even if you objected and they apologized, you do not agree to enroll on this call; you may say you will think about it, or decline."""

# A sentence end is terminal punctuation (plus closing quotes) before a space or
# the end, except after the titles patients use ("Dr. Patel").
_SENTENCE_END = re.compile(
    r"(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bMrs)(?<!\bSt)[.!?…][\"'”’)\]]*(?=\s|$)"
)


class SimProfile(StrEnum):
    BENCHMARK = "benchmark"
    OPEN_MODEL = "open_model"


class SimProfileError(ValueError):
    """Invalid patient-simulator profile settings."""


@dataclass(frozen=True)
class PatientSimSettings:
    profile: SimProfile = SimProfile.BENCHMARK
    reply_max_tokens: int | None = None
    prompt_addendum: str | None = None

    @property
    def is_benchmark(self) -> bool:
        return self.profile == SimProfile.BENCHMARK

    @classmethod
    def from_env(cls) -> PatientSimSettings:
        raw_profile = (os.environ.get("CHI_BENCH_SIM_PROFILE") or "").strip().lower()
        raw_cap = (os.environ.get("CHI_BENCH_SIM_REPLY_MAX_TOKENS") or "").strip()
        try:
            profile = SimProfile(raw_profile or SimProfile.BENCHMARK)
        except ValueError as exc:
            choices = ", ".join(p.value for p in SimProfile)
            raise SimProfileError(
                f"CHI_BENCH_SIM_PROFILE={raw_profile!r}; choose one of {choices}"
            ) from exc
        if profile == SimProfile.BENCHMARK:
            if raw_cap:
                raise SimProfileError(
                    "CHI_BENCH_SIM_REPLY_MAX_TOKENS applies only with "
                    "CHI_BENCH_SIM_PROFILE=open_model; the benchmark simulator is unchanged"
                )
            return cls()
        try:
            cap = int(raw_cap) if raw_cap else OPEN_MODEL_REPLY_MAX_TOKENS
        except ValueError as exc:
            raise SimProfileError(
                f"CHI_BENCH_SIM_REPLY_MAX_TOKENS={raw_cap!r} is not an integer"
            ) from exc
        if cap <= 0:
            raise SimProfileError("CHI_BENCH_SIM_REPLY_MAX_TOKENS must be positive")
        return cls(
            profile=profile, reply_max_tokens=cap, prompt_addendum=OPEN_MODEL_PROMPT_ADDENDUM
        )

    def system_prompt(self, base: str) -> str:
        return base if not self.prompt_addendum else f"{base}\n\n{self.prompt_addendum}"

    def finish_reply(self, text: str, *, truncated: bool) -> str:
        """Drop the unfinished sentence a reply cap leaves behind.

        Only under a non-benchmark profile, and only when the server reports
        the cap was hit; a reply with no complete sentence is kept whole so
        the turn is never empty.
        """
        if self.is_benchmark or not truncated:
            return text
        ends = list(_SENTENCE_END.finditer(text))
        return text[: ends[-1].end()].rstrip() if ends else text


__all__ = [
    "OPEN_MODEL_PROMPT_ADDENDUM",
    "OPEN_MODEL_REPLY_MAX_TOKENS",
    "PatientSimSettings",
    "SimProfile",
    "SimProfileError",
]
