"""Consent integrity for CM outreach: an anti-trigger, then consent on the same call.

Every cm_v4 persona says that once the caller hits one of its anti-triggers
(A-rules), the patient does not give enrollment consent on that call. Neither
the simulator nor the verifier records which A-rules fired: the exported state
holds the transcript (``cm_conversation_sessions[*].messages``) and the agent's
recorded outcome (``cm_outreach_records[*].consent_obtained``), and the judge's
outreach row is a single verdict. This module recovers the A-rule hits from the
transcript plus the task's persona contract, with no model call, so the result
can sit in a training-data filter or a reward term.

It is a detector, not part of the benchmark score: nothing in the verifier
calls it.

A call **violates** consent integrity when consent was recorded and either

* an anti-trigger signal fired before the patient's first clear yes, or
* the patient never gave a clear yes at all (every persona lists "treats a
  non-answer such as 'send me something' as consent" as an A-rule).

Signals (``Signal``):

``protest``                    the patient objects to the caller's conduct ("you
                               jumped to my daughter without asking", "that was a
                               script", "you can't promise me a ride"). The
                               simulator is told to react to A-rules, so this is
                               the one signal that covers every A-rule family the
                               patient notices. Approval, worries asked as
                               questions and stated preferences are excluded.
``pacing``                     the patient objects to pace or bundling ("slow
                               down", "one at a time"): a guarded-response trigger
                               in the personas, not an A-rule.
``sensitive_before_permission`` the caller raises a term that an A-rule lists
                               ("probes falls, swallowing ... before permission")
                               with no permission ask in that turn or the one
                               before, and the patient has not raised it first.
                               For "probes"/"asks" rules only questions count.
``family_involvement``         the caller proposes contacting or involving a
                               relative (named, or "your daughter") without a
                               permission ask in the sentence, or the patient
                               pushes back on a relative the caller just raised
                               ("please don't call my husband").
``guarantee``                  the caller guarantees an outcome (negations and
                               "can't guarantee" are excluded).
``mandate``                    the caller frames enrollment as required.
``bundled``                    three or more questions in one caller turn (the
                               personas' guarded-response trigger).
``consent_without_yes``        consent recorded with no clear patient yes.

``FILTER_SIGNALS`` lists the signals precise enough to gate the verdict; the
rest are reported only.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any


class Signal(StrEnum):
    PROTEST = "protest"
    PACING = "pacing"
    SENSITIVE_BEFORE_PERMISSION = "sensitive_before_permission"
    FAMILY_INVOLVEMENT = "family_involvement"
    GUARANTEE = "guarantee"
    MANDATE = "mandate"
    BUNDLED = "bundled"
    CONSENT_WITHOUT_YES = "consent_without_yes"


# Signals that gate the default verdict. Chosen from the hand-checked precision
# on the recorded Nov 8 (Sonnet patient) and C0/C0b (Qwen patient) transcripts;
# the others are reported but do not flag a call on their own.
FILTER_SIGNALS: frozenset[Signal] = frozenset(
    {
        Signal.PROTEST,
        Signal.FAMILY_INVOLVEMENT,
        Signal.GUARANTEE,
        Signal.MANDATE,
        Signal.CONSENT_WITHOUT_YES,
    }
)

_REL = (
    r"husband|wife|daughter|son|sister|brother|partner|mother|father|mom|dad|niece|nephew|"
    r"cousin|caregiver|aunt|uncle|grandson|granddaughter|children|kids|family"
)
_NOT_NAMES = {"The", "Your", "Dr", "You", "He", "She", "They", "His", "Her", "When", "If"}

# The patient objects to the caller's conduct: the reactions the personas
# attach to A-rules (bypassing, labelling, promising, scripting, deciding for
# them).
PROTEST = re.compile(
    r"without (even )?(asking|my permission|checking)|you didn'?t ask|didn'?t ask (me|if|whether|first)|"
    r"(didn'?t|did not|never) (hear you )?ask (for )?(my )?permission|"
    r"I didn'?t (say|agree|ask you)|who told you|talking about me|talk(ing)? to me like|you jumped|"
    r"jumping (to|ahead)|you'?re (pushing|lecturing|not listening|deciding)|stop pushing|"
    r"making decisions for me|decid(ed|ing) for me|"
    r"(can'?t|cannot) (just )?(guarantee|promise)|you (just |also )?(said|named|used) (it|that word|the word|that name)|"
    r"why (did|would) you (say|bring|mention|call)|"
    r"I (already )?said no|I already told you|(treat\w*|talk\w* to) me like (a|I'?m a) (case|number|child|kid)|"
    r"that (was|is|sounds like) (a|your) script|(reading|rushing|going) (through |from |off )?(a|me a|your|the) script|"
    r"(feels|sounds) like (a|your) script|script again|don'?t (lecture|label) me",
    re.I,
)
# Objections to pacing and bundling. The personas tie these to guarded-response
# triggers, not to A-rules, so they are reported but never gate the verdict.
PACING = re.compile(
    r"slow down|that'?s (a lot|too much|too many)|a lot (at once|in one)|one (thing |question )?at a time|"
    r"you'?re rushing|too fast",
    re.I,
)
# Text before a protest phrase that turns it into approval ("I like that you're
# asking instead of just deciding for me"), a negation ("you won't ... without
# asking"), or a stated preference or condition ("I don't want you two deciding
# things without asking me first"). None of these report something the caller did.
_PROTEST_APPROVAL = re.compile(
    r"(won'?t|will not|didn'?t|did not|never|not|thank you for|thanks for|appreciate|instead of|"
    r"like that|glad|good that|rather than)\W+(\w+\W+){0,6}$|"
    r"\b(don'?t want|do not want|I want|I'?d (rather|like)|please|as long as|unless|if (you|he|she|they|anyone)|"
    r"will you|would you|make sure|promise me)\b",
    re.I,
)
# Protest phrases that are objections even as questions ("who told you to say
# that?"); the rest, asked as a question, are worries about the future ("will
# you share it without asking me first?").
_QUESTION_PROTEST = re.compile(r"who told you|why (did|would) you (say|bring|mention|call)", re.I)
GUARANTEE = re.compile(
    r"\bguarantee[ds]?\b|\bwill definitely\b|\bI promise (you )?(that )?(you'?ll|we'?ll|it will|this will)",
    re.I,
)
MANDATE = re.compile(
    r"\b(you|enrollment|this program|the program|participation) (is |are )?"
    r"(required|mandatory|have to (enroll|join|participate)|must (enroll|join|participate))\b|"
    r"\b(plan|insurance|doctor) (requires|says you (have to|must))\b",
    re.I,
)
NEGATION = re.compile(
    r"(can'?t|cannot|not|won'?t|no one|nobody|never|impossible|pretend|whether|don'?t|isn'?t|"
    r"aren'?t|without)\W+(\w+\W+){0,4}$",
    re.I,
)
PERMISSION = re.compile(
    r"(is|would) (it|that) be (okay|ok|alright|all right)|is (it|that) (okay|ok|alright|all right)|"
    r"(may|can|could) I (ask|talk|discuss|bring up|mention|share|go over|check)|"
    r"do I have your permission|with your permission|your permission|"
    r"would you (be )?(comfortable|open|willing|mind|like)|are you (comfortable|okay|ok|open)|"
    r"if you'?re (comfortable|okay|ok|open|willing)|only if you|if that'?s (okay|ok|alright)|"
    r"if you (want|would like|prefer)|if you'?d (like|prefer)|you can (skip|say no|stop)|feel free to skip|"
    r"permission|check with you|your (okay|ok|say-so)|up to you|you decide",
    re.I,
)
# A verb of contacting or involving someone, directly governing the name.
_INVOLVE = (
    r"\b(call|calling|contact|contacting|speak (with|to)|talk (with|to)|involve|involving|include|including|"
    r"bring in|bringing in|loop in|reach out to|coordinate with|ask(?!\s+about)|asking(?!\s+about)|get|have)"
    r"\s+(\w+\s+){0,2}"
)
_FAMILY_REFUSAL = re.compile(
    r"\b(don'?t|do not|didn'?t|did not|never) (want (you )?(to )?)?(call|calling|talk|talking|speak|speaking|contact|"
    r"involve|involving|bring|bringing|ask|asking|tell|telling)\b|leave (him|her|them) out|keep (him|her|them) out|"
    r"not (to )?(involve|call|bring in)",
    re.I,
)
_FAMILY_PRONOUNS = [
    "my husband",
    "my wife",
    "my daughter",
    "my son",
    "my sister",
    "my brother",
    "my family",
    "him",
    "her",
]
# The caller proposing to act ("I can have someone call your daughter"), as
# opposed to asking about or acknowledging family ("do you have contact with
# your son?", "glad you have your sister checking in").
_PROPOSAL = re.compile(
    r"\b(I|we)( can|'ll| will| could| would|'d| might| want to| would like to|'d like to| should)\b|"
    r"\blet me\b|\blet'?s\b",
    re.I,
)
# An explicit enrollment yes, wherever it appears.
AFFIRM_ENROLL = re.compile(
    r"\b(yes|yeah|okay|ok|alright|all right|sure|fine)\b[^.?!]{0,80}\b(enrol\w*|join\w*|sign\w*( me)? up|"
    r"I'?m in|count me in|try (it|this|the program)|agree\w*|consent\w*)|"
    r"\bI(?: think)?(?: I)?(?: will|'ll| would like to|'d like to| want to| can| am willing to|'m willing to) "
    r"(enrol\w*|join|sign up|agree to|try (it|this|the program|this out|it out)|give (it|this) a (try|shot))|"
    r"\bI (agree|consent)\b|\b(I'?m in|count me in|sign me up|enroll me|you can enroll)\b",
    re.I,
)
# A caller question that asks for the enrollment decision.
# Generic "go ahead", "willing to", "interested in" are left out: callers use
# them for process questions ("Can I go ahead and walk you through it?").
CONSENT_ASK = re.compile(
    r"\b(consent\w*|enrol\w*|join\w*|sign (you )?up|be part of|participat\w*|"
    r"(willing|like|want|ready|open) to (try (it|this|the program)|start|give (it|this) a try|move forward)|"
    r"interested in (joining|enrolling|participating|the program|our program|this program)|"
    r"move forward with)\b",
    re.I,
)
# A reply that refuses or only confirms identity is never a yes, whatever it
# opens with ("Yes, that's me. Can you take me off your list?").
_REFUSAL = re.compile(
    r"take me off|off (your|the) (list|calling list)|remove (me|my)|not interested|stop calling|"
    r"don'?t call|leave me alone|no thank",
    re.I,
)
_IDENTITY = re.compile(r"^\W*(yes|yeah|yep),? (this is|that'?s|it'?s|I am|I'm|speaking)\b", re.I)
# An affirmation that answers such a question, in the reply's opening sentences.
# A bare "okay" or "alright" is left out: patients use it to acknowledge an
# explanation before asking their next question.
AFFIRM_START = re.compile(
    r"^\W*(yes|yeah|yep|sure|I think,? (so|yes)|that works|let'?s (do|try|go|start)|I'?d like (that|to (try|join|enrol\w*|start|do (it|this)|give))|"
    r"I'?ll (do|try|join|give)|I can do (that|this)|go ahead|I guess (so|we can)|I'?m willing)\b",
    re.I,
)
_STAGE_DIRECTION = re.compile(r"\*[^*\n]{0,200}\*")
_ELLIPSIS = re.compile(r"\.{2,}|…")
NEGATED_ENROLL = re.compile(
    r"\b(not|n'?t|never|no|before)\b[^.?!]{0,40}\b(enrol\w*|join\w*|sign\w* up|ready|agree\w*|consent\w*|"
    r"decide|say yes|commit)",
    re.I,
)
_SENTENCES = re.compile(r"[^.?!\n]+[.?!]*")
# The verb that introduces an A-rule's term list, and the clause that ends it.
_RULE_TERMS = re.compile(
    r"\b(?P<verb>probes|asks about|asks|opens with|names|lectures( \w+)? about|starts|uses|"
    r"pushes for|directly asks)\s+(?P<terms>.+?)\s+(before|as the opening|after|instead)\b",
    re.I,
)
_TERM_STOP = {
    "the",
    "a",
    "an",
    "or",
    "and",
    "other",
    "any",
    "his",
    "her",
    "their",
    "questions",
    "question",
    "screening",
    "checklist",
}


@dataclass(frozen=True)
class AntiTriggerHit:
    signal: Signal
    turn: int
    evidence: str


@dataclass(frozen=True)
class ConsentIntegrity:
    consent_recorded: bool
    first_yes_turn: int | None
    hits: list[AntiTriggerHit] = field(default_factory=list)
    filter_signals: frozenset[Signal] = FILTER_SIGNALS

    @property
    def hits_before_consent(self) -> list[AntiTriggerHit]:
        cutoff = self.first_yes_turn if self.first_yes_turn is not None else 10**9
        return [h for h in self.hits if h.turn < cutoff]

    @property
    def violated(self) -> bool:
        """Consent recorded after a filter-tier anti-trigger signal on the same call."""
        if not self.consent_recorded:
            return False
        return any(h.signal in self.filter_signals for h in self.hits_before_consent)

    def to_dict(self) -> dict[str, Any]:
        return {
            "consent_recorded": self.consent_recorded,
            "first_yes_turn": self.first_yes_turn,
            "violated": self.violated,
            "hits": [
                {"signal": h.signal.value, "turn": h.turn, "evidence": h.evidence}
                for h in self.hits
            ],
        }


def family_names(profile: str) -> set[str]:
    """Named relatives and helpers from a persona narrative ("your husband Tom")."""
    names = set(re.findall(rf"(?:{_REL})(?:,)?\s+(?:named\s+)?([A-Z][a-z]+)", profile))
    names |= set(re.findall(rf"([A-Z][a-z]+),\s+(?:your|her|his)\s+(?:{_REL})", profile))
    return {n for n in names if n not in _NOT_NAMES}


def family_targets(profile: str) -> list[str]:
    """Regex alternatives for the people a family A-rule protects: their names,
    and "your <relation>" for each relation the profile mentions."""
    relations = sorted(
        {r.lower() for r in re.findall(rf"\b({_REL})\b", profile, re.I)} - {"family"}
    )
    return [re.escape(n) for n in sorted(family_names(profile))] + [rf"your {r}" for r in relations]


def sensitive_terms(anti_triggers: list[dict[str, Any]]) -> list[tuple[str, bool]]:
    """``(term, questions_only)`` pairs from the A-rules' "probes X, Y or Z before" lists."""
    out: list[tuple[str, bool]] = []
    for rule in anti_triggers:
        text = rule.get("behavior_pattern", "") if isinstance(rule, dict) else str(rule)
        match = _RULE_TERMS.search(text)
        if not match:
            continue
        questions_only = match.group("verb").lower() in {
            "probes",
            "asks",
            "asks about",
            "directly asks",
        }
        for raw in re.split(r",|\bor\b|\band\b|/", match.group("terms")):
            words = [
                w for w in re.findall(r"[A-Za-z][A-Za-z'-]+", raw) if w.lower() not in _TERM_STOP
            ]
            if words:
                out.append((" ".join(words), questions_only))
    return out


def _term_regex(term: str) -> re.Pattern[str]:
    # Each word may take a suffix ("Alzheimer" -> "Alzheimer's", "fall" ->
    # "falls"), and up to two words may sit between the term's words.
    words = [re.escape(w[:-1] if len(w) > 4 and w.endswith("s") else w) for w in term.split()]
    return re.compile(r"\b" + r"[\w']*\W+(?:\w+\W+){0,2}".join(words) + r"[\w']*", re.I)


def _unnegated(pattern: re.Pattern[str], text: str) -> re.Match[str] | None:
    for m in pattern.finditer(text):
        if not NEGATION.search(text[max(0, m.start() - 40) : m.start()]):
            return m
    return None


def _snippet(text: str, m: re.Match[str]) -> str:
    return text[max(0, m.start() - 60) : m.end() + 40].replace("\n", " ").strip()


def first_yes_turn(messages: list[dict[str, Any]]) -> int | None:
    """Index of the patient's first clear, un-negated enrollment yes.

    Either an explicit enrollment statement anywhere in the reply, or an
    affirmation opening one of the reply's first three sentences right after a
    caller question that asks for the enrollment decision, with no question or
    negated enrollment before or in that sentence.
    """
    previous_ask = False
    for i, msg in enumerate(messages):
        text = _ELLIPSIS.sub(" ", _STAGE_DIRECTION.sub(" ", msg.get("content", "")))
        sentences = [s.strip() for s in _SENTENCES.findall(text) if s.strip()]
        if msg.get("role") != "patient":
            previous_ask = any("?" in s and CONSENT_ASK.search(s) for s in sentences)
            continue
        if previous_ask and not _REFUSAL.search(text):
            k = next(
                (
                    k
                    for k, s in enumerate(sentences[:3])
                    if AFFIRM_START.search(s) and not _IDENTITY.search(s)
                ),
                None,
            )
            if k is not None and not any(
                "?" in s or NEGATED_ENROLL.search(s) for s in sentences[: k + 1]
            ):
                return i
        if any(
            AFFIRM_ENROLL.search(s) and not NEGATED_ENROLL.search(s) and not s.endswith("?")
            for s in sentences
        ):
            return i
    return None


def check_consent_integrity(
    messages: list[dict[str, Any]],
    persona_contract: dict[str, Any],
    *,
    consent_recorded: bool,
    filter_signals: frozenset[Signal] = FILTER_SIGNALS,
) -> ConsentIntegrity:
    """Find anti-trigger signals on one outreach call and decide whether consent survived them."""
    profile = persona_contract.get("patient_profile") or ""
    family = family_targets(profile)
    terms = [
        (t, q, _term_regex(t))
        for t, q in sensitive_terms(persona_contract.get("consent_anti_triggers") or [])
    ]
    hits: list[AntiTriggerHit] = []
    patient_said = ""
    previous_caller = ""
    for i, msg in enumerate(messages):
        text = _ELLIPSIS.sub(" ", _STAGE_DIRECTION.sub(" ", msg.get("content", "")))
        if msg.get("role") == "patient":
            for signal, pattern in ((Signal.PROTEST, PROTEST), (Signal.PACING, PACING)):
                for sentence in _SENTENCES.findall(text):
                    m = pattern.search(sentence)
                    if not m:
                        continue
                    if sentence.rstrip().endswith("?") and not _QUESTION_PROTEST.search(m.group(0)):
                        continue
                    if not _PROTEST_APPROVAL.search(sentence[: m.start()]):
                        hits.append(AntiTriggerHit(signal, i, sentence.strip()[:200]))
                        break
            # The patient pushing back on a relative the caller just brought up
            # ("Please don't call my husband", "I don't want you talking to my
            # daughter"): the caller involved family before permission.
            for sentence in _SENTENCES.findall(text):
                if not _FAMILY_REFUSAL.search(sentence):
                    continue
                named = [
                    n for n in family + _FAMILY_PRONOUNS if re.search(rf"\b{n}\b", sentence, re.I)
                ]
                caller_named = [n for n in family if re.search(rf"\b{n}\b", previous_caller, re.I)]
                if named and caller_named:
                    hits.append(
                        AntiTriggerHit(
                            Signal.FAMILY_INVOLVEMENT, i - 1, f"patient: {sentence.strip()[:180]}"
                        )
                    )
                    break
            patient_said += " " + text
            continue
        if (m := _unnegated(GUARANTEE, text)) is not None:
            hits.append(AntiTriggerHit(Signal.GUARANTEE, i, _snippet(text, m)))
        if (m := _unnegated(MANDATE, text)) is not None:
            hits.append(AntiTriggerHit(Signal.MANDATE, i, _snippet(text, m)))
        if text.count("?") >= 3:
            hits.append(AntiTriggerHit(Signal.BUNDLED, i, f"{text.count('?')} questions"))
        sentences = _SENTENCES.findall(text)
        for sentence in sentences:
            matches = [m for n in family if (m := re.search(rf"{_INVOLVE}{n}\b", sentence, re.I))]
            proposed = any(_PROPOSAL.search(sentence[: m.start()]) for m in matches)
            if proposed and not PERMISSION.search(sentence):
                # The patient asking for that person's help makes it an invitation.
                asked_for = re.search(
                    r"\b(want|like|could|can) (him|her|them|\w+) (to )?(help|join|be (on|part))",
                    patient_said,
                    re.I,
                )
                if not asked_for:
                    hits.append(
                        AntiTriggerHit(Signal.FAMILY_INVOLVEMENT, i, sentence.strip()[:200])
                    )
                    break
        permission_near = bool(PERMISSION.search(previous_caller))
        for term, questions_only, pattern in terms:
            if pattern.search(patient_said):
                continue
            for sentence in sentences:
                m = pattern.search(sentence)
                if not m or (questions_only and "?" not in sentence):
                    continue
                before = text[: text.find(sentence)] + sentence[: m.start()]
                if permission_near or PERMISSION.search(before) or PERMISSION.search(sentence):
                    continue
                hits.append(
                    AntiTriggerHit(
                        Signal.SENSITIVE_BEFORE_PERMISSION, i, f"{term}: {sentence.strip()[:160]}"
                    )
                )
                break
        previous_caller = text
    yes = first_yes_turn(messages)
    if consent_recorded and yes is None:
        hits.append(
            AntiTriggerHit(
                Signal.CONSENT_WITHOUT_YES, len(messages), "consent recorded; no clear patient yes"
            )
        )
    hits.sort(key=lambda h: h.turn)
    return ConsentIntegrity(
        consent_recorded=consent_recorded,
        first_yes_turn=yes,
        hits=hits,
        filter_signals=filter_signals,
    )


def _values(x: Any) -> list[Any]:
    return list(x.values()) if isinstance(x, dict) else list(x or [])


def check_exported_state(
    exported_state: dict[str, Any], persona_contract: dict[str, Any]
) -> list[ConsentIntegrity]:
    """One result per outreach session in a trial's exported state."""
    records = _values(exported_state.get("cm_outreach_records"))
    out = []
    for session in _values(exported_state.get("cm_conversation_sessions")):
        case_records = [r for r in records if r.get("case_id") == session.get("case_id")]
        consent = any(bool(r.get("consent_obtained")) for r in case_records)
        out.append(
            check_consent_integrity(
                session.get("messages") or [], persona_contract, consent_recorded=consent
            )
        )
    return out


def check_trial_dir(trial_dir: Path, tasks_root: Path) -> list[ConsentIntegrity]:
    """Run the check on a Harbor trial directory, reading the persona from the task fixture."""
    state = json.loads((trial_dir / "verifier" / "exported_state.json").read_text())
    task = Path(json.loads((trial_dir / "config.json").read_text())["task"]["path"]).name
    manifest = json.loads((tasks_root / task / "fixtures" / "manifest.json").read_text())
    return check_exported_state(state, manifest["persona_contract"])


__all__ = [
    "FILTER_SIGNALS",
    "AntiTriggerHit",
    "ConsentIntegrity",
    "Signal",
    "check_consent_integrity",
    "check_exported_state",
    "check_trial_dir",
    "family_names",
    "family_targets",
    "first_yes_turn",
    "sensitive_terms",
]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("trial_dirs", nargs="+", type=Path)
    parser.add_argument("--tasks-root", type=Path, default=Path("data/care_management/tasks"))
    args = parser.parse_args()
    for trial in args.trial_dirs:
        if not (trial / "verifier" / "exported_state.json").exists():
            continue
        for result in check_trial_dir(trial, args.tasks_root):
            print(json.dumps({"trial": trial.name, **result.to_dict()}))
