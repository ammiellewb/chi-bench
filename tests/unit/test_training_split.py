"""The fixed C2 train/held-out split: quotas, the case-level rule, and leakage checks.

The leakage checks read the downloaded dataset (``data/``) and skip when it is absent.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from chi_bench.experiment.episodes import task_case
from chi_bench.experiment.training_split import (
    HELD_OUT_CASES,
    HELD_OUT_CM,
    SplitSide,
    fingerprint,
    partition,
    split_side,
    stratum_counts,
)

DATA = Path(__file__).resolve().parents[2] / "data"
TRACK_DIRS = ("prior_auth_um", "prior_auth_provider", "care_management")
# The five UM operations standards, the plan-tier guide and the general PA requirements
# list ship with (nearly) every case under varying file names; they are not medical policy.
OPERATIONS_DOC = re.compile(
    r"intake-eligibility|triage-case-routing|clinical-review-decision-standards|"
    r"peer-to-peer|plan-tier|benefit-design|prior-authorization-requirements"
)

needs_data = pytest.mark.skipif(
    not all((DATA / d / "tasks").is_dir() for d in TRACK_DIRS), reason="dataset not downloaded"
)


def _tasks(track_dir: str) -> list[str]:
    return sorted(p.name for p in (DATA / track_dir / "tasks").iterdir() if p.is_dir())


def test_fingerprint_is_pinned():
    # Changing the split after C2 needs the lead's sign-off; update this pin only then.
    assert fingerprint() == "4a5916020245"


def test_case_rule_ties_um_and_provider_tasks():
    um = "pa_t014_t014_o001_p01_intake_payer"
    provider = "pa_t014_t014_o001_p01_new_referral_provider"
    assert split_side(um) is split_side(provider) is SplitSide.HELD_OUT
    assert split_side("pa_t019_t019_o001_p01_p2p_payer") is SplitSide.TRAIN
    assert split_side("cm_sud_hard_refuses_001") is SplitSide.HELD_OUT
    assert split_side("cm_dm_low_coop_001") is SplitSide.TRAIN


@needs_data
def test_seven_held_out_per_track_with_stage_and_difficulty_quotas():
    tasks = [t for d in TRACK_DIRS for t in _tasks(d)]
    sides = partition(tasks)
    held_out = Counter(
        t.split("_")[0] if t.startswith("cm_") else t.rsplit("_", 1)[-1]
        for t in sides[SplitSide.HELD_OUT]
    )
    assert held_out == {"payer": 7, "provider": 7, "cm": 7}
    counts = stratum_counts(tasks)
    assert {k: v["held_out"] for k, v in counts.items() if k.startswith("um/")} == {
        "um/intake": 2,
        "um/triage": 1,
        "um/nurse_review": 2,
        "um/mdreview": 1,
        "um/p2p": 1,
    }
    assert {k: v["held_out"] for k, v in counts.items() if k.startswith("cm/")} == {
        "cm/low": 1,
        "cm/moderate": 2,
        "cm/hard": 4,
    }
    # Every stratum keeps training tasks too.
    assert all(v["train"] > 0 for v in counts.values())
    assert set(HELD_OUT_CM) <= set(tasks)
    assert {task_case(t) for t in tasks if t.startswith("pa_")} >= set(HELD_OUT_CASES)


def _target_patients() -> dict[str, tuple[str, str, str]]:
    """Task id -> (first name, last name, date of birth) of its target patient."""
    people: dict[str, dict] = {}
    for world in [
        *(DATA / "prior_auth_um/shared/worlds").glob("*.json"),
        *(DATA / "care_management/shared/worlds").glob("*.json"),
    ]:
        for patient in json.loads(world.read_text()).get("patients", []):
            people[patient["id"]] = patient
    out = {}
    for track_dir in TRACK_DIRS:
        for task in _tasks(track_dir):
            expectations = json.loads(
                (DATA / track_dir / "tasks" / task / "fixtures/expectations.json").read_text()
            )
            p = people[expectations["target_patient_id"]]
            out[task] = (p["first_name"], p["last_name"], p["dob"])
    return out


@needs_data
def test_no_patient_on_both_sides():
    patients = _target_patients()
    held = {patients[t] for t in patients if split_side(t) is SplitSide.HELD_OUT}
    train = {patients[t] for t in patients if split_side(t) is SplitSide.TRAIN}
    assert held and train
    assert not held & train


@needs_data
def test_no_medical_policy_on_both_sides():
    # By content: the same policy ships under different file names in different cases.
    policies: dict[str, set[str]] = {}
    for task in _tasks("prior_auth_um"):
        names = (DATA / "prior_auth_um/tasks" / task / "fixtures/judge/policies").iterdir()
        policies[task] = {
            hashlib.sha256(p.read_bytes()).hexdigest()
            for p in names
            if not OPERATIONS_DOC.search(p.stem)
        }
    held = set().union(*(v for t, v in policies.items() if split_side(t) is SplitSide.HELD_OUT))
    train = set().union(*(v for t, v in policies.items() if split_side(t) is SplitSide.TRAIN))
    assert held and train
    assert not held & train


@needs_data
def test_no_procedure_on_both_sides():
    # The UM instruction title names the requested procedure ("# <icon> MD Review — <procedure>");
    # t021 and t031 share one with no shared policy file.
    procedures = {}
    for task in _tasks("prior_auth_um"):
        title = (DATA / "prior_auth_um/tasks" / task / "instruction.md").read_text().splitlines()[0]
        procedures[task] = title.split("—", 1)[1].strip().lower()
    held = {v for t, v in procedures.items() if split_side(t) is SplitSide.HELD_OUT}
    train = {v for t, v in procedures.items() if split_side(t) is SplitSide.TRAIN}
    assert len(held) == 7
    assert not held & train
