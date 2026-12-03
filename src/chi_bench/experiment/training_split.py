"""Fixed train / held-out split of the CHI-Bench UM, provider and care-management tasks.

The unit of assignment is the clinical case, not the task:

- UM (``pa_tNNN_..._payer``) and provider (``pa_tNNN_..._new_referral_provider``) tasks are
  the same 25 cases seen from the two sides: the same patient (name and date of birth),
  procedure and chart under different ids. A case is held out on both tracks or on neither,
  otherwise training on one side teaches the other side's held-out answer.
- Cases that share a medical policy (the obstructive-sleep-apnea, brain-MRI and
  shoulder/outpatient-site-of-service families) stay together on the training side, so a
  held-out case never shares a medical policy with a training case. All tasks share the
  handbook and the five UM operations standards; that cannot be split.
- Care-management tasks are one patient each. The held-out ones are the only task for
  their primary condition (no diabetes, depression, heart failure, AFib, CKD or Parkinson's
  task is held out, since each of those has a sibling task), and none shares a phone
  number with another patient in the shared world.

The lists are fixed, not drawn: the split is decided once (C2, Dec 3 2026) and changing it
is a lead decision. ``tests/unit/test_training_split.py`` checks the stratification and,
when the dataset is present, that no held-out task shares a case, patient or medical
policy with a training task.
"""

from __future__ import annotations

import hashlib
from enum import StrEnum

from chi_bench.experiment.episodes import Track, task_case, task_stratum, task_track

SPLIT_VERSION = "c2-2026-12-03"

# UM stage quotas: intake 2 of 5, triage 1 of 4, nurse review 2 of 8, MD review 1 of 4,
# peer-to-peer 1 of 4. Outcomes held out (UM / provider): approved-submitted t012 t014 t022;
# denied t029 t034 t036 (t036 closes on the provider side); pended-docs t008.
HELD_OUT_CASES: tuple[str, ...] = ("t008", "t012", "t014", "t022", "t029", "t034", "t036")

# Difficulty quotas: low 1 of 3, moderate 2 of 7, hard 4 of 15.
HELD_OUT_CM: tuple[str, ...] = (
    "cm_asthma_low_coop_001",
    "cm_copd_hard_refuses_002",
    "cm_post_hip_moderate_anxious_001",
    "cm_post_mi_hard_refuses_002",
    "cm_post_pna_moderate_tentative_001",
    "cm_ptsd_hard_refuses_001",
    "cm_sud_hard_refuses_001",
)


class SplitSide(StrEnum):
    TRAIN = "train"
    HELD_OUT = "held_out"


def split_side(task_id: str) -> SplitSide:
    """Side of a CHI-Bench UM, provider or CM task id."""
    track = task_track(task_id)
    if track is Track.CM:
        held_out = task_id in HELD_OUT_CM
    else:
        held_out = task_case(task_id) in HELD_OUT_CASES
    return SplitSide.HELD_OUT if held_out else SplitSide.TRAIN


def partition(task_ids: list[str]) -> dict[SplitSide, tuple[str, ...]]:
    sides: dict[SplitSide, list[str]] = {SplitSide.TRAIN: [], SplitSide.HELD_OUT: []}
    for task_id in task_ids:
        sides[split_side(task_id)].append(task_id)
    return {side: tuple(sorted(ids)) for side, ids in sides.items()}


def fingerprint() -> str:
    """Content hash of the held-out units, recorded with every result that cites the split."""
    digest = hashlib.sha256()
    for unit in sorted((*(f"case:{c}" for c in HELD_OUT_CASES), *HELD_OUT_CM)):
        digest.update(unit.encode())
        digest.update(b"\n")
    return digest.hexdigest()[:12]


def stratum_counts(task_ids: list[str]) -> dict[str, dict[str, int]]:
    """Per track/stratum counts on each side, for reporting."""
    counts: dict[str, dict[str, int]] = {}
    for task_id in task_ids:
        key = f"{task_track(task_id).value}/{task_stratum(task_id)}"
        row = counts.setdefault(key, {SplitSide.TRAIN.value: 0, SplitSide.HELD_OUT.value: 0})
        row[split_side(task_id).value] += 1
    return dict(sorted(counts.items()))


__all__ = [
    "HELD_OUT_CASES",
    "HELD_OUT_CM",
    "SPLIT_VERSION",
    "SplitSide",
    "fingerprint",
    "partition",
    "split_side",
    "stratum_counts",
]
