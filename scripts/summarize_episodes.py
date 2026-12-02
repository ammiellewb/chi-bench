"""Summarize an episode run (``episodes.jsonl`` from ``scripts/run_episodes.py``) as JSON.

Per track and per stratum (UM stage, CM difficulty): episode and exception counts, code
reward (mean fractional, binary passes), and episode length (final context tokens, turns,
largest tool output) as median, 90th percentile and max, plus how many episodes exceed a
training sequence budget. Episodes repeated by ``--resume`` keep their last row.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


def _quantiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"median": None, "p90": None, "max": None}
    ordered = sorted(values)
    # Nearest-rank 90th percentile: an observed value, defined for small n.
    rank = max(1, math.ceil(0.9 * len(ordered)))
    return {
        "median": statistics.median(ordered),
        "p90": ordered[rank - 1],
        "max": ordered[-1],
    }


def _group(rows: list[dict[str, Any]], budget: int) -> dict[str, Any]:
    scored = [r for r in rows if r.get("code_reward") is not None]
    return {
        "episodes": len(rows),
        "with_exception": sum(1 for r in rows if r.get("exceptions")),
        "harness_errors": sum(1 for r in rows if r.get("harness_error")),
        "timed_out": sum(1 for r in rows if r.get("timed_out")),
        "scored": len(scored),
        "code_reward_mean": (statistics.mean(r["code_reward"] for r in scored) if scored else None),
        "code_binary_passes": sum(1 for r in scored if r.get("code_binary") == 1.0),
        "final_context_tokens": _quantiles(
            [r["final_context_tokens"] for r in rows if r.get("turns")]
        ),
        "total_tokens": _quantiles([r["total_tokens"] for r in rows if r.get("turns")]),
        "turns": _quantiles([r["turns"] for r in rows if r.get("turns") is not None]),
        "largest_tool_output_chars": _quantiles(
            [r["largest_tool_output_chars"] for r in rows if r.get("turns")]
        ),
        "wall_s": _quantiles([r["wall_s"] for r in rows if r.get("wall_s") is not None]),
        f"over_{budget}_tokens": sum(
            1 for r in rows if (r.get("final_context_tokens") or 0) > budget
        ),
    }


def summarize(path: Path, budget: int = 8192) -> dict[str, Any]:
    latest: dict[tuple[str, int], dict[str, Any]] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            latest[(row["task"], row["attempt"])] = row
    rows = list(latest.values())
    by_track: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_track[row["track"]].append(row)
        by_stratum[f"{row['track']}/{row['stratum']}"].append(row)
    return {
        "source": str(path),
        "labels": sorted({r.get("label", "") for r in rows}),
        "code_commits": sorted({str(r.get("code_commit")) for r in rows if r.get("code_commit")}),
        "all": _group(rows, budget),
        "by_track": {k: _group(v, budget) for k, v in sorted(by_track.items())},
        "by_stratum": {k: _group(v, budget) for k, v in sorted(by_stratum.items())},
        "episodes": [
            {
                k: row.get(k)
                for k in (
                    "task",
                    "attempt",
                    "track",
                    "stratum",
                    "code_reward",
                    "code_binary",
                    "full_fractional",
                    "turns",
                    "final_context_tokens",
                    "largest_tool_output_chars",
                    "largest_tool_output_tool",
                    "wall_s",
                    "timed_out",
                    "harness_error",
                    "exceptions",
                )
            }
            for row in sorted(rows, key=lambda r: (r["track"], r["task"], r["attempt"]))
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path, help="episodes.jsonl")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--budget", type=int, default=8192)
    args = parser.parse_args()
    summary = summarize(args.episodes, args.budget)
    text = json.dumps(summary, indent=2, default=str)
    if args.out:
        args.out.write_text(text + "\n")
    print(json.dumps({k: summary[k] for k in ("all", "by_track")}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
