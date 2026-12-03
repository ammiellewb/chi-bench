"""Reward, re-reads, real sample sizes and context fidelity of compacted episode runs.

For every episode of the compacted runs:

- rebuilds each call's context from the exchange log with the recorded spec and checks it
  against the digest the runner logged when it sent it (``context_verified``);
- sizes the per-turn training samples from the server's own ``usage`` (prompt + completion
  tokens of each call, the context the policy really saw, re-reads included);
- counts re-reads: calls of ``local-read_tool_output``, and which truncated or stubbed
  outputs were read again;
- writes a "seen" copy of the episode for the evidence-adequacy check (trace C5), in which
  each tool output is the text the agent was first shown (head plus marker under a cap)
  rather than the full text the runner logged, plus the exported state under the name the
  check reads.

Prints per-task reward against a baseline run (C2, uncompacted) and writes
``report.json`` and ``episodes.jsonl`` under ``--out``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from chi_bench.experiment.agents.openai_agents_compaction import (
    READ_OUTPUT_TOOL,
    CompactionSpec,
    compact_messages,
    content_text,
)
from chi_bench.experiment.episodes import task_track
from chi_bench.experiment.sft_export import (
    ContextMismatch,
    compacted_turns,
    load_recorded_episode,
)

LENGTHS = (8192, 16384, 24576, 32768)


def _rows(run: Path) -> dict[tuple[str, int], dict[str, Any]]:
    rows: dict[tuple[str, int], dict[str, Any]] = {}
    for line in (run / "episodes.jsonl").read_text().splitlines():
        row = json.loads(line)
        rows[(row["task"], row["attempt"])] = row  # the last row of a retried episode wins
    return rows


def _rereads(messages: list[dict[str, Any]], spec: CompactionSpec) -> dict[str, Any]:
    calls: list[tuple[int, str, dict[str, Any]]] = []
    outputs: dict[str, tuple[int, str]] = {}
    turn = -1
    for message in messages:
        if message.get("role") == "assistant" and message.get("tool_calls"):
            turn += 1
            for call in message["tool_calls"]:
                function = call.get("function") or {}
                try:
                    arguments = json.loads(function.get("arguments") or "{}")
                except ValueError:
                    arguments = {}
                calls.append((turn, str(function.get("name")), arguments))
        elif message.get("role") == "tool":
            text = content_text(message.get("content")) or ""
            outputs[str(message.get("tool_call_id"))] = (len(text), str(turn))
    reread_ids = {
        str(arguments.get("output_id"))
        for _, name, arguments in calls
        if name == READ_OUTPUT_TOOL and isinstance(arguments, dict)
    }
    truncated = {
        oid for oid, (length, _) in outputs.items() if spec.output_cap and length > spec.output_cap
    }
    return {
        "tool_calls": len(calls),
        "reread_calls": sum(name == READ_OUTPUT_TOOL for _, name, _ in calls),
        "truncated_outputs": len(truncated),
        "truncated_reread": len(truncated & reread_ids),
        "reread_ids": len(reread_ids),
    }


def _seen_copy(episode_dir: Path, target: Path, spec: CompactionSpec) -> None:
    conversation = json.loads((episode_dir / "messages.json").read_text())
    # First exposure of each output: capped, never stubbed (a stub only replaces text the
    # agent was already shown).
    first_shown = CompactionSpec(output_cap=spec.output_cap) if spec.output_cap else None
    if first_shown is not None:
        conversation["messages"] = compact_messages(conversation["messages"], first_shown)
    target.mkdir(parents=True, exist_ok=True)
    (target / "messages.json").write_text(json.dumps(conversation, ensure_ascii=False))
    shutil.copyfile(episode_dir / "episode.json", target / "episode.json")
    exported = episode_dir / "verifier" / "exported_state_input.json"
    if exported.is_file():
        (target / "verifier").mkdir(exist_ok=True)
        shutil.copyfile(exported, target / "verifier" / "exported_state.json")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="Compacted run directories")
    parser.add_argument("--baseline", type=Path, required=True, help="Uncompacted run (C2)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    baseline = _rows(args.baseline)
    out_rows: list[dict[str, Any]] = []
    verified = mismatched = 0
    for run in args.runs:
        for (task, attempt), row in sorted(_rows(run).items()):
            episode_dir = run / "episodes" / task / f"a{attempt}"
            if not (episode_dir / "agent" / "exchanges.jsonl").is_file():
                continue
            episode = load_recorded_episode(episode_dir)
            spec = episode.spec or CompactionSpec()
            try:
                turns = compacted_turns(episode)
                verified += sum(t.sent_sha256 is not None for t, _, _ in turns)
                fidelity = "ok"
            except ContextMismatch as exc:
                mismatched += 1
                fidelity = str(exc)
                turns = []
            samples = [t.prompt_tokens + t.completion_tokens for t in episode.turns]
            messages = json.loads((episode_dir / "messages.json").read_text())["messages"]
            if task_track(task).value == "um":
                _seen_copy(
                    episode_dir,
                    args.out / "seen" / run.name / "episodes" / task / f"a{attempt}",
                    spec,
                )
            base = baseline.get((task, 0)) or {}
            out_rows.append(
                {
                    "run": run.name,
                    "task": task,
                    "attempt": attempt,
                    "track": row["track"],
                    "stratum": row["stratum"],
                    "code_reward": row.get("code_reward"),
                    "baseline_code_reward": base.get("code_reward"),
                    "turns": row.get("turns"),
                    "baseline_turns": base.get("turns"),
                    "max_sample_tokens": max(samples, default=0),
                    "baseline_final_context": base.get("final_context_tokens"),
                    "samples": samples,
                    "context_fidelity": fidelity,
                    "exceptions": [e[:200] for e in row.get("exceptions") or []],
                    **_rereads(messages, spec),
                    "off_menu_calls": row.get("off_menu_calls"),
                }
            )
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "episodes.jsonl").open("w") as fh:
        for r in out_rows:
            fh.write(json.dumps(r) + "\n")

    by_track: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in out_rows:
        by_track[r["track"]].append(r)
        by_track["all"].append(r)
    report: dict[str, Any] = {"calls_verified": verified, "episodes_mismatched": mismatched}
    for track, items in sorted(by_track.items()):
        scored = [r for r in items if r["code_reward"] is not None]
        tasks = sorted({r["task"] for r in items})
        base = [baseline[(t, 0)].get("code_reward") for t in tasks if (t, 0) in baseline]
        base = [b for b in base if b is not None]
        samples = [s for r in items for s in r["samples"]]
        report[track] = {
            "episodes": len(items),
            "scored": len(scored),
            "mean_code_reward": round(statistics.mean(r["code_reward"] for r in scored), 3)
            if scored
            else None,
            "baseline_tasks": len(base),
            "baseline_mean_code_reward": round(statistics.mean(base), 3) if base else None,
            "median_turns": statistics.median(r["turns"] or 0 for r in items),
            "episodes_with_reread": sum(r["reread_calls"] > 0 for r in items),
            "reread_calls_per_episode": round(statistics.mean(r["reread_calls"] for r in items), 2),
            "truncated_outputs": sum(r["truncated_outputs"] for r in items),
            "truncated_reread": sum(r["truncated_reread"] for r in items),
            "off_menu_calls": sum(r["off_menu_calls"] or 0 for r in items),
            "samples": len(samples),
            "sample_fit": {
                str(n): round(sum(s <= n for s in samples) / len(samples), 3) for n in LENGTHS
            }
            if samples
            else None,
            "sample_tokens_max": max(samples, default=0),
            "exceptions": sum(bool(r["exceptions"]) for r in items),
        }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
