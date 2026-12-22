"""Export recorded episodes as prime-rl SFT rows, in the exact context the policy saw.

    uv run python -m scripts.export_sft RUN_DIR --out train.jsonl --unit turn \\
        --split train --min-reward 0.8

Each episode's compaction spec comes from its exchange log; every rebuilt request is checked
against the digest the runner recorded when it sent it, and a mismatch stops the export
(``sft_export.ContextMismatch``). Episodes recorded without compaction export as they ran.

``--unit turn`` writes one row per model call (``prompt`` / ``completion`` / ``tools``, loss on
the completion only); ``--unit episode`` writes one ``messages`` row per episode (refused under
history stubbing). ``--max-tokens`` with ``--tokenizer`` drops rows longer than the trainer's
sequence length instead of letting the trainer truncate them, and reports how many.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from chi_bench.experiment import training_split
from chi_bench.experiment.sft_export import episode_row, load_recorded_episode, turn_rows


def _render_ready(messages: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """Messages with tool-call arguments parsed to objects, or None if any is not an object.

    The Qwen chat template iterates arguments as a mapping, so a call whose arguments are
    not a JSON object (a reply cut off mid-argument) cannot be rendered by the tokenizer or
    by the trainer; vLLM could not render that history either, so the episode ends there.
    """
    out = []
    for message in messages:
        calls = message.get("tool_calls")
        if calls:
            parsed = []
            for call in calls:
                function = dict(call.get("function") or {})
                arguments = function.get("arguments")
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except ValueError:
                        return None
                if not isinstance(arguments, dict):
                    return None
                parsed.append({**call, "function": {**function, "arguments": arguments}})
            message = {**message, "tool_calls": parsed}
        out.append(message)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="Run directories (run_episodes --out)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--unit", choices=["turn", "episode"], default="turn")
    parser.add_argument("--split", choices=["train", "held_out", "all"], default="train")
    parser.add_argument("--min-reward", type=float, help="Keep episodes with code reward >= this")
    parser.add_argument("--exclude", type=Path, help="File of task/aN episode keys to drop")
    parser.add_argument("--drop-reasoning", action="store_true")
    parser.add_argument(
        "--keep-teacher-addendum",
        action="store_true",
        help="Keep a teacher-only system-prompt addendum in the samples (default: removed)",
    )
    parser.add_argument("--tokenizer", help="HF tokenizer id for --max-tokens and length stats")
    parser.add_argument("--max-tokens", type=int)
    args = parser.parse_args()

    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    excluded = set(args.exclude.read_text().split()) if args.exclude else set()
    counts: Counter[str] = Counter()
    lengths: list[int] = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as fh:
        for run in args.runs:
            for log in sorted(run.glob("episodes/*/a*/agent/exchanges.jsonl")):
                episode_dir = log.parent.parent
                key = f"{episode_dir.parent.name}/{episode_dir.name}"
                task = episode_dir.parent.name
                side = training_split.split_side(task).value
                if args.split != "all" and side != args.split:
                    counts["skipped_split"] += 1
                    continue
                if key in excluded:
                    counts["skipped_excluded"] += 1
                    continue
                episode = load_recorded_episode(episode_dir)
                reward = episode.meta.get("code_reward")
                if args.min_reward is not None and (reward is None or reward < args.min_reward):
                    counts["skipped_reward"] += 1
                    continue
                episode.meta.update(task=task, split=side, run=str(run))
                if args.unit == "turn":
                    rows = turn_rows(
                        episode,
                        drop_reasoning=args.drop_reasoning,
                        keep_teacher_addendum=args.keep_teacher_addendum,
                    )
                else:
                    row = episode_row(
                        episode,
                        drop_reasoning=args.drop_reasoning,
                        keep_teacher_addendum=args.keep_teacher_addendum,
                    )
                    rows = [row] if row is not None else []
                counts["episodes"] += 1
                for row in rows:
                    messages = row.get("messages") or [*row["prompt"], *row["completion"]]
                    renderable = _render_ready(messages)
                    if renderable is None:
                        counts["rows_unrenderable_tool_arguments"] += 1
                        continue
                    if tokenizer is not None:
                        text = tokenizer.apply_chat_template(
                            renderable,
                            tools=row.get("tools") or None,
                            tokenize=False,
                            enable_thinking=False,
                        )
                        n = len(tokenizer(text, add_special_tokens=False)["input_ids"])
                        row["meta"]["tokens"] = n
                        lengths.append(n)
                        if args.max_tokens and n > args.max_tokens:
                            counts["rows_over_max_tokens"] += 1
                            continue
                    # A JSON string: tool schemas differ in shape (``type`` may be a string
                    # or a list), which Arrow cannot unify into one column type.
                    row["tools"] = json.dumps(row.get("tools") or [], ensure_ascii=False)
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    counts["rows"] += 1
    if lengths:
        ordered = sorted(lengths)
        counts["tokens_median"] = ordered[len(ordered) // 2]
        counts["tokens_max"] = ordered[-1]
    print(json.dumps(dict(counts), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
