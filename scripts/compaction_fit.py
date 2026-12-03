"""How many training samples fit a sequence length under each compaction setting.

Replays recorded episodes (``run_episodes.py`` output) through
``openai_agents_compaction.compact_request`` for every combination of tool menu, tool-output
cap and history stubbing, renders each sample with the policy's chat template (thinking
off), and counts tokens with its tokenizer:

- ``turn`` samples: the compacted context of each model call plus that call's reply;
- ``episode`` samples: the whole conversation as one sequence (full history only).

The uncompacted setting is checked against the server's ``usage.prompt_tokens`` for every
call, which shows the local rendering matches what vLLM fed the model. Re-reads that a cap
would have caused are not simulated: the recorded agent never saw a truncated output.

Writes ``<out>/fit_samples.jsonl`` (one row per episode and setting) and ``fit_table.json``.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from chi_bench.experiment import training_split
from chi_bench.experiment.agents.openai_agents_compaction import CompactionSpec, stage_menu
from chi_bench.experiment.episodes import task_stratum, task_track
from chi_bench.experiment.sft_export import (
    compacted_turns,
    load_recorded_episode,
    template_messages,
)

MENUS = ("all", "trim", "stage")
CAPS = (0, 8000, 4000, 2000)
KEEPS = (None, 4, 2)
LENGTHS = (8192, 16384, 24576, 32768)

_TOKENIZER: Any = None
_CACHE: dict[str, int] = {}


def setting_name(menu: str, cap: int, keep: int | None) -> str:
    return f"menu={menu} cap={cap or 'none'} hist={'full' if keep is None else f'last{keep}'}"


def make_spec(menu: str, cap: int, keep: int | None, stratum: str) -> CompactionSpec:
    return CompactionSpec(
        tool_menu=stage_menu(stratum) if menu == "stage" else None,
        trim_schemas=menu in {"trim", "stage"},
        output_cap=cap,
        keep_last_turns=keep,
    )


def _init(model: str) -> None:
    global _TOKENIZER
    from transformers import AutoTokenizer

    _TOKENIZER = AutoTokenizer.from_pretrained(model)


def _count_text(text: str) -> int:
    # Special tokens split the text before BPE, so segments starting at <|im_start|> count
    # independently and repeated segments (the same tool output in many contexts) hit the cache.
    total = 0
    pieces = text.split("<|im_start|>")
    for i, piece in enumerate(pieces):
        segment = piece if i == 0 else "<|im_start|>" + piece
        if not segment:
            continue
        n = _CACHE.get(segment)
        if n is None:
            n = len(_TOKENIZER(segment, add_special_tokens=False)["input_ids"])
            _CACHE[segment] = n
        total += n
    return total


def _render_ready(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for message in template_messages(messages):
        if message.get("tool_calls"):
            calls = []
            for call in message["tool_calls"]:
                function = dict(call.get("function") or {})
                if isinstance(function.get("arguments"), str):
                    try:
                        function["arguments"] = json.loads(function["arguments"])
                    except ValueError:
                        pass
                calls.append({**call, "function": function})
            message = {**message, "tool_calls": calls}
        out.append(message)
    return out


def count_prompt(messages: list[dict[str, Any]], tools: list[Any] | None) -> int:
    text = _TOKENIZER.apply_chat_template(
        _render_ready(messages),
        tools=tools or None,
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=False,
    )
    return _count_text(text)


def size_episode(job: tuple[str, list[tuple[str, int, int | None]]]) -> list[dict[str, Any]]:
    episode_dir, settings = job
    episode = load_recorded_episode(Path(episode_dir))
    task = episode.meta.get("task") or Path(episode_dir).parent.name
    stratum = task_stratum(task)
    rows = []
    for menu, cap, keep in settings:
        spec = make_spec(menu, cap, keep, stratum)
        turns = compacted_turns(episode, spec, verify=False)
        turn_tokens, matches = [], []
        for turn, messages, tools in turns:
            prompt = count_prompt(messages, tools)
            turn_tokens.append(prompt + turn.completion_tokens)
            if not spec.active:
                matches.append(prompt == turn.prompt_tokens)
        rows.append(
            {
                "task": task,
                "track": task_track(task).value,
                "stratum": stratum,
                "split": training_split.split_side(task).value,
                "setting": setting_name(menu, cap, keep),
                "menu": menu,
                "cap": cap,
                "keep": keep,
                "turn_tokens": turn_tokens,
                # The last call's context plus its reply is the whole episode when nothing
                # earlier is rewritten (full history).
                "episode_tokens": turn_tokens[-1] if keep is None and turn_tokens else None,
                "prompt_matches": matches,
                "code_reward": episode.meta.get("code_reward"),
            }
        )
    return rows


def _fit(values: list[int], length: int) -> float:
    return sum(v <= length for v in values) / len(values) if values else float("nan")


def _pct(values: list[int], q: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, int(round(q * len(ordered) + 0.5)) - 1))]


def table(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        for scope in ("all", row["track"]):
            for side in ("all", row["split"]):
                groups[(row["setting"], scope, side)].append(row)
    out = {}
    for (setting, scope, side), items in sorted(groups.items()):
        turns = [t for r in items for t in r["turn_tokens"]]
        episodes = [r["episode_tokens"] for r in items if r["episode_tokens"] is not None]
        out[f"{setting} | {scope} | {side}"] = {
            "episodes": len(items),
            "turn_samples": len(turns),
            "turn_fit": {str(n): round(_fit(turns, n), 4) for n in LENGTHS},
            "turn_tokens_median": int(statistics.median(turns)) if turns else 0,
            "turn_tokens_p95": _pct(turns, 0.95),
            "turn_tokens_max": max(turns, default=0),
            "episodes_all_turns_fit": {
                str(n): round(
                    sum(all(t <= n for t in r["turn_tokens"]) for r in items) / len(items), 4
                )
                for n in LENGTHS
            },
            "episode_fit": {str(n): round(_fit(episodes, n), 4) for n in LENGTHS}
            if episodes
            else None,
            "episode_tokens_median": int(statistics.median(episodes)) if episodes else None,
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Run directory with episodes/<task>/a<n>/")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    settings = [(m, c, k) for m in MENUS for c in CAPS for k in KEEPS]
    dirs = sorted(
        str(p.parent.parent) for p in args.run.glob("episodes/*/a*/agent/exchanges.jsonl")
    )
    jobs = [(d, settings) for d in dirs]
    args.out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    with mp.get_context("fork").Pool(
        args.workers, initializer=_init, initargs=(args.model,)
    ) as pool:
        for result in pool.imap_unordered(size_episode, jobs):
            rows.extend(result)
            print(f"sized {result[0]['task']}", flush=True)
    with (args.out / "fit_samples.jsonl").open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    matches = [m for r in rows for m in r["prompt_matches"]]
    summary = {
        "episodes": len(dirs),
        "settings": len(settings),
        "uncompacted_prompt_token_match": f"{sum(matches)}/{len(matches)}",
        "table": table(rows),
    }
    (args.out / "fit_table.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary["uncompacted_prompt_token_match"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
