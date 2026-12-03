"""Check that the trainer tokenizes exported SFT rows exactly as vLLM tokenized the calls.

Runs in the trainer's environment (prime-rl venv: ``renderers``, ``transformers``). For each
``turn`` row from ``export_sft.py`` it compares three token sequences for the prompt:

- ``template``: the model's Hugging Face chat template with ``enable_thinking=False``, the
  rendering vLLM applies (its length is checked against the server's recorded
  ``usage.prompt_tokens``);
- ``trainer``: prime-rl's renderer (``build_training_sample``) on the same row, as SFT
  would build it, cut at the completion;

and reports the first divergence, the loss-token count against the server's completion
count, and whether loss falls only on the final reply.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from typing import Any


def _render_ready(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for message in messages:
        calls = message.get("tool_calls")
        if calls:
            parsed = []
            for call in calls:
                function = dict(call.get("function") or {})
                if isinstance(function.get("arguments"), str):
                    try:
                        function["arguments"] = json.loads(function["arguments"])
                    except ValueError:
                        pass
                parsed.append({**call, "function": function})
            message = {**message, "tool_calls": parsed}
        out.append(message)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", help="export_sft.py --unit turn output (jsonl)")
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--enable-thinking", choices=["auto", "true", "false"], default="false")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    from prime_rl.trainer.sft.data import _drop_null_fields
    from prime_rl.utils.chat_template import deserialize_tool_calls, normalize_messages
    from renderers.base import build_training_sample, create_renderer
    from renderers.configs import Qwen35RendererConfig
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    thinking = {"auto": None, "true": True, "false": False}[args.enable_thinking]
    renderer = create_renderer(tokenizer, Qwen35RendererConfig(enable_thinking=thinking))
    stats: Counter[str] = Counter()
    examples: list[str] = []
    with open(args.rows) as fh:
        for i, line in enumerate(fh):
            if args.limit and i >= args.limit:
                break
            row = json.loads(line)
            meta = row.get("meta") or {}
            if isinstance(row.get("tools"), str):
                row["tools"] = json.loads(row["tools"])
            template_text = tokenizer.apply_chat_template(
                _render_ready(row["prompt"]),
                tools=row.get("tools") or None,
                add_generation_prompt=True,
                tokenize=False,
                enable_thinking=False,
            )
            template_ids = tokenizer(template_text, add_special_tokens=False)["input_ids"]
            messages = normalize_messages(row["prompt"], default_role="user") + normalize_messages(
                row["completion"], default_role="assistant"
            )
            messages = deserialize_tool_calls([_drop_null_fields(m) for m in messages])
            sample = build_training_sample(
                renderer,
                messages,
                tools=row.get("tools") or [],
                ensure_final_stop=True,
                message_loss_mask=row.get("message_loss_mask"),
            )
            ids, mask = list(sample.token_ids), list(sample.loss_mask)
            first_loss = mask.index(True) if any(mask) else len(ids)
            trainer_prompt = ids[:first_loss]
            stats["rows"] += 1
            server = meta.get("server_prompt_tokens")
            if server is not None:
                stats["template_len_eq_server"] += len(template_ids) == server
            # The template ends with the generation prompt vLLM prefilled; the trainer's
            # token stream must contain it unchanged before the reply.
            stats["trainer_ids_start_with_template"] += ids[: len(template_ids)] == template_ids
            prefill = ids[first_loss : len(template_ids)]
            stats["prefill_tokens_in_loss"] += (
                len(prefill) if ids[: len(template_ids)] == template_ids else 0
            )
            if trainer_prompt == template_ids:
                stats["trainer_prompt_eq_template"] += 1
            else:
                k = next(
                    (j for j, (a, b) in enumerate(zip(trainer_prompt, template_ids)) if a != b),
                    min(len(trainer_prompt), len(template_ids)),
                )
                stats["trainer_prompt_diff_tokens"] += abs(len(trainer_prompt) - len(template_ids))
                if len(examples) < 3:
                    examples.append(
                        f"row {i} call {meta.get('call')}: first diff at token {k}; "
                        f"trainer={tokenizer.decode(trainer_prompt[max(0, k - 8) : k + 12])!r} "
                        f"template={tokenizer.decode(template_ids[max(0, k - 8) : k + 12])!r}"
                    )
            loss_tokens = sum(mask)
            stats["loss_only_after_prompt"] += all(not m for m in mask[:first_loss]) and all(
                mask[first_loss : first_loss + loss_tokens]
            )
            completion = meta.get("server_completion_tokens")
            if completion is not None:
                stats["loss_tokens_eq_server_completion"] += loss_tokens == completion
                stats["loss_tokens_minus_server_completion"] += loss_tokens - completion
    print(json.dumps({"stats": dict(stats), "examples": examples}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
