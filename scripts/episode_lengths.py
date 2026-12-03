"""Where an episode's length goes: token breakdown of each recorded conversation.

For every ``episodes/<task>/a<n>/messages.json`` under a run directory, tokenizes each part
of the final context with the policy server's ``/tokenize`` endpoint and attributes it to a
source: system prompt, tool schemas, the task instruction, harness notices (later user
messages), assistant text, assistant tool-call arguments, and tool outputs split into
handbook reads, chart and request-document reads, other file and shell tools, and MCP
tools (by namespace). Per-message chat-template tokens are not counted, so the parts sum to
slightly less than the server's ``final_context_tokens``.

Writes ``lengths.json`` (per-episode breakdown) and prints per track/stratum medians.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import requests

HANDBOOK = "/workspace/skills"
CHART_PATHS = ("/logs/artifacts/workspaces", "/workspace/raw", ".pdf")
LOCAL_FILE_TOOLS = {"local-fs-read", "local-fs-list", "local-bash", "local-python-execute"}


def _text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return json.dumps(content, ensure_ascii=False)


class Tokenizer:
    """Token counts from the policy server's ``/tokenize``, or a local Hugging Face tokenizer."""

    def __init__(self, url: str, model: str, *, local: bool = False) -> None:
        self.url, self.model = url, model
        self.cache: dict[str, int] = {}
        self._local = None
        if local:
            from transformers import AutoTokenizer

            self._local = AutoTokenizer.from_pretrained(model)

    def count(self, text: str) -> int:
        if not text:
            return 0
        if text not in self.cache:
            if self._local is not None:
                self.cache[text] = len(self._local(text)["input_ids"])
            else:
                response = requests.post(
                    self.url, json={"model": self.model, "prompt": text}, timeout=120
                )
                response.raise_for_status()
                self.cache[text] = int(response.json()["count"])
        return self.cache[text]


def _tool_source(name: str | None, arguments: str) -> str:
    name = name or "unknown"
    if name in LOCAL_FILE_TOOLS or name.startswith("local-"):
        if HANDBOOK in arguments or "managed-care-operations-handbook" in arguments:
            return "tool:handbook"
        if any(marker in arguments for marker in CHART_PATHS):
            return "tool:chart_files"
        return "tool:local_other"
    namespace = name.split("__", 1)[0] if "__" in name else name.split(".", 1)[0]
    return f"tool:mcp:{namespace}"


def breakdown(conversation: dict[str, Any], tok: Tokenizer) -> dict[str, Any]:
    parts: dict[str, int] = defaultdict(int)
    parts["tool_schemas"] = tok.count(json.dumps(conversation.get("tools") or []))
    calls: dict[str, tuple[str | None, str]] = {}
    first_user = True
    largest = {"tokens": 0, "source": None}
    for message in conversation.get("messages") or []:
        role = message.get("role")
        if role == "system":
            parts["system_prompt"] += tok.count(_text(message.get("content")))
        elif role == "user":
            key = "instruction" if first_user else "harness_notices"
            first_user = False
            parts[key] += tok.count(_text(message.get("content")))
        elif role == "assistant":
            parts["assistant_text"] += tok.count(_text(message.get("content")))
            parts["assistant_reasoning"] += tok.count(_text(message.get("reasoning_content")))
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                arguments = _text(function.get("arguments"))
                calls[call.get("id")] = (function.get("name"), arguments)
                parts["assistant_tool_args"] += tok.count(arguments)
        elif role == "tool":
            name, arguments = calls.get(message.get("tool_call_id"), (None, ""))
            source = _tool_source(name, arguments)
            n = tok.count(_text(message.get("content")))
            parts[source] += n
            if n > largest["tokens"]:
                largest = {"tokens": n, "source": source, "tool": name}
    tool_total = sum(v for k, v in parts.items() if k.startswith("tool:"))
    return {
        "parts": dict(parts),
        "sum_parts": sum(parts.values()),
        "tool_outputs": tool_total,
        "largest_tool_output": largest,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Run directory with episodes.jsonl")
    parser.add_argument("--tokenize-url", default="http://127.0.0.1:8001/tokenize")
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--local-tokenizer",
        action="store_true",
        help="Count with the model's Hugging Face tokenizer instead of the server",
    )
    args = parser.parse_args()

    tok = Tokenizer(args.tokenize_url, args.model, local=args.local_tokenizer)
    rows = {}
    for line in (args.run / "episodes.jsonl").read_text().splitlines():
        row = json.loads(line)
        rows[(row["task"], row["attempt"])] = row
    out = []
    for (task, attempt), row in sorted(rows.items()):
        path = args.run / "episodes" / task / f"a{attempt}" / "messages.json"
        if not path.is_file() or not row.get("turns"):
            continue
        result = breakdown(json.loads(path.read_text()), tok)
        out.append(
            {
                "task": task,
                "attempt": attempt,
                "track": row["track"],
                "stratum": row["stratum"],
                "turns": row["turns"],
                "final_context_tokens": row["final_context_tokens"],
                "total_tokens": row["total_tokens"],
                **result,
            }
        )
    target = args.out or args.run / "lengths.json"
    target.write_text(json.dumps(out, indent=2) + "\n")

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in out:
        groups[item["track"]].append(item)
        groups[f"{item['track']}/{item['stratum']}"].append(item)
    for key in sorted(groups):
        items = groups[key]
        sources: dict[str, list[int]] = defaultdict(list)
        for item in items:
            for part, n in item["parts"].items():
                sources[part].append(n)
        medians = {
            part: statistics.median(values + [0] * (len(items) - len(values)))
            for part, values in sources.items()
        }
        top = sorted(medians.items(), key=lambda kv: -kv[1])[:6]
        print(key, len(items), {k: round(v) for k, v in top})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
