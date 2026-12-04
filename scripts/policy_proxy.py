"""Loopback Chat Completions proxy that lets ``run_episodes`` drive a hosted frontier policy.

The episode runner hands its sandboxed agent an OpenAI-compatible base URL and a dummy key.
Pointing that URL at this proxy keeps hosted credentials out of the sandbox, the runner's
argv and every log: the proxy loads them in-process with ``dotenv_values`` from env files
the operator places on the host, and the agent only ever talks to ``127.0.0.1``.

Routes, one per upstream (the path prefix selects it):

- ``/gemini/v1/chat/completions``: Gemini's OpenAI-compatible endpoint, key
  ``GEMINI_API_KEY`` from ``--gemini-env``.
- ``/foundry/v1/chat/completions``: an Azure AI Foundry deployment on the OpenAI v1 route,
  bearer token from ``--foundry-env`` (``AZURE_FOUNDRY_ENDPOINT``, ``AZURE_FOUNDRY_TOKEN``,
  ``AZURE_FOUNDRY_TOKEN_EXPIRES_ON``). Entra tokens live about an hour, so the file is
  re-read whenever it changes and the operator refreshes it while a run is in flight.

Foundry's reasoning deployments refuse function tools on Chat Completions unless reasoning
is off, and the runner's compaction and exchange log only speak Chat Completions. So by
default (``--foundry-api responses``) the proxy translates each Chat Completions request
to a stateless Responses request (``store: false``) and the reply back. Reasoning items
come back encrypted; the proxy keeps them by the turn's first tool-call id and replays them
ahead of that turn, as the Responses API expects for multi-turn tool use.

Gemini function calling carries an opaque thought signature on each tool call that must
come back verbatim on the next request. The Agents SDK drops unknown tool-call fields when
it rebuilds history, so the proxy keeps the signatures by tool-call id, strips them from
the response the runner logs, and re-attaches them to the outgoing history.

Spend is metered from each response's ``usage`` (cached input priced apart) into a JSONL
ledger that holds token counts and dollars only, never content or credentials. Two caps
refuse a request with HTTP 400 (not retried by the SDK, so the episode ends): the ledger
total, which survives restarts, and the current episode's spend. An episode starts at a
request whose history has no assistant message, so each upstream must serve one episode
at a time (one ``run_episodes`` worker per upstream).
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
from dotenv import dotenv_values

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
# A Foundry token closer than this to expiry is treated as expired: the request is answered
# 503 with Retry-After so the SDK retries after the operator has refreshed the file.
TOKEN_MARGIN_S = 120
# Pre-flight bound on one request's cost: prompt characters / CHARS_PER_TOKEN at the
# uncached rate, plus this many output tokens.
CHARS_PER_TOKEN = 3.0
OUTPUT_GUESS_TOKENS = 8_000


@dataclass(frozen=True)
class Prices:
    """US dollars per million tokens."""

    input: float
    cached_input: float
    output: float

    def cost(self, prompt: int, cached: int, output: int) -> float:
        return (
            (prompt - cached) * self.input + cached * self.cached_input + output * self.output
        ) / 1e6


@dataclass
class Upstream:
    name: str
    model: str
    prices: Prices
    episode: int = 0
    episode_cost: float = 0.0
    # Gemini thought signatures by tool-call id; Responses reasoning items by the first
    # tool-call id of the turn that produced them.
    signatures: dict[str, Any] = field(default_factory=dict)
    reasoning: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    last_effort: str | None = None


def _text(content: Any) -> str:
    """Chat message content (a string or a list of parts) as plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text") or "" if isinstance(part, dict) else str(part) for part in content
        )
    return "" if content is None else str(content)


def chat_to_responses(
    body: dict[str, Any], upstream: Upstream, effort: str | None
) -> dict[str, Any]:
    """A Chat Completions request as a stateless Responses request."""
    items: list[dict[str, Any]] = []
    for message in body.get("messages") or []:
        role = message.get("role")
        if role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": message.get("tool_call_id"),
                    "output": _text(message.get("content")),
                }
            )
            continue
        if role == "assistant":
            calls = message.get("tool_calls") or []
            if calls:
                items.extend(upstream.reasoning.get(calls[0].get("id"), []))
            if text := _text(message.get("content")):
                items.append({"type": "message", "role": "assistant", "content": text})
            for call in calls:
                function = call.get("function") or {}
                items.append(
                    {
                        "type": "function_call",
                        "call_id": call.get("id"),
                        "name": function.get("name"),
                        "arguments": function.get("arguments") or "{}",
                    }
                )
            continue
        items.append({"type": "message", "role": role, "content": _text(message.get("content"))})
    request: dict[str, Any] = {
        "model": upstream.model,
        "input": items,
        "store": False,
        "include": ["reasoning.encrypted_content"],
    }
    tools = []
    for tool in body.get("tools") or []:
        function = tool.get("function") or {}
        tools.append(
            {
                "type": "function",
                "name": function.get("name"),
                "description": function.get("description") or "",
                "parameters": function.get("parameters") or {"type": "object", "properties": {}},
                # Responses defaults to strict schemas, which MCP tool schemas do not meet.
                "strict": bool(function.get("strict", False)),
            }
        )
    if tools:
        request["tools"] = tools
    choice = body.get("tool_choice")
    if isinstance(choice, dict):
        request["tool_choice"] = {
            "type": "function",
            "name": (choice.get("function") or {}).get("name"),
        }
    elif choice is not None:
        request["tool_choice"] = choice
    for key in ("parallel_tool_calls", "temperature", "top_p"):
        if key in body:
            request[key] = body[key]
    if limit := body.get("max_completion_tokens") or body.get("max_tokens"):
        request["max_output_tokens"] = limit
    if effort:
        request["reasoning"] = {"effort": effort}
    return request


def responses_to_chat(reply: dict[str, Any], upstream: Upstream) -> dict[str, Any]:
    """A Responses reply as a Chat Completions reply; reasoning items are kept for replay."""
    text: list[str] = []
    calls: list[dict[str, Any]] = []
    reasoning: list[dict[str, Any]] = []
    for item in reply.get("output") or []:
        kind = item.get("type")
        if kind == "reasoning":
            reasoning.append(item)
        elif kind == "message":
            text += [
                p.get("text") or ""
                for p in item.get("content") or []
                if p.get("type") == "output_text"
            ]
        elif kind == "function_call":
            calls.append(
                {
                    "id": item.get("call_id"),
                    "type": "function",
                    "function": {
                        "name": item.get("name"),
                        "arguments": item.get("arguments") or "{}",
                    },
                }
            )
    if calls and reasoning:
        upstream.reasoning[calls[0]["id"]] = reasoning
    upstream.last_effort = (reply.get("reasoning") or {}).get("effort")
    message: dict[str, Any] = {"role": "assistant", "content": "".join(text) or None}
    if calls:
        message["tool_calls"] = calls
    incomplete = reply.get("status") == "incomplete"
    usage = reply.get("usage") or {}
    return {
        "id": reply.get("id"),
        "object": "chat.completion",
        "created": int(reply.get("created_at") or time.time()),
        "model": reply.get("model"),
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "length" if incomplete else ("tool_calls" if calls else "stop"),
            }
        ],
        "usage": {
            "prompt_tokens": usage.get("input_tokens", 0),
            "completion_tokens": usage.get("output_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
            "prompt_tokens_details": {
                "cached_tokens": (usage.get("input_tokens_details") or {}).get("cached_tokens", 0)
            },
            "completion_tokens_details": {
                "reasoning_tokens": (usage.get("output_tokens_details") or {}).get(
                    "reasoning_tokens", 0
                )
            },
        },
    }


class Credentials:
    """Credentials read from env files, never printed; Foundry's file is re-read on change."""

    def __init__(self, gemini_env: Path | None, foundry_env: Path | None) -> None:
        self.gemini_env = gemini_env
        self.foundry_env = foundry_env
        self._foundry: dict[str, str | None] = {}
        self._foundry_mtime = 0.0
        self._lock = threading.Lock()

    def gemini_key(self) -> str:
        if self.gemini_env is None:
            raise RuntimeError("no --gemini-env given")
        key = dotenv_values(self.gemini_env).get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY missing from the gemini env file")
        return key

    def foundry(self) -> tuple[str, str, float]:
        if self.foundry_env is None:
            raise RuntimeError("no --foundry-env given")
        with self._lock:
            mtime = self.foundry_env.stat().st_mtime
            if mtime != self._foundry_mtime:
                self._foundry = dotenv_values(self.foundry_env)
                self._foundry_mtime = mtime
            values = dict(self._foundry)
        endpoint, token = values.get("AZURE_FOUNDRY_ENDPOINT"), values.get("AZURE_FOUNDRY_TOKEN")
        if not endpoint or not token:
            raise RuntimeError("AZURE_FOUNDRY_ENDPOINT or AZURE_FOUNDRY_TOKEN missing")
        return endpoint.rstrip("/"), token, float(values.get("AZURE_FOUNDRY_TOKEN_EXPIRES_ON") or 0)

    def secrets(self) -> list[str]:
        found = []
        for path, key in (
            (self.gemini_env, "GEMINI_API_KEY"),
            (self.foundry_env, "AZURE_FOUNDRY_TOKEN"),
        ):
            if path is not None and path.is_file():
                value = dotenv_values(path).get(key)
                if value:
                    found.append(value)
        return found


class BudgetRefused(Exception):
    pass


class Proxy:
    def __init__(self, args: argparse.Namespace) -> None:
        self.credentials = Credentials(args.gemini_env, args.foundry_env)
        self.upstreams = {
            "gemini": Upstream("gemini", args.gemini_model, Prices(*args.gemini_prices)),
            "foundry": Upstream("foundry", args.foundry_deployment, Prices(*args.foundry_prices)),
        }
        self.foundry_api = args.foundry_api
        self.foundry_effort = args.foundry_reasoning_effort
        self.ledger = args.ledger
        self.total_cap = args.total_cap
        self.episode_cap = args.episode_cap
        self.last_episode_start = getattr(args, "last_episode_start", None)
        self.lock = threading.Lock()
        self.total = 0.0
        if self.ledger.is_file():
            for line in self.ledger.read_text().splitlines():
                row = json.loads(line)
                self.total += float(row.get("cost") or 0)
                upstream = self.upstreams.get(row.get("upstream", ""))
                if upstream is not None:
                    upstream.episode = max(upstream.episode, int(row.get("episode") or 0))
        self.client = httpx.Client(timeout=httpx.Timeout(900.0, connect=30.0))

    def scrub(self, text: str) -> str:
        for secret in self.credentials.secrets():
            text = text.replace(secret, "<redacted>")
        return text

    def admit(self, upstream: Upstream, body: dict[str, Any], raw_len: int) -> None:
        messages = body.get("messages") or []
        with self.lock:
            if not any(m.get("role") == "assistant" for m in messages):
                if self.last_episode_start and time.time() > self.last_episode_start:
                    raise BudgetRefused("pilot window: no new episode starts after the cutoff")
                upstream.episode += 1
                upstream.episode_cost = 0.0
            bound = upstream.prices.cost(int(raw_len / CHARS_PER_TOKEN), 0, OUTPUT_GUESS_TOKENS)
            if self.total + bound > self.total_cap:
                raise BudgetRefused(
                    f"pilot budget: total ${self.total:.2f} + this request (<= ${bound:.2f}) "
                    f"would pass the ${self.total_cap:.2f} cap"
                )
            if upstream.episode_cost + bound > self.episode_cap:
                raise BudgetRefused(
                    f"pilot budget: episode {upstream.episode} on {upstream.name} at "
                    f"${upstream.episode_cost:.2f} + this request (<= ${bound:.2f}) would pass "
                    f"the ${self.episode_cap:.2f} per-episode cap"
                )

    def forward(self, upstream: Upstream, body: dict[str, Any]) -> httpx.Response:
        body["model"] = upstream.model
        if upstream.name == "gemini":
            for message in body.get("messages") or []:
                for call in message.get("tool_calls") or []:
                    signature = upstream.signatures.get(call.get("id"))
                    if signature is not None and "extra_content" not in call:
                        call["extra_content"] = signature
            headers = {"Authorization": f"Bearer {self.credentials.gemini_key()}"}
            return self.client.post(GEMINI_URL, json=body, headers=headers)
        endpoint, token, expires_on = self.credentials.foundry()
        if expires_on and expires_on - time.time() < TOKEN_MARGIN_S:
            return httpx.Response(
                503,
                headers={"Retry-After": "30"},
                json={"error": {"message": "proxy: Foundry token expired, awaiting refresh"}},
            )
        headers = {"Authorization": f"Bearer {token}"}
        if self.foundry_api == "chat":
            return self.client.post(
                f"{endpoint}/openai/v1/chat/completions",
                params={"api-version": "preview"},
                json=body,
                headers=headers,
            )
        response = self.client.post(
            f"{endpoint}/openai/v1/responses",
            params={"api-version": "preview"},
            json=chat_to_responses(body, upstream, self.foundry_effort),
            headers=headers,
        )
        if response.status_code != 200:
            return response
        return httpx.Response(200, json=responses_to_chat(response.json(), upstream))

    def meter(self, upstream: Upstream, status: int, reply: Any, latency: float) -> dict[str, Any]:
        usage = (reply.get("usage") or {}) if isinstance(reply, dict) else {}
        prompt = int(usage.get("prompt_tokens") or 0)
        completion = int(usage.get("completion_tokens") or 0)
        cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        reasoning = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or 0)
        # Some upstreams report thinking outside completion_tokens; bill whatever total_tokens
        # holds beyond prompt + completion as output.
        unreported = max(0, total_tokens - prompt - completion)
        cost = upstream.prices.cost(prompt, cached, completion + unreported)
        stripped = 0
        if upstream.name == "gemini" and isinstance(reply, dict):
            for choice in reply.get("choices") or []:
                for call in (choice.get("message") or {}).get("tool_calls") or []:
                    if "extra_content" in call:
                        upstream.signatures[call.get("id")] = call.pop("extra_content")
                        stripped += 1
        with self.lock:
            self.total += cost
            upstream.episode_cost += cost
            row = {
                "ts": round(time.time(), 3),
                "upstream": upstream.name,
                "model": reply.get("model") if isinstance(reply, dict) else None,
                "episode": upstream.episode,
                "status": status,
                "latency_s": round(latency, 3),
                "prompt_tokens": prompt,
                "cached_tokens": cached,
                "completion_tokens": completion,
                "reasoning_tokens": reasoning,
                "unreported_output_tokens": unreported,
                "signatures_kept": stripped,
                "reasoning_effort": upstream.last_effort,
                "cost": round(cost, 6),
                "episode_cost": round(upstream.episode_cost, 6),
                "total_cost": round(self.total, 6),
            }
            with self.ledger.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
        return row


def make_handler(proxy: Proxy) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, status: int, payload: Any, headers: dict[str, str] | None = None) -> None:
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/health":
                with proxy.lock:
                    payload = {
                        "total_cost": round(proxy.total, 4),
                        "total_cap": proxy.total_cap,
                        "episode_cap": proxy.episode_cap,
                        "upstreams": {
                            u.name: {
                                "model": u.model,
                                "episode": u.episode,
                                "episode_cost": round(u.episode_cost, 4),
                            }
                            for u in proxy.upstreams.values()
                        },
                    }
                self._send(200, payload)
                return
            self._send(404, {"error": {"message": "not found"}})

        def do_POST(self) -> None:
            parts = self.path.split("?")[0].strip("/").split("/")
            upstream = proxy.upstreams.get(parts[0]) if parts else None
            if upstream is None or parts[-2:] != ["chat", "completions"]:
                self._send(404, {"error": {"message": f"no route for {self.path}"}})
                return
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            try:
                body = json.loads(raw or b"{}")
                proxy.admit(upstream, body, len(raw))
                started = time.time()
                response = proxy.forward(upstream, body)
                latency = time.time() - started
            except BudgetRefused as exc:
                self._send(400, {"error": {"message": str(exc), "type": "budget_cap"}})
                return
            except Exception as exc:  # noqa: BLE001 - surface as a retryable upstream fault
                self._send(
                    502, {"error": {"message": proxy.scrub(f"proxy: {type(exc).__name__}: {exc}")}}
                )
                return
            try:
                reply: Any = response.json()
            except ValueError:
                reply = {"error": {"message": proxy.scrub(response.text[:2000])}}
            if response.status_code == 200:
                proxy.meter(upstream, response.status_code, reply, latency)
            elif isinstance(reply, dict):
                reply = json.loads(proxy.scrub(json.dumps(reply)))
            headers = {k: v for k, v in response.headers.items() if k.lower() == "retry-after"}
            self._send(response.status_code, reply, headers)

        def log_message(self, fmt: str, *args: Any) -> None:
            # Request lines only (method, path, status): no headers, bodies or credentials.
            print(f"[{time.strftime('%H:%M:%S')}] {fmt % args}", flush=True)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--gemini-env", type=Path)
    parser.add_argument("--gemini-model", default="gemini-4-carbon")
    parser.add_argument(
        "--gemini-prices", type=float, nargs=3, default=(4.0, 0.2, 20.0),
        metavar=("IN", "CACHED_IN", "OUT"), help="$ per M tokens (LiteLLM gemini/gemini-4-carbon)",
    )  # fmt: skip
    parser.add_argument("--foundry-env", type=Path)
    parser.add_argument("--foundry-deployment", default="")
    parser.add_argument(
        "--foundry-prices", type=float, nargs=3, default=(2.0, 0.1, 10.0),
        metavar=("IN", "CACHED_IN", "OUT"), help="$ per M tokens (LiteLLM gpt-6.1-sol)",
    )  # fmt: skip
    parser.add_argument("--foundry-api", choices=("responses", "chat"), default="responses")
    parser.add_argument(
        "--foundry-reasoning-effort", help="Responses reasoning effort; unset = deployment default"
    )
    parser.add_argument(
        "--last-episode-start", type=float, help="Unix time after which a new episode is refused"
    )
    parser.add_argument("--total-cap", type=float, required=True, help="US dollars, ledger total")
    parser.add_argument("--episode-cap", type=float, required=True, help="US dollars per episode")
    args = parser.parse_args()
    args.ledger.parent.mkdir(parents=True, exist_ok=True)
    proxy = Proxy(args)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(proxy))
    print(
        f"policy proxy on 127.0.0.1:{args.port}, spent ${proxy.total:.2f} of ${args.total_cap:.2f}",
        flush=True,
    )
    os.umask(0o077)
    server.serve_forever()


if __name__ == "__main__":
    main()
