"""Run several cb serve processes side by side and reset them concurrently.

Each server gets its own HTTP port, MCP ports and runtime directory. The check
passes when every server answers /health and an MCP ``initialize`` on all three
MCP ports, concurrent resets to the same task give the same store digest and
the same export apart from ``workspace_root``, and resetting one server leaves
the others' state untouched.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from scripts.check_episode_reset_parity import NO_MODEL_ENV, Server


def mcp_initialize(port: int, headers: dict[str, str]) -> bool:
    body = {
        "jsonrpc": "2.0",
        "method": "initialize",
        "id": "side-by-side",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "side-by-side", "version": "1"},
        },
    }
    for _ in range(60):
        try:
            response = requests.post(
                f"http://127.0.0.1:{port}/mcp",
                json=body,
                headers={**headers, "Accept": "application/json, text/event-stream"},
                timeout=5,
            )
            if response.ok:
                return True
        except requests.ConnectionError:
            pass
        time.sleep(1)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks-root", type=Path, action="append", required=True)
    parser.add_argument("--worlds-dir", type=Path, required=True)
    parser.add_argument("--runtime-base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--servers", type=int, default=2)
    parser.add_argument("--port-base", type=int, default=18100)
    parser.add_argument("--task", action="append", required=True, help="Tasks to cycle through")
    args = parser.parse_args()

    roots = [root.resolve() for root in args.tasks_root]
    fixtures = next(
        root / args.task[0] / "fixtures"
        for root in roots
        if (root / args.task[0] / "fixtures").is_dir()
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}
    env.update(NO_MODEL_ENV)
    env.update(
        CHI_BENCH_WORLDS_DIR=str(args.worlds_dir.resolve()),
        CHI_BENCH_TASKS_ROOT=os.pathsep.join(map(str, roots)),
        CHI_BENCH_CONTROL_TOKEN=secrets.token_urlsafe(24),
        CHI_BENCH_FIXTURES_DIR=str(fixtures),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    servers: list[tuple[Server, Path]] = []
    for index in range(args.servers):
        runtime = (args.runtime_base / f"server-{index}").resolve()
        shutil.rmtree(runtime, ignore_errors=True)
        server_env = {**env, "CHI_BENCH_RUNTIME_DIR": str(runtime)}
        subprocess.run(
            [sys.executable, "-m", "chi_bench.bootstrap"],
            env=server_env,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        base = args.port_base + 10 * index
        log = args.out.with_suffix(f".server-{index}.log")
        servers.append((Server(server_env, base + 3, base, log), runtime))

    report: dict[str, object] = {"servers": args.servers}
    try:
        with ThreadPoolExecutor(len(servers)) as pool:
            ready = list(pool.map(lambda pair: pair[0].start(), servers))
        report["ready_s"] = ready
        report["mcp_initialize_ok"] = all(
            mcp_initialize(server.mcp_base + offset, server.headers)
            for server, _ in servers
            for offset in range(3)
        )

        rounds = []
        for task in args.task * 2:
            with ThreadPoolExecutor(len(servers)) as pool:
                responses = list(
                    pool.map(
                        lambda pair: pair[0].post("/_admin/reset", {"task_id": task}).json(),
                        servers,
                    )
                )
            exports = [json.loads(server.get("/export").content) for server, _ in servers]
            for exported in exports:
                exported.pop("workspace_root", None)
            rounds.append(
                {
                    "task": task,
                    "reset_ms": [r["timings"]["reset_ms"] for r in responses],
                    "stores_identical": len({r["fingerprint"]["store"] for r in responses}) == 1,
                    "exports_identical_except_workspace_root": all(
                        exported == exports[0] for exported in exports
                    ),
                }
            )
        report["rounds"] = rounds

        # Isolation: reset only server 0; the others must not change.
        before = [server.get("/_admin/state_fingerprint").json() for server, _ in servers[1:]]
        servers[0][0].post("/_admin/reset", {"task_id": args.task[-1]})
        after = [server.get("/_admin/state_fingerprint").json() for server, _ in servers[1:]]
        report["others_untouched_by_one_reset"] = before == after
    finally:
        for server, _ in servers:
            server.stop()

    concurrent = [ms for row in rounds for ms in row["reset_ms"]]
    report["concurrent_reset_ms"] = {
        "median": statistics.median(concurrent),
        "max": max(concurrent),
    }
    ok = (
        report["mcp_initialize_ok"]
        and report["others_untouched_by_one_reset"]
        and all(
            r["stores_identical"] and r["exports_identical_except_workspace_root"] for r in rounds
        )
    )
    report["ok"] = ok
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
