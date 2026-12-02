"""Compare /export after POST /_admin/reset with /export from a fresh cb serve process.

Phase 1 starts a fresh trial for each task (``python -m chi_bench.bootstrap``,
then ``cb serve``) and records its state fingerprint and /export body. Phase 2
starts one long-lived server, and for each task dirties the world the previous
episode left (oracle run, workspace file, CM case and outreach session), resets
to the task, and compares. It then dirties the task itself and resets it again
without a task id. Both phases use the same runtime directory, so the exports
can be compared byte for byte.

The simulators are pointed at an unreachable OpenAI-compatible route and the
Anthropic key is dropped from the children's environment, so no model is called.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import requests

NO_MODEL_ENV = {
    "CHI_BENCH_JUDGE_PROVIDER": "openai",
    "CHI_BENCH_JUDGE_BASE_URL": "http://127.0.0.1:9/v1",
    "CHI_BENCH_JUDGE_MODEL": "unavailable",
    "CHI_BENCH_SIM_PROVIDER": "openai",
    "CHI_BENCH_SIM_BASE_URL": "http://127.0.0.1:9/v1",
    "CHI_BENCH_SIM_MODEL": "unavailable",
}


# Chromium stamps each rendered PDF with the wall-clock time; nothing else in
# the generated workspace depends on when it was rendered.
PDF_DATE = re.compile(rb"/(CreationDate|ModDate) \(D:\d{14}[^)]*\)")


def workspace_manifest(runtime: Path) -> dict[str, list[str]]:
    """Per workspace file: raw sha256, and sha256 with the PDF dates masked."""
    root = runtime / "workspaces"
    out = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and not path.is_symlink():
            data = path.read_bytes()
            masked = PDF_DATE.sub(lambda m: b"/" + m.group(1) + b" (D:MASKED)", data)
            out[str(path.relative_to(root))] = [
                hashlib.sha256(data).hexdigest(),
                hashlib.sha256(masked).hexdigest(),
            ]
    return out


class Server:
    def __init__(self, env: dict[str, str], port: int, mcp_base: int, log: Path) -> None:
        self.env, self.port, self.mcp_base, self.log = env, port, mcp_base, log
        self.url = f"http://127.0.0.1:{port}"
        self.headers = {"Authorization": f"Bearer {env['CHI_BENCH_CONTROL_TOKEN']}"}
        self.proc: subprocess.Popen[bytes] | None = None

    def start(self) -> float:
        started = time.perf_counter()
        self.proc = subprocess.Popen(
            [
                str(Path(sys.executable).with_name("cb")), "serve",
                "--host", "127.0.0.1", "--port", str(self.port),
                "--provider-mcp-port", str(self.mcp_base),
                "--payer-mcp-port", str(self.mcp_base + 1),
                "--cm-mcp-port", str(self.mcp_base + 2),
                "--log-level", "WARNING",
            ],
            env=self.env,
            stdout=self.log.open("ab"),
            stderr=subprocess.STDOUT,
        )  # fmt: skip
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"cb serve exited early; see {self.log}")
            try:
                if requests.get(f"{self.url}/health", timeout=1).ok:
                    return time.perf_counter() - started
            except requests.ConnectionError:
                pass
            time.sleep(0.1)
        raise RuntimeError("cb serve did not become healthy")

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)
            try:
                self.proc.wait(20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.proc = None

    def get(self, path: str) -> requests.Response:
        response = requests.get(self.url + path, headers=self.headers, timeout=600)
        response.raise_for_status()
        return response

    def post(self, path: str, body: dict[str, Any] | None = None, *, check: bool = True):
        response = requests.post(
            self.url + path, json=body or {}, headers=self.headers, timeout=600
        )
        if check:
            response.raise_for_status()
        return response

    def snapshot(self, runtime: Path) -> dict[str, Any]:
        # Fingerprint first: /export appends an audit row.
        fingerprint = self.get("/_admin/state_fingerprint").json()
        return {
            "fingerprint": fingerprint,
            "files": workspace_manifest(runtime),
            "export": self.get("/export").content,
        }


def diff_paths(left: Any, right: Any, path: str = "$", limit: int = 20) -> list[str]:
    if type(left) is not type(right):
        return [path]
    if isinstance(left, dict):
        out: list[str] = []
        for key in sorted(set(left) | set(right)):
            if key not in left or key not in right:
                out.append(f"{path}.{key}")
            else:
                out += diff_paths(left[key], right[key], f"{path}.{key}", limit)
            if len(out) >= limit:
                break
        return out[:limit]
    if isinstance(left, list):
        if len(left) != len(right):
            return [f"{path}[len {len(left)} != {len(right)}]"]
        out = []
        for index, (a, b) in enumerate(zip(left, right)):
            out += diff_paths(a, b, f"{path}[{index}]", limit)
            if len(out) >= limit:
                break
        return out[:limit]
    return [] if left == right else [path]


def compare(fresh: dict[str, Any], other: dict[str, Any]) -> dict[str, Any]:
    same_export = fresh["export"] == other["export"]
    left, right = fresh["files"], other["files"]
    return {
        "workspace_files": len(right),
        "workspace_file_sets_identical": left.keys() == right.keys(),
        "workspace_files_byte_different": sum(
            1 for name in left.keys() & right.keys() if left[name][0] != right[name][0]
        ),
        "workspace_identical_except_pdf_dates": left.keys() == right.keys()
        and all(left[name][1] == right[name][1] for name in left),
        "export_identical": same_export,
        "store_identical": fresh["fingerprint"]["store"] == other["fingerprint"]["store"],
        "workspace_identical": fresh["fingerprint"]["workspace"]
        == other["fingerprint"]["workspace"],
        "export_diff": []
        if same_export
        else diff_paths(json.loads(fresh["export"]), json.loads(other["export"])),
    }


def dirty(server: Server, runtime: Path) -> list[str]:
    """Mutate the world the way an episode would; return the steps that applied."""
    applied = []
    if server.post("/_oracle/solve", check=False).ok:
        applied.append("oracle")
    workspace = runtime / "workspaces"
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "agent-scratch.md").write_text("left over from the previous episode\n")
    applied.append("workspace_file")
    referrals = server.post("/cm/intake/list_referral_queue", check=False)
    items = referrals.json().get("items", []) if referrals.ok else []
    if items:
        opened = server.post(
            "/cm/intake/open_case",
            {"referral_id": items[0]["referral_id"], "priority": "high", "program": "complex_care"},
            check=False,
        )
        if opened.ok:
            applied.append("cm_open_case")
            started = server.post(
                "/cm/outreach/start_outreach_call",
                {"case_id": opened.json()["case_id"]},
                check=False,
            )
            if started.ok:
                applied.append("cm_outreach_session")
    return applied


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks-root", type=Path, action="append", required=True)
    parser.add_argument("--worlds-dir", type=Path, required=True)
    parser.add_argument("--runtime-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18023)
    parser.add_argument("--mcp-base", type=int, default=18020)
    parser.add_argument("--fresh-repeats", type=int, default=1)
    parser.add_argument("--only", action="append", help="Restrict to these task ids")
    args = parser.parse_args()

    roots = [root.resolve() for root in args.tasks_root]
    tasks: list[tuple[str, Path]] = []
    for root in roots:
        for task_dir in sorted(root.iterdir()):
            if (task_dir / "fixtures" / "manifest.json").is_file():
                if not args.only or task_dir.name in args.only:
                    tasks.append((task_dir.name, task_dir / "fixtures"))
    # Interleave families so consecutive resets cross task kinds and worlds.
    by_root = [[t for t in tasks if t[1].parents[1] == root] for root in roots]
    order = [t for group in zip(*by_root) for t in group]
    order += [t for group in by_root for t in group if t not in order]

    runtime = args.runtime_dir.resolve()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    log = args.out.with_suffix(".server.log")
    env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}
    env.update(NO_MODEL_ENV)
    env.update(
        CHI_BENCH_RUNTIME_DIR=str(runtime),
        CHI_BENCH_WORLDS_DIR=str(args.worlds_dir.resolve()),
        CHI_BENCH_TASKS_ROOT=os.pathsep.join(map(str, roots)),
        CHI_BENCH_CONTROL_TOKEN=secrets.token_urlsafe(24),
    )
    for key in ("CHI_BENCH_AGENT_ROLE", "CHI_BENCH_RAW_ROOT", "CHI_BENCH_WORKSPACE_ROOT"):
        env.pop(key, None)

    fresh: dict[str, dict[str, Any]] = {}
    fresh_runs: list[dict[str, Any]] = []
    for name, fixtures in order:
        for repeat in range(args.fresh_repeats):
            shutil.rmtree(runtime, ignore_errors=True)
            task_env = {**env, "CHI_BENCH_FIXTURES_DIR": str(fixtures)}
            started = time.perf_counter()
            subprocess.run(
                [sys.executable, "-m", "chi_bench.bootstrap"],
                env=task_env,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            bootstrap_s = time.perf_counter() - started
            server = Server(task_env, args.port, args.mcp_base, log)
            try:
                ready_s = server.start()
                snap = server.snapshot(runtime)
            finally:
                server.stop()
            run = {
                "task": name,
                "repeat": repeat,
                "bootstrap_s": bootstrap_s,
                "serve_ready_s": ready_s,
            }
            if repeat == 0:
                fresh[name] = snap
            else:
                run["vs_first_fresh"] = compare(fresh[name], snap)
            fresh_runs.append(run)
            print(f"fresh {name} #{repeat}: {bootstrap_s + ready_s:.1f}s", flush=True)

    shutil.rmtree(runtime, ignore_errors=True)
    first_name, first_fixtures = order[-1]
    subprocess.run(
        [sys.executable, "-m", "chi_bench.bootstrap"],
        env={**env, "CHI_BENCH_FIXTURES_DIR": str(first_fixtures)},
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    server = Server(
        {**env, "CHI_BENCH_FIXTURES_DIR": str(first_fixtures)}, args.port, args.mcp_base, log
    )
    resets: list[dict[str, Any]] = []
    try:
        server.start()
        previous = first_name
        for name, _ in order:
            for mode in ("switch", "same"):
                applied = dirty(server, runtime)
                before = server.get("/_admin/state_fingerprint").json()
                body = {"task_id": name} if mode == "switch" else {}
                started = time.perf_counter()
                response = server.post("/_admin/reset", body).json()
                wall_ms = (time.perf_counter() - started) * 1000
                snap = server.snapshot(runtime)
                row = {
                    "task": name,
                    "mode": mode,
                    "from_task": previous,
                    "dirty_steps": applied,
                    "dirty_changed_store": before["store"] != fresh[name]["fingerprint"]["store"],
                    "timings_ms": {**response["timings"], "http_wall_ms": wall_ms},
                    "reset_fingerprint_matches_get": response["fingerprint"] == snap["fingerprint"],
                    **compare(fresh[name], snap),
                }
                resets.append(row)
                previous = name
                status = (
                    "OK"
                    if row["export_identical"]
                    and row["store_identical"]
                    and row["workspace_identical_except_pdf_dates"]
                    else f"DIFF {row['export_diff']}"
                )
                print(
                    f"reset {mode:6} {name}: {response['timings']['reset_ms']:.0f} ms {status}",
                    flush=True,
                )
    finally:
        server.stop()

    reset_ms = [row["timings_ms"]["reset_ms"] for row in resets]
    total_ms = [row["timings_ms"]["total_ms"] for row in resets]
    cold_s = [run["bootstrap_s"] + run["serve_ready_s"] for run in fresh_runs]
    summary = {
        "tasks": len(order),
        "resets": len(resets),
        "exports_byte_identical": all(r["export_identical"] for r in resets),
        "stores_identical": all(r["store_identical"] for r in resets),
        "workspaces_byte_identical": all(r["workspace_identical"] for r in resets),
        "workspaces_identical_except_pdf_dates": all(
            r["workspace_identical_except_pdf_dates"] for r in resets
        ),
        "fresh_vs_fresh": [
            run["vs_first_fresh"] | {"task": run["task"]}
            for run in fresh_runs
            if "vs_first_fresh" in run
            and not (
                run["vs_first_fresh"]["export_identical"]
                and run["vs_first_fresh"]["store_identical"]
                and run["vs_first_fresh"]["workspace_identical_except_pdf_dates"]
            )
        ],
        "dirty_changed_store_every_time": all(r["dirty_changed_store"] for r in resets),
        "reset_ms": {"median": statistics.median(reset_ms), "max": max(reset_ms)},
        "reset_total_ms": {"median": statistics.median(total_ms), "max": max(total_ms)},
        "fresh_start_s": {"median": statistics.median(cold_s), "max": max(cold_s)},
    }
    args.out.write_text(
        json.dumps({"summary": summary, "fresh": fresh_runs, "resets": resets}, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))
    ok = (
        summary["exports_byte_identical"]
        and summary["stores_identical"]
        and summary["workspaces_identical_except_pdf_dates"]
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
