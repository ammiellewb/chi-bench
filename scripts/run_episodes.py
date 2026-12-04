"""Run CHI-Bench episodes in-process against side-by-side ``cb serve`` processes.

Each worker owns one ``cb serve`` (its own HTTP and MCP ports, runtime directory and
control token). For every episode it resets that server to the task with
``POST /_admin/reset``, runs the ``openai-agents`` runner in a bubblewrap sandbox that
reproduces the agent container's view (``/logs/artifacts/workspaces``, the handbook under
``/workspace/skills``, the tool reference under ``/opt/healthverse-task-assets``, raw
artifacts for payer and CM tasks; no task fixtures, no simulator source, no control token),
then freezes ``/export`` and scores it before the server is reset again.

Scoring per episode:

- code reward: the deterministic stage checks (``collect_all_verifier_checks`` with the
  semantic judge off, the same flat checks as ``collect_verifier_checks`` plus the CM
  world gates), as a fractional and a binary score;
- judge rows: the full verifier (``task_runtime verify``) on the frozen export, with the
  judge on the OpenAI-compatible route; its rows are reported as a detector, never mixed
  into the code reward.

Outputs under ``--out``: ``episodes.jsonl`` (one summary row per episode, appended as each
finishes, so an interrupted run resumes with ``--resume``) and
``episodes/<task>/a<attempt>/`` holding the runner logs, the wire-level model exchanges
(``agent/exchanges.jsonl``), the reconstructed conversation (``messages.json``), the frozen
export and the verifier outputs. ``chi_bench.experiment.episodes`` reads them back.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import secrets
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import requests

from chi_bench.experiment import training_split
from chi_bench.experiment.agents.openai_agents_compaction import (
    COMPACTION_ENV,
    READ_OUTPUT_TOOL,
    TEACHER_ADDENDUM_ENV,
    CompactionSpec,
    stage_menu,
)
from chi_bench.experiment.episodes import (
    Track,
    load_exchanges,
    reconstruct_messages,
    task_track,
    task_stratum,
)

REPO = Path(__file__).resolve().parents[1]
RUNNER_MODULES = (
    "chi_bench/__init__.py",
    "chi_bench/experiment/__init__.py",
    "chi_bench/experiment/agents/__init__.py",
    "chi_bench/experiment/agents/openai_agents_runner.py",
    "chi_bench/experiment/agents/openai_agents_local_tools.py",
    "chi_bench/experiment/agents/openai_agents_resilience.py",
    "chi_bench/experiment/agents/openai_agents_compaction.py",
    "chi_bench/experiment/agents/nemotron_tinker_model.py",
    "chi_bench/experiment/agents/nemotron_tool_protocol.py",
)
TRACK_DIRS = {
    Track.UM: "prior_auth_um",
    Track.PROVIDER: "prior_auth_provider",
    Track.CM: "care_management",
}
# MCP port offset from a server's MCP base and the role admitted after a reset.
TRACK_MCP = {Track.PROVIDER: (0, "provider"), Track.UM: (1, "payer"), Track.CM: (2, "cm")}
# Variables that must never reach a server, verifier or agent: no Anthropic route, and no
# role-specific simulator model override that would send a claude-* name to vLLM.
DROPPED_ENV = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "CHI_BENCH_PATIENT_SIM_MODEL",
    "CHI_BENCH_P2P_SIMULATOR_MODEL",
    "CHI_BENCH_SIM_PROVIDER",
    "CHI_BENCH_SIM_REPLY_MAX_TOKENS",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
)


@dataclass(frozen=True)
class EpisodeSpec:
    task_id: str
    attempt: int
    track: Track

    @property
    def key(self) -> str:
        return f"{self.task_id}/a{self.attempt}"


class Server:
    """One ``cb serve`` process with its own ports, runtime directory and control token."""

    def __init__(self, index: int, args: argparse.Namespace, base_env: dict[str, str]) -> None:
        self.index = index
        self.http_port = args.port_base + 10 * index + 3
        self.mcp_base = args.port_base + 10 * index
        self.runtime = (args.out / "runtime" / f"server-{index}").resolve()
        self.log = args.out / "logs" / f"server-{index}.log"
        token = secrets.token_urlsafe(24)
        self.env = {
            **base_env,
            "CHI_BENCH_RUNTIME_DIR": str(self.runtime),
            "CHI_BENCH_RAW_ROOT": str(self.runtime / "raw"),
            "CHI_BENCH_CONTROL_TOKEN": token,
        }
        self.headers = {"Authorization": f"Bearer {token}"}
        self.url = f"http://127.0.0.1:{self.http_port}"
        self.proc: subprocess.Popen[bytes] | None = None

    def start(self, first_fixtures: Path) -> None:
        shutil.rmtree(self.runtime, ignore_errors=True)
        self.runtime.mkdir(parents=True)
        self.log.parent.mkdir(parents=True, exist_ok=True)
        env = {**self.env, "CHI_BENCH_FIXTURES_DIR": str(first_fixtures)}
        with self.log.open("ab") as log:
            subprocess.run(
                [sys.executable, "-m", "chi_bench.bootstrap"],
                env=env,
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        self.proc = subprocess.Popen(
            [
                str(Path(sys.executable).with_name("cb")), "serve",
                "--host", "127.0.0.1", "--port", str(self.http_port),
                "--provider-mcp-port", str(self.mcp_base),
                "--payer-mcp-port", str(self.mcp_base + 1),
                "--cm-mcp-port", str(self.mcp_base + 2),
                "--log-level", "WARNING",
            ],
            env=env,
            stdout=self.log.open("ab"),
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )  # fmt: skip
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"cb serve exited early; see {self.log}")
            try:
                if requests.get(f"{self.url}/health", timeout=2).ok:
                    break
            except requests.ConnectionError:
                pass
            time.sleep(0.5)
        else:
            raise RuntimeError("cb serve did not become healthy")
        for offset in range(3):
            if not _mcp_ready(self.mcp_base + offset):
                raise RuntimeError(f"MCP port {self.mcp_base + offset} never accepted initialize")

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.proc = None

    def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        response = requests.post(self.url + path, json=body, headers=self.headers, timeout=900)
        response.raise_for_status()
        return response.json()

    def get_bytes(self, path: str) -> bytes:
        response = requests.get(self.url + path, headers=self.headers, timeout=900)
        response.raise_for_status()
        return response.content


def _mcp_ready(port: int) -> bool:
    body = {
        "jsonrpc": "2.0",
        "method": "initialize",
        "id": "episode-runner",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "episode-runner", "version": "1"},
        },
    }
    for _ in range(90):
        try:
            response = requests.post(
                f"http://127.0.0.1:{port}/mcp",
                json=body,
                headers={"Accept": "application/json, text/event-stream"},
                timeout=5,
            )
            if response.ok:
                return True
        except requests.ConnectionError:
            pass
        time.sleep(1)
    return False


def _sandbox_argv(
    *,
    args: argparse.Namespace,
    spec: EpisodeSpec,
    server: Server,
    agent_dir: Path,
    assets_dir: Path,
    instruction: Path,
) -> list[str]:
    """bubblewrap argv giving the runner the agent container's filesystem view only."""
    venv = Path(sys.prefix)
    # The venv's python links to a version alias inside a uv-managed install root, so bind
    # that whole root (``<root>/<cpython-x.y.z>/bin/python``) rather than one interpreter.
    python_home = Path(os.path.realpath(sys.executable)).parents[2]
    argv = [
        "bwrap", "--die-with-parent", "--new-session",
        "--unshare-pid", "--unshare-ipc", "--unshare-uts",
        "--ro-bind", "/usr", "/usr",
        "--ro-bind", "/etc", "/etc",
        "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
    ]  # fmt: skip
    for name in ("bin", "sbin", "lib", "lib32", "lib64", "libx32"):
        path = Path("/") / name
        if path.is_symlink():
            argv += ["--symlink", os.readlink(path), str(path)]
        elif path.is_dir():
            argv += ["--ro-bind", str(path), str(path)]
    argv += ["--ro-bind", str(venv), str(venv)]
    if not python_home.is_relative_to(venv) and not python_home.is_relative_to("/usr"):
        argv += ["--ro-bind", str(python_home), str(python_home)]
    argv += [
        "--ro-bind", str(args.out / "agent-src"), "/workspace/src",
        "--ro-bind", str(args.handbook), "/workspace/skills/managed-care-operations-handbook",
        "--ro-bind", str(assets_dir), "/opt/chi-bench-task-assets",
        "--symlink", "/opt/chi-bench-task-assets", "/opt/healthverse-task-assets",
        "--bind", str(agent_dir), "/logs/agent",
        "--bind", str(server.runtime / "workspaces"), "/logs/artifacts/workspaces",
        "--ro-bind", str(instruction), "/tmp/instruction.md",
    ]  # fmt: skip
    raw_artifacts = server.runtime / "raw" / "artifacts"
    if spec.track is not Track.PROVIDER and raw_artifacts.is_dir():
        argv += ["--ro-bind", str(raw_artifacts), "/workspace/raw/artifacts"]
    mcp_offset, _ = TRACK_MCP[spec.track]
    env = {
        "HOME": "/tmp",
        "PATH": f"{venv}/bin:/usr/local/bin:/usr/bin:/bin",
        "PYTHONPATH": "/workspace/src",
        "PYTHONDONTWRITEBYTECODE": "1",
        "LANG": "C.UTF-8",
        "OPENAI_BASE_URL": args.base_url,
        "OPENAI_API_KEY": "EMPTY",
        "OPENAI_AGENTS_MODEL": args.model,
        "OPENAI_AGENTS_API_MODE": "chat_completions",
        "OPENAI_AGENTS_MAX_TURNS": str(
            args.max_turns_cm if spec.track is Track.CM else args.max_turns_pa
        ),
        "OPENAI_AGENTS_MAX_RETRIES": "10",
        "OPENAI_AGENTS_MAX_TOOL_RETURN_CHARS": str(args.max_tool_return_chars),
        "OPENAI_AGENTS_LOGS_DIR": "/logs/agent",
        "OPENAI_AGENTS_EXCHANGE_LOG": "/logs/agent/exchanges.jsonl",
    }
    if args.temperature is not None:
        env["OPENAI_AGENTS_TEMPERATURE"] = str(args.temperature)
    if args.extra_body:
        env["OPENAI_AGENTS_EXTRA_BODY"] = args.extra_body
    if args.mechanisms:
        env["OPENAI_AGENTS_MECHANISMS"] = args.mechanisms
    if args.teacher_addendum_text:
        env[TEACHER_ADDENDUM_ENV] = args.teacher_addendum_text
    compaction = compaction_spec(args, spec.task_id)
    if compaction.active:
        env[COMPACTION_ENV] = json.dumps(compaction.to_dict())
    argv += ["--chdir", "/workspace", "--clearenv"]
    for key, value in env.items():
        argv += ["--setenv", key, value]
    argv += [
        str(venv / "bin" / "python"), "-m", "chi_bench.experiment.agents.openai_agents_runner",
        "--instruction-file", "/tmp/instruction.md",
        "--mcp-url", f"http://127.0.0.1:{server.mcp_base + mcp_offset}/mcp",
        "--logs-dir", "/logs/agent",
    ]  # fmt: skip
    return argv


def compaction_spec(args: argparse.Namespace, task_id: str) -> CompactionSpec:
    """The episode's context compaction; inactive (CHI-Bench's own context) by default."""
    menu = args.compaction_menu
    return CompactionSpec(
        tool_menu=stage_menu(task_stratum(task_id)) if menu == "stage" else None,
        trim_schemas=menu in {"trim", "stage"},
        output_cap=args.compaction_cap,
        keep_last_turns=args.compaction_keep_last,
        search=args.compaction_search,
        label=args.compaction_label,
    )


def _task_dir(args: argparse.Namespace, spec: EpisodeSpec) -> Path:
    return args.data_root / TRACK_DIRS[spec.track] / "tasks" / spec.task_id


def _expectations_path(task_dir: Path) -> Path:
    tests = task_dir / "tests" / "expectations.json"
    return tests if tests.is_file() else task_dir / "fixtures" / "expectations.json"


def _code_score(exported: dict[str, Any], expectations_path: Path) -> dict[str, Any]:
    from chi_bench.verifier import task_runtime as tr

    expectations = tr.load_expectations(expectations_path)
    cm_v4 = tr._is_cm_v4(expectations)
    checks, _stages, _ = tr.collect_all_verifier_checks(
        exported,
        expectations,
        include_semantic_judge=False,
        world=tr._load_optional_world(expectations_path) if cm_v4 else None,
        instruction_text=tr._load_instruction_text(expectations_path) if cm_v4 else None,
    )
    card = tr.build_scorecard(checks)
    return {
        "fractional": card["fractional_reward"],
        "binary": card["binary_reward"],
        "passed": card["passed_checks"],
        "total": card["total_checks"],
        "failed": card["failed_checks"],
        "invalid": card["invalid_checks"],
        "checks": {name: str(status) for name, status in checks.items()},
    }


def _judge_rows(scorecard: dict[str, Any], code_checks: dict[str, str]) -> dict[str, str]:
    return {
        name: str(status)
        for name, status in (scorecard.get("checks") or {}).items()
        if name not in code_checks
    }


def run_episode(args: argparse.Namespace, server: Server, spec: EpisodeSpec) -> dict[str, Any]:
    episode_dir = args.out / "episodes" / spec.task_id / f"a{spec.attempt}"
    shutil.rmtree(episode_dir, ignore_errors=True)
    agent_dir = episode_dir / "agent"
    verifier_dir = episode_dir / "verifier"
    assets_dir = episode_dir / "assets"
    for path in (agent_dir, verifier_dir, assets_dir):
        path.mkdir(parents=True)
    task_dir = _task_dir(args, spec)
    expectations_path = _expectations_path(task_dir)
    tool_reference = task_dir / "tool_reference.md"
    if not tool_reference.is_file():
        tool_reference = args.data_root / "care_management" / "shared" / "tool_reference.md"
    shutil.copyfile(tool_reference, assets_dir / "tool_reference.md")
    shutil.copyfile(task_dir / "instruction.md", assets_dir / "instruction.md")
    instruction = episode_dir / "instruction.md"
    shutil.copyfile(task_dir / "instruction.md", instruction)

    row: dict[str, Any] = {
        "task": spec.task_id,
        "attempt": spec.attempt,
        "track": spec.track.value,
        "stratum": task_stratum(spec.task_id),
        "split": training_split.split_side(spec.task_id).value,
        "split_fingerprint": training_split.fingerprint(),
        "worker": server.index,
        "model": args.model,
        "label": args.label,
        "code_commit": args.code_commit,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "exceptions": [],
    }
    if args.teacher_addendum_text:
        # The full text rides with the episode: the SFT exporter strips exactly this suffix.
        row["teacher_addendum"] = {
            "path": str(args.teacher_addendum),
            "sha256": hashlib.sha256(args.teacher_addendum_text.encode("utf-8")).hexdigest(),
            "text": args.teacher_addendum_text,
        }
    _, role = TRACK_MCP[spec.track]
    reset = server.post("/_admin/reset", {"task_id": spec.task_id, "agent_role": role})
    row["reset_ms"] = reset["timings"]["total_ms"]
    (episode_dir / "reset.json").write_text(json.dumps(reset, indent=2))

    argv = _sandbox_argv(
        args=args,
        spec=spec,
        server=server,
        agent_dir=agent_dir,
        assets_dir=assets_dir,
        instruction=instruction,
    )
    started = time.monotonic()
    timed_out = False
    with (agent_dir / "run_log.txt").open("wb") as log:
        proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            exit_code = proc.wait(timeout=args.agent_timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                exit_code = proc.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                exit_code = proc.wait()
    row["wall_s"] = round(time.monotonic() - started, 1)
    row["agent_exit"] = exit_code
    row["timed_out"] = timed_out
    if timed_out:
        row["exceptions"].append(f"agent timeout after {args.agent_timeout}s")
    # As in the Docker lifecycle: no agent calls are admitted while the state is scored.
    server.post("/_admin/agent_role", {"role": "closed"})

    run_result_path = agent_dir / "run_result.json"
    run_result = json.loads(run_result_path.read_text()) if run_result_path.is_file() else {}
    if run_result.get("error"):
        row["exceptions"].append(run_result["error"])
    elif not run_result and not timed_out:
        row["exceptions"].append(f"runner wrote no run_result.json (exit {exit_code})")
    row["stages"] = run_result.get("stages")

    exchanges = load_exchanges(agent_dir / "exchanges.jsonl")
    conversation = reconstruct_messages(exchanges)
    (episode_dir / "messages.json").write_text(
        json.dumps(
            {
                "task": spec.task_id,
                "attempt": spec.attempt,
                "model": args.model,
                "tools": conversation["tools"],
                "messages": conversation["messages"],
            },
            ensure_ascii=False,
        )
    )
    row.update(conversation["stats"])
    compaction = compaction_spec(args, spec.task_id)
    if compaction.active:
        menu = set(compaction.tool_menu) if compaction.tool_menu is not None else None
        called = [
            (call.get("function") or {}).get("name")
            for message in conversation["messages"]
            if message.get("role") == "assistant"
            for call in message.get("tool_calls") or []
        ]
        row["compaction"] = compaction.to_dict()
        row["compaction_sha256"] = compaction.sha256()
        row["reread_calls"] = sum(name == READ_OUTPUT_TOOL for name in called)
        row["off_menu_calls"] = sum(name not in menu for name in called) if menu is not None else 0

    try:
        exported_bytes = server.get_bytes("/export")
    except requests.HTTPError as exc:
        # The agent can leave a state the simulator cannot export (seen: an intake queue
        # entry pointing at a case id that does not exist). A Docker trial is unscorable
        # the same way, so the episode is kept, unscored, rather than retried.
        row["exceptions"].append(f"export failed: {exc}")
        row["export_failed"] = True
        row["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        (episode_dir / "episode.json").write_text(json.dumps(row, indent=2))
        return row
    exported_path = verifier_dir / "exported_state_input.json"
    exported_path.write_bytes(exported_bytes)
    exported = json.loads(exported_bytes)
    try:
        code = _code_score(exported, expectations_path)
    except Exception as exc:  # scored rows must say why a score is missing
        code = None
        row["exceptions"].append(f"code score failed: {type(exc).__name__}: {exc}")
        (verifier_dir / "code_score_error.txt").write_text(traceback.format_exc())
    if code is not None:
        (verifier_dir / "code_checks.json").write_text(json.dumps(code, indent=2))
        row["code_reward"] = code["fractional"]
        row["code_binary"] = code["binary"]
        row["code_passed"] = code["passed"]
        row["code_total"] = code["total"]
        row["code_failed"] = code["failed"]

    if args.judge:
        verify_started = time.monotonic()
        verify = subprocess.run(
            [
                sys.executable, "-m", "chi_bench.verifier.task_runtime", "verify",
                "--expectations-path", str(expectations_path),
                "--exported-state-input", str(exported_path),
                "--reward-path", str(verifier_dir / "reward.json"),
                "--scorecard-path", str(verifier_dir / "scorecard.json"),
                "--exported-state-path", str(verifier_dir / "exported_state.json"),
                "--verifier-context-path", str(verifier_dir / "verifier_context.json"),
                "--verifier-host", "127.0.0.1",
                "--verifier-port", str(server.http_port),
            ],
            env=server.env,
            capture_output=True,
            timeout=args.verifier_timeout,
        )  # fmt: skip
        (verifier_dir / "verify_log.txt").write_bytes(verify.stdout + b"\n" + verify.stderr)
        row["verify_exit"] = verify.returncode
        row["verify_s"] = round(time.monotonic() - verify_started, 1)
        scorecard_path = verifier_dir / "scorecard.json"
        if scorecard_path.is_file():
            scorecard = json.loads(scorecard_path.read_text())
            row["full_fractional"] = scorecard.get("fractional_reward")
            row["full_binary"] = scorecard.get("binary_reward")
            row["judge_rows"] = _judge_rows(scorecard, code["checks"] if code else {})
            context_path = verifier_dir / "verifier_context.json"
            if context_path.is_file():
                context = json.loads(context_path.read_text())
                row["judge_unavailable_reason"] = context.get("judge_unavailable_reason")
        else:
            row["exceptions"].append(f"verifier wrote no scorecard (exit {verify.returncode})")
    row["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (episode_dir / "episode.json").write_text(json.dumps(row, indent=2))
    return row


def _copy_agent_src(out: Path) -> None:
    target = out / "agent-src"
    shutil.rmtree(target, ignore_errors=True)
    for relative in RUNNER_MODULES:
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / "src" / relative, destination)


def _base_env(args: argparse.Namespace) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in DROPPED_ENV}
    roots = [args.data_root / directory / "tasks" for directory in TRACK_DIRS.values()]
    env.update(
        CHI_BENCH_TASKS_ROOT=os.pathsep.join(str(root.resolve()) for root in roots),
        CHI_BENCH_WORLDS_DIR=str((args.data_root / "prior_auth_um/shared/worlds").resolve()),
        CHI_BENCH_JUDGE_PROVIDER="openai",
        CHI_BENCH_JUDGE_BASE_URL=args.judge_base_url,
        CHI_BENCH_JUDGE_MODEL=args.judge_model,
        CHI_BENCH_SIM_EXTRA_BODY='{"chat_template_kwargs": {"enable_thinking": false}}',
        CHI_BENCH_SIM_MAX_TOKENS="1024",
        CHI_BENCH_SIM_PROFILE=args.sim_profile,
    )
    if not args.sim_profile:
        env.pop("CHI_BENCH_SIM_PROFILE")
    return env


def _select_tasks(args: argparse.Namespace) -> list[str]:
    tasks: list[str] = list(args.task or [])
    for track in args.track or []:
        tasks += sorted(
            path.name
            for path in (args.data_root / TRACK_DIRS[Track(track)] / "tasks").iterdir()
            if (path / "instruction.md").is_file()
        )
    if args.tasks_file:
        tasks += [line.strip() for line in args.tasks_file.read_text().splitlines()]
    tasks = [t for t in dict.fromkeys(tasks) if t and not t.startswith("#")]
    if args.split:
        tasks = [t for t in tasks if training_split.split_side(t).value == args.split]
    if not tasks:
        raise SystemExit("no tasks selected")
    return tasks


def _interleave(specs: list[EpisodeSpec]) -> list[EpisodeSpec]:
    """Round-robin across tracks so a partial run covers every track."""
    by_track: dict[Track, list[EpisodeSpec]] = {}
    for spec in specs:
        by_track.setdefault(spec.track, []).append(spec)
    ordered: list[EpisodeSpec] = []
    while any(by_track.values()):
        for track in list(by_track):
            if by_track[track]:
                ordered.append(by_track[track].pop(0))
    return ordered


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--task", action="append", help="Task id (repeatable)")
    parser.add_argument("--track", action="append", choices=[t.value for t in Track])
    parser.add_argument("--tasks-file", type=Path)
    parser.add_argument(
        "--split",
        choices=[side.value for side in training_split.SplitSide],
        help="Keep only the selected tasks on this side of the fixed C2 split",
    )
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--port-base", type=int, default=18100)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", required=True, help="Policy OpenAI-compatible root")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--extra-body", help="JSON merged into every policy request")
    parser.add_argument("--mechanisms", help="openai-agents mechanisms; empty = stock baseline")
    parser.add_argument("--max-turns-pa", type=int, default=80)
    parser.add_argument("--max-turns-cm", type=int, default=120)
    parser.add_argument("--max-tool-return-chars", type=int, default=100_000)
    parser.add_argument(
        "--compaction-menu",
        choices=["all", "trim", "stage"],
        help="Tool list sent to the policy: all, all with trimmed schemas, or stage-scoped "
        "and trimmed. Unset with no cap and no stubbing = CHI-Bench's own context.",
    )
    parser.add_argument(
        "--compaction-cap", type=int, default=0, help="Tool-output cap in characters; 0 = off"
    )
    parser.add_argument(
        "--compaction-keep-last",
        type=int,
        help="Stub tool results older than the last N tool-calling turns; unset = full history",
    )
    parser.add_argument(
        "--compaction-search",
        action="store_true",
        help="The re-read tool also searches an output by pattern",
    )
    parser.add_argument("--compaction-label", default="")
    parser.add_argument(
        "--teacher-addendum",
        type=Path,
        help="Teacher-only text appended to the system prompt (distillation sampling). "
        "Recorded per episode; the SFT exporter removes it unless told to keep it.",
    )
    parser.add_argument("--agent-timeout", type=int, default=1800)
    parser.add_argument("--verifier-timeout", type=int, default=1200)
    parser.add_argument("--judge-base-url", required=True)
    parser.add_argument("--judge-model", required=True)
    parser.add_argument("--sim-profile", default="open_model")
    parser.add_argument("--no-judge", dest="judge", action="store_false")
    parser.add_argument("--handbook", type=Path)
    parser.add_argument("--label", default="")
    parser.add_argument("--resume", action="store_true", help="Skip episodes already recorded")
    parser.add_argument(
        "--no-new-after",
        type=lambda text: datetime.fromisoformat(text).timestamp(),
        help="ISO 8601 time with offset after which workers start no new episode",
    )
    parser.add_argument(
        "--retry-errors",
        action="store_true",
        help="With --resume, rerun episodes whose last row is a harness error",
    )
    args = parser.parse_args()

    args.out = args.out.resolve()
    args.teacher_addendum_text = (
        args.teacher_addendum.read_text().strip() if args.teacher_addendum else ""
    )
    args.data_root = args.data_root.resolve()
    args.handbook = (
        args.handbook or args.data_root / "skills/managed-care-operations-handbook"
    ).resolve()
    if shutil.which("bwrap") is None:
        raise SystemExit("bubblewrap (bwrap) is required for the agent sandbox")
    args.code_commit = subprocess.run(
        ["git", "-C", str(REPO), "describe", "--always", "--dirty"],
        capture_output=True,
        text=True,
    ).stdout.strip() or os.environ.get("CHI_BENCH_CODE_COMMIT", "unknown")
    args.out.mkdir(parents=True, exist_ok=True)
    _copy_agent_src(args.out)

    tasks = _select_tasks(args)
    specs = _interleave(
        [EpisodeSpec(t, a, task_track(t)) for a in range(args.attempts) for t in tasks]
    )
    summary_path = args.out / "episodes.jsonl"
    done: set[str] = set()
    if args.resume and summary_path.is_file():
        for line in summary_path.read_text().splitlines():
            row = json.loads(line)
            key = f"{row['task']}/a{row['attempt']}"
            if args.retry_errors and row.get("harness_error"):
                done.discard(key)
            else:
                done.add(key)
    pending: queue.Queue[EpisodeSpec] = queue.Queue()
    for spec in specs:
        if spec.key not in done:
            pending.put(spec)
    (args.out / "run_config.json").write_text(
        json.dumps(
            {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            indent=2,
        )
    )
    print(
        f"{pending.qsize()} episodes pending ({len(done)} done) on {args.workers} workers",
        flush=True,
    )

    base_env = _base_env(args)
    lock = threading.Lock()
    first_fixtures = _task_dir(args, specs[0]) / "fixtures"
    servers = [Server(i, args, base_env) for i in range(min(args.workers, pending.qsize()))]

    def worker(server: Server) -> None:
        server.start(first_fixtures)
        while True:
            if args.no_new_after is not None and time.time() >= args.no_new_after:
                print(f"w{server.index}: start deadline passed, taking no new episodes", flush=True)
                return
            try:
                spec = pending.get_nowait()
            except queue.Empty:
                return
            try:
                if not server.alive():
                    server.start(first_fixtures)
                row = run_episode(args, server, spec)
            except Exception as exc:
                row = {
                    "task": spec.task_id,
                    "attempt": spec.attempt,
                    "track": spec.track.value,
                    "stratum": task_stratum(spec.task_id),
                    "worker": server.index,
                    "label": args.label,
                    "harness_error": f"{type(exc).__name__}: {exc}",
                    "exceptions": [traceback.format_exc(limit=5)],
                }
            with lock:
                with summary_path.open("a") as fh:
                    fh.write(json.dumps(row) + "\n")
                print(
                    f"[{time.strftime('%H:%M:%S')}] w{server.index} {spec.key} "
                    f"reward={row.get('code_reward')} turns={row.get('turns')} "
                    f"ctx={row.get('final_context_tokens')} wall={row.get('wall_s')} "
                    f"exc={len(row.get('exceptions') or [])}",
                    flush=True,
                )

    threads = [threading.Thread(target=worker, args=(s,), daemon=True) for s in servers]
    # SIGTERM (a scheduler's hard stop) unwinds through ``finally`` so every cb serve is
    # stopped; agent sandboxes die with this process (bwrap --die-with-parent). Episodes
    # still running are lost and leave no row, so --resume reruns them.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        for thread in threads:
            thread.start()
            time.sleep(5)  # stagger bootstraps (Chromium renders) so health checks settle
        for thread in threads:
            thread.join()
    finally:
        for server in servers:
            server.stop()
    rows = [json.loads(line) for line in summary_path.read_text().splitlines()]
    rewards = [r["code_reward"] for r in rows if r.get("code_reward") is not None]
    print(
        f"done: {len(rows)} rows, mean code reward "
        f"{statistics.mean(rewards) if rewards else float('nan'):.3f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
