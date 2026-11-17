"""procedure_rules: generic Stop-hook shell around a private rule bundle.

No real rules ship with chi-bench; these tests use a stand-in evaluator that
flags a finalized determination without a letter.
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from chi_bench.experiment.agents.mechanisms import build_settings, resolve_mechanisms
from chi_bench.experiment.agents.mechanisms.hooks import mech_common, observe_hook
from chi_bench.experiment.agents.mechanisms.hooks import procedure_rules_hook as prh

HOOKS_DIR = Path(prh.__file__).parent
CASE = "CASE-AB12CD34"

FAKE_EVALUATOR = """
import argparse, json
p = argparse.ArgumentParser(); p.add_argument("--state"); p.add_argument("--rules")
a = p.parse_args()
state = json.load(open(a.state)); rules = json.load(open(a.rules))
v = []
final = [d for d in state.get("payer_determinations", []) if d.get("final_decision")]
if final and not state.get("letters"):
    v.append({"rule_id": rules["rule_id"], "explanation": "final decision without a letter",
              "source_file": "payer-um/x.md", "source_quote": "A letter is sent for every decision."})
if final and final[-1]["final_decision"] == "approved" and not state["target_case"].get("authorization_number"):
    v.append({"rule_id": "NEEDS-AUTH", "explanation": "approval without auth number",
              "source_file": "payer-um/x.md", "source_quote": "Approvals carry a number."})
print(json.dumps({"violations": v}))
"""


@pytest.fixture
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "state"
    monkeypatch.setenv("CHI_BENCH_MECH_STATE_DIR", str(path))
    monkeypatch.delenv("CHI_BENCH_MECH_PROCEDURE_MAX_BLOCKS", raising=False)
    monkeypatch.delenv("CHI_BENCH_MECH_MCP_URL", raising=False)
    path.mkdir()
    return path


def _bundle(state: Path, status: str = "reviewed", evaluator: str = FAKE_EVALUATOR) -> Path:
    bundle = state / "procedure"
    bundle.mkdir(exist_ok=True)
    (bundle / "evaluate.py").write_text(evaluator)
    (bundle / "rules.json").write_text(json.dumps({"rule_id": "LETTER-RULE"}))
    (bundle / "manifest.json").write_text(
        json.dumps({"policy_id": "p", "version": 9, "status": status, "ir_sha256": "abc"})
    )
    return bundle


def _events(state: Path, *case_ids: str) -> None:
    with (state / "events.jsonl").open("a") as fh:
        for cid in case_ids:
            fh.write(
                json.dumps({"kind": "tool_call", "tool": "x", "ok": True, "case_id": cid}) + "\n"
            )


class FakeClient:
    def __init__(self, reads: dict[str, Any], tools: list[str] | None = None):
        self.reads = reads
        self.tools = tools or [
            "determination.get_summary",
            "review.get_md_review_data",
            "payer_letter_center.list",
            "p2p.list",
        ]
        self.calls: list[tuple[str, dict]] = []

    def initialize(self) -> None:
        pass

    def list_tools(self) -> list[str]:
        return self.tools

    def call(self, name: str, arguments: dict[str, Any]) -> Any:
        self.calls.append((name, arguments))
        canonical = next(t for t in prh.READ_TOOLS if mech_common.tool_matches(name, t))
        return self.reads.get(canonical, {})


def _reads(*, letters: list[dict] | None = None, decision: str = "denied") -> dict[str, Any]:
    return {
        "determination.get_summary": {
            "case_status": decision,
            "determination": {"id": "DET-1", "case_id": CASE, "final_decision": decision},
        },
        "review.get_md_review_data": {
            "triage": {"id": "TR-1", "case_id": CASE, "disposition": "clinical_review"},
            "nurse_reviews": [],
            "nurse_case_recommendation": None,
            "md_reviews": [{"id": "MDR-1", "case_id": CASE}],
            "case_decision": {"id": "MCD-2", "case_id": CASE, "decision": "deny"},
            "decision_history": [
                {"id": "MCD-1", "case_id": CASE, "decision": "p2p_review"},
                {"id": "MCD-2", "case_id": CASE, "decision": "deny"},
            ],
        },
        "payer_letter_center.list": {"items": letters or []},
        "p2p.list": {"items": [{"id": "P2P-1", "case_id": CASE, "status": "completed"}]},
    }


# ── stop decisions ─────────────────────────────────────────────────────


def test_blocks_with_rule_and_source_then_caps(state: Path, capsys) -> None:
    _bundle(state)
    _events(state, CASE, CASE, "S-1")
    client = FakeClient(_reads())
    for _ in range(2):
        assert prh.stop({}, client=client) == 0
        out = json.loads(capsys.readouterr().out)
        assert out["decision"] == "block"
        assert "LETTER-RULE: final decision without a letter" in out["reason"]
        assert 'handbook payer-um/x.md: "A letter is sent for every decision."' in out["reason"]
    assert prh.stop({}, client=client) == 0
    assert capsys.readouterr().out == ""  # third stop allowed
    written = json.loads((state / prh.STATE_FILE).read_text())
    assert written["target_case_id"] == CASE and written["letters"] == []
    assert [d["id"] for d in written["payer_md_case_decisions"]] == ["MCD-1", "MCD-2"]
    assert all(args == {"case_id": CASE} for _, args in client.calls)
    checks = [
        e for e in mech_common.load_jsonl(state / "events.jsonl") if e["kind"] == "procedure_check"
    ]
    assert checks[0]["violations"] == ["LETTER-RULE"] and checks[0]["version"] == 9


def test_allows_when_obligations_are_met(state: Path, capsys) -> None:
    _bundle(state)
    _events(state, CASE)
    letter = {"id": "LET-1", "case_id": CASE, "letter_type": "denial", "delivered_at": "x"}
    assert prh.stop({}, client=FakeClient(_reads(letters=[letter]))) == 0
    assert capsys.readouterr().out == ""


def test_authorization_number_comes_from_observed_case(state: Path, capsys) -> None:
    _bundle(state)
    _events(state, CASE)
    letter = {"id": "LET-1", "case_id": CASE, "letter_type": "approval", "delivered_at": "x"}
    client = FakeClient(_reads(letters=[letter], decision="approved"))
    prh.stop({}, client=client)
    assert "NEEDS-AUTH" in json.loads(capsys.readouterr().out)["reason"]
    (state / prh.BLOCKS_FILE).unlink()
    (state / prh.OBSERVED_CASES_FILE).write_text(
        json.dumps({CASE: {"id": CASE, "status": "approved", "authorization_number": "AUTH-1"}})
    )
    prh.stop({}, client=client)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    ("setup", "note"),
    [
        (lambda s: None, "no procedure bundle"),
        (lambda s: _bundle(s, status="unreviewed"), "not 'reviewed'"),
        (
            lambda s: _bundle(s, evaluator="import sys; sys.exit(3)"),
            "check failed: evaluator exited 3",
        ),
    ],
)
def test_fails_open_with_a_logged_reason(state: Path, capsys, setup, note) -> None:
    setup(state)
    _events(state, CASE)
    assert prh.stop({}, client=FakeClient(_reads())) == 0
    assert capsys.readouterr().out == ""
    allows = [e for e in mech_common.load_jsonl(state / "events.jsonl") if e["kind"] == "allow"]
    assert note in allows[-1]["note"]


def test_no_case_or_no_url_allows(state: Path, capsys) -> None:
    _bundle(state)
    _events(state, "S-1", "REF-1")
    assert prh.stop({}, client=FakeClient(_reads())) == 0
    _events(state, CASE)
    assert prh.stop({}) == 0  # no client and CHI_BENCH_MECH_MCP_URL unset
    notes = [
        e["note"] for e in mech_common.load_jsonl(state / "events.jsonl") if e["kind"] == "allow"
    ]
    assert notes == ["no target case in tool calls", "CHI_BENCH_MECH_MCP_URL unset"]
    assert capsys.readouterr().out == ""


def test_read_tools_resolve_under_any_separator(state: Path, capsys) -> None:
    _bundle(state)
    _events(state, CASE)
    tools = [
        "determination__get_summary",
        "review_get_md_review_data",
        "payer_letter_center-list",
        "p2p.list",
    ]
    client = FakeClient(_reads(), tools=tools)
    prh.stop({}, client=client)
    assert [name for name, _ in client.calls] == tools


def test_target_case_is_the_most_frequent_case_id() -> None:
    events = [{"kind": "tool_call", "case_id": c} for c in ("CASE-A1", "CASE-B2", "CASE-B2", "S-9")]
    assert prh.target_case_id(events) == "CASE-B2"
    assert prh.target_case_id([{"kind": "tool_call", "case_id": "S-9"}]) is None


# ── observer: case records the agent was shown ─────────────────────────


def test_observer_records_case_fields_from_nested_and_wrapped_responses(state: Path) -> None:
    inner = json.dumps(
        {
            "determination": {"id": "D"},
            "case": {"id": CASE, "status": "approved", "authorization_number": "AUTH-9"},
        }
    )
    wrapped = [
        {"type": "text", "text": json.dumps({"type": "text", "text": inner}) + "\n\n[preflight] ok"}
    ]
    observe_hook.record_cases(wrapped)
    # A later, older snapshot without the number does not erase it.
    observe_hook.record_cases(
        json.dumps(
            {"target_case": {"id": CASE, "status": "approved", "authorization_number": None}}
        )
    )
    known = json.loads((state / observe_hook.CASES_FILE).read_text())
    assert known[CASE] == {
        "id": CASE,
        "status": "approved",
        "authorization_number": "AUTH-9",
        "urgency": None,
    }


# ── registration ───────────────────────────────────────────────────────


def test_procedure_rules_is_opt_in_and_registers_a_stop_hook() -> None:
    assert "procedure_rules" not in [m.name for m in resolve_mechanisms("all")]
    names = [m.name for m in resolve_mechanisms("all,procedure_rules")]
    assert names[-1] == "procedure_rules" and "completion" in names
    settings = build_settings(resolve_mechanisms("procedure_rules"))
    (entry,) = settings["hooks"]["Stop"]
    assert "matcher" not in entry and entry["hooks"][0]["command"].endswith(
        "procedure_rules_hook.py"
    )


@pytest.mark.asyncio
async def test_harness_uploads_private_bundle_and_exports_mcp_url(tmp_path, monkeypatch) -> None:
    from harbor.models.task.config import MCPServerConfig

    from chi_bench.experiment.agents.claude_code_mechanisms_harness import (
        ClaudeCodeMechanismsHarness,
    )

    private = tmp_path / "private-bundle"
    private.mkdir()
    for name in ("evaluate.py", "rules.json", "manifest.json"):
        (private / name).write_text("{}")
    harness = ClaudeCodeMechanismsHarness(
        logs_dir=tmp_path / "logs",
        mechanisms="procedure_rules",
        model_name="anthropic/claude-sonnet-5-5",
        mcp_servers=[
            MCPServerConfig(
                name="chi_bench", transport="streamable-http", url="http://mcp:8100/mcp"
            )
        ],
        extra_env={"CHI_BENCH_MECH_PROCEDURE_BUNDLE": str(private)},
    )
    uploads: list[tuple[list[str], str]] = []

    class Env:
        async def upload_dir(self, source, target):
            uploads.append((sorted(p.name for p in Path(source).iterdir()), target))

    async def noop(*args, **kwargs):
        return None

    monkeypatch.setattr(harness, "exec_as_root", noop)
    monkeypatch.setattr(harness, "exec_as_agent", noop)
    await harness._install_mechanisms(Env())
    assert (
        ["evaluate.py", "manifest.json", "rules.json"],
        "/logs/agent/mechanisms/procedure",
    ) in uploads
    assert harness._mcp_url() == "http://mcp:8100/mcp"


# ── stdlib MCP client against a real streamable-HTTP server ────────────


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def mcp_server():
    import uvicorn
    from mcp.server.fastmcp import FastMCP

    port = _free_port()
    app = FastMCP("t", host="127.0.0.1", port=port)

    @app.tool(name="payer_letter_center.list")
    def list_letters(case_id: str) -> dict:
        return {"items": [{"id": "LET-1", "case_id": case_id, "letter_type": "denial"}]}

    @app.tool(name="determination.get_summary")
    def summary(case_id: str) -> dict:
        return {"case_status": "denied", "determination": {"id": "DET-1", "case_id": case_id}}

    server = uvicorn.Server(
        uvicorn.Config(app.streamable_http_app(), host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}/mcp"
    server.should_exit = True
    thread.join(timeout=5)


def test_stdlib_mcp_client_reads_tools_from_a_real_server(mcp_server: str) -> None:
    client = prh.MCPClient(mcp_server, timeout=10)
    reads, problems = prh.read_case(client, CASE)
    assert reads["payer_letter_center.list"]["items"][0]["case_id"] == CASE
    assert reads["determination.get_summary"]["case_status"] == "denied"
    assert sorted(problems) == ["p2p.list: not offered", "review.get_md_review_data: not offered"]
    state = prh.build_state(CASE, reads)
    assert state["letters"][0]["id"] == "LET-1" and state["target_case"]["status"] == "denied"


def test_hook_script_runs_standalone(state: Path) -> None:
    proc = subprocess.run(
        [sys.executable, "-I", str(HOOKS_DIR / "procedure_rules_hook.py")],
        input=json.dumps({"hook_event_name": "Stop"}),
        capture_output=True,
        text=True,
        env={"CHI_BENCH_MECH_STATE_DIR": str(state), "PATH": "/usr/bin:/bin"},
        check=False,
    )
    assert proc.returncode == 0 and proc.stdout == ""
    assert "no procedure bundle" in (state / "events.jsonl").read_text()
