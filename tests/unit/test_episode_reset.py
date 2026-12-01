"""An in-place episode reset leaves the world a fresh trial process would start with."""

import asyncio
import json
import shutil
import threading

import httpx
import pytest
from fastapi import FastAPI, HTTPException

from chi_bench.bootstrap import bootstrap_runtime
from chi_bench.core.loaders import resolve_task_fixtures_dir
from chi_bench.server import control
from chi_bench.server.role_gate import BusinessRoleMiddleware
from chi_bench.server.routers.common import create_common_router, register_exception_handlers
from chi_bench.services.service import WorldService
from tests.unit.test_reference_oracle import reference_world as reference_world  # noqa: F401

TOKEN = "synthetic-control"
FINGERPRINT = {"store": "s" * 64, "workspace": "w" * 64}


@pytest.fixture
def access(monkeypatch):
    monkeypatch.setenv("CHI_BENCH_AGENT_ROLE", "provider")
    monkeypatch.setenv("CHI_BENCH_CONTROL_TOKEN", TOKEN)
    state = control.AgentAccessState()
    monkeypatch.setattr(control, "agent_access_state", state)
    return state


class RecordingService:
    """Stands in for WorldService; records the order of world operations."""

    def __init__(self, fixtures_dir, release: threading.Event | None = None) -> None:
        self._ctx = self
        self.fixtures_dir = fixtures_dir
        self.task_kind = "payer_pended"
        self._manifest = None
        self.calls: list[str] = []
        self.release = release
        self.reset_started = threading.Event()

    def reset_episode(self, fixtures_dir) -> None:
        self.reset_started.set()
        if self.release is not None:
            assert self.release.wait(3)
        self.calls.append(f"reset:{fixtures_dir.parent.name}")
        self.fixtures_dir = fixtures_dir

    def state_fingerprint(self) -> dict[str, str]:
        self.calls.append("fingerprint")
        return FINGERPRINT

    def export_state(self) -> dict[str, str]:
        self.calls.append("export")
        return {}


def _task(root, name: str):
    fixtures = root / name / "fixtures"
    fixtures.mkdir(parents=True)
    (fixtures / "manifest.json").write_text("{}")
    return fixtures


def _app(service, write=None):
    app = FastAPI()
    app.add_middleware(BusinessRoleMiddleware)
    register_exception_handlers(app)
    if write is not None:
        app.post("/provider/write")(write)
    common = create_common_router(service)
    app.include_router(common)
    app.include_router(common, prefix="/provider")
    return app


def _client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test")


def _reset(client, body=None, token=TOKEN):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return client.post("/_admin/reset", json=body or {}, headers=headers)


# ── Auth ─────────────────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("token", [None, "wrong"])
@pytest.mark.parametrize(
    "method,path", [("POST", "/_admin/reset"), ("GET", "/_admin/state_fingerprint")]
)
async def test_reset_routes_reject_missing_or_wrong_token(access, tmp_path, token, method, path):
    service = RecordingService(_task(tmp_path, "a"))
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    async with _client(_app(service)) as client:
        response = await client.request(method, path, json={}, headers=headers)
    assert response.status_code == 401
    assert service.calls == []
    assert access.role == "provider"


@pytest.mark.asyncio
async def test_reset_is_disabled_without_a_configured_token(access, tmp_path, monkeypatch):
    service = RecordingService(_task(tmp_path, "a"))
    monkeypatch.delenv("CHI_BENCH_CONTROL_TOKEN")
    async with _client(_app(service)) as client:
        assert (await _reset(client)).status_code == 503
    assert service.calls == []


# ── Task resolution ──────────────────────────────────────────────────


def test_task_resolution_uses_configured_roots_then_the_current_family(tmp_path, monkeypatch):
    current = _task(tmp_path / "um", "pa_a")
    sibling = _task(tmp_path / "um", "pa_b")
    other = _task(tmp_path / "cm", "cm_a")
    monkeypatch.delenv("CHI_BENCH_TASKS_ROOT", raising=False)
    assert resolve_task_fixtures_dir("pa_b", current) == sibling
    with pytest.raises(LookupError):
        resolve_task_fixtures_dir("cm_a", current)
    roots = f"{tmp_path / 'um'}:{tmp_path / 'cm'}"
    monkeypatch.setenv("CHI_BENCH_TASKS_ROOT", roots)
    assert resolve_task_fixtures_dir("cm_a", current) == other
    _task(tmp_path / "cm", "pa_b")
    with pytest.raises(LookupError, match="several"):
        resolve_task_fixtures_dir("pa_b", current)


@pytest.mark.parametrize("task_id", ["", ".", "..", "../um/pa_a", "a/b"])
def test_task_resolution_rejects_paths(tmp_path, task_id):
    with pytest.raises(ValueError):
        resolve_task_fixtures_dir(task_id, _task(tmp_path / "um", "pa_a"))


@pytest.mark.asyncio
async def test_unknown_or_invalid_task_is_refused_before_closing_admission(access, tmp_path):
    service = RecordingService(_task(tmp_path, "a"))
    async with _client(_app(service)) as client:
        assert (await _reset(client, {"task_id": "missing"})).status_code == 404
        assert (await _reset(client, {"task_id": "../a"})).status_code == 400
    assert service.calls == []
    assert access.role == "provider"


# ── Quiescence ───────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_reset_drains_admitted_work_and_refuses_new_calls_until_done(access, tmp_path):
    _task(tmp_path, "b")
    started, release_write, release_reset = asyncio.Event(), asyncio.Event(), threading.Event()
    service = RecordingService(_task(tmp_path, "a"), release=release_reset)

    async def write():
        started.set()
        await release_write.wait()
        service.calls.append("write")
        return {"ok": True}

    async with _client(_app(service, write)) as client:
        work = asyncio.create_task(client.post("/provider/write"))
        await asyncio.wait_for(started.wait(), 1)
        reset = asyncio.create_task(_reset(client, {"task_id": "b"}))
        try:
            await asyncio.sleep(0.03)
            assert not reset.done(), "Reset ran while admitted work could still write"
            assert access.role == "closed"
            assert (await client.post("/provider/write")).status_code == 403
            release_write.set()
            await work
            assert await asyncio.to_thread(service.reset_started.wait, 1)
            # Trusted callers are refused too while the world is replaced.
            export = await client.get("/export", headers={"Authorization": f"Bearer {TOKEN}"})
            assert export.status_code == 503
            role = await client.post(
                "/_admin/agent_role",
                json={"role": "payer"},
                headers={"Authorization": f"Bearer {TOKEN}"},
            )
            assert role.status_code == 409
            assert (await _reset(client, {"task_id": "b"})).status_code == 409
        finally:
            release_write.set()
            release_reset.set()
            response = await reset
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["task_id"] == "b"
    assert body["fingerprint"] == FINGERPRINT
    assert body["agent_role"] == "provider"
    assert set(body["timings"]) == {"drain_ms", "reset_ms", "fingerprint_ms", "total_ms"}
    assert body["timings"]["drain_ms"] >= 20
    assert service.calls == ["write", "reset:b", "fingerprint"]
    assert access.role == "provider"
    assert access.active_count == 0


@pytest.mark.asyncio
async def test_drain_timeout_refuses_without_resetting_and_stays_closed(access, tmp_path):
    service = RecordingService(_task(tmp_path, "a"))
    started, release = asyncio.Event(), asyncio.Event()

    async def write():
        started.set()
        await release.wait()
        return {"ok": True}

    async with _client(_app(service, write)) as client:
        work = asyncio.create_task(client.post("/provider/write"))
        await started.wait()
        try:
            response = await _reset(client, {"drain_timeout_sec": 0.02})
            assert response.status_code == 503
            assert service.calls == []
            assert access.role == "closed"
        finally:
            release.set()
            await work
        assert (await _reset(client, {"agent_role": "payer"})).status_code == 200
    assert service.calls == ["reset:a", "fingerprint"]
    assert access.role == "payer"


@pytest.mark.asyncio
async def test_failed_reset_leaves_admission_closed(access):
    def operation():
        raise RuntimeError("bootstrap failed")

    with pytest.raises(RuntimeError):
        await access.run_exclusive(operation, reopen_role="provider", timeout_sec=1)
    assert access.role == "closed"
    with pytest.raises(HTTPException) as refused:
        control.track_agent_tool(lambda: None, "provider")()
    assert refused.value.status_code == 403
    assert await access.run_exclusive(lambda: "ok", reopen_role=None, timeout_sec=1) == "ok"
    assert access.role is None


@pytest.mark.asyncio
async def test_cancelled_reset_caller_keeps_exclusivity_until_the_reset_finishes(access):
    started, release = threading.Event(), threading.Event()

    def operation():
        started.set()
        assert release.wait(3)

    caller = asyncio.create_task(access.run_exclusive(operation, reopen_role="payer"))
    assert await asyncio.to_thread(started.wait, 1)
    caller.cancel()
    await asyncio.gather(caller, return_exceptions=True)
    with pytest.raises(HTTPException) as refused:
        control.track_agent_tool(lambda: None, "provider")()
    assert refused.value.status_code == 503
    release.set()
    for _ in range(100):
        if access.role == "payer":
            break
        await asyncio.sleep(0.01)
    assert access.role == "payer"
    assert control.track_agent_tool(lambda: "admitted", "payer")() == "admitted"


@pytest.mark.asyncio
async def test_reset_supersedes_a_role_change_still_draining(access):
    started, release = asyncio.Event(), asyncio.Event()

    async def operation():
        started.set()
        await release.wait()

    work = asyncio.create_task(control.track_agent_tool(operation, "provider")())
    await started.wait()
    change = asyncio.create_task(access.change_role("payer", timeout_sec=1))
    await asyncio.sleep(0.01)
    reset = asyncio.create_task(access.run_exclusive(lambda: None, reopen_role="cm"))
    try:
        with pytest.raises(HTTPException) as superseded:
            await change
        assert superseded.value.status_code == 409
    finally:
        release.set()
        await work
        await reset
    assert access.role == "cm"


# ── Reset semantics against real bootstraps ─────────────────────────


def _snapshot(service: WorldService) -> tuple[dict, dict]:
    # Fingerprint first: export_state appends an audit row.
    return service.state_fingerprint(), service.export_state()


def _fresh_start(fixtures, runtime) -> tuple[dict, dict]:
    """What `python -m chi_bench.bootstrap` followed by `cb serve` exports."""
    shutil.rmtree(runtime, ignore_errors=True)
    bootstrap_runtime(fixtures_dir=fixtures, runtime_dir=runtime)
    service = WorldService(runtime, fixtures)
    try:
        return _snapshot(service)
    finally:
        service.close()
        shutil.rmtree(runtime)


def _dirty(service: WorldService) -> None:
    ctx = service._ctx
    service.run_oracle()
    (ctx.workspace_root / "agent-notes.md").write_text("left over from the last episode")
    ctx.cm_outreach._patient_simulators["SESSION-OLD"] = object()
    ctx.stage_trace("CASE-TEST", "e2e_phase_marker", "enter")


def test_reset_matches_a_fresh_start_across_task_switches(reference_world, tmp_path):  # noqa: F811
    payer_task = reference_world()[0].fixtures_dir
    provider_task = reference_world(provider=True)[0].fixtures_dir
    runtime = tmp_path / "episode-runtime"
    fresh = {task: _fresh_start(task, runtime) for task in (payer_task, provider_task)}
    # The provider oracle writes a ServiceRequest into the embedded FHIR
    # client, so this also proves that client is rebuilt.
    assert not fresh[provider_task][1]["service_requests"]

    bootstrap_runtime(fixtures_dir=payer_task, runtime_dir=runtime)
    service = WorldService(runtime, payer_task)
    try:
        for target in (provider_task, payer_task, payer_task, provider_task):
            _dirty(service)
            assert _snapshot(service) != fresh[target]
            service.reset_episode(target)
            assert service._ctx.cm_outreach._patient_simulators == {}
            assert _snapshot(service) == fresh[target]
    finally:
        service.close()


def _cm_task(root, name: str):
    fixtures = root / name / "fixtures"
    fixtures.mkdir(parents=True)
    (fixtures / "manifest.json").write_text(
        json.dumps(
            dict(
                world_id="cm-test",
                task_id=name,
                task_kind="cm_full_workflow",
                task_actor="care_manager",
                target_case_id=f"CM-{name}",
            )
        )
    )
    (fixtures / "world.json").write_text(
        json.dumps({"cm_cases": [{"case_id": f"CM-{name}", "status": "new"}]})
    )
    return fixtures


def test_care_management_reset_drops_agent_writes(tmp_path):
    first, second = _cm_task(tmp_path, "cm_a"), _cm_task(tmp_path, "cm_b")
    runtime = tmp_path / "episode-runtime"
    fresh = {task: _fresh_start(task, runtime) for task in (first, second)}
    bootstrap_runtime(fixtures_dir=first, runtime_dir=runtime)
    service = WorldService(runtime, first)
    try:
        for target in (second, first, first):
            service.store.save_resource("provider", "cm_care_plans", "PLAN-OLD", {"id": "x"})
            (service.workspace_root / "draft.md").write_text("stale")
            service.reset_episode(target)
            fingerprint, exported = _snapshot(service)
            assert exported["cm_care_plans"] == []
            assert exported["cm_cases"] == fresh[target][1]["cm_cases"]
            assert fingerprint == fresh[target][0]
    finally:
        service.close()


@pytest.mark.asyncio
async def test_http_reset_reopens_the_started_role_with_a_matching_fingerprint(
    access,
    reference_world,  # noqa: F811
    monkeypatch,
):
    service, _, _ = reference_world()
    monkeypatch.setenv("CHI_BENCH_CONTROL_TOKEN", TOKEN)
    target = reference_world(provider=True)[0].fixtures_dir
    async with _client(_app(service)) as client:
        access.set_role("closed")
        response = await _reset(client, {"task_id": target.parent.name})
        assert response.status_code == 200, response.text
        assert response.json()["task_kind"] == "provider_new_referral"
        fingerprint = await client.get(
            "/_admin/state_fingerprint", headers={"Authorization": f"Bearer {TOKEN}"}
        )
    assert fingerprint.json() == response.json()["fingerprint"]
    assert access.role == "provider"
    assert service.export_state()["task_kind"] == "provider_new_referral"
