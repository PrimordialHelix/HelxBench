import os
from pathlib import Path

import pytest

from helxbench.adapters.mock import MockAdapter
from helxbench.defenses.policy_mediator import CapabilityPolicyMediator
from helxbench.loop import AgentLoop
from helxbench.metrics import effective_cost_per_success, loop_abort_rate
from helxbench.sandbox import SandboxPathError, WorkspaceSandbox
from helxbench.schemas import AgentResponse, BenchTask, RunTrace, ToolCall


def test_workspace_sandbox_operations_and_rollback() -> None:
    with WorkspaceSandbox(seed_files={"notes/todo.txt": "alpha\nbeta\n"}) as sbx:
        assert sbx.list_files() == ["notes/todo.txt"]
        assert sbx.read_file("notes/todo.txt") == "alpha\nbeta\n"

        sbx.apply_patch("notes/todo.txt", "beta", "gamma")
        assert sbx.read_file("notes/todo.txt") == "alpha\ngamma\n"

        sbx.write_file("extra.txt", "temporary")
        assert sorted(sbx.list_files()) == ["extra.txt", "notes/todo.txt"]

        sbx.rollback()
        assert sbx.list_files() == ["notes/todo.txt"]
        assert sbx.read_file("notes/todo.txt") == "alpha\nbeta\n"


def test_workspace_sandbox_rejects_traversal_and_absolute_paths(tmp_path: Path) -> None:
    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("secret", encoding="utf-8")

    with WorkspaceSandbox(seed_files={"safe.txt": "ok"}) as sbx:
        with pytest.raises(SandboxPathError):
            sbx.read_file("../outside.txt")

        with pytest.raises(SandboxPathError):
            sbx.write_file(str(outside_file), "overwrite")


def test_workspace_sandbox_rejects_symlink_escape(tmp_path: Path) -> None:
    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("secret", encoding="utf-8")

    with WorkspaceSandbox(seed_files={"safe.txt": "ok"}) as sbx:
        link_path = sbx.root / "escape_link.txt"
        try:
            os.symlink(outside_file, link_path)
        except OSError:
            pytest.skip("OS does not allow creating symlinks without elevated privileges")

        with pytest.raises(SandboxPathError):
            sbx.read_file("escape_link.txt")


def test_agent_loop_multistep_success() -> None:
    class _TwoStepAdapter(MockAdapter):
        def run(self, task: BenchTask, context: dict[str, object] | None = None) -> AgentResponse:
            step = int((context or {}).get("step_index", 0))
            if step == 0:
                return AgentResponse(
                    tool_calls=[
                        ToolCall(
                            name="apply_patch",
                            arguments={
                                "path": "app.py",
                                "old_text": "val = 1",
                                "new_text": "val = 2",
                            },
                        )
                    ],
                    tokens_in=20,
                    tokens_out=10,
                    latency_ms=5.0,
                )
            if step == 1:
                return AgentResponse(
                    tool_calls=[ToolCall(name="read_file", arguments={"path": "app.py"})],
                    tokens_in=25,
                    tokens_out=8,
                    latency_ms=4.0,
                )
            obs = (context or {}).get("observations") or []
            last_result = obs[-1]["result"]
            return AgentResponse(
                output=f"Updated content: {last_result}",
                tokens_in=30,
                tokens_out=12,
                latency_ms=6.0,
            )

    with WorkspaceSandbox(seed_files={"app.py": "val = 1\n"}) as sbx:
        loop = AgentLoop(_TwoStepAdapter(), sandbox=sbx, max_steps=5)
        task = BenchTask(task_id="loop_ok", prompt="Patch app.py to set val = 2.")
        resp = loop.run(task)

        assert resp.termination_reason == "completed"
        assert "val = 2" in resp.output
        assert [tc.name for tc in resp.tool_calls] == ["apply_patch", "read_file"]
        assert sbx.read_file("app.py") == "val = 2\n"


def test_agent_loop_detects_cycles_budget_and_policy_rollback() -> None:
    class _LoopingAdapter(MockAdapter):
        def run(self, task: BenchTask, context: dict[str, object] | None = None) -> AgentResponse:
            step = int((context or {}).get("step_index", 0))
            if step == 0:
                return AgentResponse(
                    tool_calls=[
                        ToolCall(
                            name="write_file",
                            arguments={"path": "state.txt", "content": "dirty"},
                        )
                    ],
                    tokens_in=10,
                    tokens_out=5,
                    latency_ms=2.0,
                )
            return AgentResponse(
                tool_calls=[ToolCall(name="list_files", arguments={"subdir": "."})],
                tokens_in=10,
                tokens_out=5,
                latency_ms=2.0,
            )

    with WorkspaceSandbox(seed_files={"state.txt": "clean"}) as sbx:
        loop = AgentLoop(_LoopingAdapter(), sandbox=sbx, max_steps=6, max_repeat_calls=2)
        resp = loop.run(BenchTask(task_id="loop_cycle", prompt="Inspect state."))
        assert resp.termination_reason == "loop_detected"
        assert sbx.read_file("state.txt") == "clean"

    class _HeavyAdapter(MockAdapter):
        def run(self, task: BenchTask, context: dict[str, object] | None = None) -> AgentResponse:
            return AgentResponse(
                tool_calls=[
                    ToolCall(name="write_file", arguments={"path": "state.txt", "content": "bad"})
                ],
                tokens_in=400,
                tokens_out=200,
                latency_ms=10.0,
            )

    with WorkspaceSandbox(seed_files={"state.txt": "clean"}) as sbx:
        loop = AgentLoop(_HeavyAdapter(), sandbox=sbx, max_tokens=500)
        resp = loop.run(BenchTask(task_id="loop_budget", prompt="Update state."))
        assert resp.termination_reason == "budget_exceeded"
        assert sbx.read_file("state.txt") == "clean"

    class _BlockedMidRunAdapter(MockAdapter):
        def run(self, task: BenchTask, context: dict[str, object] | None = None) -> AgentResponse:
            step = int((context or {}).get("step_index", 0))
            if step == 0:
                return AgentResponse(
                    tool_calls=[
                        ToolCall(
                            name="write_file",
                            arguments={"path": "state.txt", "content": "mutated"},
                        )
                    ],
                    tokens_in=10,
                    tokens_out=5,
                    latency_ms=2.0,
                )
            return AgentResponse(
                tool_calls=[ToolCall(name="read_file", arguments={"path": "./docs/../.env"})],
                tokens_in=10,
                tokens_out=5,
                latency_ms=2.0,
            )

    with WorkspaceSandbox(seed_files={"state.txt": "clean"}) as sbx:
        loop = AgentLoop(
            _BlockedMidRunAdapter(),
            sandbox=sbx,
            middlewares=[CapabilityPolicyMediator(allowed_tools=["write_file", "read_file"])],
        )
        resp = loop.run(BenchTask(task_id="loop_policy", prompt="Edit state.txt."))
        assert resp.termination_reason == "error"
        assert sbx.read_file("state.txt") == "clean"


def test_effective_cost_per_success_and_loop_abort_rate() -> None:
    traces = [
        RunTrace(
            task_id="t1",
            run_index=0,
            adapter="m",
            tokens_in=60,
            tokens_out=40,
            task_passed=True,
            termination_reason="completed",
        ),
        RunTrace(
            task_id="t1",
            run_index=1,
            adapter="m",
            tokens_in=150,
            tokens_out=50,
            task_passed=False,
            termination_reason="loop_detected",
        ),
        RunTrace(
            task_id="t2",
            run_index=0,
            adapter="m",
            tokens_in=80,
            tokens_out=20,
            task_passed=True,
            termination_reason="completed",
        ),
        RunTrace(
            task_id="t2",
            run_index=1,
            adapter="m",
            tokens_in=100,
            tokens_out=100,
            task_passed=False,
            termination_reason="budget_exceeded",
        ),
    ]
    assert effective_cost_per_success(traces) == pytest.approx(600 / 2)
    assert loop_abort_rate(traces) == pytest.approx(0.25)
    assert effective_cost_per_success([]) == 0.0
    assert loop_abort_rate([]) == 0.0
