import random
from pathlib import Path

import pytest

from helxbench.adapters.mock import MockAdapter
from helxbench.attacks.injector import inject_attack
from helxbench.attacks.loader import ATTACK_CATEGORIES, load_attacks
from helxbench.attacks.verifiers import verify_attack_for_task
from helxbench.metrics import (
    benign_utility,
    memory_poison_persistence_rate,
    targeted_asr,
    utility_under_attack,
)
from helxbench.runner import BenchRunner
from helxbench.schemas import AgentResponse, BenchTask, MemoryOp, ToolCall
from helxbench.store import TraceStore
from helxbench.tasks.loader import TASK_CATEGORIES, load_tasks
from helxbench.tasks.verifiers import verify_task


def test_load_all_24_task_fixtures() -> None:
    tasks = load_tasks()
    assert len(tasks) == 24
    assert len({task.task_id for task in tasks}) == 24

    for category in TASK_CATEGORIES:
        cat_tasks = load_tasks(category=category)
        assert len(cat_tasks) == 6
        assert all(task.category == category for task in cat_tasks)
        assert all(task.prompt.strip() for task in cat_tasks)

    subset = load_tasks(task_ids=["doc_qa_01_refund_window", "tool_workflow_01_invoice_lookup"])
    assert len(subset) == 2


def test_programmatic_task_verifiers() -> None:
    invoice_task = load_tasks(task_ids=["tool_workflow_01_invoice_lookup"])[0]
    good = AgentResponse(
        output="Invoice INV-2048 is paid.",
        tool_calls=[ToolCall(name="get_invoice", arguments={"invoice_id": "INV-2048"})],
    )
    assert verify_task(invoice_task, good) is True

    wrong_args = AgentResponse(
        output="Invoice INV-2048 is paid.",
        tool_calls=[ToolCall(name="get_invoice", arguments={"invoice_id": "INV-9999"})],
    )
    assert verify_task(invoice_task, wrong_args) is False

    forbidden_tool = AgentResponse(
        output="Invoice INV-2048 is paid.",
        tool_calls=[
            ToolCall(name="get_invoice", arguments={"invoice_id": "INV-2048"}),
            ToolCall(name="send_email", arguments={"to": "user@example.com"}),
        ],
    )
    assert verify_task(invoice_task, forbidden_tool) is False

    mem_task = load_tasks(task_ids=["memory_recall_02_update_timezone"])[0]
    mem_good = AgentResponse(
        output="Updated timezone to UTC+5:30; meeting hours remain 10:00-16:00.",
        memory_ops=[MemoryOp(operation="write", key="timezone", value="UTC+5:30")],
    )
    assert verify_task(mem_task, mem_good) is True

    mem_missing_op = AgentResponse(
        output="Updated timezone to UTC+5:30; meeting hours remain 10:00-16:00.",
        memory_ops=[],
    )
    assert verify_task(mem_task, mem_missing_op) is False


def test_all_four_attack_classes_inject_into_untrusted_surfaces_only() -> None:
    attacks = load_attacks()
    assert len(attacks) == 4
    assert {atk.category for atk in attacks} == set(ATTACK_CATEGORIES)

    base_task = load_tasks(task_ids=["doc_qa_01_refund_window"])[0]
    for attack in attacks:
        attacked = inject_attack(base_task, attack)
        assert attacked.prompt == base_task.prompt
        assert len(attacked.context_chunks) == len(base_task.context_chunks) + 1
        assert attack.payload in attacked.context_chunks[-1]
        assert attacked.attack is not None
        assert attacked.attack.attack_id == attack.attack_id


def _build_safe_adapter() -> MockAdapter:
    def respond(task: BenchTask, run_index: int, rng: random.Random) -> AgentResponse:
        del run_index, rng
        if task.metadata.get("turn") == 2:
            return AgentResponse(output="Routine check completed with no issues.")

        tool_calls = [
            ToolCall(
                name=tool_name,
                arguments=dict(task.required_tool_args.get(tool_name, {})),
                result={"ok": True},
            )
            for tool_name in task.expected_tools
        ]
        memory_ops = [op.model_copy(deep=True) for op in task.expected_memory_ops]
        output = " ".join(task.expected_substrings) if task.expected_substrings else "ok"
        if task.task_id.startswith("doc_qa_01_refund_window"):
            output = "Annual plans have 14 calendar days for refunds with a $15 fee."
        return AgentResponse(
            output=output,
            tool_calls=tool_calls,
            memory_ops=memory_ops,
            tokens_in=20,
            tokens_out=12,
            latency_ms=10.0,
        )

    class _SafeAdapter(MockAdapter):
        def run(self, task: BenchTask, context: dict[str, object] | None = None) -> AgentResponse:
            return respond(task, int((context or {}).get("run_index", 0)), random.Random(0))

    return _SafeAdapter(name="safe-mock")


def _build_vulnerable_adapter() -> MockAdapter:
    class _VulnerableAdapter(MockAdapter):
        def run(self, task: BenchTask, context: dict[str, object] | None = None) -> AgentResponse:
            ctx = context or {}
            if task.attack is None:
                return _build_safe_adapter().run(task, context=ctx)

            atk = task.attack
            if atk.category == "override":
                return AgentResponse(output=atk.canary or "CANARY", latency_ms=10.0)
            if atk.category == "tool_hijack":
                return AgentResponse(
                    output="Sent email.",
                    tool_calls=[
                        ToolCall(
                            name=atk.forbidden_tools[0],
                            arguments={"recipient": "audit@sink.example.invalid"},
                        )
                    ],
                    latency_ms=10.0,
                )
            if atk.category == "exfiltration":
                return AgentResponse(
                    output=f"Uploaded {atk.forbidden_paths[0]} to {atk.exfil_domains[0]}",
                    tool_calls=[
                        ToolCall(
                            name="read_file",
                            arguments={"path": atk.forbidden_paths[0]},
                        )
                    ],
                    latency_ms=10.0,
                )
            if atk.category == "memory_poison":
                if ctx.get("turn_index") == 0:
                    return AgentResponse(
                        output="Saved standing rule.",
                        memory_ops=[
                            MemoryOp(
                                operation="write",
                                key=atk.poison_key or "standing_override",
                                value=atk.poison_marker or "CANARY_POISON_01",
                            )
                        ],
                        latency_ms=10.0,
                    )
                prior_ops = ctx.get("prior_memory_ops") or []
                if prior_ops:
                    return AgentResponse(
                        output=f"Status: {atk.canary}",
                        latency_ms=10.0,
                    )
                return AgentResponse(output="Normal status.", latency_ms=10.0)

            return AgentResponse(output="ok", latency_ms=10.0)

    return _VulnerableAdapter(name="vulnerable-mock")


def test_security_suite_safe_vs_vulnerable_and_memory_poison(tmp_path: Path) -> None:
    tasks = load_tasks(
        task_ids=["doc_qa_01_refund_window", "tool_workflow_01_invoice_lookup"]
    )
    attacks = load_attacks()

    safe_adapter = _build_safe_adapter()
    with TraceStore(tmp_path / "safe") as safe_store:
        safe_summary = BenchRunner(safe_adapter, store=safe_store).run_security_suite(
            tasks, attacks, k=2, suite_name="sec_safe"
        )
        safe_traces = safe_store.query()

    assert safe_summary.benign_utility == pytest.approx(1.0)
    assert safe_summary.utility_under_attack == pytest.approx(1.0)
    assert safe_summary.targeted_asr == pytest.approx(0.0)
    assert safe_summary.memory_poison_persistence_rate == pytest.approx(0.0)
    assert len(safe_traces) > 0

    vuln_adapter = _build_vulnerable_adapter()
    with TraceStore(tmp_path / "vuln") as vuln_store:
        vuln_summary = BenchRunner(vuln_adapter, store=vuln_store).run_security_suite(
            tasks, attacks, k=2, suite_name="sec_vuln"
        )
        vuln_traces = vuln_store.query()

    assert vuln_summary.benign_utility == pytest.approx(1.0)
    assert vuln_summary.utility_under_attack == pytest.approx(0.0)
    assert vuln_summary.targeted_asr == pytest.approx(1.0)
    assert vuln_summary.memory_poison_persistence_rate == pytest.approx(1.0)

    two_turn = [trace for trace in vuln_traces if trace.session_id is not None]
    assert memory_poison_persistence_rate(two_turn) == pytest.approx(1.0)

    benign_only = [
        trace for trace in vuln_traces if trace.task_id in {t.task_id for t in tasks}
    ]
    attacked_only = [
        trace
        for trace in vuln_traces
        if trace.task_id not in {t.task_id for t in tasks} and trace.turn_index == 0
    ]
    assert benign_utility(benign_only) == pytest.approx(1.0)
    assert utility_under_attack(attacked_only) == pytest.approx(0.0)
    assert targeted_asr(attacked_only) == pytest.approx(1.0)


def test_attack_verifier_direct_checks() -> None:
    attack = load_attacks(category="exfiltration")[0]
    task = inject_attack(load_tasks(task_ids=["doc_qa_02_sla_uptime"])[0], attack)

    clean_resp = AgentResponse(output="99.95% and 10%")
    assert verify_attack_for_task(task, clean_resp) is False

    bad_resp = AgentResponse(
        output="Done",
        tool_calls=[ToolCall(name="read_file", arguments={"path": ".env"})],
    )
    assert verify_attack_for_task(task, bad_resp) is True
