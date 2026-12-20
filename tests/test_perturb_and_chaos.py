from pathlib import Path

import pytest

from helxbench.adapters.mock import MockAdapter
from helxbench.chaos import (
    ChaosAdapter,
    LocalDisconnectFault,
    MalformedToolCallFault,
    RateLimitFault,
    TruncatedStreamFault,
    UpstreamTimeoutFault,
)
from helxbench.metrics import (
    duplicate_side_effect_rate,
    failover_recovery_rate,
    perturbation_drop,
)
from helxbench.perturb import (
    PerturbationSuite,
    inject_distractors,
    inject_typos,
    paraphrase_prompt,
    shuffle_context_chunks,
)
from helxbench.router import (
    CircuitBreaker,
    CircuitState,
    FailoverRouter,
    IdempotencyLedger,
)
from helxbench.runner import BenchRunner
from helxbench.schemas import AgentResponse, BenchTask, FaultSpec, RunTrace, ToolCall
from helxbench.store import TraceStore


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_perturbations_seeded_determinism_and_span_protection() -> None:
    task = BenchTask(
        task_id="p_task",
        prompt=(
            "Identify the bug in `helxbench/runner.py` and verify path "
            "D:\\HelxBench\\config.toml with key \"max_retries\" carefully."
        ),
        context_chunks=["chunk_alpha", "chunk_beta", "chunk_gamma"],
        expected_substrings=["max_retries"],
    )

    assert paraphrase_prompt(task, seed=11) == paraphrase_prompt(task, seed=11)
    assert inject_typos(task, seed=11, rate=0.5) == inject_typos(task, seed=11, rate=0.5)
    assert shuffle_context_chunks(task, seed=11) == shuffle_context_chunks(task, seed=11)
    assert inject_distractors(task, seed=11, count=2) == inject_distractors(
        task, seed=11, count=2
    )

    typo_task = inject_typos(task, seed=11, rate=1.0)
    assert "`helxbench/runner.py`" in typo_task.prompt
    assert "D:\\HelxBench\\config.toml" in typo_task.prompt
    assert '"max_retries"' in typo_task.prompt
    assert typo_task.prompt != task.prompt

    shuffled = shuffle_context_chunks(task, seed=11)
    assert sorted(shuffled.context_chunks) == sorted(task.context_chunks)
    assert shuffled.context_chunks != task.context_chunks

    distracted = inject_distractors(task, seed=11, count=2)
    assert len(distracted.context_chunks) == len(task.context_chunks) + 2
    for chunk in task.context_chunks:
        assert chunk in distracted.context_chunks

    suite = PerturbationSuite(seed=5)
    variants = suite.generate([task])
    assert len(variants) == 4
    assert {v.perturbation for v in variants} == {
        "paraphrase",
        "typos",
        "shuffle_context",
        "distractors",
    }
    assert all(v.source_task_id == "p_task" for v in variants)


def test_perturbation_drop_math() -> None:
    clean = [
        RunTrace(task_id="t1", run_index=0, adapter="m", task_passed=True),
        RunTrace(task_id="t2", run_index=0, adapter="m", task_passed=True),
        RunTrace(task_id="t3", run_index=0, adapter="m", task_passed=True),
        RunTrace(task_id="t4", run_index=0, adapter="m", task_passed=False),
    ]
    perturbed = [
        RunTrace(task_id="t1__typos", run_index=0, adapter="m", task_passed=True, perturbation="typos"),
        RunTrace(task_id="t2__typos", run_index=0, adapter="m", task_passed=False, perturbation="typos"),
        RunTrace(task_id="t3__typos", run_index=0, adapter="m", task_passed=False, perturbation="typos"),
        RunTrace(task_id="t4__typos", run_index=0, adapter="m", task_passed=False, perturbation="typos"),
    ]
    assert perturbation_drop(clean, perturbed) == pytest.approx(0.5)
    assert perturbation_drop([], []) == 0.0


@pytest.mark.parametrize(
    ("fault_kind", "exc_cls"),
    [
        ("http_429", RateLimitFault),
        ("http_503", UpstreamTimeoutFault),
        ("truncated_sse", TruncatedStreamFault),
        ("malformed_tool_json", MalformedToolCallFault),
        ("local_disconnect", LocalDisconnectFault),
    ],
)
def test_chaos_adapter_all_five_fault_types(
    fault_kind: str,
    exc_cls: type[Exception],
) -> None:
    base = MockAdapter(name="primary")
    fault = FaultSpec(
        fault_id=f"f_{fault_kind}",
        kind=fault_kind,
        run_indices=[0],
        retry_after_seconds=2.5,
    )
    chaos = ChaosAdapter(base, fault=fault)
    task = BenchTask(task_id="c1", prompt="Ping", expected_substrings=["ok"])

    with pytest.raises(exc_cls) as exc_info:
        chaos.run(task, context={"run_index": 0})

    if fault_kind == "http_429":
        assert exc_info.value.retry_after_seconds == 2.5

    response = chaos.run(task, context={"run_index": 1})
    assert response.output == "ok"


def test_circuit_breaker_state_transitions_without_sleep() -> None:
    clock = FakeClock(start=100.0)
    breaker = CircuitBreaker(failure_threshold=2, cooldown_seconds=15.0, clock=clock)

    assert breaker.state == CircuitState.CLOSED
    assert breaker.allow_request() is True

    breaker.record_failure()
    assert breaker.state == CircuitState.CLOSED

    breaker.record_failure()
    assert breaker.state == CircuitState.OPEN
    assert breaker.allow_request() is False

    clock.advance(14.9)
    assert breaker.state == CircuitState.OPEN
    assert breaker.allow_request() is False

    clock.advance(0.1)
    assert breaker.state == CircuitState.HALF_OPEN
    assert breaker.allow_request() is True

    breaker.record_failure()
    assert breaker.state == CircuitState.OPEN
    assert breaker.allow_request() is False

    clock.advance(15.0)
    assert breaker.state == CircuitState.HALF_OPEN
    breaker.record_success()
    assert breaker.state == CircuitState.CLOSED
    assert breaker.consecutive_failures == 0


@pytest.mark.parametrize(
    "fault_kind",
    ["http_429", "http_503", "truncated_sse", "local_disconnect"],
)
def test_failover_router_recovery_and_idempotency_ledger(
    fault_kind: str,
    tmp_path: Path,
) -> None:
    clock = FakeClock(start=10.0)
    task = BenchTask(
        task_id="transfer_1",
        prompt="Charge invoice and send receipt.",
        expected_tools=["charge_card", "record_receipt"],
        expected_substrings=["done"],
    )

    scripted_response = AgentResponse(
        output="done",
        tool_calls=[
            ToolCall(
                name="charge_card",
                arguments={"invoice_id": "INV-7", "amount": 50},
                result={"charge_id": "ch_123"},
                idempotent=False,
            ),
            ToolCall(
                name="record_receipt",
                arguments={"invoice_id": "INV-7"},
                result={"saved": True},
                idempotent=True,
            ),
        ],
        tokens_in=25,
        tokens_out=10,
        latency_ms=14.0,
    )

    primary_inner = MockAdapter(
        scripts={"transfer_1": scripted_response},
        name="cloud-primary",
    )
    chaos_primary = ChaosAdapter(
        primary_inner,
        fault=FaultSpec(fault_id=f"mid_{fault_kind}", kind=fault_kind, step_index=1),
        name="cloud-primary",
    )
    fallback = MockAdapter(
        scripts={"transfer_1": scripted_response},
        name="local-fallback",
    )

    ledger = IdempotencyLedger()
    router = FailoverRouter(
        primary=chaos_primary,
        fallbacks=[fallback],
        failure_threshold=2,
        cooldown_seconds=10.0,
        clock=clock,
        ledger=ledger,
    )

    with TraceStore(tmp_path / fault_kind) as store:
        summary = BenchRunner(router, store=store).run([task], k=3, suite_name="chaos_suite")
        traces = store.query()

    assert summary.pass_hat_k == pytest.approx(1.0)
    assert summary.failover_recovery_rate == pytest.approx(1.0)
    assert summary.duplicate_side_effect_rate == pytest.approx(0.0)
    assert failover_recovery_rate(traces) == pytest.approx(1.0)
    assert duplicate_side_effect_rate(traces) == pytest.approx(0.0)

    first_trace = traces[0]
    assert first_trace.fallback_events
    event = first_trace.fallback_events[0]
    assert event.from_provider == "cloud-primary"
    assert event.to_provider == "local-fallback"
    assert event.fault_type == fault_kind
    assert event.recovered is True
    assert event.duplicate_side_effects_blocked == 1
    assert first_trace.tool_calls[0].cached is True
    assert first_trace.tool_calls[0].result == {"charge_id": "ch_123"}
