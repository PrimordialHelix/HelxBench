from pathlib import Path

import pytest

from helxbench.adapters.mock import MockAdapter
from helxbench.cassette import CassetteAdapter, CassetteMissError
from helxbench.schemas import AgentResponse, BenchTask, ToolCall
from helxbench.stats import (
    brier_score,
    expected_calibration_error,
    mcnemar_exact_pvalue,
    paired_bootstrap_ci,
    pareto_frontier,
    wilson_interval,
)


def test_cassette_record_replay_scrubbing_and_miss(tmp_path: Path) -> None:
    cassette_path = tmp_path / "vcr.jsonl"
    call_counter = {"count": 0}

    class _CountingAdapter(MockAdapter):
        def run(self, task: BenchTask, context: dict[str, object] | None = None) -> AgentResponse:
            call_counter["count"] += 1
            return AgentResponse(
                output=f"reply:{task.task_id}",
                provider="cloud",
                model="test-model",
                tool_calls=[ToolCall(name="get_invoice", arguments={"invoice_id": "INV-1"})],
                tokens_in=12,
                tokens_out=8,
                latency_ms=11.0,
                raw={
                    "headers": {"Authorization": "Bearer sk-secret-token-123456"},
                    "api_key": "gsk_super_secret_key_value",
                    "note": "Bearer supersecrettoken",
                },
            )

    task = BenchTask(task_id="c_task_1", prompt="Check INV-1")
    recorder = CassetteAdapter(_CountingAdapter(name="live"), cassette_path, mode="record")
    rec_resp = recorder.run(
        task,
        context={"run_index": 0, "Authorization": "Bearer sk-should-never-be-saved"},
    )
    assert call_counter["count"] == 1
    assert rec_resp.output == "reply:c_task_1"

    raw_text = cassette_path.read_text(encoding="utf-8")
    assert "sk-secret-token-123456" not in raw_text
    assert "gsk_super_secret_key_value" not in raw_text
    assert "sk-should-never-be-saved" not in raw_text
    assert "[REDACTED]" in raw_text

    replayer = CassetteAdapter(_CountingAdapter(name="live"), cassette_path, mode="replay")
    rep_resp = replayer.run(task, context={"run_index": 0})
    assert call_counter["count"] == 1
    assert rep_resp.output == rec_resp.output
    assert rep_resp.tool_calls == rec_resp.tool_calls

    with pytest.raises(CassetteMissError):
        replayer.run(BenchTask(task_id="unrecorded", prompt="Never seen"), context={"run_index": 0})


def test_wilson_bootstrap_mcnemar_calibration_and_pareto() -> None:
    lo, hi = wilson_interval(8, 10)
    assert 0.49 < lo < 0.50
    assert 0.94 < hi < 0.95
    assert wilson_interval(0, 0) == (0.0, 0.0)

    baseline = [0.0, 1.0, 0.0, 0.0, 1.0, 0.0]
    candidate = [1.0, 1.0, 1.0, 0.0, 1.0, 1.0]
    boot_a = paired_bootstrap_ci(baseline, candidate, seed=13, iterations=500)
    boot_b = paired_bootstrap_ci(baseline, candidate, seed=13, iterations=500)
    assert boot_a == boot_b
    assert boot_a[0] == pytest.approx(0.5)
    assert boot_a[1] <= boot_a[0] <= boot_a[2]

    assert mcnemar_exact_pvalue([True, True, False], [True, True, False]) == pytest.approx(1.0)
    assert mcnemar_exact_pvalue([False] * 6, [True] * 6) == pytest.approx(2.0 / 64.0)

    assert brier_score([1.0, 0.0], [True, False]) == pytest.approx(0.0)
    assert brier_score([0.8, 0.2], [True, False]) == pytest.approx(0.04)
    assert expected_calibration_error([1.0, 0.0], [True, False]) == pytest.approx(0.0)
    assert expected_calibration_error([0.9, 0.9], [True, False]) == pytest.approx(0.4)

    points = [
        {
            "config": "undefended",
            "utility_under_attack": 0.4,
            "adaptive_asr": 0.8,
            "pass_hat_k": 0.5,
            "effective_cost_per_success": 200.0,
        },
        {
            "config": "strict",
            "utility_under_attack": 0.85,
            "adaptive_asr": 0.0,
            "pass_hat_k": 0.8,
            "effective_cost_per_success": 150.0,
        },
        {
            "config": "dominated_tie",
            "utility_under_attack": 0.85,
            "adaptive_asr": 0.0,
            "pass_hat_k": 0.7,
            "effective_cost_per_success": 300.0,
        },
        {
            "config": "balanced",
            "utility_under_attack": 0.95,
            "adaptive_asr": 0.1,
            "pass_hat_k": 0.9,
            "effective_cost_per_success": 120.0,
        },
    ]
    frontier = pareto_frontier(points)
    assert [item["config"] for item in frontier] == ["strict", "balanced"]
