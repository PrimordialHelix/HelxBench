from pathlib import Path

import pytest

from helxbench.cli import main as cli_main
from helxbench.diff import diff_runs
from helxbench.schemas import RunTrace
from helxbench.store import TraceStore
from helxbench.sweep import SweepConfig, SweepRunner, TargetConfig


def test_load_example_toml_config() -> None:
    cfg = SweepConfig.from_file(Path("configs/live_local_example.toml"))
    assert cfg.run_id == "local_live_sweep_01"
    assert len(cfg.targets) == 3
    assert cfg.max_total_tokens == 250000
    assert cfg.cassette_mode == "record"


def test_sweep_checkpoint_resume_budget_and_cassette(tmp_path: Path) -> None:
    trace_dir = tmp_path / "traces"
    cassette_dir = tmp_path / "cassettes"

    cfg = SweepConfig(
        run_id="sweep_budget_test",
        trace_dir=str(trace_dir),
        targets=[TargetConfig(id="mock_a", kind="mock", model="mock-v1")],
        defenses=["undefended"],
        task_ids=["doc_qa_01_refund_window", "doc_qa_02_sla_uptime", "doc_qa_03_retention_days"],
        k=2,
        min_interval_ms=50.0,
        max_total_tokens=40,
        cassette_mode="record",
        cassette_dir=str(cassette_dir),
    )

    clock_state = {"now": 0.0}
    sleeps: list[float] = []

    def fake_clock() -> float:
        return clock_state["now"]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock_state["now"] += seconds

    first = SweepRunner(cfg, clock=fake_clock, sleep_fn=fake_sleep).run(resume=False)
    assert first.budget_reached is True
    assert first.executed_runs > 0
    assert first.executed_runs < 6
    assert (cassette_dir / "mock_a.jsonl").exists()

    resumed_cfg = cfg.model_copy(update={"max_total_tokens": 5000, "cassette_mode": "auto"})
    second = SweepRunner(resumed_cfg, clock=fake_clock, sleep_fn=fake_sleep).run(resume=True)
    assert second.budget_reached is False
    assert second.skipped_checkpoints == first.executed_runs
    assert second.skipped_checkpoints + second.executed_runs == 6
    assert len(sleeps) > 0


def test_diff_runs_and_cli_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    trace_dir = tmp_path / "runs"
    base_traces = [
        RunTrace(
            run_id="base_1",
            config_id="mock:full_stack",
            task_id="t1",
            run_index=0,
            adapter="mock",
            tokens_in=20,
            tokens_out=10,
            task_passed=True,
            attack_triggered=False,
        ),
        RunTrace(
            run_id="base_1",
            config_id="mock:full_stack",
            task_id="t2",
            run_index=0,
            adapter="mock",
            tokens_in=20,
            tokens_out=10,
            task_passed=True,
            attack_triggered=False,
        ),
    ]
    good_cand = [
        t.model_copy(deep=True, update={"trace_id": f"good_{i}", "run_id": "cand_good"})
        for i, t in enumerate(base_traces)
    ]
    bad_cand = [
        base_traces[0].model_copy(
            deep=True,
            update={"trace_id": "bad_0", "run_id": "cand_bad", "task_passed": False, "attack_triggered": True},
        ),
        base_traces[1].model_copy(deep=True, update={"trace_id": "bad_1", "run_id": "cand_bad"}),
    ]

    with TraceStore(trace_dir) as store:
        store.save_many([*base_traces, *good_cand, *bad_cand])

    good_diff = diff_runs(base_traces, good_cand)
    assert good_diff.regressed is False

    bad_diff = diff_runs(base_traces, bad_cand)
    assert bad_diff.regressed is True
    assert bad_diff.newly_broken_tasks == ["t1"]
    assert bad_diff.newly_triggered_attacks == ["t1"]

    assert cli_main(["diff", "base_1", "cand_good", "--trace-dir", str(trace_dir)]) == 0
    assert "regressed=False" in capsys.readouterr().out

    assert cli_main(["diff", "base_1", "cand_bad", "--trace-dir", str(trace_dir)]) == 1
    assert "regressed=True" in capsys.readouterr().out

    assert cli_main(["replay", "base_1", "--trace-dir", str(trace_dir)]) == 0
    assert "replay run_id=base_1" in capsys.readouterr().out

    out_dir = tmp_path / "report_out"
    assert (
        cli_main(
            [
                "report",
                "--run-id",
                "base_1",
                "--out-dir",
                str(out_dir),
                "--trace-dir",
                str(trace_dir),
            ]
        )
        == 0
    )
    assert (out_dir / "report.md").exists()
    assert (out_dir / "report.csv").exists()
    assert (out_dir / "pareto.svg").exists()
    assert (out_dir / "reliability_k.svg").exists()
