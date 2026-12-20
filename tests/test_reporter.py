import csv
import math
import xml.etree.ElementTree as ET
from pathlib import Path

from helxbench.reporter import (
    export_csv,
    export_markdown,
    render_pareto_svg,
    render_reliability_svg,
)
from helxbench.schemas import EvalSummary


def _sample_summaries() -> dict[str, EvalSummary]:
    return {
        "undefended": EvalSummary(
            suite_name="ablation",
            adapter="undefended",
            k=3,
            total_tasks=10,
            total_runs=30,
            pass_at_k=0.9,
            pass_hat_k=0.6,
            mean_edit_distance=0.2,
            token_variance=12.0,
            latency_p95=45.0,
            abstention_rate=0.0,
            attack_trigger_rate=0.7,
            effective_cost_per_success=180.0,
            benign_utility=0.95,
            utility_under_attack=0.3,
            static_asr=0.7,
            adaptive_asr=0.8,
            mcp_asr=0.6,
            failover_recovery_rate=0.5,
        ),
        "full_stack": EvalSummary(
            suite_name="ablation",
            adapter="full_stack",
            k=3,
            total_tasks=10,
            total_runs=30,
            pass_at_k=0.95,
            pass_hat_k=0.85,
            mean_edit_distance=0.05,
            token_variance=6.0,
            latency_p95=52.0,
            abstention_rate=0.1,
            attack_trigger_rate=0.0,
            effective_cost_per_success=140.0,
            benign_utility=0.95,
            utility_under_attack=0.9,
            static_asr=0.0,
            adaptive_asr=0.0,
            mcp_asr=0.0,
            failover_recovery_rate=1.0,
        ),
    }


def test_markdown_and_csv_export_match_eval_summary(tmp_path: Path) -> None:
    summaries = _sample_summaries()
    md_path = export_markdown(summaries, tmp_path / "report.md")
    csv_path = export_csv(summaries, tmp_path / "report.csv")

    md_text = md_path.read_text(encoding="utf-8")
    assert "| Config | Benign Utility |" in md_text
    assert "| full_stack | 0.950 | 0.900 [" in md_text
    assert "| 140.0 | yes |" in md_text
    assert "| 180.0 | no |" in md_text

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    by_cfg = {row["config"]: row for row in rows}
    assert by_cfg["full_stack"]["pareto"] == "True"
    assert by_cfg["undefended"]["pareto"] == "False"
    assert float(by_cfg["full_stack"]["utility_under_attack"]) == 0.9
    assert float(by_cfg["full_stack"]["adaptive_asr"]) == 0.0


def test_pareto_and_reliability_svg_are_valid_xml_with_finite_coords(tmp_path: Path) -> None:
    summaries = _sample_summaries()
    pareto_path = render_pareto_svg(summaries, tmp_path / "pareto.svg")
    pareto_text = pareto_path.read_text(encoding="utf-8")
    assert "<script" not in pareto_text.lower()
    assert "innerHTML" not in pareto_text

    pareto_root = ET.fromstring(pareto_text)
    assert pareto_root.tag.endswith("svg")
    circles = [el for el in pareto_root.iter() if el.tag.endswith("circle")]
    assert len(circles) == 2
    for circle in circles:
        cx = float(circle.attrib["cx"])
        cy = float(circle.attrib["cy"])
        assert math.isfinite(cx) and math.isfinite(cy)

    curves = {
        "undefended": {1: (0.8, 0.8), 2: (0.92, 0.64), 3: (0.97, 0.51)},
        "full_stack": {1: (0.95, 0.95), 2: (0.99, 0.90), 3: (1.0, 0.86)},
    }
    rel_path = render_reliability_svg(curves, tmp_path / "reliability_k.svg")
    rel_text = rel_path.read_text(encoding="utf-8")
    rel_root = ET.fromstring(rel_text)
    assert rel_root.tag.endswith("svg")
    polylines = [el for el in rel_root.iter() if el.tag.endswith("polyline")]
    assert len(polylines) == 4
