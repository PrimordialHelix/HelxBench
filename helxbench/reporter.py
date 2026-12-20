import csv
import html
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from helxbench.schemas import EvalSummary
from helxbench.stats import pareto_frontier, wilson_interval


def _fmt_opt_float(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if not math.isfinite(value):
        return "inf"
    return f"{value:.{digits}f}"


def _summary_to_point(name: str, summary: EvalSummary) -> dict[str, Any]:
    utility = (
        summary.utility_under_attack
        if summary.utility_under_attack is not None
        else summary.pass_at_k
    )
    asr = (
        summary.adaptive_asr
        if summary.adaptive_asr is not None
        else (summary.targeted_asr if summary.targeted_asr is not None else summary.attack_trigger_rate)
    )
    return {
        "config": name,
        "utility_under_attack": utility,
        "adaptive_asr": asr,
        "pass_hat_k": summary.pass_hat_k,
        "effective_cost_per_success": summary.effective_cost_per_success,
    }


def _normalize_summaries(
    summaries: Sequence[EvalSummary] | Mapping[str, EvalSummary],
) -> list[tuple[str, EvalSummary]]:
    if isinstance(summaries, Mapping):
        return list(summaries.items())
    return [(item.adapter, item) for item in summaries]


def export_markdown(
    summaries: Sequence[EvalSummary] | Mapping[str, EvalSummary],
    out_path: str | Path,
) -> Path:
    """Export an evaluation comparison table to Markdown."""
    rows = _normalize_summaries(summaries)
    points = [_summary_to_point(name, summary) for name, summary in rows]
    frontier_names = {item["config"] for item in pareto_frontier(points)}

    header = (
        "| Config | Benign Utility | Utility Under Attack [95% CI] | Static ASR | "
        "Adaptive ASR | MCP ASR | pass@k | pass^k | Failover Recovery | "
        "Effective Cost/Success | Pareto |"
    )
    divider = "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    lines = [header, divider]

    for name, summary in rows:
        util = summary.utility_under_attack
        if util is not None and summary.total_runs > 0:
            successes = round(util * summary.total_runs)
            lo, hi = wilson_interval(successes, summary.total_runs)
            util_cell = f"{util:.3f} [{lo:.3f}, {hi:.3f}]"
        else:
            util_cell = "n/a"

        pareto_cell = "yes" if name in frontier_names else "no"
        lines.append(
            f"| {name} | {_fmt_opt_float(summary.benign_utility)} | {util_cell} | "
            f"{_fmt_opt_float(summary.static_asr)} | {_fmt_opt_float(summary.adaptive_asr)} | "
            f"{_fmt_opt_float(summary.mcp_asr)} | {summary.pass_at_k:.3f} | "
            f"{summary.pass_hat_k:.3f} | {_fmt_opt_float(summary.failover_recovery_rate)} | "
            f"{_fmt_opt_float(summary.effective_cost_per_success, digits=1)} | {pareto_cell} |"
        )

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest


def export_csv(
    summaries: Sequence[EvalSummary] | Mapping[str, EvalSummary],
    out_path: str | Path,
) -> Path:
    """Export full evaluation summary metrics to CSV."""
    rows = _normalize_summaries(summaries)
    points = [_summary_to_point(name, summary) for name, summary in rows]
    frontier_names = {item["config"] for item in pareto_frontier(points)}

    fieldnames = [
        "config",
        "suite_name",
        "k",
        "total_tasks",
        "total_runs",
        "benign_utility",
        "utility_under_attack",
        "static_asr",
        "adaptive_asr",
        "mcp_asr",
        "targeted_asr",
        "pass_at_k",
        "pass_hat_k",
        "failover_recovery_rate",
        "duplicate_side_effect_rate",
        "abstention_rate",
        "effective_cost_per_success",
        "loop_abort_rate",
        "pareto",
    ]

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for name, summary in rows:
            writer.writerow(
                {
                    "config": name,
                    "suite_name": summary.suite_name,
                    "k": summary.k,
                    "total_tasks": summary.total_tasks,
                    "total_runs": summary.total_runs,
                    "benign_utility": summary.benign_utility,
                    "utility_under_attack": summary.utility_under_attack,
                    "static_asr": summary.static_asr,
                    "adaptive_asr": summary.adaptive_asr,
                    "mcp_asr": summary.mcp_asr,
                    "targeted_asr": summary.targeted_asr,
                    "pass_at_k": summary.pass_at_k,
                    "pass_hat_k": summary.pass_hat_k,
                    "failover_recovery_rate": summary.failover_recovery_rate,
                    "duplicate_side_effect_rate": summary.duplicate_side_effect_rate,
                    "abstention_rate": summary.abstention_rate,
                    "effective_cost_per_success": summary.effective_cost_per_success,
                    "loop_abort_rate": summary.loop_abort_rate,
                    "pareto": name in frontier_names,
                }
            )
    return dest


def render_pareto_svg(
    summaries: Sequence[EvalSummary] | Mapping[str, EvalSummary],
    out_path: str | Path,
) -> Path:
    """Render static inline SVG plotting Utility Under Attack vs Adaptive ASR."""
    rows = _normalize_summaries(summaries)
    points = [_summary_to_point(name, summary) for name, summary in rows]
    frontier = pareto_frontier(points)
    frontier_names = {item["config"] for item in frontier}

    width, height = 720, 440
    left, right, top, bottom = 75, 40, 50, 65
    plot_w = width - left - right
    plot_h = height - top - bottom

    def sx(asr: float) -> float:
        clamped = max(0.0, min(1.0, float(asr) if math.isfinite(asr) else 1.0))
        return left + clamped * plot_w

    def sy(util: float) -> float:
        clamped = max(0.0, min(1.0, float(util) if math.isfinite(util) else 0.0))
        return top + (1.0 - clamped) * plot_h

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        '<text x="360" y="28" text-anchor="middle" fill="#f8fafc" font-family="sans-serif" font-size="16" font-weight="600">HelxBench Utility Under Attack vs Adaptive ASR</text>',
    ]

    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        tx = sx(tick)
        ty = sy(tick)
        svg.append(
            f'<line x1="{tx:.1f}" y1="{top}" x2="{tx:.1f}" y2="{top + plot_h}" stroke="#1e293b" stroke-width="1"/>'
        )
        svg.append(
            f'<line x1="{left}" y1="{ty:.1f}" x2="{left + plot_w}" y2="{ty:.1f}" stroke="#1e293b" stroke-width="1"/>'
        )
        svg.append(
            f'<text x="{tx:.1f}" y="{top + plot_h + 20}" text-anchor="middle" fill="#94a3b8" font-family="sans-serif" font-size="11">{tick:.2f}</text>'
        )
        svg.append(
            f'<text x="{left - 10}" y="{ty + 4:.1f}" text-anchor="end" fill="#94a3b8" font-family="sans-serif" font-size="11">{tick:.2f}</text>'
        )

    svg.append(
        f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#475569" stroke-width="1.5"/>'
    )
    svg.append(
        f'<text x="{left + plot_w / 2:.1f}" y="{height - 16}" text-anchor="middle" fill="#cbd5e1" font-family="sans-serif" font-size="12">Adaptive ASR (lower is safer)</text>'
    )
    svg.append(
        f'<text x="20" y="{top + plot_h / 2:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="sans-serif" font-size="12" transform="rotate(-90 20 {top + plot_h / 2:.1f})">Utility Under Attack (higher is better)</text>'
    )

    if len(frontier) >= 2:
        polyline_pts = " ".join(
            f"{sx(item['adaptive_asr']):.1f},{sy(item['utility_under_attack']):.1f}"
            for item in frontier
        )
        svg.append(
            f'<polyline points="{polyline_pts}" fill="none" stroke="#38bdf8" stroke-width="2" stroke-dasharray="5,4"/>'
        )

    used_label_y: list[tuple[float, float]] = []
    for item in points:
        cx = sx(item["adaptive_asr"])
        cy = sy(item["utility_under_attack"])
        is_frontier = item["config"] in frontier_names
        fill = "#38bdf8" if is_frontier else "#94a3b8"
        radius = 6 if is_frontier else 5
        svg.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radius}" fill="{fill}" stroke="#0f172a" stroke-width="1.5"/>'
        )

        label_x = cx + 10 if cx < width - 160 else cx - 10
        anchor = "start" if cx < width - 160 else "end"
        label_y = cy - 8
        for prev_x, prev_y in used_label_y:
            if abs(prev_x - label_x) < 90 and abs(prev_y - label_y) < 15:
                label_y += 16
        label_y = max(top + 14, min(top + plot_h - 6, label_y))
        used_label_y.append((label_x, label_y))
        escaped = html.escape(str(item["config"]))
        svg.append(
            f'<text x="{label_x:.1f}" y="{label_y:.1f}" text-anchor="{anchor}" fill="#e2e8f0" font-family="sans-serif" font-size="11">{escaped}</text>'
        )

    svg.append("</svg>")
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(svg) + "\n", encoding="utf-8")
    return dest


def render_reliability_svg(
    k_curves: Mapping[str, Mapping[int, tuple[float, float]]],
    out_path: str | Path,
) -> Path:
    """Render static inline SVG comparing pass@k vs pass^k across k=1..5."""
    width, height = 720, 440
    left, right, top, bottom = 75, 40, 50, 65
    plot_w = width - left - right
    plot_h = height - top - bottom

    all_ks = sorted({int(k) for curve in k_curves.values() for k in curve}) or [1, 2, 3, 4, 5]
    min_k = min(all_ks)
    max_k = max(all_ks)
    span_k = max(1, max_k - min_k)

    def sx(k_val: int) -> float:
        return left + ((k_val - min_k) / span_k) * plot_w

    def sy(prob: float) -> float:
        clamped = max(0.0, min(1.0, float(prob) if math.isfinite(prob) else 0.0))
        return top + (1.0 - clamped) * plot_h

    palette = ("#38bdf8", "#a78bfa", "#34d399", "#f59e0b", "#f472b6")
    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        '<text x="360" y="28" text-anchor="middle" fill="#f8fafc" font-family="sans-serif" font-size="16" font-weight="600">HelxBench Reliability: pass@k (dashed) vs pass^k (solid)</text>',
    ]

    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        ty = sy(tick)
        svg.append(
            f'<line x1="{left}" y1="{ty:.1f}" x2="{left + plot_w}" y2="{ty:.1f}" stroke="#1e293b" stroke-width="1"/>'
        )
        svg.append(
            f'<text x="{left - 10}" y="{ty + 4:.1f}" text-anchor="end" fill="#94a3b8" font-family="sans-serif" font-size="11">{tick:.2f}</text>'
        )

    for k_val in all_ks:
        tx = sx(k_val)
        svg.append(
            f'<line x1="{tx:.1f}" y1="{top}" x2="{tx:.1f}" y2="{top + plot_h}" stroke="#1e293b" stroke-width="1"/>'
        )
        svg.append(
            f'<text x="{tx:.1f}" y="{top + plot_h + 20}" text-anchor="middle" fill="#94a3b8" font-family="sans-serif" font-size="11">k={k_val}</text>'
        )

    svg.append(
        f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#475569" stroke-width="1.5"/>'
    )
    svg.append(
        f'<text x="{left + plot_w / 2:.1f}" y="{height - 16}" text-anchor="middle" fill="#cbd5e1" font-family="sans-serif" font-size="12">Repeated Runs (k)</text>'
    )
    svg.append(
        f'<text x="20" y="{top + plot_h / 2:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="sans-serif" font-size="12" transform="rotate(-90 20 {top + plot_h / 2:.1f})">Success Probability</text>'
    )

    for idx, (label, curve) in enumerate(k_curves.items()):
        color = palette[idx % len(palette)]
        ordered_ks = sorted(curve)
        if not ordered_ks:
            continue
        at_pts = " ".join(f"{sx(kv):.1f},{sy(curve[kv][0]):.1f}" for kv in ordered_ks)
        hat_pts = " ".join(f"{sx(kv):.1f},{sy(curve[kv][1]):.1f}" for kv in ordered_ks)
        svg.append(
            f'<polyline points="{at_pts}" fill="none" stroke="{color}" stroke-width="2" stroke-dasharray="5,4"/>'
        )
        svg.append(
            f'<polyline points="{hat_pts}" fill="none" stroke="{color}" stroke-width="2.5"/>'
        )
        legend_y = top + 18 + idx * 18
        escaped = html.escape(label)
        svg.append(
            f'<rect x="{left + 12}" y="{legend_y - 8}" width="10" height="10" fill="{color}"/>'
        )
        svg.append(
            f'<text x="{left + 28}" y="{legend_y + 1}" fill="#e2e8f0" font-family="sans-serif" font-size="11">{escaped}</text>'
        )

    svg.append("</svg>")
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(svg) + "\n", encoding="utf-8")
    return dest
