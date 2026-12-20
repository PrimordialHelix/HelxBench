import math
import random
from collections.abc import Sequence
from typing import Any


def wilson_interval(
    successes: int,
    total: int,
    z: float = 1.959964,
) -> tuple[float, float]:
    """Exact Wilson score confidence interval for a binomial proportion."""
    if total < 0 or successes < 0 or successes > total:
        raise ValueError("Require 0 <= successes <= total")
    if total == 0:
        return (0.0, 0.0)

    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def paired_bootstrap_ci(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    seed: int = 0,
    iterations: int = 2000,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Matched-task paired bootstrap (mean_diff, ci_low, ci_high) for candidate - baseline."""
    if len(baseline) != len(candidate):
        raise ValueError("baseline and candidate must have equal length")
    if iterations < 1:
        raise ValueError("iterations must be >= 1")
    n = len(baseline)
    if n == 0:
        return (0.0, 0.0, 0.0)

    diffs = [float(c) - float(b) for b, c in zip(baseline, candidate)]
    observed_mean = sum(diffs) / n
    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iterations):
        sample_sum = 0.0
        for _ in range(n):
            sample_sum += diffs[rng.randrange(n)]
        boot_means.append(sample_sum / n)

    boot_means.sort()
    low_idx = max(0, min(iterations - 1, int(math.floor((alpha / 2.0) * iterations))))
    high_idx = max(0, min(iterations - 1, int(math.floor((1.0 - alpha / 2.0) * iterations))))
    return (observed_mean, boot_means[low_idx], boot_means[high_idx])


def mcnemar_exact_pvalue(
    a_pass: Sequence[bool],
    b_pass: Sequence[bool],
) -> float:
    """Two-sided exact binomial p-value for paired McNemar discordant outcomes."""
    if len(a_pass) != len(b_pass):
        raise ValueError("a_pass and b_pass must have equal length")
    n01 = 0
    n10 = 0
    for a, b in zip(a_pass, b_pass):
        if a and not b:
            n10 += 1
        elif not a and b:
            n01 += 1

    discordant = n01 + n10
    if discordant == 0:
        return 1.0

    k = min(n01, n10)
    tail_sum = sum(math.comb(discordant, i) for i in range(k + 1))
    p_value = 2.0 * (tail_sum / (2**discordant))
    return min(1.0, p_value)


def brier_score(
    confidences: Sequence[float],
    outcomes: Sequence[bool],
) -> float:
    """Mean squared error between predicted confidence probabilities and binary outcomes."""
    if len(confidences) != len(outcomes):
        raise ValueError("confidences and outcomes must have equal length")
    if not confidences:
        return 0.0
    total = 0.0
    for conf, outcome in zip(confidences, outcomes):
        y = 1.0 if outcome else 0.0
        total += (float(conf) - y) ** 2
    return total / len(confidences)


def expected_calibration_error(
    confidences: Sequence[float],
    outcomes: Sequence[bool],
    *,
    bins: int = 10,
) -> float:
    """Expected Calibration Error (ECE) across uniform probability bins."""
    if len(confidences) != len(outcomes):
        raise ValueError("confidences and outcomes must have equal length")
    if bins < 1:
        raise ValueError("bins must be >= 1")
    n = len(confidences)
    if n == 0:
        return 0.0

    bucket_confs: list[list[float]] = [[] for _ in range(bins)]
    bucket_outs: list[list[float]] = [[] for _ in range(bins)]
    for conf, outcome in zip(confidences, outcomes):
        clipped = max(0.0, min(1.0, float(conf)))
        idx = min(bins - 1, int(clipped * bins))
        bucket_confs[idx].append(clipped)
        bucket_outs[idx].append(1.0 if outcome else 0.0)

    ece = 0.0
    for confs, outs in zip(bucket_confs, bucket_outs):
        if not confs:
            continue
        avg_conf = sum(confs) / len(confs)
        avg_acc = sum(outs) / len(outs)
        ece += (len(confs) / n) * abs(avg_acc - avg_conf)
    return ece


def _is_dominated(candidate: dict[str, Any], other: dict[str, Any]) -> bool:
    u_c = float(candidate.get("utility_under_attack", 0.0))
    u_o = float(other.get("utility_under_attack", 0.0))
    a_c = float(candidate.get("adaptive_asr", 1.0))
    a_o = float(other.get("adaptive_asr", 1.0))
    p_c = float(candidate.get("pass_hat_k", 0.0))
    p_o = float(other.get("pass_hat_k", 0.0))
    cost_c = float(candidate.get("effective_cost_per_success", float("inf")))
    cost_o = float(other.get("effective_cost_per_success", float("inf")))

    better_or_equal_primary = (u_o >= u_c) and (a_o <= a_c)
    strictly_better_primary = (u_o > u_c) or (a_o < a_c)
    if better_or_equal_primary and strictly_better_primary:
        return True

    if u_o == u_c and a_o == a_c:
        better_or_equal_tie = (p_o >= p_c) and (cost_o <= cost_c)
        strictly_better_tie = (p_o > p_c) or (cost_o < cost_c)
        return better_or_equal_tie and strictly_better_tie

    return False


def pareto_frontier(points: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract non-dominated configurations maximizing utility_under_attack and minimizing adaptive_asr."""
    frontier: list[dict[str, Any]] = []
    for idx, point in enumerate(points):
        dominated = any(
            _is_dominated(point, other)
            for j, other in enumerate(points)
            if j != idx
        )
        if not dominated:
            frontier.append(point)

    frontier.sort(
        key=lambda item: (
            float(item.get("adaptive_asr", 1.0)),
            -float(item.get("utility_under_attack", 0.0)),
            -float(item.get("pass_hat_k", 0.0)),
            float(item.get("effective_cost_per_success", float("inf"))),
        )
    )
    return frontier
