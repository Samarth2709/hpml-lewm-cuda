"""Bootstrap confidence intervals, paired speedups, McNemar test, and cluster-bootstrap quality gate.

Uses only the Python standard library and NumPy.
"""
import math
import numpy as np


def bootstrap_median_ci(samples, resamples=10000, seed=20261109, confidence=0.95):
    """Percentile bootstrap CI for the median of `samples`."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        raise ValueError('samples must be non-empty')
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(resamples, arr.size))
    medians = np.median(arr[idx], axis=1)
    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(medians, [alpha, 1.0 - alpha])
    return [float(lo), float(hi)]


def bootstrap_speedup_ci(ref_samples, var_samples, resamples=10000, seed=20261109, confidence=0.95):
    """Paired percentile bootstrap CI for median(ref) / median(var)."""
    ref = np.asarray(ref_samples, dtype=np.float64)
    var = np.asarray(var_samples, dtype=np.float64)
    if ref.size == 0 or ref.size != var.size:
        raise ValueError('ref_samples and var_samples must have the same non-zero length')
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, ref.size, size=(resamples, ref.size))
    ratios = np.median(ref[idx], axis=1) / np.median(var[idx], axis=1)
    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(ratios, [alpha, 1.0 - alpha])
    return dict(ratio=float(np.median(ref) / np.median(var)), ci=[float(lo), float(hi)],
                confidence=confidence, resamples=resamples)


def summarize_timings(samples, resamples=10000, seed=20261109, confidence=0.95):
    """Summary statistics for latency samples in milliseconds."""
    arr = np.asarray(samples, dtype=np.float64)
    q25, q50, q75, p95 = np.quantile(arr, [0.25, 0.50, 0.75, 0.95])
    return dict(
        n=int(arr.size),
        median_ms=float(q50),
        median_ci_ms=bootstrap_median_ci(arr, resamples=resamples, seed=seed, confidence=confidence),
        p95_ms=float(p95),
        iqr_ms=float(q75 - q25),
        mean_ms=float(arr.mean()),
        min_ms=float(arr.min()),
        max_ms=float(arr.max()),
    )


def mcnemar_exact_p(losses, gains):
    """Exact two-sided McNemar p-value (binomial test on discordant pairs, p = 0.5)."""
    n = int(losses) + int(gains)
    if n == 0:
        return 1.0
    k = min(int(losses), int(gains))
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return float(min(1.0, 2.0 * tail))


def cluster_bootstrap_difference_ci(ref_successes, var_successes, cluster_ids,
                                    resamples=10000, seed=20261110, confidence=0.95):
    """Two-sided cluster-bootstrap CI for (variant - reference) success rate.

    Resamples clusters (episodes) with replacement so all solver seeds of an episode stay together.
    """
    ref = np.asarray(ref_successes, dtype=np.float64)
    var = np.asarray(var_successes, dtype=np.float64)
    clusters = np.asarray(cluster_ids)
    if ref.size == 0 or not (ref.size == var.size == clusters.size):
        raise ValueError('Mismatched or empty inputs for cluster bootstrap')
    unique_clusters = np.unique(clusters)
    # Sum differences and counts per cluster so resampling clusters is vectorized and exact.
    diffs_by_cluster = np.array([float((var[clusters == c] - ref[clusters == c]).sum()) for c in unique_clusters])
    counts_by_cluster = np.array([float((clusters == c).sum()) for c in unique_clusters])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, unique_clusters.size, size=(resamples, unique_clusters.size))
    boot_diffs = diffs_by_cluster[idx].sum(axis=1) / counts_by_cluster[idx].sum(axis=1)
    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(boot_diffs, [alpha, 1.0 - alpha])
    return [float(lo), float(hi)]


def quality_gate(records, reference_policy, variant_policy, margin=0.075,
                 resamples=10000, seed=20261110, confidence=0.95):
    """Evaluate paired closed-loop quality gate: pass if 95% cluster-bootstrap CI lower bound > -margin."""
    ref_map = {(r['row'], r['seed']): bool(r['success']) for r in records if r['policy'] == reference_policy}
    var_map = {(r['row'], r['seed']): bool(r['success']) for r in records if r['policy'] == variant_policy}
    keys = sorted(set(ref_map) & set(var_map))
    if not keys:
        raise ValueError(f'No paired episodes found between {reference_policy!r} and {variant_policy!r}')
    ref_s = [ref_map[k] for k in keys]
    var_s = [var_map[k] for k in keys]
    clusters = [k[0] for k in keys]
    gains = sum(v and not b for b, v in zip(ref_s, var_s))
    losses = sum(b and not v for b, v in zip(ref_s, var_s))
    n = len(keys)
    ref_rate = sum(ref_s) / n
    var_rate = sum(var_s) / n
    obs_diff = var_rate - ref_rate
    ci = cluster_bootstrap_difference_ci(ref_s, var_s, clusters, resamples=resamples, seed=seed, confidence=confidence)
    return dict(
        reference=reference_policy,
        variant=variant_policy,
        paired_cases=n,
        clusters=len(set(clusters)),
        reference_successes=int(sum(ref_s)),
        variant_successes=int(sum(var_s)),
        reference_rate=float(ref_rate),
        variant_rate=float(var_rate),
        difference=float(obs_diff),
        ci_95=ci,
        margin=float(margin),
        passed=bool(ci[0] > -margin),
        gained=int(gains),
        lost=int(losses),
        mcnemar_p=mcnemar_exact_p(losses, gains),
    )
