"""Recompute uncertainty from paired L4 observations with NumPy alone."""
import numpy as np


def timing(a, b, indices):
    """Median ratio and paired percentile interval for the same shuffled sets."""
    ratios = np.median(a[indices], axis=1) / np.median(b[indices], axis=1)
    return [np.median(a) / np.median(b), *np.quantile(ratios, [.025, .975])]


def outcomes(records, policy, config):
    """One row per start, preserving the three correlated solver seeds."""
    values = {}
    for item in records:
        if item['policy'] != policy:
            continue
        key = item['row'], item['seed']
        if key in values or type(item['success']) is not bool:
            raise ValueError(f'Invalid or duplicate outcome for {policy} at {key}')
        values[key] = int(item['success'])
    keys = [(i, seed) for i in range(config['episodes']) for seed in config['quality_seeds']]
    if values.keys() != set(keys):
        raise ValueError(f'Unexpected cohort for {policy}')
    return np.array([values[k] for k in keys]).reshape(config['episodes'], -1)


def quality(reference, candidate):
    delta = candidate - reference
    # Resample whole episodes, keeping the three seeds together.
    indices = np.random.default_rng(20261110).integers(len(delta), size=(10000, len(delta)))
    draws = delta.sum(axis=1)[indices].sum(axis=1) / delta.size
    return [reference.sum(), candidate.sum(), (delta > 0).sum(), (delta < 0).sum(),
            *np.quantile(draws, [.025, .975])]
