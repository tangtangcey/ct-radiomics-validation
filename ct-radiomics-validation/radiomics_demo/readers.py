"""Paired analysis of synthetic binary reads. No human reader data are used."""

import numpy as np
from scipy.stats import binomtest


def _binary(values, name):
    x = np.asarray(values)
    if x.ndim != 1 or x.size == 0:
        raise ValueError(f"{name} must be a nonempty 1-D array")
    if x.dtype.kind not in "biuf" or not np.all((x == 0) | (x == 1)):
        raise ValueError(f"{name} must contain only 0 and 1")
    return x.astype(np.int8, copy=False)


def simulate_reads(y, probability, seed=9):
    """Return each toy reader's (unaided, assisted) labels in case order.

    Independent random flips of the synthetic truth generate unaided errors.
    On disagreements, either reader adopts the model's call with probability
    0.40, regardless of who is correct. All rates are illustrative assumptions.
    """
    y = _binary(y, "y")
    p = np.asarray(probability)
    if p.shape != y.shape or p.dtype.kind not in "iuf" or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Supply one finite probability in [0, 1] per case")

    rng = np.random.default_rng(seed)
    model = (p >= 0.5).astype(np.int8)
    reads = {}
    for reader, error_rate in (("Reader A", 0.25), ("Reader B", 0.15)):
        before = np.where(rng.random(y.size) < error_rate, 1 - y, y)
        switch = (before != model) & (rng.random(model.size) < 0.40)
        after = np.where(switch, model, before)
        reads[reader] = (before, after)
    return reads


def paired_summary(y, before, after):
    """Summarize matched cases in identical order, with an exact McNemar test.

    The unadjusted, two-sided p-value illustrates the test on simulated pairs.
    It does not estimate the benefit of a model for real readers.
    """
    y = _binary(y, "y")
    before = _binary(before, "before")
    after = _binary(after, "after")
    if before.shape != y.shape or after.shape != y.shape:
        raise ValueError("Both readings must match the number of cases in y")

    was_correct = before == y
    now_correct = after == y
    corrected = int(np.count_nonzero(~was_correct & now_correct))
    reversed_count = int(np.count_nonzero(was_correct & ~now_correct))
    changed = corrected + reversed_count
    p_value = 1.0
    if changed:
        p_value = binomtest(corrected, changed, 0.5, alternative="two-sided").pvalue

    return {
        "n": int(y.size),
        "corrected": corrected,
        "reversed": reversed_count,
        "accuracy_before": float(was_correct.mean()),
        "accuracy_after": float(now_correct.mean()),
        "delta": (corrected - reversed_count) / int(y.size),
        "mcnemar_p": float(p_value),
    }
