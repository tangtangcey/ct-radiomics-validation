"""Simulate two nodes per person, then collapse them before any splitting."""

import numpy as np
import pandas as pd

FEATURES = [f"feature_{k:02d}" for k in range(1, 35)]


def simulate_nodes(site, n, seed):
    """Generate correlated feature pairs from scratch. No images or files are read."""
    if site not in {"A", "B"}:
        raise ValueError("Choose simulated site A or B")
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(n, 30))
    signal = latent[:, :4] @ np.array([1.35, -1.0, 0.85, -0.5])
    y = (signal + rng.normal(scale=1.25, size=n) > 0).astype(int)

    # Each pair shares an underlying signal but has measurement noise.
    x = np.repeat(latent, 2, axis=0) + rng.normal(scale=0.45, size=(2*n, 30))
    if site == "B":
        # An illustrative shift in measurements, independent of class.
        x[:, :3] = x[:, :3] * [1.2, 0.9, 1.1] + [0.45, -0.35, 0.1]
    redundant = x[:, :3] + rng.normal(scale=0.06, size=(2*n, 3))
    x = np.column_stack([x, redundant, np.ones(2*n)])
    x[rng.random(x.shape) < 0.04] = np.nan
    rows = pd.DataFrame(x, columns=FEATURES)
    rows["case"] = np.repeat([f"sim-{site}-{i:04d}" for i in range(n)], 2)
    rows["node"] = np.tile([1, 2], n)
    rows["target"] = np.repeat(y, 2)
    return rows


def aggregate(nodes):
    """Return one feature vector and one verified label per synthetic case."""
    if nodes.empty or nodes[["case", "node", "target"]].isna().any().any():
        raise ValueError("Missing key or label")
    if not nodes["target"].isin([0, 1]).all():
        raise ValueError("Expected binary labels")
    if nodes.duplicated(["case", "node"]).any():
        raise ValueError("Duplicate node")
    groups = nodes.groupby("case", sort=False)
    if not groups.size().eq(2).all():
        raise ValueError("Expected two nodes per case")
    if not groups.target.nunique().eq(1).all():
        raise ValueError("Conflicting labels within a case")

    # Mean ignores a single missing node value. If both are missing the value
    # stays missing until the training-fold imputer sees the features.
    return groups[FEATURES].mean(), groups.target.first()


def check_sites(development, external):
    """Block overlap or schema changes before model fitting."""
    if not development.index.is_unique or not external.index.is_unique:
        raise ValueError("Duplicate case")
    if not development.index.intersection(external.index).empty:
        raise ValueError("A case occurs in both cohorts")
    if list(development) != FEATURES or list(external) != FEATURES:
        raise ValueError("Unexpected feature names or order")
