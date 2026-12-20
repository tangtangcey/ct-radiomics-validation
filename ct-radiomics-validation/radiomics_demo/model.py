"""Fit all learned transformations inside each training split."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


class FoldSelector(TransformerMixin, BaseEstimator):
    """Greedy correlation filter in feature order, followed by a sparse screen."""

    def __init__(self, max_corr=0.85, screen_c=0.01):
        self.max_corr = max_corr
        self.screen_c = screen_c

    def fit(self, X, y):
        corr = np.atleast_2d(np.corrcoef(X, rowvar=False))
        keep = []
        for k in range(corr.shape[0]):
            if keep and np.any(np.abs(corr[k, keep]) >= self.max_corr):
                continue
            keep.append(k)

        screen = LinearSVC(penalty="l1", dual=False, C=self.screen_c,
                           random_state=42, max_iter=10000)
        screen.fit(X[:, keep], y)
        self.indices_ = np.asarray(keep)[screen.coef_.ravel() != 0]
        if not self.indices_.size:
            raise ValueError("No features survived the training-fold screen")
        return self

    def transform(self, X):
        return X[:, self.indices_]


def make_search(seed):
    pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
        ("variance", VarianceThreshold()),
        ("select", FoldSelector()),
        ("lr", LogisticRegression(max_iter=2000)),
    ])
    inner = StratifiedKFold(5, shuffle=True, random_state=seed)
    return GridSearchCV(
        pipeline, {"lr__C": [0.01, 0.1, 1.0, 10.0]}, cv=inner,
        scoring="roc_auc", refit=True, error_score="raise", n_jobs=1,
    )


def fit_development(X, y, seed=42):
    """Generate out-of-fold probabilities and refit on development data only."""
    if not X.index.is_unique or not X.index.equals(y.index):
        raise ValueError("Expected aligned, unique case indices")
    outer = StratifiedKFold(5, shuffle=True, random_state=seed)
    oof = np.full(len(y), np.nan)
    folds = []
    for fold, (train, test) in enumerate(outer.split(X, y), start=1):
        search = make_search(seed + fold).fit(X.iloc[train], y.iloc[train])
        if np.isfinite(oof[test]).any():
            raise RuntimeError("Duplicate out-of-fold prediction")
        oof[test] = search.predict_proba(X.iloc[test])[:, 1]
        folds.append({
            "fold": fold, "test_n": len(test),
            "lr_C": search.best_params_["lr__C"],
            "selected": int(search.best_estimator_["select"].indices_.size),
        })
    if not np.isfinite(oof).all():
        raise RuntimeError("Incomplete out-of-fold predictions")

    # A fresh search on all of site A selects the final regularization.
    final = make_search(seed).fit(X, y).best_estimator_
    return final, oof, folds


def evaluate(y, scores):
    """Report ranking, overall probability error and average prediction bias.

    A positive gap means the model overpredicts on average. Even a zero gap
    can hide miscalibration within subgroups or across the probability range.
    """
    y = np.asarray(y)
    scores = np.asarray(scores)
    if y.ndim != 1 or scores.shape != y.shape:
        raise ValueError("Expected one probability for each binary label")
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("ROC AUC requires both binary classes")
    if not np.all((scores >= 0) & (scores <= 1)):
        raise ValueError("Expected finite probabilities in [0, 1]")
    observed = float(y.mean())
    predicted = float(scores.mean())
    return {
        "n": len(y),
        "auc": float(roc_auc_score(y, scores)),
        "brier": float(brier_score_loss(y, scores)),
        "observed_fraction": observed,
        "mean_probability": predicted,
        "predicted_minus_observed": predicted - observed,
    }
