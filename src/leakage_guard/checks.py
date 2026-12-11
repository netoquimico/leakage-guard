"""Core checks. Pure functions, pandas/numpy/scikit-learn only."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold


@dataclass
class Finding:
    check: str
    severity: str  # "ok" | "warning" | "critical"
    message: str
    details: dict = field(default_factory=dict)


def check_group_overlap(train_idx, test_idx, groups) -> Finding:
    """Flag groups (batch, lot, replicate set, subject) present in both train and test."""
    g = np.asarray(groups)
    tr, te = set(g[np.asarray(train_idx)]), set(g[np.asarray(test_idx)])
    shared = tr & te
    frac = len(shared) / max(len(te), 1)
    if not shared:
        return Finding("group_overlap", "ok", "No group appears in both train and test.")
    sev = "critical" if frac > 0.2 else "warning"
    return Finding(
        "group_overlap", sev,
        f"{len(shared)} group(s) appear in both train and test ({frac:.0%} of test groups). "
        "Replicates/batches of the same sample leak information; split by group.",
        {"n_shared": len(shared), "fraction_of_test_groups": frac},
    )


def check_duplicates(X_train, X_test, decimals: int = 6) -> Finding:
    """Flag identical (rounded) feature rows present in both train and test."""
    a = pd.DataFrame(np.round(np.asarray(X_train, float), decimals)).drop_duplicates()
    b = pd.DataFrame(np.round(np.asarray(X_test, float), decimals))
    merged = b.merge(a, how="inner")
    n = len(merged)
    if n == 0:
        return Finding("duplicates", "ok", "No identical rows shared between train and test.")
    return Finding(
        "duplicates", "critical",
        f"{n} test row(s) are exact copies of training rows. Drop duplicates before splitting.",
        {"n_duplicates": n},
    )


def _cv_r2(model_factory, X, y, splitter, groups=None) -> float:
    preds = np.empty(len(y), dtype=float)
    for tr, te in splitter.split(X, y, groups):
        m = model_factory()
        m.fit(X[tr], y[tr])
        preds[te] = np.ravel(m.predict(X[te]))
    return float(r2_score(y, preds))


def check_optimism_gap(X, y, groups, model_factory=None, n_splits: int = 5,
                       seed: int = 0, threshold: float = 0.10) -> Finding:
    """Compare R2 under random KFold vs GroupKFold. A large gap = optimistic validation."""
    X, y, groups = np.asarray(X, float), np.asarray(y, float), np.asarray(groups)
    if model_factory is None:
        model_factory = lambda: RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=-1)
    n_groups = len(np.unique(groups))
    k = min(n_splits, n_groups)
    if k < 2:
        return Finding("optimism_gap", "warning", "Fewer than 2 groups; cannot run GroupKFold.")
    r2_random = _cv_r2(model_factory, X, y, KFold(n_splits, shuffle=True, random_state=seed))
    r2_group = _cv_r2(model_factory, X, y, GroupKFold(k), groups)
    gap = r2_random - r2_group
    details = {"r2_random_kfold": r2_random, "r2_group_kfold": r2_group, "gap": gap}
    if gap > 2 * threshold:
        sev = "critical"
    elif gap > threshold:
        sev = "warning"
    else:
        sev = "ok"
    msg = (f"R2 random KFold = {r2_random:.3f}; R2 GroupKFold = {r2_group:.3f}; gap = {gap:.3f}. "
           + ("Validation is optimistic: report the grouped number." if sev != "ok"
              else "Grouped and random validation agree."))
    return Finding("optimism_gap", sev, msg, details)


def audit(df: pd.DataFrame, target: str, group: str, features: list[str] | None = None,
          seed: int = 0) -> list[Finding]:
    """Run all checks on a DataFrame using one random 80/20 split plus grouped-vs-random CV."""
    features = features or [c for c in df.columns if c not in (target, group)]
    X, y, g = df[features].to_numpy(float), df[target].to_numpy(float), df[group].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(df))
    cut = int(0.8 * len(df))
    tr, te = idx[:cut], idx[cut:]
    return [
        check_group_overlap(tr, te, g),
        check_duplicates(X[tr], X[te]),
        check_optimism_gap(X, y, g, seed=seed),
    ]
