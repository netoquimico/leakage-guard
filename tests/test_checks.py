import numpy as np, pandas as pd
from leakage_guard import check_group_overlap, check_duplicates, check_optimism_gap

def test_overlap_detected():
    g = np.array(["a","a","b","b"])
    assert check_group_overlap([0,2],[1,3],g).severity == "critical"

def test_overlap_clean():
    g = np.array(["a","a","b","b"])
    assert check_group_overlap([0,1],[2,3],g).severity == "ok"

def test_duplicates():
    X = np.array([[1,2],[3,4],[1,2]])
    assert check_duplicates(X[:2], X[2:]).severity == "critical"
    assert check_duplicates(X[:2], np.array([[9,9]])).severity == "ok"

def _make(leaky):
    rng = np.random.default_rng(0)
    rows=[]
    for b in range(30):
        off = rng.normal(0,3,10); yb = rng.normal(50,10)
        for _ in range(5):
            x = off + rng.normal(0,0.05,10)
            y = yb + rng.normal(0,.3) if leaky else rng.normal(50,10)
            rows.append((b,y,x))
    g = np.array([r[0] for r in rows]); y = np.array([r[1] for r in rows]); X = np.array([r[2] for r in rows])
    return X,y,g

def test_gap_flags_leaky_batches():
    X,y,g = _make(True)
    f = check_optimism_gap(X,y,g)
    assert f.severity in ("warning","critical") and f.details["gap"] > 0.2

def test_gap_ok_when_no_signal_structure():
    X,y,g = _make(False)
    f = check_optimism_gap(X,y,g)
    assert f.details["r2_random_kfold"] < 0.3  # nothing to leak: both near/below zero
