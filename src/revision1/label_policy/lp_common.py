"""Revision 1, RA3 (docs/ANALYSIS_PLAN_revision1.md): label policy. Shared definitions.

Exclusion sets: the frozen v2.2 sets of results/v20/question_sets.csv (excl_disputed 12, excl_loginc 19, excl_harvest 34 sessions,
nested, defined over the 315 sessions of the 164 analysis fruits). Fruit folds are never changed: a fruit keeps its fold when one of
its sessions is removed from training or from scoring.
Control draws (RA3c): for each set, 20 draws of the same number of sessions NOT in that set, matched on harvest batch x common label,
numpy default_rng(1000 + draw number), draw number 1..20 (the selection code is that of control_prepare() in
src/label_sensitivity/retrain_without_questionable.py with the seed changed).
"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
for p in ("nested_selection", "label_sensitivity", "anchor_physics"):
    sys.path.insert(0, os.path.join(HERE, "..", "..", p))
OUT = os.environ.get("LP_OUT", "results/revision1/label_policy")
SETS = ["excl_disputed", "excl_loginc", "excl_harvest"]
PARTS = [f"p{i}" for i in range(10)]
N_DRAWS = 20; SEED0 = 1000
CLS = ["p_Unripe", "p_Ripe", "p_Overripe"]
MODELS = [("thermal", "svm_rbf"), ("rgb", "efficientnetb0_probe")]


def question_sets():
    Q = pd.read_csv("results/v20/question_sets.csv")
    assert [int(Q[f"q_{s}"].sum()) for s in SETS] == [12, 19, 34]
    assert [int((Q.in_evaluation_268 & ~Q[f"q_{s}"]).sum()) for s in SETS] == [259, 252, 237]
    return Q


def qset(Q, s):
    return set() if s == "none" else set(Q.session_id[Q[f"q_{s}"]])


def partitions():
    return pd.read_csv(os.path.join(HERE, "..", "..", "nested_selection", "partitions.csv")).set_index("fruit_id")


def control_draws(Q):
    """-> DataFrame(set, draw, seed, session_id, Maturity_Stage, label_common)"""
    rows = []
    for s in SETS:
        q = Q[f"q_{s}"].values
        need = Q[q].groupby(["Maturity_Stage", "label_common"]).size(); pool = Q[~q]
        for i in range(1, N_DRAWS + 1):
            rng = np.random.default_rng(SEED0 + i)
            for (b, l), n in need.items():
                cand = pool[(pool.Maturity_Stage == b) & (pool.label_common == l)].session_id.values
                assert len(cand) >= n, (s, b, l, len(cand), n)
                for x in rng.choice(np.sort(cand), size=n, replace=False):
                    rows.append(dict(set=s, draw=i, seed=SEED0 + i, session_id=x, Maturity_Stage=b, label_common=l))
    return pd.DataFrame(rows)
