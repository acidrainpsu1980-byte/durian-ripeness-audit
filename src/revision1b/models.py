"""Revision 1b: metadata-only models (plan B1) and the timing model T of B2, as nested (inner-tuned) sklearn estimators.

Every model takes a session DataFrame with columns date (str), days, intake, rank (and optional sensor columns) and is tuned
by GridSearchCV with fruit-grouped inner folds (GroupKFold(3) over fruit_id of the outer training sessions, scoring
macro-F1, as the shipped candidate families and the nested stacker). Seed 42.
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GroupKFold, GridSearchCV

SEED = 42
C_GRID = [0.01, 0.1, 1, 10, 100]


def _ohe():
    return OneHotEncoder(handle_unknown="ignore", sparse_output=False)


def _lr(cw):
    return LogisticRegression(max_iter=5000, class_weight=cw)


def spec(name, cw=None, extra=()):
    """-> (pipeline, grid). name in M-date, M-days, M-order, M-date+days, T, T+S (extra = sensor columns, standardized)."""
    extra = list(extra)
    if name == "M-date":
        return Pipeline([("ct", ColumnTransformer([("d", _ohe(), ["date"])])), ("clf", _lr(cw))]), {"clf__C": C_GRID}
    if name == "M-days":
        return Pipeline([("ct", ColumnTransformer([("n", "passthrough", ["days"])])),
                         ("clf", DecisionTreeClassifier(random_state=SEED, class_weight=cw))]), {"clf__max_depth": [1, 2, 3, 4]}
    if name == "M-order":
        return Pipeline([("ct", ColumnTransformer([("n", StandardScaler(), ["intake", "rank"])])), ("clf", _lr(cw))]), {"clf__C": C_GRID}
    if name == "M-date+days":
        return Pipeline([("ct", ColumnTransformer([("d", _ohe(), ["date"]), ("n", "passthrough", ["days"])])),
                         ("clf", DecisionTreeClassifier(random_state=SEED, class_weight=cw))]), {"clf__max_depth": [2, 3, 4, 5]}
    if name in ("T", "T+S"):
        return Pipeline([("ct", ColumnTransformer([("d", _ohe(), ["date"]), ("n", StandardScaler(), ["days", "intake", "rank"] + extra)])),
                         ("clf", _lr(cw))]), {"clf__C": C_GRID}
    # untuned reproductions of Reviewer 5's quick check (not part of the plan's nested models)
    if name == "R5-date-LR(C=1)":
        return Pipeline([("ct", ColumnTransformer([("d", _ohe(), ["date"])])), ("clf", _lr(cw))]), None
    if name == "R5-days-tree(depth3)":
        return Pipeline([("ct", ColumnTransformer([("n", "passthrough", ["days"])])),
                         ("clf", DecisionTreeClassifier(max_depth=3, random_state=SEED, class_weight=cw))]), None
    if name == "R5-date+days-tree(depth4)":
        return Pipeline([("ct", ColumnTransformer([("d", _ohe(), ["date"]), ("n", "passthrough", ["days"])])),
                         ("clf", DecisionTreeClassifier(max_depth=4, random_state=SEED, class_weight=cw))]), None
    raise ValueError(name)


def fit(name, Xtr, ytr, gtr, cw=None, extra=(), n_inner=3):
    """fit with fruit-grouped inner tuning; returns (fitted estimator, chosen params dict)"""
    est, grid = spec(name, cw, extra)
    if len(np.unique(ytr)) == 1:                          # degenerate training set: constant model
        return _Const(np.unique(ytr)[0]), {"constant": int(np.unique(ytr)[0])}
    if grid is None:
        return est.fit(Xtr, ytr), {}
    n_inner = min(n_inner, len(np.unique(gtr)))
    gs = GridSearchCV(est, grid, cv=GroupKFold(n_inner), scoring="f1_macro", n_jobs=1).fit(Xtr, ytr, groups=gtr)
    return gs, gs.best_params_


class _Const:
    def __init__(self, c): self.c = c; self.classes_ = np.array([c])
    def predict(self, X): return np.full(len(X), self.c)
    def predict_proba(self, X): return np.ones((len(X), 1))


def proba(est, X, classes):
    """predict_proba aligned to the given class list (missing classes get probability 0)"""
    P = est.predict_proba(X); out = np.zeros((len(X), len(classes)))
    for j, c in enumerate(est.classes_): out[:, list(classes).index(c)] = P[:, j]
    return out
