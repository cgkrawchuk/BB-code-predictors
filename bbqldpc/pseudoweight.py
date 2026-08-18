from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix

from bbqldpc.models import XgboostRegressorPredictor
from bbqldpc.types import BuiltBbCode


PW2_NAMES = ("maximumFractionalMinimum", "maximumFractionalMean")
PW2_XGBOOST_PARAMETERS = {
    "objective": "reg:squarederror",
    "n_estimators": 400,
    "max_depth": 2,
    "learning_rate": 0.025,
    "min_child_weight": 4,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "reg_lambda": 15.0,
    "reg_alpha": 0.05,
    "tree_method": "hist",
    "n_jobs": 1,
}


def fundamentalConeConstraints(checkMatrix: np.ndarray) -> tuple[csr_matrix, np.ndarray]:
    check = np.asarray(checkMatrix, dtype=np.uint8)
    rows: list[int] = []
    columns: list[int] = []
    values: list[float] = []
    constraint = 0
    for checkIndex in range(check.shape[0]):
        support = np.flatnonzero(check[checkIndex])
        for left in support:
            rows.append(constraint)
            columns.append(int(left))
            values.append(1.0)
            for right in support:
                if right != left:
                    rows.append(constraint)
                    columns.append(int(right))
                    values.append(-1.0)
            constraint += 1
    matrix = coo_matrix((values, (rows, columns)), shape=(constraint, check.shape[1])).tocsr()
    return matrix, np.zeros(constraint, dtype=float)


def anchoredMaximumFractionalPseudoweight(checkMatrix: np.ndarray, anchor: int) -> float:
    check = np.asarray(checkMatrix, dtype=np.uint8)
    if not 0 <= anchor < check.shape[1]:
        raise ValueError("anchor lies outside the code block")
    constraints, upper = fundamentalConeConstraints(check)
    bounds = [(0.0, 1.0)] * check.shape[1]
    bounds[anchor] = (1.0, 1.0)
    result = linprog(np.ones(check.shape[1]), A_ub=constraints, b_ub=upper, bounds=bounds, method="highs")
    if not result.success or result.x is None:
        raise RuntimeError(f"pseudoweight linear programme failed: {result.message}")
    vector = np.asarray(result.x, dtype=float)
    return float(vector.sum() / max(float(vector.max()), 1e-15))


def maximumFractionalPseudoweights(code: BuiltBbCode) -> np.ndarray:
    half = code.n // 2
    return np.asarray([
        anchoredMaximumFractionalPseudoweight(code.hx, 0),
        anchoredMaximumFractionalPseudoweight(code.hx, half),
        anchoredMaximumFractionalPseudoweight(code.hz, 0),
        anchoredMaximumFractionalPseudoweight(code.hz, half),
    ], dtype=np.float32)


def extractPw2Features(code: BuiltBbCode) -> np.ndarray:
    weights = maximumFractionalPseudoweights(code)
    return np.asarray([weights.min(), weights.mean()], dtype=np.float32)


def rawMaximumFractionalScore(pw2Features: np.ndarray) -> np.ndarray:
    features = np.asarray(pw2Features, dtype=float)
    if features.shape[-1] != 2:
        raise ValueError("PW2 features must end in two columns")
    return -features[..., 0]


class Pw2XgboostPredictor(XgboostRegressorPredictor):
    def __init__(self, seed: int = 20260831) -> None:
        super().__init__(seed=seed, parameters=PW2_XGBOOST_PARAMETERS)
