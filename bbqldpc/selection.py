from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from bbqldpc.models import XgboostRankerPredictor, XgboostRegressorPredictor


SDMIX4_SEEDS = (0, 1, 2, 3)
SDMIX4_TEMPERATURE = 0.15
_EXACT_PARAMETERS = {
    "objective": "reg:squarederror", "n_estimators": 260, "max_depth": 2,
    "learning_rate": 0.03, "min_child_weight": 5, "subsample": 0.88,
    "colsample_bytree": 0.82, "reg_lambda": 22.0, "reg_alpha": 0.08,
    "tree_method": "hist", "n_jobs": 1,
}
_EXPANSION_PARAMETERS = {
    "objective": "rank:ndcg", "n_estimators": 260, "max_depth": 2,
    "learning_rate": 0.03, "min_child_weight": 5, "subsample": 0.88,
    "colsample_bytree": 0.82, "reg_lambda": 22.0, "reg_alpha": 0.08,
    "tree_method": "hist", "n_jobs": 1, "lambdarank_num_pair_per_sample": 12,
    "lambdarank_pair_method": "topk", "ndcg_exp_gain": False,
}


def _topThreeRelevance(target: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(target, dtype=float)
    groupValues = np.asarray(groups)
    groupNames = list(dict.fromkeys(groupValues.tolist()))
    groupMap = {group: index for index, group in enumerate(groupNames)}
    queryIds = np.asarray([groupMap[group] for group in groupValues], dtype=np.uint32)
    relevance = np.zeros(len(values), dtype=float)
    for group in groupNames:
        indices = np.flatnonzero(groupValues == group)
        order = np.argsort(values[indices], kind="stable")
        count = min(3, len(order))
        relevance[indices[order[:count]]] = np.asarray((3.0, 2.0, 1.0))[:count]
    sortedIndices = np.argsort(queryIds, kind="stable")
    return relevance, queryIds, sortedIndices


def winnerProbabilities(seedScores: np.ndarray, groups: np.ndarray, temperature: float = SDMIX4_TEMPERATURE) -> np.ndarray:
    scores = np.asarray(seedScores, dtype=float)
    groupValues = np.asarray(groups)
    if scores.ndim != 2 or scores.shape[1] != len(groupValues):
        raise ValueError("seed scores must have shape (seeds, codes)")
    output = np.zeros_like(scores, dtype=float)
    for seedIndex, row in enumerate(scores):
        for group in dict.fromkeys(groupValues.tolist()):
            indices = np.flatnonzero(groupValues == group)
            if len(indices) == 1:
                output[seedIndex, indices] = 1.0
                continue
            ranks = (rankdata(row[indices], method="average") - 1.0) / (len(indices) - 1.0)
            weights = np.exp(-ranks / temperature)
            output[seedIndex, indices] = weights / weights.sum()
    return output


class SdMix4Selector:
    def __init__(self, temperature: float = SDMIX4_TEMPERATURE, seeds: tuple[int, ...] = SDMIX4_SEEDS) -> None:
        if seeds != SDMIX4_SEEDS:
            raise ValueError("the operational selector uses the frozen seeds (0, 1, 2, 3)")
        self.temperature = float(temperature)
        self.seeds = seeds
        self.exactModels = [XgboostRegressorPredictor(seed=seed, parameters=_EXACT_PARAMETERS) for seed in seeds]
        self.expansionModels = [XgboostRankerPredictor(seed=seed, parameters=_EXPANSION_PARAMETERS) for seed in seeds]

    def fit(self, exactFeatures: np.ndarray, expansionFeatures: np.ndarray, target: np.ndarray, groups: np.ndarray) -> "SdMix4Selector":
        exact = np.asarray(exactFeatures, dtype=np.float32)
        expansion = np.asarray(expansionFeatures, dtype=np.float32)
        values = np.asarray(target, dtype=float)
        if len(exact) != len(expansion) or len(exact) != len(values):
            raise ValueError("one exact, expansion and target row is required per code")
        logTarget = np.log(np.clip(values, 1e-12, None))
        combined = np.hstack([exact, expansion])
        for model in self.exactModels:
            model.fit(exact, logTarget)
        relevance, queryIds, order = _topThreeRelevance(values, np.asarray(groups))
        for model in self.expansionModels:
            model.model.fit(combined[order], relevance[order], qid=queryIds[order])
        return self

    def predictProbability(self, exactFeatures: np.ndarray, expansionFeatures: np.ndarray, groups: np.ndarray) -> np.ndarray:
        exact = np.asarray(exactFeatures, dtype=np.float32)
        combined = np.hstack([exact, np.asarray(expansionFeatures, dtype=np.float32)])
        exactScores = np.stack([model.predict(exact) for model in self.exactModels])
        expansionScores = np.stack([model.predict(combined) for model in self.expansionModels])
        exactProbability = winnerProbabilities(exactScores, groups, self.temperature).mean(axis=0)
        expansionProbability = winnerProbabilities(expansionScores, groups, self.temperature).mean(axis=0)
        return 0.5 * (exactProbability + expansionProbability)

    def select(self, exactFeatures: np.ndarray, expansionFeatures: np.ndarray, groups: np.ndarray) -> np.ndarray:
        probabilities = self.predictProbability(exactFeatures, expansionFeatures, groups)
        selected = np.zeros(len(probabilities), dtype=bool)
        groupValues = np.asarray(groups)
        for group in dict.fromkeys(groupValues.tolist()):
            indices = np.flatnonzero(groupValues == group)
            selected[indices[int(np.argmax(probabilities[indices]))]] = True
        return selected
