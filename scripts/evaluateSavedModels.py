#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bbqldpc.pathway import DpbrPredictor, PathwayCounts
from bbqldpc.selection import winnerProbabilities


TASK2_FOLDS = ("C", "D", "E")
TASK3_CHAIN_DRAWS = 20000
TASK3_CHAIN_SEED = 20260818


def maximumDifference(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(left, dtype=float) - np.asarray(right, dtype=float))))


def pathwayCounts(values: np.lib.npyio.NpzFile, indices: np.ndarray, budget: int = 64) -> list[PathwayCounts]:
    records = []
    for index in indices:
        fallback = int(values["fallback"][index, :budget].sum())
        post = int(values["post"][index, :budget].sum())
        bp = int(values["bp"][index, :budget].sum())
        records.append(PathwayCounts(budget, fallback, post, bp))
    return records


def predictTask2(datasetDirectory: Path, modelDirectory: Path) -> dict[str, np.ndarray]:
    values = np.load(datasetDirectory / "data.npz", allow_pickle=False)
    frozen = np.load(datasetDirectory / "predictions.npz", allow_pickle=False)
    sourceById = {identifier: index for index, identifier in enumerate(values["ids"].astype(str))}
    sourceIndices = np.asarray([sourceById[identifier] for identifier in frozen["ids"].astype(str)], dtype=np.int32)
    sourceSplits = values["split"][sourceIndices].astype(str)
    predictions = {
        "exactXgboost": np.empty(len(sourceIndices), dtype=float),
        "pw2Xgboost": np.empty(len(sourceIndices), dtype=float),
        "chainGp": np.empty(len(sourceIndices), dtype=float),
        "chainGpLogStd": np.empty(len(sourceIndices), dtype=float),
        "dpbr64": np.empty(len(sourceIndices), dtype=float),
    }
    for fold in TASK2_FOLDS:
        outputIndices = np.flatnonzero(sourceSplits == fold)
        inputIndices = sourceIndices[outputIndices]
        foldDirectory = modelDirectory / f"fold{fold}"

        exactModel = joblib.load(foldDirectory / "exactXgboost.joblib")
        predictions["exactXgboost"][outputIndices] = np.exp(exactModel.predict(values["exact"][inputIndices]))

        pw2Model = joblib.load(foldDirectory / "pw2Xgboost.joblib")
        predictions["pw2Xgboost"][outputIndices] = np.exp(pw2Model.predict(values["pw2"][inputIndices]))

        chainState = joblib.load(foldDirectory / "chainGp.joblib")
        chainInput = np.asarray(values["chain"][inputIndices], dtype=np.float32)
        compressed = chainState["pca"].transform(chainState["scaler"].transform(chainInput))
        residual, standardDeviation = chainState["gp"].predict(compressed, return_std=True)
        mean = chainState["linear_mean"].predict(compressed) + residual
        predictions["chainGp"][outputIndices] = np.exp(mean)
        predictions["chainGpLogStd"][outputIndices] = standardDeviation

        dpbr = DpbrPredictor.load(foldDirectory / "dpbr", concentration=64.0)
        priors = dpbr.predictPriors(values["exact"][inputIndices])
        predictions["dpbr64"][outputIndices] = dpbr.update(priors, pathwayCounts(values, inputIndices, 64))
    return predictions


def predictSdMix(bundle: dict, exact: np.ndarray, expansion: np.ndarray, groups: np.ndarray) -> np.ndarray:
    exactValues = np.asarray(exact, dtype=np.float32)
    combined = np.hstack([exactValues, np.asarray(expansion, dtype=np.float32)])
    exactModels = bundle.get("exactModels", bundle.get("exact_models"))
    expansionModels = bundle.get("expansionModels", bundle.get("expansion_rankers"))
    temperature = float(bundle["temperature"])
    exactScores = np.stack([np.asarray(model.predict(exactValues), dtype=float) for model in exactModels])
    expansionScores = np.stack([-np.asarray(model.predict(combined), dtype=float) for model in expansionModels])
    exactProbability = winnerProbabilities(exactScores, groups, temperature).mean(axis=0)
    expansionProbability = winnerProbabilities(expansionScores, groups, temperature).mean(axis=0)
    return 0.5 * (exactProbability + expansionProbability)


def task3ChainProbabilityBest(state: dict, features: np.ndarray, groups: np.ndarray, sourceIndex: np.ndarray) -> np.ndarray:
    count = len(features)
    sourceFeatures = np.empty_like(np.asarray(features, dtype=float))
    sourceGroups = np.empty(count, dtype=np.asarray(groups).dtype)
    sourceFeatures[sourceIndex] = np.asarray(features, dtype=float)
    sourceGroups[sourceIndex] = np.asarray(groups)
    standard = state["scaler"].transform(sourceFeatures)
    probability = np.zeros(count, dtype=float)
    random = np.random.default_rng(TASK3_CHAIN_SEED)
    for group in dict.fromkeys(sourceGroups.tolist()):
        indices = np.flatnonzero(sourceGroups == group)
        residual, covariance = state["gp"].predict(standard[indices], return_cov=True)
        mean = state["linear_mean"].predict(standard[indices]) + residual
        draws = random.multivariate_normal(mean, covariance, size=TASK3_CHAIN_DRAWS, check_valid="ignore")
        winners = np.argmin(draws, axis=1)
        probability[indices] = np.bincount(winners, minlength=len(indices)) / float(TASK3_CHAIN_DRAWS)
    return probability[sourceIndex]


def predictTask3Replay(datasetDirectory: Path, modelDirectory: Path) -> dict[str, np.ndarray]:
    values = np.load(datasetDirectory / "replayData.npz", allow_pickle=False)
    groups = values["groups"].astype(str)
    predictions: dict[str, np.ndarray] = {}

    exactModel = joblib.load(modelDirectory / "exactXgboost.joblib")
    predictions["exactXgboost"] = np.asarray(exactModel.predict(values["exact"]), dtype=float)

    sdMix = joblib.load(modelDirectory / "sdmix4.joblib")
    predictions["sdmix4"] = -predictSdMix(sdMix, values["exact"], values["expansion"], groups)

    dpbr = DpbrPredictor.load(modelDirectory / "dpbr", concentration=64.0)
    priors = dpbr.predictPriors(values["exact"])
    predictions["dpbr64TopOne"] = dpbr.update(priors, pathwayCounts(values, np.arange(len(groups)), 64))

    chainState = joblib.load(modelDirectory / "chainGpProbabilityBest.joblib")
    chainProbability = task3ChainProbabilityBest(chainState, values["chain"], groups, values["sourceIndex"])
    predictions["chainGpProbabilityBest"] = -chainProbability
    return predictions


def loadProspectiveReference(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pools = []
    identifiers = []
    probabilities = []
    selected = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            pools.append(row["pool"])
            identifiers.append(row["id"])
            probabilities.append(float(row["sdmix4Probability"]))
            selected.append(int(row["selected"]))
    return np.asarray(pools), np.asarray(identifiers), np.asarray(probabilities), np.asarray(selected, dtype=np.uint8)


def verifyTask3Prospective(datasetDirectory: Path, modelPath: Path) -> dict[str, float | int | bool]:
    values = np.load(datasetDirectory / "prospectivePools.npz", allow_pickle=False)
    bundle = joblib.load(modelPath)
    probability = predictSdMix(bundle, values["exact"], values["expansion"], values["pools"].astype(str))
    selected = np.zeros(len(probability), dtype=np.uint8)
    for pool in dict.fromkeys(values["pools"].astype(str).tolist()):
        indices = np.flatnonzero(values["pools"].astype(str) == pool)
        selected[indices[int(np.argmax(probability[indices]))]] = 1
    pools, identifiers, referenceProbability, referenceSelected = loadProspectiveReference(datasetDirectory / "prospectiveSelections.csv")
    if not np.array_equal(pools, values["pools"].astype(str)) or not np.array_equal(identifiers, values["ids"].astype(str)):
        raise ValueError("prospectiveSelections.csv is not aligned to prospectivePools.npz")
    difference = maximumDifference(probability, referenceProbability)
    return {
        "maximumAbsoluteDifference": difference,
        "selectionMismatches": int(np.sum(selected != referenceSelected)),
        "passed": bool(difference <= 1e-12 and np.array_equal(selected, referenceSelected)),
    }


def comparePredictions(reproduced: dict[str, np.ndarray], frozenPath: Path, tolerance: float) -> dict[str, dict[str, float | bool]]:
    frozen = np.load(frozenPath, allow_pickle=False)
    report = {}
    for name, values in reproduced.items():
        difference = maximumDifference(values, frozen[name])
        report[name] = {"maximumAbsoluteDifference": difference, "passed": bool(difference <= tolerance)}
    return report


def main() -> None:
    repository = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasetRoot", type=Path, default=repository / "datasets")
    parser.add_argument("--modelRoot", type=Path, default=repository / "models" / "final")
    parser.add_argument("--output", type=Path, default=repository / "results" / "modelReloadVerification.json")
    parser.add_argument("--tolerance", type=float, default=2e-8)
    arguments = parser.parse_args()

    task2Directory = arguments.datasetRoot / "task2"
    task3Directory = arguments.datasetRoot / "task3"
    report = {
        "schemaVersion": 1,
        "task2": comparePredictions(
            predictTask2(task2Directory, arguments.modelRoot / "task2"),
            task2Directory / "predictions.npz",
            arguments.tolerance,
        ),
        "task3Replay": comparePredictions(
            predictTask3Replay(task3Directory, arguments.modelRoot / "task3" / "replay"),
            task3Directory / "predictions.npz",
            arguments.tolerance,
        ),
        "task3Prospective": verifyTask3Prospective(
            task3Directory,
            arguments.modelRoot / "task3" / "prospective" / "sdmix4.joblib",
        ),
    }
    report["passed"] = bool(
        all(row["passed"] for row in report["task2"].values())
        and all(row["passed"] for row in report["task3Replay"].values())
        and report["task3Prospective"]["passed"]
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
