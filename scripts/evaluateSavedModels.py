#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import joblib
import numpy as np

# from bbqldpc.bo4qecPort import evalChainMLP, evalChainGP

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bbqldpc.pathway import DpbrPredictor, PathwayCounts
from bbqldpc.selection import winnerProbabilities
from trainModel import ALL_TASK2, ALL_TASK3

TASK2_FOLDS = ("D")
TASK3_FOLDS = ("D")
TASK3_CHAIN_DRAWS = 20000
TASK3_CHAIN_SEED = 20260818


def maximumDifference(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(left, dtype=float) - np.asarray(right, dtype=float))))


def pathwayCounts(values: np.lib.npyio.NpzFile, indices: np.ndarray, budget: int = 64, iteration: int = 0) -> list[PathwayCounts]:
    records = []
    if f"fallback{budget}.{iteration}" in values:
        fallback = values[f"fallback{budget}.{iteration}"][indices]
        post = values[f"faf{budget}.{iteration}"][indices]
        bp = values[f"bp{budget}.{iteration}"][indices]
    else:
        fallback = values[f"fallback{budget}"][indices]
        post = values[f"faf{budget}"][indices]
        bp = values[f"bp{budget}"][indices]
    for i in indices:
        records.append(PathwayCounts(budget, int(fallback[i]), int(post[i]), int(bp[i])))
    return records


def predictTask2(datasetDirectory: Path, taskDirectory: Path,  modelDirectory: Path) -> dict[str, np.ndarray]:
    manifest = json.load(open(taskDirectory / "dataset.json"))
    data = np.load(datasetDirectory / manifest["data"], allow_pickle=True)
    # splits = np.load(taskDirectory / manifest["splits"], allow_pickle=True)

    for fold in TASK2_FOLDS:
        # trainSplits, validationSplit, testSplits = TASK2_FOLDS[fold]
        # train = np.flatnonzero(np.isin(splits[splitName], trainSplits))
        # valid = np.flatnonzero(splits[splitName] == validationSplit)
        # test = np.flatnonzero(np.isin(splits[splitName], testSplits))

        baseFoldDirectory = modelDirectory / f"fold{fold}"
        for foldDirectory in baseFoldDirectory.iterdir():
            if not foldDirectory.is_dir():
                continue
            predictions = {}

            for mName in ALL_TASK2:
                if not ("dpbr" in mName.lower()) and not (foldDirectory / f"{mName}.joblib").exists():
                    print(f"No model found for {mName}")
                    continue

                if mName == "randGuess":
                    model = joblib.load(foldDirectory / f"{mName}.joblib")
                    predictions["randGuess"] = np.exp(model["mean"])

                if "Xgboost" in mName:
                    xgFeatures = mName.split("Xgboost")[0]
                    xgboostModel = joblib.load(foldDirectory / f"{mName}.joblib")
                    predictions[f"{mName}"] = np.exp(xgboostModel.predict(data[xgFeatures]))

                if mName in ["ourChainGp", "ourChainGpPCA"]:
                    chainState = joblib.load(foldDirectory / f"{mName}.joblib")
                    chainInput = np.asarray(data["chain"], dtype=np.float32)
                    if chainState["pca"] is not None:
                        standard = chainState["pca"].transform(
                            chainState["scaler"].transform(chainInput)
                        )
                    else:
                        standard = chainState["scaler"].transform(chainInput)
                    residual, standardDeviation = chainState["gp"].predict(standard, return_std=True)
                    mean = chainState["linear_mean"].predict(standard) + residual
                    predictions[mName] = np.exp(mean)
                    predictions[f"{mName}LogStd"] = standardDeviation

                if mName == "chainMLP":
                    chainMLP = joblib.load(foldDirectory / "chainMLP.joblib")
                    predictions["chainMLP"] = np.exp(evalChainMLP(
                        chainMLP, datasetDirectory / manifest["codes"], taskDirectory
                    ))
                if mName == "chainGp":
                    chainGP = joblib.load(foldDirectory / "chainGp.joblib")
                    chainGpMean, chainGpVar = evalChainGP(chainGP, datasetDirectory / manifest["codes"], taskDirectory)
                    predictions["chainGp"] = np.exp(chainGpMean)
                    predictions["chainGpLogStd"] = chainGpVar

                if "dpbr" in mName.lower():
                    feature_key = mName.split("Dpbr")[0]
                    try:
                        dpbr, dpbrCard = DpbrPredictor.loadWithCard(foldDirectory / mName, concentration=64.0)
                        dpbrData = np.load(datasetDirectory / dpbrCard["dpbrFeatures"])
                        priors = dpbr.predictPriors(data[feature_key])
                        predictions[f"{mName}.0"] = np.array([p.ler for p in priors])
                        for counts in [16, 64]:
                            # for i in range(5):
                            #     predictions[f"{mName}{counts}.{i}"] = dpbr.update(priors, pathwayCounts(dpbrData, np.arange(len(data["exact"])), counts, i))
                            predictions[f"{mName}.{counts}"] = dpbr.update(priors, pathwayCounts(dpbrData, np.arange(len(data[feature_key])), counts, 0))
                    except Exception as e:
                        print("No DPBR model", e)

            np.savez_compressed(foldDirectory / "predictions.npz", **predictions, allow_pickle=False)
            print("saved", foldDirectory / "predictions.npz")

    return predictions


def predictSdMixXgboost(bundle: dict, core: np.ndarray, rank: np.ndarray, groups: np.ndarray) -> np.ndarray:
    coreValues = np.asarray(core, dtype=np.float32)
    combined = np.hstack([coreValues, np.asarray(rank, dtype=np.float32)])
    coreModels = bundle.get("coreModels", [])
    rankModels = bundle.get("rankModels", [])
    temperature = float(bundle["temperature"])
    coreScores = np.stack([np.asarray(model.predict(coreValues), dtype=float) for model in coreModels])
    rankScores = np.stack([-np.asarray(model.predict(combined), dtype=float) for model in rankModels])
    coreProbability = winnerProbabilities(coreScores, groups, temperature).mean(axis=0)
    rankProbability = winnerProbabilities(rankScores, groups, temperature).mean(axis=0)
    return 0.5 * (coreProbability + rankProbability)


def predictSdMixDpbr(bundle: dict, core: np.ndarray, groups: np.ndarray, datasetDirectory: Path) -> np.ndarray:
    coreValues = np.asarray(core, dtype=np.float32)
    coreModels = bundle.get("coreModels", [])
    temperature = float(bundle["temperature"])

    coreScores = {
        0: [],
        16: [],
        64: [],
    }
    for model in coreModels:
        dpbr = DpbrPredictor(
            models={
                "fallback": model["f"],
                "failureAfterFallback": model["q"],
                "failureBpConverged": model["b"],
                "ler": model["ler"],
            },
            concentration=64.0
        )
        dpbrData = np.load(datasetDirectory / bundle["dpbrFeatures"])
        priors = dpbr.predictPriors(coreValues)
        predictions = np.array([p.ler for p in priors])
        coreScores[0].append(predictions)

        for counts in [16, 64]:
            for i in range(1):
                coreScores[counts].append(
                    dpbr.update(
                        priors,
                        pathwayCounts(dpbrData, np.arange(len(coreValues)), counts, i)
                    )
                )

    coreScores = {
        k: np.stack(coreScores[k])
        for k in coreScores.keys()
    }
    coreProbability = {
        k: winnerProbabilities(coreScores[k], groups, temperature).mean(axis=0)
        for k in coreScores.keys()
    }
    return coreProbability


def task3ChainProbabilityBest(state: dict, features: np.ndarray, groups: np.ndarray) -> np.ndarray:
    count = len(features)
    sourceFeatures = np.asarray(features, dtype=float)
    sourceGroups = np.asarray(groups)
    if state["pca"] is not None:
        standard = state["pca"].transform(state["scaler"].transform(sourceFeatures))
    else:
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
    return probability


def predictTask3(datasetDirectory: Path, taskDirectory: Path, modelDirectory: Path) -> dict[str, np.ndarray]:
    manifest = json.load(open(taskDirectory / "dataset.json"))
    data = np.load(datasetDirectory / manifest["data"], allow_pickle=True)
    splits = np.load(taskDirectory / manifest["splits"], allow_pickle=True)

    # values = np.load(datasetDirectory / "replayData.npz", allow_pickle=False)
    groups = splits["groupIndex"].astype(str)
    predictions: dict[str, np.ndarray] = {}

    for fold in TASK3_FOLDS:
        baseFoldDirectory = modelDirectory / f"fold{fold}"
        for foldDirectory in baseFoldDirectory.iterdir():
            if not foldDirectory.is_dir():
                continue
            predictions = {}

            for mName in ALL_TASK3:
                if "Xgboost" in mName:
                    xgFeatures = mName.split("Xgboost")[0]
                    xgboostModel = joblib.load(foldDirectory / f"{xgFeatures}Xgboost.joblib")
                    predictions[f"{xgFeatures}Xgboost"] = np.asarray(xgboostModel.predict(data[xgFeatures]), dtype=float)

                if "sdmix" in mName.lower():
                    model = joblib.load(foldDirectory / f"{mName}.joblib")
                    data_keys = mName.split('-')[1:]
                    if model["modelType"] == "Xgboost":
                        predictions[mName] = -predictSdMixXgboost(
                            model, data[data_keys[0]], data[data_keys[1]], groups
                        )

                    elif model["modelType"] == "dpbr":
                        dpbr = predictSdMixDpbr(
                            model, data[data_keys[0]],
                            groups, datasetDirectory,
                        )
                        for counts in dpbr.keys():
                            predictions[f"{mName}.{counts}"] = -dpbr[counts]

                # dpbr, dpbrCard = DpbrPredictor.loadWithCard(foldDirectory / "dpbr", concentration=64.0)
                # dpbrData = np.load(datasetDirectory / dpbrCard["dpbrFeatures"])
                # priors = dpbr.predictPriors(data["exact"])
                # predictions["dpbr0"] = np.array([p.ler for p in priors])
                # predictions["dpbr16"] = dpbr.update(priors, pathwayCounts(dpbrData, np.arange(len(data["exact"])), 16))
                # predictions["dpbr64"] = dpbr.update(priors, pathwayCounts(dpbrData, np.arange(len(data["exact"])), 64))

                if mName in ["ourChainGpProbabilityBest", "ourChainGpProbabilityBestPCA"]:
                    chainState = joblib.load(foldDirectory / f"{mName}.joblib")
                    chainProbability = task3ChainProbabilityBest(chainState, data["chain"], groups)
                    predictions[mName] = -chainProbability

            np.savez_compressed(foldDirectory / "predictions.npz", **predictions, allow_pickle=False)
            print("saved", foldDirectory / "predictions.npz")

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
    parser.add_argument("--taskRoot", type=Path, default=repository / "datasets" / "NEW")
    parser.add_argument("--datasetRoot", type=Path, default=repository / "datasets")
    parser.add_argument("--modelRoot", type=Path, default=repository / "models" / "final")
    parser.add_argument("--output", type=Path, default=repository / "results" / "modelReloadVerification.json")
    parser.add_argument("--tolerance", type=float, default=2e-8)
    arguments = parser.parse_args()

    task2Directory = arguments.datasetRoot / "task2"
    task3Directory = arguments.datasetRoot / "task3"
    # report = {
    #     "schemaVersion": 1,
    #     "task2": comparePredictions(
    #         predictTask2(task2Directory, arguments.modelRoot / "task2"),
    #         task2Directory / "predictions.npz",
    #         arguments.tolerance,
    #     ),
    #     "task3Replay": comparePredictions(
    #         predictTask3Replay(task3Directory, arguments.modelRoot / "task3" / "replay"),
    #         task3Directory / "predictions.npz",
    #         arguments.tolerance,
    #     ),
    #     "task3Prospective": verifyTask3Prospective(
    #         task3Directory,
    #         arguments.modelRoot / "task3" / "prospective" / "sdmix4.joblib",
    #     ),
    # }
    # report["passed"] = bool(
    #     all(row["passed"] for row in report["task2"].values())
    #     and all(row["passed"] for row in report["task3Replay"].values())
    #     and report["task3Prospective"]["passed"]
    # )
    # arguments.output.parent.mkdir(parents=True, exist_ok=True)
    # arguments.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    # print(json.dumps(report, indent=2, sort_keys=True))
    # if not report["passed"]:
    #     raise SystemExit(1)

    # arguments.output.parent.mkdir(parents=True, exist_ok=True)
    predictTask2(
        arguments.datasetRoot,
        arguments.datasetRoot / "NEW/task2",
        arguments.modelRoot/"task2"
    )
    predictTask3(
        arguments.datasetRoot,
        arguments.datasetRoot / "NEW/task3",
        arguments.modelRoot / "task3"
    )


if __name__ == "__main__":
    main()


# python scripts/evaluateSavedModels.py  --modelRoot models/NEW --output datasets/NEW
