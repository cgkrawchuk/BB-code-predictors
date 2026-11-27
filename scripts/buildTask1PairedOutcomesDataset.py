import numpy as np
import pickle
import json
from tqdm import tqdm
import pandas as pd
from pathlib import Path
import argparse
from typing import Sequence, Any

from bbqldpc.decoder import getPairedTrialData
from bbqldpc.features import featureRegistry, decompDpbrFeatures
from bbqldpc.datasets.final import loadFinalManifest
from bbqldpc.evaluation import bestSelectionMetrics, meanWithinGroupSpearman
from bbqldpc import BbCodeSpec, buildBbCode, BuiltBbCode, DecoderConfig
from task1_core import paired_gap_posterior, paired_p_value
from sklearn.metrics import roc_auc_score, roc_curve, auc


def getOutcomes(datasetPath: Path):
    taskDirectory = datasetPath / f"NEW/task1"
    manifest = json.load(open(taskDirectory / "dataset.json"))
    if "pairedOutcomes" in manifest and (taskDirectory / manifest["pairedOutcomes"]).exists():
        pairedOutcomes = np.load(taskDirectory / manifest["pairedOutcomes"], allow_pickle=True)
    else:
        outPath = taskDirectory / "pairedOutcomes.npz"
        codes = json.load(open(datasetPath / manifest["codes"]))["codes"]
        splits = np.load(taskDirectory / manifest["splits"], allow_pickle=True)
        splitDf = pd.DataFrame({k: splits[k] for k in splits.keys()})

        builtCodes = [buildBbCode(BbCodeSpec.fromDict(c)) for c in codes]
        codesDict = {
            code.codeId: code for code in builtCodes
        }

        allOutcomes = []
        for leftId, rightId in tqdm(zip(splitDf.left_codeId, splitDf.right_codeId), total=len(splitDf), desc="Paired outcomes"):
            lTrials, rTrials = getPairedTrialData(
                codesDict[leftId], codesDict[rightId], 
                DecoderConfig(
                    physicalErrorRate=0.07,
                    maxIterations=50,
                    lsdOrder=0,
                    trialsPerPolicy=512,
                    policyCount=4,
                    seed=20261126,
                    independentPolicyStreams=True,
                ),
            )
            outcomes = np.stack([
                lTrials.arrays["failure"],
                rTrials.arrays["failure"],
            ], axis=-1)
            allOutcomes.append(outcomes)
        allOutcomes = np.stack(allOutcomes, axis=0)

        pairedOutcomes = {
            "leftId": splitDf.left_codeId,
            "rightId": splitDf.right_codeId,
            "outcomes": allOutcomes,
        }
        np.savez_compressed(
            taskDirectory / "pairedOutcomes.npz", 
            **pairedOutcomes,
            allow_pickle=True,
        )
        print("Saved outcomes to", outPath)

    return pairedOutcomes


def disjoint_effect_posterior_evaluation(
    leftIds: np.ndarray,
    rightIds: np.ndarray,
    targets: np.ndarray,
    outcomes: np.ndarray,
    margin: float = 0.005,
    p_cutoff: float = 0.01,
    budgets: Sequence[int] = (128, 256),
    draws: int = 50000,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for index, (l, r, outcome) in enumerate(zip(leftIds, rightIds, outcomes)):
        left = np.asarray(outcome[0], dtype=np.uint8)
        right = np.asarray(outcome[1], dtype=np.uint8)
        row: dict[str, Any] = {"left_id": l, "right_id": r, "trials": len(left), "budgets": {}}
        for budget in budgets:
            target_left = left[budget:]
            target_right = right[budget:]
            n_distinct_train = sum(left[:budget] == right[:budget])
            n_distinct_test = sum(target_left == target_right)
            target_gap = float(target_right.mean() - target_left.mean())
            target_p = paired_p_value(target_left, target_right)
            resolved = bool(target_p < p_cutoff and abs(target_gap) >= margin)
            practical_null = bool(target_p >= 0.2 and abs(target_gap) < margin)
            posterior = paired_gap_posterior(
                left[:budget], right[:budget], margin, draws,
                seed=2026081800 + 1009 * index + budget,
            )
            row["budgets"][str(budget)] = {
                **posterior,
                "n_distinct_train": n_distinct_train,
                "n_distinct_test": n_distinct_test,
                "target_gap": target_gap,
                "target_p": target_p,
                "target_resolved": resolved,
                "target_practical_null": practical_null,
            }
        rows.append(row)

    summary: dict[str, Any] = {"budgets": {}}
    rocRows = []
    for budget in budgets:
        print("Budget", budget)

        key = str(budget)
        mask = np.array([r["budgets"][key]["target_resolved"] or r["budgets"][key]["target_practical_null"] for r in rows])

        target_resolved = np.asarray([int(r["budgets"][key]["target_resolved"]) for r in rows], dtype=int)
        meaningful = np.asarray([r["budgets"][key]["probability_meaningful_effect"] for r in rows], dtype=float)
        # rightWorse = np.asarray([r["budgets"][key]["probability_right_worse"] for r in rows], dtype=float)

        for k in ["target_p", "target_gap", "n_distinct_train", "n_distinct_test"]:
            vals = np.asarray([r["budgets"][key][k] for r in rows], dtype=float)
            print(k, np.mean(vals), np.max(vals), np.min(vals))
        
        auc_resolved = None if len(np.unique(target_resolved[mask])) < 2 else float(roc_auc_score(target_resolved[mask], meaningful[mask]))

        fpr, tpr, thresholds = roc_curve(targets, meaningful, pos_label=1)
        roc_auc = auc(fpr, tpr)
        print("AUC", roc_auc)
        distinct = meaningful[targets == 1]
        equiv = meaningful[targets == 0]
        rocRows.extend([{
                "budget": budget,
                "threshold": t,
                "falsePositiveRate": fpr[i],
                "truePositiveRate": tpr[i],
                "auc": roc_auc,
                "trueDistinct": sum(distinct >= t),
                "falseDistinct": sum(distinct < t),
                "maxDistinct": sum(targets == 1),
                "trueEquivalent": sum(equiv < t),
                "falseEquivalent": sum(equiv >= t),
                "maxEquivalent": sum(targets == 0),
            }
            for i, t in enumerate(thresholds)
        ])
        
        at_08 = meaningful[mask] >= 0.8
        tp = int(np.sum(at_08 & (target_resolved[mask] == 1)))
        fp = int(np.sum(at_08 & (target_resolved[mask] == 0)))
        positives = int(np.sum(target_resolved[mask] == 1))
        negatives = int(np.sum(target_resolved[mask] == 0))

        summary["budgets"][key] = {
            "clear_pairs": int(sum(mask)),
            "resolved_targets": positives,
            "practical_null_targets": negatives,
            "auc": roc_auc,
            "auc_resolved": auc_resolved,
            "threshold_0_8_tpr": None if positives == 0 else tp / positives,
            "threshold_0_8_fpr": None if negatives == 0 else fp / negatives,
        }
    return rows, rocRows, summary


def testModel(pairedOutcomes: dict[np.ndarray], datasetDirectory: Path, outDir: Path):
    taskDirectory = datasetDirectory / f"NEW/task1"
    manifest = json.load(open(taskDirectory / "dataset.json"))
    splits = np.load(taskDirectory / manifest["splits"], allow_pickle=True)

    rows, rocRows, summary = disjoint_effect_posterior_evaluation(
        leftIds=pairedOutcomes["leftId"],
        rightIds=pairedOutcomes["rightId"],
        targets=splits["target"],
        outcomes=pairedOutcomes["outcomes"],
    )

    outDir.mkdir(exist_ok=True)
    rowsDf = pd.DataFrame([
        {
            "left_id": r["left_id"], 
            "right_id": r["right_id"], 
            "trials": r["trials"],
            "budget": int(budget),
            **r["budgets"][budget],
        }
        for r in rows
        for budget in r["budgets"].keys()
    ])
    rowsDf.to_csv(outDir / "disjointEffectPosteriorEval.csv")
    pd.DataFrame(rocRows).to_csv(outDir / "disjointEffectPosteriorEval_roc.csv")

    print(summary)


if __name__ == "__main__":
    repository = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("datasetDirectory", type=Path)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()

    pairedOutcomes = getOutcomes(arguments.datasetDirectory)
    testModel(pairedOutcomes, arguments.datasetDirectory, arguments.output)


"""
python scripts/buildTask1PairedOutcomesDataset.py datasets --output models/NEW/task1 

"""
