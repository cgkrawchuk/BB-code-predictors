from __future__ import annotations
import argparse
import csv
from pathlib import Path
import sys
import json
import pandas as pd
import joblib
from dataclasses import dataclass
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve, RocCurveDisplay, auc

from bbqldpc.features import featureRegistry, decompDpbrFeatures
from bbqldpc.datasets.final import loadFinalManifest
from bbqldpc.evaluation import bestSelectionMetrics, meanWithinGroupSpearman
from bbqldpc import BbCodeSpec, buildBbCode, BuiltBbCode
from bbqldpc.discrimination import individualHistogramsMatch, xzOverlap2WlSeparates, symmetricPairFeatures, ExactPairXgboostDiscriminator, embeddingDistance
from matplotlib.colors import LinearSegmentedColormap

from trainModel import ALL_TASK2, ALL_TASK3
from task1_core import rooted_isomorphic, rooted_tanner_graph
from plotFinalResults import *

pd.set_option('display.max_rows', 50)
pd.set_option('display.max_columns', None)


DIFF_METHODS = {
    "abs": lambda left, right: np.max(np.abs(left - right)).item(),
    "euclid": lambda left, right: np.sum(np.square(left - right)).item(),
}
DIFF_AGG = {
    "abs": np.max,
    "euclid": np.sum,
}

TASK1_XGBOOST_FEATURES = ["Xsummary", "exact", "pw2", "exact+expansion18", "expansion18", "crossSummary"]
ROC_CLASH_FEATURES = ["chain", "Xsummary", "GraphOrbitXspectrum", "exact", "pw2", "expansion18"]

def get_roc_clashes_df(allFeaturesDf: pd.DataFrame, featureNames: list[str], desc:str, path: Path, codes: list[BuiltBbCode], method: str="abs", baseClashes: pd.DataFrame | None = None) -> tuple[ClashSummary, pd.DataFrame | None]:
    # Can load entire dataset into memory
    if path.exists():
        clashesDf = pd.read_csv(path)
        print("loaded clashes", clashesDf.keys())
    else:
        print("Computing clashes...")
        LER_keys = [k for k in allFeaturesDf.keys() if 'LER' in k]
        clashes = [
            {
                "left": left.codeId,
                "right": right.codeId,
                "method": method,
                **{ f"{k}_diff": abs(left[k] - right[k]) if k in allFeaturesDf else None  for k in LER_keys},
                **{
                    k: (
                        # Special treatment for wl histograms
                        individualHistogramsMatch(np.asarray(left[k]), np.asarray(right[k]))
                        if k == "wl2" else
                        left[k] == right[k] # comparing the string hash
                        if k == "wl1" else
                        DIFF_METHODS[method](np.asarray(left[k]), np.asarray(right[k]))
                    )
                    for k in featureNames
                }
            }
            for i, left in tqdm(allFeaturesDf.iterrows())
            for j, right in allFeaturesDf.iloc[i + 1:].iterrows()
        ]
        clashesDf = pd.DataFrame(clashes)

        # Aggregate metrics
        clashesDf["exact"] = DIFF_AGG[method]([clashesDf[k] for k in EXACT_FEATURE_NAMES], axis=0)
        clashesDf["Xsummary"] = DIFF_AGG[method]([clashesDf[k] for k in XSUMMARY_FEATURE_NAMES], axis=0)
        clashesDf["exactXsummary"] = DIFF_AGG[method]([clashesDf[k] for k in XSUMMARY_FEATURE_NAMES + EXACT_FEATURE_NAMES], axis=0)
        clashesDf["dpbr"] = DIFF_AGG[method]([clashesDf[k] for k in DPBR_FEATURE_NAMES], axis=0)

        clashesDf["clash_weight"] = np.sum([clashesDf[k] for k in featureNames], axis=0)

        # Copy equivalences from another df if applicable
        if baseClashes and "target" in baseClashes and not "target" in clashesDf:
            baseClashes = baseClashes.set_index(["left", "right"])
            clashesDf = clashesDf.set_index(["left", "right"])
            clashesDf["target"] = baseClashes.target

            clashesDf = clashesDf.reset_index()

        # Bonus clashes computed for pairs directly:
        codesDict = {
            code.codeId: code for code in codes
        }
        clashesDf["DirectXzWl2"] = [
            xzOverlap2WlSeparates(codesDict[left], codesDict[right])
            for left, right in zip(clashesDf.left, clashesDf.right)
        ]

        clashesDf.to_csv(path, index=False)
        print("saved clashes", path)

    print(f"\nClashes summary ({desc})")
    # Make sure we restrict to code ids that are present in featuresDf
    clashesDf = clashesDf[np.isin(clashesDf.left, allFeaturesDf.codeId) & np.isin(clashesDf.right, allFeaturesDf.codeId)].copy()

    entries = []
    LER_keys = [k for k in allFeaturesDf if 'LER' in k]
    for codeId in allFeaturesDf["codeId"]:
        subDf = clashesDf[(clashesDf.left == codeId) | (clashesDf.right == codeId)]
        entry = {
            "codeId": codeId,
            "n_clashes": sum(subDf.clash_weight > 0),
            "clash_weight": subDf[subDf.clash_weight > 0].clash_weight.mean(),
            **{
                f"{k}_diff": subDf[subDf.clash_weight > 0][f"{k}_diff"].mean()
                for k in LER_keys
            }
        }
        entries.append(entry)

    perCodeDf = pd.DataFrame(entries).set_index("codeId")
    clash_feature_keys = [
        k for k in CLASH_FEATURE_NAMES + AGG_CLASH_FEATURE_NAMES
        if k in clashesDf
    ]
    clashesSummary = ClashSummary(
        pair_count=len(clashesDf),
        counts=clashesDf.loc[:, clash_feature_keys].sum(),
        perCodeDf=perCodeDf,
    )
    print("perCodeDf", perCodeDf)
    print("Proportion")
    print(clashesSummary.proportions)
    print("Count")
    print(clashesSummary.counts)

    return clashesSummary, clashesDf


def task1_roc_clashes(clashesDf: pd.DataFrame, featuresDf: pd.DataFrame, taskDf: pd.DataFrame, filepath: Path, modelPath: Path) -> None:
    clashesDf = clashesDf.set_index(["left", "right"])
    task1Clashes = []

    for l, r in zip(taskDf.left_codeId, taskDf.right_codeId):
        if (l,r) in clashesDf.index or (r,l) in clashesDf.index:
            entry = (
                clashesDf.loc[(l, r)]
                if (l, r) in clashesDf.index
                else clashesDf.loc[(r, l)]
            )
            task1Clashes.append({**entry.to_dict(), "left": l, "right": r})
        else:
            task1Clashes.append({
                    "left": l,
                    "right": r,
                }
            )
    task1Clashes = pd.DataFrame(task1Clashes)
    task1Clashes["target"] = taskDf.target

    # Train some XGboost disriminator models
    featuresDf = featuresDf.set_index("codeId")
    for inputFeatureName in TASK1_XGBOOST_FEATURES:
        mName = f"{inputFeatureName}Xgboost"
        model = ExactPairXgboostDiscriminator()
        # 2d arrays need special treatment
        left = np.array(featuresDf.loc[task1Clashes.left, inputFeatureName].tolist())
        print("xgboost feature", left[0])
        right = np.array(featuresDf.loc[task1Clashes.right, inputFeatureName].tolist())
        model.fit(
            left, 
            right,
            task1Clashes.target,
        )
        joblib.dump(model, modelPath / "task1" / f"{mName}.joblib", compress=3)
        print("Saved", modelPath / "task1" / f"{mName}.joblib")

        task1Clashes[mName] = model.predictProbability(
            left, 
            right,
        )

    vis_roc_clashes_equiv(task1Clashes, featuresDf, filepath, include_restricted=True)


def eval_task1_models(clashesDf: pd.DataFrame, featuresDf: pd.DataFrame, modelPath: Path):
    featuresDf = featuresDf.set_index("codeId")

    for inputFeatureName in TASK1_XGBOOST_FEATURES:
        mName = f"{inputFeatureName}Xgboost"
        model = joblib.load(modelPath / "task1" / f"{mName}.joblib")
        clashesDf[mName] = model.predictProbability(
            np.array(featuresDf.loc[clashesDf.left, inputFeatureName].tolist()),
            np.array(featuresDf.loc[clashesDf.right, inputFeatureName].tolist()),
        )
    return clashesDf


def vis_roc_clashes_equiv(clashesDf: pd.DataFrame, featuresDf: pd.DataFrame, filepath: Path, include_restricted: bool = False, targetKey: str = "target") -> None:
    fig, ax = plt.subplots(1,1, figsize=(10, 5))

    featureNames = [
        k for k in ROC_CLASH_FEATURES
        if k in clashesDf
    ]

    targets = clashesDf[targetKey]

    all_fpr = []
    all_tpr = []
    all_thresholds = []
    all_auc = []
    all_names = []
    for k in featureNames:
        if np.any(np.isnan(clashesDf[k])):
            continue
        fpr, tpr, thresholds = roc_curve(targets, clashesDf[k])
        roc_auc = auc(fpr, tpr)
        all_fpr.append(fpr)
        all_tpr.append(tpr)
        all_thresholds.append(thresholds)
        all_auc.append(roc_auc)
        all_names.append(k)

        print(k, "\t", roc_auc)

    rocDf = pd.DataFrame([
        {
            "model": name,
            "threshold": t,
            "falsePositiveRate": all_fpr[i][j],
            "truePositiveRate": all_tpr[i][j],
            "trueDistinct": sum(clashesDf[targets == 1][name] > t),
            "maxDistinct": sum(targets == 1),
            "trueEquivalent": sum(clashesDf[targets == 0][name] < t),
            "maxEquivalent": sum(targets == 0),
            "auc": all_auc[i],
        }
        for i, name in enumerate(all_names)
        for j, t in enumerate(all_thresholds[i])
    ])
    rocDf["accCount"] = rocDf["trueEquivalent"] + rocDf["trueDistinct"]
    rocDf["acc"] = rocDf["accCount"] / (rocDf["maxEquivalent"] + rocDf["maxDistinct"])
    rocDf["truePositiveAccContrib"] = rocDf["trueEquivalent"] / (rocDf["maxEquivalent"] + rocDf["maxDistinct"])
    rocDf.to_csv(addDetailToFp(filepath, "_roc").with_suffix(".csv"))

    print("\nRoc Df")
    print(rocDf.sort_values(by=["acc"]).groupby("model").first())

    ax = None
    grouped = rocDf.sort_values(by=["threshold"]).groupby("model")
    for i, k in enumerate(all_names):
        subgroup = grouped.get_group(k).reset_index()

        best = subgroup.iloc[subgroup.acc.idxmax()]
        n = best.maxDistinct + best.maxEquivalent
        ax = subgroup.plot.line(
            x="threshold", y="acc", color=COLORSM[i % len(COLORSM)], style=".-", ax=ax, 
            label=f"({best.threshold:.3g}, {best.acc*100:.2f}%) {k}", 
            figsize=(8,5)
        )
        # ax.semilogx()
        # ax.set_xlim(1e-8, 10)
        ax.set_ylim(-0.01, 1.01)
        ax = subgroup.plot.line(
            x="threshold", y="truePositiveAccContrib", color=COLORSM[i % len(COLORSM)], style="--", ax=ax, 
            label="True positive contribution" if i == 0 else "_", 
            linewidth=1,
        )
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy vs threshold for classifying equivalent code pairs")
    ax.axhline(y=rocDf.maxEquivalent.mean() / n, color=BLACK, linewidth=1, linestyle="--", label="Proportion of equivalent code pairs")
    ax.axhline(y=rocDf.maxDistinct.mean() / n, color=BLACK, linewidth=1, linestyle="-", label="Proportion of distinct code pairs")

    ax.grid(True)
    ax.legend()
    export_fig(ax.get_figure(), addDetailToFp(filepath, '_acc'))
    
    
    display = RocCurveDisplay(
        fpr=all_fpr, tpr=all_tpr, roc_auc=all_auc, name=all_names,
    )
    display.plot(curve_kwargs=[{
        "c": COLORSM[i % len(COLORSM)],
        "linestyle": ["-", "--", "-.", ":"][i % 4],
        "alpha": 1,
    } for i, k in enumerate(all_names)])
    fig = plt.gcf()
    ax = plt.gca()
    ax.set_title("ROC for classifying equivalent code pairs")
    ax.grid()
    # ax.legend(bbox_to_anchor=(1.2, 1), loc="upper left")
    export_fig(fig, addDetailToFp(filepath, '_roc'))



def extract_code_data(root: Path, task: str, method: str = "abs") -> dict[str, pd.DataFrame | list[dict] | ClashSummary]:
    basePath = root / "codes" / task

    manifest = json.loads((basePath / "codes.json").read_text())
    codes = manifest["codes"]
    builtCodes = [buildBbCode(BbCodeSpec.fromDict(c)) for c in codes]

    splitFeaturesPath = basePath / manifest["splitFeatures"]
    featuresDf = compute_split_features(builtCodes, loadpath=splitFeaturesPath)

    # Add in agg features
    for featurename, components in [
        ("Xsummary", ("XTokenDist", "XTokenCov")),
        ("exact+expansion18", ("exact", "XTokenCov")),
        ("exact+Xsummary", ("exact", "Xsummary")),
        ("exact+pw2", ("exact", "pw2")),
    ]:
        if featurename not in featuresDf:
            featuresDf[featurename] = [
                np.concatenate(items)
                for items in zip(*[featuresDf[component] for component in components])
            ]

    # Re-export
    np.savez_compressed(
        splitFeaturesPath,
        **{c: paddedStack(featuresDf[c].values) for c in featuresDf.columns},
        allow_pickle=True,
    )

    for lerPath in manifest["LER"]:
        ler_data = json.loads((basePath / lerPath).read_text())
        per = ler_data["config"]["physicalErrorRate"]
        featuresDf[f"LER@{per}"] = [r['ler'] for r in ler_data["result"]]

    featuresDf["n"] = [((code["shape"][0] * code["shape"][1]) if "shape" in code else None) for code in codes]
    featuresDf["k"] = [(code["k"] if "k" in code else None) for code in codes]
    featuresDf["d"] = [(code["distance"] if "distance" in code else None) for code in codes]
    featuresDf["kd2/n"] = featuresDf["k"] * featuresDf["d"] ** 2 / featuresDf["n"]

    clashesSummary, clashesDf = get_roc_clashes_df(
        featuresDf, CLASH_FEATURE_NAMES,
        f"{task} codes",
        path=basePath / f"clashes-{method}_roc.csv",
        codes=builtCodes,
    )

    if clashesDf is not None and "target" not in clashesDf:
        print("Obtaining target equivalences")
        baseClashesDf = pd.read_csv(basePath / f"clashes.csv")
        if "target" in baseClashesDf:
            clashesDf["target"] = baseClashesDf.target
            clashesDf.to_csv(basePath / f"clashes-{method}_roc.csv")
        else:
            print("skipping")

    return {
        "task": task,
        "manifest": manifest,
        "codes": codes,
        "clashesSummary": clashesSummary,
        "clashesDf": clashesDf,
        "featuresDf": featuresDf,
    }



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results/finalModels"))
    parser.add_argument("--output", type=Path, default=Path("results/finalModels/figures"))
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)

    root = Path("./datasets").resolve()
    modelPath = Path('./models/NEW')
    outDir = arguments.output

    # Dataset info
    for method in DIFF_METHODS.keys():
        print(method)
        for task in ["adversarial", "sampled"]:
            # for task in ["adversarial"]:
            print(f"\n\n-------- Task {task} --------")
            baseData = extract_code_data(root, task, method=method)
        
            # task 1
            if task == "adversarial":
                print(f"\n\n-------- Task 1 --------")
                predData = extract_predictions(root, modelPath, 1)
                task1_roc_clashes(
                    baseData["clashesDf"], baseData["featuresDf"], predData["splitDf"],
                    outDir / f"task1_clashes-{method}.png", modelPath,
                )

            clashesDf = eval_task1_models(baseData["clashesDf"], baseData["featuresDf"], modelPath)

            vis_roc_clashes_equiv(
                clashesDf, baseData["featuresDf"],
                filepath=outDir / f"task-{task}_clashes.png",
            )

"""
python scripts/task1plotting.py
"""
