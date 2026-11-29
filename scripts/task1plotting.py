from __future__ import annotations
import argparse
import csv
from pathlib import Path
import sys
import json
import pandas as pd
import pickle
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
from bbqldpc.discrimination import individualHistogramsMatch, xzOverlap2WlSeparates, symmetricPairFeatures, embeddingDistance
from matplotlib.colors import LinearSegmentedColormap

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

TASK1_XGBOOST_FEATURES = [] #"Xsummary", "exact", "pw2", "exact+expansion18", "expansion18", "crossSummary"]
ROC_CLASH_FEATURES = [
    "chain", "Xsummary", "GraphOrbitXspectrum", "exact", "pw2", "expansion18", "wl2", "wl1", "dpbr",
    # "XsummaryXgboost", "exactXgboost", "pw2Xgboost", 
    "DirectXzWl2",
]
CLASH_THRESHOLD = 1e-10

def get_roc_clashes_df(allFeaturesDf: pd.DataFrame, featureNames: list[str], desc:str, path: Path, codes: list[BuiltBbCode] | None = None, method: str="abs", baseClashes: pd.DataFrame | None = None) -> tuple[ClashSummary, pd.DataFrame | None]:
    # Can load entire dataset into memory
    if path.exists():
        clashesDf = pd.read_csv(path)
        print("loaded clashes", clashesDf.keys())
        missing = [f for f in featureNames if f not in clashesDf and f in allFeaturesDf]
    else:
        path.parent.mkdir(exist_ok=True)
        clashesDf = None
        missing = [f for f in featureNames if f in allFeaturesDf]

    # Recompute
    # missing += ["wl2"]
    if len(missing) > 0:
        print("Computing missing clashes", missing)

        LER_keys = [k for k in allFeaturesDf.keys() if 'LER' in k]
        # def compare(left, right, k):
        #     if k == "wl2":
        #         return 1 - individualHistogramsMatch(np.asarray(left[k]), np.asarray(right[k]))
        #     if k == "wl1":
        #         return 1 - (left[k] == right[k])

        #     return DIFF_METHODS[method](np.asarray(left[k]), np.asarray(right[k]))

        n = len(allFeaturesDf)
        ids = allFeaturesDf["codeId"].to_numpy()

        numeric = {
            k: np.stack(allFeaturesDf[k].to_numpy()).reshape(n, -1)
            for k in [*LER_keys, *missing]
            if k not in {"wl2"}
        }
        if "wl2" in missing:
            length = int(np.max(np.array(allFeaturesDf["wl2"].tolist()).reshape(-1)) + 1)
            print("wl2 ncols", length)
            wl2 = np.stack([
                np.bincount(np.asarray(row, dtype=np.intp).ravel(), minlength=length)
                for row in allFeaturesDf["wl2"]
            ], axis=0)
            print(wl2)

        batches = []
        for i in tqdm(range(n-1)):
            right = slice(i + 1, None)
            columns = {"left": ids[i], "right": ids[right], "method": method}

            for k in LER_keys:
                columns[f"{k}_diff"] = np.abs(numeric[k][right, 0] - numeric[k][i, 0])

            for k in missing:
                # Want 0 if equivalent
                if k == "wl1":
                    scores = np.any(numeric[k][right] != numeric[k][i], axis=1)
                elif k == "wl2":
                    scores = np.any(wl2[right] != wl2[i], axis=1)
                else:
                    delta = numeric[k][right] - numeric[k][i]
                    if method == "abs":
                        scores = np.abs(delta, out=delta).max(axis=1)
                    else:  # euclid is the existing sum of squared differences
                        scores = np.square(delta, out=delta).sum(axis=1)
                columns[k] = scores.astype(np.int8) if k in {"wl1", "wl2"} else scores

            batches.append(pd.DataFrame(columns))
        
        clashesDf_ = pd.concat(batches, ignore_index=True)

        # tempFp = addDetailToFp(path, "_temp")
        # if tempFp.exists():
        #     with open(tempFp, "rb") as f:
        #         clashesInfo = pickle.load(f)
        #         clashes = clashesInfo["clashes"]
        #         resumeIdx = clashesInfo["resumeIdx"]
        # else:
        #     clashes = []
        #     resumeIdx = 0
        # for i, left in tqdm(allFeaturesDf.iloc[resumeIdx:].iterrows(), total=len(allFeaturesDf) - resumeIdx):
        #     for j, right in allFeaturesDf.iloc[i + 1:].iterrows():
        #         clashes.append([
        #             {
        #                 "left": left.codeId,
        #                 "right": right.codeId,
        #                 "method": method,
        #                 **{ f"{k}_diff": abs(left[k] - right[k]) if k in allFeaturesDf else None  for k in LER_keys},
        #                 **{
        #                     k: compare(left, right, k)
        #                     for k in missing
        #                 }
        #             }
        #         ])
        #     with open(tempFp, "wb") as f:
        #         pickle.dump({"clashes": clashes, "resumeIdx": i+1}, f)
        # clashesDf_ = pd.DataFrame(clashes)

        if clashesDf is not None:
            clashesDf = pd.concat([
                clashesDf.set_index(["left", "right"]).loc[:, [col for col in clashesDf.keys() if col not in missing + ['left', 'right']]], 
                clashesDf_.set_index(["left", "right"]).loc[:, missing]
            ], axis=1, ignore_index=False)
            clashesDf = clashesDf.reset_index()
        else:
            clashesDf = clashesDf_

    # Aggregate metrics
    clashesDf["exact"] = DIFF_AGG[method]([clashesDf[k] for k in EXACT_FEATURE_NAMES], axis=0)
    clashesDf["Xsummary"] = DIFF_AGG[method]([clashesDf[k] for k in XSUMMARY_FEATURE_NAMES], axis=0)
    clashesDf["exactXsummary"] = DIFF_AGG[method]([clashesDf[k] for k in XSUMMARY_FEATURE_NAMES + EXACT_FEATURE_NAMES], axis=0)
    clashesDf["dpbr"] = DIFF_AGG[method]([clashesDf[k] for k in DPBR_FEATURE_NAMES], axis=0)

    print(len(clashesDf))

    # clashesDf["combined"] = DIFF_AGG[method]([clashesDf[k] for k in featureNames if k in clashesDf], axis=0)
    clashesDf["combined"] = 1

    clashesDf["clash_weight"] = np.sum([clashesDf[k] for k in featureNames if k in clashesDf], axis=0)

    # Copy equivalences from another df if applicable
    if baseClashes and "target" in baseClashes and not "target" in clashesDf:
        baseClashes = baseClashes.set_index(["left", "right"])
        clashesDf = clashesDf.set_index(["left", "right"])
        clashesDf["target"] = baseClashes.target

        clashesDf = clashesDf.reset_index()
    
    clashesDf.to_csv(path, index=False)
    print("saved clashes", path)

    # Bonus clashes computed for pairs directly (takes ages, be warned):
    # if "DirectXzWl2" not in clashesDf:
    #     codesDict = {
    #         code.codeId: code for code in codes
    #     }
    #     clashesDf["DirectXzWl2"] = [
    #         xzOverlap2WlSeparates(codesDict[left], codesDict[right])
    #         for left, right in tqdm(zip(clashesDf.left, clashesDf.right), desc="DirectXzWl2", total=len(clashesDf))
    #     ]
    #     clashesDf.to_csv(path, index=False)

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
            print("no clash entry found for pair")
            task1Clashes.append({
                    "left": l,
                    "right": r,
                }
            )
    task1Clashes = pd.DataFrame(task1Clashes)
    print("verify targets")
    print(np.all(task1Clashes.target == taskDf.target), np.any(task1Clashes.target == taskDf.target))
    task1Clashes["target"] = taskDf.target

    # Train some XGboost disriminator models
    # featuresDf = featuresDf.set_index("codeId")
    # for inputFeatureName in TASK1_XGBOOST_FEATURES:
    #     mName = f"{inputFeatureName}Xgboost"
    #     model = ExactPairXgboostDiscriminator()
    #     # 2d arrays need special treatment
    #     left = np.array(featuresDf.loc[task1Clashes.left, inputFeatureName].tolist())
    #     print("xgboost feature", left[0])
    #     right = np.array(featuresDf.loc[task1Clashes.right, inputFeatureName].tolist())
    #     model.fit(
    #         left, 
    #         right,
    #         task1Clashes.target,
    #     )
    #     joblib.dump(model, modelPath / "task1" / f"{mName}.joblib", compress=3)
    #     print("Saved", modelPath / "task1" / f"{mName}.joblib")

    #     task1Clashes[mName] = model.predictProbability(
    #         left, 
    #         right,
    #     )

    modelThresholds = vis_roc_clashes_equiv(task1Clashes, featuresDf, filepath, include_restricted=True)

    return modelThresholds, task1Clashes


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

    print("vis roc clashes equiv df", clashesDf)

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
        if np.any(pd.isnull(clashesDf[k])):
            print("Skip roc for", k, np.sum(pd.isnull(clashesDf[k])))
            continue
        # Distinct graphs are positive labels.
        fpr, tpr, thresholds = roc_curve(targets, clashesDf[k], pos_label=1)
        roc_auc = auc(fpr, tpr)
        all_fpr.append(fpr)
        all_tpr.append(tpr)
        all_thresholds.append(thresholds)
        all_auc.append(roc_auc)
        all_names.append(k)

        print(k, "\t", roc_auc)

    distinct = clashesDf[targets == 1]
    equiv = clashesDf[targets == 0]
    rocDf = pd.DataFrame([
        {
            "model": name,
            "threshold": t,
            "falsePositiveRate": all_fpr[i][j],
            "truePositiveRate": all_tpr[i][j],
            "trueDistinct": sum(distinct[name] >= t),
            "falseDistinct": sum(distinct[name] < t),
            "maxDistinct": sum(targets == 1),
            "trueEquivalent": sum(equiv[name] < t),
            "falseEquivalent": sum(equiv[name] >= t),
            "maxEquivalent": sum(targets == 0),
            "auc": all_auc[i],
        }
        for i, name in tqdm(enumerate(all_names), desc="loading roc df")
        for j, t in enumerate(all_thresholds[i])
    ])
    rocDf["accCount"] = rocDf["trueEquivalent"] + rocDf["trueDistinct"]
    rocDf["acc"] = rocDf["accCount"] / (rocDf["maxEquivalent"] + rocDf["maxDistinct"])

    # # Certain models should be inverted (we can do this since the task is binary)
    # groupedRoc = rocDf.groupby("model")["acc"].agg(["min", "max"])# rocDf.sort_values(by=["acc"]).groupby("model")
    # inversions = 1 - groupedRoc["min"] > groupedRoc["max"]
    # invertedModels = groupedRoc.index[inversions]

    # mask = rocDf["model"].isin(invertedModels)
    # rocDf["inverted"] = mask

    # countCols = ["trueDistinct", "falseDistinct", "trueEquivalent", "falseEquivalent"]
    # flippedCols = ["falseDistinct", "trueDistinct", "falseEquivalent", "trueEquivalent"]
    # rocDf.loc[mask, countCols] = rocDf.loc[mask, flippedCols].to_numpy()

    # rateCols = ["falsePositiveRate", "truePositiveRate"]
    # rocDf.loc[mask, rateCols] = 1 - rocDf.loc[mask, rateCols]

    # rocDf.loc[mask, "auc"] = 1 - rocDf.loc[mask, "auc"]
    # rocDf.loc[mask, "accCount"] = (rocDf["trueEquivalent"] + rocDf["trueDistinct"]) - rocDf.loc[mask, "accCount"]
    # rocDf.loc[mask, "acc"] = 1 - rocDf.loc[mask, "acc"]

    # for i, name in enumerate(all_names):
    #     if name in invertedModels:
    #         all_fpr[i] = (1 - all_fpr[i])[::-1]
    #         all_tpr[i] = (1 - all_tpr[i])[::-1]
    #         all_auc[i] = 1 - all_auc[i]


    rocDf["truePositiveAccContrib"] = rocDf["trueEquivalent"] / (rocDf["maxEquivalent"] + rocDf["maxDistinct"])
    rocDf.to_csv(addDetailToFp(filepath, "_roc").with_suffix(".csv"))


    print("\nRoc Df")
    print(rocDf.sort_values(by=["acc"]).groupby("model").last())

    modelThresholds = {}

    ax = None
    grouped = rocDf.sort_values(by=["threshold"]).groupby("model")
    for i, k in enumerate(all_names):
        subgroup = grouped.get_group(k).reset_index()

        best = subgroup.iloc[subgroup.acc.idxmax()]
        modelThresholds[k] = best.threshold

        n = best.maxDistinct + best.maxEquivalent
        ax = subgroup.plot.line(
            x="threshold", y="acc", color=COLORSM[i % len(COLORSM)], style=".-", ax=ax, 
            label=f"({best.acc*100:.1f}%) {k}", 
            figsize=(8,5)
        )
        ax.semilogx()
        ax.set_xlim(1e-4, 10)
        ax.set_ylim(-0.01, 1.01)
        ax = subgroup.plot.line(
            x="threshold", y="truePositiveAccContrib", color=COLORSM[i % len(COLORSM)], style="--", ax=ax, 
            label="True positive contribution" if i == 0 else "_", 
            linewidth=1,
        )
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy vs threshold for classifying distinct code pairs")
    ax.axhline(y=rocDf.maxEquivalent.mean() / n, color=BLACK, linewidth=1, linestyle="--", label=f"Equivalent code pairs ({rocDf.maxEquivalent.mean() * 100/n:.1f}%)")
    ax.axhline(y=rocDf.maxDistinct.mean() / n, color=BLACK, linewidth=1, linestyle="-", label=f"Distinct code pairs ({rocDf.maxDistinct.mean() * 100/n:.1f}%)")

    ax.grid(True)
    ax.legend(loc="lower left")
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
    ax.set_title("ROC for classifying distinct code pairs")
    ax.legend(loc="lower right")
    ax.grid()
    export_fig(fig, addDetailToFp(filepath, '_roc'))

    return modelThresholds


def vis_threshold_clashes(clashesSummary: ClashSummary, clashesDf: pd.DataFrame | None, featuresDf: pd.DataFrame, featureNames: list[str], title: str, filepath: Path, modelThresholds: dict[str, float], restrict: bool=False):
    # Vis thresholded clashes
    LER_keys = [k for k in clashesDf.keys() if "ler" in k.lower()]

    thresholdClashDf = clashesDf.loc[:, ["target", "left", "right"] + LER_keys].copy()
    availableFeatures = [f for f in featureNames + ["combined"] if f in clashesDf and f in modelThresholds]
    thresholdClashDf.loc[:, availableFeatures] = clashesDf.loc[:, availableFeatures] < np.repeat([[
        modelThresholds[m] for m in availableFeatures
    ]], len(thresholdClashDf), axis=0)
    # print(thresholdClashDf)

    # Doesn't matter what the score is here, we just want the column to exist
    thresholdClashDf["combined"] = 1

    # vis_clashes(clashesSummary, thresholdClashDf, featuresDf, featureNames, title + " (Best model threshold)", filepath, restrict=restrict)

    # Again but with fixed threshold:
    thresholdClashDf = clashesDf.loc[:, ["target", "left", "right"] + LER_keys].copy()
    availableFeatures = [f for f in featureNames + ["combined"] if f in clashesDf]
    thresholdClashDf.loc[:, availableFeatures] = clashesDf.loc[:, availableFeatures] < CLASH_THRESHOLD

    vis_clashes(clashesSummary, thresholdClashDf, featuresDf, featureNames, title + " (1e-10 threshold)", addDetailToFp(filepath, f"-{CLASH_THRESHOLD:.2g}"), restrict=restrict)

    # # Just the sorted LER clashes with gradient
    # plotSortedLerDiff(addDetailToFp(filepath, f"-raw"), clashesDf, restrict=restrict)


def extract_code_data(root: Path, task: str, method: str = "abs") -> dict[str, pd.DataFrame | list[dict] | ClashSummary]:
    basePath = root / "codes" / task

    manifest = json.loads((basePath / "codes.json").read_text())
    codes = manifest["codes"]
    builtCodes = [buildBbCode(BbCodeSpec.fromDict(c)) for c in codes]

    splitFeaturesPath = basePath / manifest["splitFeatures"]
    featuresDf = compute_split_features(builtCodes, loadpath=splitFeaturesPath, ignore_goxs=task != "adversarial")

    # Add in agg features
    for featurename, components in [
        ("Xsummary", ("XTokenDist", "XTokenCov")),
        ("exact+expansion18", ("exact", "expansion18")),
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
    featuresDf["d"] = [(code["distance"] if "distance" in code else np.nan) for code in codes]
    featuresDf["kd2/n"] = np.where(~np.isnan(featuresDf["d"]), featuresDf["k"] * np.square(featuresDf["d"]) / featuresDf["n"], np.nan)

    clashesSummary, clashesDf = get_roc_clashes_df(
        featuresDf, CLASH_FEATURE_NAMES,
        f"{task} codes",
        path=basePath / f"clashes-{method}_roc.csv",
        codes=builtCodes,
        method=method,
    )

    if clashesDf is not None and "target" not in clashesDf:
        print("Computing tanner equivalence...")
        tannerEq = getCodeEquivalence(
            builtCodes, featuresDf, clashesDf
        )
        # Invert to match task 1 format
        clashesDf["target"] = [0 if teq else 1 for teq in tannerEq]
        print("Added tanner equivalence", len(tannerEq), sum(tannerEq))

        clashesDf.to_csv(basePath / f"clashes-{method}_roc.csv", index=False)

        # print("Obtaining target equivalences")
        # baseClashesDf = pd.read_csv(basePath / f"clashes.csv")
        # if "target" in baseClashesDf:
        #     clashesDf["target"] = baseClashesDf.target
        #     clashesDf.to_csv(basePath / f"clashes-{method}_roc.csv")
        # else:
        #     print("skipping")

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
    parser.add_argument("--output", type=Path, default=Path("results/figures/task1/"))
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)

    root = Path("./datasets").resolve()
    modelPath = Path('./models/NEW')
    outDir = arguments.output
    outDir.parent.mkdir(exist_ok=True)

    modelThresholds = None
    modelThresholdsFp = outDir / "task1_model_thresholds.json"

    # Dataset info
    # for method in DIFF_METHODS.keys():
    for method in ["abs"]:
        print(method)
        for task in ["adversarial", "sampled"]:
        # for task in ["sampled"]:
            print(f"\n\n-------- Task {task} --------")
            baseData = extract_code_data(root, task, method=method)
        
            # task 1
            if task == "adversarial":
                print(f"\n\n-------- Task 1 --------")
                predData = extract_predictions(root, modelPath, 1)
                modelThresholds, task1ClashesDf = task1_roc_clashes(
                    baseData["clashesDf"], baseData["featuresDf"], predData["splitDf"],
                    outDir / f"task1_clashes-{method}.png", modelPath,
                )

                with open(modelThresholdsFp, "w") as f:
                    json.dump(modelThresholds, f)

                vis_threshold_clashes(
                    baseData["clashesSummary"], task1ClashesDf, baseData["featuresDf"],
                    PLOT_CLASH_FEATURE_NAMES, f"{REMAP_TASK[1]} dataset clashes",
                    outDir / f"task1_clashes-{method}_threshold.png",
                    modelThresholds, restrict=True,
                )

            clashesDf = eval_task1_models(baseData["clashesDf"], baseData["featuresDf"], modelPath)

            if modelThresholds is None:
                with open(modelThresholdsFp, "r") as f:
                    modelThresholds = json.load(f)
                    print("Loaded model thresholds", modelThresholds)

            vis_threshold_clashes(
                baseData["clashesSummary"], clashesDf, baseData["featuresDf"],
                PLOT_CLASH_FEATURE_NAMES, f"{REMAP_TASK[task]} dataset clashes",
                outDir / f"task{task}_clashes-{method}_threshold.png",
                modelThresholds,
            )


            # vis_roc_clashes_equiv(
            #     clashesDf, baseData["featuresDf"],
            #     filepath=outDir / f"task-{task}_clashes.png",
            # )

"""
python scripts/task1plotting.py
"""
