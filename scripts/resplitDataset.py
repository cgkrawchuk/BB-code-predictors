#!/usr/bin/env python3
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import sys
import json
import pandas as pd
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedGroupKFold, StratifiedKFold, GroupKFold

from bbqldpc.pathway import PathwayCounts
from bbqldpc.features import featureRegistry, decompDpbrFeatures
from bbqldpc.datasets.final import loadFinalManifest
from bbqldpc.evaluation import bestSelectionMetrics, meanWithinGroupSpearman
from bbqldpc import BbCodeSpec, buildBbCode, BuiltBbCode
from bbqldpc.evaluation import withinGroupRankTarget, withinGroupTopRelevance

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

BINS = [0] + [10 ** e for e in range(-6, 2)]


def pathwayCounts(values: np.lib.npyio.NpzFile, indices: np.ndarray, budget: int = 64) -> list[PathwayCounts]:
    records = []
    for index in indices:
        fallback = int(values["fallback"][index, :budget].sum())
        post = int(values["post"][index, :budget].sum())
        bp = int(values["bp"][index, :budget].sum())
        records.append(PathwayCounts(budget, fallback, post, bp))
    return records



def load_data(root: Path, task: str) -> dict[str, pd.DataFrame]:
    basePath = root / "codes" / task

    manifest = json.loads((basePath / "codes.json").read_text())
    codes = manifest["codes"]

    codesDf = pd.DataFrame(codes)
    codesDf["ell"] = [s[0] for s in codesDf["shape"]]
    codesDf["m"] = [s[1] for s in codesDf["shape"]]
    codesDf["n"] = codesDf.ell * codesDf.m * 2
    codesDf["shape_"] = [str(s) for s in codesDf["shape"]]
    codesDf["group"] = [f"{s[0]}x{s[1]}" for s in codesDf["shape"]]
    groupOrder = {
        g: i
        for i, g in enumerate(list(codesDf["group"].unique()))
    }
    codesDf["groupIndex"] = [groupOrder[g] for g in codesDf["group"]]

    shape_order = [str(shape) for shape in codesDf["shape_"].unique()]
    codesDf["shape_id"] = [shape_order.index(shape) for shape in codesDf["shape_"]]

    dpbrMap = {}
    for lerPath in manifest["LER"]:
        # Assume only one file per physical error rate
        ler_data = json.loads((basePath / lerPath).read_text())
        per = ler_data["config"]["physicalErrorRate"]
        codesDf[f"LER@{per}"] = [r['ler'] for r in ler_data["result"]]
        codesDf[f"LER@{per}_binned"] = pd.cut(codesDf[f"LER@{per}"], BINS, labels=BINS[1:])
        codesDf[f"LER@{per}_binned_"] = codesDf[f"LER@{per}_binned"].to_string()
        # Extract where the dpbr features should be
        dpbrMap[f"LER@{per}"] = Path(lerPath).stem + ".npz"

    return {
        "task": task,
        "manifest": manifest,
        "codes": codes,
        "df": codesDf,
        "dpbr": dpbrMap,
    }


ALL_SPLITS = {
    # name: (strata, group, target)
    "LER@0.07-shape": ('LER@0.07_binned_', 'shape_id', "LER@0.07"),
    "LER@0.03-shape": ('LER@0.03_binned_', 'shape_id', "LER@0.03"),
}

def compute_splits(dfSplit: pd.DataFrame, taskNo: int) -> pd.DataFrame:
    if taskNo not in [2, 3]:
        print(f"Unrecognized taskNo: {taskNo}. Should be 2 or 3 only.")

    cv = StratifiedGroupKFold(n_splits=5, shuffle=False)
    for split_name, (strata_key, group_key, target_key) in ALL_SPLITS.items():
        splits = list(
            cv.split(X=np.arange(len(dfSplit)), y=dfSplit[strata_key], groups=dfSplit[group_key]))
        split_label = np.empty(len(dfSplit), dtype=str)
        for i, split in enumerate(splits):
            split_label[split[1]] = chr(i + 97)

        dfSplit[split_name] = split_label

        # Extra labelling
        train_key = f"train_{split_name}"
        gen_key = f"gen_{split_name}"

        dfSplit[train_key] = [s in 'abc' for s in dfSplit[split_name]]
        # For each group in the train splits, sample 2 entries to be added to a testing split
        xTestIndices = dfSplit[dfSplit[train_key]].groupby("shape_").sample(2, random_state=467678).index
        dfSplit[split_name] = np.where(np.isin(dfSplit.index, xTestIndices), "f", dfSplit[split_name])

        # Update train class
        dfSplit[train_key] = [s in 'abc' for s in dfSplit[split_name]]
        seen_groups = dfSplit[dfSplit[train_key]].shape_.unique()
        test_groups = dfSplit[~dfSplit[train_key]].shape_.unique()

        dfSplit[f"target_{split_name}"] = dfSplit[target_key]
        if taskNo == 3:
            # Compute the within-group ranking. Isolate per split.
            # Note that the f split will need special treatment later.
            dfSplit[f"ranking_{split_name}"] = 0.
            dfSplit[f"relevance_{split_name}"] = 0
            for split in dfSplit[split_name].unique():
                dfSplit.loc[dfSplit[split_name] == split, f"ranking_{split_name}"] = withinGroupRankTarget(
                    dfSplit.loc[dfSplit[split_name] == split][target_key],
                    dfSplit.loc[dfSplit[split_name] == split][group_key],
                )
                dfSplit.loc[dfSplit[split_name] == split, f"ranking_{split_name}"] = withinGroupTopRelevance(
                    dfSplit.loc[dfSplit[split_name] == split][f"ranking_{split_name}"],
                    dfSplit.loc[dfSplit[split_name] == split][group_key],
                    n=3,
                )

        # Generalisation type tested
        dfSplit[gen_key] = [
            "0" if isTrain else "W" if shape in seen_groups else "Z"
            for shape, isTrain in
            zip(dfSplit.shape_, dfSplit[f"train_{split_name}"])
        ]

    return dfSplit


def compute_pairs(codesDf: pd.DataFrame, oldPairsDf: pd.DataFrame, builtCodes: list[BuiltBbCode]) -> pd.DataFrame:
    # Just updating the ids, really
    newPairsDf = oldPairsDf.copy()

    codesDf["oldId"] = codesDf["id"]
    codesDf["codeId"] = [code.codeId for code in builtCodes]
    codesDf = codesDf.set_index("oldId")
    print(codesDf.keys(), codesDf[:3])

    for side in ["left", "right"]:
        subDf = codesDf.loc[oldPairsDf[side]].reset_index()
        newPairsDf[f"{side}_codeId"] = subDf["codeId"]
        for key in ["k", "distance", "group", "groupIndex"]:
            newPairsDf[f"{side}_{key}"] = subDf[key]

    newPairsDf["target"] = oldPairsDf["distinct"]
    for key in ["k", "distance", "group", "groupIndex", "codeId"]:
        newPairsDf[key] = np.where(
            newPairsDf[f"left_{key}"] == newPairsDf[f"right_{key}"],
            newPairsDf[f"left_{key}"],
            False
        )
        print(key, "failed to matched within pair:", sum(newPairsDf[key] == False), "/", len(newPairsDf))
    return newPairsDf


def build_task1_dataset(root: Path, datasetName: str):
    taskNo = 1
    saveDir = root / "NEW" / f"task{taskNo}"
    saveDir.mkdir(parents=True, exist_ok=True)

    data = load_data(root, datasetName)
    builtCodes = [buildBbCode(BbCodeSpec.fromDict(code)) for code in data["codes"]]
    oldPairsDf = pd.DataFrame(json.loads((root / f"task{taskNo}" / "dataset.json").read_text())["pairs"])
    pairDf = compute_pairs(data["df"], oldPairsDf, builtCodes)

    exportCols = [
        (f"{side}_{key}" if side != "" else key)
        for side in ["left", "right", ""]
        for key in ["k", "distance", "group", "groupIndex", "target", "codeId"]
    ]
    np.savez_compressed(
        saveDir / "splits.npz",
        **{
            c: np.stack(pairDf[c].values)
            for c in exportCols
            if c in pairDf
        },
        allow_pickle=True,
    )

    manifest = {
        "schemaVersion": 3,
        "task": taskNo,
        "codes": str(Path("codes") / datasetName / "codes.json"),
        "data": str(Path("codes") / datasetName / data["manifest"]["splitFeatures"]),
        "splits": "splits.npz",
        "split_types": list(ALL_SPLITS.keys()),
        "dpbrFeatures": {
            split: str(Path("codes") / datasetName / data["dpbr"][target])
            for split, (_, _, target) in ALL_SPLITS.items()
        }
    }

    (saveDir / "dataset.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )



def build_task_dataset(root: Path, taskNo: int, datasetName: str):
    saveDir = root / "NEW" / f"task{taskNo}"
    saveDir.mkdir(parents=True, exist_ok=True)

    data = load_data(root, datasetName)
    splitDf = compute_splits(data["df"], taskNo)

    exportCols = [
        col for col in splitDf.columns
        if np.any([
            prefix in col
            for prefix in ["train_", "gen_", "target_", "ranking_", "relevance_"]
        ]) or col in (list(ALL_SPLITS.keys()) + ["id", "group", "groupIndex"])
    ]
    print(exportCols)
    np.savez_compressed(
        saveDir / "splits.npz",
        **{
            c: np.stack(splitDf[c].values)
            for c in exportCols
        },
        allow_pickle=True,
    )

    manifest = {
        "schemaVersion": 3,
        "task": taskNo,
        "codes": str(Path("codes") / datasetName / "codes.json"),
        "data": str(Path("codes") / datasetName / data["manifest"]["splitFeatures"]),
        "splits": "splits.npz",
        "split_types": list(ALL_SPLITS.keys()),
        "dpbrFeatures": {
            split: str(Path("codes") / datasetName / data["dpbr"][target])
            for split, (_, _, target) in ALL_SPLITS.items()
        }
    }

    (saveDir / "dataset.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("../datasets").resolve())
    arguments = parser.parse_args()

    root = Path(arguments.output)

    build_task1_dataset(root, "adversarial")
    # build_task_dataset(root, 2, "sampled")
    # build_task_dataset(root, 3, "sampled")


"""
python scripts/resplitDataset.py --output datasets
"""