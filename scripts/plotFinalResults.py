#!/usr/bin/env python3
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import sys
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from bbqldpc.features import featureRegistry, decompDpbrFeatures
from bbqldpc.datasets.final import loadFinalManifest
from bbqldpc.evaluation import bestSelectionMetrics, meanWithinGroupSpearman
from bbqldpc import BbCodeSpec, buildBbCode


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

#Sorry I know this plotting is horrendous ... I knew you'd redo it anyways, so minimal effort

def readRows(path: Path) -> list[dict[str, str]]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def ratio(value: str) -> float | None:
    if "/" not in value:
        return None
    numerator, denominator = value.split("/", 1)
    try:
        return float(numerator) / float(denominator)
    except ValueError:
        return None


def plotTask1(rows: list[dict[str, str]], output: Path) -> None:
    available = [(row["model"], ratio(row["distinctSeparated"])) for row in rows]
    available = [(name, value) for name, value in available if value is not None]
    plt.figure(figsize=(9, 4.5))
    plt.bar([name for name, _ in available], [value for _, value in available])
    plt.ylabel("Distinct-pair separation rate")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    plt.close()


def plotTask2(rows: list[dict[str, str]], output: Path) -> None:
    available = [(row["model"], row["meanSpearman"]) for row in rows if row["meanSpearman"] != "n/a"]
    plt.figure(figsize=(9, 4.5))
    plt.bar([name for name, _ in available], [float(value) for _, value in available])
    plt.ylabel("Mean within-group Spearman")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    plt.close()


def plotTask3(rows: list[dict[str, str]], output: Path) -> None:
    available = [(row["model"], ratio(row["replayHits"])) for row in rows]
    available = [(name, value) for name, value in available if value is not None]
    plt.figure(figsize=(9, 4.5))
    plt.bar([name for name, _ in available], [value for _, value in available])
    plt.ylabel("Replay exact-best hit rate")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    plt.close()


CLASH_FEATURE_NAMES = [
    "scalar", "tanner", "power", # Exact
    "XTokenDist", "XTokenCov", # Cross Summary
    "powerA", "powerB", "minAB", "maxAB", "Hx", "Hz", # dpbr
    "pw2", "expansion18"
]
CACLUCALTE_FEATURES = [
    "scalar", "tanner", "power", # Exact
    "XTokenDist", "XTokenCov", # Cross Summary
    "dpbr", "pw2", "expansion18"
]

def export_fig(fig, filepath):
    plt.figure(fig.number)
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()
    print("saved", filepath)

def compute_split_features(codes: list[dict], loadpath: Path) -> pd.DataFrame:
    if loadpath.exists():
        featuresDf = np.load(loadpath, allow_pickle=True)
        featuresDf = pd.DataFrame({k: featuresDf[k] for k in featuresDf.keys()})
        featuresDf.codeId = [
            str(i) for i in featuresDf.codeId
        ]
        return featuresDf

    builtCodes = [buildBbCode(BbCodeSpec.fromDict(code)) for code in codes]

    split_features =  [
        featureRegistry.calculateMany(CACLUCALTE_FEATURES, code)
        for code in builtCodes
    ]
    split_features_df = pd.DataFrame(split_features).drop(columns=["dpbr"])
    split_features_df["codeId"] = [str(code.codeId) for code in builtCodes]
    dpbr_raw = [
        decompDpbrFeatures(entry['dpbr'])
        for entry in split_features
    ]
    dpbr_df = pd.DataFrame(dpbr_raw)
    split_features_df = pd.concat([split_features_df, dpbr_df], axis=1)

    np.savez_compressed(
        loadpath,
        **{c: split_features_df[c].values for c in split_features_df.columns},
        allow_pickle=True,
    )
    return split_features_df


def get_clashes_df(allFeaturesDf: pd.DataFrame, featureNames: list[str], desc:str, path: Path) -> pd.DataFrame:
    if path.exists():
        clashesDf = pd.read_csv(path)
    else:
        clashes = [
            {
                "left": left.codeId,
                "right": right.codeId,
                "LER_diff": abs(left.LER - right.LER) if 'LER' in allFeaturesDf else None,
                **{
                    k:np.allclose(left[k], right[k])
                    for k in featureNames
                }
            }
            for i, left in allFeaturesDf.iterrows()
            for j, right in allFeaturesDf.iloc[i + 1:].iterrows()
        ]
        clashesDf = pd.DataFrame(clashes)

        clashesDf["combined"] = np.all([clashesDf[k] for k in featureNames], axis=0)
        clashesDf["clash_weight"] = np.sum([clashesDf[k] for k in featureNames], axis=0)
        clashesDf.to_csv(path, index=False)

    print(f"\nClashes summary ({desc})")
    print("Proportion")
    print(clashesDf.loc[:, CLASH_FEATURE_NAMES + ["combined"]].mean())
    print("Count")
    print(clashesDf.loc[:, CLASH_FEATURE_NAMES + ["combined"]].sum())

    return clashesDf


def plot_group_hist(df:pd.DataFrame, title: str, filepath: Path, grouped_by: list[str] | None = None) -> None:
    if "LER" not in df.columns:
        print("No LER in df for", title)
        return

    if grouped_by is not None:
        ax = df.boxplot(by=grouped_by, column="LER", figsize=(10, 5), rot=90)
        ax.semilogy()
        ax.set_title(title)
    else:
        ax = df.plot.hist(y="LER", bins=500, title=title, logx=True, figsize=(10, 5), rot=90)
        ax.set_xlabel("LER")
    fig = ax.get_figure(root=True)
    export_fig(fig, filepath)


def vis_clashes(clashesDf: pd.DataFrame, featureNames: list[str], title: str, filepath: Path) -> None:
    LERclashesDf = clashesDf.dropna(axis=0)
    if len(LERclashesDf) > 0:
        fig, ax = plt.subplots(1,1, figsize=(10, 5))
        sorted_weights = sorted([w for w in clashesDf.clash_weight.unique() if w is not None])
        ax.violinplot([
            clashesDf[clashesDf.clash_weight == w].LER_diff
            for w in sorted_weights
        ], positions=sorted_weights, showmeans=True)
        ax.set_title(title)
        ax.grid(True)
        ax.set_ylabel("LER diff")
        ax.set_xlabel("Clash weight")
        export_fig(fig, filepath)

    clashSummary = clashesDf.loc[:, CLASH_FEATURE_NAMES + ["combined"]].sum()
    ax1 = clashSummary.plot.bar(rot=90, logy=True)
    ax1.grid(True)
    export_fig(ax1.get_figure(root=True), filepath.parent / (filepath.name.split('.')[0] + 'pt2' + filepath.suffix))


def summary_eval_stats(df: pd.DataFrame, modelNames: list[str], title: str, filepath: Path, grouping_keys: str = "group") -> None:
    if len(df) == 0:
        print("No df for", title)
        return

    results = []
    for model in modelNames:
        results.append({
            **bestSelectionMetrics(
                df["LER"],
                df[model],
                df["groups"],
            ),
            "model": model,
            "meanWithinGroupSpearman": meanWithinGroupSpearman(
                df["LER"],
                df[model],
                df["groups"],
            ),
        })
    resultsDf = pd.DataFrame(results).drop(columns=["fullRegret", "fullSureness", "fullCorrectHit"])
    resultsDf = resultsDf.set_index(["model"])

    group_order = df["groups"].tolist()

    fullResultsDf = pd.DataFrame([
        {
            "groupIndex": i,
            "group": group_order[i],
            "model": result["model"],
            "regret": regret,
            "sureness": sureness,
            "correct": hit,
        }
        for result in results
        for i, (regret, sureness, hit) in enumerate(zip(
            result["fullRegret"],
            result["fullSureness"],
            result["fullCorrectHit"],
        ))
    ])

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10, 5))
    fullResultsDf.boxplot(by=grouping_keys, column="regret", rot=90, ax=ax0)
    ax0.set_title("Regret")
    fullResultsDf[fullResultsDf.correct].boxplot(by=grouping_keys, column="sureness", rot=90, ax=ax1)
    ax1.set_title("Sureness when correct")

    fig.suptitle(title)
    export_fig(fig, filepath)

    print(resultsDf)
    resultsDf.to_csv(filepath.with_suffix(".csv"))

    return resultsDf


def plotting(root: Path, outDir: Path):
    # manifest1 = loadFinalManifest(root, "task1")
    # codes1 = manifest1["codes"]

    print("\n\n-------- Task 2 --------")
    manifest2 = loadFinalManifest(root, "task2")
    codes2 = manifest2["codes"]
    codes2_df = pd.DataFrame(manifest2["codes"])

    splitFeaturesPath2 = root / "task2" / "splitFeatures.npz"
    features2_df = compute_split_features(codes2, loadpath=splitFeaturesPath2)

    data2 = np.load(root / "task2" / manifest2["data"])
    pred2 = np.load(root / "task2" / manifest2["predictions"])

    data2_df = pd.DataFrame({
        "codeId": [str(i) for i in data2["ids"]],
        "n": data2["n"],
        "k": data2["k"],
        "LER": data2["target"],
        "split": data2["split"],
    })
    modelNames2 = ['exactXgboost', 'chainGp', 'chainGpLogStd', 'dpbr64', 'pw2Xgboost', 'rawMaximumFractional']
    pred2_df = pd.DataFrame({k: pred2[k] for k in pred2.keys()})
    pred2_df["codeId"] = pred2_df.ids
    # append LER and split info
    data2_df_ = data2_df.set_index("codeId")
    pred2_df["LER"] = [
        data2_df_.loc[codeId].LER
        for codeId in pred2_df.codeId
    ]
    pred2_df["split"] = [
        data2_df_.loc[codeId].split
        for codeId in pred2_df["codeId"]
    ]

    plot_group_hist(
        data2_df, "Task2 LER histogram",
        filepath=outDir / "task2_ler_hist.png"
    )
    plot_group_hist(
        data2_df, "Task2 LER histogram by training split", grouped_by=["split"],
        filepath=outDir / "task2split_ler_hist.png"
    )
    features2_df = pd.concat([features2_df, data2_df.LER], axis=1)
    clashes2_df = get_clashes_df(features2_df, CLASH_FEATURE_NAMES, "Task 2", path=outDir / "task2_clashes.csv")
    vis_clashes(
        clashes2_df, CLASH_FEATURE_NAMES, "Task 2 clashes",
        filepath=outDir / "task2_clashes.png",
    )
    summary_eval_stats(
        pred2_df, modelNames2, "Task 2 combined scores",
        grouping_keys=["group"],
        filepath=outDir / "task2_scores.png",
    )

    print("\n\n-------- Task 3 --------")
    manifest3 = loadFinalManifest(root, "task3")
    codeManifest3 = json.loads((Path(root) / "task3" / "codes.json").read_text())
    codes3 = codeManifest3["codes"]
    codes3_df = pd.DataFrame(codes3)
    pools3 = pd.DataFrame(codeManifest3["pools"])
    splitFeaturesPath3 = root / "task3" / "splitFeatures.npz"
    features3_df = compute_split_features(codes3, loadpath=splitFeaturesPath3)
    modelNames3 = ["exactXgboost", "chainGpProbabilityBest", "dpbr64TopOne", "sdmix4"]

    pred3 = np.load(root / "task3" / manifest3["predictions"])
    replayData3 = np.load(root / "task3" / manifest3["predictions"])
    replay3_df = pd.DataFrame({k: replayData3[k] for k in replayData3.keys()})
    prospPools3 = np.load(root / "task3" / manifest3["prospectivePools"])
    pred3_df = pd.DataFrame({k: pred3[k] for k in pred3})
    pred3_df["LER"] = pred3_df["target"]  # alias

    summary_eval_stats(
        pred3_df, modelNames3, "Task 3 scores",
        filepath=outDir / "task3_scores.png",
    )

    plot_group_hist(
        pred3_df, "Task 3 grouped LER distribution",
        grouped_by=["groups"],
        filepath=outDir / "task3_grouped_ler_hist.png",
    )
    # plot_group_hist(
    #     replay3_df, "Task 3 prospective grouped LER distribution",
    #     filepath=outDir / "task3_prospective_grouped_ler_hist.png",
    # )

    clashes3_df = get_clashes_df(features3_df, CLASH_FEATURE_NAMES, "Task 3 prospective", path=outDir / "task3_clashes.csv")
    # No LER data yet, so not all plots will show
    vis_clashes(
        clashes3_df, CLASH_FEATURE_NAMES, "Task 3 (prospective) clashes",
        filepath=outDir / "task3_clashes.png",
    )



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results/finalModels"))
    parser.add_argument("--output", type=Path, default=Path("results/finalModels/figures"))
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    functions = {1: plotTask1, 2: plotTask2, 3: plotTask3}
    for task, function in functions.items():
        path = arguments.results / f"task{task}.csv"
        if not path.exists():
            continue
        output = arguments.output / f"task{task}.png"
        function(readRows(path), output)
        print(f"wrote {output}")

    plotting(root=Path("./datasets").resolve(), outDir=arguments.output)

if __name__ == "__main__":
    main()
