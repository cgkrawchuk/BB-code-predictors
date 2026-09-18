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


# Should match trainModel.py
TASK2_FOLDS = {
    # name: (train, validation, test)
    "B": (("a",), "b", ("e", "f")),
    "C": (("a", "b"), "c", ("e", "f")),
    "D": (("a", "b", "c"), "d", ("e", "f")),
}

EXACT_FEATURE_NAMES = ["scalar", "tanner", "power"]
XSUMMARY_FEATURE_NAMES = ["XTokenDist", "XTokenCov"]
DPBR_FEATURE_NAMES = ["powerA", "powerB", "minAB", "maxAB", "Hx", "Hz"]
AGG_CLASH_FEATURE_NAMES = ["combined", "exact", "Xsummary", "exactXsummary", "dpbr"]
CLASH_FEATURE_NAMES = [
    "scalar", "tanner", "power", # Exact
    "XTokenDist", "XTokenCov", # Cross Summary
    "powerA", "powerB", "minAB", "maxAB", "Hx", "Hz", # dpbr
    "pw2", "expansion18"
]
CACLUCALTE_FEATURES = [
    "scalar", "tanner", "power", "exact", # Exact
    "XTokenDist", "XTokenCov", "crossSummary", # Cross Summary
    "dpbr", "pw2", "expansion18", "chain"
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
        featuresDf = pd.DataFrame({k: featuresDf[k].tolist() for k in featuresDf.keys()})
        featuresDf.codeId = [
            str(i) for i in featuresDf.codeId
        ]
        return featuresDf

    print ("Extracting split features...")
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
        **{c: np.stack(split_features_df[c].values) for c in split_features_df.columns},
        allow_pickle=True,
    )
    print("saved features", loadpath)
    return split_features_df


def vis_codes(codes: list[dict], savepath: Path) -> None:
    code_df = pd.DataFrame(codes)
    code_df['ell'] = [s[0] for s in code_df['shape']]
    code_df['m'] = [s[1] for s in code_df['shape']]
    code_df['n'] = code_df.ell * code_df.m * 2
    ax = code_df.plot.scatter(x='ell', y='m', c='n', cmap='viridis', title="Code shape distribution")
    ax.grid(True)
    export_fig(ax.get_figure(), savepath)


def get_clashes_df(allFeaturesDf: pd.DataFrame, featureNames: list[str], desc:str, path: Path) -> pd.DataFrame:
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
                **{ f"{k}_diff": abs(left[k] - right[k]) if k in allFeaturesDf else None  for k in LER_keys},
                **{
                    k:np.allclose(left[k], right[k], atol=1e-10)
                    for k in featureNames
                }
            }
            for i, left in allFeaturesDf.iterrows()
            for j, right in allFeaturesDf.iloc[i + 1:].iterrows()
        ]
        clashesDf = pd.DataFrame(clashes)

        clashesDf["combined"] = np.all([clashesDf[k] for k in featureNames], axis=0)
        # Aggregate metrics
        clashesDf["exact"] = np.all([clashesDf[k] for k in EXACT_FEATURE_NAMES], axis=0)
        clashesDf["Xsummary"] = np.all([clashesDf[k] for k in XSUMMARY_FEATURE_NAMES], axis=0)
        clashesDf["exactXsummary"] = np.all([clashesDf[k] for k in XSUMMARY_FEATURE_NAMES + EXACT_FEATURE_NAMES], axis=0)
        clashesDf["dpbr"] = np.all([clashesDf[k] for k in DPBR_FEATURE_NAMES], axis=0)

        clashesDf["clash_weight"] = np.sum([clashesDf[k] for k in featureNames], axis=0)
        clashesDf.to_csv(path, index=False)
        print("saved clashes", path)

    print(f"\nClashes summary ({desc})")
    print("Proportion")
    print(clashesDf.loc[:, CLASH_FEATURE_NAMES + AGG_CLASH_FEATURE_NAMES].mean())
    print("Count")
    print(clashesDf.loc[:, CLASH_FEATURE_NAMES + AGG_CLASH_FEATURE_NAMES].sum())

    return clashesDf


def addDetailToFp(filepath, detail):
    return filepath.parent / (filepath.name.split('.')[0] + detail + filepath.suffix)


def plot_group_hist(df:pd.DataFrame, title: str, filepath: Path, grouped_by: list[str] | None = None) -> None:
    LER_keys = [k for k in df.keys() if 'LER' in k]
    if len(LER_keys)  == 0:
        print("No LER in df for", title)
        return

    for k in LER_keys:
        if grouped_by is not None:
            ax = df.boxplot(by=grouped_by, column=k, figsize=(10, 5), rot=90)
            ax.semilogy()
            ax.set_title(title)
        else:
            # Get logspace bins
            bins = np.logspace(-4, 0, 100)
            ax = df.plot.hist(y=k, bins=[0,] + bins, title=title, logx=True, figsize=(10, 5), rot=90, label="Logical error")
            ax.axvline(float(k.split('LER@')[-1]), label="Physical error", linestyle="--")
            ax.set_xlabel("Error rate")
            ax.legend()
        fig = ax.get_figure(root=True)
        export_fig(fig, addDetailToFp(filepath, f"_{k}"))

    # Plot the LER correlations for different PER values
    ax = df.plot.scatter(x=LER_keys[-1], y=LER_keys[0], title=title, logx=True, logy=True, figsize=(10, 5), rot=90)
    export_fig(ax.get_figure(root=True), addDetailToFp(filepath, f"_LER-correlations"))


def vis_clashes(clashesDf: pd.DataFrame, featuresDf: pd.DataFrame, featureNames: list[str], title: str, filepath: Path) -> None:
    LER_keys = [k.strip('_diff') for k in clashesDf.keys() if ('LER' in k)]
    for k in LER_keys:
        fig, ax = plt.subplots(1,1, figsize=(10, 5))
        sorted_weights = sorted([w for w in clashesDf.clash_weight.unique() if w is not None])
        ax.violinplot([
            clashesDf[clashesDf.clash_weight == w][f"{k}_diff"]
            for w in sorted_weights
        ], positions=sorted_weights, showmeans=True)
        ax.set_title(title)
        ax.grid(True)
        ax.set_ylabel(f"{k} diff")
        ax.set_xlabel("Clash weight")
        export_fig(fig, addDetailToFp(filepath, f"_{k}"))

        # Vis what the LER is for clashing points
        n_clashes = []
        mean_weight = []
        for codeId in featuresDf["codeId"]:
            subDf = clashesDf[(clashesDf.left == codeId) | (clashesDf.right == codeId)]
            n_clashes.append(sum(subDf.clash_weight > 0))
            mean_weight.append(subDf.clash_weight.mean())

        featuresDf["n_clashes"] = n_clashes
        featuresDf["mean_clash_weight"] = mean_weight

        ax = featuresDf.plot.scatter(x=k, y="n_clashes", c="mean_clash_weight", logx=True, title=title)
        ax.set_ylabel("Number of clashes")
        export_fig(ax.get_figure(), addDetailToFp(filepath, f'_ler-counts_{k}'))

    clashSummary = clashesDf.loc[:, CLASH_FEATURE_NAMES + AGG_CLASH_FEATURE_NAMES].sum()
    ax1 = clashSummary.plot.bar(rot=90, logy=True)
    ax1.grid(True)
    export_fig(ax1.get_figure(root=True), addDetailToFp(filepath, '_counts'))


def plot_split(df, split_key, strata_key, group_key, ax):
    """Create a sample plot for indices of a cross-validation object."""
    cmap_data = plt.cm.Paired
    cmap_cv = plt.cm.coolwarm
    lw = 30

    df = df.sort_values(by=[split_key, group_key, strata_key], axis=0).reset_index()

    # Visualize the results
    ax.scatter(
        df.index,
        [0.5] * len(df),
        c=[(ord(s) - 97) for s in df[split_key]],
        marker="_",
        lw=lw,
        cmap=cmap_cv,
        vmin=-0,
        vmax=4,
    )

    # Plot the data classes and groups at the end
    ax.scatter(
        df.index, [1.5] * len(df), c=[float(s) for s in df[strata_key]], marker="_", cmap=cmap_data, lw=lw
    )

    ax.scatter(
        df.index, [2.5] * len(df), c=df[group_key], marker="_", cmap=cmap_data, lw=lw
    )

    # Formatting
    yticklabels = [f"split: {split_key}", f"strata: {strata_key}", f"group: {group_key}"]
    ax.set(
        yticks=np.arange(3) + 0.5,
        yticklabels=yticklabels,
        xlabel="Sample index",
        ylabel="CV iteration",
        ylim=[3.2, -0.2],
        # xlim=[0, 100],
    )
    ax.set_title("Dataset splits", fontsize=15)
    return ax


def summary_eval_stats(predDf: pd.DataFrame, modelNames: list[str], title: str, filepath: Path, grouping_keys: list[str] = ["fold", "split", "model"]) -> None:
    if len(predDf) == 0:
        print("No df for", title)
        return

    results = []
    SEGMENT_NAMES = ["train", "valid", "test_e", "test_f"]

    # TODO fold e and f need different types of eval
    for fold in predDf.foldName.unique():
        for split in predDf.splitName.unique():
            # Train/val/test splits
            df = predDf[(predDf.splitName == split) & (predDf.foldName == fold)]

            trainSplits, validSplit, testSplits = TASK2_FOLDS[fold]
            train = np.isin(df.split, trainSplits)
            valid = df.split == validSplit
            test_e = df.split == "e"
            # For the f test split, also append the other seen pool members.
            f_groups = set(df[df.split == 'f'].group.unique())
            test_f = np.isin(df.split, trainSplits + ("f", ))

            for model in modelNames:
                if model not in df:
                    continue
                entry = {
                    "model": model,
                    "split": split,
                    "fold": fold,
                }
                for segment, indices in zip(SEGMENT_NAMES, [train, valid, test_e, test_f]):
                    print(segment, indices, df[indices])
                    extras = {
                        **bestSelectionMetrics(
                            df[indices]["target"],
                            df[indices][model],
                            df[indices]["group"],
                        ),
                        "meanWithinGroupSpearman": meanWithinGroupSpearman(
                            df[indices]["target"],
                            df[indices][model],
                            df[indices]["group"],
                        ),
                    }
                    extras["bestHitsPercent"] = extras["bestHits"] / extras["groups"] if extras["groups"] != 0 else 0
                    entry.update({f"{k}_{segment}": v for k, v in extras.items()})
                results.append(entry)

    resultsDf = pd.DataFrame(results).drop(columns=[f"{k}_{s}" for s in SEGMENT_NAMES for k in ["fullRegret", "fullSureness", "fullCorrectHit"]])
    resultsDf = resultsDf.set_index(["fold", "split", "model"])

    group_order = predDf["group"].tolist()

    fullResultsDf = pd.DataFrame([
        {
            "groupIndex": i,
            "group": group_order[i],
            "model": result["model"],
            "split": result["split"],
            "fold": result["fold"],
            "segment": segment,
            "regret": regret,
            "sureness": sureness,
            "correct": hit,
        }
        for result in results
        for segment in SEGMENT_NAMES
        for i, (regret, sureness, hit) in enumerate(zip(
            result[f"fullRegret_{segment}"],
            result[f"fullSureness_{segment}"],
            result[f"fullCorrectHit_{segment}"],
        ))
    ])

    # Restrict display folds
    restrictFold = 'D'
    fig, ((ax0, ax1), (ax2, ax3)) = plt.subplots(2, 2, figsize=(15, 10))
    fullResultsDf[(fullResultsDf.segment == "test_e") & (fullResultsDf.fold == restrictFold)].boxplot(by=grouping_keys, column="regret", rot=0, ax=ax0, vert=False)
    ax0.set_title("Regret")
    fullResultsDf[(fullResultsDf.segment == "test_e") & (fullResultsDf.fold == restrictFold) & (fullResultsDf.correct)].boxplot(by=grouping_keys, column="sureness", rot=0, ax=ax1, vert=False)
    ax1.set_title("Sureness when correct")

    ax = resultsDf.loc[(restrictFold, ), [
        f"{k}_{segment}"
        for segment in SEGMENT_NAMES
        for k in ["bestHitsPercent"]
    ]].plot.barh(ax=ax2, title=f"Best hits (fold {restrictFold})")
    ax.grid(True)

    ax = resultsDf.loc[(restrictFold, ), [
        f"{k}_{segment}"
        for segment in SEGMENT_NAMES
        for k in ["meanWithinGroupSpearman"]
    ]].plot.barh(ax=ax3, title=f"Within group correlation (fold {restrictFold})")
    ax.grid(True)

    # todo: R^2?

    fig.suptitle(title)
    export_fig(fig, filepath)

    print(resultsDf)
    resultsDf.to_csv(filepath.with_suffix(".csv"))

    return resultsDf


def extract_code_data(root: Path, task: str) -> dict[str, pd.DataFrame]:
    basePath = root / "codes" / task

    manifest = json.loads((basePath / "codes.json").read_text())
    codes = manifest["codes"]

    splitFeaturesPath = basePath / manifest["splitFeatures"]
    featuresDf = compute_split_features(codes, loadpath=splitFeaturesPath)

    for lerPath in manifest["LER"]:
        ler_data = json.loads((basePath / lerPath).read_text())
        per = ler_data["config"]["physicalErrorRate"]
        featuresDf[f"LER@{per}"] = [r['ler'] for r in ler_data["result"]]

    clashesDf = get_clashes_df(
        featuresDf, CLASH_FEATURE_NAMES,
        f"{task} codes",
        path=basePath / "clashes.csv",
    )

    return {
        "task": task,
        "manifest": manifest,
        "codes": codes,
        "clashesDf": clashesDf,
        "featuresDf": featuresDf,
    }


def extract_predictions(root: Path, modelPath: Path, task: int):
    taskDirectory = root / f"NEW/task{task}"
    manifest = json.load(open(taskDirectory / "dataset.json"))
    codes = json.load(open(root / manifest["codes"]))["codes"]
    splits = np.load(taskDirectory / manifest["splits"], allow_pickle=True)
    splitDf = pd.DataFrame({k: splits[k] for k in splits.keys()})

    print(splitDf)

    dfs = []
    for foldPath in (modelPath / f"task{task}").iterdir():
        if not foldPath.is_dir():
            continue

        foldName = foldPath.name.split("fold")[-1]
        for splitPath in foldPath.iterdir():
            if not splitPath.is_dir():
                continue

            splitName = splitPath.name.split("split")[-1]
            modelCard = json.loads((splitPath / "MODEL_CARD.json").read_text())
            predictions = np.load(splitPath / "predictions.npz", allow_pickle=False)
            if (splitPath / "predictions_chain.npz").exists():
                predictions_chain = np.load(splitPath / "predictions_chain.npz", allow_pickle=False)
            else:
                predictions_chain = {}

            df = pd.DataFrame({
                **{k: predictions[k] for k in predictions.keys()},
                **{k: predictions_chain[k] for k in predictions_chain.keys()},
            })
            df["splitName"] = splitName
            df["foldName"] = foldName

            # Correlate with splits
            df["codeId"] = splits["id"]
            df["group"] = [
                f"{code['shape'][0]}x{code['shape'][1]}"
                for code in codes
            ]
            df["split"] = splitDf[splitName]
            df["target"] = splitDf[f"target_{splitName}"]
            dfs.append(df)

    predDf = pd.concat(dfs)
    return {
        "task": task,
        "manifest": manifest,
        "predDf": predDf,
        "splitDf": splitDf,
    }


def extract_task_data(root: Path, outDir: Path, taskNo: int) -> dict[str, pd.DataFrame]:
    manifest = loadFinalManifest(root, f"task{taskNo}")
    if isinstance(manifest["codes"], str):
        # assume filepath and load as json
        code_data = json.loads((Path(root) / f"task{taskNo}" / manifest["codes"]).read_text())
        codes = code_data["codes"]
    else:
        codes = manifest["codes"]

    splitFeaturesPath = root / f"task{taskNo}" / "splitFeatures.npz"
    featuresDf = compute_split_features(codes, loadpath=splitFeaturesPath)

    for lerPath in manifest["LER"]:
        ler_data = json.loads((Path(root) / f"task{taskNo}" / lerPath).read_text())
        per = ler_data["config"]["physicalErrorRate"]
        featuresDf[f"LER@{per}"] = [r['ler'] for r in ler_data["result"]]

    clashesDf = get_clashes_df(featuresDf, CLASH_FEATURE_NAMES, f"Task {taskNo}", path=outDir / f"task{taskNo}_clashes.csv")

    return {
        "task": taskNo,
        "manifest": manifest,
        "codes": codes,
        "clashesDf": clashesDf,
        "featuresDf": featuresDf,
    }


def plot_basic_info(outDir: Path, task: int, clashesDf: pd.DataFrame, featuresDf: pd.DataFrame, **kwargs):
    plot_group_hist(
        featuresDf, f"Task {task} LER histogram",
        filepath=outDir / f"task-{task}_ler_hist.png"
    )

    vis_clashes(
        clashesDf, featuresDf, CLASH_FEATURE_NAMES, f"Task {task} clashes",
        filepath=outDir / f"task-{task}_clashes.png",
    )


def plotting(root: Path, modelPath: Path, outDir: Path):
    # for task in ["adversarial", "sampled"]:
    #     print(f"\n\n-------- Task {task} --------")
    #     baseData = extract_code_data(root, task)
    #
    #     # Code and LER distributions
    #     plot_basic_info(outDir, **baseData)

    # Acc
    for task in [2, 3]:
        model_names = {
            2: [
                "exactXgboost", "pw2Xgboost",
                "chainMLP", "chainGp", "legacyChainGp",
                "dpbr0", "dpbr64"
            ],
            3: ["sdmix4", "chainGpProbabilityBest"],
        }

        predData = extract_predictions(root, modelPath, task)
        summary_eval_stats(
            predData["predDf"],
            model_names[task],
            f"Task {task} combined scores",
            # grouping_keys=["group"],
            filepath=outDir / f"task{task}_scores.png",
        )

    # for task in [1,2,3]:
    #     print(f"\n\n-------- Task {task} --------")
    #     baseData = extract_task_data(root, outDir, task)
    #
    #     # Code and LER distributions
    #     plot_basic_info(outDir, **baseData)
    #
    #     # Task-specific results
    #     if task == 2:
    #         manifest2 = baseData["manifest"]
    #
    #         data2 = np.load(root / "task2" / manifest2["data"])
    #         pred2 = np.load(root / "task2" / manifest2["predictions"])
    #
    #         data2_df = pd.DataFrame({
    #             "codeId": [str(i) for i in data2["ids"]],
    #             "n": data2["n"],
    #             "k": data2["k"],
    #             "LER": data2["target"],
    #             "split": data2["split"],
    #         })
    #         modelNames2 = ['exactXgboost', 'chainGp', 'chainGpLogStd', 'dpbr64', 'pw2Xgboost', 'rawMaximumFractional']
    #         pred2_df = pd.DataFrame({k: pred2[k] for k in pred2.keys()})
    #         pred2_df["codeId"] = pred2_df.ids
    #         # append LER and split info
    #         data2_df_ = data2_df.set_index("codeId")
    #         pred2_df["LER"] = [
    #             data2_df_.loc[codeId].LER
    #             for codeId in pred2_df.codeId
    #         ]
    #         pred2_df["split"] = [
    #             data2_df_.loc[codeId].split
    #             for codeId in pred2_df["codeId"]
    #         ]
    #
    #         plot_group_hist(
    #             data2_df, "Task2 LER histogram by training split", grouped_by=["split"],
    #             filepath=outDir / "task2split_ler_hist.png"
    #         )
    #         summary_eval_stats(
    #             pred2_df, modelNames2, "Task 2 combined scores",
    #             grouping_keys=["group"],
    #             filepath=outDir / "task2_scores.png",
    #         )
    #
    #     if task == 3:
    #         manifest3 = baseData["manifest"]
    #         codeManifest3 = json.loads((Path(root) / "task3" / "codes.json").read_text())
    #         codes3 = codeManifest3["codes"]
    #         pools3 = pd.DataFrame(codeManifest3["pools"])
    #         pools3Dict = {
    #             str(codeId): pool["pool_id"]
    #             for pool in codeManifest3["pools"]
    #             for codeId in pool["code_ids"]
    #         }
    #
    #         # TODO: ids don't match?
    #         # features3_df['pool'] = [
    #         #     pools3Dict[codeId] if codeId in pools3Dict else 'undefined'
    #         #     for codeId in features3_df["codeId"]
    #         # ]
    #
    #         modelNames3 = ["exactXgboost", "chainGpProbabilityBest", "dpbr64TopOne", "sdmix4"]
    #
    #         pred3 = np.load(root / "task3" / manifest3["predictions"])
    #         replayData3 = np.load(root / "task3" / manifest3["predictions"])
    #         replay3_df = pd.DataFrame({k: replayData3[k] for k in replayData3.keys()})
    #         prospPools3 = np.load(root / "task3" / manifest3["prospectivePools"])
    #         pred3_df = pd.DataFrame({k: pred3[k] for k in pred3})
    #         pred3_df["LER"] = pred3_df["target"]  # alias
    #
    #         summary_eval_stats(
    #             pred3_df, modelNames3, "Task 3 scores",
    #             filepath=outDir / "task3_scores.png",
    #         )
    #
    #         plot_group_hist(
    #             pred3_df, "Task 3 grouped LER distribution",
    #             grouped_by=["groups"],
    #             filepath=outDir / "task3_grouped_ler_hist.png",
    #         )
    #         # plot_group_hist(
    #         #     features3_df, "Task 3 prospective grouped LER distribution",
    #         #     grouped_by=["pool"],
    #         #     filepath=outDir / "task3_prospective_grouped_ler_hist.png",
    #         # )
    #
    #         # # Check for clashes across the entire combined dataset
    #         # features23_df = pd.concat([features3_df, features2_df], axis=0)
    #         # clashes23_df = get_clashes_df(features23_df, CLASH_FEATURE_NAMES, "Task 3 + task 2",  path=outDir / "task23_clashes.csv")
    #         # if len(clashes23_df) != len(clashes3_df):
    #         #     vis_clashes(
    #         #         clashes23_df, features23_df, CLASH_FEATURE_NAMES, "Task 2 + 3 clashes",
    #         #         filepath=outDir / "task23_clashes.png",
    #         #     )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results/finalModels"))
    parser.add_argument("--output", type=Path, default=Path("results/finalModels/figures"))
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    # functions = {1: plotTask1, 2: plotTask2, 3: plotTask3}
    # for task, function in functions.items():
    #     path = arguments.results / f"task{task}.csv"
    #     if not path.exists():
    #         continue
    #     output = arguments.output / f"task{task}.png"
    #     function(readRows(path), output)
    #     print(f"wrote {output}")

    plotting(root=Path("./datasets").resolve(), modelPath=Path('./models/NEW'), outDir=arguments.output)

if __name__ == "__main__":
    main()

# python scripts/plotFinalResults.py