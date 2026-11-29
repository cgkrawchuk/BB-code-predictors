#!/usr/bin/env python3
from __future__ import annotations
import argparse
from collections.abc import Iterable
import csv
from pathlib import Path
import sys
import json
import pandas as pd
from dataclasses import dataclass
from tqdm import tqdm
import numpy as np
from numpy.typing import ArrayLike
import matplotlib.pyplot as plt

from bbqldpc.features import featureRegistry, decompDpbrFeatures
from bbqldpc.datasets.final import loadFinalManifest
from bbqldpc.evaluation import bestSelectionMetrics, meanWithinGroupSpearman
from bbqldpc import BbCodeSpec, buildBbCode, BuiltBbCode
from bbqldpc.discrimination import individualHistogramsMatch
from matplotlib.colors import LinearSegmentedColormap

from task1_core import rooted_isomorphic, rooted_tanner_graph

pd.set_option('display.max_rows', 50)
pd.set_option('display.max_columns', None)


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

COLORS = [
    "#770026","#cd2449", # Red
    "#a0c88a","#6bab73","#4e724c", # Green
    "#888ed1","#6963a4","#433D75", # Purple
    "#F97E7E", # Coral
    # Cycle back to green
    "#a0c88a", "#6bab73", "#4e724c",
]
GREYSCALE = ["#171616", "#4B4C51", "#7f828c", "#ABB1B7", "#d6dfe1"]
BLACK = "#171616"
COLORSM = [
    "#770026","#cd2449","#F97E7E", # Red
    "#a0c88a","#6bab73","#4e724c","#213121", # Green
    "#888ed1","#6963a4","#433D75", # Purple  "#1F1C35"
    # "#F97E7E", # Coral
    # Cycle back to green
    "#a0c88a","#6bab73","#4e724c",#"#213121",
    BLACK,
    "#770026", "#cd2449",  # Red
]

MODEL_COLGROUPS = {
    "sdmix4-": "#a0c88a",
    "sdmix4Dpbr": "#4e724c",
    "Dpbr.prior": "#770026",
    "Dpbr.0": "#a0c88a",
    "Dpbr.16": "#6bab73",
    "Dpbr.64": "#4e724c",
    "Ranker": "#cd2449",
    "Xgboost": "#770026",
    "ourChain": "#888ed1",
    "chain": "#433D75",
    "randGuess": BLACK,
}

redCmap = LinearSegmentedColormap.from_list("redCmap", ["#F97E7E","#cd2449","#770026","#171616"])
catCmap = LinearSegmentedColormap.from_list("catCmap", ["#770026","#F97E7E","#a0c88a","#4e724c","#888ed1","#433D75","#cd2449"])

# Should match trainModel.py
TASK2_FOLDS = {
    # name: (train, validation, test)
    # "B": (("a",), "b", ("e", "f")),
    # "C": (("a", "b"), "c", ("e", "f")),
    "D": (("a", "b", "c"), "d", ("e", "f")),
}

EXACT_FEATURE_NAMES = ["scalar", "tanner", "power"]
XSUMMARY_FEATURE_NAMES = ["XTokenDist", "XTokenCov"]
DPBR_FEATURE_NAMES = ["powerA", "powerB", "minAB", "maxAB", "Hx", "Hz"]
AGG_CLASH_FEATURE_NAMES = ["combined", "exact", "Xsummary", "exactXsummary", "dpbr"]
CLASH_FEATURE_NAMES = [
    "scalar", "tanner", "power", # Exact
    "XTokenDist", "XTokenCov", # Cross Summary
    "GraphOrbitXspectrum",
    "powerA", "powerB", "minAB", "maxAB", "Hx", "Hz", # dpbr
    "pw2", "expansion18", "chain", "kd2/n",
    "wl2", "wl1",
]
PLOT_CLASH_FEATURE_NAMES = [
    "wl1", "wl2",
    "exact", "pw2", "Xsummary", 
    "chain", 
    "expansion18", 
    "dpbr", 
    "kd2/n",
]
CACLUCALTE_FEATURES = [
    "scalar", "tanner", "power", "exact", # Exact
    "GraphOrbitXspectrum", 
    "XTokenDist", "XTokenCov", "crossSummary", # Cross Summary
    "dpbr", "pw2", "expansion18", "chain",
    "wl1", "wl2",
    # "distanceBound",
]
PLOT_LER_MODELS = [
    "chainGp",
    # "chainMLP",
    "ourChainGp",
    "randGuess",
    "exact+pw2Xgboost",
    "exact+pw2Dpbr.prior",
    "exact+pw2Dpbr.0",
    "exact+pw2Dpbr.16",
    "exact+pw2Dpbr.64",
]
RESTRICT_PRINT_MODELS_2 = [
    "chainGp", "chainMLP",
    "ourChainGp",
    # "ourChainGpPCA",
    "randGuess",
] + [
    f"{feature}Xgboost"
    for feature in [
        # "exact", "pw2", "crossSummary",
        "exact+pw2",
        # "pca",
        # "exact+18"
    ]
] + [
#     f"{feature}Dpbr.0" for feature in ["exact", "pw2", "crossSummary", "exact+pw2"]
# ] + [
    f"exact+pw2Dpbr.{count}" for count in ["prior", 0, 16, 64]
]
RESTRICT_PRINT_MODELS_3 = [
    "randGuess",
] + [
    f"{feature}Xgboost{r}"
    for feature in [
        # "exact", "pw2", "crossSummary",
        "exact+pw2"
    ]
    for r in ["Ranker", ""]
] + [
    "ourChainGpProbabilityBest",
    # "ourChainGpProbabilityBestPCA",
] + [
    f"sdmix4-{feature}-{expansion}" for feature, expansion in [
        ("exact", "exact+18"),
        # ("exact", "pw2"),
        # ("exact+pw2", "crossSummary"),
    ]
] + [
    f"sdmix4Dpbr-{feature}.{counts}" for feature in [
        # "exact", "pw2", "crossSummary",
        "exact+pw2"
    ] for counts in ["prior", 0]#, 16, 64]
]

REMAP_TASK = {
    "task1": "structural discrimination",
    1: "structural discrimination",
    "task2": "ranking",
    2: "ranking",
    "task3": "selection",
    3: "selection",

    "adversarial": "Structural discrimination",
    "sampled": "Sampled",
}
REMAP_MODEL_NAMES = {
    **{
        m: m
        for m in set(RESTRICT_PRINT_MODELS_2 + RESTRICT_PRINT_MODELS_3 + PLOT_LER_MODELS)
    }, 
    **{
        "randGuess": "Baseline",

        "ourChainGpProbabilityBest": "Chain GP",
        "ourChainGp": "Chain GP",
        "chainGp": "Chain GP*",
        "chainMLP": "Chain MLP*",

        "exact+pw2Xgboost": "ExactPW2 XGBoost",
        "exact+pw2XgboostRanker": "ExactPW2 XGBoostRanker",

        "sdmix4-exact-exact+18": "Exact, Exact18 SDMix4",
        "sdmix4-exact-exact+pw2": "Exact, ExactPW2 SDMix4",
        "sdmix4-exact-pw2": "Exact, PW2 SDMix4",
        "sdmix4Dpbr-exact.0": "ExactPW2 SDMix4 DPBR-0",
        "sdmix4Dpbr-exact.16": "ExactPW2 SDMix4 DPBR-16",
        "sdmix4Dpbr-exact.64": "ExactPW2 SDMix4 DPBR-64",
        "sdmix4Dpbr-exact.prior": "ExactPW2 SDMix4 DPBR-prior",

        "exact+pw2Dpbr.0": "ExactPW2 DPBR-0",
        "exact+pw2Dpbr.16": "ExactPW2 DPBR-16",
        "exact+pw2Dpbr.64": "ExactPW2 DPBR-64",
        "exact+pw2Dpbr.prior": "ExactPW2 DPBR-prior",
    }
}

SEGMENT_NAMES = ["train", "valid", "test_e", "test_f"]


def export_fig(fig, filepath):
    filepath.parent.mkdir(exist_ok=True)

    plt.figure(fig.number)
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()
    print("saved", filepath)


FEATURE_PAD_VALUE = 999

def paddedStack(arrays: Iterable[ArrayLike]) -> np.ndarray:
    if len(arrays) == 0:
        return np.array([])

    maxLen = max(len(a) if a is not None else 0 for a in arrays)
    return np.stack([
        np.concatenate([a, np.full(maxLen - len(a), FEATURE_PAD_VALUE)]) if maxLen - len(a) > 0 else a
        for a in arrays
    ])


def compute_split_features(codes: list[dict] | list[BuiltBbCode], loadpath: Path, ignore_goxs: bool=True) -> pd.DataFrame:
    def _load_features_df():
        fDf = np.load(loadpath, allow_pickle=True)
    
        # Recompute
        fDf = pd.DataFrame({
            k: fDf[k].tolist() for k in fDf.keys()
            # if k not in ["GraphOrbitXspectrum"]  # recompute
        })
        fDf.codeId = [
            str(i) for i in fDf.codeId
        ]
        return fDf

    if loadpath.exists():
        featuresDf = _load_features_df()
        missing = [
            f for f in CACLUCALTE_FEATURES 
            if f not in featuresDf and 
            (not f == "dpbr") and
            (not (ignore_goxs and f == "GraphOrbitXspectrum"))
        ]

    else:
        missing = CACLUCALTE_FEATURES
        if ignore_goxs:
            missing = [f for f in CACLUCALTE_FEATURES if f != "GraphOrbitXspectrum"]
        featuresDf = None

    if len(missing) == 0:
        return featuresDf

    print ("Extracting split features:", missing)
    if isinstance(codes[0], BuiltBbCode):
        builtCodes = codes
    else:
        builtCodes = [buildBbCode(BbCodeSpec.fromDict(code)) for code in codes]

    split_features =  [
        featureRegistry.calculateMany(missing, code)
        for code in tqdm(builtCodes)
    ]
    split_features_df = pd.DataFrame(split_features).drop(columns=["dpbr"], errors="ignore")
    split_features_df["codeId"] = [str(code.codeId) for code in builtCodes]

    if "dpbr" in missing:
        dpbr_raw = [
            decompDpbrFeatures(entry['dpbr'])
            for entry in split_features
        ]
        dpbr_df = pd.DataFrame(dpbr_raw)
        missing_dpbr = [k for k in dpbr_df if k not in split_features_df]
        if len(missing_dpbr) > 0:
            split_features_df = pd.concat([split_features_df, dpbr_df.loc[:, missing_dpbr]], axis=1)
        missing.pop(missing.index("dpbr"))

    if featuresDf is not None:
        split_features_df = pd.concat([featuresDf, split_features_df.loc[:, missing]], axis=1)

    print("split features", split_features_df.keys())
    print(split_features_df[:3])
    np.savez_compressed(
        loadpath,
        **{c: paddedStack(split_features_df[c].values) for c in split_features_df.columns},
        allow_pickle=True,
    )
    print("saved features", loadpath)

    # Reload for sanity
    return _load_features_df()


def vis_codes(codes: list[dict], title, savepath: Path) -> None:
    code_df = pd.DataFrame(codes)
    code_df['ell'] = [s[0] for s in code_df['shape']]
    code_df['m'] = [s[1] for s in code_df['shape']]
    code_df['n'] = code_df.ell * code_df.m * 2
    ax = code_df.plot.scatter(x='ell', y='m', c='n', cmap=redCmap, title="Code shape distribution")
    ax.grid(True)
    ax.set_title(title)
    export_fig(ax.get_figure(), savepath)

    if "k" in code_df:
        ax = code_df.plot.hist(y="k", bins=np.arange(26), color=COLORS[0], title=title + "\nLogical qubits", grid=True)
        ax.set_xlabel("Logical qubits")
        ax.set_ylabel("Count")
        export_fig(ax.get_figure(), addDetailToFp(savepath, "_kdist"))


@dataclass
class ClashSummary:
    pair_count: int
    counts: pd.Series
    perCodeDf: pd.DataFrame

    @property
    def proportions(self) -> pd.Series:
        return self.counts / self.pair_count if self.pair_count else self.counts * np.nan


def get_clashes_df_batched(allFeaturesDf: pd.DataFrame, featureNames: list[str], desc:str, path: Path) -> tuple[ClashSummary, pd.DataFrame | None]:
    print("Getting batched clashes...")
    LER_keys = [k for k in allFeaturesDf if 'LER' in k]
    summary_keys = featureNames + AGG_CLASH_FEATURE_NAMES

    code_ids = pd.Index(allFeaturesDf.codeId.astype(str), name="codeId")
    # Counts tracks the aggregated rows of the full clashesDf
    counts = pd.Series(0, index=summary_keys, dtype=np.int64)
    pair_count = 0
    # Record the summary stats relative to each code
    n_clashes = np.zeros(len(code_ids), dtype=np.int64)
    weight_sums = np.zeros(len(code_ids))
    diff_sums = np.zeros((len(code_ids), len(LER_keys)))
    diff_counts = np.zeros_like(diff_sums, dtype=np.int64)

    def accumulate(batch: pd.DataFrame) -> None:
        nonlocal pair_count, counts
        pair_count += len(batch)
        counts += batch[summary_keys].sum().astype(np.int64)
        clashing = batch.loc[batch.clash_weight > 0]
        for endpoint in ("left", "right"):
            positions = code_ids.get_indexer(clashing[endpoint].astype(str))
            if np.any(positions < 0):
                raise ValueError("Clash cache contains code IDs absent from featuresDf")
            np.add.at(n_clashes, positions, 1)
            np.add.at(weight_sums, positions, clashing.clash_weight.to_numpy())
            for j, k in enumerate(LER_keys):
                values = clashing[f"{k}_diff"].to_numpy(dtype=float)
                valid = ~pd.isna(values)
                np.add.at(diff_sums[:, j], positions[valid], values[valid])
                np.add.at(diff_counts[:, j], positions[valid], 1)


    if path.exists():
        with pd.read_csv(path, chunksize=max(1, len(code_ids)), dtype={"left": str, "right": str}) as batches:
            for batch in batches:
                accumulate(batch)
        print("loaded clashes", path)
    else:
        print("Computing clashes...")
        columns = ["left", "right"] + [f"{k}_diff" for k in LER_keys] + summary_keys + ["clash_weight"]
        with open(path, "w") as output:
            pd.DataFrame(columns=columns).to_csv(output, index=False) # Headers
            for i in tqdm(range(max(0, len(allFeaturesDf) - 1))):
                left = allFeaturesDf.iloc[i]
                batch = pd.DataFrame([
                    {
                        "left": str(left.codeId),
                        "right": str(right.codeId),
                        **{
                            f"{k}_diff": abs(left[k] - right[k])
                            if k in allFeaturesDf and left[k] is not None and right[k] is not None
                            else None
                            for k in LER_keys
                        },
                        **{
                            k:(
                                # Special treatment for wl histograms
                                individualHistogramsMatch(np.asarray(left[k]), np.asarray(right[k]))
                                if k == "wl2" else
                                int(left[k] == right[k]) # comparing the string hash
                                if k == "wl1" else
                                np.allclose(left[k], right[k], atol=1e-10)
                            )
                            for k in featureNames
                            if k in allFeaturesDf
                        },
                    }
                    for _, right in allFeaturesDf.iloc[i + 1:].iterrows()
                ])
                # Aggregate metrics
                for name, keys in {
                    "combined": featureNames,
                    "exact": EXACT_FEATURE_NAMES,
                    "Xsummary": XSUMMARY_FEATURE_NAMES,
                    "exactXsummary": XSUMMARY_FEATURE_NAMES + EXACT_FEATURE_NAMES,
                    "dpbr": DPBR_FEATURE_NAMES,
                }.items():
                    batch[name] = batch[keys].all(axis=1)
                batch["clash_weight"] = batch[featureNames].sum(axis=1)
                accumulate(batch)
                batch[columns].to_csv(output, index=False, header=False)
        print("saved clashes", path)

    print(f"\nClashes summary ({desc})")
    perCodeDf = pd.DataFrame({
        "n_clashes": n_clashes,
        "clash_weight": weight_sums / np.where(n_clashes > 0, n_clashes, np.nan),
        **{
            f"{k}_diff": diff_sums[:, j] / np.where(diff_counts[:, j] > 0, diff_counts[:, j], np.nan)
            for j, k in enumerate(LER_keys)
        },
    }, index=code_ids)
    clashesSummary = ClashSummary(pair_count, counts, perCodeDf)

    print("Proportion")
    print(clashesSummary.proportions)
    print("Count")
    print(clashesSummary.counts)

    return clashesSummary, None


def get_clashes_df(allFeaturesDf: pd.DataFrame, featureNames: list[str], desc:str, path: Path) -> tuple[ClashSummary, pd.DataFrame | None]:
    if len(allFeaturesDf) > 10000:
        return get_clashes_df_batched(allFeaturesDf, featureNames, desc, path)

    # Can load entire dataset into memory
    if path.exists():
        clashesDf = pd.read_csv(path)
        print("loaded clashes", clashesDf.keys())
    else:
        print("Computing clashes...")
        def compare(left, right, k):
            if k == "wl2":
                return 1 - individualHistogramsMatch(np.asarray(left[k]), np.asarray(right[k]))
            if k == "wl1":
                return 1 - (left[k] == right[k])
            return np.allclose(left[k], right[k], atol=1e-10)

        LER_keys = [k for k in allFeaturesDf.keys() if 'LER' in k]
        clashes = [
            {
                "left": left.codeId,
                "right": right.codeId,
                **{ f"{k}_diff": abs(left[k] - right[k]) if k in allFeaturesDf else None  for k in LER_keys},
                **{
                    # Special treatment for wl histograms
                    # Remember that the target label is 1 when distinct so need to invert here
                    k: compare(left, right, k)
                    for k in featureNames
                    if k in allFeaturesDf
                }
            }
            for i, left in tqdm(allFeaturesDf.iterrows(), desc="Clashes", total=len(allFeaturesDf))
            for j, right in allFeaturesDf.iloc[i + 1:].iterrows()
        ]
        clashesDf = pd.DataFrame(clashes)
        path.parent.mkdir(exist_ok=True)
        clashesDf.to_csv(path, index=False)
        print("saved clashes", path)

    if "combined" not in clashesDf:
        clashesDf["combined"] = np.all([clashesDf[k] for k in featureNames if k in clashesDf], axis=0)
        # Aggregate metrics
        clashesDf["exact"] = np.all([clashesDf[k] for k in EXACT_FEATURE_NAMES], axis=0)
        clashesDf["Xsummary"] = np.all([clashesDf[k] for k in XSUMMARY_FEATURE_NAMES], axis=0)
        clashesDf["exactXsummary"] = np.all([clashesDf[k] for k in XSUMMARY_FEATURE_NAMES + EXACT_FEATURE_NAMES], axis=0)
        clashesDf["dpbr"] = np.all([clashesDf[k] for k in DPBR_FEATURE_NAMES], axis=0)

        clashesDf["clash_weight"] = np.sum([clashesDf[k] for k in featureNames], axis=0)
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


def addDetailToFp(filepath, detail):
    return filepath.parent / (filepath.name.split('.')[0] + detail + filepath.suffix)


def plot_group_hist(df:pd.DataFrame, title: str, filepath: Path, grouped_by: list[str] | None = None) -> None:
    LER_keys = [k for k in df.keys() if 'LER' in k]
    print("LER keys", LER_keys)
    if len(LER_keys)  == 0:
        print("No LER in df for", title)
        return

    for k in LER_keys:
        if np.all(np.isnan(df[k].to_numpy(dtype=float))):
            continue
        if grouped_by is not None:
            ax = df.boxplot(by=grouped_by, column=k, figsize=(10, 5), rot=90)
            ax.semilogy()
            ax.set_title(title)
        else:
            # Get logspace bins
            bins = np.logspace(-4, 0, 100)
            ax = df.plot.hist(y=k, bins=[0,] + bins, title=title, logx=True, figsize=(10, 5), rot=90, label="Logical error", color=COLORS[0])
            ax.axvline(float(k.split('LER@')[-1]), c=COLORS[1], label="Physical error", linestyle="--")
            ax.set_xlabel("Error rate")
            ax.legend()

            print(
                title,
                "\n\tProportion with expected error > 1/64", len(df[df[k] > 1/64]) / len(df),
                "\n\tProportion with expected error > 1/16", len(df[df[k] > 1/16]) / len(df),
            )
        fig = ax.get_figure(root=True)
        export_fig(fig, addDetailToFp(filepath, f"_{k}"))

    # Plot the LER correlations for different PER values
    ax = df.plot.scatter(x=LER_keys[-1], y=LER_keys[0], c=COLORS[0], title=title, logx=True, logy=True, figsize=(10, 5), rot=90)
    export_fig(ax.get_figure(root=True), addDetailToFp(filepath, f"_LER-correlations"))



def vis_clashes_equiv(clashesDf: pd.DataFrame, featuresDf: pd.DataFrame, filepath: Path, include_restricted: bool = False, targetKey: str = "target") -> None:
    fig, ax = plt.subplots(1,1, figsize=(10, 4))
    ax1 = ax.twiny()

    featuresDf = featuresDf.reset_index()
    for restrict in [False] + ([True] if include_restricted else []):
        print("featuresDf", featuresDf.keys())
        if restrict:
            if not "codeId" in featuresDf.columns:
                continue
            restrictIds = featuresDf[featuresDf["k"] > 0].codeId
            restrictedDf = clashesDf[np.isin(clashesDf.left, restrictIds) & np.isin(clashesDf.right, restrictIds)].copy()
        else:
            restrictedDf = clashesDf.copy()

        groupedDf = restrictedDf.set_index(["left", "right"]).groupby(targetKey).sum()
        totals_ = restrictedDf.loc[:, [targetKey, "combined"]].groupby(targetKey).count()
        totals = {
            0: totals_.loc[0].combined if 0 in totals_.index else 0,
            1: totals_.loc[1].combined if 1 in totals_.index else 0,
        }

        print("Equivalent clash summary")
        print(groupedDf)
        groupedDf.to_csv(addDetailToFp(filepath, "_grouped" + ("-r" if restrict else "")).with_suffix(".csv"))

        print("total counts", totals, totals[1])
        print("Mean LER Diff for clashing codes")
        LERKeys = [k for k in restrictedDf.keys() if 'LER' in k]
        print("LER KEYS", LERKeys)
        print()
        meanDiffs = {
            feature: [np.mean(restrictedDf[restrictedDf[feature].astype(bool)][k]) for k in LERKeys]
            for feature in ["pw2", "chain", "exact", "Xsummary", "dpbr", "kd2/n", "combined"]
            if feature in restrictedDf
        }
        meanDiffs["total"] = [np.mean(restrictedDf[k]) for k in LERKeys]
        print(pd.DataFrame(meanDiffs, index=LERKeys))
 
        clash_feature_keys = [
            k for k in PLOT_CLASH_FEATURE_NAMES
            if k in groupedDf
        ]

        # make sure the display is aligned properly:
        groupedDf.loc[groupedDf.index[0], clash_feature_keys].plot.barh(
            color=COLORS[2], alpha=0, label="_", align="center", width=1, ax=ax
        )

        if 0 in groupedDf.index:
            ax = groupedDf.loc[0, clash_feature_keys].plot.barh(
                color=COLORS[2 + int(restrict)], title="Number of clashing codes", label="Equivalent" + (" (k > 0)" if restrict else ""),
                align="edge", width=-0.4, ax=ax,
            )

        if 1 in groupedDf.index:
            groupedDf.loc[1, clash_feature_keys].plot.barh(
                color=COLORS[0 + int(restrict)], title="Number of clashing codes", label="Distinct" + (" (k > 0)" if restrict else ""),
                align="edge", width=0.4, ax=ax1,
            )

        if not restrict:
            ax.set_xlim(-0.1, totals[0])
            ax1.set_xlim(-0.1, totals[1])
        else:
            ax.axvline(x=totals[0], color=COLORS[2+ int(restrict)], label="Total equivalent pairs, k > 0")
            ax1.axvline(x=totals[1], color=COLORS[0+ int(restrict)], label="Total distinct pairs, k > 0")

    ax.set_xscale("symlog")
    ax1.set_xscale("symlog")

    ax.set_xlabel("Equivalent")
    ax1.set_xlabel("Distinct")
    ax1.grid(True)
    ax.set_ylabel("Input features")
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    ax1.legend(bbox_to_anchor=(1.05, 0.7), loc="upper left")
    ax.set_ylim(-0.5, len(clash_feature_keys) - 0.5)
    export_fig(ax.get_figure(root=True), addDetailToFp(filepath, '_counts'))


def vis_clashes(clashesSummary: ClashSummary, clashesDf: pd.DataFrame | None, featuresDf: pd.DataFrame, featureNames: list[str], title: str, filepath: Path, restrict: bool=False) -> None:
    LER_keys = [k.strip('_diff') for k in clashesSummary.perCodeDf.keys() if ('LER' in k)]
    perCodeDf = clashesSummary.perCodeDf
    featuresDf = featuresDf.set_index("codeId")
    featuresDf["number of other clashing codes"] = perCodeDf["n_clashes"]
    featuresDf["mean weight of clash"] = perCodeDf["clash_weight"]
    for k in LER_keys:
        if np.all(np.isnan(featuresDf[k].to_numpy(dtype=float))):
            continue

        featuresDf[f"mean {k} diff"] = perCodeDf[f"{k}_diff"]
        print(featuresDf.loc[:, [f"mean {k} diff", k, "number of other clashing codes", "mean weight of clash"]])

        # # LER vs number of clashes
        # ax = featuresDf.plot.scatter(x=k, y="number of other clashing codes", c="mean weight of clash", marker=".", cmap=redCmap, logx=True, title=title)
        # ax.set_ylabel("Number of other clashing codes")
        # ax.grid(True)
        # export_fig(ax.get_figure(), addDetailToFp(filepath, f'_ler-counts_{k}'))

        # # LER vs LER diff for clashing points
        # ax = featuresDf.plot.scatter(x=k, y=f"mean {k} diff", c="number of other clashing codes", marker=".", cmap=redCmap, logx=True, logy=True, title=title)
        # ax.set_ylabel("Mean LER diff of clashing codes")
        # ax.grid(True)
        # export_fig(ax.get_figure(), addDetailToFp(filepath, f'_ler-diff_{k}'))

        # LER diff for clashing points per clash feature
        plotSortedLerDiff(filepath, clashesDf, restrict=restrict)

    print(clashesSummary.proportions)
    clash_feature_keys = [
        k for k in PLOT_CLASH_FEATURE_NAMES
        if k in clashesSummary.counts
    ]
    ax1 = clashesSummary.counts.loc[clash_feature_keys].plot.barh(logx=True, color=COLORS[0], title=title, figsize=(6, 4))
    ax1.grid(True)
    # ax1.set_xlim(1e-6, 1)
    ax1.set_xlabel("Clashing codes count")
    export_fig(ax1.get_figure(root=True), addDetailToFp(filepath, '_counts-all'))

    vis_clashes_equiv(clashesDf, featuresDf, filepath, include_restricted="k" in featuresDf and 0 in featuresDf.k.unique(), targetKey="target")


def vis_task1_clashes(clashesDf: pd.DataFrame, featuresDf: pd.DataFrame, taskDf: pd.DataFrame, filepath: Path) -> None:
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

    vis_clashes_equiv(task1Clashes, featuresDf, filepath, include_restricted=True)

    plotSortedLerDiff(filepath, task1Clashes, restrict=True)


def plotSortedLerDiff(filepath: Path, clashDf: pd.DataFrame, restrict: bool=False):
    LER_keys = [k.strip('_diff') for k in clashDf.keys() if ('LER' in k)]
    # LER diff for equivalent pairs
    for k, s in zip(LER_keys, ["-", "--", ":"]):
        if restrict:
            sortedClashes = clashDf.sort_values(by=f"{k}_diff")[clashDf.target == 1]
        else:
            sortedClashes = clashDf.sort_values(by=f"{k}_diff")
        sortedClashes["pairIndex"] = np.arange(len(sortedClashes))

        lerKey = f"{k}_diff"
        ax = sortedClashes.plot.line(
            x="pairIndex", y=lerKey, c=BLACK, logy=True, linestyle=s,
            title="LER diff distribution on paired codes", 
            label=f"{'Distinct' if restrict else 'Code'} pairs ({k})", figsize=(12, 4),
        )
        meanDiff = float(np.mean(sortedClashes[lerKey]))
        meanDiffIdx = np.argmax(sortedClashes[lerKey] > meanDiff)
        ax.scatter(x=meanDiffIdx, y=meanDiff, label=f"({meanDiff:.2g}) Mean LER diff", marker="*", c=BLACK)
        for i, feature in enumerate(PLOT_CLASH_FEATURE_NAMES):
            if feature not in sortedClashes:
                continue
            scores = pd.to_numeric(sortedClashes[feature], errors="coerce").to_numpy(
                dtype=float, na_value=np.nan
            )
            mask = np.isfinite(scores) & (scores > 0)
            if not mask.any():
                continue

            # visible = scores[mask]
            if np.any(mask):
                # if np.max(sortedClashes[feature].astype(float)) > 0:
                #     alpha = sortedClashes[feature] * (1 / np.max(sortedClashes[feature][mask]))
                #     print(sortedClashes[feature], alpha, np.max(sortedClashes[feature]))
                # else:
                #     alpha = np.ones(len(sortedClashes))
                meanDiff = float(np.mean(sortedClashes[f'{k}_diff'][mask]))
                ax.scatter(
                    x=sortedClashes[mask]["pairIndex"], 
                    y=np.full(int(sum(mask)), 1 / (10 **i)),
                    alpha=1,
                    marker=".", c=COLORS[i], label=f"({meanDiff:.2g}) {feature} clash"
                )
        ax.set_xlabel("Pair index")
        ax.set_ylabel(f"LER diff of {'distinct ' if restrict else ' code'}pairs")
        ax.legend()
        ax.grid(True)
        export_fig(ax.get_figure(), addDetailToFp(filepath, f'_sorted-ler-diff_{k}'))



def plot_split(df: pd.DataFrame, split_key: str, strata_key: str, group_key: str, ax):
    """Create a sample plot for indices of a cross-validation object."""
    lw = 30  # width of each line

    df = df.sort_values(by=[split_key, group_key, strata_key], axis=0).reset_index()

    # Visualize the results
    ax.scatter(
        df.index,
        [0.5] * len(df),
        c=[(ord(s) - 97) for s in df[split_key]],
        marker="_",
        lw=lw,
        cmap=redCmap,
        vmin=-0,
        vmax=4,
    )

    # Plot the data classes and groups at the end
    ax.scatter(
        df.index, [1.5] * len(df), c=[float(s) for s in df[strata_key]], marker="_", cmap=redCmap, lw=lw
    )

    ax.scatter(
        df.index, [2.5] * len(df), c=df[group_key], marker="_", cmap=catCmap, lw=lw
    )

    # Formatting
    yticklabels = [f"split", f"target bin", f"group"]
    ax.set(
        yticks=np.arange(3) + 0.5,
        yticklabels=yticklabels,
        xlabel="Sample index",
        ylabel="CV iteration",
        ylim=[3.2, -0.2],
        # xlim=[0, 100],
    )
    ax.set_title(split_key, fontsize=15)


def vis_splits(splitDf: pd.DataFrame, splitNames: list[str], task: int, savepath: Path):
    print(splitDf.keys())

    nSplits = len(splitNames)
    fig, axs = plt.subplots(nSplits, 1, figsize=(10, 3 * nSplits))
    for ax, split_key in zip(axs, splitNames):
        plot_split(
            splitDf,
            split_key, f"target_{split_key}", "groupIndex",
            ax,
        )
    fig.suptitle(f"Dataset splits for the {REMAP_TASK[task]} task.")
    export_fig(fig, savepath)


def getResultDf(predDf: pd.DataFrame, modelNames: list[str]) -> pd.DataFrame:
    results = []

    for task in predDf.task.unique():
        for fold in predDf.foldName.unique():
            if fold not in TASK2_FOLDS:
                continue
            for split in predDf.splitName.unique():
                # Train/val/test splits
                df = predDf[(predDf.task == task) & (predDf.splitName == split) & (predDf.foldName == fold)].copy()

                trainSplits, validSplit, testSplits = TASK2_FOLDS[fold]
                train = np.isin(df.split, trainSplits)
                valid = df.split == validSplit
                test_e = df.split == "e"
                # For the f test split, also append the other seen pool members.
                f_groups = set(df[df.split == 'f'].group.unique())
                test_f = np.isin(df.split, trainSplits + ("f", ))
                predDf.loc[(predDf.task == task) & (predDf.splitName == split) & (predDf.foldName == fold), f"{fold}_{split}_segment"] = np.where(
                    train, "train",
                    np.where(valid, "valid", np.where(test_e, "test_e", "test_f"))
                )

                # Extract per-model and per-group summary stats
                dpbrPosteriorModels =  [mName for mName in modelNames if "dpbr" in mName.lower()]
                dpbrPosteriorItModels = [
                    f"{mName}.{i}"
                    for mName in dpbrPosteriorModels
                    for i in ["prior", 0, 16, 64]
                ]
                for model in [mName for mName in modelNames if not mName in dpbrPosteriorModels] + dpbrPosteriorItModels:
                    if model not in df.columns:
                        continue
                    entry = {
                        "model": model,
                        "split": split,
                        "fold": fold,
                        "task": task,
                    }
                    for segment, indices in zip(SEGMENT_NAMES, [train, valid, test_e, test_f]):
                        # print(segment, indices, df[indices])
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
                        
                        if model == "randGuess":
                            extras["meanRegret"] = extras["baseRegret"]
                            extras["bestHits"] = extras["baseHits"] * extras["groups"]
                            extras["bestHitsPercent"] = extras["baseHits"] / extras["groupSize"]

                        extras["bestHitsStr"] = f"{extras['bestHits']}/{extras['groups']}"

                        entry.update({f"{k}_{segment}": v for k, v in extras.items()})
                    results.append(entry)

    resultsDf = pd.DataFrame(results).drop(columns=[f"{k}_{s}" for s in SEGMENT_NAMES for k in ["fullRegret", "fullSureness", "fullCorrectHit"]])

    # Compute mean of dpbr posteriors
    # for mName in dpbrPosteriorModels:
    #     sampledDf = resultsDf[np.isin(resultsDf.model, [f"{mName}.{i}" for i in range(5)])].copy()
    #     sampledDf["model"] = 0 # hack so we can take the mean without model names interfering
    #     sampledDf = sampledDf.groupby(["fold", "split"]).mean()
    #     sampledDf["model"] = mName
    #     resultsDf = pd.concat([resultsDf, sampledDf.reset_index()], ignore_index=True)

    resultsDf = resultsDf.set_index(["fold", "split", "model"]).sort_values(by=["fold", "split", "model"]).copy()
    return resultsDf


def summary_eval_stats(predDf: pd.DataFrame, modelNames: list[str], title: str, filepath: Path, taskNo: int, grouping_keys: list[str] = ["fold", "split", "model"]) -> None:
    if len(predDf) == 0:
        print("No df for", title)
        return

    resultsDf_ = getResultDf(predDf, modelNames)
    resultsDf = resultsDf_.copy().reset_index()

    # Restrict plotting
    resultsDf = resultsDf[np.isin(resultsDf.model, RESTRICT_PRINT_MODELS_2 if taskNo == 2 else RESTRICT_PRINT_MODELS_3)].copy()
    resultsDf = resultsDf.set_index(["fold", "split", "model"]).sort_values(by=["fold", "split", "model"])

    group_order = predDf["group"].tolist()

    # Isolate the DPBR model names
    dpbrPosteriorModels =  [mName for mName in modelNames if "dpbr" in mName.lower()]
    dpbrPosteriorItModels = [
        f"{mName}.{i}"
        for mName in dpbrPosteriorModels
        for i in ["prior", 0, 16, 64]
    ]

    # Restrict display folds
    restrictFold = 'D'
    for restrictSegment in ["test_e", "test_f", "valid", "train", None]:
        fig, axss = plt.subplots(
            6 if taskNo == 2 else 4, len(predDf.splitName.unique()),
            figsize=(15, (20 if taskNo == 2 else 10))
        )

        segments = SEGMENT_NAMES if restrictSegment is None else [restrictSegment]

        def _mapCol(model) -> str:
            cs = [c for k, c in MODEL_COLGROUPS.items() if k in model]
            if len(cs) > 0: return cs[0]
            else:
                print("No color group for", model)
                return BLACK

        for axId, split in enumerate(predDf.splitName.unique()):
            splitDisplay = split.split("-")[0]
            def _plot_sorted_bars(plotKey, sortKey, title, ax):
                plotDf = resultsDf.sort_values(by=[sortKey]).loc[
                    (restrictFold, split), [
                        f"{plotKey}_{segment}"
                        for segment in segments
                    ]
                ]
                if restrictSegment is None:
                    index = [
                        f"{REMAP_MODEL_NAMES[model]} ({REMAP_TASK[taskNo]})"
                        for model in plotDf.index
                    ]
                    ax.barh(
                        index,
                        plotDf[f"{plotKey}_test_e"],
                        alpha=0.5,
                        color=[
                            _mapCol(m)
                            for m in plotDf.index
                        ],
                    )
                    for segment, marker in [("train", "."), ("valid", "x"), ("test_e", "|"), ("test_f", "o")]:
                        ax.scatter(
                            y=index,
                            x=plotDf[f"{plotKey}_{segment}"],
                            marker=marker,
                            color=[
                                _mapCol(m)
                                for m in plotDf.index
                            ],
                            label=segment,
                        )
                    # plotDf.plot.barh(
                    #     color=COLORS, ax=ax,
                    #     title=f"Mean regret (fold {restrictFold}, split {split})"
                    # )
                else:
                    ax.barh(
                        plotDf.index,
                        plotDf[f"{plotKey}_{segments[0]}"],
                        color=[
                            _mapCol(m)
                            for m in plotDf.index
                        ],
                    )
                ax.set_title(title)
                ax.grid(True)
                if restrictSegment is None and "3" in title:
                    ax.legend()
                return ax

            # Regret
            ax = _plot_sorted_bars(
                "meanRegret", "meanRegret_test_e",
                f"Mean regret ({splitDisplay})",
                axss[0][axId]
            )
            ax.set_xlabel("Mean regret")
            ax.set_xlim(0, 0.0037 * (10 if "7" in split else 1))

            # Sureness
            ax = _plot_sorted_bars(
                "meanSureness", "meanSureness_test_e",
                f"Mean sureness ({splitDisplay})",
                axss[-1][axId]
            )
            ax.set_xlabel("Mean sureness")
            ax.set_xlim(-0.01, 0.03)

            # Best hits bar chart
            ax = _plot_sorted_bars(
                "bestHitsPercent", "bestHitsPercent_test_e",
                f"Best hits ({splitDisplay})",
                axss[1][axId]
            )
            ax.set_xlabel("Best hits")
            ax.set_xlim(0, 1 if restrictSegment is None else 0.4)

            # Spearman bar chart
            ax = _plot_sorted_bars(
                "meanWithinGroupSpearman", "meanWithinGroupSpearman_test_e",
                f"Mean within group spearman correlation ({splitDisplay})",
                axss[2][axId]
            )
            ax.set_xlabel("Mean Spearman")
            ax.set_xlim(0, 1)

            if taskNo == 2:
                # MSE bar chart
                ax = _plot_sorted_bars(
                    "MSE",
                    "MSE_test_e",
                    f"MSE ({splitDisplay})",
                    axss[3][axId]
                )
                ax.set_xlabel("MSE")
                ax.set_xlim(1e-6, 2)
                ax.semilogx()

                # R2 bars
                ax = _plot_sorted_bars(
                    "R2",
                    "R2_test_e",
                    f"R2 ({splitDisplay})",
                    axss[4][axId]
                )
                ax.set_xlabel("R2")
                ax.set_xlim(-0.1, 1.1)

        if restrictSegment is not None:
            fig.suptitle(title + " " + restrictSegment)
        export_fig(fig, addDetailToFp(filepath, f"_{restrictSegment}" if restrictSegment is not None else ""))

    if taskNo == 2:
        # Raw values vs true values
        fig, axss = plt.subplots(len(SEGMENT_NAMES), 2, figsize=(30, 20))
        subDf = predDf[(predDf.foldName == restrictFold)]
        for i, splitName in enumerate(subDf.splitName.unique()):
            plotDf = subDf[(subDf.splitName == splitName)].sort_values(by="target")

            for axs, segment in zip(axss, SEGMENT_NAMES):
                ax = axs[i]
                ax.set_title(f"{splitName} {segment}")
                restrictedDf = plotDf[plotDf[f"{restrictFold}_{splitName}_segment"] == segment].copy().reset_index()
                ax.plot(
                    restrictedDf.index, restrictedDf["target"],
                    linestyle="--", color=BLACK,
                    label="True LER"
                )
                for model in PLOT_LER_MODELS:
                    if model not in restrictedDf:
                        continue

                    ax.plot(
                        restrictedDf.index, restrictedDf[model],
                        label=REMAP_MODEL_NAMES[model] + f" ({REMAP_TASK[taskNo]})",
                        color=_mapCol(model),
                    )
                ax.grid(True)
                ax.set_ylim(1e-6 if "0.03" in splitName else 1e-3, 1)
                ax.semilogy()
                ax.set_ylabel("Predicted LER")
                ax.set_xlabel("Sorted index")
                ax.legend()

        fig.suptitle(title)
        export_fig(fig, addDetailToFp(filepath, "_LERpreds"))

        # Raw values vs true values (DPBR iterations)
        fig, axss = plt.subplots(len(SEGMENT_NAMES), 2, figsize=(30, 20))
        subDf = predDf[(predDf.foldName == restrictFold)]
        for i, splitName in enumerate(subDf.splitName.unique()):
            plotDf = subDf[(subDf.splitName == splitName)].sort_values(by="target")

            for axs, segment in zip(axss, SEGMENT_NAMES):
                ax = axs[i]
                ax.set_title(f"{splitName.split('-')[0]} {segment}")
                restrictedDf = plotDf[plotDf[f"{restrictFold}_{splitName}_segment"] == segment].copy().reset_index()
                ax.plot(
                    restrictedDf.index, restrictedDf["target"],
                    linestyle="--", color=BLACK,
                    label="True LER"
                )
                for m, model in enumerate(dpbrPosteriorItModels):
                    if model not in restrictedDf or model not in REMAP_MODEL_NAMES:
                        continue

                    ax.plot(
                        restrictedDf.index, restrictedDf[model],
                        label=REMAP_MODEL_NAMES[model] + f" ({REMAP_TASK[taskNo]})",
                        color=_mapCol(model), #COLORSM[m % len(COLORSM)]
                    )
                ax.grid(True)
                ax.set_ylim(1e-6 if "0.03" in splitName else 1e-3, 1)
                ax.semilogy()
                ax.set_ylabel("Predicted LER")
                ax.set_xlabel("Sorted index")
                ax.legend()

        fig.suptitle(title)
        export_fig(fig, addDetailToFp(filepath, "_dpbrLERpreds"))

    print(resultsDf.loc[:, ["groupSize_test_e", "R2_test_e", "MSE_test_e", "meanWithinGroupSpearman_test_e", "bestHits_test_e", "meanRegret_test_e", "meanSureness_test_e"]])
    resultsDf.to_csv(filepath.with_suffix(".csv"))

    return resultsDf_


def getCodeEquivalence(codes: list[BuiltBbCode], featuresDf: pd.DataFrame, clashesDf: pd.DataFrame):
    graphs = [
        rooted_tanner_graph(code.hx, code.hz)
        for code in codes
    ]
    codeIdxs = {
        codeId: i
        for i, codeId in enumerate(featuresDf.codeId)
    }

    graphIso = []
    for (i, entry) in tqdm(clashesDf.iterrows(), total=len(clashesDf)):
        # Only care if we have a clash on tanner summary:
        if entry["tanner"]:
            isIso = rooted_isomorphic(
                graphs[codeIdxs[entry.left]],
                graphs[codeIdxs[entry.right]],
            )
            graphIso.append(isIso)
        else:
            graphIso.append(False)
    return graphIso


def extract_code_data(root: Path, task: str) -> dict[str, pd.DataFrame | list[dict] | ClashSummary]:
    basePath = root / "codes" / task

    manifest = json.loads((basePath / "codes.json").read_text())
    codes = manifest["codes"]

    splitFeaturesPath = basePath / manifest["splitFeatures"]
    featuresDf = compute_split_features(codes, loadpath=splitFeaturesPath)

    for lerPath in manifest["LER"]:
        ler_data = json.loads((basePath / lerPath).read_text())
        per = ler_data["config"]["physicalErrorRate"]
        featuresDf[f"LER@{per}"] = [r['ler'] for r in ler_data["result"]]

    featuresDf["n"] = [((code["shape"][0] * code["shape"][1]) if "shape" in code else None) for code in codes]
    featuresDf["k"] = [(code["k"] if "k" in code else None) for code in codes]
    featuresDf["d"] = [(code["distance"] if "distance" in code else None) for code in codes]
    featuresDf["kd2/n"] = featuresDf["k"] * featuresDf["d"] ** 2 / featuresDf["n"]

    clashesSummary, clashesDf = get_clashes_df(
        featuresDf, CLASH_FEATURE_NAMES,
        f"{REMAP_TASK[task]} codes",
        path=basePath / "clashes.csv",
    )

    if clashesDf is not None and "target" not in clashesDf:
        print("Computing tanner equivalence...")
        tannerEq = getCodeEquivalence(
            [buildBbCode(BbCodeSpec.fromDict(code)) for code in codes],
            featuresDf, clashesDf
        )
        # Invert to match task 1 format
        clashesDf["target"] = [0 if teq else 1 for teq in tannerEq]
        print("Added tanner equivalence", len(tannerEq), sum(tannerEq))

        clashesDf.to_csv(basePath / "clashes.csv", index=False)

    return {
        "task": task,
        "manifest": manifest,
        "codes": codes,
        "clashesSummary": clashesSummary,
        "clashesDf": clashesDf,
        "featuresDf": featuresDf,
    }


def extract_predictions(root: Path, modelPath: Path, task: int):
    taskDirectory = root / f"NEW/task{task}"
    manifest = json.load(open(taskDirectory / "dataset.json"))
    codes = json.load(open(root / manifest["codes"]))["codes"]
    splits = np.load(taskDirectory / manifest["splits"], allow_pickle=True)
    splitDf = pd.DataFrame({k: splits[k] for k in splits.keys()})

    if task in [2, 3]:
        dfs = []
        for foldPath in (modelPath / f"task{task}").iterdir():
            if not foldPath.is_dir():
                continue

            foldName = foldPath.name.split("fold")[-1]
            for splitPath in foldPath.iterdir():
                if not splitPath.is_dir():
                    continue
                splitName = splitPath.name.split("split")[-1]
                print("loading pred", foldName, splitName)
                modelCard = json.loads((splitPath / "MODEL_CARD.json").read_text())
                predictions = np.load(splitPath / "predictions.npz", allow_pickle=False)
                if (splitPath / "predictions_chain.npz").exists():
                    predictions_chain = np.load(splitPath / "predictions_chain.npz", allow_pickle=False)
                    print("Chain predictions", predictions_chain)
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
        predDf["task"] = task
        print("predictions", list(predDf.keys()))
    else:
        predDf = None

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

    clashesSummary, clashesDf = get_clashes_df(featuresDf, CLASH_FEATURE_NAMES, f"{REMAP_TASK[taskNo]} task", path=outDir / f"task{taskNo}_clashes.csv")

    return {
        "task": taskNo,
        "manifest": manifest,
        "codes": codes,
        "clashesSummary": clashesSummary,
        "featuresDf": featuresDf,
    }


def plot_basic_info(outDir: Path, task: int, clashesSummary: ClashSummary, clashesDf: pd.DataFrame, featuresDf: pd.DataFrame, codes: list, **kwargs):
    plot_group_hist(
        featuresDf, f"Task {task} LER histogram",
        filepath=outDir / f"task-{task}_ler_hist.png"
    )

    vis_clashes(
        clashesSummary, clashesDf, featuresDf, CLASH_FEATURE_NAMES, f"Task {task} clashes",
        filepath=outDir / f"task-{task}_clashes.png",
    )

    vis_codes(
        codes, f"Task {task} code shape distribution",
        savepath=outDir / f"task-{task}_code-shapes.png",
    )


def plotting(root: Path, modelPath: Path, outDir: Path):
    from trainModel import ALL_TASK2, ALL_TASK3

    # Dataset info
    # for task in ["adversarial"]:#, "sampled"]:
    #     print(f"\n\n-------- Task {task} --------")
    #     baseData = extract_code_data(root, task)
    
    #     # Code and LER distributions
    #     plot_basic_info(outDir / task, **baseData)
    
    #     # task 1
    #     if task == "adversarial":
    #         print(f"\n\n-------- Task 1 --------")
    #         predData = extract_predictions(root, modelPath, 1)
    #         vis_task1_clashes(
    #             baseData["clashesDf"], baseData["featuresDf"], predData["splitDf"],
    #             outDir / "task1" / f"task1_clashes.png",
    #         )

    # # Acc
    for task in [2, 3]:
        model_names = {
            2: ALL_TASK2,
            3: ALL_TASK3,
        }

        predData = extract_predictions(root, modelPath, task)
        vis_splits(
            predData["splitDf"],
            list(predData["predDf"].splitName.unique()),
            task,
            outDir / f"tassk{task}" / f"task{task}_splits.png"
        )
        summary_eval_stats(
            predData["predDf"],
            model_names[task],
            f"{REMAP_TASK[task]} task combined scores",
            taskNo=task,
            # grouping_keys=["group"],
            filepath=outDir / f"tassk{task}" / f"task{task}_scores.png",
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results/finalModels"))
    parser.add_argument("--output", type=Path, default=Path("results/figures/"))
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)

    plotting(root=Path("./datasets").resolve(), modelPath=Path('./models/NEW'), outDir=arguments.output)

if __name__ == "__main__":
    main()

# python scripts/plotFinalResults.py
# python scripts/plotFinalResults.py > results/plottingLogs_task23.txt

"""
Task1 pairs
                    pw2     chain     exact  Xsummary  combined     total
LER@0.03_diff  0.000486  0.000028  0.018105  0.000852       NaN  0.017920
LER@0.07_diff  0.001266  0.000024  0.028406  0.002788       NaN  0.028088

                    pw2         chain     exact  Xsummary      dpbr     kd2/n  \
LER@0.07_diff  0.112070  1.295264e-08  0.029135  0.006457  0.038543  0.020583   
LER@0.03_diff  0.048319  1.480302e-08  0.017547  0.002219  0.024518  0.002935   

               combined     total  
LER@0.07_diff       NaN  0.128614  
LER@0.03_diff       NaN  0.047587 


Adversarial
                    pw2     chain     exact  Xsummary  combined     total
LER@0.03_diff  0.033825  0.002414  0.034739  0.003591       NaN  0.083399
LER@0.07_diff  0.064585  0.002595  0.057681  0.010449       NaN  0.138026

                    pw2     chain     exact  Xsummary      dpbr     kd2/n  \
LER@0.07_diff  0.064806  0.001709  0.057681  0.010449  0.074839  0.020583   
LER@0.03_diff  0.033944  0.001953  0.034739  0.003591  0.047605  0.002935   

               combined     total  
LER@0.07_diff       NaN  0.138026 
LER@0.03_diff       NaN  0.083399  



Sampled
                    pw2  chain        exact  Xsummary  combined     total
LER@0.03_diff  0.000812    NaN     0.012589  0.000814       NaN  0.009228
LER@0.07_diff  0.009770    NaN     0.046982  0.002889       NaN  0.049123
                    pw2  chain        exact  Xsummary      dpbr  kd2/n   total
LER@0.07_diff  0.009672    NaN     0.046982  0.002889  0.090714    NaN   0.049123
LER@0.03_diff  0.000794    NaN     0.012589  0.000814  0.024918    NaN   0.009228
"""
