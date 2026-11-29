from bbqldpc import buildBbCode
from bbqldpc.types import BbCodeSpec
import numpy as np
import json
from pathlib import Path
from tqdm import tqdm

from plotFinalResults import compute_split_features, get_clashes_df, addDetailToFp, vis_clashes, vis_codes, plot_group_hist, CLASH_FEATURE_NAMES, getCodeEquivalence
from task1plotting import *

# Closest to the PER we consider
ERROR_RANGES = [
    # 0.025075,
    0.0316227766,
    0.075025,
    0.07502500000000001,
]

def importToSpec(spec: dict) -> BbCodeSpec:
    aXCoeffs = np.nonzero(spec["aX"])[0].tolist()
    aYCoeffs = np.nonzero(spec["aY"])[0].tolist()
    aSupport = sorted(tuple({(x, 0) for x in aXCoeffs} ^ {(0, y) for y in aYCoeffs}))

    bXCoeffs = np.nonzero(spec["bX"])[0].tolist()
    bYCoeffs = np.nonzero(spec["bY"])[0].tolist()
    bSupport = sorted(tuple({(x, 0) for x in bXCoeffs} ^ {(0, y) for y in bYCoeffs}))

    return BbCodeSpec(
        ell=spec["l"],
        m=spec["m"],
        aSupport=aSupport,
        bSupport=bSupport,
    )



SHAPES = [
    (3, 27),
    (12, 6),
    (15, 3),
    (21, 18),
]
MAX_ITEMS = 10000


# Relative to this file:
LOADPATH = Path(__file__).parent.parent / "bbCodesDataset/"
DATASET_PATH = Path(__file__).parent.parent / "datasets/codes/omersella/"
OUTPATH = Path(__file__).parent.parent / "results/figures/OS/"


# CHECK_WEIGHT = (5,5)
CHECK_WEIGHT = (3,3)
def main():
    task = f"OS_w{CHECK_WEIGHT[0]}{CHECK_WEIGHT[1]}"
    codesPath = DATASET_PATH / f"codes_{task}.json"
    lerSummaryPath = DATASET_PATH / f"LER_{task}.json"
    featuersPath = DATASET_PATH / f"splitFeatures_{task}.npz"

    if codesPath.exists():
        dedup_codes_dict = json.load(codesPath.open())
        dedup_entries = json.load(lerSummaryPath.open())
        dedup_codes = None

    else:
        seen_codes = set()
        dedup_codes = []
        dedup_codes_dict = []
        dedup_entries = []
        for ell, m in SHAPES:
            codesDir = LOADPATH / f"l_{ell}_m_{m}"
            for file in tqdm(codesDir.iterdir(), desc=f"{ell}, {m}"):
                try:
                    with open(file, "r") as f:
                        entries = [json.loads(line) for line in f]

                        for e in entries:
                            c = importToSpec(e)
                            # fast rejection
                            if (
                                len(c.aSupport) != CHECK_WEIGHT[0]
                                or len(c.bSupport) != CHECK_WEIGHT[1]
                                # Try to get both at once
                                or sum(np.isin(ERROR_RANGES, e["errorRange"])) < 2
                            ):
                                continue

                            builtCode = buildBbCode(c)
                            if builtCode.codeId not in seen_codes:
                                seen_codes.add(builtCode.codeId)
                                dedup_codes.append(builtCode)
                                dedup_codes_dict.append(c.toDict())
                                dedup_entries.append(e)

                            if len(dedup_codes) == MAX_ITEMS:
                                break
                    if len(dedup_codes) == MAX_ITEMS:
                        break
                except Exception as e:
                    pass
                    # print("failed to load file", file, e)
            if len(dedup_codes) == MAX_ITEMS:
                break
        print("Loaded", len(dedup_codes), "entries")

        with open(codesPath, "w") as f:
            json.dump(dedup_codes_dict, f, indent=4)
        with open(lerSummaryPath, "w") as f:
            json.dump(dedup_entries, f, indent=4)

    featuresDf = compute_split_features(dedup_codes or dedup_codes_dict, featuersPath, ignore_goxs=True)
    print(len(featuresDf))

    for per in ERROR_RANGES:
        print(dedup_entries[0]["errorRange"], per in dedup_entries[0]["errorRange"])

        lerKey = f"LER@{per:.4f}"
        ler = [
            entry["logicalErrorCounts"][entry["errorRange"].index(per)] / entry["numberOfSamples"]
            if per in entry["errorRange"] else None
            for entry in dedup_entries
        ]
        if lerKey in featuresDf:
            featuresDf[lerKey] = np.where(np.isnan(featuresDf[lerKey]), ler, featuresDf[lerKey])
        else:
            featuresDf[lerKey] = ler

    featuresDf = featuresDf.groupby(["codeId"]).first().reset_index()
    print("reduced to unique codes", len(featuresDf))
    print("features", featuresDf.keys(), featuresDf.iloc[0])

    rocClashesSummary, clashesDf = get_roc_clashes_df(
        featuresDf, CLASH_FEATURE_NAMES, f"External dataset",
        path=OUTPATH / f"task{task}_clashes_roc.csv"
    )

    # clashesSummary, clashesDf = get_clashes_df(
    #     featuresDf, CLASH_FEATURE_NAMES, f"External dataset",
    #     path=OUTPATH / f"task{task}_clashes.csv"
    # )

    if clashesDf is not None:
        if "target" not in clashesDf:
            tannerEq = getCodeEquivalence(
                dedup_codes or [buildBbCode(BbCodeSpec.fromDict(code)) for code in dedup_codes_dict],
                featuresDf, clashesDf
            )
            # Invert to match task 1 format
            clashesDf["target"] = [0 if teq else 1 for teq in tannerEq]
            clashesDf.to_csv(OUTPATH / f"task{task}_clashes_roc.csv")
            print("Added tanner equivalence", len(tannerEq), sum(tannerEq))

        with open(OUTPATH / "../task1/task1_model_thresholds.json", "r") as f:
            modelThresholds = json.load(f)
            print("Loaded model thresholds", modelThresholds)

        vis_threshold_clashes(
            rocClashesSummary, clashesDf, featuresDf,
            PLOT_CLASH_FEATURE_NAMES, f"External dataset clashes",
            OUTPATH / f"task{task}_clashes_threshold.png",
            modelThresholds,
        )


    plot_group_hist(
        featuresDf, f"Task {task} LER histogram",
        filepath=OUTPATH / f"task-{task}_ler_hist.png"
    )
    # vis_clashes(
    #     rocClashesSummary, clashesDf, featuresDf, CLASH_FEATURE_NAMES, f"External dataset clashes",
    #     filepath=OUTPATH / f"task-{task}_clashes.png",
    # )

    vis_codes(
        dedup_codes_dict, f"External dataset code shape distribution",
        savepath=OUTPATH / f"task-{task}_code-shapes.png",
    )

if __name__ == "__main__":
    main()


"""
python scripts/evalBBCodeDataset.py
python scripts/evalBBCodeDataset.py > results/OSPlottingLogs.txt
"""
