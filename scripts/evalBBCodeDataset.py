from bbqldpc.types import BbCodeSpec
import numpy as np
import json
from pathlib import Path
from tqdm import tqdm

from plotFinalResults import compute_split_features, get_clashes_df, addDetailToFp, vis_clashes, vis_codes, plot_group_hist, CLASH_FEATURE_NAMES


# Closest to the PER we consider
ERROR_RANGES = [0.0316227766, 0.075025]

def importToSpec(spec: dict) -> dict:
    aXCoeffs = np.nonzero(spec["aX"])[0].tolist()
    aYCoeffs = np.nonzero(spec["aY"])[0].tolist()
    aSupport = [(i, 0) for i, x in enumerate(aXCoeffs) if x>0] + [(0, i) for i, y in enumerate(aYCoeffs) if y>0]
    aSupport = list(set(aSupport))

    bXCoeffs = np.nonzero(spec["bX"])[0].tolist()
    bYCoeffs = np.nonzero(spec["bY"])[0].tolist()
    bSupport = [(i, 0) for i, x in enumerate(bXCoeffs) if x>0] + [(0, i) for i, y in enumerate(bYCoeffs) if y>0]
    bSupport = list(set(bSupport))

    return BbCodeSpec(
        ell=spec["l"],
        m=spec["m"],
        aSupport=aSupport,
        bSupport=bSupport,
    ).toDict()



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
OUTPATH = Path(__file__).parent.parent / "results/finalModels/figures/"


def main():
    for ell, m in SHAPES:
        task = f"OS_l{ell}-m{m}"
        codesDir = LOADPATH / f"l_{ell}_m_{m}"
        all_entries = []
        for file in tqdm(codesDir.iterdir(), desc=f"{ell}, {m}"):
            try:
                with open(file, "r") as f:
                    entries = [json.loads(line) for line in f]
                    all_entries.extend(entries)
                if len(all_entries) > MAX_ITEMS:
                    break
            except Exception as e:
                pass
                # print("failed to load file", file, e)

        all_entries = all_entries[:MAX_ITEMS]
        print("Loaded", len(all_entries), "entries", all_entries[0])

        codes = [importToSpec(entry) for entry in all_entries]
        featuersPath = DATASET_PATH / f"splitFeatures_{task}.npz"

        featuresDf = compute_split_features(codes, featuersPath)
        print(len(featuresDf))

        for per in ERROR_RANGES:
            featuresDf[f"LER@{per}"] = [
                entry["logicalErrorCounts"][entry["errorRange"].index(per)] / entry["numberOfSamples"]
                for entry in all_entries
            ]

        clashesDf = get_clashes_df(featuresDf, CLASH_FEATURE_NAMES, f"Omer-Sella dataset", path=OUTPATH / f"task{task}_clashes.csv")

        plot_group_hist(
            featuresDf, f"Task {task} LER histogram",
            filepath=OUTPATH / f"task-{task}_ler_hist.png"
        )
        vis_clashes(
            clashesDf, featuresDf, CLASH_FEATURE_NAMES, f"Task {task} clashes",
            filepath=OUTPATH / f"task-{task}_clashes.png",
        )

        vis_codes(
            codes, f"Task {task} code shape distribution",
            savepath=OUTPATH / f"task-{task}_code-shapes.png",
        )

if __name__ == "__main__":
    main()


"""
python scripts/evalBBCodeDataset.py
"""