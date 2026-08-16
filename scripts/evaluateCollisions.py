#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
from bbqldpc.evaluation import pairedGapPosterior


def pairedP(left: np.ndarray, right: np.ndarray) -> float:
    leftOnly = int(np.sum((left == 1) & (right == 0)))
    rightOnly = int(np.sum((left == 0) & (right == 1)))
    discordant = leftOnly + rightOnly
    return 1.0 if discordant == 0 else float(binomtest(min(leftOnly, rightOnly), discordant, 0.5).pvalue)


def displayPath(path: Path) -> str:
    repository = Path(__file__).resolve().parents[1]
    try:
        return str(path.resolve().relative_to(repository))
    except ValueError:
        return str(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("datasetDirectory", nargs="?", default=str(Path(__file__).resolve().parents[1] / "datasets" / "strictCollisions"))
    parser.add_argument("--budgets", default="128,256")
    parser.add_argument("--output")
    arguments = parser.parse_args()
    datasetDirectory = Path(arguments.datasetDirectory)
    manifest = json.loads((datasetDirectory / "dataset.json").read_text())
    outcomes = np.load(datasetDirectory / manifest["outcomes"])
    offsets = outcomes["pairOffsets"]
    budgets = [int(value) for value in arguments.budgets.split(",")]
    rows = []
    for index, pair in enumerate(manifest["pairs"]):
        start, end = map(int, offsets[index:index + 2])
        left = outcomes["leftFailure"][start:end]
        right = outcomes["rightFailure"][start:end]
        gap = float(right.mean() - left.mean())
        pValue = pairedP(left, right)
        resolved = pValue < manifest["resolution"]["pairedP"] and abs(gap) >= manifest["resolution"]["practicalMargin"]
        practicalNull = pValue >= 0.2 and abs(gap) < manifest["resolution"]["practicalMargin"]
        budgetRows = {}
        for budget in budgets:
            posterior = pairedGapPosterior(left[:budget], right[:budget], manifest["resolution"]["practicalMargin"], draws=50000, seed=20260814 + 1009 * index + budget)
            directGap = float(right[:budget].mean() - left[:budget].mean())
            budgetRows[str(budget)] = posterior | {"directGap": directGap, "directionCorrect": None if not resolved or directGap == 0 else bool(np.sign(directGap) == np.sign(gap))}
        rows.append({
            "pairId": pair["pairId"],
            "trials": int(end - start),
            "gapRightMinusLeft": gap,
            "pairedP": pValue,
            "resolved": resolved,
            "practicalNull": practicalNull,
            "powerMatches": pair["powerMatches"],
            "crossDiffers": pair["crossDiffers"],
            "budgets": budgetRows,
        })
    clear = [row for row in rows if row["resolved"] or row["practicalNull"]]
    effectTarget = np.asarray([int(row["resolved"]) for row in clear])
    summary = {
        "pairs": len(rows),
        "resolved": int(sum(row["resolved"] for row in rows)),
        "practicalNull": int(sum(row["practicalNull"] for row in rows)),
        "individualPowerTies": int(sum(row["powerMatches"] for row in rows)),
        "crossSpectrumSeparations": int(sum(row["crossDiffers"] for row in rows)),
        "budgets": {},
    }
    for budget in budgets:
        key = str(budget)
        direction = [row["budgets"][key]["directionCorrect"] for row in rows if row["resolved"] and row["budgets"][key]["directionCorrect"] is not None]
        effectScore = np.asarray([row["budgets"][key]["probabilityMeaningfulEffect"] for row in clear])
        summary["budgets"][key] = {
            "directionAccuracy": None if not direction else float(np.mean(direction)),
            "effectAuc": None if len(set(effectTarget.tolist())) < 2 else float(roc_auc_score(effectTarget, effectScore)),
        }
    output = {"schemaVersion": 1, "dataset": displayPath(datasetDirectory), "summary": summary, "rows": rows}
    text = json.dumps(output, indent=2, sort_keys=True) + "\n"
    if arguments.output:
        Path(arguments.output).write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
