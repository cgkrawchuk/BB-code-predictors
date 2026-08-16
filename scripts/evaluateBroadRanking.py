#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from bbqldpc.evaluation import safeSpearman, topRecall
from bbqldpc.models import blendRanks
from bbqldpc.pathway import PathwayCounts, PathwayPriors, updatePathwayPriors


def groupMetrics(target: np.ndarray, prediction: np.ndarray, groups: np.ndarray) -> dict:
    rows = []
    for group in sorted(set(groups.tolist())):
        indices = np.flatnonzero(groups == group)
        rows.append({
            "group": group,
            "codes": int(len(indices)),
            "spearman": safeSpearman(target[indices], prediction[indices]),
            "top10Recall": topRecall(target[indices], prediction[indices]),
        })
    validSpearman = [row["spearman"] for row in rows if row["spearman"] is not None]
    validRecall = [row["top10Recall"] for row in rows if row["top10Recall"] is not None]
    return {
        "meanGroupSpearman": float(np.mean(validSpearman)),
        "meanTop10Recall": None if not validRecall else float(np.mean(validRecall)),
        "groups": rows,
    }


def displayPath(path: Path) -> str:
    repository = Path(__file__).resolve().parents[1]
    try:
        return str(path.resolve().relative_to(repository))
    except ValueError:
        return str(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("datasetDirectory", nargs="?", default=str(Path(__file__).resolve().parents[1] / "datasets" / "broadRanking"))
    parser.add_argument("--budgets", default="16,32,64,128")
    parser.add_argument("--output")
    arguments = parser.parse_args()
    datasetDirectory = Path(arguments.datasetDirectory)
    manifest = json.loads((datasetDirectory / "dataset.json").read_text())
    outcomes = np.load(datasetDirectory / manifest["outcomes"]["path"])
    priors = np.load(datasetDirectory / manifest["priors"]["path"])
    groups = np.asarray([code["group"] for code in manifest["codes"]])
    budgets = [int(value) for value in arguments.budgets.split(",")]
    targetStart = max(budgets)
    target = outcomes["failure"][:, targetStart:].mean(axis=1)
    exact = np.asarray(priors["ler"], dtype=float)
    results = {"exact": groupMetrics(target, exact, groups), "budgets": {}}
    for budget in budgets:
        direct = outcomes["failure"][:, :budget].mean(axis=1)
        rankBlend = blendRanks([exact, direct], groups)
        dpbr = []
        for index in range(len(exact)):
            prior = PathwayPriors(float(priors["fallback"][index]), float(priors["failureAfterFallback"][index]), float(priors["failureBpConverged"][index]), float(priors["ler"][index]))
            counts = PathwayCounts(
                budget,
                int(outcomes["fallbackAny"][index, :budget].sum()),
                int(outcomes["failureAfterFallback"][index, :budget].sum()),
                int(outcomes["failureBpConverged"][index, :budget].sum()),
            )
            dpbr.append(updatePathwayPriors(prior, counts, 64.0)["ler"])
        results["budgets"][str(budget)] = {
            "direct": groupMetrics(target, direct, groups),
            "exactDirectRankBlend": groupMetrics(target, rankBlend, groups),
            "dpbr": groupMetrics(target, np.asarray(dpbr), groups),
        }
    output = {
        "schemaVersion": 1,
        "dataset": displayPath(datasetDirectory),
        "targetTrials": int(outcomes["failure"].shape[1] - targetStart),
        "results": results,
    }
    text = json.dumps(output, indent=2, sort_keys=True) + "\n"
    if arguments.output:
        Path(arguments.output).write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
