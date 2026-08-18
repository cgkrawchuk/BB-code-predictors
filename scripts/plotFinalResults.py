#!/usr/bin/env python3
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import sys
import matplotlib.pyplot as plt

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


if __name__ == "__main__":
    main()
