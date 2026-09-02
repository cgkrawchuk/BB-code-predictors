#!/usr/bin/env python3
from __future__ import annotations
import argparse
import numpy as np
import json
from dataclasses import asdict
from pathlib import Path
from bbqldpc.datasets.builder import buildDataset, evaluateDatasetLer, saveDataset
from bbqldpc import BbCodeSpec, buildBbCode, DatasetConfig, DecoderConfig



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--output", required=True)
    parser.add_argument("--wheel")
    parser.add_argument("--codepath")
    arguments = parser.parse_args()
    raw = json.loads(Path(arguments.config).read_text())

    code_specs = json.loads(Path(arguments.codepath).read_text())
    codes = [
        buildBbCode(BbCodeSpec.fromDict(spec))
        for spec in code_specs["codes"]
    ]

    decoderRaw = raw.get("decoder", {})
    decoderConfig = DecoderConfig(**decoderRaw)
    config = DatasetConfig(
        tuple(tuple(map(int, shape)) for shape in raw["shapes"]),
        int(raw["candidatesPerShape"]),
        int(raw.get("supportWeight", 3)),
        tuple(map(int, raw.get("allowedK", [4, 8, 12, 16]))),
        int(raw.get("seed", 20260814)),
        bool(raw.get("includeLer", True)),
        decoderConfig,
        Path(arguments.wheel) if arguments.wheel else None
    )

    savePath = Path(arguments.output) / f'LER_{decoderConfig.digest()}.json'
    lerResults = evaluateDatasetLer(codes, config)
    with open(savePath, "w") as f:
        json.dump({
            "result": [r.toDict() for r in lerResults],
            "graph_id": [code.codeId for code in codes],
            "config": asdict(decoderConfig),
        }, f, indent=4, sort_keys=True)
    print(savePath)


if __name__ == "__main__":
    main()


# uv run scripts/getLERforDataset.py examples/LERconf.json --output datasets/task3 --codepath datasets/task3/codes.json
# uv run scripts/getLERforDataset.py examples/LERconf.json --output datasets/task2 --codepath datasets/task2/dataset.json
# uv run scripts/getLERforDataset.py examples/LERconf.json --output datasets/task1 --codepath datasets/task1/dataset.json
