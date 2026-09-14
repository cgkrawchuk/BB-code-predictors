#!/usr/bin/env python3
from __future__ import annotations
import argparse
import json
from pathlib import Path
from bbqldpc.datasets.builder import buildDataset
from bbqldpc.types import DatasetConfig, DecoderConfig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--output", required=True)
    parser.add_argument("--wheel")
    arguments = parser.parse_args()
    raw = json.loads(Path(arguments.config).read_text())
    decoderRaw = raw.get("decoder", {})
    decoderConfig = DecoderConfig(**decoderRaw)
    config = DatasetConfig(
        tuple(tuple(map(int, shape)) for shape in raw["shapes"]),
        int(raw["candidatesPerShape"]),
        int(raw.get("supportWeight", 3)),
        tuple(map(int, raw.get("allowedK", [4, 8, 12, 16]))),
        int(raw.get("seed", 20260814)),
        bool(raw.get("includeLer", False)),
        decoderConfig,
        Path(arguments.wheel) if arguments.wheel else None
    )
    manifestPath, featurePath = buildDataset(config, Path(arguments.output))
    print(manifestPath)
    print(featurePath)


if __name__ == "__main__":
    main()
