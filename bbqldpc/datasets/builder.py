from __future__ import annotations
from pathlib import Path
from tqdm import tqdm
from typing import Any
from bbqldpc.datasets.candidates import removeGraphDuplicates, sampleCandidatePool
from bbqldpc.datasets.storage import saveDataset
from bbqldpc.decoder import evaluateLer
from bbqldpc.decoder import loadBpLsdDecoder
from bbqldpc.features import buildFeatureBundles
from bbqldpc.types import BuiltBbCode, DatasetConfig, FeatureBundle, LerResult


def constructCandidateDataset(config: DatasetConfig, graphDeduplicate: bool = True) -> list[BuiltBbCode]:
    codes = sampleCandidatePool(config.shapes, config.candidatesPerShape, config.supportWeight, config.allowedK, config.seed)
    return removeGraphDuplicates(codes) if graphDeduplicate else codes


def calculateDatasetFeatures(codes: list[BuiltBbCode]) -> list[FeatureBundle]:
    return buildFeatureBundles(codes)


def evaluateDatasetLer(codes: list[BuiltBbCode], config: DatasetConfig, decoderClass: type[Any] | None = None) -> list[LerResult]:
    if decoderClass is None:
        decoderClass = loadBpLsdDecoder(wheelPath=config.wheelPath)[0]
    return [evaluateLer(code, config.decoderConfig, wheelPath=config.wheelPath, decoderClass=decoderClass) for code in tqdm(codes)]


def buildDataset(config: DatasetConfig, outputDirectory: Path, graphDeduplicate: bool = True) -> tuple[Path, Path]:
    codes = constructCandidateDataset(config, graphDeduplicate)
    featureBundles = calculateDatasetFeatures(codes)
    lerResults: list[LerResult | None] = evaluateDatasetLer(codes, config) if config.includeLer else [None] * len(codes)
    return saveDataset(outputDirectory, codes, featureBundles, lerResults)
