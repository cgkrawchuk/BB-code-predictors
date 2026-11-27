from __future__ import annotations
import math
from collections.abc import Callable, Iterable, Hashable
import numpy as np
import pickle
from pathlib import Path

from bbqldpc.chain import extractThreeViewChainFeatures
from bbqldpc.fourier import extractCrossTokens, invariantPowerMultiset
from bbqldpc.groups import invariantFactors, canonicalPair, mapSupportsToSortedFactors
from bbqldpc.tanner import countShortCycles, fastTannerSpectrum
from bbqldpc.types import BuiltBbCode, FeatureBundle
from bbqldpc.expansion import extractExpansion18Features
from bbqldpc.pseudoweight import extractPw2Features
from task1_core import canonical_cross_signature, build_recipe_records, exact_graph_classes, ADVERSARIAL_SHAPES, ADVERSARIAL_SHAPES_BY_N
from bbqldpc.tanner import buildTypedTannerGraph, wlHash
from bbqldpc.discrimination import getXzWl2Histogram

# record fixed length items so we can extract specific data from the features later
FIXED_LENGTHS = {
    "distributionStats": 9,
    "cycleFeatures": 4,
    "powerFeatures": 27,
    "tannerFeatures": 29,
    "scalarFeatures": 12,
    "exactFeatures": 68, # power + tanner + scalar,
    "dpbrFixed": 7,
}

def distributionStats(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    quantiles = np.quantile(array, [0.10, 0.25, 0.50, 0.75, 0.90], axis=0)
    return np.concatenate([array.mean(axis=0), array.std(axis=0), array.min(axis=0), array.max(axis=0), *quantiles])


def canonicalCyclePairs(cycles: tuple[int, int, int, int] | list[int]) -> tuple[tuple[int, int], tuple[int, int]]:
    values = list(map(int, cycles))
    if len(values) != 4:
        raise ValueError("cycles must contain x4, x6, z4 and z6")
    ordered = sorted(((values[0], values[1]), (values[2], values[3])))
    return ordered[0], ordered[1]


def calculateCycleFeatures(code: BuiltBbCode) -> np.ndarray:
    xCycles = countShortCycles(code.hx)
    zCycles = countShortCycles(code.hz)
    cyclePairs = canonicalCyclePairs((*xCycles, *zCycles))
    groupOrder = code.spec.ell * code.spec.m
    cycleValues = np.asarray([value for pair in cyclePairs for value in pair], dtype=float)
    return np.log1p(cycleValues) / math.log1p(max(2, groupOrder ** 3))


def calculatePowerFeatures(code: BuiltBbCode) -> np.ndarray:
    powerRows = invariantPowerMultiset(code.spec.ell, code.spec.m, code.spec.aSupport, code.spec.bSupport).astype(float)
    powerRows[:, 0] /= 18.0
    powerRows[:, 1] /= 9.0
    powerRows[:, 2] /= 81.0
    return distributionStats(powerRows)


def calculateTannerSpectrumFeatures(code: BuiltBbCode) -> np.ndarray:
    spectrum = fastTannerSpectrum(code.hx, code.hz).astype(float) / 6.0
    spectrumRows = np.column_stack([spectrum, np.abs(spectrum), spectrum ** 2])
    nearZero = np.asarray([np.mean(np.abs(spectrum) < 1e-8), np.mean(np.abs(spectrum) < 0.05)], dtype=float)
    return np.concatenate([distributionStats(spectrumRows), nearZero])


def extractScalarFeatures(code: BuiltBbCode) -> np.ndarray:
    groupOrder = code.spec.ell * code.spec.m
    firstFactor, secondFactor = invariantFactors(code.spec.ell, code.spec.m)
    rawCycles = [*countShortCycles(code.hx), *countShortCycles(code.hz)]  # lifted-product cycle reference: https://arxiv.org/abs/2607.13666
    cyclePairs = canonicalCyclePairs(rawCycles)
    cycleValues = np.asarray([value for pair in cyclePairs for value in pair], dtype=float)
    return np.asarray([
        math.log(2 * groupOrder),
        math.log1p(code.k),
        code.k / (2 * groupOrder),
        math.log1p(firstFactor),
        math.log1p(secondFactor),
        firstFactor / secondFactor,
        float(firstFactor == 1),
        math.log1p(groupOrder),
        *list(np.log1p(cycleValues) / math.log1p(max(2, groupOrder ** 3)))
    ], dtype=float)


def extractExactFeatures(code: BuiltBbCode) -> np.ndarray:
    return np.concatenate([extractScalarFeatures(code), calculatePowerFeatures(code), calculateTannerSpectrumFeatures(code)]).astype(np.float32)


def decompExactFeatures(exactFeatures: np.ndArray) -> dict[str, np.ndarray]:
    assert exactFeatures.shape[0] == FIXED_LENGTHS["exactFeatures"], f"Expected feature length {FIXED_LENGTHS['exactFeatures']} but got {exactFeatures.shape[0]}"
    return {
        "scalarFeatures": exactFeatures[:FIXED_LENGTHS["scalarFeatures"]],
        "powerFeatures": exactFeatures[FIXED_LENGTHS["scalarFeatures"]:FIXED_LENGTHS["scalarFeatures"] + FIXED_LENGTHS["powerFeatures"]],
        "tannerFeatures": exactFeatures[FIXED_LENGTHS["powerFeatures"]:],
    }


def extractDpbrFeatures(code: BuiltBbCode) -> np.ndarray:
    firstFactor, secondFactor = invariantFactors(code.spec.ell, code.spec.m)
    indicatorA = np.zeros(code.spec.shape, dtype=float)
    indicatorB = np.zeros(code.spec.shape, dtype=float)
    for x, y in code.spec.aSupport:
        indicatorA[x % code.spec.ell, y % code.spec.m] = 1.0
    for x, y in code.spec.bSupport:
        indicatorB[x % code.spec.ell, y % code.spec.m] = 1.0
    powerA = np.abs(np.fft.fft2(indicatorA)) ** 2
    powerB = np.abs(np.fft.fft2(indicatorB)) ** 2
    values = [math.log1p(code.n), float(code.k), code.k / code.n, float(firstFactor), float(secondFactor)]
    values.extend([float(countShortCycles(code.hx)[0]), float(countShortCycles(code.hz)[0])])
    for block in (powerA, powerB, np.minimum(powerA, powerB), np.maximum(powerA, powerB)):
        values.extend([float(np.mean(block)), float(np.std(block)), float(np.min(block)), float(np.max(block)), *[float(value) for value in np.quantile(block, [0.10, 0.25, 0.50, 0.75, 0.90])]])
    for checkMatrix in (code.hx, code.hz):
        singularValues = np.linalg.svd(checkMatrix.astype(float), compute_uv=False)
        values.extend([float(np.mean(singularValues)), float(np.std(singularValues)), float(np.min(singularValues)), float(np.max(singularValues)), *[float(value) for value in np.quantile(singularValues, [0.10, 0.25, 0.50, 0.75, 0.90])]])
    return np.asarray(values, dtype=np.float32)


def decompDpbrFeatures(features: np.ndArray) -> dict[str, np.ndarray]:
    d = FIXED_LENGTHS["distributionStats"]
    f = FIXED_LENGTHS['dpbrFixed']
    assert features.shape[0] == d * 6 + f, f"Expected feature size {d * 6 + f} but got {features.shape[0]}"
    decomp = {"fixedStats": features[:f]}
    decomp.update({
        name: features[f + d * i:f + d * (i + 1)]
        for i, name in enumerate([
            "powerA", "powerB", "minAB", "maxAB", "Hx", "Hz"
        ])
    })
    return decomp


def extractCrossSummaryFeatures(code: BuiltBbCode, exactFeatures: np.ndarray | None = None, crossTokens: np.ndarray | None = None) -> np.ndarray:
    exactBlock = extractExactFeatures(code) if exactFeatures is None else np.asarray(exactFeatures)
    tokenBlock = extractCrossTokens(code.spec.ell, code.spec.m, code.spec.aSupport, code.spec.bSupport) if crossTokens is None else np.asarray(crossTokens)
    covariance = np.cov(tokenBlock, rowvar=False, ddof=0)
    return np.concatenate([exactBlock, distributionStats(tokenBlock), covariance[np.triu_indices(tokenBlock.shape[1])]]).astype(np.float32)


def extractCrossTokenFeatures(code: BuiltBbCode, crossTokens: np.ndarray | None = None) -> np.ndarray:
    tokenBlock = extractCrossTokens(code.spec.ell, code.spec.m, code.spec.aSupport, code.spec.bSupport) if crossTokens is None else np.asarray(crossTokens)
    return distributionStats(tokenBlock)


CACHE_PATH = Path("./temp/graphOrbitCache_v2.pkl")
cachedGraphOrbitFeatures = {}


def _getCohortDetails(cohortKey: Hashable, supportWeight: int, order: int, cache_path: Path):
    recipes = build_recipe_records(
        support_weight=supportWeight,
        shapes=ADVERSARIAL_SHAPES_BY_N[order],
        cohort_prefix=str(order),
    )
    classes, checks = exact_graph_classes(recipes, "xSpectrumFeatureGeneration")

    cross_cache: dict[tuple[Any, ...], tuple[int, ...]] = {}
    for graph_class in classes:
        cross_values: list[tuple[int, ...]] = []
        for member in graph_class.members:
            recipe = recipes[member]
            key = (recipe.shape, recipe.a, recipe.b)
            if key not in cross_cache:
                cross_cache[key] = canonical_cross_signature(recipe.shape, recipe.a, recipe.b)
            cross_values.append(cross_cache[key])
        graph_class.cross_signature = min(cross_values)
    
    cachedGraphOrbitFeatures[cohortKey] = (recipes, classes, checks)
    cache_path.parent.mkdir(exist_ok=True, parents=True)
    with open(cache_path, "wb") as f:
        pickle.dump(cachedGraphOrbitFeatures, f)


def extractCrossSpectrumFeatures(code: BuiltBbCode, cache_path: Path = CACHE_PATH) -> np.ndarray:
    if cache_path.exists() and len(cachedGraphOrbitFeatures) == 0:
        with open(cache_path, "rb") as f:
            try:
                cachedGraphOrbitFeatures.update(pickle.load(f))
            except Exception as e:
                print("Couldn't load cached graph orbits:", e)

    supportWeight = len(code.spec.aSupport)
    order = code.spec.ell * code.spec.m
    cohortKey = supportWeight, order
    assert supportWeight in [3, 4], "Only doing graph orbits for fixed shapes at fixed weights"

    if cohortKey not in cachedGraphOrbitFeatures:
        _getCohortDetails(cohortKey, supportWeight, order)

    recipes, classes, checks = cachedGraphOrbitFeatures[cohortKey]

    # Find the recipe index, then find which graph class that is in
    # If ell == m we need to check both...
    indices = []
    for (ell, m, aSupport, bSupport) in list(set([
        (code.spec.ell, code.spec.m, code.canonicalPair[0], code.canonicalPair[1]),
        mapSupportsToSortedFactors(code.spec.ell, code.spec.m, code.canonicalPair[0], code.canonicalPair[1])
    ])):
        indices.extend([
            i
            for i, recipe in enumerate(recipes)
            if recipe.shape[0] == ell and recipe.shape[1] == m and aSupport == recipe.a and bSupport == recipe.b
        ])

    if len(indices) < 1:
        print(f"Missing recipe for {code.spec}")
        return None
    if len(indices) > 1:
        print("More than 1 matching recipe. Something strange is afoot.", code.spec)

    index = indices[0]
    sigs = []
    for graph_class in classes:
        if index in graph_class.members:
            sigs.append(graph_class.cross_signature)

    return None if len(sigs) == 0 else np.array(min(sigs))


def extractCrossTokenCovFeatures(code: BuiltBbCode, crossTokens: np.ndarray | None = None) -> np.ndarray:
    tokenBlock = extractCrossTokens(code.spec.ell, code.spec.m, code.spec.aSupport, code.spec.bSupport) if crossTokens is None else np.asarray(crossTokens)
    covariance = np.cov(tokenBlock, rowvar=False, ddof=0)
    return covariance[np.triu_indices(tokenBlock.shape[1])]


def extractFeatureBundle(code: BuiltBbCode) -> FeatureBundle:
    exactFeatures = extractExactFeatures(code)
    crossTokens = extractCrossTokens(code.spec.ell, code.spec.m, code.spec.aSupport, code.spec.bSupport)
    crossSummaryFeatures = extractCrossSummaryFeatures(code, exactFeatures, crossTokens)
    metadata = {"codeId": code.codeId, "shape": list(code.spec.shape), "n": code.n, "k": code.k}
    return FeatureBundle(exactFeatures, crossSummaryFeatures, crossTokens, metadata, extractDpbrFeatures(code))


def calculateWl1Features(code: BuiltBbCode) -> np.ndarray:
    graph = buildTypedTannerGraph(code.hx, code.hz)
    return np.array([wlHash(graph)], dtype=object)


FeatureCalculator = Callable[[BuiltBbCode], np.ndarray]


class FeatureRegistry:
    def __init__(self) -> None:
        self.calculators: dict[str, FeatureCalculator] = {}

    def register(self, name: str, calculator: FeatureCalculator) -> None:
        self.calculators[name] = calculator

    def calculate(self, name: str, code: BuiltBbCode) -> np.ndarray:
        if name not in self.calculators:
            raise KeyError(f"unknown feature block {name}")
        return self.calculators[name](code)

    def calculateMany(self, names: tuple[str, ...] | list[str], code: BuiltBbCode) -> dict[str, np.ndarray]:
        return {name: self.calculate(name, code) for name in names}

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self.calculators))


featureRegistry = FeatureRegistry()
featureRegistry.register("dpbr", extractDpbrFeatures)
featureRegistry.register("scalar", extractScalarFeatures)
featureRegistry.register("tanner", calculateTannerSpectrumFeatures)
featureRegistry.register("wl1", calculateWl1Features)
featureRegistry.register("wl2", getXzWl2Histogram)
featureRegistry.register("power", calculatePowerFeatures)
featureRegistry.register("XTokenDist", extractCrossTokenFeatures)
featureRegistry.register("GraphOrbitXspectrum", extractCrossSpectrumFeatures)
featureRegistry.register("XTokenCov", extractCrossTokenCovFeatures)
featureRegistry.register("exact", extractExactFeatures)
featureRegistry.register("crossSummary", extractCrossSummaryFeatures)
featureRegistry.register("crossTokens", lambda code: extractCrossTokens(code.spec.ell, code.spec.m, code.spec.aSupport, code.spec.bSupport))
featureRegistry.register("pw2", extractPw2Features)
featureRegistry.register("expansion18", extractExpansion18Features)
featureRegistry.register("chain", extractThreeViewChainFeatures)


def buildFeatureBundles(codes: Iterable[BuiltBbCode]) -> list[FeatureBundle]:
    return [extractFeatureBundle(code) for code in codes]


def stackFixedFeatures(bundles: list[FeatureBundle], featureNames: tuple[str, ...] | list[str]) -> np.ndarray:
    rows = []
    for bundle in bundles:
        blocks = bundle.fixedBlocks()
        missing = [name for name in featureNames if name not in blocks]
        if missing:
            raise KeyError(f"variable or unknown feature blocks cannot be stacked: {missing}")
        rows.append(np.concatenate([blocks[name] for name in featureNames]))
    return np.stack(rows)
