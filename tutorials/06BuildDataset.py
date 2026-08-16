
import json
from pathlib import Path
import numpy as np

from bbqldpc import DatasetConfig
from bbqldpc.datasets.builder import buildDataset, calculateDatasetFeatures, constructCandidateDataset
from bbqldpc.datasets.candidates import removeGraphDuplicates, sampleCandidatePool
from bbqldpc.datasets.storage import loadFeatureBundles

# collection of candidates from two shapes
rawCodes = sampleCandidatePool([(5, 3), (7, 3)], candidatesPerShape=4, allowedK=(2, 4, 6, 8, 10, 12), seed=21)

# exact Tanner-graph deduplication
uniqueCodes = removeGraphDuplicates(rawCodes)

# count before and after deduplication
print("candidate counts:", len(rawCodes), len(uniqueCodes))

# parameters of first several candidates
print("candidate examples:", [(code.spec.shape, code.k, code.codeId[:8]) for code in uniqueCodes[:4]])

# feature-only dataset 
config = DatasetConfig(shapes=((5, 3),), candidatesPerShape=3, supportWeight=3, allowedK=(2, 4, 6, 8), seed=22, includeLer=False)
codes = constructCandidateDataset(config)
bundles = calculateDatasetFeatures(codes)

# feature dimensions
print("in-memory features:", len(bundles), bundles[0].exactFeatures.shape, bundles[0].crossSummaryFeatures.shape, bundles[0].crossTokens.shape)


outputDirectory = Path("tutorialOutput/tutorial06Dataset")
# full feature-only dataset build
manifestPath, featurePath = buildDataset(config, outputDirectory)
manifest = json.loads(manifestPath.read_text())

#  summary
print("saved manifest:", len(manifest["codes"]), manifest["features"])

# reconstructed feature bundles
loadedBundles = loadFeatureBundles(featurePath, metadata=[{"codeId": code["codeId"]} for code in manifest["codes"]])

# feature count and metadata
print("loaded bundles:", len(loadedBundles), loadedBundles[0].metadata)

archive = np.load(featurePath)

# stored array shapes
print("archive shapes:", {name: archive[name].shape for name in ("exact", "crossSummary", "crossTokens", "tokenOffsets")})
