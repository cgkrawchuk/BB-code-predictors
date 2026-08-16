
import os
import json
from pathlib import Path
import numpy as np
from bbqldpc import DatasetConfig, DecoderConfig
from bbqldpc.datasets.builder import calculateDatasetFeatures, constructCandidateDataset, evaluateDatasetLer
from bbqldpc.datasets.storage import saveDataset

wheelPath = Path(os.environ["BBQLDPC_WHEEL"]) if "BBQLDPC_WHEEL" in os.environ else None

# tiny decoder run 
shortDecoder = DecoderConfig(physicalErrorRate=0.07, maxIterations=20, lsdOrder=0, trialsPerPolicy=8, policyCount=1, seed=41)

# three candidates with LER labels
config = DatasetConfig(shapes=((5, 3),), candidatesPerShape=3, supportWeight=3, allowedK=(2, 4, 6, 8), seed=42, includeLer=True, decoderConfig=shortDecoder, wheelPath=wheelPath)

# code construction
codes = constructCandidateDataset(config)
bundles = calculateDatasetFeatures(codes)

#  BP-LSD label generation
lerResults = evaluateDatasetLer(codes, config)

# label summary for each code
print("labelled codes:", [(code.k, result.failures, result.trials, round(result.ler, 4)) for code, result in zip(codes, lerResults)])

# decoder-stage information retained with each label
print("first label stages:", {"fallback": lerResults[0].fallbackCount, "afterFallback": lerResults[0].failureAfterFallbackCount, "bpConverged": lerResults[0].failureBpConvergedCount})

outputDirectory = Path("tutorialOutput/tutorial07LabelledDataset")
manifestPath, featurePath = saveDataset(outputDirectory, codes, bundles, lerResults)
manifest = json.loads(manifestPath.read_text())

# stored labels
print("manifest labels:", manifest["labels"])

archive = np.load(featurePath)

# labelled archive 
print("labelled archive arrays:", archive.files)

# failure-array shape by code, policy and trial
print("stored outcomes:", archive["outcomes"].shape)
