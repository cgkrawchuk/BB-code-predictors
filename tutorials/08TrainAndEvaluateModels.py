
from itertools import combinations
from pathlib import Path
import numpy as np
from bbqldpc.datasets.candidates import sampleCandidatePool
from bbqldpc.evaluation import abstractGroupKey, leaveOneGroupOut, pairDirectionAccuracy, safeSpearman, shapeGroupKey, topRecall, withinGroupRankTarget
from bbqldpc.features import buildFeatureBundles, stackFixedFeatures
from bbqldpc.models import BasePredictor, FeatureModel, RidgePredictor, blendRanks, buildPredictor, fixedFeatureTransform

# two candidate groups
codes = sampleCandidatePool([(5, 3), (7, 3)], candidatesPerShape=10, allowedK=(2, 4, 6, 8, 10, 12), seed=31)
bundles = buildFeatureBundles(codes)

# fixed model matrix
featureMatrix = stackFixedFeatures(bundles, ["exact", "crossSummary"])

# group labels 
print("abstract groups:", sorted({abstractGroupKey(code) for code in codes}))

groups = np.asarray([shapeGroupKey(code) for code in codes])

# target
rawScore = 0.7 * featureMatrix[:, 0] + 0.3 * featureMatrix[:, -1]

# target scaled to LER range
toyLer = 0.05 + 0.35 * (rawScore - rawScore.min()) / max(np.ptp(rawScore), 1e-12)

# left out group folds
folds = leaveOneGroupOut(groups)

# first unseen shape split
trainIndices, testIndices, heldGroup = folds[0]

# ridge model 
ridge = buildPredictor("ridge", {"alpha": 10.0})
ridge.fit(featureMatrix[trainIndices], toyLer[trainIndices])
ridgePrediction = ridge.predict(featureMatrix[testIndices])

# rank correlation
print("held-out ridge:", heldGroup, safeSpearman(toyLer[testIndices], ridgePrediction), topRecall(toyLer[testIndices], ridgePrediction, fraction=0.2))

# kernel-ridge comparison
kernelRidge = buildPredictor("kernelRidge", {"alpha": 1.0, "gamma": 0.02})
kernelRidge.fit(featureMatrix[trainIndices], toyLer[trainIndices])

# kernel-ridge correlation
print("held-out kernel ridge:", safeSpearman(toyLer[testIndices], kernelRidge.predict(featureMatrix[testIndices])))

# gaussian-process comparison
process = buildPredictor("gaussianProcess")
process.fit(featureMatrix[trainIndices], toyLer[trainIndices])

print("held-out Gaussian process:", safeSpearman(toyLer[testIndices], process.predict(featureMatrix[testIndices])))

# XGBoost regressor
xgboostRegressor = buildPredictor("xgboostRegressor", {"n_estimators": 40, "max_depth": 2, "n_jobs": 2})
xgboostRegressor.fit(featureMatrix, toyLer)

# regression scores for all codes
regressionScores = xgboostRegressor.predict(featureMatrix)

# within-group rank targets
rankTarget = withinGroupRankTarget(toyLer, groups)

# XGBoost pairwise ranker
xgboostRanker = buildPredictor("xgboostRanker", {"n_estimators": 40, "max_depth": 2, "n_jobs": 2})
xgboostRanker.fit(featureMatrix, rankTarget, groups)

# ranking scores for all codes
rankerScores = xgboostRanker.predict(featureMatrix)

# equal mix regressor and ranker ranks
blendedScores = blendRanks([regressionScores, rankerScores], groups, weights=[0.5, 0.5])

# all pairs within shape
pairs = [(left, right) for left, right in combinations(range(len(codes)), 2) if groups[left] == groups[right]]

# pair-direction accuracy
print("pair direction accuracy:", pairDirectionAccuracy(toyLer, blendedScores, pairs, practicalMargin=0.03))

# add feature-model wrapper around bundles instead of matrices
bundleModel = FeatureModel(RidgePredictor(alpha=5.0), fixedFeatureTransform(("exact", "crossSummary")))
bundleModel.fit(bundles, toyLer)

# bundle-model predictions
print("feature-model predictions:", bundleModel.predict(bundles[:3]).round(4).tolist())

outputDirectory = Path("tutorialOutput/tutorial07")
outputDirectory.mkdir(parents=True, exist_ok=True)

# saved predictor
ridge.save(outputDirectory / "ridge.joblib")

# load predictor
loadedRidge = BasePredictor.load(outputDirectory / "ridge.joblib")

# check
print("saved model agrees:", np.allclose(ridge.predict(featureMatrix[testIndices]), loadedRidge.predict(featureMatrix[testIndices])))
