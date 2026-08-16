
from pathlib import Path
import numpy as np
from bbqldpc import BbCodeSpec, buildBbCode

from bbqldpc.features import buildFeatureBundles, featureRegistry, stackFixedFeatures
from bbqldpc.fourier import invariantBispectrumVector, invariantCrossVector, invariantPowerMultiset, invariantPowerVector, supportFourierTransform, vectorDigest

from bbqldpc.landmarks import LandmarkTransform

# codes
leftCode = buildBbCode(BbCodeSpec(9, 4, ((0, 0), (1, 0), (2, 1)), ((0, 0), (1, 0), (2, 2)), name="pair31"))
rightCode = buildBbCode(BbCodeSpec(9, 4, ((0, 0), (1, 0), (2, 1)), ((0, 0), (1, 0), (8, 2)), name="pair37"))

# third code for fitting a transform
thirdCode = buildBbCode(BbCodeSpec(9, 4, ((0, 0), (1, 1), (3, 0)), ((0, 0), (2, 0), (4, 1)), name="third"))

#  Fourier transform of left support
leftTransform = supportFourierTransform(leftCode.spec.ell, leftCode.spec.m, leftCode.spec.aSupport)

# transform dimensions and zero^th frequency value
print("support transform:", leftTransform.shape, leftTransform[0, 0])

# power spectrum vectors
leftPower = invariantPowerVector(leftCode.spec.ell, leftCode.spec.m, leftCode.spec.aSupport, leftCode.spec.bSupport)
rightPower = invariantPowerVector(rightCode.spec.ell, rightCode.spec.m, rightCode.spec.aSupport, rightCode.spec.bSupport)

# compare power vectors
print("same power vector:", np.array_equal(leftPower, rightPower))

# unordered power summaries
leftPowerMultiset = invariantPowerMultiset(leftCode.spec.ell, leftCode.spec.m, leftCode.spec.aSupport, leftCode.spec.bSupport)
rightPowerMultiset = invariantPowerMultiset(rightCode.spec.ell, rightCode.spec.m, rightCode.spec.aSupport, rightCode.spec.bSupport)

# matching power multisets
print("same power multiset:", np.array_equal(leftPowerMultiset, rightPowerMultiset))

# common-frame cross-spectrum vector
leftCross = invariantCrossVector(leftCode.spec.ell, leftCode.spec.m, leftCode.spec.aSupport, leftCode.spec.bSupport)
rightCross = invariantCrossVector(rightCode.spec.ell, rightCode.spec.m, rightCode.spec.aSupport, rightCode.spec.bSupport)

# relative-phase separation
print("same cross spectrum:", np.array_equal(leftCross, rightCross))

# third-order representations
leftBispectrum = invariantBispectrumVector(leftCode.spec.ell, leftCode.spec.m, leftCode.spec.aSupport, leftCode.spec.bSupport)
rightBispectrum = invariantBispectrumVector(rightCode.spec.ell, rightCode.spec.m, rightCode.spec.aSupport, rightCode.spec.bSupport)

# bispectral separation 
print("bispectrum:", leftBispectrum.shape, np.array_equal(leftBispectrum, rightBispectrum))

# all standard feature blocks for the three codes
bundles = buildFeatureBundles([leftCode, rightCode, thirdCode])

print("feature registry:", featureRegistry.names())

registeredBlocks = featureRegistry.calculateMany(["exact", "crossSummary", "crossTokens"], leftCode)

# feature dimensions
print("registered dimensions:", {name: values.shape for name, values in registeredBlocks.items()})

# feature matrix for ordinary ML models
fixedMatrix = stackFixedFeatures(bundles, ["exact", "crossSummary"])

# matrix dimensions for all  three codes
print("fixed matrix:", fixedMatrix.shape)

# exact features tied for the collision pair
print("same exact features:", np.array_equal(bundles[0].exactFeatures, bundles[1].exactFeatures))

# cross-summary features for the pair
print("same cross summaries:", np.array_equal(bundles[0].crossSummaryFeatures, bundles[1].crossSummaryFeatures))
