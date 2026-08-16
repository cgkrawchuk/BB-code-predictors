
import os
from pathlib import Path
from bbqldpc import BbCodeSpec, DecoderConfig, buildBbCode
from bbqldpc.decoder import buildRelabellingPolicies, evaluateFixedWeight, evaluateLer, loadBpLsdDecoder, sampleDepolarisingErrors, sampleFixedWeightErrors

# codes
leftCode = buildBbCode(BbCodeSpec(9, 4, ((0, 0), (1, 0), (2, 1)), ((0, 0), (1, 0), (2, 2)), name="pair31"))
rightCode = buildBbCode(BbCodeSpec(9, 4, ((0, 0), (1, 0), (2, 1)), ((0, 0), (1, 0), (8, 2)), name="pair37"))

wheelPath = Path(os.environ["BBQLDPC_WHEEL"]) if "BBQLDPC_WHEEL" in os.environ else None

# official BP-LSD class
BpLsdDecoder, decoderInfo = loadBpLsdDecoder(wheelPath=wheelPath)

# short depolarising stream
errorX, errorZ, depolarisingDigest = sampleDepolarisingErrors(leftCode.n, trials=64, physicalErrorRate=0.07, seed=11)

# sampled stream dimensions and identifier
print("depolarising stream:", errorX.shape, depolarisingDigest[:12])

# exact weight-three stream
fixedX, fixedZ, fixedDigest = sampleFixedWeightErrors(leftCode.n, trials=64, weight=3, seed=12)

#  physical weights
print("fixed weights:", sorted(set((fixedX | fixedZ).sum(axis=1).tolist())), fixedDigest[:12])

# two permitted Tanner labellings
policies = buildRelabellingPolicies(leftCode.n, policyCount=2, seed=13)

# policy names
print("policies:", [policy["name"] for policy in policies])

# sample simulation
config = DecoderConfig(physicalErrorRate=0.07, maxIterations=20, lsdOrder=0, trialsPerPolicy=64, policyCount=2, seed=14)

# shared error streams for a paired code comparison
errorStreams = [(errorX, errorZ), (errorX, errorZ)]

# production LER for the first code
leftResult = evaluateLer(leftCode, config, decoderClass=BpLsdDecoder, errorStreams=errorStreams, policies=policies)

# production LER for the second code on the same errors
rightResult = evaluateLer(rightCode, config, decoderClass=BpLsdDecoder, errorStreams=errorStreams, policies=policies)

#  result
print("paired LERs:", leftResult.ler, rightResult.ler, "gap", rightResult.ler - leftResult.ler)

# decoder-stages for first code
print("left stages:", {"fallback": leftResult.fallbackCount, "afterFallback": leftResult.failureAfterFallbackCount, "bpConverged": leftResult.failureBpConvergedCount})

# per-policy summaries
print("left policies:", leftResult.policyResults)

# fixed-weight test inside the distance-eight correction radius
fixedWeightResult = evaluateFixedWeight(leftCode, weight=3, config=config, decoderClass=BpLsdDecoder)

# fixed-weight conditional failure rate
print("weight-three result:", fixedWeightResult.failures, "/", fixedWeightResult.trials, "=", fixedWeightResult.ler)
