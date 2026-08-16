# code construction
from bbqldpc import BbCodeSpec, buildBbCode
from bbqldpc.distance import bruteComponentDistance, componentDistanceMilp, componentDistanceMitm, minimumWeightLogicalCountMitm
from bbqldpc.logicalCounts import fullMinimumPauliLogicalCount

# small code for distance checking
smallCode = buildBbCode(BbCodeSpec(3, 3, ((0, 0), (0, 2), (1, 1)), ((0, 1), (1, 2), (2, 0)), name="small"))


smallBruteDistance = bruteComponentDistance(smallCode.hz, smallCode.hx)
smallMitmDistance = componentDistanceMitm(smallCode.hz, smallCode.hx, maxWeight=8)
smallMilpDistance = componentDistanceMilp(smallCode.hz, smallCode.hx)

# check the three exact methods all equal
print("small-code distance:", smallBruteDistance, smallMitmDistance["distance"], smallMilpDistance.distance)

# number of logical cosets checked by MILP
print("small-code logical cosets:", smallMilpDistance.logicalQubits, len(smallMilpDistance.cosets))

# known distance-six cyclic BB code
code = buildBbCode(BbCodeSpec(21, 1, ((0, 0), (1, 0), (5, 0)), ((0, 0), (1, 0), (8, 0)), name="gate2Pair18"))

# x-component distance search up to weight eight
xDistance = componentDistanceMitm(code.hz, code.hx, maxWeight=8)

# z-component distance search up to weight eight
zDistance = componentDistanceMitm(code.hx, code.hz, maxWeight=8)

# exact distance witnesses
print("distance-six code:", xDistance, zDistance)

# minimum-weight X logical supports
xMinimumCount = minimumWeightLogicalCountMitm(code.hz, code.hx, distance=6)

# minimum-weight Z logical supports
zMinimumCount = minimumWeightLogicalCountMitm(code.hx, code.hz, distance=6)

# component support counts
print("component minimum-logical counts:", xMinimumCount, zMinimumCount)

# full X, Y and Z Pauli multiplicity
fullCount = fullMinimumPauliLogicalCount(code.hx, code.hz, distance=6, certifiedLowerBound=6)

# compact multiplicity summary
print("full minimum-Pauli summary:", {key: value for key, value in fullCount.items() if not key.endswith("Supports")})
