
import numpy as np
from bbqldpc import BbCodeSpec, buildBbCode
from bbqldpc.groups import groupAdd
from bbqldpc.tanner import adjacencySpectrum, bruteCycleCounts, buildTypedTannerGraph, countShortCycles, exactClosedWalkSignature, fastTannerSpectrum, graphsAreIsomorphic, wlHash

# code for checking the cycle formula by enumeration
smallCode = buildBbCode(BbCodeSpec(3, 3, ((0, 0), (0, 2), (1, 1)), ((0, 1), (1, 2), (2, 0)), name="small"))

# fast short-cycle counts
smallFastCycles = countShortCycles(smallCode.hx)

# direct graph enumeration of the cycles
smallBruteCycles = bruteCycleCounts(smallCode.hx)

# check equality of fast and brute calculations
print("small-code cycles:", smallFastCycles, smallBruteCycles)

# first strict collision code
leftCode = buildBbCode(BbCodeSpec(9, 4, ((0, 0), (1, 0), (2, 1)), ((0, 0), (1, 0), (2, 2)), name="pair31"))

# second strict collision code
rightCode = buildBbCode(BbCodeSpec(9, 4, ((0, 0), (1, 0), (2, 1)), ((0, 0), (1, 0), (8, 2)), name="pair37"))

# typed Tanner graphs
leftGraph = buildTypedTannerGraph(leftCode.hx, leftCode.hz)

# matching graph for the second code
rightGraph = buildTypedTannerGraph(rightCode.hx, rightCode.hz)

# graph data
print("left Tanner graph:", leftGraph.number_of_nodes(), "nodes,", leftGraph.number_of_edges(), "edges")

#  short-cycle counts
print("strict-pair cycles:", countShortCycles(leftCode.hx), countShortCycles(rightCode.hx))

# ordinary 1-WL hashes
print("same WL hash:", wlHash(leftGraph) == wlHash(rightGraph))

#  closed walk signature
print("same closed-walk signature:", exactClosedWalkSignature(leftCode.hx, leftCode.hz) == exactClosedWalkSignature(rightCode.hx, rightCode.hz))

# full adjacency spectra
leftSpectrum = adjacencySpectrum(leftGraph)

# spectrum for second graph
rightSpectrum = adjacencySpectrum(rightGraph)

#  check cospectral
print("same adjacency spectrum:", np.array_equal(leftSpectrum, rightSpectrum))

# faster spectrum from stacked incidence matrix
print("fast spectrum agrees:", np.allclose(fastTannerSpectrum(leftCode.hx, leftCode.hz), leftSpectrum))

# exact graph-isomorphism test
print("strict pair isomorphic:", graphsAreIsomorphic(leftGraph, rightGraph, allowCheckSwap=True))

# independent translations of the two supports
translatedA = tuple(groupAdd(point, (2, 1), 9, 4) for point in leftCode.spec.aSupport)

# separate translation for the second support
translatedB = tuple(groupAdd(point, (4, 2), 9, 4) for point in leftCode.spec.bSupport)

# equivalent after relabelling
translatedCode = buildBbCode(BbCodeSpec(9, 4, translatedA, translatedB, name="translatedPair31"))

# check identifier stable after allowed translation
print("same code id after translation:", translatedCode.codeId == leftCode.codeId)

# check Tanner isomorphism after translation
print("translated graph isomorphic:", graphsAreIsomorphic(leftGraph, buildTypedTannerGraph(translatedCode.hx, translatedCode.hz), allowCheckSwap=True))
