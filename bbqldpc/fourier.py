from __future__ import annotations
import hashlib
from collections.abc import Sequence
import numpy as np
from bbqldpc.groups import canonicalPair
from bbqldpc.types import Automorphism, Point


def supportFourierTransform(ell: int, m: int, support: Sequence[Point]) -> np.ndarray:
    indicator = np.zeros((ell, m), dtype=float)
    for x, y in support:
        indicator[x % ell, y % m] = 1.0
    return np.fft.fft2(indicator)


def cleanRound(values: np.ndarray, decimals: int = 9) -> np.ndarray:
    output = np.round(np.asarray(values), decimals)
    output[np.abs(output) < 0.5 * 10 ** (-decimals)] = 0.0
    return output


def invariantPowerVector(ell: int, m: int, aSupport: Sequence[Point], bSupport: Sequence[Point], automorphisms: Sequence[Automorphism] | None = None, decimals: int = 9) -> np.ndarray:
    canonicalA, canonicalB = canonicalPair(ell, m, aSupport, bSupport, automorphisms)
    powerA = np.abs(supportFourierTransform(ell, m, canonicalA)) ** 2
    powerB = np.abs(supportFourierTransform(ell, m, canonicalB)) ** 2
    return cleanRound(np.concatenate([powerA.ravel(), powerB.ravel()]), decimals)


def invariantPowerMultiset(ell: int, m: int, aSupport: Sequence[Point], bSupport: Sequence[Point], decimals: int = 8) -> np.ndarray:
    powerA = np.abs(supportFourierTransform(ell, m, aSupport)) ** 2
    powerB = np.abs(supportFourierTransform(ell, m, bSupport)) ** 2
    rows = cleanRound(np.column_stack([(powerA + powerB).ravel(), np.abs(powerA - powerB).ravel(), (powerA * powerB).ravel()]), decimals)
    order = np.lexsort((rows[:, 2], rows[:, 1], rows[:, 0]))
    return rows[order]


def extractCrossTokens(ell: int, m: int, aSupport: Sequence[Point], bSupport: Sequence[Point], automorphisms: Sequence[Automorphism] | None = None) -> np.ndarray:
    canonicalA, canonicalB = canonicalPair(ell, m, aSupport, bSupport, automorphisms)
    transformA = supportFourierTransform(ell, m, canonicalA)
    transformB = supportFourierTransform(ell, m, canonicalB)
    powerA = np.abs(transformA) ** 2
    powerB = np.abs(transformB) ** 2
    crossSpectrum = transformA * np.conjugate(transformB)
    return np.column_stack([(powerA / 9.0).ravel(), (powerB / 9.0).ravel(), ((powerA + powerB) / 18.0).ravel(), (np.abs(powerA - powerB) / 9.0).ravel(), (crossSpectrum.real / 9.0).ravel(), (crossSpectrum.imag / 9.0).ravel(), (np.abs(crossSpectrum) / 9.0).ravel()]).astype(np.float32)


def invariantCrossVector(ell: int, m: int, aSupport: Sequence[Point], bSupport: Sequence[Point], automorphisms: Sequence[Automorphism] | None = None, decimals: int = 9) -> np.ndarray:
    canonicalA, canonicalB = canonicalPair(ell, m, aSupport, bSupport, automorphisms)
    crossSpectrum = supportFourierTransform(ell, m, canonicalA) * np.conjugate(supportFourierTransform(ell, m, canonicalB))
    return cleanRound(np.concatenate([crossSpectrum.real.ravel(), crossSpectrum.imag.ravel()]), decimals)


def autoBispectrum(ell: int, m: int, support: Sequence[Point]) -> np.ndarray:
    transform = supportFourierTransform(ell, m, support)
    characters = [(u, v) for u in range(ell) for v in range(m)]
    output = np.empty((len(characters), len(characters)), dtype=np.complex128)
    for firstIndex, (firstU, firstV) in enumerate(characters):
        for secondIndex, (secondU, secondV) in enumerate(characters):
            output[firstIndex, secondIndex] = transform[firstU, firstV] * transform[secondU, secondV] * np.conjugate(transform[(firstU + secondU) % ell, (firstV + secondV) % m])
    return output


def invariantBispectrumVector(ell: int, m: int, aSupport: Sequence[Point], bSupport: Sequence[Point], automorphisms: Sequence[Automorphism] | None = None, decimals: int = 8) -> np.ndarray:
    canonicalA, canonicalB = canonicalPair(ell, m, aSupport, bSupport, automorphisms)
    bispectrumA = autoBispectrum(ell, m, canonicalA).ravel()
    bispectrumB = autoBispectrum(ell, m, canonicalB).ravel()
    sumBlock = bispectrumA + bispectrumB
    differenceBlock = np.abs(bispectrumA - bispectrumB)
    productBlock = bispectrumA * bispectrumB
    return cleanRound(np.concatenate([sumBlock.real, sumBlock.imag, differenceBlock.real, productBlock.real, productBlock.imag]), decimals)

def mixedDifferenceCounts(ell: int, m: int, aSupport: Sequence[Point], bSupport: Sequence[Point]) -> np.ndarray:
    counts = np.zeros((ell, m), dtype=np.int64)
    for ax, ay in aSupport:
        for bx, by in bSupport:
            counts[(ax - bx) % ell, (ay - by) % m] += 1
    return counts


def crossCorrelationFromSpectrum(ell: int, m: int, aSupport: Sequence[Point], bSupport: Sequence[Point]) -> np.ndarray:
    transformA = supportFourierTransform(ell, m, aSupport)
    transformB = supportFourierTransform(ell, m, bSupport)
    return cleanRound(np.fft.ifft2(transformA * np.conjugate(transformB)).real, 9)


def colouredSecondOrderMatrix(ell: int, m: int, aSupport: Sequence[Point], bSupport: Sequence[Point]) -> np.ndarray:
    transformA = supportFourierTransform(ell, m, aSupport)
    transformB = supportFourierTransform(ell, m, bSupport)
    output = np.empty((ell, m, 2, 2), dtype=np.complex128)
    output[:, :, 0, 0] = transformA * np.conjugate(transformA)
    output[:, :, 0, 1] = transformA * np.conjugate(transformB)
    output[:, :, 1, 0] = transformB * np.conjugate(transformA)
    output[:, :, 1, 1] = transformB * np.conjugate(transformB)
    return output

def vectorDigest(vector: np.ndarray, decimals: int = 9) -> str:
    values = cleanRound(np.asarray(vector), decimals).astype("<f8", copy=False)
    return hashlib.sha256(values.tobytes()).hexdigest()
