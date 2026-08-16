# benchmark datasets

The bundled datasets have separate roles. They should not be merged into one random-split benchmark.

## broadRanking

- **role:** full LER ranking
- **size:** 192 graph-distinct codes in 16 prediction-frozen group strata
- **labels:** 1,152 production BP-LSD trials per code at `p=0.07`
- **used for:** exact-prior, direct low-precision LER, rank-blend and DPBR comparisons
- **files:** `dataset.json`, `features.npz`, `outcomes.npz`, `priors.npz`, `evaluation.json`

The stored `dpbr` block is the validated 61-dimensional exact feature definition used by the frozen DPBR models. It is deliberately named separately from the package's newer general `exact` block.

## strictCollisions

- **role:** static blindspots, cross-spectrum discrimination and difficult-pair evaluation
- **size:** 14 prediction-frozen strict collision pairs
- **matching controls:** distance, full minimum-logical multiplicity, selected cycle counts, individual power spectra, Tanner spectrum and 1-WL
- **used for:** checking that individual powers tie, the cross-spectrum separates, and low-sample paired BP-LSD detects real effects and directions

This dataset contains both resolved effects and practical-null controls. Cross-spectrum separation is a structural result; it is not treated as a reliable LER-direction predictor.

## flagshipBlindspot

- **role:** compact trust-anchor example
- **pair:** 31/37, two `[[72,4,8]]` codes with equal minimum-Pauli multiplicity
- **used for:** demonstrating a conventional-feature blindspot and the production weight-3 decoder difference

## regeneration

The source specifications and frozen outcome arrays are under `configs/` and `sources/`. Rebuild the normalised dataset files with:

```bash
python scripts/buildBenchmarkDatasets.py --name all
```

The generated outputs in this repository were produced with that command. The source outcomes are the audited production runs; the constructor recomputes the BB codes and current feature blocks and checks the pair-level power/cross-spectrum conditions.
