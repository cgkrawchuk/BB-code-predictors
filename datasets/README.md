# Final evaluation datasets

The final benchmarks are separated by task (so dont merge into a random code-level split)

Each record has identifiers, construction data, groups or splits, targets and arrays consumed by the selected models.

## task1

Structural discrimination of near-identical BB codes.

```text
335 graph-distinct pairs
265 exact graph-equivalent controls
14 strict pairs with paired decoder outcomes
```

Files:

```text
dataset.json       Code recipes, graph identities, pairs and locked aggregate results
predictions.npz    Pair-level decisions for the retained structural models
outcomes.npz       Paired common-noise outcomes for the effect-existence posterior
```

The graph-orbit cross-spectrum and coloured bispectrum use stored graph-class orbit (this needs to be improved ...). The X-Z overlap 2-WL entry is computed from one BB presentation.

## task2

General ranking on sequential whole-construction-group holdouts.

```text
528 codes total
336 held-out predictions
28 held-out groups
1,152 stored decoder trials per code
```

Files:

```text
dataset.json       Code recipes, A-E split and selected model registry
data.npz           Exact, PW2, chain and expansion inputs
predictions.npz    Frozen held-out predictions used by the comparison script
```

Mean within-group Spearman is the main metric

## task3

Selection of one best code from each candidate pool.
Note: SDMix4 trained on the task 2 dataset and evaluated on the prospective pools.
The other models are trained and evaluated on splits of the task 2 dataset as per splits in trainingData.npz.

```text
28 sequential replay pools
80 frozen prospective pools
12 candidates per prospective pool
```

Files:

```text
dataset.json             Selected model list
predictions.npz          inputs, scores and targets (evaluation)
prospectivePools.npz     Exact and expansion inputs for the 80 frozen training pools
prospectiveSummary.json  SDMix4 result
trainingData.npz         labelled training data for the 80 frozen pools
```

Exact-best hits are primary, regret is the secondary

## Build the final datasets

Validate datasets:

```bash
python scripts/buildBenchmarkDatasets.py --name all
```
