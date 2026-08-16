# BB qLDPC discovery

Current repository is for constructing bivariate-bicycle codes, calculating exact and Fourier features, generating BP-LSD logical-error labels, and ranking candidate codes.

## setup

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools
python -m pip install -e 
```

On macOS, XGBoost also needs OpenMP:

```bash
brew install libomp
```

## useful scripts

```bash
python scripts/analyseCode.py examples/strictPair31.json --maxDistance 8
python scripts/buildBenchmarkDatasets.py --name all
python scripts/evaluateBroadRanking.py
python scripts/evaluateCollisions.py
python scripts/predictCandidates.py examples/candidates.json --output predictions.json
python scripts/predictDpbr.py examples/candidates.json examples/dpbrCounts.json --output dpbrPredictions.json
python scripts/smokeRun.py
```

For new candidate generation or BP-LSD labels, use the generic dataset builder:

```bash
python scripts/buildDataset.py examples/tinyLabelledDataset.json --output data/labelled
python scripts/trainModel.py data/labelled --model xgboostRegressor --features exact --target ler --output models/ler.joblib
python scripts/trainDpbr.py datasets/broadRanking --output models/dpbr
```

### current predictors 

- **exact XGBoost** - zero-decoder-cost structural prior
- **direct low-precision BP-LSD ranking** - strongest simple low-fidelity comparator
- **DPBR** - updates separate priors for fallback entry, failure after fallback and BP-converged failure, then recombines them through `p_L = f q + (1-f)b`
- **cross-spectrum** - structural discriminator for individual-power collisions; retained as mathematics and a blindspot test, not as a universal LER predictor

## code organisation

- `bbqldpc/` - construction, algebra, features, decoder and models
- `bbqldpc/datasets/` - candidate generation and dataset storage
- `datasets/` - generated broad-ranking, strict-collision and blindspot benchmarks
- `scripts/` - does what it says
- `tutorials/` -  small walkthroughs of the main library functions
- `examples/` - sample candidate and dataset inputs

## tutorials

Run the examples below to see what the main functions are

```bash
python tutorials/01BuildCode.py
python tutorials/02InspectTannerGraph.py
python tutorials/03FourierAndFeatures.py
python tutorials/04DistanceAndLogicals.py
python tutorials/05RunBpLsd.py
python tutorials/06BuildDataset.py
python tutorials/07BuildLabelledDataset.py
python tutorials/08TrainAndEvaluateModels.py
python tutorials/09UseFrozenPredictor.py
```



