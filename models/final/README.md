# Final fitted models

These model files reproduce the frozen Task 2 and Task 3 predictions bundled under `datasets/`.

```bash
python scripts/evaluateSavedModels.py
```

## Task 2

Each sequential fold has its own directory:

```text
task2/foldC   train A+B, test C
task2/foldD   train A+B+C, test D
task2/foldE   train A+B+C+D, test E
```

Every fold contains the exact XGBoost model, PW2-XGBoost model, chain-complex GP state and four DPBR pathway-prior models.

## Task 3 replay

`task3/replay` contains the fitted models used for the 192-code historical-training to 336-code replay-test comparison. The matching arrays are `datasets/task3/trainingData.npz` and `datasets/task3/replayData.npz`.

The stored DPBR model is the frozen 288-code deployment fit used by both Task 2 and Task 3. `datasets/task2/dpbrTrainingData.npz` contains its exact training features and pathway targets, so `scripts/trainDpbr.py` can recreate its predictions.

## Task 3 prospective

`task3/prospective/sdmix4.joblib` is the operational SDMix4 reconstruction trained on all 528 archived Task 2 codes. It reproduces the frozen selections for all 80 prospective pools. The per-candidate prospective decoder labels were not present in the archived handoff, so only model probabilities, selected IDs and supplied aggregate results are available.

`MODEL_INDEX.json` records the path and SHA-256 checksum of every fitted model file.
