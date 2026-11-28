# Japan random forest

This package reruns the Japan magnitude-classification and feature-removal experiments. The 1978–2008 classification results are reported in Table 1. The 1978–2024 dataset supports the full-period Japan results.

## Included files

| File | Contents |
| --- | --- |
| [`code/run_rf.py`](code/run_rf.py) | Validates the data, fits the random forests, and reports classification accuracy, feature rankings and feature-removal results. |
| [`code/requirements.txt`](code/requirements.txt) | Version-pinned NumPy, pandas, scikit-learn, SciPy and joblib dependencies. |
| [`code/LICENSE`](code/LICENSE) | MIT licence for the random-forest code. |
| [`results/data/japan_1978_2008.csv`](results/data/japan_1978_2008.csv) | Processed features and binary labels for 3,872 Japan samples. |
| [`results/data/japan_1978_2024.csv`](results/data/japan_1978_2024.csv) | The same fields for 7,359 samples over the full period. |
| [`results/manifest.json`](results/manifest.json) | Dataset scope, expected row counts and SHA-256 checksums. |

Each CSV row has nine processed features covering hypocentral depth, stress orientation and stress regime. The label columns `label_ge_4`, `label_ge_5` and `label_ge_6` are 1 when the event meets the corresponding moment-magnitude threshold and 0 otherwise.

## Install and run

Run these commands from the repository root using Python 3.13.

```sh
python3.13 -m venv .venv-rf
.venv-rf/bin/python -m pip install -r rf/code/requirements.txt
.venv-rf/bin/python rf/code/run_rf.py --check
```

To try three repetitions per period and magnitude threshold:

```sh
.venv-rf/bin/python rf/code/run_rf.py --repeats 3 --out runs/rf-smoke
```

To run the full experiment:

```sh
.venv-rf/bin/python rf/code/run_rf.py --repeats 1000 --out runs/rf
```

Both periods run by default. Add `--period 1978_2008` to run only the early-period experiment for Table 1 and the feature-removal comparisons. Use a fresh output directory for each run.

## Experiment and outputs

Each repetition balances the classes by sampling without replacement, then uses a stratified 1:1 train–test split. The random forest uses 100 trees, maximum depth 8 and a minimum of five samples per leaf. The full experiment uses seeds 0–999 for each task. Feature removal is evaluated for the 1978–2008 period at the magnitude threshold of 4.0. The three comparisons remove depth, stress-orientation or stress-regime features on the same splits.

- `classification_repeats.csv` contains the accuracy and feature importances for each run.
- `classification_summary.csv` contains mean accuracy, population standard deviation and the top four features by mean importance. The early-period rows correspond to Table 1.
- `ablation_repeats.csv` and `ablation_summary.csv` report the paired changes in accuracy in percentage points for the three feature-removal comparisons when that experiment is run.
- The output `manifest.json` records the periods, repeat count, software versions and input manifest checksum.
