# ConvLSTM test inference and evaluation

These materials cover the seven Japan test experiments in *Deep-Learning Forecasts of Spatial Seismicity Considering Hypocentral Depth and Stress Regime*. A single script provides both inference and evaluation. It writes new forecast grids when run.

## Included files

| File | Contents |
| --- | --- |
| [`code/run_test.py`](code/run_test.py) | The `predict` entry point reconstructs model inputs and runs the saved weights. The `evaluate` entry point compares predicted fields with observed test targets, applies the spatial tolerance rule and calculates metrics. |
| [`code/requirements.txt`](code/requirements.txt) | NumPy and PyTorch dependencies. |
| [`code/LICENSE`](code/LICENSE) | Licence notice for reused code. |
| [`results/test_data/test_arrays.npz`](results/test_data/test_arrays.npz) | Processed sparse input frames, feature-validity masks and observed test targets. |
| [`results/test_data/sample_index.csv`](results/test_data/sample_index.csv) | The 2,473 zero-based test-window indices, their nine input frame starts and their target date intervals. |
| [`results/test_data/region_meta.json`](results/test_data/region_meta.json) | Japan study-region bounds, grid size and cell spacing. |
| [`results/weights/`](results/weights/) | The trained PyTorch state dictionaries for the seven experiments listed below. |
| [`results/evaluation/formal_window_counts.csv`](results/evaluation/formal_window_counts.csv) | Archived evaluation counts for M1–M7 at the formal setting, underlying Tables 2–4 and Figure 4. |
| [`results/evaluation/sensitivity_window_counts.csv`](results/evaluation/sensitivity_window_counts.csv) | Archived counts for M1–M4 at the additional evaluation settings in Figure 5. The shared formal setting is in the formal counts CSV. |
| [`results/manifest.json`](results/manifest.json) | Model-to-weight and input-channel mappings, sample counts, non-overlapping window indices and SHA-256 checksums for the test data and weights. |

| Experiment | Input beyond the historical magnitude channel | Weights |
| --- | --- | --- |
| M1 | None | [`M1.pt`](results/weights/M1.pt) |
| M2 | Hypocentral-depth mean and standard deviation | [`M2.pt`](results/weights/M2.pt) |
| M3 | Maximum local orientation deviation and orientation standard deviation | [`M3.pt`](results/weights/M3.pt) |
| M4 | Stress-regime Shannon entropy and Gini–Simpson index | [`M4.pt`](results/weights/M4.pt) |
| M5 | Two additional zero-valued channels | [`M5.pt`](results/weights/M5.pt) |
| M6 | Two constant-value channels on the valid locations of the depth and stress-regime features | [`M6.pt`](results/weights/M6.pt) |
| M7 | Two constant-value channels on the valid locations of the orientation features | [`M7.pt`](results/weights/M7.pt) |

The constant-value controls use 100 on the encoded scale at valid locations and zero elsewhere.

## Install the dependencies

Run the commands below from the repository root. The CPU checks used Python 3.13.2, NumPy 2.5.3 and PyTorch 2.14.1.

```sh
python3.13 -m venv .venv-convlstm
.venv-convlstm/bin/python -m pip install -r convlstm/code/requirements.txt
```

## Run inference and evaluation

A short check uses three test windows:

```sh
.venv-convlstm/bin/python convlstm/code/run_test.py predict \
  --rows 0 450 2472 --out runs/convlstm-smoke/predictions
.venv-convlstm/bin/python convlstm/code/run_test.py evaluate \
  --predictions runs/convlstm-smoke/predictions --out runs/convlstm-smoke/evaluation
```

For the entire test split:

```sh
.venv-convlstm/bin/python convlstm/code/run_test.py predict \
  --out runs/convlstm/predictions
.venv-convlstm/bin/python convlstm/code/run_test.py evaluate \
  --predictions runs/convlstm/predictions --out runs/convlstm/evaluation
```

Inference defaults to all seven models on the CPU. Use `--models M1 M2` to select models or `--device cuda` with a compatible CUDA device. Evaluation defaults to the model arrays present in the prediction directory. Choose a fresh output directory for each command. Full inference writes about 4.4 GiB of arrays.

### Output files

- **Inference** writes `M1.npy` through `M7.npy` for the selected models, one float32 array per model of shape `(number_of_windows, 340, 200)`. The accompanying `windows.csv` gives the test-window index and target dates for each array row.
- **Evaluation** writes `per_window.csv` and `summary.csv` with Precision, Recall, false-positive grid counts, and the unexpanded predicted-area fraction. It writes `precision_gains.csv` and `control_contrasts.csv` when the required comparison models are present. The summary shows the selected daily windows and, separately, the non-overlapping windows contained in that selection.

## Experimental settings and count definitions

- Each forecast uses nine historical input frames and one target frame. Each frame covers 450 days. The Japan grid is 340 × 200 cells with 0.046875° latitude spacing and 0.09375° longitude spacing. The test targets fall within 2017–2024.
- Stored input values are divided by 255 before inference. Multiply predicted values by 255 to express them on the encoded scale used for thresholding. The formal prediction threshold is 100, the observed targets are cells containing an earthquake of moment magnitude at least 4.0, and the formal spatial tolerance is `d=3`.
- The six non-overlapping test windows have indices 0, 450, 900, 1350, 1800 and 2250.
- For M1–M4, the threshold sweep uses 50, 60, 70, 80, 90 and 100 at `d=3`. The tolerance sweep uses `d=1, 2, 3, 4, 5` at threshold 100. M5–M7 are evaluated at the formal setting.
- The archived count CSVs report the number of forecast-positive cells, the number of forecast-positive cells matching an observation, the number of observed target cells, and the number of observed target cells covered by a forecast. Precision divides matching forecast cells by all forecast-positive cells. Recall divides covered observed cells by all observed target cells.
- Per-window ratios and their means are stored as fractions. Multiply by 100 for percentages. Summaries use population standard deviations and exclude undefined ratios when their denominators are zero. Gains over M1 use unrounded means and are reported in percentage points. The labels in Figure 4 use the means displayed to two decimal places in the figure.

The archived counts are the reference for the printed results. The evaluation command reports metrics for the particular prediction arrays supplied to it.
