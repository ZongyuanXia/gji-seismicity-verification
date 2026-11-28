# Recompute Table 5

The [per-window counts](results/table5_window_counts.csv) are the results for four models over six non-overlapping test windows. The 24 rows cover M2 (ConvLSTM), M8 (Pattern Informatics), M9 (ETAS) and M10 (Gaussian smoothed seismicity). Windows 1–6 correspond to ConvLSTM test indices 0, 450, 900, 1350, 1800 and 2250, in that order.

## CSV fields

| Field | Meaning |
| --- | --- |
| `model` | Model identifier used in Table 5. |
| `test_window` | Window number from 1 to 6, in chronological order. |
| `alarm_cells` | Number of forecast-positive grid cells before spatial expansion. |
| `predicted_hit_cells` | Number of forecast-positive cells that match an observed target under the spatial tolerance rule. |
| `target_cells` | Number of observed target cells before spatial expansion. |
| `covered_true_cells` | Number of observed target cells covered by a forecast under the spatial tolerance rule. |

Calculate Precision as `predicted_hit_cells / alarm_cells` and Recall as `covered_true_cells / target_cells` for each window. For each model, report the mean and population standard deviation of the six ratios in percent. The window ratios receive equal weight.

The following command uses standard-library Python 3.8 or later. Run it from the repository root.

```sh
python3 - <<'PY'
import csv
from collections import defaultdict
from statistics import fmean, pstdev

with open("baselines/results/table5_window_counts.csv", newline="", encoding="utf-8") as file:
    by_model = defaultdict(list)
    for row in csv.DictReader(file):
        by_model[row["model"]].append(row)

print("Model  Precision (%)  Recall (%)")
for model in ("M2", "M8", "M9", "M10"):
    rows = by_model[model]
    precision = [100 * int(r["predicted_hit_cells"]) / int(r["alarm_cells"]) for r in rows]
    recall = [100 * int(r["covered_true_cells"]) / int(r["target_cells"]) for r in rows]
    print(f"{model:5}  {fmean(precision):.2f} ± {pstdev(precision):.2f}"
          f"   {fmean(recall):.2f} ± {pstdev(recall):.2f}")
PY
```
