"""Run ConvLSTM inference and evaluate the bundled Japan test split."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
import csv
from datetime import date
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F


RESULTS = Path(__file__).resolve().parents[1] / "results"
MODELS = ("M1", "M2", "M3", "M4", "M5", "M6", "M7")
GRID_SHAPE = (340, 200)
INPUT_FRAMES = 9
ENCODING_SCALE = 255.0
DATE_EPOCH = date(1978, 1, 1)
WINDOW_FIELDS = ("row", "target_start", "target_end")
FORMAL = (100, 3)
FUSION = ("M2", "M3", "M4")
SENSITIVITY = (
    (50, 3), (60, 3), (70, 3), (80, 3), (90, 3),
    FORMAL, (100, 1), (100, 2), (100, 4), (100, 5),
)


class TestInputs:
    def __init__(self):
        self.spec = json.loads((RESULTS / "manifest.json").read_text(encoding="utf-8"))
        if self.spec["format"] != 1 or self.spec["grid_shape"] != list(GRID_SHAPE):
            raise ValueError("Unsupported test bundle.")
        self.verify("test_data/region_meta.json")
        with self.verify("test_data/sample_index.csv").open(encoding="utf-8", newline="") as handle:
            self.windows = list(csv.DictReader(handle))
        if (len(self.windows) != self.spec["sample_count"]
                or any(int(window["row"]) != i for i, window in enumerate(self.windows))):
            raise ValueError("Unexpected number of test windows.")
        with np.load(self.verify("test_data/test_arrays.npz"), allow_pickle=False) as data:
            self.frame_lookup = {day: i for i, day in enumerate(data["frame_starts"].tolist())}
            self.offsets = data["frame_offsets"]
            self.keys = data["keys"]
            self.values = data["gray"]
            self.valid = data["valid"]
            self.target_days = data["target_day"]
            self.target_keys = data["target_key"]
            self.target_values = data["target_gray"]

    def verify(self, name):
        path = RESULTS / name
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != self.spec["files_sha256"][name]:
            raise ValueError(f"Checksum mismatch for {name}.")
        return path

    def input_window(self, row, model):
        spec = self.spec["models"][model]
        channels = spec["channels"]
        window = self.windows[row]
        frames = np.zeros((INPUT_FRAMES, len(channels), *GRID_SHAPE), dtype=np.float32)
        for j in range(INPUT_FRAMES):
            frame = self.frame_lookup[window[f"x{j}_start"]]
            lo, hi = self.offsets[frame:frame + 2]
            gray = self.values[lo:hi]
            if spec["kind"] == "features":
                values = gray[:, channels]
            else:
                values = np.zeros((len(gray), len(channels)), dtype=np.float32)
                values[:, 0] = gray[:, 0]
                if spec["kind"] == "constant_on_support":
                    values[:, 1:] = np.where(self.valid[lo:hi, spec["mask_columns"]], 100, 0)
            y, x = np.divmod(self.keys[lo:hi], GRID_SHAPE[1])
            frames[j, :, y, x] = values
        return torch.from_numpy(frames / ENCODING_SCALE)

    def target_window(self, row):
        window = self.windows[row]
        start = (date.fromisoformat(window["target_start"]) - DATE_EPOCH).days
        end = (date.fromisoformat(window["target_end"]) - DATE_EPOCH).days
        lo, hi = np.searchsorted(self.target_days, [start, end + 1])
        target = np.zeros(GRID_SHAPE, dtype=np.float32)
        np.maximum.at(target.ravel(), self.target_keys[lo:hi], self.target_values[lo:hi])
        target /= ENCODING_SCALE
        return target


@contextmanager
def output_directory(destination):
    out = destination.resolve()
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".convlstm-", dir=out.parent) as temporary:
        stage = Path(temporary) / "output"
        stage.mkdir()
        yield stage
        stage.rename(out)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_rows(rows, window_count):
    if not rows or len(set(rows)) != len(rows) or any(not 0 <= row < window_count for row in rows):
        raise ValueError(f"Select distinct rows between 0 and {window_count - 1}.")


def grid_filter(x, weights, name, stride=1, padding=0, transpose=False):
    convolution = F.conv_transpose2d if transpose else F.conv2d
    return convolution(x, weights[name + ".weight"], weights.get(name + ".bias"),
                       stride=stride, padding=padding)


def cell_step(x, state, weights, layer):
    """Apply the ConvLSTM gate equations with the saved peephole weights."""
    hidden, memory = state
    gate_inputs = {
        gate: grid_filter(x, weights, f"{layer}.Wx{gate}", padding=1)
              + grid_filter(hidden, weights, f"{layer}.Wh{gate}", padding=1)
        for gate in ("i", "f", "c", "o")
    }
    incoming = torch.sigmoid(gate_inputs["i"] + memory * weights[layer + ".Wci"])
    forget = torch.sigmoid(gate_inputs["f"] + memory * weights[layer + ".Wcf"])
    memory = forget * memory + incoming * torch.tanh(gate_inputs["c"])
    output = torch.sigmoid(gate_inputs["o"] + memory * weights[layer + ".Wco"])
    return output * torch.tanh(memory), memory


def forecast(frames, weights):
    """Evaluate the fixed encoder–forecaster for one nine-frame sample."""
    states = {}
    for level, stride, padding in ((1, 5, 3), (2, 4, 2), (3, 1, 1)):
        frames = F.leaky_relu(
            grid_filter(frames, weights, f"encoder.stage_{level}.0", stride, padding), 0.2
        )
        layer = f"encoder.lstm_{level}.cell"
        zero = torch.zeros_like(weights[layer + ".Wci"])
        state = zero, zero
        sequence = []
        for frame in frames.split(1):
            state = cell_step(frame, state, weights, layer)
            sequence.append(state[0])
        states[level] = state
        frames = torch.cat(sequence, dim=0)

    frames = torch.zeros_like(states[3][0])
    for level, stride, padding in ((3, 1, 1), (2, 4, 0), (1, 5, 1)):
        layer = f"decoder.lstm_{level}.cell"
        hidden, _ = cell_step(frames, states[level], weights, layer)
        frames = grid_filter(hidden, weights, f"decoder.stage_{level}.0", stride, padding, transpose=True)
        frames = F.relu(frames) if level == 1 else F.leaky_relu(frames, 0.2)
    frames = F.leaky_relu(grid_filter(frames, weights, "decoder.stage_1.2", padding=1), 0.2)
    return grid_filter(frames, weights, "decoder.stage_1.4")[0, 0]


def predict(args):
    data = TestInputs()
    rows = args.rows if args.rows is not None else list(range(len(data.windows)))
    check_rows(rows, len(data.windows))
    if args.threads < 1:
        raise ValueError("The number of CPU threads must be positive.")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu.")
    rows = sorted(rows)
    with output_directory(args.out) as stage, torch.inference_mode():
        for model in args.models or MODELS:
            weight_path = data.verify(data.spec["models"][model]["weights"])
            weights = torch.load(weight_path, map_location=device, weights_only=True)
            predictions = np.lib.format.open_memmap(
                stage / f"{model}.npy", mode="w+", dtype=np.float32, shape=(len(rows), *GRID_SHAPE)
            )
            for i, row in enumerate(rows):
                window = data.input_window(row, model).to(device)
                field = forecast(window, weights)
                if tuple(field.shape) != GRID_SHAPE or not torch.isfinite(field).all().item():
                    raise ValueError(f"Invalid forecast field for {model}, row {row}.")
                predictions[i] = field.cpu().numpy()
                if (i + 1) % 100 == 0:
                    print(f"{model}: {i + 1}/{len(rows)} windows", flush=True)
            predictions.flush()
            del predictions, weights
            print(f"{model}: wrote {len(rows)} forecast grids.", flush=True)
        write_csv(stage / "windows.csv", [
            {key: data.windows[row][key] for key in WINDOW_FIELDS} for row in rows
        ])


def japan_rules(d: int = 3):
    """Half-open row bands; values are (first, last, row_radius, col_radius)."""
    if type(d) is not int or d < 0:
        raise ValueError("d must be a nonnegative integer in grid cells")
    # With d=0 there is no expansion, including at the northern band.
    return ((0, 145, 2 * d, d), (145, 340, 2 * d, d + 1 if d else 0))


def _validate_rules(rules, shape):
    coverage = np.zeros(shape[0], dtype=np.int16)
    parsed = []
    for rule in rules:
        if len(rule) != 4 or any(type(x) is not int for x in rule):
            raise ValueError("Each rule must contain four integers")
        first, last, lat_radius, lon_radius = rule
        if not 0 <= first < last <= shape[0] or min(lat_radius, lon_radius) < 0:
            raise ValueError("Invalid row band or negative expansion radius")
        coverage[first:last] += 1
        parsed.append(rule)
    if not np.all(coverage == 1):
        raise ValueError("Latitude bands must partition all image rows exactly once")
    return tuple(parsed)


def _maximum_shifted(source, radius, axis):
    """Maximum over [-radius,+radius], clipped only by the image edge."""
    result = np.zeros_like(source)
    length = source.shape[axis]
    for offset in range(-min(radius, length - 1), min(radius, length - 1) + 1):
        lo, hi = max(0, -offset), min(length, length - offset)
        src = [slice(None), slice(None)]
        dst = [slice(None), slice(None)]
        src[axis] = slice(lo, hi)
        dst[axis] = slice(lo + offset, hi + offset)
        np.maximum(result[tuple(dst)], source[tuple(src)], out=result[tuple(dst)])
    return result


def _box_maximum(source, lat_radius, lon_radius):
    return _maximum_shifted(_maximum_shifted(source, lat_radius, 0), lon_radius, 1)


def symmetric_expand(image: np.ndarray, d: int = 3, rules=None) -> np.ndarray:
    """Return the maximum nonnegative input value over symmetric neighbours.

    The output is independent of rule order. Adding subthreshold values cannot
    erase a positive hit. At a positive threshold, expanding continuous values
    and thresholding equals thresholding first and expanding the binary mask.
    Custom rules support small reproducible tests; production uses 340x200.
    """
    image = np.asarray(image)
    if (image.ndim != 2 or min(image.shape) < 1 or
            image.dtype.kind not in "bifu" or not np.isfinite(image).all()):
        raise ValueError("Expected a finite, nonempty 2-D numeric image")
    if rules is None:
        if image.shape != (340, 200):
            raise ValueError("The default Japan rules require a 340x200 image")
        rules = japan_rules(d)
    rules = _validate_rules(tuple(rules), image.shape)
    source = np.maximum(image, 0)
    result = source.copy()
    destination_cache = {}
    for first, last, lat_radius, lon_radius in rules:
        # Directed source rectangles, with no artificial band-edge clipping.
        band = np.zeros_like(source)
        band[first:last] = source[first:last]
        if np.any(band):
            np.maximum(result, _box_maximum(band, lat_radius, lon_radius), out=result)
        # Add the transpose relation: destinations also use their own radius.
        radius = lat_radius, lon_radius
        if radius not in destination_cache:
            destination_cache[radius] = _box_maximum(source, *radius)
        np.maximum(result[first:last], destination_cache[radius][first:last],
                   out=result[first:last])
    return result


def precision_gains(summaries):
    baseline = {
        (row["pred_threshold"], row["d"], row["cohort"]): row["precision_mean"]
        for row in summaries if row["model"] == "M1"
    }
    gains = []
    for row in summaries:
        key = (row["pred_threshold"], row["d"], row["cohort"])
        if row["model"] in FUSION and key in baseline:
            mean, ref = row["precision_mean"], baseline[key]
            gains.append({
                "model": row["model"], "pred_threshold": key[0], "d": key[1],
                "cohort": key[2], "sample_count": row["sample_count"],
                "precision_gain_pp": (mean - ref) * 100 if mean is not None and ref is not None else None,
            })
    return gains


def control_contrasts(summaries):
    formal = {
        row["model"]: row for row in summaries
        if (row["pred_threshold"], row["d"]) == FORMAL and row["cohort"] == "daily"
    }
    comparisons = (
        ("M5", "M1"), ("M6", "M1"), ("M7", "M1"),
        ("M2", "M5"), ("M3", "M5"), ("M4", "M5"),
        ("M2", "M6"), ("M3", "M7"), ("M4", "M6"),
    )
    contrasts = []
    for model, reference in comparisons:
        if model not in formal or reference not in formal:
            continue
        row = {"model": model, "reference": reference, "sample_count": formal[model]["sample_count"]}
        for metric in ("precision", "recall"):
            a, b = (formal[ident][metric + "_mean"] for ident in (model, reference))
            row[metric + "_change_pp"] = (a - b) * 100 if a is not None and b is not None else None
        contrasts.append(row)
    return contrasts


def score_window(prediction, target, settings):
    if not np.isfinite(prediction).all():
        raise ValueError("Prediction contains non-finite values.")
    truth = target * ENCODING_SCALE >= 100
    encoded = prediction * ENCODING_SCALE
    truth_count = int(truth.sum())
    expanded_truth = {d: symmetric_expand(truth, d) for d in {d for _, d in settings}}
    for threshold, d in settings:
        alarm = encoded >= threshold
        alarm_count = int(alarm.sum())
        hit_count = int(np.count_nonzero(alarm & expanded_truth[d]))
        covered = int(np.count_nonzero(truth & symmetric_expand(alarm, d)))
        yield {
            "pred_threshold": threshold, "d": d,
            "raw_pred_grid_count": alarm_count, "raw_true_grid_count": truth_count,
            "hit_pred_grids": hit_count, "covered_true_grids": covered,
            "precision": hit_count / alarm_count if alarm_count else None,
            "recall": covered / truth_count if truth_count else None,
            "false_positive_pred_grids": alarm_count - hit_count,
            "raw_pred_grid_fraction": alarm_count / alarm.size,
        }


def summarize(rows, cohort):
    selected = [row for row in rows if cohort == "daily" or row["nonoverlap"]]
    result = {"cohort": cohort, "sample_count": len(selected)}
    for field in ("precision", "recall", "false_positive_pred_grids", "raw_pred_grid_fraction"):
        values = np.asarray([row[field] for row in selected if row[field] is not None], dtype=np.float64)
        result[field + "_mean"] = float(values.mean()) if len(values) else None
        result[field + "_sd"] = float(values.std(ddof=0)) if len(values) else None
        result[field + "_valid_count"] = len(values)
    return result


def evaluate(args):
    data = TestInputs()
    with (args.predictions / "windows.csv").open(encoding="utf-8", newline="") as handle:
        windows = list(csv.DictReader(handle))
    rows = [int(window["row"]) for window in windows]
    check_rows(rows, len(data.windows))
    for row, window in zip(rows, windows):
        if any(data.windows[row][field] != window[field] for field in WINDOW_FIELDS):
            raise ValueError(f"Prediction windows.csv does not match the test split at row {row}.")
    models = args.models or [model for model in MODELS if (args.predictions / f"{model}.npy").is_file()]
    if not models:
        raise ValueError("The prediction directory contains no M1–M7 grids.")
    nonoverlap = set(data.spec["nonoverlap_rows"])
    per_window = []
    summaries = []
    with output_directory(args.out) as stage:
        for model in models:
            path = args.predictions / f"{model}.npy"
            predictions = np.load(path, mmap_mode="r", allow_pickle=False)
            if predictions.shape != (len(rows), *GRID_SHAPE) or predictions.dtype != np.float32:
                raise ValueError(f"Expected {len(rows)} float32 prediction grids in {path}.")
            by_setting = defaultdict(list)
            settings = SENSITIVITY if model in ("M1", *FUSION) else (FORMAL,)
            for window, row, prediction in zip(windows, rows, predictions):
                for scores in score_window(prediction, data.target_window(row), settings):
                    record = {"model": model, **{field: window[field] for field in WINDOW_FIELDS},
                              "nonoverlap": row in nonoverlap, **scores}
                    per_window.append(record)
                    by_setting[scores["pred_threshold"], scores["d"]].append(record)
            for (threshold, d), records in by_setting.items():
                for cohort in ("daily", "nonoverlap"):
                    summaries.append({"model": model, "pred_threshold": threshold, "d": d,
                                      **summarize(records, cohort)})
            print(f"{model}: evaluated {len(rows)} forecast grids.", flush=True)

        write_csv(stage / "per_window.csv", per_window)
        write_csv(stage / "summary.csv", summaries)
        for name, records in (("precision_gains.csv", precision_gains(summaries)),
                              ("control_contrasts.csv", control_contrasts(summaries))):
            if records:
                write_csv(stage / name, records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    forecast_parser = commands.add_parser("predict", help="Generate forecast grids.")
    forecast_parser.add_argument("--rows", nargs="+", type=int, help="Zero-based indices. Defaults to all windows.")
    forecast_parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    forecast_parser.add_argument("--threads", type=int, default=4)
    forecast_parser.set_defaults(run=predict)
    evaluation_parser = commands.add_parser("evaluate", help="Score generated forecast grids.")
    evaluation_parser.add_argument("--predictions", type=Path, required=True, help="Directory produced by predict.")
    evaluation_parser.set_defaults(run=evaluate)
    for command in (forecast_parser, evaluation_parser):
        command.add_argument("--out", type=Path, required=True, help="New output directory.")
        command.add_argument("--models", nargs="+", choices=MODELS, help="Select models explicitly.")
    args = parser.parse_args()
    if args.models and len(set(args.models)) != len(args.models):
        parser.error("Select each model at most once.")
    try:
        args.run(args)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
