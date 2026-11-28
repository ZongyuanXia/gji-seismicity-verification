"""Recompute the Japan random-forest results using processed features."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

RESULTS = Path(__file__).resolve().parents[1] / "results"
DATA_MANIFEST = RESULTS / "manifest.json"
FEATURES = (
    "MEAN_LOCAL_DEPTH", "MEDIAN_LOCAL_DEPTH", "STD_LOCAL_DEPTH", "STD_LOCAL",
    "CONSISTENCY_R_MEAN", "MAX_SPREAD_100KM_DEG", "MAX_ROTATION_DEG",
    "REGIME_ENTROPY", "REGIME_GINI",
)
PERIODS = ("1978_2008", "1978_2024")
THRESHOLDS = (4, 5, 6)
ABLATIONS = {
    "depth": ("MEAN_LOCAL_DEPTH", "STD_LOCAL_DEPTH"),
    "stress_orientation": ("MAX_SPREAD_100KM_DEG", "STD_LOCAL"),
    "stress_regime": ("REGIME_ENTROPY", "REGIME_GINI"),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_tables():
    manifest = json.loads(DATA_MANIFEST.read_text())
    tables = {}
    for period in PERIODS:
        name = f"japan_{period}.csv"
        path = RESULTS / "data" / name
        if digest(path) != manifest["data_sha256"][name]:
            raise ValueError(f"Checksum mismatch: {name}")
        table = pd.read_csv(path, keep_default_na=False)
        labels = [f"label_ge_{t}" for t in THRESHOLDS]
        if list(table) != [*FEATURES, *labels] or len(table) != manifest["rows"][period]:
            raise ValueError(f"Unexpected schema or row count: {name}")
        if not np.isfinite(table[list(FEATURES)].to_numpy(float)).all():
            raise ValueError(f"Non-finite features: {name}")
        y = table[labels].to_numpy()
        if not np.isin(y, (0, 1)).all() or np.any(y[:, 1:] > y[:, :-1]):
            raise ValueError(f"Invalid or inconsistent threshold labels: {name}")
        tables[period] = table
    return tables


def balanced_split(table, label, seed):
    positive, negative = table[table[label] == 1], table[table[label] == 0]
    count = min(len(positive), len(negative))
    balanced = pd.concat([
        positive.sample(n=count, replace=False, random_state=seed),
        negative.sample(n=count, replace=False, random_state=seed),
    ]).sample(frac=1, replace=False, random_state=seed)
    labels = balanced[label].to_numpy(dtype=int)
    train, test = train_test_split(
        np.arange(len(labels)), test_size=0.5, stratify=labels, random_state=seed
    )
    return balanced, labels, train, test


def fit_score(x, y, train, test, seed, max_features="sqrt"):
    model = RandomForestClassifier(
        n_estimators=100, max_depth=8, min_samples_leaf=5,
        max_features=max_features, n_jobs=1, random_state=seed,
    )
    model.fit(x[train], y[train])
    accuracy = float(np.mean(model.predict(x[test]) == y[test]))
    return accuracy, model.feature_importances_


def one_repeat(table, threshold, seed, do_ablation=False):
    balanced, y, train, test = balanced_split(table, f"label_ge_{threshold}", seed)
    full, importance = fit_score(balanced[list(FEATURES)].to_numpy(float), y, train, test, seed)
    ablation = []
    if do_ablation:
        for group, removed in ABLATIONS.items():
            kept = [name for name in FEATURES if name not in removed]
            reduced, _ = fit_score(balanced[kept].to_numpy(float), y, train, test, seed, max_features=3)
            ablation.append({
                "seed": seed, "group": group, "accuracy_full": full, "accuracy_without": reduced,
                "accuracy_drop_pp": (full - reduced) * 100,
            })
    return {"seed": seed, "accuracy": full, **dict(zip(FEATURES, map(float, importance)))}, ablation


def run(tables, periods, repeats, workers, output):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    scores, summaries, ablations = [], [], []
    with Parallel(n_jobs=workers) as parallel:
        for period in periods:
            for threshold in THRESHOLDS:
                result = parallel(
                    delayed(one_repeat)(tables[period], threshold, seed, period == PERIODS[0] and threshold == 4)
                    for seed in range(repeats)
                )
                rows = [trial for trial, _ in result]
                frame = pd.DataFrame(rows)
                ranked = frame[list(FEATURES)].mean().sort_values(ascending=False, kind="stable")
                summaries.append({
                    "period": period, "threshold": threshold, "repeats": repeats,
                    "accuracy_mean": frame.accuracy.mean(), "accuracy_sd": frame.accuracy.std(ddof=0),
                    **{f"rank_{i}": name for i, name in enumerate(ranked.index[:4], 1)},
                })
                scores.extend({"period": period, "threshold": threshold, **row} for row in rows)
                ablations.extend(row for _, comparison in result for row in comparison)
                print(f"Japan {period}, Mw ≥ {threshold}: {repeats} repetitions.", flush=True)
    with TemporaryDirectory(prefix=".rf-", dir=output.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        pd.DataFrame(scores).to_csv(stage / "classification_repeats.csv", index=False)
        pd.DataFrame(summaries).to_csv(stage / "classification_summary.csv", index=False)
        if ablations:
            frame = pd.DataFrame(ablations)
            frame.to_csv(stage / "ablation_repeats.csv", index=False)
            frame.groupby("group", sort=False)["accuracy_drop_pp"].agg(
                repeats="count", mean_drop_pp="mean", sd_drop_pp=lambda drops: drops.std(ddof=0)
            ).to_csv(stage / "ablation_summary.csv")
        metadata = {
            "periods": periods, "repeats": repeats, "full_1000_repeats": repeats == 1000,
            "numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
            "data_manifest_sha256": digest(DATA_MANIFEST),
        }
        (stage / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
        stage.rename(output)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true", help="Check the two data files.")
    cli.add_argument("--period", choices=("both", *PERIODS), default="both")
    cli.add_argument("--repeats", type=int, default=1000)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--out", type=Path, help="New result directory.")
    args = cli.parse_args()
    if not args.check and (args.out is None or not 1 <= args.repeats <= 1000 or args.workers < 1):
        cli.error("Supply --out, 1–1000 repeats and at least one worker.")
    try:
        tables = load_tables()
        if args.check:
            print("Japan feature matrices and threshold labels verified.")
        else:
            periods = PERIODS if args.period == "both" else (args.period,)
            run(tables, periods, args.repeats, args.workers, args.out.resolve())
    except (ValueError, OSError) as error:
        cli.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
