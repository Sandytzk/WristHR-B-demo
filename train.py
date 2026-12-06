"""Train five participant-held-out PPG reliability networks. Use --check-only for a read-only audit."""

import argparse
import csv
import hashlib
import json
import math
import tempfile
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.metrics import roc_auc_score

from src.signal_features import FUZZY_WARN_AT, PPG_FEATURE_NAMES, wrist_risks
from src.training import fit_with_validation, group_folds

ROOT = Path(__file__).resolve().parent
FEATURES = tuple(PPG_FEATURE_NAMES)
MOTION_COLUMNS = ("acc_dynamic_rms_g", "motion_overlap")
POLICY_METRICS = ("bad_detection_rate", "false_warning_rate", "coverage", "mae_accepted_bpm")


def read_windows(path):
    """Require one finite, aligned row per subject/window; do not silently discard data."""
    numeric = tuple(dict.fromkeys(("start_s", "ppg_hr_bpm", "reference_hr_bpm", *FEATURES, *MOTION_COLUMNS)))
    expected = {"subject", *numeric}
    rows = []
    unique = set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames or []
        missing = sorted(expected.difference(header))
        if missing or len(header) != len(set(header)):
            raise ValueError(f"Invalid CSV header. Missing keys: {missing}. Column names must be unique.")
        for line, raw in enumerate(reader, 2):
            subject = (raw["subject"] or "").strip().upper()
            try:
                row = {key: float(raw[key]) for key in numeric}
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid number at line {line}.") from exc
            if not subject or not all(math.isfinite(x) for x in row.values()):
                raise ValueError(f"Missing subject or non-finite measurement at line {line}.")
            if (row["start_s"] < 0 or min(row["ppg_hr_bpm"], row["reference_hr_bpm"]) <= 0
                    or row["acc_dynamic_rms_g"] < 0 or not 0 <= row["motion_overlap"] <= 1):
                raise ValueError(f"Invalid time, HR, acceleration or overlap at line {line}.")
            key = (subject, row["start_s"])
            if key in unique:
                raise ValueError(f"Duplicate window at line {line}: {key}")
            unique.add(key)
            rows.append({"subject": subject, **row})
    if not rows:
        raise ValueError("No labeled windows. Prepare the official recordings first.")
    return sorted(rows, key=lambda r: (r["subject"], r["start_s"]))


def ratio(count, total):
    return float(count / total) if total else None


def evaluate_policy(error, accurate, warn):
    """The alarm event is an inaccurate wrist HR. Denominators are reported explicitly."""
    wrong = ~accurate
    accept = ~warn
    detected = int(np.sum(wrong & warn))
    false_warnings = int(np.sum(accurate & warn))
    return {
        "windows": len(warn),
        "accepted": int(accept.sum()),
        "coverage": float(accept.mean()),
        "true_bad": int(wrong.sum()),
        "bad_flagged": detected,
        "bad_detection_rate": ratio(detected, int(wrong.sum())),
        "bad_passed": int(np.sum(wrong & accept)),
        "true_accurate": int(accurate.sum()),
        "accurate_flagged": false_warnings,
        "false_warning_rate": ratio(false_warnings, int(accurate.sum())),
        "mae_all_bpm": float(error.mean()),
        "mae_accepted_bpm": float(error[accept].mean()) if accept.any() else None,
    }


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def audit_folds(subjects, y, seed):
    plans = []
    for fold, groups in enumerate(group_folds(subjects, seed), start=1):
        indices = {name: np.flatnonzero(np.isin(subjects, people))
                   for name, people in groups.items()}
        stats = {}
        for name, idx in indices.items():
            accurate = int(y[idx].sum())
            stats[name] = {"subjects": groups[name], "windows": len(idx),
                           "accurate": accurate, "inaccurate": len(idx) - accurate}
        if len(np.unique(y[indices["train"]])) != 2:
            raise ValueError(f"Fold {fold}: training participants must contain both target classes.")
        plans.append((indices, stats))
    return plans


def test_predictions(fold, rows, indices, probabilities, error, accurate):
    predictions = []
    for i, prob in zip(indices, probabilities):
        row = rows[i]
        motion_risk, combined_risk = wrist_risks(prob, row["acc_dynamic_rms_g"], row["motion_overlap"])
        predictions.append({
            "fold": fold, "subject": row["subject"], "start_s": row["start_s"],
            "ppg_hr_bpm": row["ppg_hr_bpm"], "reference_hr_bpm": row["reference_hr_bpm"],
            "absolute_error_bpm": error[i], "reference_accurate": int(accurate[i]),
            "nn_reliability": prob, "nn_fixed_half_warn": int(1.0 - prob >= FUZZY_WARN_AT),
            "motion_fuzzy_risk": motion_risk, "motion_fuzzy_warn": int(motion_risk >= FUZZY_WARN_AT),
            "fuzzy_risk": combined_risk, "fuzzy_warn": int(combined_risk >= FUZZY_WARN_AT),
        })
    return predictions


def write_predictions(path, predictions):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)


def score_predictions(predictions):
    error = np.array([r["absolute_error_bpm"] for r in predictions])
    accurate = np.array([r["reference_accurate"] for r in predictions], dtype=bool)
    probabilities = [r["nn_reliability"] for r in predictions]
    policies = {"always_display": evaluate_policy(error, accurate, np.zeros(len(error), dtype=bool))}
    for name, field in (("nn_fixed_half", "nn_fixed_half_warn"), ("motion_fuzzy_only", "motion_fuzzy_warn"),
                        ("nn_plus_fuzzy", "fuzzy_warn")):
        alarms = np.array([r[field] for r in predictions], dtype=bool)
        policies[name] = evaluate_policy(error, accurate, alarms)
    auc = float(roc_auc_score(accurate, probabilities)) if len(np.unique(accurate)) == 2 else None
    return {"test_auroc_for_accurate_nn": auc, "policies": policies}


def average_defined(values):
    defined = [value for value in values if value is not None]
    return float(np.mean(defined)) if defined else None


def fold_means(scores):
    rates = (*POLICY_METRICS, "mae_all_bpm")
    policies = {
        name: {rate: average_defined(score["policies"][name][rate] for score in scores)
               for rate in rates}
        for name in scores[0]["policies"]
    }
    return {"test_auroc_for_accurate_nn": average_defined(s["test_auroc_for_accurate_nn"] for s in scores),
            "policies": policies}


def write_policy_table(path, evaluations):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("aggregation", "policy", *POLICY_METRICS))
        writer.writeheader()
        for aggregation, scores in evaluations.items():
            for policy, metrics in scores["policies"].items():
                writer.writerow({"aggregation": aggregation, "policy": policy,
                                 **{name: metrics[name] for name in POLICY_METRICS}})


def print_pooled_results(scores):
    print("\nFive-fold test results (pooled windows)")
    print(f"{'Policy':18} {'Large-error detection':>22} {'False warnings':>15} {'Retained':>10} {'Retained MAE (bpm)':>20}")
    for policy, metrics in scores["policies"].items():
        values = []
        for key in POLICY_METRICS:
            value = metrics[key]
            fmt = ".2f" if key == "mae_accepted_bpm" else ".2%"
            values.append(format(value, fmt) if value is not None else "N/A")
        print(f"{policy:<18} {values[0]:>22} {values[1]:>15} {values[2]:>10} {values[3]:>20}")


def train_five_folds(args, stage, rows, subjects, y, error, plans, metadata):
    matrix = np.array([[row[key] for key in FEATURES] for row in rows])
    fold_reports = []
    all_predictions = []
    for fold, (indices, stats) in enumerate(plans, start=1):
        train, val, test = (indices[name] for name in ("train", "validation", "test"))
        print(f"Training fold {fold}/{len(plans)} ...", flush=True)
        pipeline, epochs, best_epoch = fit_with_validation(
            matrix[train], y[train], matrix[val], y[val], subjects[val],
            seed=args.seed, max_epochs=args.max_epochs, patience=args.patience,
            min_delta=args.min_delta, batch_size=args.batch_size, learning_rate=args.learning_rate,
        )
        history = {"epochs": epochs, "epochs_run": len(epochs), "best_epoch": best_epoch,
                   "best_validation_loss": epochs[best_epoch - 1]["validation_log_loss"]}
        predictions = test_predictions(fold, rows, test, pipeline.predict_proba(matrix[test])[:, 1], error, y)
        scores = score_predictions(predictions)
        report = {"fold": fold, "epochs_run": history["epochs_run"], "best_epoch": history["best_epoch"],
                  "best_validation_loss": history["best_validation_loss"], **scores}
        artifact = {"pipeline": pipeline, "features": list(FEATURES),
                    "warning_threshold": FUZZY_WARN_AT, "warning_comparison": "risk >= warning_threshold",
                    "fuzzy_warning_threshold": FUZZY_WARN_AT, "tolerance_bpm": args.tolerance_bpm,
                    "sklearn_version": sklearn.__version__, "fold": fold, "test_subjects": stats["test"]["subjects"]}
        directory = stage / f"fold_{fold}"
        directory.mkdir()
        joblib.dump(artifact, directory / "model.joblib")
        write_json(directory / "history.json", history)
        write_json(directory / "splits.json", stats)
        write_json(directory / "metrics.json", {**metadata, **report, "metrics_on": "Held-out test windows in this fold."})
        write_predictions(directory / "test_predictions.csv", predictions)
        write_policy_table(directory / "policy_results.csv", {f"fold_{fold}": scores})
        all_predictions.extend(predictions)
        fold_reports.append(report)
        print(f"Fold {fold}: best epoch {history['best_epoch']} of {history['epochs_run']}, "
              f"validation loss {history['best_validation_loss']:.5f}", flush=True)

    keys = {(r["subject"], r["start_s"]) for r in all_predictions}
    if len(keys) != len(rows) or len(all_predictions) != len(rows):
        raise ValueError("Each input window must have exactly one held-out test prediction.")
    write_predictions(stage / "test_predictions.csv", all_predictions)
    write_json(stage / "splits.json", {f"fold_{i}": stats for i, (_, stats) in enumerate(plans, 1)})
    evaluations = {"fold_mean": fold_means(fold_reports), "pooled_out_of_fold": score_predictions(all_predictions)}
    write_policy_table(stage / "policy_results.csv", evaluations)
    write_json(stage / "summary.json", {
        **metadata, "subjects": len(np.unique(subjects)), "windows": len(rows), "folds": fold_reports,
        **evaluations,
        "aggregation": "fold_mean weights each fold equally, omitting undefined values; pooled_out_of_fold weights each test window equally.",
    })
    print_pooled_results(evaluations["pooled_out_of_fold"])


def run(args):
    for flag, value in (("--tolerance-bpm", args.tolerance_bpm), ("--learning-rate", args.learning_rate)):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{flag} must be positive and finite.")
    if not math.isfinite(args.min_delta) or args.min_delta < 0:
        raise ValueError("--min-delta must be finite and nonnegative.")
    if min(args.max_epochs, args.patience, args.batch_size) < 1:
        raise ValueError("--max-epochs, --patience and --batch-size must be positive integers.")
    if not 0 <= args.seed < 2**32:
        raise ValueError("--seed must be between 0 and 4294967295.")
    path = args.input.expanduser().resolve()
    rows = read_windows(path)
    subjects = np.array([r["subject"] for r in rows])
    error = np.array([abs(row["ppg_hr_bpm"] - row["reference_hr_bpm"]) for row in rows])
    y = error <= args.tolerance_bpm
    plans = audit_folds(subjects, y, args.seed)
    print(f"Input: {len(rows)} windows from {len(np.unique(subjects))} participants.")
    for fold, (_, stats) in enumerate(plans, start=1):
        print(f"Fold {fold}")
        for role, stat in stats.items():
            print(f"  {role}: {', '.join(stat['subjects'])} | {stat['windows']} windows | "
                  f"{stat['accurate']} accurate, {stat['inaccurate']} inaccurate")
    if args.check_only:
        print("Check complete. No training or output files.")
        return

    out = args.output.expanduser().resolve()
    if out.exists():
        raise ValueError(f"Output already exists: {out}. Use a new --output folder.")
    metadata = {
        "label": "abs(ppg_hr_bpm - reference_hr_bpm) <= tolerance_bpm",
        "tolerance_bpm": args.tolerance_bpm, "seed": args.seed, "features": list(FEATURES),
        "training": {"hidden_layer_sizes": [12], "activation": "tanh", "solver": "adam", "alpha": 0.0001,
                     "shuffle": True, "batch_size": args.batch_size, "learning_rate_init": args.learning_rate,
                     "max_epochs": args.max_epochs, "patience": args.patience, "min_delta": args.min_delta,
                     "monitor": "mean per-participant validation log loss"},
        "primary_baseline": "nn_fixed_half", "proposed_method": "nn_plus_fuzzy",
        "warning_threshold": FUZZY_WARN_AT, "warning_comparison": "risk >= warning_threshold",
        "fuzzy_warning_threshold": FUZZY_WARN_AT,
        "policy_definitions": {
            "always_display": "Retain every wrist HR estimate.",
            "nn_fixed_half": "Warn when (1 - NN reliability) >= 0.5.",
            "motion_fuzzy_only": "Warn when min(movement membership, PPG-motion rhythm overlap) >= 0.5.",
            "nn_plus_fuzzy": "Warn when combined PPG reliability and ACC fuzzy risk >= 0.5.",
        },
        "input_csv_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "numpy_version": np.__version__, "scikit_learn_version": sklearn.__version__,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        stage = Path(scratch) / "run"
        stage.mkdir()
        train_five_folds(args, stage, rows, subjects, y, error, plans, metadata)
        stage.rename(out)
    print("Saved five models, held-out predictions and metrics to", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/processed/windows.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/fixed_threshold",
                        help="New output folder (default: runs/fixed_threshold).")
    parser.add_argument("--tolerance-bpm", type=float, default=10., help="Project-defined tolerance for an accurate wrist reading.")
    parser.add_argument("--seed", type=int, default=6145)
    parser.add_argument("--max-epochs", type=int, default=200, help="Maximum training epochs per fold.")
    parser.add_argument("--patience", type=int, default=15, help="Epochs to wait for a sufficient validation improvement.")
    parser.add_argument("--min-delta", type=float, default=0.001, help="Absolute validation loss improvement to reset patience.")
    parser.add_argument("--batch-size", type=int, default=200, help="Training windows per parameter update.")
    parser.add_argument("--learning-rate", type=float, default=0.001, help="Initial Adam learning rate.")
    parser.add_argument("--check-only", action="store_true", help="Validate the input and subject split without fitting.")
    try:
        run(parser.parse_args())
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Training input/output error: {exc}\n")


if __name__ == "__main__":
    main()
