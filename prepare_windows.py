"""Recreate the training table from the bundled synchronized wrist data. No model fitting."""
import argparse
import csv
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from src.signal_features import ACC_FS, MOTION_FEATURE_NAMES, PPG_FEATURE_NAMES, PPG_FS, WINDOW_SECONDS, window_features

ROOT = Path(__file__).resolve().parent
HOP = 2
COLUMNS = ("subject", "start_s", "reference_hr_bpm", *PPG_FEATURE_NAMES, *MOTION_FEATURE_NAMES)


def subject_rows(path, writer):
    omitted = Counter()
    kept = 0
    with np.load(path, allow_pickle=False) as record:
        name = str(record["subject"].item())
        rate_ppg = float(record["bvp_fs"].item())
        rate_acc = float(record["acc_fs"].item())
        if name != path.stem or (rate_ppg, rate_acc) != (PPG_FS, ACC_FS):
            raise ValueError(f"{path.name}: incorrect ID or sampling rates")
        bvp = record["bvp"]
        acc = record["acc"]
        label = np.ravel(record["hr_ref"])
        native_unit = str(record["acc_unit"].item())
        if native_unit != "g":
            raise ValueError(f"{path.name}: expected converted wrist acceleration in g")
        start = np.asarray(record["start_s"]) if "start_s" in record.files else np.arange(len(label)) * HOP
        if start.shape != label.shape or not np.array_equal(start, np.arange(len(label))*HOP):
            raise ValueError(f"{path.name}: expected a synchronized 8-second window every 2 seconds")
        if not len(label) or bvp.ndim != 1 or acc.ndim != 2 or acc.shape[1] != 3:
            raise ValueError(f"{path.name}: unexpected signal dimensions")
        for seconds, reference in zip(start, label):
            if not np.isfinite(reference) or reference <= 0:
                omitted["missing / nonpositive ECG reference"] += 1
                continue
            p0, a0 = int(seconds * PPG_FS), int(seconds * ACC_FS)
            p = bvp[p0:p0+WINDOW_SECONDS*PPG_FS]
            a = acc[a0:a0+WINDOW_SECONDS*ACC_FS]
            try:
                features = window_features(p, a, acc_unit=native_unit)
            except ValueError as error:
                omitted[str(error)] += 1
                continue
            writer.writerow(dict(subject=name, start_s=int(seconds), reference_hr_bpm=float(reference), **features))
            kept += 1
    if not kept:
        raise ValueError(f"No usable windows for {name}: {dict(omitted)}")
    return dict(subject=name, aligned_reference_windows=len(label), bvp_samples=len(bvp),
                acc_samples=len(acc), usable_windows=kept, excluded=dict(omitted))


def build(data_dir, csv_path):
    paths = sorted(data_dir.glob("S[0-9]*.npz"), key=lambda p: int(p.stem[1:]))
    if not paths:
        raise ValueError(f"No synchronized subject archives in {data_dir}. See README.md or run fetch_data.py.")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    summaries = []
    with tempfile.NamedTemporaryFile(mode="w", newline="", encoding="utf-8", delete=False,
                                     dir=csv_path.parent) as target:
        temp_path = Path(target.name)
        try:
            writer = csv.DictWriter(target, fieldnames=COLUMNS)
            writer.writeheader()
            for path in paths:
                summary = subject_rows(path, writer)
                summaries.append(summary)
                print(f"{summary['subject']}: {summary['usable_windows']:,} eligible windows", flush=True)
            target.flush()
        except BaseException:
            temp_path.unlink(missing_ok=True)
            raise
    os.replace(temp_path, csv_path)
    audit = dict(dataset="PPG-DaLiA", source_doi="10.24432/C53890", window_s=WINDOW_SECONDS,
                 hop_s=HOP, ppg_hz=PPG_FS, acc_hz=ACC_FS, acc_unit="g",
                 input_subjects=len(summaries), ready_windows=sum(r["usable_windows"] for r in summaries),
                 columns=list(COLUMNS), subjects=summaries)
    csv_path.with_suffix(".audit.json").write_text(json.dumps(audit, indent=2)+"\n", encoding="utf-8")
    print(f"{audit['ready_windows']:,} windows from {len(summaries)} subjects -> {csv_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT/"data"/"subjects")
    parser.add_argument("--output", type=Path, default=ROOT/"data"/"processed"/"windows.csv")
    args = parser.parse_args()
    try:
        build(args.data_dir.expanduser(), args.output.expanduser())
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"Preparation failed: {error}\n")


if __name__ == "__main__":
    main()
