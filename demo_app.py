"""Run the local wrist-HR demonstration and export plots from saved model inference."""

import argparse
import csv
import hashlib
import json
import math
import tempfile
import uuid
from collections.abc import Mapping
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import joblib
import numpy as np

from src.demo_plot import plot_case, plot_summary
from src.signal_features import ACC_FS, PPG_FS, WINDOW_SECONDS, window_features, wrist_risks
from train import score_predictions

ROOT = Path(__file__).resolve().parent
POLICIES = {
    "always_display": "All readings",
    "nn_fixed_half": "NN only",
    "nn_plus_fuzzy": "NN + motion",
}
# Reselected from runs/retrain_20261129, fold 1, after evaluation.
# These illustrate contrasting decisions at similar motion intensity; overall metrics use all test windows.
PRESETS = [
    {"id": "example_a", "label": "Example A", "subject": "S10", "start_s": 9144},
    {"id": "example_b", "label": "Example B", "subject": "S10", "start_s": 8552},
]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class WindowTable(Mapping):
    """Store CSV numbers compactly and materialize only the requested row."""

    def __init__(self, path, subjects, expected_rows):
        self.subjects = tuple(subjects)
        subject_codes = {subject: i for i, subject in enumerate(self.subjects)}
        self.codes = np.empty(expected_rows, dtype=np.int16)
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or "subject" not in reader.fieldnames or "start_s" not in reader.fieldnames:
                raise ValueError("The window table is missing its subject or time column.")
            self.fields = tuple(name for name in reader.fieldnames if name != "subject")
            self.columns = {name: i for i, name in enumerate(self.fields)}
            self.data = np.empty((expected_rows, len(self.fields)), dtype=np.float64)
            count = 0
            for row in reader:
                if count >= expected_rows or row["subject"] not in subject_codes:
                    raise ValueError("The window table does not match the saved participant/window count.")
                self.codes[count] = subject_codes[row["subject"]]
                self.data[count] = [float(row[name]) for name in self.fields]
                count += 1
        if count != expected_rows or not np.isfinite(self.data).all():
            raise ValueError("The window table has a missing or non-finite value.")
        self.indices = {}
        self.times = {}
        for code, subject in enumerate(self.subjects):
            indices = np.flatnonzero(self.codes == code)
            order = np.argsort(self.data[indices, self.columns["start_s"]], kind="stable")
            indices = indices[order]
            times = self.data[indices, self.columns["start_s"]]
            if len(times) > 1 and np.any(np.diff(times) <= 0):
                raise ValueError("Duplicate subject/window in the input or held-out predictions.")
            self.indices[subject] = indices
            self.times[subject] = times

    def __len__(self):
        return len(self.data)

    def __iter__(self):
        starts = self.data[:, self.columns["start_s"]]
        return ((self.subjects[int(code)], float(start)) for code, start in zip(self.codes, starts))

    def row(self, index):
        return {"subject": self.subjects[int(self.codes[index])],
                **dict(zip(self.fields, self.data[index]))}

    def __getitem__(self, key):
        subject, start = key
        times = self.times.get(subject)
        if times is None:
            raise KeyError(key)
        position = int(np.searchsorted(times, start))
        if position == len(times) or times[position] != start:
            raise KeyError(key)
        return self.row(self.indices[subject][position])

    def values(self):
        # A reusable view lets score_predictions make several passes without
        # rebuilding a list of tens of thousands of Python dictionaries.
        table = self

        class Rows:
            def __iter__(self):
                return (table.row(i) for i in range(len(table)))

        return Rows()

    def has_same_windows(self, other):
        return (self.subjects == other.subjects
                and all(np.array_equal(self.times[s], other.times[s]) for s in self.subjects))


class Demo:
    def __init__(self, run, output, public_run_name=None):
        self.run = run
        self.output = output
        self.run_label = public_run_name if public_run_name is not None else str(run)
        self.summary_source = json.loads((run / "summary.json").read_text())
        self.threshold = self.summary_source["warning_threshold"]
        self.tolerance = self.summary_source["tolerance_bpm"]
        if self.threshold != 0.5 or self.tolerance != 10:
            raise ValueError("This demonstration expects the agreed 0.5 threshold and 10 bpm tolerance.")
        self.models = {}
        self.model_paths = {}
        self.fold_subjects = {}
        for fold in range(1, 6):
            model_path = run / f"fold_{fold}/model.joblib"
            model = joblib.load(model_path)
            split = json.loads((run / f"fold_{fold}/splits.json").read_text())
            subjects = sorted(split["test"]["subjects"], key=lambda s: int(s[1:]))
            if (model["fold"] != fold or set(model["test_subjects"]) != set(subjects)
                    or model["warning_threshold"] != self.threshold
                    or model["fuzzy_warning_threshold"] != self.threshold
                    or model["tolerance_bpm"] != self.tolerance
                    or set(subjects) & set(split["train"]["subjects"])
                    or set(subjects) & set(split["validation"]["subjects"])):
                raise ValueError(f"Model or test-subject metadata is inconsistent in fold {fold}.")
            self.models[fold] = model
            self.model_paths[fold] = model_path
            self.fold_subjects[fold] = subjects
        all_subjects = [s for group in self.fold_subjects.values() for s in group]
        if len(all_subjects) != len(set(all_subjects)):
            raise ValueError("Each participant must belong to exactly one test fold.")
        source_path = ROOT / "data/processed/windows.csv"
        self.source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
        if self.source_hash != self.summary_source["input_csv_sha256"]:
            raise ValueError("The input table differs from the saved training run.")
        expected_rows = self.summary_source["windows"]
        self.windows = WindowTable(source_path, all_subjects, expected_rows)
        self.predictions = WindowTable(run / "test_predictions.csv", all_subjects, expected_rows)
        for result in self.predictions.values():
            if result["subject"] not in self.fold_subjects.get(result["fold"], []):
                raise ValueError("A saved prediction does not match its test fold.")
        if not self.predictions.has_same_windows(self.windows):
            raise ValueError("Held-out predictions do not cover the input table exactly once.")
        scores = score_predictions(self.predictions.values())
        if scores != self.summary_source["pooled_out_of_fold"]:
            raise ValueError("Saved summary differs from the held-out predictions.")
        self.summary = {
            "subjects": self.summary_source["subjects"], "windows": len(self.windows),
            "policies": [{"id": k, "label": label, **scores["policies"][k]} for k, label in POLICIES.items()],
            "additional_bad": scores["policies"]["nn_plus_fuzzy"]["bad_flagged"] - scores["policies"]["nn_fixed_half"]["bad_flagged"],
            "additional_false": scores["policies"]["nn_plus_fuzzy"]["accurate_flagged"] - scores["policies"]["nn_fixed_half"]["accurate_flagged"],
        }

    def config(self):
        return {"default_fold": 1, "folds": [
            {"fold": fold, "subjects": subjects,
             "starts": {s: self.windows.times[s].tolist() for s in subjects},
             "presets": PRESETS if fold == 1 else []}
            for fold, subjects in self.fold_subjects.items()
        ]}

    @lru_cache(maxsize=3)
    def recording(self, subject):
        with np.load(ROOT / "data/subjects" / f"{subject}.npz", allow_pickle=False) as data:
            if (str(data["subject"].item()) != subject or str(data["acc_unit"].item()) != "g"
                    or data["bvp_fs"].item() != PPG_FS or data["acc_fs"].item() != ACC_FS):
                raise ValueError("Unexpected recording ID, unit or sampling rate.")
            return {key: data[key] for key in ("bvp", "acc", "start_s", "hr_ref")}

    def analyze(self, subject, start_s, fold=1):
        if type(fold) is not int or fold not in self.models:
            raise ValueError("Choose a fold from 1 to 5.")
        if subject not in self.fold_subjects[fold] or not math.isfinite(start_s) or (subject, start_s) not in self.windows:
            raise ValueError(f"Choose one of fold {fold}'s held-out test windows.")
        model = self.models[fold]
        recording = self.recording(subject)
        p0, a0 = int(start_s * PPG_FS), int(start_s * ACC_FS)
        ppg = recording["bvp"][p0:p0 + WINDOW_SECONDS * PPG_FS]
        acc = recording["acc"][a0:a0 + WINDOW_SECONDS * ACC_FS]
        features = window_features(ppg, acc, acc_unit="g")
        source = self.windows[subject, start_s]
        if any(not np.isclose(v, float(source[k]), rtol=1e-6, atol=1e-8) for k, v in features.items()):
            raise ValueError("Raw recording features differ from the training table.")
        matrix = np.array([[features[k] for k in model["features"]]])
        reliability = float(model["pipeline"].predict_proba(matrix)[0, 1])
        motion_risk, combined_risk = wrist_risks(reliability, features["acc_dynamic_rms_g"], features["motion_overlap"])
        saved = self.predictions[subject, start_s]
        if saved["fold"] != fold or not np.isclose(reliability, saved["nn_reliability"], atol=1e-10, rtol=1e-8):
            raise ValueError(f"Model inference differs from the saved fold {fold} prediction.")
        reference_idx = np.flatnonzero(recording["start_s"] == start_s)
        if len(reference_idx) != 1:
            raise ValueError("Expected one aligned ECG-derived reference per window.")
        reference = float(recording["hr_ref"][reference_idx[0]])
        if not np.isclose(reference, float(source["reference_hr_bpm"])):
            raise ValueError("Reference HR differs from the training table.")
        error = abs(features["ppg_hr_bpm"] - reference)
        dynamic = acc - acc.mean(axis=0)
        return {
            "subject": subject, "start_s": start_s, "fold": fold,
            "ppg_hr_bpm": features["ppg_hr_bpm"], "nn_reliability": reliability,
            "nn_warn": bool(1 - reliability >= self.threshold), "motion_risk": motion_risk,
            "fuzzy_risk": combined_risk, "fuzzy_warn": bool(combined_risk >= self.threshold),
            "acc_dynamic_rms_g": features["acc_dynamic_rms_g"], "motion_overlap": features["motion_overlap"],
            "acc_peak_bpm": features["acc_peak_bpm"], "reference_hr_bpm": reference,
            "absolute_error_bpm": error, "accurate": bool(error <= self.tolerance),
            "ppg": ppg.tolist(), "acc_dynamic": np.sqrt(np.sum(dynamic ** 2, axis=1)).tolist(),
        }

    def export(self, case=None, motion=True, reveal=True):
        self.output.mkdir(parents=True, exist_ok=True)
        export_id = uuid.uuid4().hex[:12]
        with tempfile.TemporaryDirectory(dir=self.output) as scratch:
            stage = Path(scratch) / export_id
            stage.mkdir()
            manifest = {"input_csv_sha256": self.source_hash, "source_run": self.run_label,
                        "warning_threshold": self.threshold, "accuracy_tolerance_bpm": self.tolerance}
            if case is None:
                plot_summary(self.summary, stage)
                fields = ("label", "bad_detection_rate", "false_warning_rate", "coverage", "mae_accepted_bpm")
                write_csv(stage / "overall_comparison.csv", [{k: r[k] for k in fields} for r in self.summary["policies"]])
                manifest.update(aggregation="all held-out windows pooled", windows=self.summary["windows"])
            else:
                plot_case(case, stage, motion, reveal)
                fields = ["subject", "start_s", "fold", "ppg_hr_bpm", "nn_reliability", "nn_warn"]
                if motion:
                    fields += ["acc_dynamic_rms_g", "motion_overlap", "motion_risk", "fuzzy_risk", "fuzzy_warn"]
                if reveal:
                    fields += ["reference_hr_bpm", "absolute_error_bpm", "accurate"]
                write_csv(stage / "window_result.csv", [{k: case[k] for k in fields}])
                manifest.update(subject=case["subject"], start_s=case["start_s"], fold=case["fold"],
                                model_sha256=hashlib.sha256(self.model_paths[case["fold"]].read_bytes()).hexdigest(),
                                selection="Preset examples were selected after testing to illustrate behavior; custom windows are user-selected.",
                                motion_shown=motion, ecg_shown=reveal)
            (stage / "provenance.json").write_text(json.dumps(manifest, indent=2) + "\n")
            stage.rename(self.output / export_id)
        return {"files": [{"label": p.name, "url": f"/exports/{export_id}/{p.name}"}
                          for p in sorted((self.output / export_id).iterdir())]}


def make_handler(demo):
    class Handler(BaseHTTPRequestHandler):
        def send(self, data, content_type="application/json", status=200, filename=None):
            if content_type == "application/json" and not isinstance(data, bytes):
                data = json.dumps(data, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            route = unquote(urlparse(self.path).path)
            if route == "/":
                self.send((ROOT / "demo/index.html").read_bytes(), "text/html; charset=utf-8")
            elif route == "/api/config":
                self.send(demo.config())
            elif route == "/api/summary":
                self.send(demo.summary)
            elif route.startswith("/exports/"):
                path = (demo.output / route[len("/exports/"):]).resolve()
                if not path.is_relative_to(demo.output.resolve()) or not path.is_file():
                    self.send({"error": "File not found."}, status=404)
                    return
                mime = {".png": "image/png", ".pdf": "application/pdf", ".csv": "text/csv; charset=utf-8", ".json": "application/json"}
                self.send(path.read_bytes(), mime.get(path.suffix, "application/octet-stream"),
                          filename=path.name)
            else:
                self.send({"error": "Not found."}, status=404)

        def do_POST(self):
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 <= size <= 4096:
                    raise ValueError("Request is too large.")
                payload = json.loads(self.rfile.read(size) or b"{}")
                if not isinstance(payload, dict):
                    raise ValueError("Expected an object containing the selected fold and window.")
                if self.path == "/api/export-summary":
                    self.send(demo.export())
                    return
                if self.path not in {"/api/analyze", "/api/export"}:
                    self.send({"error": "Not found."}, status=404)
                    return
                case = demo.analyze(payload["subject"], float(payload["start_s"]), payload.get("fold", 1))
                if self.path == "/api/analyze":
                    self.send(case)
                else:
                    motion, reveal = payload.get("motion", False), payload.get("reveal", False)
                    if not isinstance(motion, bool) or not isinstance(reveal, bool):
                        raise ValueError("Display state must be boolean.")
                    self.send(demo.export(case, motion, reveal))
            except (KeyError, TypeError, ValueError, OSError) as error:
                self.send({"error": str(error)}, status=400)

        def log_message(self, fmt, *args):
            pass
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/retrain_20261129")
    parser.add_argument("--output", type=Path, default=ROOT / "demo_exports")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    try:
        demo = Demo(args.run.expanduser().resolve(), args.output.expanduser().resolve())
        server = HTTPServer((args.host, args.port), make_handler(demo))
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f"Could not start demo: {error}\n")
    print(f"Open http://{args.host}:{args.port}\nExports: {demo.output}\nPress Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
