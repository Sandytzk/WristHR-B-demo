"""Assemble the explicit runtime files for the online demonstration."""

import hashlib
import json
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "output/deploy/WristHR-B-demo"


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    files = [
        "cloud_app.py", "demo_app.py", "train.py", "requirements.txt",
        "requirements-cloud.txt", ".python-version", "render.yaml", "DATA.md", "DEPLOY.md",
        "demo/index.html", "demo/case_selection_retrain_20261129.json",
        "data/source_release.json", "data/source_manifest.json",
        "data/processed/windows.csv", "data/processed/windows.audit.json",
        "runs/retrain_20261129/summary.json", "runs/retrain_20261129/test_predictions.csv",
        "runs/retrain_20261129/splits.json", "runs/retrain_20261129/policy_results.csv",
    ]
    files += [str(p.relative_to(ROOT)) for p in sorted((ROOT / "src").glob("*.py"))]
    files += [f"data/subjects/S{n}.npz" for n in range(1, 16)]
    for fold in range(1, 6):
        files += [f"runs/retrain_20261129/fold_{fold}/{name}" for name in ("model.joblib", "splits.json")]
    for name in files:
        source, target = ROOT / name, DEST / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    (DEST / "README.md").write_text(
        "# WristHR_B online demo\n\n"
        "BME6145 project by TIAN Zhenkun. A neural network assesses wrist PPG heart-rate reliability, "
        "and fixed fuzzy rules add evidence from wrist acceleration. ECG-derived reference heart rate "
        "provides training labels and evaluation.\n\n"
        "The interactive app supports five held-out participant folds, two selected examples, "
        "64,697 test windows, model inference, five-fold comparisons and PNG/PDF/CSV exports. "
        "It uses the saved `runs/retrain_20261129` models.\n\n"
        "See [DEPLOY.md](DEPLOY.md) for deployment and local startup, and [DATA.md](DATA.md) "
        "for dataset attribution, processing and the CC BY 4.0 license. "
        "The deployment package retains the compact source recordings and reference values used by the report.\n",
        encoding="utf-8",
    )
    (DEST / ".gitignore").write_text(
        "__pycache__/\n*.py[cod]\n.venv/\nvenv/\n.env\n.env.*\ndemo_exports/\n.DS_Store\n",
        encoding="utf-8",
    )
    files += ["README.md", ".gitignore"]
    manifest = [{"path": name, "bytes": (DEST / name).stat().st_size,
                 "sha256": hashlib.sha256((DEST / name).read_bytes()).hexdigest()}
                for name in sorted(set(files))]
    (DEST / "deployment_files.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    files.append("deployment_files.json")
    archive = DEST.with_suffix(".zip")
    with ZipFile(archive, "w", ZIP_DEFLATED) as output:
        for name in sorted(set(files)):
            output.write(DEST / name, f"{DEST.name}/{name}")
    print(json.dumps({"directory": str(DEST), "archive": str(archive), "files": len(files),
                      "runtime_bytes": sum(item["bytes"] for item in manifest)}, indent=2))


if __name__ == "__main__":
    main()
