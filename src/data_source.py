"""Convert synchronized PPG-DaLiA subject records into portable wrist + ECG-HR arrays."""
from __future__ import annotations

import hashlib
import io
import pickle
import shutil
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

import numpy as np


OFFICIAL_PAGE = "https://archive.ics.uci.edu/dataset/495/ppg+dalia"
OFFICIAL_DOWNLOAD = "https://archive.ics.uci.edu/static/public/495/ppg%2Bdalia.zip"
OFFICIAL_GUIDE = "https://archive.ics.uci.edu/ml/machine-learning-databases/00495/readme.pdf"
SUBJECTS = tuple(f"S{i}" for i in range(1, 16))
CHUNK = 4 * 1024 * 1024


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


class DatasetUnpickler(pickle.Unpickler):
    """Only accept the NumPy constructors required by this historical release."""

    def find_class(self, module, name):
        if module == "numpy" and name in ("ndarray", "dtype"):
            return getattr(np, name)
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name in ("_reconstruct", "scalar"):
            if int(np.__version__.split(".")[0]) >= 2:
                from numpy._core import multiarray
            else:
                from numpy.core import multiarray
            return getattr(multiarray, name)
        raise pickle.UnpicklingError(f"Unexpected pickle object: {module}.{name}")


def _load_subject(stream, sid):
    obj = DatasetUnpickler(stream, encoding="latin1").load()
    if not isinstance(obj, dict):
        raise ValueError(f"{sid}: expected a synchronized subject dictionary")
    actual = str(obj["subject"]).strip().upper()
    if actual not in (sid, sid[1:]):
        raise ValueError(f"{sid}: embedded subject ID is {actual!r}")
    wrist = obj["signal"]["wrist"]
    bvp = np.asarray(wrist["BVP"]).reshape(-1)
    acc_raw = np.asarray(wrist["ACC"])
    labels = np.asarray(obj["label"]).reshape(-1)
    if acc_raw.ndim != 2 or acc_raw.shape[1] != 3:
        raise ValueError(f"{sid}: expected three wrist accelerometer axes")
    if any(x.size == 0 or x.dtype.kind not in "fiu" for x in (bvp, acc_raw, labels)):
        raise ValueError(f"{sid}: missing or non-numeric source arrays")

    # E4 native exports use 1/64 g. Confirm the numerical scale on each full
    # recording before converting. Gravity gives a unit check independent of HR.
    median_norm = float(np.nanmedian(np.linalg.norm(acc_raw[::32].astype(float), axis=1)))
    if 32 <= median_norm <= 96:
        acc_unit_source, acc = "1/64 g", acc_raw.astype(np.float32) / 64
    elif 0.5 <= median_norm <= 1.5:
        acc_unit_source, acc = "g", acc_raw.astype(np.float32)
    else:
        raise ValueError(f"{sid}: unrecognized wrist acceleration scale ({median_norm:g})")

    available_bvp = max(0, (bvp.size - 512) // 128 + 1)
    available_acc = max(0, (len(acc) - 256) // 64 + 1)
    available = min(available_bvp, available_acc, len(labels))
    if available < 1 or max(available_bvp, available_acc, len(labels)) - available > 1:
        raise ValueError(f"{sid}: cannot align BVP/ACC/HR window counts: "
                         f"{available_bvp}, {available_acc}, {len(labels)}")
    # Windows [2*i, 2*i+8) share the origin of the synchronized recording.
    data = dict(subject=np.array(sid), bvp=bvp, acc=acc, hr_ref=labels[:available],
                start_s=np.arange(available, dtype=np.int32) * 2,
                acc_unit=np.array("g"), bvp_fs=np.int32(64), acc_fs=np.int32(32))
    audit = dict(subject=sid, bvp_samples=int(bvp.size), acc_samples=len(acc),
                 source_hr_windows=len(labels), aligned_windows=available,
                 full_bvp_windows=available_bvp, full_acc_windows=available_acc,
                 median_native_acc_norm=round(median_norm, 6), source_acc_unit=acc_unit_source,
                 acc_unit="g", reference="Provided ECG-derived window-mean HR (bpm)")
    return data, audit


@contextmanager
def recording_sources(path, cache):
    """Open either level of the official ZIP or a directory of extracted PKLs."""
    path = Path(path)
    sources = {}
    if path.is_dir():
        for p in path.rglob("*.pkl"):
            sid = p.stem
            if sid in SUBJECTS:
                if sid in sources:
                    raise ValueError(f"Duplicate {sid}.pkl in {path}")
                sources[sid] = p
        if not sources:
            nested = [f for f in path.rglob("data.zip") if f.is_file()]
            if len(nested) == 1:
                with recording_sources(nested[0], cache) as result:
                    yield result
                return
            raise ValueError("No S1.pkl ... S15.pkl or unique data.zip in this folder")
        yield lambda sid: sources[sid].open("rb"), sources
        return

    with zipfile.ZipFile(path) as z:
        for member in z.infolist():
            p = PurePosixPath(member.filename)
            if p.suffix != ".pkl" or p.stem not in SUBJECTS or "__MACOSX" in p.parts:
                continue
            if p.stem in sources:
                raise ValueError(f"Duplicate {p.stem}.pkl in {path}")
            sources[p.stem] = member
        if sources:
            yield lambda sid: io.BufferedReader(z.open(sources[sid]), buffer_size=1024*1024), sources
            return

        wrappers = [m for m in z.infolist() if PurePosixPath(m.filename).name == "data.zip"]
        if len(wrappers) != 1:
            raise ValueError("ZIP contains neither synchronized subject PKLs nor a unique data.zip")
        inner = wrappers[0]
        # zipfile verifies the outer member CRC during this bounded-memory copy.
        # Opening a real seekable inner ZIP avoids re-inflating GBs per subject.
        cache = Path(cache)
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="unpack-", dir=cache) as folder:
            inner_path = Path(folder) / "data.zip"
            with z.open(inner) as src, inner_path.open("wb") as dst:
                shutil.copyfileobj(src, dst, CHUNK)
            with recording_sources(inner_path, cache) as result:
                yield result


def convert(archive, dest, cache, subjects=SUBJECTS):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    summary = []
    with recording_sources(archive, cache) as (open_subject, available):
        missing = set(subjects).difference(available)
        if missing:
            raise ValueError("Missing selected subjects: " + ", ".join(sorted(missing)))
        for sid in subjects:
            print(f"Converting {sid}.pkl ...", flush=True)
            with open_subject(sid) as src:
                data, audit = _load_subject(src, sid)
            final = dest / f"{sid}.npz"
            stage = None
            try:
                with tempfile.NamedTemporaryFile(dir=dest, delete=False) as f:
                    stage = Path(f.name)
                    np.savez_compressed(f, **data)
                stage.replace(final)
            finally:
                if stage:
                    stage.unlink(missing_ok=True)
            audit["npz_sha256"] = sha256_file(final)
            print(f"  {audit['aligned_windows']:,} windows; {final.name}", flush=True)
            summary.append(audit)
    return summary
