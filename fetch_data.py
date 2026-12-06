"""Check the included recordings or rebuild them from the official PPG-DaLiA archive."""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from src.data_source import CHUNK, OFFICIAL_DOWNLOAD, OFFICIAL_PAGE, SUBJECTS, convert, sha256_file

ROOT = Path(__file__).resolve().parent
RELEASE = ROOT / "data" / "source_release.json"


def save_json(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as f:
        temp = Path(f.name)
        json.dump(value, f, indent=2)
        f.write("\n")
    temp.replace(path)


def matches(path, spec):
    return path.is_file() and path.stat().st_size == spec["bytes"] and sha256_file(path) == spec["sha256"]


def download(cache, release):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "ppg_dalia.zip"
    spec = release["files"]["ppg_dalia.zip"]
    if matches(path, spec):
        return path
    partial = path.with_suffix(".zip.part")
    if partial.exists() and partial.stat().st_size >= spec["bytes"]:
        if matches(partial, spec):
            partial.replace(path)
            return path
        partial.unlink()
    print(f"Getting the official archive ({spec['bytes'] / 1e9:.2f} GB).", flush=True)
    # Keep successful partial progress after an interrupted large transfer.
    for attempt in range(3):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        request = urllib.request.Request(OFFICIAL_DOWNLOAD, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                resumed = offset > 0 and response.status == 206
                if resumed and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError("UCI returned an unexpected byte range")
                # Some mirrors ignore Range. In that case overwrite the partial
                # download; appending a full response would corrupt the archive.
                with partial.open("ab" if resumed else "wb") as out:
                    last = time.monotonic()
                    for block in iter(lambda: response.read(CHUNK), b""):
                        out.write(block)
                        if time.monotonic() - last >= 5:
                            print(f"  {out.tell() / spec['bytes']:.0%}", flush=True)
                            last = time.monotonic()
            if matches(partial, spec):
                partial.replace(path)
                return path
            if partial.stat().st_size >= spec["bytes"]:
                raise ValueError("The official archive fingerprint differs from the packaged release manifest.")
        except (OSError, urllib.error.URLError) as error:
            if attempt == 2:
                raise RuntimeError(f"UCI download failed: {error}. You can pass --archive with a downloaded official ZIP.") from error
        print("Download interrupted; retrying ...", flush=True)
    raise ValueError(f"Download incomplete. Run again or use the Download button on {OFFICIAL_PAGE}.")


def verify_existing(dest, manifest, subjects):
    if not manifest.is_file():
        return False
    try:
        index = {row["subject"]: row["npz_sha256"] for row in json.loads(manifest.read_text(encoding="utf-8"))}
        return all(s in index and (dest / f"{s}.npz").is_file()
                   and sha256_file(dest / f"{s}.npz") == index[s] for s in subjects)
    except (ValueError, OSError, KeyError, TypeError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path,
                        help="Official outer ppg+dalia.zip, inner data.zip, or extracted PPG_FieldStudy folder")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "subjects")
    parser.add_argument("--cache", type=Path, default=ROOT / "data" / "cache",
                        help="Download and temporary extraction directory (allow about 6 GB free)")
    parser.add_argument("--subjects", nargs="+", choices=SUBJECTS, default=SUBJECTS,
                        help="Select named subjects for a partial reconstruction")
    parser.add_argument("--rebuild", action="store_true",
                        help="Rebuild even if all requested compact records are already verified")
    args = parser.parse_args()
    dest = args.out.expanduser().resolve()
    # Name matches the shipped data/subjects + data/source_manifest.json layout.
    manifest = dest.parent / "source_manifest.json" if dest.name == "subjects" else dest / "source_manifest.json"
    selected = sorted(set(args.subjects), key=lambda s: int(s[1:]))
    release = json.loads(RELEASE.read_text(encoding="utf-8"))
    if not args.rebuild and not args.archive and verify_existing(dest, manifest, selected):
        print(f"Verified {len(selected)} bundled recording(s) in {dest}. Ready for preprocessing.")
        return
    cache = args.cache.expanduser().resolve()
    source = args.archive.expanduser().resolve() if args.archive else download(cache, release)
    if not source.exists():
        raise ValueError(f"Source does not exist: {source}")
    if args.archive and source.is_file():
        by_size = [v for v in release["files"].values() if v["bytes"] == source.stat().st_size]
        if not any(matches(source, spec) for spec in by_size):
            raise ValueError("This ZIP does not match the official UCI archive fingerprints. "
                             "Use the outer ZIP, inner data.zip, or the extracted official folder.")
    previous = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else []
    summaries = convert(source, dest, cache, selected)
    merged = {row["subject"]: row for row in previous}
    merged.update({row["subject"]: row for row in summaries})
    ordered = [merged[s] for s in SUBJECTS if s in merged and (dest / f"{s}.npz").is_file()]
    save_json(manifest, ordered)
    print(f"Converted {len(summaries)} participant(s). Audit: {manifest}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, EOFError, RuntimeError, pickle.UnpicklingError, zipfile.BadZipFile, KeyError) as error:
        sys.exit(f"Data preparation failed: {error}")
