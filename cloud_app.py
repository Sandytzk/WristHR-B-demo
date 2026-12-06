"""Serve the saved five-fold demonstration through a production WSGI server."""

import json
import math
import os
import re
import shutil
import threading
import time
from pathlib import Path

from flask import Flask, jsonify, request, send_file
from werkzeug.exceptions import BadRequest, HTTPException

from demo_app import Demo, ROOT


def environment_path(name, default):
    value = Path(os.environ.get(name, default)).expanduser()
    return (ROOT / value).resolve() if not value.is_absolute() else value.resolve()


class ExportStore:
    """Keep recent exports within an age, count and disk-space budget."""

    def __init__(self, root, max_age=3600, max_count=64, max_bytes=64 * 1024 * 1024):
        self.root = root
        self.max_age = max_age
        self.max_count = max_count
        self.max_bytes = max_bytes

    def cleanup(self, keep=None):
        if not self.root.exists():
            return
        now = time.time()
        entries = []
        for folder in self.root.iterdir():
            if (not re.fullmatch(r"[0-9a-f]{12}", folder.name)
                    or folder.is_symlink() or not folder.is_dir()):
                continue
            modified = folder.stat().st_mtime
            size = sum(item.stat().st_size for item in folder.iterdir()
                       if item.is_file() and not item.is_symlink())
            if folder.name != keep and now - modified > self.max_age:
                shutil.rmtree(folder)
            else:
                entries.append((modified, folder, size))
        total = sum(size for _, _, size in entries)
        count = len(entries)
        for _, folder, size in sorted(entries):
            if count <= self.max_count and total <= self.max_bytes:
                break
            if folder.name == keep:
                continue
            shutil.rmtree(folder)
            total -= size
            count -= 1


def create_app(demo=None):
    app = Flask(__name__, static_folder=None)
    app.config.update(MAX_CONTENT_LENGTH=4096, PROPAGATE_EXCEPTIONS=False)
    app.json.sort_keys = False
    if demo is None:
        run = environment_path("WRISTHR_RUN", "runs/retrain_20261129")
        output = environment_path("WRISTHR_EXPORT_DIR", "/tmp/wristhr_exports")
        demo = Demo(run, output, public_run_name=f"runs/{run.name}")
    exports = ExportStore(demo.output)
    # Matplotlib uses process-wide state. Serialize plotting and model requests
    # even if a host accidentally adds WSGI threads to the single-worker setup.
    operation_lock = threading.Lock()

    @app.after_request
    def response_headers(response):
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.errorhandler(HTTPException)
    def request_error(error):
        messages = {400: "Check the selected fold, participant and window.",
                    404: "File or route not found.", 405: "Method not allowed.",
                    413: "Request is too large."}
        return jsonify(error=messages.get(error.code, "The request could not be processed.")), error.code

    @app.errorhandler(Exception)
    def server_error(error):
        app.logger.exception("Demo request failed")
        return jsonify(error="The analysis is temporarily unavailable. Please try again."), 500

    @app.get("/")
    def index():
        return send_file(ROOT / "demo/index.html", mimetype="text/html")

    @app.get("/healthz")
    def health():
        return jsonify(status="ok")

    @app.get("/api/config")
    def config():
        return jsonify(demo.config())

    @app.get("/api/summary")
    def summary():
        return jsonify(demo.summary)

    def payload():
        try:
            body = json.loads(request.get_data(cache=False) or b"{}")
        except (ValueError, UnicodeError):
            raise BadRequest() from None
        if not isinstance(body, dict):
            raise BadRequest()
        return body

    def selected_window(body):
        fold = body.get("fold", 1)
        subject = body.get("subject")
        try:
            start = float(body["start_s"])
        except (KeyError, ValueError, TypeError, OverflowError):
            raise BadRequest() from None
        if (type(fold) is not int or fold not in demo.models
                or not isinstance(subject, str) or subject not in demo.fold_subjects[fold]
                or not math.isfinite(start) or (subject, start) not in demo.windows):
            raise BadRequest()
        return subject, start, fold

    def finish_export(result):
        export_id = result["files"][0]["url"].split("/")[2]
        exports.cleanup(keep=export_id)
        return jsonify(result)

    @app.post("/api/analyze")
    def analyze():
        selected = selected_window(payload())
        with operation_lock:
            return jsonify(demo.analyze(*selected))

    @app.post("/api/export")
    def export_case():
        body = payload()
        selected = selected_window(body)
        motion, reveal = body.get("motion", False), body.get("reveal", False)
        if type(motion) is not bool or type(reveal) is not bool:
            raise BadRequest()
        with operation_lock:
            exports.cleanup()
            return finish_export(demo.export(demo.analyze(*selected), motion, reveal))

    @app.post("/api/export-summary")
    def export_summary():
        payload()
        with operation_lock:
            exports.cleanup()
            return finish_export(demo.export())

    @app.get("/exports/<export_id>/<filename>")
    def exported_file(export_id, filename):
        allowed = {f"{stem}.{ext}" for stem in ("window_result", "overall_comparison")
                   for ext in ("png", "pdf", "csv")}
        allowed.add("provenance.json")
        if not re.fullmatch(r"[0-9a-f]{12}", export_id) or filename not in allowed:
            return jsonify(error="File not found."), 404
        with operation_lock:
            exports.cleanup()
            path = (demo.output / export_id / filename).resolve()
            if not path.is_relative_to(demo.output.resolve()) or not path.is_file():
                return jsonify(error="File not found."), 404
            return send_file(path, as_attachment=True, download_name=filename)

    return app


app = create_app()
