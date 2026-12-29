"""Run with python -m web.app. Strictly for one local user."""
import ipaddress
import os
from pathlib import Path
import re
import secrets
import shutil
import tempfile
import threading
import time

from flask import Flask, abort, jsonify, request, send_file
from werkzeug.exceptions import HTTPException

if __package__:
    from .detector import configured
    from .pipeline import process
    from .tracking import Invalid
else:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from web.detector import configured
    from web.pipeline import process
    from web.tracking import Invalid


def create_app(model=None):
    app = Flask(__name__, static_folder=None)
    app.config.update(MAX_CONTENT_LENGTH=96 * 1024**2, MAX_FORM_PARTS=3610)
    store = tempfile.TemporaryDirectory(prefix="local-tracks-", ignore_cleanup_errors=True)
    app.extensions["jobs"] = store
    root = Path(store.name)
    lock = threading.Lock()
    origins = {f"http://{host}:{port}" for host in ("127.0.0.1", "localhost") for port in (5173, 8080)}

    def clear_old():
        now = time.time()
        for job in root.iterdir():
            if job.is_dir() and now - job.stat().st_mtime >= 3600:
                try:
                    shutil.rmtree(job)
                except OSError:
                    pass  # Windows may still be streaming an open file.

    @app.before_request
    def local_only():
        if not (request.remote_addr and ipaddress.ip_address(request.remote_addr).is_loopback
                and re.fullmatch(r"(?:localhost|127\.0\.0\.1)(?::\d+)?", request.host)):
            abort(403)
        origin = request.headers.get("Origin")
        if origin and origin not in origins and origin != request.host_url.rstrip("/"):
            abort(403)
        if request.headers.get("Sec-Fetch-Site") == "cross-site" and origin not in origins:
            abort(403)
        if lock.acquire(blocking=False):
            try:
                clear_old()
            finally:
                lock.release()

    @app.after_request
    def secure_response(response):
        origin = request.headers.get("Origin")
        if origin in origins:
            response.headers.update({"Access-Control-Allow-Origin": origin,
                                     "Access-Control-Allow-Methods": "GET,POST,DELETE,OPTIONS",
                                     "Access-Control-Allow-Headers": "Content-Type,Range"})
            response.vary.add("Origin")
        response.headers.update({"X-Content-Type-Options": "nosniff", "Cache-Control": "no-store",
                                 "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer",
                                 "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                                                            "script-src 'self' 'unsafe-inline'; object-src 'none'; "
                                                            "base-uri 'none'; frame-ancestors 'none'"})
        return response

    @app.errorhandler(HTTPException)
    def failure(error):
        text = {404: "任务不存在或已过期。", 403: "仅限本机访问。", 409: "任务正在处理，请稍后再试。",
                413: "上传总大小不能超过 96 MiB，文件数量也有限制。", 503: "未配置本地 ONNX 模型，请改用已有标签。",
                429: "最多保留八个结果，请先删除旧任务。"}.get(error.code, "请求无法处理。")
        response = error.get_response()
        response.data = app.json.dumps(dict(code=str(error.code), error=text))
        response.content_type = "application/json"
        return response

    @app.get("/")
    def index():
        return send_file(Path(__file__).with_name("index.html"))

    @app.get("/api/status")
    def status():
        return jsonify(detection=configured(model))

    @app.get("/hello")
    def hello():
        return "可以访问!"

    @app.post("/api/jobs")
    @app.post("/upload")
    def upload():
        if not lock.acquire(blocking=False):
            abort(409)
        folder = None
        success = False
        try:
            if len(list(root.iterdir())) >= 8:
                abort(429)
            mode = request.form.get("mode", "detect")
            media = request.files.getlist("file")
            labels = request.files.getlist("labels")
            if len(media) != 1 or not media[0].filename:
                raise Invalid("请选择一个视频或图片。")
            suffix = Path(media[0].filename).suffix.lower()
            if suffix not in {".mp4", ".jpg", ".jpeg", ".png"}:
                raise Invalid("只接受 MP4、JPG、JPEG 或 PNG。")
            if mode not in {"detect", "labels"} or (mode == "detect" and labels):
                raise Invalid("请明确选择模型检测或已有标签模式。")
            if mode == "detect" and not configured(model):
                abort(503)
            ident = secrets.token_hex(16)
            folder = root / ident
            folder.mkdir()
            source = folder / ("input" + suffix)
            media[0].save(source)
            stats = process(folder, source, mode, labels, model)
            source.unlink()
            relative = "/api/jobs/" + ident
            stats.update(id=ident, preview_url=relative + "/preview", download_url=relative + "/download",
                         labels_url=relative + "/labels")
            (folder / "ready").touch()
            success = True
            if request.path == "/upload":
                return ident, 200, {"Content-Type": "text/plain"}
            return jsonify(stats), 201
        except Invalid as exc:
            return jsonify(code="invalid", error=str(exc)), 400
        except HTTPException:
            raise
        except Exception:
            app.logger.exception("Processing failed")
            return jsonify(code="processing", error="处理失败，请检查视频编码和本地模型格式。"), 500
        finally:
            if folder and not success:
                shutil.rmtree(folder, ignore_errors=True)
            lock.release()

    def lookup(ident):
        if not re.fullmatch("[a-f0-9]{32}", ident):
            abort(404)
        folder = root / ident
        if not (folder / "ready").is_file():
            abort(404)
        return folder

    @app.get("/image")
    @app.get("/video")
    @app.get("/api/jobs/<ident>/<action>")
    def result(ident=None, action="preview"):
        folder = lookup(ident or request.args.get("path", ""))
        if action not in {"preview", "download", "labels"}:
            abort(404)
        name = "result.mp4" if (folder / "result.mp4").is_file() else "result.jpg"
        if action == "labels":
            name = "labels.zip"
        try:
            return send_file(folder / name, conditional=True, as_attachment=action != "preview")
        except FileNotFoundError:
            abort(404)

    @app.delete("/api/jobs/<ident>")
    def delete(ident):
        if not lock.acquire(blocking=False):
            abort(409)
        try:
            shutil.rmtree(lookup(ident))
            return "", 204
        except OSError:
            abort(409)
        finally:
            lock.release()

    return app


app = create_app(os.environ.get("YOLOV5_ONNX"))

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
