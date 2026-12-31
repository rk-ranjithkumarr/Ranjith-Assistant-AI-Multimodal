import re, time, uuid
from collections import defaultdict, deque
from pathlib import Path
from flask import Flask, abort, jsonify, request, send_from_directory
from PIL import Image
from .models import Engine
from .store import Store

ROOT = Path(__file__).resolve().parent.parent

def create_app(engine=None, data_dir=None):
    data = Path(data_dir or ROOT / "data"); uploads = data / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)
    engine, store = engine or Engine(), Store(data / "app.db")
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
    hits = defaultdict(deque)

    @app.before_request
    def limit():
        if request.method == "POST":
            d, now = hits[request.remote_addr], time.time()
            while d and now - d[0] > 60: d.popleft()
            if len(d) >= 60: abort(429, "Too many requests. Wait a minute.")
            d.append(now)

    def path(id):
        if not re.fullmatch(r"[0-9a-f]{32}", id or "") or not (uploads / f"{id}.png").exists():
            abort(404, "Image not found. Upload it first.")
        return uploads / f"{id}.png"

    def image(id):
        return Image.open(path(id)).convert("RGB")

    def run(op, fn, detail=""):
        t = time.perf_counter(); out = fn(); ms = (time.perf_counter() - t) * 1000
        store.log(op, ms, detail)
        return jsonify(result=out, ms=round(ms))

    def body():
        return request.get_json(silent=True) or {}

    def text(key):
        v = str(body().get(key, "")).strip()
        if not v or len(v) > 300: abort(400, f"'{key}' must be 1 to 300 characters.")
        return v

    @app.errorhandler(Exception)
    def fail(e):
        code = getattr(e, "code", 500)
        if code == 500: app.logger.exception(e)
        return jsonify(error=getattr(e, "description", "Model or server error. Check the terminal log.")), code

    @app.get("/")
    def home(): return send_from_directory(ROOT / "frontend", "index.html")

    @app.get("/images/<id>")
    def serve(id): return send_from_directory(uploads, path(id).name)

    @app.post("/api/upload")
    def upload():
        f = request.files.get("file")
        if not f: abort(400, "Choose an image file.")
        try:
            img = Image.open(f.stream)
            if img.format not in ("JPEG", "PNG", "WEBP"): raise ValueError
            img = img.convert("RGB")
        except Exception:
            abort(400, "Only valid JPEG, PNG or WEBP images are accepted.")
        img.thumbnail((1600, 1600))
        id, name = uuid.uuid4().hex, (f.filename or "image")[:100]
        def work():
            vec = engine.embed(img=img)
            img.save(uploads / f"{id}.png")
            store.add(id, name, vec)
            return {"id": id, "name": name, "width": img.width, "height": img.height}
        return run("upload", work, name)

    @app.post("/api/classify/<id>")
    def classify(id): return run("classify", lambda: engine.classify(image(id)))

    @app.post("/api/caption/<id>")
    def caption(id):
        img, long = image(id), bool(body().get("long"))
        return run("caption", lambda: engine.caption(img, long))

    @app.post("/api/vqa/<id>")
    def vqa(id):
        img, q = image(id), text("question")
        return run("vqa", lambda: engine.answer(img, q), q)

    @app.post("/api/search")
    def search():
        q = text("query")
        return run("search", lambda: store.search(engine.embed(text=q)), q)

    @app.post("/api/similar/<id>")
    def similar(id):
        img = image(id)
        return run("similar", lambda: store.search(engine.embed(img=img), exclude=id))

    @app.post("/api/compare")
    def compare():
        a, b = image(body().get("a")), image(body().get("b"))
        return run("compare", lambda: {
            "clip_similarity": round(float(engine.embed(img=a) @ engine.embed(img=b)), 4),
            "caption_a": engine.caption(a), "caption_b": engine.caption(b)})

    @app.get("/api/stats")
    def stats(): return jsonify(store.stats())
    return app
