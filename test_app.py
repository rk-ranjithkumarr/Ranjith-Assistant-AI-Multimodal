import io
import numpy as np
from PIL import Image
from app.main import create_app

class Fake:  # test double: checks the app, not model quality
    def embed(self, img=None, text=None): return np.array([1, 0], "float32")
    def caption(self, img, long=False): return "x"
    def answer(self, img, q): return "y"

def client(tmp_path): return create_app(Fake(), tmp_path).test_client()

def png():
    b = io.BytesIO(); Image.new("RGB", (8, 8)).save(b, "PNG"); b.seek(0); return b

def test_flow(tmp_path):
    c = client(tmp_path)
    id = c.post("/api/upload", data={"file": (png(), "a.png")}).json["result"]["id"]
    assert c.post("/api/search", json={"query": "cat"}).json["result"][0]["id"] == id
    assert c.post(f"/api/vqa/{id}", json={"question": "what?"}).json["result"] == "y"
    assert c.post("/api/compare", json={"a": id, "b": id}).json["result"]["clip_similarity"] == 1
    assert c.get("/api/stats").json["images"] == 1

def test_rejects_bad_input(tmp_path):
    c = client(tmp_path)
    assert c.post("/api/upload", data={"file": (io.BytesIO(b"nope"), "a.png")}).status_code == 400
    assert c.post("/api/search", json={"query": ""}).status_code == 400
    assert c.get("/images/..%2Fapp.db").status_code == 404
