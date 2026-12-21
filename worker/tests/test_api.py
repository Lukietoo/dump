"""API smoke test with the models swapped for fakes."""
import io

from fastapi.testclient import TestClient
from PIL import Image

from dump_worker import api
from tests.test_worker import FakeEmbedder


def jpg(rgb):
    b = io.BytesIO()
    Image.new("RGB", (64, 48), rgb).save(b, "JPEG")
    return b.getvalue()


def test_upload_sort_and_serve(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "DATA", tmp_path)
    monkeypatch.setattr(api, "embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(api, "face_analyzer", lambda: None)
    c = TestClient(api.app)
    dump = c.post("/dumps").json()["id"]
    assert c.get(f"/dumps/{dump}/layout").status_code == 404
    files = [("files", (f"{i}.jpg", jpg(rgb), "image/jpeg")) for i, rgb in enumerate([(255, 0, 0), (0, 255, 0), (0, 0, 255)])]
    r = c.post(f"/dumps/{dump}/photos", data={"uploader": "alex"}, files=files)
    assert r.json() == {"saved": 3, "uploader": "alex"}
    c.post(f"/dumps/{dump}/photos", data={"uploader": "sam"}, files=[("files", ("x.jpg", jpg((9, 9, 9)), "image/jpeg"))])
    lay = c.get(f"/dumps/{dump}/layout").json()  # TestClient runs background tasks before returning
    assert lay["stats"]["photos"] == 4
    assert c.get(f"/dumps/{dump}/status").json()["version"] == 2
    pid = lay["photos"][0]["id"]
    assert c.get(f"/dumps/{dump}/thumbs/{pid}.jpg").headers["content-type"] == "image/jpeg"
    assert c.get(f"/dumps/{dump}/large/{pid}.jpg").status_code == 200
    assert c.post(f"/dumps/{dump}/mosaic/{pid}?cols=8").status_code == 200
    plan = c.get(f"/dumps/{dump}/mosaic/{pid}/plan?cols=8").json()
    assert len(plan["cells"]) == plan["rows"] * plan["cols"] and pid not in plan["cells"]
    assert c.get("/dumps/nope/layout").status_code == 404
