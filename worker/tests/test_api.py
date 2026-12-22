"""API tests with the models swapped for fakes."""
import io
import threading
import time
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from dump_worker import api
from dump_worker.faces import Face
from tests.test_worker import FakeEmbedder


def jpg(rgb):
    b = io.BytesIO()
    Image.new("RGB", (64, 48), rgb).save(b, "JPEG")
    return b.getvalue()


@pytest.fixture
def c(tmp_path, monkeypatch):
    fake = FakeEmbedder()
    monkeypatch.setattr(api, "DATA", tmp_path)
    monkeypatch.setattr(api, "embedder", lambda: fake)
    monkeypatch.setattr(api, "face_analyzer", lambda: None)
    return TestClient(api.app)


def send(c, dump, uploader, *files, **data):
    return c.post(f"/dumps/{dump}/photos", data={"uploader": uploader, **data},
                  files=[("files", (name, body, "image/jpeg")) for name, body in files]).json()


def test_upload_sort_and_serve(c):
    dump = c.post("/dumps").json()["id"]
    assert c.get(f"/dumps/{dump}/layout").status_code == 404
    files = [("files", (f"{i}.jpg", jpg(rgb), "image/jpeg")) for i, rgb in enumerate([(255, 0, 0), (0, 255, 0), (0, 0, 255)])]
    r = c.post(f"/dumps/{dump}/photos", data={"uploader": "alex"}, files=files)
    assert r.json() == {"saved": 3, "skipped": 0, "uploader": "alex"}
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


def test_broken_files_do_not_block_the_dump(c):
    dump = c.post("/dumps").json()["id"]
    r = send(c, dump, "alex", ("bad.jpg", b"\xff\xd8 nope"), ("empty.png", b""), ("ok.jpg", jpg((255, 0, 0))), ("clip.mov", b"video"))
    assert (r["saved"], r["skipped"]) == (3, 1)
    lay = c.get(f"/dumps/{dump}/layout").json()
    assert lay["stats"]["photos"] == 1 and lay["stats"]["unreadable"] == 2
    st = c.get(f"/dumps/{dump}/status").json()
    assert st["sorted"] == st["photos"] == 3 and not st["processing"] and st["error"] is None


def test_uploader_names_keep_spaces_and_accents(c):
    dump = c.post("/dumps").json()["id"]
    for i, who in enumerate(["José R.", "josé r. ", "../../etc", "李", "  "]):
        send(c, dump, who, ("a.jpg", jpg((i * 40, 0, 0))))
    names = {u["name"]: u["count"] for u in c.get(f"/dumps/{dump}/layout").json()["uploaders"]}
    assert names == {"José R.": 2, "../../etc": 1, "李": 1, "you": 1}


def test_same_photo_twice_is_one_photo(c):
    dump = c.post("/dumps").json()["id"]
    for _ in range(2):
        send(c, dump, "sam", ("a.jpg", jpg((1, 2, 3))))
    assert c.get(f"/dumps/{dump}/status").json()["photos"] == 1


def test_file_time_is_used_when_there_is_no_exif(c):
    dump = c.post("/dumps").json()["id"]
    send(c, dump, "sam", ("a.jpg", jpg((1, 2, 3))), taken="2026-07-17T17:30:00")
    assert c.get(f"/dumps/{dump}/layout").json()["photos"][0]["time"] == "2026-07-17T17:30:00"


def test_uploads_during_a_sort_are_never_lost(c, monkeypatch):
    dump = c.post("/dumps").json()["id"]
    (up := api.DATA / dump / "uploads" / "sam").mkdir()
    active, overlaps, seen = [], [], []

    def slow(d):
        overlaps.append(len(active))
        active.append(1)
        n = len(api.list_images(d / "uploads"))
        time.sleep(0.01)
        seen.append(n)
        active.pop()

    monkeypatch.setattr(api, "_sort", slow)

    def add(i):
        time.sleep(i * 0.003)
        (up / f"{i}.jpg").write_bytes(b"x")
        api.reprocess(dump)

    ts = [threading.Thread(target=add, args=(i,)) for i in range(30)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert seen[-1] == 30 and max(overlaps) == 0
    assert dump not in api._running and dump not in api._pending


def test_a_failed_sort_is_reported_and_the_next_one_recovers(c, monkeypatch):
    dump = c.post("/dumps").json()["id"]
    real = api._sort
    monkeypatch.setattr(api, "_sort", lambda d: 1 / 0)
    send(c, dump, "sam", ("a.jpg", jpg((1, 2, 3))))
    st = c.get(f"/dumps/{dump}/status").json()
    assert "ZeroDivisionError" in st["error"] and not st["processing"]
    monkeypatch.setattr(api, "_sort", real)
    send(c, dump, "sam", ("b.jpg", jpg((3, 2, 1))))
    st = c.get(f"/dumps/{dump}/status").json()
    assert st["error"] is None and st["sorted"] == 2


def test_photos_left_unsorted_by_a_restart_get_sorted(c):
    dump = c.post("/dumps").json()["id"]
    (up := api.DATA / dump / "uploads" / "sam").mkdir()
    (up / "a.jpg").write_bytes(jpg((1, 2, 3)))
    assert c.get(f"/dumps/{dump}/status").json()["processing"]
    for _ in range(200):
        if (st := c.get(f"/dumps/{dump}/status").json())["sorted"] == 1:
            break
        time.sleep(0.02)
    assert st["sorted"] == 1


class FakeFaces:
    """One face per photo; red photos are one person, blue ones another."""

    def analyze(self, bgr):
        v = np.zeros(128, np.float32)
        v[0 if bgr[..., 2].mean() > bgr[..., 0].mean() else 1] = 1
        return [Face(box=[4.0, 4.0, 20.0, 20.0], score=0.9, embedding=v)]


def test_a_name_follows_the_face_when_person_numbers_change(c, monkeypatch):
    monkeypatch.setattr(api, "face_analyzer", lambda: FakeFaces())
    dump = c.post("/dumps").json()["id"]
    people = lambda: {p["name"]: p["count"] for p in c.get(f"/dumps/{dump}/layout").json()["people"]}
    send(c, dump, "sam", *[(f"r{i}.jpg", jpg((180 + 15 * i, 0, 0))) for i in range(4)], *[(f"b{i}.jpg", jpg((0, 0, 180 + 15 * i))) for i in range(3)])
    assert people() == {"Person 1": 4, "Person 2": 3}
    assert c.post(f"/dumps/{dump}/people/0", json={"name": " Maya  R "}).json() == {"name": "Maya R"}
    assert people() == {"Maya R": 4, "Person 2": 3}
    send(c, dump, "sam", *[(f"c{i}.jpg", jpg((0, 60, 180 + 15 * i))) for i in range(5)])  # the other person now has more photos
    assert people() == {"Person 1": 8, "Maya R": 4}
    c.post(f"/dumps/{dump}/people/1", json={"name": ""})
    assert people() == {"Person 1": 8, "Person 2": 4}
    assert c.post(f"/dumps/{dump}/people/9", json={"name": "x"}).status_code == 404


def test_carousel_zip_has_the_chosen_slides_in_order(c):
    dump = c.post("/dumps").json()["id"]
    send(c, dump, "sam", ("r.jpg", jpg((250, 0, 0))), ("b.jpg", jpg((0, 0, 250))))
    by_red = sorted(c.get(f"/dumps/{dump}/layout").json()["photos"], key=lambda p: p["signature"][0])
    r = c.get(f"/dumps/{dump}/carousel.zip", params={"ids": ",".join(p["id"] for p in by_red)})
    z = zipfile.ZipFile(io.BytesIO(r.content))
    assert z.namelist() == ["dump-01.jpg", "dump-02.jpg"]
    a, b = (Image.open(z.open(n)) for n in z.namelist())
    assert a.size == b.size == (1080, 1350) and a.getpixel((5, 5))[2] > 200 and b.getpixel((5, 5))[0] > 200
    assert c.get(f"/dumps/{dump}/carousel.zip", params={"ids": "../../x"}).status_code == 404
