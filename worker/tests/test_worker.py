"""Fast tests: no model downloads. A fake embedder stands in for CLIP."""
import json
from datetime import datetime, timedelta

import numpy as np
import pytest
from PIL import Image

from dump_worker import color, layout, mosaic, timeline
from dump_worker.embed import search
from dump_worker.export import export_static
from dump_worker.faces import Face, cluster_people
from dump_worker.imageio import capture_time, list_images, load_rgb
from dump_worker.labels import Tagger
from dump_worker.pipeline import VIEWS, PhotoIn, process


class FakeEmbedder:
    """Embeds by mean color, so identical colors look like duplicates."""

    def images(self, imgs):
        v = np.stack([np.asarray(im.resize((4, 4))).astype(np.float32).ravel() + 1 for im in imgs])
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def solid(rgb, size=(64, 48)):
    return Image.new("RGB", size, rgb)


def save_with_time(img, path, when):
    exif = Image.Exif()
    exif.get_ifd(0x8769)[36867] = when.strftime("%Y:%m:%d %H:%M:%S")
    img.save(path, exif=exif)


def test_duplicate_groups():
    a = np.array([1, 0, 0], np.float32)
    b = np.array([0.99, 0.141, 0], np.float32)
    b /= np.linalg.norm(b)
    c = np.array([0, 1, 0], np.float32)
    g = layout.duplicate_groups(np.stack([a, b, c]), 0.95)
    assert g[0] == g[1] != g[2]


def test_moments_split_on_gap():
    t0 = datetime(2026, 7, 4, 12)
    times = [t0, t0 + timedelta(minutes=10), t0 + timedelta(hours=3), t0 + timedelta(hours=3, minutes=5)]
    assert timeline.moments(times) == [0, 0, 1, 1]
    pos, _ = timeline.time_layout(times, [0, 0, 1, 1])
    assert pos[2, 1] < pos[0, 1]  # later moment is a lower band


def test_dominant_and_signature_color():
    img = Image.new("RGB", (40, 40), (128, 128, 128))
    img.paste((220, 30, 30), (0, 0, 40, 16))  # 40% saturated red, 60% grey
    cols = color.dominant_colors(img, k=2)
    assert abs(sum(c["share"] for c in cols) - 1) < 1e-6
    sig = color.signature_color(cols)
    assert sig[0] > 180 and sig[1] < 80  # the red wins over the bigger grey


def test_color_layout_is_a_sorted_grid():
    cols = [[250, 20, 20], [20, 20, 250], [128, 128, 128], [20, 250, 20], [250, 20, 20]]
    pos, cell = color.color_layout(cols)
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1) + np.eye(5)
    assert d.min() > 0.1 and np.abs(pos).max() <= 1
    # reading order: the grey comes last
    order = sorted(range(5), key=lambda i: (-pos[i, 1], pos[i, 0]))
    assert order[-1] == 2


def test_island_layout_groups_labels():
    pos, centers, _ = layout.island_layout(["a"] * 6 + ["b"] * 4)
    assert set(centers) == {"a", "b"}
    ca, cb = pos[:6].mean(0), pos[6:].mean(0)
    assert np.linalg.norm(ca - cb) > 0.5


def test_mosaic_uses_many_tiles():
    target = Image.new("RGB", (40, 20), (0, 0, 255))
    target.paste((255, 0, 0), (0, 0, 20, 20))
    tiles = [solid((255, 0, 0)), solid((250, 10, 10)), solid((0, 0, 255)), solid((10, 10, 250))]
    plan = mosaic.plan_mosaic(target, tiles, cols=8, reuse_penalty=1.0)
    assert plan.shape == (4, 8)
    assert set(plan[:, :4].ravel()) <= {0, 1} and set(plan[:, 4:].ravel()) <= {2, 3}
    img = mosaic.render_mosaic(plan, tiles, target, tile_px=8)
    assert img.size == (64, 32)


def test_capture_time_reads_exif(tmp_path):
    when = datetime(2026, 12, 20, 18, 30, 5)
    save_with_time(solid((10, 200, 10)), tmp_path / "a.jpg", when)
    got, from_exif = capture_time(tmp_path / "a.jpg")
    assert from_exif and got == when


def test_pipeline_end_to_end(tmp_path):
    t0 = datetime(2026, 12, 20, 10)
    photos = []
    specs = [((200, 40, 40), 0, "alex"), ((200, 40, 40), 2, "alex"), ((40, 40, 200), 5, "sam"),
             ((40, 200, 40), 200, "sam"), ((240, 200, 40), 210, "sam"), ((90, 90, 90), 400, "alex")]
    for k, (rgb, minutes, who) in enumerate(specs):
        img = solid(rgb)
        img.putpixel((k, 0), (k, k, k))  # different bytes -> different ids
        p = tmp_path / f"p{k}.jpg"
        save_with_time(img, p, t0 + timedelta(minutes=minutes))
        photos.append(PhotoIn(p, who))
    out = process(photos, tmp_path / "out", FakeEmbedder(), None, log=lambda *_: None)
    assert out["stats"]["photos"] == 6
    assert (tmp_path / "out" / "layout.json").exists()
    assert len(list((tmp_path / "out" / "thumbs").iterdir())) == 6
    p = sorted(out["photos"], key=lambda x: x["file"])  # the pipeline orders by content id
    assert p[0]["dup_group"] == p[1]["dup_group"]  # the two reds are duplicates
    assert sum(x["is_best"] for x in p if x["dup_group"] == p[0]["dup_group"]) == 1
    assert [x["moment"] for x in p] == [0, 0, 0, 1, 1, 2]
    assert {u["name"] for u in out["uploaders"]} == {"alex", "sam"}
    for x in p:
        assert set(x["pos"]) == set(VIEWS)
        assert set(x["pos_tall"]) == set(VIEWS)
        assert all(abs(v) <= 1.0001 for shape in ("pos", "pos_tall") for xy in x[shape].values() for v in xy)
    assert all(len(m["center"]) == len(m["center_tall"]) == 2 for m in out["moments"])


def test_static_export_has_everything_the_page_asks_for(tmp_path):
    class WithText(FakeEmbedder):
        def text(self, q):  # "red" finds the red photo, anything else finds nothing
            return self.images([solid((200, 40, 40))])[0] * (1 if q == "red" else -1)

    paths = []
    for k, rgb in enumerate([(200, 40, 40), (40, 40, 200), (40, 200, 40)]):
        paths.append(tmp_path / f"s{k}.jpg")
        solid(rgb).save(paths[-1])
    out = process([PhotoIn(p) for p in paths], tmp_path / "out", FakeEmbedder(), None, log=lambda *_: None)
    ids = {p["file"]: p["id"] for p in out["photos"]}
    red = next(i for f, i in ids.items() if "s0" in f)
    dest = tmp_path / "demo"
    found = export_static(tmp_path / "out", dest, WithText(), red, searches=["red", "nothing"], cols=8)
    assert red in found["red"] and found["nothing"] == []
    assert json.loads((dest / "search.json").read_text()) == found
    assert json.loads((dest / "layout.json").read_text())["photos"] == out["photos"]
    view = json.loads((dest / "mosaic.json").read_text())
    assert len(view["cells"]) == len(view["colors"]) == view["rows"] * view["cols"]
    assert set(view["cells"]) <= set(ids.values()) - {red}
    for size in ("thumbs", "large"):
        assert {f.stem for f in (dest / size).iterdir()} == set(ids.values())
    with pytest.raises(ValueError):
        export_static(tmp_path / "out", dest, WithText(), "nope", searches=[])


def test_cache_skips_known_photos(tmp_path):
    calls = []

    class Counting(FakeEmbedder):
        def images(self, imgs):
            calls.append(len(imgs))
            return super().images(imgs)

    paths = []
    for k, rgb in enumerate([(200, 0, 0), (0, 200, 0), (0, 0, 200)]):
        p = tmp_path / f"c{k}.jpg"
        solid(rgb).save(p)
        paths.append(p)
    cache = tmp_path / "cache"
    process([PhotoIn(p) for p in paths[:2]], tmp_path / "o1", Counting(), None, cache_dir=cache, log=lambda *_: None)
    out = process([PhotoIn(p) for p in paths], tmp_path / "o2", Counting(), None, cache_dir=cache, log=lambda *_: None)
    assert calls == [2, 1]  # second run only embeds the new photo
    assert out["stats"]["new"] == 1 and len(list((tmp_path / "o2" / "thumbs").iterdir())) == 3


def test_declutter_separates_points():
    pos = layout.declutter(np.zeros((20, 2)), 0.1)
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1) + np.eye(20)
    assert d.min() > 0.05


def cell_size(block):
    d = np.abs(block[:, None] - block[None]).max(-1) + 9 * np.eye(len(block))
    return d.min()


@pytest.mark.parametrize("sizes", [[32, 31, 27, 25, 21, 20, 17, 14, 5], [200, 1, 1, 1], [8] * 30, [3, 2, 1]])
@pytest.mark.parametrize("aspect", [layout.WIDE, layout.TALL])
def test_region_layout_tiles_and_islands_do_not_overlap(sizes, aspect):
    ids = np.repeat(np.arange(len(sizes)), sizes)
    anchor = np.random.default_rng(0).normal(size=(len(sizes), 2))[ids]
    pos, tops, unit = layout.region_layout(anchor, ids, [0.0] * len(ids), aspect)
    assert np.abs(pos).max() <= 1
    cell = cell_size(pos[ids == int(np.argmax(sizes))])
    assert cell == pytest.approx(unit)
    for a in range(len(sizes)):
        x, top = tops[a]
        assert top >= pos[ids == a][:, 1].max()
        for b in range(len(sizes)):
            if a != b:
                gap = np.abs(pos[ids == a][:, None] - pos[ids == b][None]).max(-1).min()
                assert gap > 1.2 * cell  # tiles are one cell wide, so more than a cell apart = daylight between
                near = (np.abs(pos[ids == b][:, 0] - x) < cell / 2) & (pos[ids == b][:, 1] > top)
                assert not near.any() or pos[ids == b][near][:, 1].min() - top > cell  # room for the label


def test_tall_views_fit_a_phone_better_than_wide_ones():
    phone = 0.62  # width / height
    ids = np.repeat(np.arange(9), [32, 31, 27, 25, 21, 20, 17, 14, 5])
    t0 = datetime(2026, 7, 4, 12)
    times = [t0 + timedelta(hours=2 * int(m), minutes=k) for k, m in enumerate(ids)]
    colors = [[int(c) for c in rgb] for rgb in np.random.default_rng(0).integers(0, 255, (len(ids), 3))]

    def photo_size(pos, cell):
        w, h = np.ptp(pos, axis=0) + cell
        return cell / max(w / phone, h)  # as a share of the screen's height

    for wide, tall in [
        (layout.island_layout(ids.tolist()), layout.island_layout(ids.tolist(), aspect=layout.TALL)),
        (timeline.time_layout(times, ids.tolist()), timeline.tall_time_layout(times, ids.tolist(), layout.TALL)),
        (color.color_layout(colors), color.color_layout(colors, layout.TALL)),
    ]:
        assert photo_size(tall[0], tall[-1]) > 1.3 * photo_size(wide[0], wide[-1])


@pytest.mark.parametrize("sizes", [[23] * 9, [200, 1, 1], [1], [3, 2]])
def test_tall_time_layout_keeps_order_and_room_for_labels(sizes):
    ids = np.repeat(np.arange(len(sizes)), sizes).tolist()
    t0 = datetime(2026, 7, 4, 12)
    times = [t0 + timedelta(hours=9 * m, minutes=k) for k, m in enumerate(ids)]
    pos, cell = timeline.tall_time_layout(times, ids, layout.TALL)
    assert np.abs(pos).max() + cell / 2 <= 1 + 1e-9
    reading = sorted(range(len(ids)), key=lambda i: (-round(pos[i, 1], 6), pos[i, 0]))
    assert reading == list(range(len(ids)))  # left to right, top to bottom is time order
    for m in range(1, len(sizes)):
        above, below = pos[np.array(ids) == m - 1], pos[np.array(ids) == m]
        assert above[:, 1].min() - below[:, 1].max() > 1.4 * cell  # a label fits between two moments


def test_disc_keeps_the_first_photo_in_the_middle():
    for n in (1, 2, 5, 25, 60):
        d = layout.disc(n)
        assert len({tuple(p) for p in d.round(3).tolist()}) == n
        assert np.hypot(*d[0]) <= np.hypot(*d.T).min() + 1.01


def test_region_clusters_splits_an_oversized_merge():
    # 6 tight blobs of 12 plus two blobs of 30 that sit close together: k-means at k=7 merges
    # the pair, and the oversize rule should split it back apart.
    rng = np.random.default_rng(0)
    blobs = [rng.normal(c, 0.05, (12, 2)) for c in [(0, 9), (9, 0), (-9, 0), (0, -9), (7, 7), (-7, -7)]]
    a, b = rng.normal((3, 3), 0.05, (30, 2)), rng.normal((3.6, 3), 0.05, (30, 2))
    x = np.vstack(blobs + [a, b])
    lab = layout.region_clusters(x, k=7)
    assert len(set(lab[-60:-30])) == 1 and len(set(lab[-30:])) == 1
    assert lab[-60] != lab[-1]


def fake_faces(spec, noise, seed=0):
    """Unit vectors around a few random directions: spec = photos per person."""
    rng = np.random.default_rng(seed)
    out = []
    for n in spec:
        base = rng.normal(size=128)
        for _ in range(n):
            v = base / np.linalg.norm(base) + rng.normal(size=128) * noise / np.sqrt(128)
            out.append(Face(box=[0, 0, 40, 40], score=0.9, embedding=(v / np.linalg.norm(v)).astype(np.float32)))
    return out


def test_people_one_person_two_people_and_strangers():
    faces = fake_faces([8], 0.8)
    assert cluster_people(faces) == 1 and {f.person for f in faces} == {0}
    faces = fake_faces([4, 9, 1, 1, 2], 0.8)  # two friends, then people seen once or twice
    assert cluster_people(faces) == 2
    assert [f.person for f in faces] == [1] * 4 + [0] * 9 + [-1] * 4
    assert cluster_people([]) == 0


def test_search_returns_nothing_when_nothing_matches():
    vecs = np.eye(4, dtype=np.float32)
    assert search(np.array([0.1, 0.12, 0.05, 0.0]), vecs) == []
    assert [i for i, _ in search(np.array([0.30, 0.28, 0.10, 0.0]), vecs)] == [0, 1]


def test_heic_photos_load(tmp_path):
    import pillow_heif

    pillow_heif.from_pillow(solid((200, 30, 30))).save(tmp_path / "IMG_1.HEIC")
    assert [p.name for p in list_images(tmp_path)] == ["IMG_1.HEIC"]
    r, g, b = load_rgb(tmp_path / "IMG_1.HEIC").getpixel((10, 10))
    assert r > 170 and g < 70 and b < 70


def test_weak_groups_get_no_name():
    tags = ["beach", "forest", "snow"]

    class T:
        def text(self, q):
            return np.eye(3, dtype=np.float32)[tags.index(q.removeprefix("a photo of "))]

    tagger = Tagger(T(), tags)
    emb = np.array([[1, 0, 0]] * 6 + [[0, 1, 0]] * 6 + [[0.5, 0.5, 0]] * 6, np.float32)
    z, raw = tagger.zscores(emb), tagger.affinity(emb)
    groups = [(z[a : a + 6], raw[a : a + 6]) for a in (0, 6, 12)]
    assert tagger.name_groups(groups) == ["beach", "forest", None]
    assert tagger.name_group(z[:1], raw[:1]) is None  # one photo is not enough evidence


def test_result_does_not_depend_on_photo_order(tmp_path):
    rng = np.random.default_rng(1)
    photos = []
    for i in range(12):
        solid(tuple(int(v) for v in rng.integers(0, 255, 3))).save(tmp_path / f"{i}.png")
        photos.append(PhotoIn(tmp_path / f"{i}.png"))
    a = process(photos, tmp_path / "a", FakeEmbedder(), log=lambda *_: None)
    b = process(photos[::-1], tmp_path / "b", FakeEmbedder(), log=lambda *_: None)
    assert a["photos"] == b["photos"] and a["regions"] == b["regions"]


def test_look_groups_by_place_not_person():
    from sklearn.metrics import adjusted_rand_score

    from dump_worker.layout import region_clusters
    from dump_worker.pipeline import _minus_subject

    rng = np.random.default_rng(0)
    who, place = np.repeat([0, 1, 2], 24), np.tile(np.repeat([0, 1, 2, 3], 6), 3)
    looks, places = rng.normal(0, 4, (3, 10)), rng.normal(0, 2, (4, 10))  # who is in a photo outweighs where it is
    x = looks[who] + places[place] + rng.normal(0, 0.3, (72, 10))
    found = region_clusters(_minus_subject(x, who.tolist(), place.tolist()), k=4)
    assert adjusted_rand_score(place, found) > 0.95
    # someone seen in one place only keeps that place: there's nothing to compare it with
    alone = _minus_subject(x[:12], [0] * 12, [0] * 12)
    assert np.allclose(alone, x[:12] - x[:12].mean(0))


def test_look_trusts_content_over_color():
    """Real photos of one place come in many colors, so a color that disagrees must not split it."""
    from sklearn.metrics import adjusted_rand_score

    from dump_worker.layout import region_clusters
    from dump_worker.pipeline import NOBODY, scene_features

    rng = np.random.default_rng(0)
    place = np.repeat([0, 1, 2, 3], 12)
    emb = rng.normal(0, 1, (4, 64))[place] + rng.normal(0, 0.6, (48, 64))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    rgb = rng.permutation(np.repeat([[230, 120, 40], [40, 90, 200], [60, 160, 60], [240, 240, 240]], 12, axis=0))
    records = [{"colors": [{"rgb": c.tolist(), "share": 1.0}]} for c in rgb]
    found = region_clusters(scene_features(emb, records, [NOBODY] * 48, place.tolist()), k=4)
    assert adjusted_rand_score(place, found) > 0.95


@pytest.mark.parametrize("places,each", [(8, 3), (2, 12), (5, 5)])
def test_a_small_set_finds_its_own_number_of_places(places, each):
    rng = np.random.default_rng(0)
    place = np.repeat(np.arange(places), each)
    found = layout.region_clusters(rng.normal(0, 1, (places, 32))[place] + rng.normal(0, 0.3, (len(place), 32)))
    assert len({(a, b) for a, b in zip(place, found)}) == len(set(found)) == places


def test_photos_without_dates_are_still_grouped_by_place():
    from sklearn.metrics import adjusted_rand_score

    from dump_worker.pipeline import _minus_subject

    rng = np.random.default_rng(0)
    who, place = np.repeat([0, 1, 2], 20), np.tile(np.repeat([0, 1, 2, 3], 5), 3)
    x = rng.normal(0, 4, (3, 10))[who] + rng.normal(0, 2, (4, 10))[place] + rng.normal(0, 0.3, (60, 10))
    found = layout.region_clusters(_minus_subject(x, who.tolist(), [0] * 60))  # no dates: all one moment
    assert adjusted_rand_score(place, found) > 0.95


def test_groups_without_a_name_are_not_joined(tmp_path):
    photos = []
    for k, c in enumerate([(230, 40, 40), (40, 200, 60), (50, 60, 220)]):
        for i in range(4):
            solid(tuple(v + i for v in c)).save(tmp_path / f"{k}{i}.png")
            photos.append(PhotoIn(tmp_path / f"{k}{i}.png"))
    out = process(photos, tmp_path / "out", FakeEmbedder(), log=lambda *_: None)
    assert [r["count"] for r in out["regions"]] == [4, 4, 4]
    assert [r["name"] for r in out["regions"]] == [None] * 3
    assert all(len({p["file"][0] for p in out["photos"] if p["region"] == r["id"]}) == 1 for r in out["regions"])
