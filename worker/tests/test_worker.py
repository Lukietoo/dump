"""Fast tests: no model downloads. A fake embedder stands in for CLIP."""
from datetime import datetime, timedelta

import numpy as np
from PIL import Image

from dump_worker import color, layout, mosaic, timeline
from dump_worker.imageio import capture_time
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
    pos = timeline.time_layout(times, [0, 0, 1, 1])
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
    pos = color.color_layout(cols)
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1) + np.eye(5)
    assert d.min() > 0.1 and np.abs(pos).max() <= 1
    # reading order: the grey comes last
    order = sorted(range(5), key=lambda i: (-pos[i, 1], pos[i, 0]))
    assert order[-1] == 2


def test_island_layout_groups_labels():
    pos, centers = layout.island_layout(["a"] * 6 + ["b"] * 4)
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
    p = out["photos"]
    assert p[0]["dup_group"] == p[1]["dup_group"]  # the two reds are duplicates
    assert sum(x["is_best"] for x in p if x["dup_group"] == p[0]["dup_group"]) == 1
    assert [x["moment"] for x in p] == [0, 0, 0, 1, 1, 2]
    assert {u["name"] for u in out["uploaders"]} == {"alex", "sam"}
    for x in p:
        assert set(x["pos"]) == set(VIEWS)
        assert all(abs(v) <= 1.0001 for xy in x["pos"].values() for v in xy)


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


def test_region_layout_islands_do_not_touch():
    rng = np.random.default_rng(0)
    ids = np.repeat(np.arange(4), [30, 20, 10, 5])
    anchor = rng.normal(0, 0.01, (65, 2))  # all anchors piled up: worst case
    pos, tops = layout.region_layout(anchor, ids, list(rng.random(65)))
    assert set(tops) == {0, 1, 2, 3} and np.abs(pos).max() <= 1.0001
    cents = np.array([pos[ids == r].mean(0) for r in range(4)])
    rads = np.array([np.linalg.norm(pos[ids == r] - cents[r], axis=1).max() for r in range(4)])
    for a in range(4):
        for b in range(a + 1, 4):
            assert np.linalg.norm(cents[a] - cents[b]) > rads[a] + rads[b]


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


def test_island_layout_islands_do_not_touch():
    pos, tops = layout.island_layout(["a"] * 30 + ["b"] * 10 + ["c"] * 5)
    groups = [pos[:30], pos[30:40], pos[40:]]
    for i in range(3):
        for j in range(i + 1, 3):
            d = np.linalg.norm(groups[i][:, None] - groups[j][None], axis=-1).min()
            assert d > 0.02
