import assert from "node:assert/strict";
import { test } from "node:test";
import type { Layout, Photo } from "../src/lib/api.ts";
import { groupPhotos, stepPhoto } from "../src/lib/groups.ts";

// The full album orders groups A, B, C. Only two A, all three B and one C match,
// so the search gallery actually shows B, A, C.
const photo = (id: string): Photo => ({ id, uploader: id[0], score: Number(id[1]), is_best: true } as Photo);
const layout = { photos: ["A1", "A2", "A3", "A4", "B1", "B2", "B3", "C1", "C2"].map(photo) } as Layout;
const hits = new Set(["A1", "A2", "B1", "B2", "B3", "C1"]);

test("arrow keys and swipes follow the filtered gallery order in both directions and wrap", () => {
  const visible = groupPhotos(layout, "uploader", hits).flatMap((g) => g.photos);
  assert.deepEqual(visible.map((p) => p.id), ["B3", "B2", "B1", "A2", "A1", "C1"]);
  for (const [k, current] of visible.entries()) {
    assert.equal(stepPhoto(layout, "uploader", hits, current, 1), visible[(k + 1) % visible.length]);
    assert.equal(stepPhoto(layout, "uploader", hits, current, -1), visible[(k + visible.length - 1) % visible.length]);
  }
});

test("a dimmed map photo still navigates the full dump, and one match stays on itself", () => {
  const current = layout.photos[2];
  assert.equal(stepPhoto(layout, "uploader", hits, current, 1)?.id, "A2");
  assert.equal(stepPhoto(layout, "uploader", null, current, -1)?.id, "A4");
  assert.equal(stepPhoto(layout, "uploader", new Set([current.id]), current, 1), current);
  assert.equal(stepPhoto(layout, "uploader", hits, null, -1), null);
});
