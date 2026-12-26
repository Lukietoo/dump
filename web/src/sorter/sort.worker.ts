// Runs the sort off the main thread, so the pile keeps moving while a big dump is worked out.
import type { Tag } from "./labels.ts";
import { sortDump } from "./sort.ts";
import type { PhotoIn } from "./types.ts";

self.onmessage = (e: MessageEvent<{ photos: PhotoIn[]; tags: Tag[]; unreadable: number }>) => {
  const { photos, tags, unreadable } = e.data;
  try {
    self.postMessage(sortDump(photos, tags, unreadable));
  } catch (err) {
    self.postMessage({ error: String(err) });
  }
};
