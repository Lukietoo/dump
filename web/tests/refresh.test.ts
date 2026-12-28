import assert from "node:assert/strict";
import { test } from "node:test";
import { createDumpRefresher } from "../src/lib/refresh.ts";

function deferred<T>() {
  let resolve!: (v: T) => void;
  let reject!: (e: unknown) => void;
  const promise = new Promise<T>((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
}

type Status = { version: number; photos: number };
function harness() {
  const refresher = createDumpRefresher<Status, string>();
  const events: string[] = [];
  return { refresher, events, updates: {
    status: (s: Status) => events.push(`status:${s.photos}`),
    layout: (layout: string) => events.push(`layout:${layout}`),
    ok: () => events.push("ok"),
    error: (error: unknown) => events.push(`error:${String(error)}`),
  } };
}

test("the slow demo layout cannot replace the visitor's own dump", async () => {
  const { refresher, events, updates } = harness();
  const delayed = deferred<string>();
  const entered = deferred<void>();
  refresher.activate("demo");
  const old = refresher.refresh("demo", {
    status: async () => ({ version: 1, photos: 170 }),
    layout: async () => { entered.resolve(); return delayed.promise; },
  }, updates);
  await entered.promise;
  refresher.invalidate(); // same immediate invalidation as openDump in DumpView
  events.length = 0;
  refresher.activate("mine");
  await refresher.refresh("mine", {
    status: async () => ({ version: 1, photos: 2 }),
    layout: async () => "only my two photos",
  }, updates);
  delayed.resolve("170 demo photos");
  await old;
  assert.deepEqual(events, ["status:2", "layout:only my two photos", "ok"]);
});

test("a late rejected status does not mark a different dump offline", async () => {
  const { refresher, events, updates } = harness();
  const delayed = deferred<Status>();
  refresher.activate("mine");
  const old = refresher.refresh("mine", { status: () => delayed.promise, layout: async () => "my photos" }, updates);
  refresher.invalidate();
  refresher.activate("demo");
  await refresher.refresh("demo", {
    status: async () => ({ version: 1, photos: 170 }),
    layout: async () => "demo photos",
  }, updates);
  delayed.reject(new Error("offline"));
  await old;
  assert.deepEqual(events, ["status:170", "layout:demo photos", "ok"]);
});

test("a focus refresh cannot be overwritten by an older in-flight poll", async () => {
  const { refresher, events, updates } = harness();
  const delayed = deferred<string>();
  const entered = deferred<void>();
  refresher.activate("mine");
  const old = refresher.refresh("mine", {
    status: async () => ({ version: 1, photos: 1 }),
    layout: async () => { entered.resolve(); return delayed.promise; },
  }, updates);
  await entered.promise;
  events.length = 0;
  await refresher.refresh("mine", {
    status: async () => ({ version: 2, photos: 2 }),
    layout: async () => "new layout",
  }, updates);
  delayed.resolve("old layout");
  await old;
  let redundantLayout = false;
  await refresher.refresh("mine", {
    status: async () => ({ version: 2, photos: 2 }),
    layout: async () => { redundantLayout = true; return "new layout"; },
  }, updates);
  assert.deepEqual(events, ["status:2", "layout:new layout", "ok", "status:2", "ok"]);
  assert.equal(redundantLayout, false);
});

test("a failed layout load retries the same version", async () => {
  const { refresher, events, updates } = harness();
  refresher.activate("mine");
  await refresher.refresh("mine", {
    status: async () => ({ version: 1, photos: 2 }),
    layout: async () => { throw new Error("layout failed"); },
  }, updates);
  await refresher.refresh("mine", {
    status: async () => ({ version: 1, photos: 2 }),
    layout: async () => "retry worked",
  }, updates);
  assert.deepEqual(events, ["status:2", "error:Error: layout failed", "status:2", "layout:retry worked", "ok"]);
});

test("callbacks from a previous dump or an unmounted view cannot start more requests", async () => {
  const { refresher, events, updates } = harness();
  let statusCalls = 0;
  const readers = {
    status: async () => { statusCalls++; return { version: 1, photos: 1 }; },
    layout: async () => "one photo",
  };
  refresher.activate("mine");
  refresher.invalidate();
  await refresher.refresh("mine", readers, updates);
  refresher.activate("demo");
  await refresher.refresh("mine", readers, updates);
  assert.equal(statusCalls, 0);
  assert.deepEqual(events, []);
});
