import assert from "node:assert/strict";
import { test } from "node:test";
import { searchView } from "../src/lib/search.ts";

test("changing search terms never displays a previous query's filtered results", () => {
  const red = { dump: "demo", query: "red", hits: new Set(["red-photo"]) };
  assert.deepEqual(searchView("demo", "blue", red), { shown: null, looking: true, noAnswer: false });
  assert.deepEqual(searchView("demo", " red ", red), { shown: red.hits, looking: false, noAnswer: false });
});

test("clearing search never leaves pending or old error text", () => {
  const failed = { dump: "demo", query: "red", hits: null };
  for (const result of [null, failed]) {
    assert.deepEqual(searchView("demo", "   ", result), { shown: null, looking: false, noAnswer: false });
  }
  assert.deepEqual(searchView("demo", "blue", failed), { shown: null, looking: true, noAnswer: false });
});

test("switching dumps, a real empty answer, and a genuine error stay distinct", () => {
  const empty = { dump: "demo", query: "red", hits: new Set<string>() };
  assert.deepEqual(searchView("mine", "red", empty), { shown: null, looking: true, noAnswer: false });
  assert.deepEqual(searchView("demo", "red", empty), { shown: empty.hits, looking: false, noAnswer: false });
  assert.deepEqual(searchView("demo", "red", { ...empty, hits: null }), { shown: null, looking: false, noAnswer: true });
});
