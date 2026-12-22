import assert from "node:assert/strict";
import test from "node:test";
import { findPage, sitemap } from "../src/pages.js";

const id = "a".repeat(64);
const run = {
  id, rank: 1, nickname: '<script>"x"</script>', cpu: "Intel(R) Core(TM) i7-10700 CPU @ 2.90GHz",
  gpu: "AMD Radeon RX 6600 (RADV NAVI23) (Vulkan)", os: "Linux", run_at: 1.7e9, submitted_at: 1.7e9,
  overall: 999.4, score_cpu: 1, score_memory: 2, score_gpu: 3, score_storage: 4,
};
const db = { top: async () => [run], run: async (x) => (x === id ? run : null) };

test("pages describe their content and escape user text", async () => {
  const home = await findPage("/", db);
  const page = await findPage(`/run/${id}`, db);
  assert.equal(page.title, "Intel Core i7-10700 + AMD Radeon RX 6600 (RADV NAVI23): 999 - ferrobench");
  for (const p of [home, page]) {
    assert.ok(!p.body.includes("<script"));
    assert.ok(p.body.includes("&#60;script&#62;"));
  }
});

test("unknown pages are not found", async () => {
  for (const path of ["/nope", "/run/1", `/run/${"b".repeat(64)}`]) assert.equal(await findPage(path, db), null);
});

test("the sitemap lists every page", () => {
  const xml = sitemap([run]);
  assert.equal(xml.match(/<loc>/g).length, 3);
  assert.ok(xml.includes(`https://ferrobench.dev/run/${id}</loc><lastmod>2023-11-14`));
});
