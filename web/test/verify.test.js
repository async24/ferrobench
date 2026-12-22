import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { registerHooks } from "node:module";
import test from "node:test";

// The Worker's bundler loads JSON without an import attribute; Node needs one.
registerHooks({
  load(url, context, next) {
    if (!url.endsWith(".json")) return next(url, context);
    return { format: "module", shortCircuit: true, source: `export default ${readFileSync(new URL(url), "utf8")}` };
  },
});
const { Rejected, cleanNickname, normalise, verify } = await import("../src/verify.js");
const reference = JSON.parse(readFileSync(new URL("../src/reference.json", import.meta.url), "utf8"));

const hex = (buffer) => Buffer.from(buffer).toString("hex");
const pair = await crypto.subtle.generateKey("Ed25519", true, ["sign", "verify"]);
const publicKey = hex(await crypto.subtle.exportKey("raw", pair.publicKey));
const KEYS = { [publicKey.slice(0, 8)]: publicKey };

/** A report in which every test scores 1000. */
function report() {
  return {
    seed: "00",
    timestamp_unix: 1_700_000_000,
    elapsed_secs: 1000,
    build: { version: "0.1.0", workload_version: reference.workload_version, profile: "release" },
    system: { os: "Linux", cpu: "CPU", gpu: "GPU", logical_threads: 8 },
    settings: { quick: false, threads: 8, storage_size_bytes: 512 * 2 ** 20, harness: { fixed_iters: null } },
    results: Object.entries(reference.tests).map(([id, ref]) => ({
      id, status: { state: "passed" }, verified: true, work_per_run: ref, samples_secs: [1.5, 1, 0.5, 1],
      throughput: ref, score: 1000, flags: [], notes: [],
    })),
    summary: { overall: 1000 },
    flags: [],
  };
}

/** Signs like `sign` in src/submit.rs. */
async function sign(data, key = pair.privateKey) {
  const text = JSON.stringify(data, null, 2);
  const signature = await crypto.subtle.sign("Ed25519", key, new TextEncoder().encode(`ferrobench-report-v1\n${text}`));
  return `${text.slice(0, -2)},\n  "signature": "v1:${publicKey.slice(0, 8)}:${hex(signature)}"\n}`;
}
const rejects = (text, pattern, keys = KEYS) =>
  assert.rejects(verify(text, keys), (e) => e instanceof Rejected && pattern.test(e.message));

test("accepts a genuine report and recomputes its scores", async () => {
  const { scores } = await verify(await sign(report()), KEYS);
  for (const s of Object.values(scores)) assert.ok(Math.abs(s - 1000) < 1e-6);
  assert.equal(Object.keys(scores).length, 5);
});

test("survives changed line endings", async () => {
  const text = (await sign(report())).replace(/\n/g, "\r\n") + "\r\n";
  await verify(normalise(text), KEYS);
});

test("rejects edited, unsigned and foreign reports", async () => {
  const text = await sign(report());
  await rejects(text.replace('"score": 1000', '"score": 1001'), /changed after the run/);
  await rejects(text.replace('"cpu": "CPU"', '"cpu": "XPU"'), /changed after the run/);
  await rejects(JSON.stringify(report(), null, 2), /not signed/);
  await rejects(text, /no longer accepted/, {});
  const other = await crypto.subtle.generateKey("Ed25519", true, ["sign", "verify"]);
  await rejects(await sign(report(), other.privateKey), /changed after the run/);
});

test("rejects signed reports that break the rules", async () => {
  const cases = [
    [(r) => { r.settings.quick = true; }, /Quick runs/],
    [(r) => { r.settings.threads = 4; }, /default settings/],
    [(r) => { r.settings.harness.fixed_iters = 3; }, /default settings/],
    [(r) => { r.build.workload_version = 1; }, /workload/],
    [(r) => { r.build.profile = "debug"; }, /Debug/],
    [(r) => { r.results.pop(); }, /incomplete/],
    [(r) => { r.results[1] = r.results[0]; }, /incomplete/],
    [(r) => { r.results[0].status = { state: "failed", reason: "x" }; }, /did not pass/],
    [(r) => { r.results[0].score = 2000; }, /does not match its samples/],
    [(r) => { r.results[0].samples_secs = [0, 0, 0]; }, /invalid samples/],
    [(r) => { r.results.find((t) => t.id.startsWith("storage.")).notes = ["RAM disk"]; }, /real drive/],
    [(r) => { r.summary.overall = 5000; }, /overall score/],
    [(r) => { r.elapsed_secs = 5; }, /shorter than/],
    [(r) => { r.timestamp_unix = 99_999_999_999; }, /future/],
  ];
  for (const [change, pattern] of cases) {
    const r = report();
    change(r);
    await rejects(await sign(r), pattern);
  }
});

test("cleans nicknames", () => {
  assert.equal(cleanNickname("  a \u202e\n b "), "a b");
  assert.equal(cleanNickname("\u200b"), "anonymous");
  assert.equal(cleanNickname(undefined), "anonymous");
  assert.throws(() => cleanNickname("x".repeat(25)), Rejected);
  assert.throws(() => cleanNickname(5), Rejected);
});
