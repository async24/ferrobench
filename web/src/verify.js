// Checks that a submitted report is genuine and consistent. The format and
// the rules match src/submit.rs and src/score.rs in the app.

import reference from "./reference.json";

const CONTEXT = "ferrobench-report-v1\n";
const SIGNATURE = /,\n  "signature": "v1:([0-9a-f]{8}):([0-9a-f]{128})"\n}$/;
const STORAGE_BYTES = 512 * 1024 * 1024;
const GROUPS = {
  "cpu.st": "cpu",
  "cpu.mt": "cpu",
  mem: "memory",
  gpu: "gpu",
  storage: "storage",
};

// Plausibility limits. A signature only proves a report came from an official
// build (or someone who extracted its key); it cannot prove the numbers are
// real. These limits let the server distrust the numbers directly. A report
// that trips one is quarantined (hidden) for review, not rejected, so an
// unusual but genuine machine is held rather than lost. See
// docs/ANTI_GAMING.md.
//
// A score of 1000 is the reference machine; no real component is this many
// times faster at general-purpose work.
const MAX_SCORE = 100_000;
// Multi-thread throughput cannot exceed single-thread throughput times the
// thread count by more than this (allows some super-linear cache effects).
const MT_EFFICIENCY = 4;
// The four STREAM bandwidths cannot disagree by more than this factor.
const STREAM_SPREAD = 8;

/** A problem with the submission, safe to show to the user. */
export class Rejected extends Error {}

function need(condition, message) {
  if (!condition) throw new Rejected(message);
}

const unhex = (s) => Uint8Array.from(s.match(/../g), (h) => parseInt(h, 16));
const isText = (v, max) => typeof v === "string" && v.length > 0 && v.length <= max;
const isPositive = (v) => typeof v === "number" && Number.isFinite(v) && v > 0;
const close = (a, b) => typeof a === "number" && Math.abs(a - b) <= 1e-6 * Math.abs(b);
const geomean = (xs) => Math.exp(xs.reduce((sum, x) => sum + Math.log(x), 0) / xs.length);

function median(xs) {
  const v = [...xs].sort((a, b) => a - b);
  const n = v.length;
  return n % 2 ? v[(n - 1) / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
}

/** Undoes changes that editors and file transfers make to line endings. */
export const normalise = (text) => text.replace(/\r\n/g, "\n").trim();

export async function sha256(text) {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

async function verifySignature(text, publicKeys) {
  const m = SIGNATURE.exec(text);
  need(m, "This report is not signed. Only official release builds of ferrobench can submit.");
  const [, keyId, signature] = m;
  need(Object.hasOwn(publicKeys, keyId), "This report was signed by a build that is no longer accepted. Please update ferrobench.");
  const key = await crypto.subtle.importKey("raw", unhex(publicKeys[keyId]), "Ed25519", false, ["verify"]);
  const signed = new TextEncoder().encode(`${CONTEXT}${text.slice(0, m.index)}\n}`);
  need(
    await crypto.subtle.verify("Ed25519", key, unhex(signature), signed),
    "The signature does not match: this report was changed after the run.",
  );
  return keyId;
}

/**
 * Expected work for a test on this run's machine. The amount of work is
 * fixed by the workload (see src/bench/*); only the multi-thread CPU tests
 * scale, linearly, with the thread count. Pinning it removes the free
 * variable a forger would otherwise inflate.
 */
function expectedWork(id, threads) {
  const base = reference.work[id];
  return id.startsWith("cpu.mt.") ? base * threads : base;
}

/**
 * Recomputes every score from the raw samples and returns the totals. Pushes
 * a reason onto `suspicions` for each plausibility limit the report trips;
 * those do not reject it, they quarantine it (see worker.js).
 */
function rescore(report, suspicions) {
  const ids = Object.keys(reference.tests);
  need(Array.isArray(report.results) && report.results.length === ids.length, "The run is incomplete.");
  const threads = report.system.logical_threads;
  const groups = {};
  const throughputs = new Map();
  let measured = 0;
  for (const r of report.results) {
    const ref = Object.hasOwn(reference.tests, r.id) && reference.tests[r.id];
    need(ref, "Unknown test in the report.");
    need(r.status?.state === "passed" && r.verified === true, `Test "${r.id}" did not pass.`);
    // Set when the test ran on a RAM disk or through the OS cache.
    need(
      !r.id.startsWith("storage.") || (Array.isArray(r.notes) && r.notes.length === 0),
      "The storage test did not measure a real drive directly. Run ferrobench from another folder.",
    );
    const samples = r.samples_secs;
    need(
      Array.isArray(samples) && samples.length >= 3 && samples.length <= 30 && samples.every(isPositive) && isPositive(r.work_per_run),
      `Test "${r.id}" has invalid samples.`,
    );
    measured += samples.reduce((a, b) => a + b, 0);
    const throughput = r.work_per_run / median(samples);
    const score = (1000 * throughput) / ref;
    need(close(r.throughput, throughput) && close(r.score, score), `Test "${r.id}" does not match its samples.`);
    // The workload is fixed, so the work must be exactly what it should be.
    if (!close(r.work_per_run, expectedWork(r.id, threads))) {
      suspicions.push(`"${r.id}" did not do the standard amount of work`);
    }
    if (score > MAX_SCORE) suspicions.push(`"${r.id}" scores an impossible ${score.toFixed(0)}`);
    throughputs.set(r.id, throughput);
    const group = Object.keys(GROUPS).find((g) => r.id.startsWith(`${g}.`));
    (groups[group] ??= new Map()).set(r.id, score);
  }
  const seen = Object.values(groups).reduce((n, g) => n + g.size, 0);
  need(seen === ids.length, "The run is incomplete.");
  need(measured <= report.elapsed_secs, "The run is shorter than its own measurements.");

  // Physical consistency across tests: a forger who bumps one number alone
  // breaks these, because a real machine's numbers move together.
  for (const k of ["sha256", "lz", "sieve", "matmul", "nbody", "sort", "parse"]) {
    const st = throughputs.get(`cpu.st.${k}`);
    const mt = throughputs.get(`cpu.mt.${k}`);
    if (st > 0 && mt > st * threads * MT_EFFICIENCY) {
      suspicions.push(`cpu.mt.${k} is faster than ${threads} threads could run it`);
    }
  }
  const stream = ["mem.copy", "mem.scale", "mem.add", "mem.triad"].map((id) => throughputs.get(id));
  if (stream.every((x) => x > 0) && Math.max(...stream) > STREAM_SPREAD * Math.min(...stream)) {
    suspicions.push("the memory-bandwidth tests disagree by an implausible factor");
  }

  const categories = {};
  for (const [group, scores] of Object.entries(groups)) {
    (categories[GROUPS[group]] ??= []).push(geomean([...scores.values()]));
  }
  for (const c in categories) categories[c] = geomean(categories[c]);
  const overall = geomean(Object.values(categories));
  need(close(report.summary?.overall, overall), "The overall score does not match the tests.");
  return { overall, ...categories };
}

/** Verifies a normalised report. Throws `Rejected` if it is not acceptable. */
export async function verify(text, publicKeys, now = Date.now() / 1000) {
  const keyId = await verifySignature(text, publicKeys);
  let report;
  try {
    report = JSON.parse(text);
  } catch {
    throw new Rejected("This is not a valid ferrobench report.");
  }
  const { build, system, settings } = report;
  need(build?.workload_version === reference.workload_version, `Only results of workload v${reference.workload_version} are accepted. Please update ferrobench.`);
  need(build.profile === "release", "Debug builds cannot be submitted.");
  need(
    isText(system?.cpu, 200) && isText(system.gpu, 200) && isText(system.os, 200),
    "The system details are incomplete.",
  );
  need(
    Number.isInteger(system.logical_threads) && system.logical_threads >= 1 && system.logical_threads <= 4096,
    "The thread count is implausible.",
  );
  need(settings?.quick === false, "Quick runs cannot be submitted.");
  need(
    settings.harness?.fixed_iters === null && settings.threads === system.logical_threads && settings.storage_size_bytes === STORAGE_BYTES,
    "Only runs with the default settings can be submitted.",
  );
  need(isPositive(report.elapsed_secs), "The run has no duration.");
  need(
    Number.isInteger(report.timestamp_unix) && report.timestamp_unix <= now + 86400,
    "The run's date is in the future. Check this computer's clock.",
  );
  const suspicions = [];
  const scores = rescore(report, suspicions);
  return { keyId, report, scores, quarantine: suspicions.length ? suspicions.join("; ") : null };
}

/** Cleans up a nickname; an empty one becomes "anonymous". */
export function cleanNickname(value) {
  need(value === undefined || typeof value === "string", "Invalid nickname.");
  // Control and invisible formatting characters could disguise a name.
  const name = (value ?? "").normalize("NFKC").replace(/[\p{C}\p{Z}\s]+/gu, " ").trim();
  need([...name].length <= 24, "The nickname can have at most 24 characters.");
  return name || "anonymous";
}
