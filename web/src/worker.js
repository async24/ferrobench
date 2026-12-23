// The Worker behind ferrobench.dev: the API, and the pages (see pages.js).
// Other files are served straight from public/.

import reference from "./reference.json";
import { findPage, render, sitemap } from "./pages.js";
import { Rejected, cleanNickname, normalise, sha256, verify } from "./verify.js";

const MAX_BODY = 512 * 1024;
const PAGE = 50;
const SORTS = {
  overall: "overall",
  cpu: "score_cpu",
  memory: "score_memory",
  gpu: "score_gpu",
  storage: "score_storage",
};
const COLUMNS =
  "id, submitted_at, run_at, nickname, cpu, gpu, os, overall, score_cpu, score_memory, score_gpu, score_storage, flags";

const json = (data, status = 200, headers = {}) =>
  Response.json(data, { status, headers: { "x-content-type-options": "nosniff", ...headers } });

async function submit(request, env) {
  const ip = request.headers.get("cf-connecting-ip") ?? "local";
  const { success } = await env.SUBMIT_LIMIT.limit({ key: ip });
  if (!success) return json({ error: "Too many submissions. Try again in a minute." }, 429);

  if (Number(request.headers.get("content-length") ?? 0) > MAX_BODY) {
    throw new Rejected("The report is too large.");
  }
  const raw = await request.text();
  if (raw.length > MAX_BODY) throw new Rejected("The report is too large.");
  let body;
  try {
    body = JSON.parse(raw);
  } catch {
    throw new Rejected("The request is not valid JSON.");
  }
  if (typeof body?.report !== "string") throw new Rejected("The report is missing.");

  const nickname = cleanNickname(body.nickname);
  const text = normalise(body.report);
  const { keyId, report, scores, quarantine } = await verify(text, env.PUBLIC_KEYS);
  const id = await sha256(text);
  const flags = report.flags.length + report.results.reduce((n, r) => n + r.flags.length, 0);
  // A quarantined run is stored hidden so it is still deduplicated and can be
  // reviewed, but it never appears on the site until someone clears `hidden`.
  const { meta } = await env.DB.prepare(
    `INSERT INTO runs (id, submitted_at, run_at, nickname, key_id, workload, cpu, gpu, os,
       overall, score_cpu, score_memory, score_gpu, score_storage, flags, hidden, quarantine, report)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (id) DO NOTHING`,
  )
    .bind(
      id, Math.floor(Date.now() / 1000), report.timestamp_unix, nickname, keyId,
      report.build.workload_version, report.system.cpu, report.system.gpu, report.system.os,
      scores.overall, scores.cpu, scores.memory, scores.gpu, scores.storage, flags,
      quarantine ? 1 : 0, quarantine, text,
    )
    .run();
  if (!meta.changes) return json({ error: "This run has already been submitted." }, 409);
  if (quarantine) {
    console.warn(`quarantined ${id}: ${quarantine}`);
    return json(
      { error: "This result looks implausible, so it has been held for manual review. It will not appear on the leaderboard unless it is approved." },
      202,
    );
  }
  return json({ id, url: `${new URL(request.url).origin}/run/${id}` }, 201);
}

async function leaderboard(url, env) {
  const by = url.searchParams.get("by") ?? "overall";
  if (!Object.hasOwn(SORTS, by)) return json({ error: "Unknown category." }, 400);
  const page = Math.min(Math.max(Number.parseInt(url.searchParams.get("page") ?? "1", 10) || 1, 1), 10000);
  const query = (url.searchParams.get("q") ?? "").trim().slice(0, 100);
  const pattern = `%${query.replace(/[\\%_]/g, "\\$&")}%`;
  // Ranks are global, so they stay the same when searching.
  const { results } = await env.DB.prepare(
    `SELECT * FROM (
       SELECT ${COLUMNS}, RANK() OVER (ORDER BY ${SORTS[by]} DESC) AS rank
       FROM runs WHERE workload = ?1 AND hidden = 0
     )
     WHERE nickname LIKE ?2 ESCAPE '\\' OR cpu LIKE ?2 ESCAPE '\\'
        OR gpu LIKE ?2 ESCAPE '\\' OR os LIKE ?2 ESCAPE '\\'
     ORDER BY rank, submitted_at LIMIT ?3 OFFSET ?4`,
  )
    .bind(reference.workload_version, pattern, PAGE + 1, (page - 1) * PAGE)
    .all();
  return json(
    { workload: reference.workload_version, page, more: results.length > PAGE, runs: results.slice(0, PAGE) },
    200,
    { "cache-control": "public, max-age=15" },
  );
}

async function run(id, raw, env) {
  const row = await env.DB.prepare(
    `SELECT ${COLUMNS}, key_id, report FROM runs WHERE id = ? AND hidden = 0`,
  )
    .bind(id)
    .first();
  if (!row) return json({ error: "There is no such run." }, 404);
  const { report, ...entry } = row;
  if (raw) {
    return new Response(report, {
      headers: {
        "content-type": "application/json",
        "content-disposition": `attachment; filename="ferrobench-${id.slice(0, 16)}.json"`,
        "x-content-type-options": "nosniff",
      },
    });
  }
  return json({ entry, report: JSON.parse(report) });
}

async function page(url, env) {
  const shell = await env.ASSETS.fetch(new URL("/index.html", url));
  let found;
  try {
    found = await describe(url, env);
  } catch (e) {
    // Without the database, send the bare page; its script reports errors.
    console.error(e);
    return new Response(shell.body, { status: 503, headers: shell.headers });
  }
  return render(shell, found);
}

function describe(url, env) {
  return findPage(url.pathname, {
    top: async () => (await leaderboard(new URL("/", url), env).then((r) => r.json())).runs,
    run: (id) => env.DB.prepare(`SELECT ${COLUMNS} FROM runs WHERE id = ? AND hidden = 0`).bind(id).first(),
  });
}

async function siteMap(env) {
  // A sitemap may list at most 50,000 addresses.
  const { results } = await env.DB.prepare(
    "SELECT id, submitted_at FROM runs WHERE workload = ? AND hidden = 0 ORDER BY submitted_at DESC LIMIT 49000",
  )
    .bind(reference.workload_version)
    .all();
  return new Response(sitemap(results), {
    headers: { "content-type": "application/xml", "cache-control": "public, max-age=3600" },
  });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (request.headers.get("x-forwarded-proto") === "http") {
      url.protocol = "https:";
      return Response.redirect(url.href, 301);
    }
    try {
      if (url.pathname === "/api/submit") {
        if (request.method !== "POST") return json({ error: "Use POST." }, 405, { allow: "POST" });
        return await submit(request, env);
      }
      if (!["GET", "HEAD"].includes(request.method)) return json({ error: "Use GET." }, 405, { allow: "GET, HEAD" });
      if (url.pathname === "/api/leaderboard") return await leaderboard(url, env);
      const m = /^\/api\/run\/([0-9a-f]{64})(\/report\.json)?$/.exec(url.pathname);
      if (m) return await run(m[1], Boolean(m[2]), env);
      if (url.pathname === "/sitemap.xml") return await siteMap(env);
      if (!url.pathname.startsWith("/api/")) return await page(url, env);
      return json({ error: "Not found." }, 404);
    } catch (e) {
      if (e instanceof Rejected) return json({ error: e.message }, 422);
      console.error(e);
      return json({ error: "Something went wrong on the server. Please try again later." }, 500);
    }
  },
};
