// The HTML pages. The frontend (public/app.js) draws them in the browser;
// this adds the same information to the HTML itself, for search engines and
// link previews, and answers unknown addresses with a real 404.

import { HOME_TITLE, SUBMIT_TITLE, runTitle, short } from "../public/names.js";

const ORIGIN = "https://ferrobench.dev";
const DESCRIPTION =
  "Free, open-source benchmark for Linux, Windows and macOS. Tests your CPU, GPU, memory and storage, gives one repeatable score, and ranks verified results.";

export const escape = (value) =>
  String(value).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const score = (s) => Math.round(s);
const date = (unix) => new Date(unix * 1000).toISOString().slice(0, 10);

const APP = {
  "@context": "https://schema.org",
  "@type": "SoftwareApplication",
  name: "ferrobench",
  description: DESCRIPTION,
  url: `${ORIGIN}/`,
  applicationCategory: "UtilitiesApplication",
  operatingSystem: "Linux, Windows, macOS",
  downloadUrl: "https://github.com/async24/ferrobench/releases/latest",
  license: "https://github.com/async24/ferrobench/blob/main/LICENSE-MIT",
  offers: { "@type": "Offer", price: "0", priceCurrency: "USD" },
};

function homePage(runs) {
  const rows = runs.map((r) =>
    `<tr><td>${r.rank}</td><td><a href="/run/${r.id}">${escape(r.nickname)}</a></td><td class="strong">${score(r.overall)}</td>` +
    `<td>${escape(short(r.cpu))}</td><td>${escape(short(r.gpu))}</td><td>${escape(r.os)}</td></tr>`);
  return {
    path: "/",
    title: HOME_TITLE,
    description: DESCRIPTION,
    data: APP,
    body:
      `<div class="content"><section><h1>Benchmark leaderboard</h1><p>${escape(DESCRIPTION)}</p></section><section>` +
      (rows.length
        ? `<table><thead><tr class="accent"><th>#</th><th>Name</th><th>Score</th><th>CPU</th><th>GPU</th><th>OS</th></tr></thead><tbody>${rows.join("")}</tbody></table>`
        : "<p>No results yet. Yours could be the first.</p>") +
      "</section></div>",
  };
}

const submitPage = {
  path: "/submit",
  title: SUBMIT_TITLE,
  description: "Add your PC to the ferrobench leaderboard: submit from the app or upload a signed benchmark report.",
  body: '<div class="narrow"><h1>Submit a result</h1><p>Submit from the ferrobench app, or upload a saved report here.</p></div>',
};

function runPage(r) {
  const cpu = short(r.cpu);
  const gpu = short(r.gpu);
  const scores = [
    ["Overall", r.overall], ["CPU", r.score_cpu], ["Memory", r.score_memory], ["GPU", r.score_gpu], ["Storage", r.score_storage],
  ];
  return {
    path: `/run/${r.id}`,
    title: runTitle(r),
    description: `Benchmark result for ${cpu} with ${gpu} on ${r.os}: overall ${score(r.overall)}, CPU ${score(r.score_cpu)}, memory ${score(r.score_memory)}, GPU ${score(r.score_gpu)}, storage ${score(r.score_storage)}. 1000 = reference system.`,
    body:
      `<div class="content"><h1>${escape(cpu)} + ${escape(gpu)}</h1>` +
      `<p>Benchmark result by ${escape(r.nickname)} on ${escape(r.os)}, ${date(r.run_at)}</p><dl class="grid">` +
      scores.map(([k, v]) => `<dt>${k}</dt><dd class="strong">${score(v)}</dd>`).join("") +
      "</dl></div>",
  };
}

const notFound = {
  title: "Not found - ferrobench",
  description: DESCRIPTION,
  body: '<p class="message">There is no such page.</p>',
};

function head(page) {
  const url = page.path && ORIGIN + page.path;
  const meta = (key, name, content) => `<meta ${key}="${name}" content="${escape(content)}">`;
  return [
    meta("name", "description", page.description),
    url ? `<link rel="canonical" href="${url}">` : meta("name", "robots", "noindex"),
    meta("property", "og:site_name", "ferrobench"),
    meta("property", "og:type", "website"),
    meta("property", "og:title", page.title),
    meta("property", "og:description", page.description),
    url && meta("property", "og:url", url),
    meta("property", "og:image", `${ORIGIN}/preview.png`),
    meta("property", "og:image:width", "1200"),
    meta("property", "og:image:height", "630"),
    meta("name", "twitter:card", "summary_large_image"),
    // "<" is escaped so that the data cannot end the script element.
    page.data && `<script type="application/ld+json">${JSON.stringify(page.data).replaceAll("<", "\\u003c")}</script>`,
  ].filter(Boolean).join("\n");
}

/** Finds the page for `path`, or null. `db` has `top()` and `run(id)`. */
export async function findPage(path, db) {
  if (path === "/") return homePage(await db.top());
  if (path === "/submit") return submitPage;
  const id = /^\/run\/([0-9a-f]{64})$/.exec(path)?.[1];
  const run = id && (await db.run(id));
  return run ? runPage(run) : null;
}

/** Fills the page into the shell, public/index.html. */
export function render(shell, page) {
  const { title, body } = page ?? notFound;
  const response = new HTMLRewriter()
    .on("title", { element: (e) => { e.setInnerContent(title); } })
    .on("head", { element: (e) => { e.append(head(page ?? notFound), { html: true }); } })
    .on("main", { element: (e) => { e.setInnerContent(body, { html: true }); } })
    .transform(shell);
  const headers = new Headers(response.headers);
  // The shell's validators do not describe the filled-in page.
  headers.delete("etag");
  headers.delete("last-modified");
  headers.set("cache-control", "public, max-age=0, must-revalidate");
  return new Response(response.body, { status: page ? 200 : 404, headers });
}

export function sitemap(runs) {
  const urls = [["/"], ["/submit"], ...runs.map((r) => [`/run/${r.id}`, date(r.submitted_at)])];
  const items = urls.map(([path, day]) => `<url><loc>${ORIGIN}${path}</loc>${day ? `<lastmod>${day}</lastmod>` : ""}</url>`);
  return `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${items.join("\n")}\n</urlset>\n`;
}
