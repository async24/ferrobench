// The site's pages. All text from reports goes through textContent (`el`),
// never through HTML.

const view = document.getElementById("view");
const CATEGORIES = { overall: "Overall", cpu: "CPU", memory: "Memory", gpu: "GPU", storage: "Storage" };
const GROUPS = {
  "cpu-single": "CPU single-thread",
  "cpu-multi": "CPU multi-thread",
  memory: "Memory",
  gpu: "GPU",
  storage: "Storage",
};

/** Creates an element: el("p.dim", { title: "x" }, "text", child, ...). */
function el(spec, props, ...children) {
  const [tag, ...classes] = spec.split(".");
  const node = document.createElement(tag);
  if (classes.length) node.className = classes.join(" ");
  for (const [k, v] of Object.entries(props ?? {})) {
    if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (k === "width" || k === "left") node.style[k] = v;
    else if (v !== undefined && v !== false) node.setAttribute(k, v === true ? "" : v);
  }
  node.append(...children.flat(Infinity).filter((c) => c !== null && c !== undefined));
  return node;
}
const section = (title, ...children) => el("section", null, el("h2", null, title), ...children);
const message = (text, cls = "dim") => el(`p.message.${cls}`, null, text);

/** Same digits as `fmt_value` in the app. */
function fmt(v) {
  if (!Number.isFinite(v)) return "-";
  return v.toFixed(v >= 1000 ? 0 : v >= 100 ? 1 : v >= 10 ? 2 : 3);
}
const score = (s) => (s === null ? "-" : s.toFixed(0));
/** Shortens a CPU or GPU name for the table; the full one is in the tooltip. */
const short = (name) => name
  .replace(/\((R|TM|C)\)/gi, "")
  .replace(/ (CPU )?@ [\d.]+ ?GHz| \d+-Core Processor| \((Vulkan|Metal|Dx12|Gl)\)$/gi, "")
  .replace(/\s+/g, " ")
  .trim();
const date = (unix) => new Date(unix * 1000).toISOString().slice(0, 10);

async function api(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("Cannot reach the server.");
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error ?? `The server replied with HTTP ${response.status}.`);
  return data;
}

// -- navigation -------------------------------------------------------------

let current = 0;
const isCurrent = (token) => token === current;

function route() {
  const token = ++current;
  const run = /^\/run\/([0-9a-f]{64})$/.exec(location.pathname);
  if (run) return runPage(run[1], token);
  if (location.pathname === "/submit") return submitPage();
  if (location.pathname === "/") return leaderboardPage(token);
  document.title = "Not found - ferrobench";
  view.replaceChildren(message("There is no such page."));
}
function go(url) {
  history.pushState(null, "", url);
  scrollTo(0, 0);
  route();
}
addEventListener("popstate", route);
document.addEventListener("click", (e) => {
  const a = e.target.closest("a");
  if (!a || a.origin !== location.origin || a.hasAttribute("download")) return;
  if (e.button || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
  e.preventDefault();
  go(a.href);
});

// -- leaderboard ------------------------------------------------------------

function leaderboardPage(token) {
  document.title = "ferrobench leaderboard";
  const params = new URLSearchParams(location.search);
  let by = Object.hasOwn(CATEGORIES, params.get("by") ?? "") ? params.get("by") : "overall";
  let page = Math.max(Number.parseInt(params.get("page") ?? "1", 10) || 1, 1);
  const list = el("div", { "aria-live": "polite" });
  const search = el("input", {
    type: "search", placeholder: "nickname, CPU, GPU or OS", "aria-label": "Search", maxlength: 100,
  });
  search.value = params.get("q") ?? "";

  let request = 0;
  async function load() {
    const mine = ++request;
    const query = new URLSearchParams();
    if (by !== "overall") query.set("by", by);
    if (search.value.trim()) query.set("q", search.value.trim());
    if (page > 1) query.set("page", page);
    history.replaceState(null, "", query.size ? `/?${query}` : "/");
    let content;
    try {
      const data = await api(`/api/leaderboard?${query}`);
      content = board(data, by, search.value.trim(), (p) => {
        page = p;
        load();
      });
    } catch (e) {
      content = [el("p.bad", null, e.message)];
    }
    if (isCurrent(token) && mine === request) list.replaceChildren(...content);
  }

  let timer;
  search.addEventListener("input", () => {
    clearTimeout(timer);
    timer = setTimeout(() => { page = 1; if (isCurrent(token)) load(); }, 250);
  });
  const radios = Object.entries(CATEGORIES).map(([key, label]) => {
    const input = el("input", {
      type: "radio", name: "by", value: key,
      onchange: () => { by = key; page = 1; load(); },
    });
    input.checked = key === by;
    return el("label.radio", null, input, label);
  });

  list.append(el("p.dim", null, "Loading..."));
  view.replaceChildren(
    el("div.split", null,
      el("div.side", null,
        section("Rank by", el("fieldset", { "aria-label": "Rank by" }, radios)),
        section("Search", search),
        section("About the score",
          el("p", null, "Each test measures a fixed amount of work and is checked for correctness. 1000 is the reference machine; double the speed is 2000. The run takes about 2 minutes."),
          el("p", null, "Reports are signed by the app, and the server recalculates every score from the raw timings. Edited reports are rejected."),
        ),
        section("Get your score",
          el("p", null, "Free and open source, for Linux, Windows and macOS."),
          el("a.button.primary", { href: "https://github.com/async24/ferrobench/releases/latest" }, "Download"),
        ),
      ),
      el("div.content", null, section("Leaderboard", list)),
    ),
  );
  load();
}

function board(data, by, query, turn) {
  if (!data.runs.length) {
    return [el("p", null, query ? "No results match the search." : data.page > 1 ? "There are no more results." : "No results yet. Yours could be the first.")];
  }
  const field = by === "overall" ? "overall" : `score_${by}`;
  const max = Math.max(1000, ...data.runs.map((r) => r[field])) * 1.1;
  const rows = data.runs.map((r, i) =>
    el(i % 2 ? "tr" : "tr.odd", { onclick: (e) => { if (!e.target.closest("a")) go(`/run/${r.id}`); } },
      el("td.rank.mono", null, String(r.rank)),
      el("td.name", { title: r.nickname }, el("a", { href: `/run/${r.id}` }, r.nickname)),
      el("td.score", null, el("div.meter", null, track(r[field], max), el("span.strong", null, score(r[field])))),
      el("td.cpu", { title: r.cpu }, short(r.cpu)),
      el("td.gpu", { title: r.gpu }, short(r.gpu)),
      el("td.os", { title: r.os }, r.os),
      el("td.date", null, date(r.run_at)),
    ));
  const pager = [];
  if (data.page > 1) pager.push(el("button", { type: "button", onclick: () => turn(data.page - 1) }, "Previous"));
  if (data.page > 1 || data.more) pager.push(el("span", null, `Page ${data.page}`));
  if (data.more) pager.push(el("button", { type: "button", onclick: () => turn(data.page + 1) }, "Next"));
  return [
    el("table.board", null,
      el("thead", null, el("tr", null,
        el("th.rank", null, "#"), el("th.name", null, "Name"), el("th.score", null, CATEGORIES[by]),
        el("th.cpu", null, "CPU"), el("th.gpu", null, "GPU"), el("th.os", null, "OS"), el("th.date", null, "Date"))),
      el("tbody", null, rows)),
    el("div.pager", null, pager),
  ];
}

function track(value, max) {
  return el("div.track", null,
    el("div.fill", { width: `${Math.min(100, (100 * value) / max)}%` }),
    el("div.ref", { left: `${(100 * 1000) / max}%` }));
}

// -- one run ----------------------------------------------------------------

async function runPage(id, token) {
  document.title = "ferrobench result";
  view.replaceChildren(message("Loading..."));
  let content;
  try {
    const { entry, report } = await api(`/api/run/${id}`);
    if (!isCurrent(token)) return;
    document.title = `${entry.nickname}: ${score(entry.overall)} - ferrobench`;
    content = result(entry, report);
  } catch (e) {
    content = message(e.message, "bad");
  }
  if (isCurrent(token)) view.replaceChildren(content);
}

function result(entry, report) {
  const { system, summary, build } = report;
  const max = Math.max(1000, ...summary.categories.flatMap((c) => [c.score, ...c.groups.map((g) => g.score)])) * 1.1;
  const bar = (label, value, main) =>
    el(main ? "div.bar.main" : "div.bar", null,
      el(main ? "span.strong" : "span.dim", null, label), track(value, max), el("span.mono", null, score(value)));
  const bars = summary.categories.flatMap((c) => [
    bar(CATEGORIES[c.category] ?? c.category, c.score, true),
    ...(c.groups.length > 1 ? c.groups.map((g) => bar(g.group === "cpu-single" ? "single-thread" : "multi-thread", g.score, false)) : []),
  ]);

  const flags = [...report.flags, ...report.results.flatMap((r) => r.flags.map((f) => `${r.name}: ${f}`))];
  const rows = [];
  let group;
  for (const r of report.results) {
    if (r.group !== group) {
      group = r.group;
      rows.push(el("tr", null, el("td.accent", { colspan: 4 }, GROUPS[group] ?? group)));
    }
    rows.push(el("tr", null,
      el("td", null, el(`span.mono.${r.flags.length ? "warn" : "ok"}`, null, "*"), r.name),
      el("td", null, `${fmt(r.value)} ${r.unit}`),
      el("td.strong", null, score(r.score)),
      el("td", null, `+/- ${(r.cv * 100).toFixed(1)}%`)));
  }
  rows.forEach((row, i) => row.classList.toggle("odd", i % 2 === 1));

  const grid = (pairs) => el("dl.grid", null, pairs.map(([k, v]) => [el("dt", null, k), el("dd", null, v)]));
  return el("div.columns", null,
    el("div", null,
      el("div.card", null,
        el("p", null, "OVERALL SCORE"),
        el("p.big", null, score(summary.overall)),
        el("p.strong", null, entry.nickname),
        el("p", null, "1000 = reference system")),
      el("section", null),
      section("Categories", bars, el("p.small", null, "White line: reference system (1000)")),
      flags.length
        ? section("Flags",
            flags.map((f) => el("div.flag", null, el("span.mono.warn", null, "[!]"), el("span", null, f))),
            el("p.small", null, "Flags mark results that may not be representative (noise, throttling, unusually lopsided performance)."))
        : null,
      section("Verification",
        grid([
          ["Signature", el("span.ok", null, `valid (release key ${entry.key_id})`)],
          ["SHA-256", el("span.mono", null, entry.id)],
          ["Run", date(entry.run_at)],
          ["Submitted", date(entry.submitted_at)],
        ]),
        el("a.button", { href: `/api/run/${entry.id}/report.json`, download: true }, "Download signed report"))),
    el("div", null,
      section("Tests", el("table.tests", null, el("tbody", null, rows))),
      section("System",
        grid([
          ["CPU", system.cpu],
          ["Cores", `${system.physical_cores ?? "?"} cores / ${system.logical_threads} threads`],
          ["Memory", `${(system.total_memory_bytes / 2 ** 30).toFixed(1)} GiB`],
          ["GPU", system.gpu],
          ["OS", `${system.os} (${system.kernel}, ${system.arch})`],
        ]),
        el("p", null, `ferrobench ${build.version} | workload v${build.workload_version} | seed 0x${report.seed} | ${report.elapsed_secs.toFixed(0)} s`))));
}

// -- submitting -------------------------------------------------------------

function submitPage() {
  document.title = "Submit a result - ferrobench";
  let file = null;
  const status = el("p", { role: "status" });
  const say = (text, cls = "dim") => { status.className = cls; status.textContent = text; };
  const label = el("span", null, "Drop a report here, or click to choose one");
  const input = el("input", { type: "file", accept: ".json,application/json" });
  const send = el("button.primary", { type: "submit", disabled: true }, "Submit");
  const nickname = el("input", { type: "text", maxlength: 24, placeholder: "optional", autocomplete: "nickname" });
  const pick = (f) => {
    if (!f) return;
    file = f;
    label.textContent = f.name;
    label.className = "strong";
    send.disabled = false;
    say("");
  };
  input.addEventListener("change", () => pick(input.files[0]));
  const drop = el("label.drop", {
    ondragover: (e) => { e.preventDefault(); drop.classList.add("over"); },
    ondragleave: () => drop.classList.remove("over"),
    ondrop: (e) => { e.preventDefault(); drop.classList.remove("over"); pick(e.dataTransfer.files[0]); },
  }, label, input);

  const form = el("form", {
    onsubmit: async (e) => {
      e.preventDefault();
      if (!file) return;
      send.disabled = true;
      say("Submitting...");
      try {
        const { id } = await api("/api/submit", {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ nickname: nickname.value, report: await file.text() }),
        });
        go(`/run/${id}`);
      } catch (err) {
        say(err.message, "bad");
        send.disabled = false;
      }
    },
  }, drop, el("label.field", null, "Nickname", nickname), send);

  view.replaceChildren(el("div.narrow", null,
    section("Submit a result",
      el("p", null, "The easiest way is the \"Submit to leaderboard\" button in the app, or ferrobench --submit NICKNAME in a terminal. You can also upload a report saved with \"Save JSON to\" or --output.")),
    section("Upload a report", form, el("br"), status),
    section("What is accepted",
      el("p", null, "Complete runs with the default settings (not quick mode), from an official release build, with every test passed. Reports are signed by the app, so edited files are rejected."),
      el("p", null, "Everything in the report is published: the scores and timings, and your CPU, GPU, memory size and operating system. It contains no file paths or user names. Your IP address is used only to limit spam and is not stored with the entry."))));
}

route();
