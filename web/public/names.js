// Shared by the pages (app.js) and the Worker (src/pages.js).

/** Shortens a CPU or GPU name, e.g. "Intel(R) Core(TM) i7-10700 CPU @ 2.90GHz". */
export const short = (name) => name
  .replace(/\((R|TM|C)\)/gi, "")
  .replace(/ (CPU )?@ [\d.]+ ?GHz| \d+-Core Processor| \((Vulkan|Metal|Dx12|Gl)\)$/gi, "")
  .replace(/\s+/g, " ")
  .trim();

export const HOME_TITLE = "ferrobench - PC benchmark and leaderboard for CPU, GPU, memory and storage";
export const SUBMIT_TITLE = "Submit a benchmark result - ferrobench";
export const runTitle = (run) =>
  `${short(run.cpu)} + ${short(run.gpu)}: ${Math.round(run.overall)} - ferrobench`;
