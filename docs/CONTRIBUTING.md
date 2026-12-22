# Contributing to ferrobench

Thanks for helping! Bug reports, new workloads, platform fixes and
anti-gaming hardening are all welcome.

## Ground rules

1. **Scores must stay comparable.** Any change that alters how much work a
   test does, or how fast a given machine does it, must:
   * bump `WORKLOAD_VERSION` in `src/score.rs`, and
   * re-calibrate the reference table (see below).

   Pure refactors, output changes and new documentation need neither.
2. **No new dependencies inside workloads.** Workload code must be
   self-contained so a crate update can never change results. Dependencies
   are fine for plumbing (CLI, JSON, GPU API).
3. **Every test must verify its result.** Prefer an *independent* check
   (decompress, recount by another method, recompute samples) over "run
   the same code again".
4. **Every test must take a fresh seed per iteration** through
   `Benchmark::prepare` and change its input with it.
5. **Keep it portable.** Use `cfg` gates for OS-specific code and provide a
   fallback. CI builds on Linux, macOS and Windows.

## Pull requests and releases

All changes go through pull requests; `main` is protected and only
accepts changes whose CI checks pass (build, tests, clippy and a smoke
run on Linux, macOS and Windows, plus the docs build).

CI also runs every GPU test on Mesa's software renderer and fails if a
single GPU job takes too long, because operating systems reset slow GPUs
that are stuck on one job. Linux releases are built against glibc 2.17
(`.github/build-linux.sh`), and pull requests run that build on old
distributions.

1. Branch from `main` (`git switch -c my-change`), commit, push, and open
   a pull request (`gh pr create`).
2. CI runs on the pull request. Fix anything it reports.
3. Merge. CI runs again on `main` and, when it passes, builds release
   binaries for Linux, Windows and macOS (x86_64 and ARM64 each) and
   publishes them as a GitHub release tagged `v<version>-build.<run>`,
   with notes generated from the merged pull requests.

Bump `version` in `Cargo.toml` for notable releases. A workload change
must also bump `WORKLOAD_VERSION` (see the ground rules above) and say so
in the pull request.

## Development workflow

```sh
cargo build --release          # always benchmark release builds
cargo test --release           # unit tests (fast; includes a small storage test in the temp dir)
cargo test --release --test gpu -- --ignored --nocapture   # the real GPU tests, on your GPU
cargo clippy --all-targets     # lints
cargo doc --no-deps --open     # API documentation
cargo build --no-default-features   # check the no-GPU, CLI-only build
cargo build --no-default-features --features gpu   # check the build without the GUI
```

### Project layout

| Path | What |
|---|---|
| `src/harness.rs` | runs one test: warm-up, timed batches, verification, noise and throttling checks; progress `Observer` and cancellation |
| `src/runner.rs` | runs a whole suite and builds the report; shared by the CLI and the GUI so both measure identically |
| `src/main.rs` | the CLI |
| `src/bin/gui/main.rs` | the desktop app (egui / eframe, `gui` feature) |
| `src/bench/` | the workloads: `cpu/`, `memory.rs`, `storage.rs`, `gpu/` |
| `src/score.rs` | reference values, scoring, outlier flags |

### Working on the GUI

The GUI must never change what is measured. It only observes the run
through `runner::SuiteObserver`, and shows GPU frames through
`GpuCtx::preview()`. Keep repaints cheap during non-GPU tests. To check the
UI without clicking through it:

```sh
cargo run --release --bin ferrobench-gui -- --start --quick --only gpu --exit --screenshots /tmp/shots
```

This saves a PNG of the window every 2 seconds.

## Adding a CPU workload

1. Create `src/bench/cpu/<name>.rs` implementing `CpuKernel`:
   * `new` generates the per-thread input from the provided `Rng`.
   * `prepare(seed)` perturbs the input (untimed).
   * `run()` does a fixed amount of work and returns a checksum.
   * `work()` returns the work per run in the unit's base units.
   * `verify(seed, checksum)` checks the last run independently.
2. Size it so one single-thread run takes roughly 50–150 ms on a modern
   desktop. Too short and timer jitter matters; too long and slow machines
   suffer.
3. Register it (single and multi) in `cpu::suite`.
4. Add unit tests, including one showing that `verify` catches a wrong
   result.

Other categories implement `harness::Benchmark` directly. See
`memory.rs`, `storage.rs` and `gpu/mod.rs` for examples.

## Adding a GPU render test

See `gpu/raymarch.rs` and `gpu/particles.rs`. A render test:

* renders offscreen into `GpuCtx::render_target` textures (fixed
  `RENDER_WIDTH`×`RENDER_HEIGHT`), submits each frame separately and calls
  `ctx.frame_rendered()` after each;
* calls `ctx.publish_preview(name, Some(view))` in `setup` with an
  `Rgba8UnormSrgb` display view that it writes **linear** colour into
  (the GUI shows it; an sRGB view avoids double gamma), and clears it on
  drop;
* reports `Unit::PerSec("FPS")` with `work_per_run` = frames per run;
* snapshots its state in `prepare` (untimed) and verifies the whole
  iteration against a CPU port of the shader;
* keeps everything that sets the per-frame cost fixed, and randomises only
  data, so the score does not depend on the seed. Check this by running
  with several `--seed` values.

## Re-calibrating the reference

The reference system's numbers live in `REFERENCE` in `src/score.rs`.
To regenerate them, on the reference machine, idle, plugged in:

```sh
cargo build --release
for i in 1 2 3; do ./target/release/ferrobench --output cal$i.json; done
```

Then take the per-test **median** of `throughput` across the three JSON
files and paste them into the table. If only one category changed, you
can re-calibrate just that category (e.g. `ferrobench gpu`), as was done
for workload versions 2 and 3. `ferrobench --print-reference` prints
one run's values in the right format as a starting point. If the reference
hardware itself changes, update the description in `docs/METHODOLOGY.md`.

## Reporting results and issues

Please attach the JSON report (`--output report.json`) to any issue about
scores. It contains everything needed to understand the run: build, system,
settings, every sample and all flags.
