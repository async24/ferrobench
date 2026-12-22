# ferrobench

**A cross-platform hardware benchmark that measures CPU, memory, GPU and
storage, and condenses them into one repeatable, tamper-resistant score.**
Use it from the command line or in a desktop app that shows the GPU tests
rendering live.

```
==================== RESULTS ====================
  CPU            1006
    single-thread     995
    multi-thread     1017
  Memory          996
  GPU             999
  Storage         970
  -----------------------------------------------
  OVERALL         993
=================================================
  1000 = reference system. Seed 252cd1d60d2e9e5a | 88s
```

* **One number.** `1000` = the reference system. `2000` = twice as fast.
* **Repeatable.** Medians, robust noise statistics, automatic re-runs of
  noisy tests, and fixed work per iteration.
* **Hard to game.** Fresh random inputs every run, every result verified,
  runtime-generated GPU shaders, incompressible storage data. See
  [docs/ANTI_GAMING.md](docs/ANTI_GAMING.md).
* **Watchable.** `ferrobench-gui` shows live progress, per-iteration graphs
  and the GPU render tests as they run, with an FPS counter. It scores the
  same as the CLI, within 0.2 % on the reference machine.
* **Portable.** Pure Rust. Runs anywhere a Rust compiler does. GPU tests use
  [wgpu](https://wgpu.rs) (Vulkan / Metal / DX12 / OpenGL).
* **Auditable.** Every report records the build, the system, the seed,
  every timed sample and every warning.

## Download

Prebuilt binaries for every merged change are on the
[Releases page](https://github.com/async24/ferrobench/releases/latest):

| Platform | Archive |
|---|---|
| Linux x86_64 / ARM64 | `…-x86_64-unknown-linux-gnu.tar.gz` / `…-aarch64-unknown-linux-gnu.tar.gz` |
| Windows x86_64 / ARM64 | `…-x86_64-pc-windows-msvc.zip` / `…-aarch64-pc-windows-msvc.zip` |
| macOS Apple Silicon / Intel | `…-aarch64-apple-darwin.tar.gz` / `…-x86_64-apple-darwin.tar.gz` |

Oldest supported systems:

| System | x86_64 | ARM64 |
|---|---|---|
| Linux | glibc 2.17 (CentOS 7, Debian 8, Ubuntu 14.04) | the same |
| Windows | Windows 10 | Windows 11 |
| macOS | 10.12 | 11 |

x86_64 is the main target; ARM64 builds are provided too. The GPU tests need
a Vulkan, Metal, DirectX 12 or OpenGL driver and are skipped without one.
Distributions without glibc, such as Alpine, have no prebuilt binaries.

Each archive contains `ferrobench` (command line) and `ferrobench-gui`
(desktop app). Check downloads against the release's `SHA256SUMS`. The
macOS builds are not notarised: right-click → *Open* the first time, or
run `xattr -d com.apple.quarantine ferrobench ferrobench-gui`.

## Build from source


```sh
git clone https://github.com/async24/ferrobench.git
cd ferrobench
cargo build --release
./target/release/ferrobench-gui     # desktop app
./target/release/ferrobench         # command line
```

A full run takes about 1.5–2 minutes on the reference machine. Slower
machines run fewer iterations, so it stays in the same ballpark.

> **Always use a release build.** Debug builds are many times slower and are
> flagged as meaningless.

Cargo features (all on by default):

| Feature | Adds | Build without it |
|---|---|---|
| `gpu` | the GPU category (wgpu) | `cargo build --release --no-default-features` (GPU reported as skipped, CLI only) |
| `submit` | signed reports and leaderboard submission | `cargo build --release --no-default-features --features gui` |
| `gui` | the `ferrobench-gui` desktop app (egui / eframe) | `cargo build --release --no-default-features --features gpu` |

## The desktop app

`ferrobench-gui` runs exactly the same suite as the CLI, through the same
code (`ferrobench::runner`):

* **Before a run:** system information, category selection, quick mode,
  and the folder for the storage test.
* **During a run:** every test with its live value and score, overall
  progress, a live graph of each timed iteration, and a **Stop** button.
  During the *Raymarched scene* and *Particle storm* tests, the frames being
  benchmarked are shown live with an FPS counter.
* **After a run:** the overall score, a bar per category (with the CPU
  single/multi-thread split) against the 1000 reference line, every test's
  result and noise, all flags, **Save JSON** and **Copy summary**.

The render tests always draw offscreen at **1920×1080**. The window only
displays the latest frame, so window size, vsync and the compositor do not
affect the score. The window shares one GPU device with the benchmarks, so
nothing is copied. During CPU, memory and storage tests the window redraws
only ~10 times a second; its thread used 0.7 % of one core on the
reference machine.

Options for automation: `ferrobench-gui --start [--quick] [--only gpu,cpu]
[--json report.json] [--exit] [--screenshots DIR]`.

## Leaderboard

Results can be published on [ferrobench.dev](https://ferrobench.dev). Press
**Submit to leaderboard** on the app's results screen, run
`ferrobench --submit NICKNAME`, or upload a saved JSON report on the site.
Nothing is sent unless you ask for it.

Only complete runs with the default settings from an
[official release](https://github.com/async24/ferrobench/releases) are
accepted. Those builds sign their reports, so edited files are rejected.
Self-compiled builds work the same but cannot submit. The published report
contains your scores, CPU, GPU, memory size and OS, and no file paths.

## Usage

```sh
ferrobench                          # everything
ferrobench cpu memory               # only some categories (score marked "partial")
ferrobench --quick                  # ~4x faster, less precise
ferrobench --storage-path /mnt/ssd  # choose which drive the storage tests use
ferrobench --json > report.json     # machine-readable report on stdout
ferrobench --output report.json     # human output plus a JSON file
ferrobench --seed 0x252cd1d60d2e9e5a   # replay a run's exact inputs
ferrobench --list                   # show the tests without running them
ferrobench-gui                      # the same, in a window
```

| Option | Default | Meaning |
|---|---|---|
| `--quick` | off | 0.5 s per test instead of 2.5 s |
| `--storage-path DIR` | current dir | Where the temporary storage test file goes. **Put it on the drive you want to measure.** On Linux, ferrobench warns if it is on tmpfs (RAM). |
| `--storage-size MIB` | 512 | Storage test file size |
| `--threads N` | all hardware threads | Threads for the multi-thread CPU and memory tests (flagged as non-standard) |
| `--iterations N` | automatic | Fixed number of timed iterations per test |
| `--seed N` | random | Seed for all generated input data |
| `--json` / `--output FILE` | – | JSON report |

Exit codes: `0` success, `1` error, `2` a test **failed verification** (the
result is invalid).

## What is measured

| Category | Tests |
|---|---|
| **CPU** (single- *and* multi-thread) | SHA-256 · LZ compression · prime sieve · FP64 matrix multiply · n-body simulation · quicksort · JSON parsing |
| **Memory** | STREAM Copy / Scale / Add / Triad (384 MiB, all threads) · pointer-chase latency (256 MiB) |
| **GPU** | FMA compute throughput (GFLOPS) · VRAM bandwidth · host↔device transfer · **raymarched scene** (FPS: a procedural city ray-marched through a signed distance field, with soft shadows, AO, reflections, orb lighting and supersampling; ~30 FPS on the reference GPU) · **particle storm** (FPS: 8.4M particles, compute physics + additively blended sprites; ~30 FPS on the reference GPU) |
| **Storage** | sequential read / write (1 MiB blocks) · random 4 KiB read / write (QD1), direct I/O |

Every workload is implemented inside ferrobench, not pulled from
dependencies, so results can only change when ferrobench itself changes.

## How the score works

```
test score     = 1000 × your throughput / reference throughput
group score    = geometric mean of its tests      (CPU has single- and multi-thread groups)
category score = geometric mean of its groups
overall        = geometric mean of CPU, Memory, GPU, Storage
```

The geometric mean makes "A is 20% faster than B" independent of the
reference machine, and stops any single test from dominating.

* A test that **fails verification** scores 0, and its category and the
  overall result are marked **INVALID**.
* A test the system **cannot run** (e.g. no GPU) is skipped, and the result
  is marked **partial**.

**Reference system** (1000 points): Intel Core i7-10700, 32 GiB DDR4,
AMD Radeon RX 6600, KIOXIA BG4 NVMe SSD, Linux.

Full details: [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## Flags in the output

ferrobench tells you when not to trust a number:

| Flag | Meaning |
|---|---|
| `noisy: ±x%` | the samples varied more than 3 % even after a re-run; something else was probably using the machine |
| `throughput changed x% part-way through` | step change during the test, typically thermal or power throttling |
| `outlier: Nx the average…` | this test is more than 3× the rest of its group: a lopsided result worth a closer look (see anti-gaming) |
| `timer discrepancy` | monotonic and wall clocks disagreed (VM timer problems, clock adjustments, tampering) |
| `quick mode`, `non-standard …`, `DEBUG BUILD` | settings that make the score not directly comparable |

## Repeatability: measured, not promised

Ten full runs back-to-back on the reference machine, each with a fresh
random seed. GPU was re-measured for workload v3 over 5 runs:

| Category | Spread across runs | Notes |
|---|---|---|
| GPU | **−0.2 % … +0.1 %** | the two render tests individually: ±1 % |
| Memory | **−0.6 % … +0.2 %** | one run at −4.6 %, flagged `noisy` (background activity) |
| CPU | **−1.7 % … +0.4 %** | same run at −7.4 %, flagged `noisy` |
| Storage | **bimodal: ≈ 1000 or ≈ 610** | the reference SSD idles at ~70 °C and thermally throttles; ferrobench flags it |

CPU, memory and GPU are well within the ±3 % goal. **Storage is only as
repeatable as the drive's thermal state.** The reference machine's small
M.2 2230 SSD sits at its throttle point even at idle, so roughly half the
runs measured a throttled drive (every storage test about 40 % slower,
reads included). That is genuine hardware behaviour, and ferrobench reports
it rather than hiding it (`throughput changed … part-way through`). A drive
with adequate cooling should not show this. For the most consistent storage
numbers, let the system idle for a few minutes between runs. See
[docs/METHODOLOGY.md](docs/METHODOLOGY.md#getting-repeatable-results).

## Tips for reliable results

* Close other applications. Plug laptops in and use a performance power profile.
* Benchmark a drive by pointing `--storage-path` at it, not at `/tmp`.
* Leave a few minutes between runs. Desktop CPUs with long turbo windows
  and hot SSDs both "remember" the previous run.
* Compare scores only with the same `workload_version` (shown in the header).
  Version 2 added the render tests and re-calibrated the GPU category;
  version 3 made the render tests much heavier.

## Documentation

* [docs/METHODOLOGY.md](docs/METHODOLOGY.md): what each test does and why, the measurement protocol, scoring, repeatability
* [docs/ANTI_GAMING.md](docs/ANTI_GAMING.md): threat model and countermeasures
* [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md): development workflow, adding tests, re-calibrating
* API docs: `cargo doc --no-deps --open`

## License

Dual-licensed under either of

* Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
* MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option. Unless you explicitly state otherwise, any contribution
intentionally submitted for inclusion in the work, as defined in the
Apache-2.0 license, shall be dual licensed as above, without any additional
terms or conditions.
