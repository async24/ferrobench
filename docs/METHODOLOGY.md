# Methodology

This document explains what ferrobench measures, how it turns measurements
into one number, and the choices made to keep that number **repeatable**.

## Goals

1. **Repeatable.** Running twice on the same idle machine should give
   scores within a few percent of each other.
2. **Representative.** Cover the kinds of work real software does, not one
   synthetic kernel per component.
3. **Comparable.** Scores mean the same thing across operating systems,
   architectures and core counts.
4. **Hard to game.** See [`ANTI_GAMING.md`](ANTI_GAMING.md).
5. **Portable.** Anything with a Rust toolchain can run it. GPU support needs
   a wgpu backend (Vulkan, Metal, DX12 or GL).

## The measurement protocol

Every test runs through the same harness (`src/harness.rs`):

| Step | Timed? | Purpose |
|---|---|---|
| `setup` | no | Allocate buffers and generate input data from the run's seed. |
| warm-up | no | Run for at least 0.6 s (1 run for costly tests). Ramps CPU/GPU clocks out of idle, warms caches and TLBs, faults in pages, triggers shader compilation. The first warm-up result is verified. |
| `prepare(seed)` | no | Perturb the input before each iteration. |
| `run()` | **yes** | One fixed unit of work. |
| `verify()` | no | One randomly pre-selected timed iteration is audited. |

### Fixed work, measured time

Each `run()` performs a *fixed* amount of work and we measure how long it
takes. The alternative, counting how much work fits in a time window,
makes the work itself vary with speed and complicates verification.
Throughput is `work / median_time`.

### Iteration count

The iteration count is chosen from the last warm-up time so each test takes
about 2.5 s, clamped to 5–30 iterations (`--quick`: 0.5 s, 3–8). Slow
machines therefore run fewer, longer iterations instead of taking forever.
"Costly" tests (sequential write, which rewrites the whole test file each
run) get one warm-up run and at most 3 timed runs, with no noise retries.
This limits SSD wear and heat and avoids pushing the drive into a degraded
state (exhausted SLC cache, thermal throttling) that would distort later
tests. A full run writes about 2.5 GiB in total.

### Median and robust CV

The reported time is the **median** sample, which ignores the occasional
iteration disturbed by a background task. Noise is reported as a **robust
coefficient of variation**, `1.4826 × MAD / median`. The constant makes it
comparable to an ordinary standard-deviation-based CV, but a single outlier
cannot inflate it.

If a batch's robust CV exceeds 3 % (5 % in quick mode), the batch is re-run
once and the quieter batch is kept. If it is still noisy, the test is
flagged `noisy`. It still counts, but the flag tells you not to trust small
differences.

### Throttling detection

Throttling shows up as a *step*: iterations are fast, then suddenly slower
and stay slow. The harness compares the median of the first half of the
samples with the median of the second half. A change of more than 20 % is
flagged as `throughput changed x% part-way through the test`. The median
already limits the damage, and the flag tells you the number was measured
in a degraded state.

### Execution order

Categories run in the order **Storage → CPU → Memory → GPU** (results are
displayed in the usual order). Storage goes first because SSDs, especially
small M.2 drives mounted near a graphics card, throttle when heat-soaked by
the CPU and GPU tests. Within storage, reads run before writes, so they
always see data written exactly once, just before.

## Workloads

### CPU

Every CPU workload runs twice: on one thread (single-thread score) and on
every hardware thread (multi-thread score). In multi-thread mode each
thread gets its *own* kernel instance with the *same* per-thread work, so
total work scales with thread count and throughput stays comparable across
machines.

| Test | Exercises | Per-thread work |
|---|---|---|
| SHA-256 | 32-bit integer ALU, rotates, long dependency chains | 32 × 1 MiB |
| LZ compression | hashing, unpredictable branches, byte access | 4 × ~4 MiB text |
| Prime sieve | integer division, strided stores, L1-resident data | 2^26 integers |
| Matrix multiply | FP64 multiply-add, cache blocking, auto-vectorisation | 48 × 192³ × 2 FLOP |
| N-body | FP64 division and sqrt, dependent math | 160 steps × 73 536 pairs |
| Sort | branch mispredictions, streaming memory | 2^20 u32 keys |
| JSON parse | byte-at-a-time scanning, recursion, branchy control flow | 16 × 2 MiB |

All workloads are implemented in the crate, not taken from dependencies, so
a dependency update can never shift scores. They are plain, portable Rust
compiled for the baseline target (no `-C target-cpu=native`). That keeps a
given binary's results comparable everywhere, at the cost of not using the
newest SIMD extensions. The build's enabled target features are recorded in
every report.

### Memory

| Test | What | Notes |
|---|---|---|
| STREAM Copy/Scale/Add/Triad | sustained bandwidth | three 128 MiB arrays (384 MiB) on all threads; bytes counted the STREAM way |
| Memory latency | load-to-use latency | random single-cycle pointer chase over 256 MiB, 64 B per node |

The arrays are much larger than any CPU's last-level cache, so the tests
measure DRAM, not cache. Pages are first touched by the threads that later
use them (NUMA-friendly).

### GPU

| Test | What |
|---|---|
| FMA compute | 2^20 invocations × 8192 iterations × 8 `vec4<f32>` FMA chains |
| VRAM bandwidth | 32 compute passes reading and writing 128 MiB buffers (ping-pong) |
| Host↔device transfer | 64 MiB upload, device copy, 64 MiB mapped read-back |
| Raymarched scene | 4 frames at 1920×1080 per iteration, reported in FPS (about 30 on the reference GPU). A fragment shader flies over an endless procedural city at dusk: three-tier towers with carved window grids and floating light orbs, sphere-traced through a signed distance field that evaluates the 2×2 nearest city blocks per step (up to 160 steps per ray). Then come soft shadows (up to 64 steps), 5-tap ambient occlusion, lighting from nearby orbs, glow along the ray, a second ray-march for reflections in the wet street and the towers' glass, and fog. Two samples per pixel (rotated-grid supersampling), blended 60/40 with the previous frame. One submission per frame. Loads the shader cores with long, divergent loops, the way pixel-heavy effects in games do. |
| Particle storm | 4 frames at 1920×1080 per iteration, reported in FPS (about 30 on the reference GPU). Each frame: a compute pass integrates 2^23 (8.4 million) particles through 4 physics steps around 16 moving gravity wells; a pass fades the 32-bit float accumulation buffer by 25 %; every particle is drawn as an additively blended disc sprite of radius 3.75 px (six vertices each, pulled from the particle buffers), coloured by its speed; the result is tone-mapped. Loads compute, vertex processing, rasterisation and above all 128-bit blending, which limits real particle-heavy effects. Needs 32-bit float blending (`FLOAT32_BLENDABLE`, present on current desktop GPUs); without it the test is skipped. |

The two render tests always render **offscreen at a fixed 1920×1080**, and
they are timed exactly like every other test. Window size, vsync and the
compositor cannot affect them. The GUI shows their latest frame as a
preview, sharing the same GPU device. Some inputs are random per run (the
pillar layout, colours, hash salts, initial particles and well phases).
Parameters that set the *cost* of a frame (sun direction, camera path,
gravity-well orbits) are fixed, because randomising them made the score
depend on the seed by ±1.3 %. The raymarch camera flies a straight line
and crosses one city block every 16 frames (4 iterations), so the cost
cycles with a short, fixed period. Particles respawn on a fixed, hash-driven schedule, so the
cloud never collapses and every frame costs about the same.

Operating systems reset a GPU that spends too long on one job. On GPUs that
would need more than 0.3 s for a job (estimated in the untimed setup), it is
therefore submitted in pieces of about 50 ms. The total work, shaders and
verification are the same. Faster GPUs, including the reference GPU, always
get the work in one piece.

If no GPU adapter is found, or the binary was built without the `gpu`
feature, the GPU category is **skipped** and the overall score is marked
**partial**. Software adapters (e.g. llvmpipe) are reported with a note.

### Storage

| Test | Pattern | Unit |
|---|---|---|
| Sequential read | 1 MiB blocks over the 512 MiB file | MB/s |
| Random read 4K | 4096 reads at random 4 KiB-aligned offsets, queue depth 1 | IOPS |
| Sequential write | 1 MiB blocks over the whole file, then `fsync` | MB/s |
| Random write 4K | 4096 writes at random 4 KiB-aligned offsets, then `fsync` | IOPS |

The tests use direct I/O to bypass the OS page cache, 4 KiB-aligned
buffers, unique incompressible sectors, and read-back verification. The file
is 512 MiB, far larger than any drive's internal read cache, while keeping
total writes per run around 2.5 GiB to limit wear and heat.

**Pick the drive you want to measure with `--storage-path`.** The default
is the current directory. On Linux, ferrobench warns if the path is on a
RAM-backed filesystem such as tmpfs (often `/tmp`).

## Scoring

```
test score     = 1000 × throughput / reference_throughput
group score    = geomean(test scores in group)
category score = geomean(group scores)     # CPU: single + multi
overall        = geomean(category scores)
```

* **1000 = the reference system** on every test.
* The **geometric mean** is the only mean for which ratios between machines
  do not depend on the choice of reference. It also damps single extremes.
* **Failed** tests score 0 and make their category and the overall score
  **INVALID**.
* **Skipped** tests (unsupported) are excluded, and the affected scores are
  marked **partial**. Running only some categories also gives a partial
  overall score.

### Reference system

The reference values in `src/score.rs` were measured with ferrobench
itself (median of three full runs) on:

* CPU: Intel Core i7-10700 (8 cores / 16 threads, 16 MiB L3)
* GPU: AMD Radeon RX 6600 (Vulkan via RADV, wgpu 30)
* RAM: 32 GiB DDR4
* Storage: KIOXIA KBG40ZNV512G NVMe SSD (btrfs, Linux)

The GPU references were re-measured for workload version 2 (median of
three GPU-category runs), when the render tests were added and wgpu moved
to version 30. Version 3 made both render tests much heavier (about 30 FPS
on the reference GPU instead of 240 and 920), and their references were
re-measured (median of five runs). That upgrade alone made the host↔device transfer test about
40 % faster on the same hardware, which is why a library upgrade that
touches a workload's code path also bumps the version.

Reference values are tied to `WORKLOAD_VERSION`. Any change that alters a
workload's throughput must bump the version and re-calibrate (see
[`CONTRIBUTING.md`](CONTRIBUTING.md)).

## Getting repeatable results

The harness removes most noise, but some sources are outside its control:

* **Close other programs**, especially browsers, compilers, indexers and
  backups.
* **Plug in laptops** and use a performance power profile. Battery modes
  cap clocks.
* **Thermals.** Long multi-thread runs heat the CPU, and small coolers
  throttle. Repeat runs to check.
* **Turbo power budgets.** Many desktop CPUs may exceed their long-term
  power limit only for a while, averaged over a window that can be minutes
  long (the reference machine: 65 W long-term over a 223 s window, 224 W
  short-term). A run that starts soon after a previous one has less turbo
  budget left, and the last multi-thread tests run slower. On the reference
  machine this moves one test by up to 10 % but the overall score by only
  about 0.2 %.
* **Storage state and temperature.** SSDs, especially DRAM-less and QLC
  models, slow down after heavy writes while they empty their SLC cache and
  garbage-collect, and small M.2 drives throttle when hot. The reference
  machine's SSD idles at about 70 °C, right at its throttle point, so its
  storage score alternates between about 1000 (cool) and about 610
  (throttled: every storage test about 40 % slower, reads included). This
  is genuine hardware behaviour, so ferrobench reports it (with the
  throughput-change flag) rather than masking it. If your storage score
  jumps between two levels, check the drive's temperature
  (`smartctl -A`, `nvme smart-log`, or your vendor's tool).
* **The GUI** has almost no effect: on the reference machine (workload v3)
  the GPU category scored 994.2 in the GUI and 995.5 from the CLI (median
  of 3 each, alternating), a 0.13 % difference, and single-thread CPU
  scores matched within 0.3 %. During the render tests the window shows
  each new frame, which costs the raymarch test up to about 1 % in a single
  run. Outside the render tests the window redraws about 10 times a second,
  using under 1 % of one core.
* **Virtual machines** add scheduling and timer noise, and the timer-integrity
  flag may fire.
* Always benchmark a **release build** (`cargo build --release` or
  `cargo install`). Debug builds are flagged and meaningless.

## Comparability rules

Two scores are directly comparable only if they share the same
`workload_version` and come from release builds with the default settings
(no `--threads`, default `--storage-size`, not `--quick`). Non-standard
settings are recorded in the report's `flags`. Compiler versions can shift
CPU results by a few percent, so the report records the exact `rustc`.
