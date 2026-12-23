# Anti-gaming design

ferrobench is open source, so anyone, including a hardware vendor, can read
exactly what every test does. That rules out secrecy as a defence. Instead,
the suite is built so the cheapest reliable way to score well is to **actually
be fast at general-purpose work**.

This document lists each attack we considered, the countermeasure, and the
reasoning behind it. It also lists what ferrobench *cannot* defend against.

## Threat model

The adversary is a component manufacturer (CPU, GPU, memory, SSD) or a
driver/firmware author who wants a higher ferrobench score without making a
generally faster product. Historical examples from other benchmarks include:

* GPU drivers that detected a benchmark by executable name or shader hash
  and substituted cheaper shaders or lowered precision.
* SSD controllers whose transparent compression made all-zero or repetitive
  test data look far faster than real data.
* Compilers and CPUs tuned for one famous kernel to the detriment of
  everything else.

## Countermeasures

### 1. Fresh random inputs every run (and every iteration)

**Attack:** recognise a known input and return a precomputed or cached
answer.

**Defence:** every run draws a seed from OS entropy
(`rng::entropy_seed`). All input data is generated from it at run time with
ferrobench's own PRNG. Before *every timed iteration*, `Benchmark::prepare`
receives a fresh seed and perturbs the input: new sieve window, new sort
keys, new JSON document, new matrix element, new GPU salt, new storage
stamps.

**Why it does not hurt repeatability:** the *amount and structure* of the
work is fixed. Only the contents change, so every iteration costs the same
in expectation. `--seed` reproduces a run exactly when needed.

### 2. Every result is verified, and the audit is unannounced

**Attack:** skip work, reduce precision, or return garbage quickly.

**Defence:** each benchmark implements `verify()` with an *independent*
check where possible:

| Test | Verification |
|---|---|
| SHA-256 | known-answer test vectors, then a full recompute |
| LZ compression | decompress and compare byte-for-byte with the input |
| Prime sieve | recount with a separate, non-segmented sieve, plus a prime-number-theorem sanity check |
| Matrix multiply | recompute 64 random elements with a naive dot product |
| N-body | conservation of momentum, plus an exact reproducibility check |
| Sort | output ordered, and sum/XOR of all keys unchanged |
| JSON parse | parser counts must equal what the generator recorded |
| STREAM | 4096 random elements recomputed bit-exactly |
| Memory latency | after exactly N hops of the single-cycle chain the walker must be back at its start node |
| GPU FMA | 256 random invocations recomputed on the CPU in f64 (1 % tolerance) |
| GPU bandwidth | 4096 random elements recomputed on the CPU |
| GPU transfer | read-back compared byte for byte with the upload |
| Raymarched scene | 192 random pixels re-rendered on the CPU (both samples) through **every frame** of the iteration (a line-by-line port of the shader), starting from a snapshot of the history buffer taken before the run. 85 % must match within 0.08; the rest allow for GPU/CPU transcendental differences at silhouettes. Each pixel's alpha holds a hash of its exact coordinates and the iteration salt, which must match **exactly**. |
| Particle storm | a stratified random sample of 262,144 particles (one in 32, at offsets the GPU cannot predict) re-simulated on the CPU (multi-threaded) through every physics step from a snapshot; 99 % must end within 0.02. The rendered image's total energy is predicted from the same sample: for each particle and frame, exactly which pixel centres its disc covers and the colour it adds, scaled by the sampling ratio, with 25 % decay per frame. It must match within 5 % (on the reference GPU it matches within 0.1 %). |
| Storage | per-sector stamps checked on read-back |

The harness verifies the first warm-up run and one **timed** iteration
chosen at random *before the batch starts*. Hardware cannot tell which
iteration is audited, so cheating on any iteration risks detection.

A failed verification scores the test **0** and marks its category and the
overall result **INVALID**. ferrobench exits with code 2. There is no flag to
disable verification.

### 3. Runtime-generated GPU shaders

**Attack:** a driver detects the benchmark's shader (by hash or text) and
substitutes a hand-optimised or lower-precision version.

**Defence:** the WGSL source is generated at run time with seed-derived
constants baked in (FMA coefficients, bandwidth multipliers). The shader
text, and therefore any hash of it, is different on every run. Loop counts
and salts come from a uniform buffer, so the compiler cannot constant-fold
the work.

The FMA coefficients are chosen so the result still depends strongly on
the iteration count (`A^8192` is between 0.44 and 0.85). Skipping half the
iterations changes the output by about 20 %, far outside the 1 % verification
tolerance.

The render tests close the usual graphics-driver shortcuts:

* **Rendering at lower resolution and upscaling**, or skipping pixels: the
  per-pixel coordinate hash would be wrong.
* **Skipping or merging frames:** each raymarch frame is blended into the
  next (40 % of the old frame survives each step), and each particle frame
  advances a chaotic simulation, so the final state depends on every
  frame. Skipping a fraction of the particle sprites, or drawing them
  smaller, cuts the image energy by more than the 5 % tolerance.
* **Lower precision:** the CPU reference uses f32 like the shader. Large
  precision cuts push pixels and particles outside tolerance.

Detecting by executable name is still possible, but trivially defeated by
renaming the binary. If you suspect it, run `cp ferrobench xyz && ./xyz`
and compare.

### 4. Incompressible, unique storage data

**Attack:** controller-level compression or deduplication makes test data
cheap to store.

**Defence:** every 4 KiB sector is random data with a 16-byte stamp
`(hash(seed, sector), sector)` at its start. Every sector is unique (no
dedup) and incompressible (no compression gain). Reads fold the stamps into
a checksum compared against what was written, which also catches devices
that return stale or fabricated data. Direct I/O keeps the OS page cache out
of the measurement.

### 5. Incompressible memory, unpredictable access

**Attack:** memory compression or a prefetcher trained on a fixed pattern.

**Defence:** STREAM arrays are filled with random doubles. The
pointer-chase cycle is a random permutation generated from the run's seed
and re-shuffled after every audit, and each iteration starts at a random
node.

### 6. Breadth plus geometric means

**Attack:** build hardware that excels at one test.

**Defence:** there are 7 CPU workloads in 2 modes, 5 memory tests, 5 GPU
tests (compute, bandwidth, transfer and two real render workloads) and 4
storage tests, covering integer, floating-point, branchy,
streaming and latency-bound behaviour. Scores are combined with geometric
means, so a 10× gain on one of 7 tests lifts that group by only
10^(1/7) ≈ 1.39×. Being broadly fast pays; being narrowly fast barely does.

CPU workloads are portable Rust, not hand-written intrinsics, and do not use
fixed-function units such as SHA or AES instructions. They measure the
general-purpose core.

### 7. Outlier flagging (not capping)

**Attack:** same as above, but for so large an advantage that even the
geometric mean is moved noticeably.

**Defence:** any test scoring more than **3×** the geometric mean of the
other tests in its group is flagged (`[!] outlier` in text output, `flags`
in JSON). The score is **not** capped. Real hardware has legitimate
specialised strengths (wide SIMD, huge caches, Optane-class storage), and
capping would punish honest engineering. A flag makes a lopsided profile
obvious to anyone reading the result without discarding real performance.

### 8. Timer integrity

**Attack:** tampered or virtualised timers that run slow.

**Defence:** the monotonic clock is compared with the wall clock over the
whole run. A discrepancy of more than 2 % (or 0.5 s) is flagged. This
catches broken VM timers and crude tampering. NTP adjustments can also
trigger it, and the flag says so.

### 9. Audit trail

Every report includes the ferrobench version, the workload version, the
exact compiler version and target, the seed, each test's verification
status, every timed sample, and all flags. A published score can be checked
for consistency and replayed.

### 10. Signed reports (leaderboard)

**Attack:** edit the exported JSON and submit it to
[ferrobench.dev](https://ferrobench.dev).

**Defence:** official release builds sign every report with an Ed25519 key
that is not in the repository, so changing a single character makes the
report invalid. A plain hash would not help, because anyone could recompute
it. The server also recalculates every score from the raw samples, accepts
only complete runs with the default settings, rejects storage results
measured on a RAM disk or through the OS cache, and accepts each run once.
Every entry shows its SHA-256 and offers the signed report for download.

The signature has a hard limit: the key ships inside the binary, so it
proves only that a report came from an official build (or from someone who
extracted the key), **not** that the numbers are real. The server therefore
does not trust the numbers. In `web/src/verify.js` it independently checks
that:

* **Each test did the fixed amount of work the workload defines.** The work
  per run is deterministic (only the multi-thread CPU tests scale, linearly,
  with the thread count), so it is pinned to a known value in
  `reference.json`. Inflating it is the most direct forgery and this rejects
  it outright.
* **No score is physically implausible.** A score of 1000 is the reference
  machine; nothing real is anywhere near 100× that.
* **The results are mutually consistent.** Multi-thread throughput cannot
  exceed single-thread throughput times the core count (beyond a small margin
  for cache effects), and the four STREAM bandwidths must agree to within a
  small factor.

A report that trips any of these is **quarantined**: stored and deduplicated,
available for review, but never shown on the leaderboard unless an operator
clears `hidden`. Forging a convincing entry therefore means fabricating a
whole machine whose ~28 numbers are internally consistent and physically
plausible — not editing one figure. That is far harder, and still cannot be
made impossible for a local, open-source benchmark (see below).

## Known limitations

No user-space benchmark can be fully tamper-proof. ferrobench does **not**
defend against:

* **A malicious OS, kernel or modified binary.** If the system lies about
  time or edits ferrobench's memory, all bets are off. Build from source.
* **Extracting the signing key.** The key is inside the release binaries, so
  a reverse engineer can recover it (masking in `build.rs` only slows a scan,
  it does not prevent it) and sign reports the server will accept as
  "official". The signature stops edited files, not that. This is exactly why
  the server does not trust the numbers in a signed report: the work,
  plausibility and consistency checks in section 10 quarantine a forgery, and
  a leaked key can still be revoked (see `web/README.md`). What those checks
  cannot catch is a *modest, self-consistent* lie — someone with the key
  claiming hardware a little faster than it is — which is why high ranks still
  warrant human review.
* **Executable-name detection.** Mitigated only by renaming the binary (see
  above).
* **Genuine but narrow optimisation that also passes verification.** For
  example, a CPU with an enormous cache will legitimately do well on cache-
  sensitive tests. This is real performance. The outlier flag makes it
  visible.
* **Thermal or power "boost for benchmarks" behaviour** that cannot be
  distinguished from normal boost. Repeated runs (see `METHODOLOGY.md`) are
  the best check.

If you find a way to game ferrobench, please open an issue. Hardening the
suite is a core goal, and fixes bump `WORKLOAD_VERSION` so old and new
scores are never mixed.
