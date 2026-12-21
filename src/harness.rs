//! The measurement harness: warm-up, timed iterations, noise control and
//! randomised result verification.
//!
//! Every benchmark implements [`Benchmark`]. The harness drives it through a
//! fixed protocol (see [`run_benchmark`]):
//!
//! 1. **setup** – allocate and generate inputs (untimed).
//! 2. **warm-up** – run until [`HarnessConfig::warmup`] has elapsed (at
//!    least once). This ramps CPU clocks, warms caches and faults in memory.
//!    The first warm-up result is verified so broken implementations fail
//!    fast.
//! 3. **timed batch** – the iteration count is chosen from the warm-up time
//!    so each test takes roughly [`HarnessConfig::budget`]. Before each
//!    iteration [`Benchmark::prepare`] receives a fresh random seed
//!    (untimed), then only [`Benchmark::run`] is timed.
//! 4. **spot check** – one timed iteration, chosen at random *before* the
//!    batch starts, is verified right after it runs. Because the hardware
//!    cannot know which iteration is audited, skipping work on any of them
//!    risks a failed run.
//! 5. **noise control** – if the robust CV of the batch exceeds
//!    [`HarnessConfig::cv_threshold`], the batch is re-run (up to
//!    [`HarnessConfig::max_retries`] times) and the quietest batch is kept.
//!
//! The reported value is the **median** iteration time.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::{Duration, Instant};

use serde::Serialize;

use crate::rng::Rng;
use crate::stats;

/// Relative change between the first and second half of a test's samples
/// above which the result is flagged as a level shift.
pub const LEVEL_SHIFT_THRESHOLD: f64 = 0.20;

/// Top-level hardware category. Each contributes one sub-score.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Category {
    /// Processor: integer, floating-point and mixed workloads.
    Cpu,
    /// Main memory: bandwidth and latency.
    Memory,
    /// Graphics processor: compute throughput, VRAM bandwidth, PCIe transfer.
    Gpu,
    /// Persistent storage: sequential and random I/O.
    Storage,
}

impl Category {
    /// All categories in display order.
    pub const ALL: [Category; 4] =
        [Category::Cpu, Category::Memory, Category::Gpu, Category::Storage];

    /// Categories in execution order. Storage runs first, while the
    /// system is coolest: SSDs, especially small M.2 drives near a GPU,
    /// throttle when heat-soaked by the CPU and GPU tests.
    pub const EXECUTION_ORDER: [Category; 4] =
        [Category::Storage, Category::Cpu, Category::Memory, Category::Gpu];

    /// Human-readable name.
    pub fn label(self) -> &'static str {
        match self {
            Category::Cpu => "CPU",
            Category::Memory => "Memory",
            Category::Gpu => "GPU",
            Category::Storage => "Storage",
        }
    }
}

/// A group of tests that are averaged together before being combined into
/// a category score (the CPU category has separate single- and multi-thread
/// groups; the others have one group each).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Group {
    /// CPU tests running on one thread.
    CpuSingle,
    /// CPU tests running on every hardware thread.
    CpuMulti,
    /// Memory tests.
    Memory,
    /// GPU tests.
    Gpu,
    /// Storage tests.
    Storage,
}

impl Group {
    /// All groups in display order.
    pub const ALL: [Group; 5] =
        [Group::CpuSingle, Group::CpuMulti, Group::Memory, Group::Gpu, Group::Storage];

    /// The category this group belongs to.
    pub fn category(self) -> Category {
        match self {
            Group::CpuSingle | Group::CpuMulti => Category::Cpu,
            Group::Memory => Category::Memory,
            Group::Gpu => Category::Gpu,
            Group::Storage => Category::Storage,
        }
    }

    /// Human-readable name.
    pub fn label(self) -> &'static str {
        match self {
            Group::CpuSingle => "CPU single-thread",
            Group::CpuMulti => "CPU multi-thread",
            Group::Memory => "Memory",
            Group::Gpu => "GPU",
            Group::Storage => "Storage",
        }
    }
}

/// How a test's throughput is displayed. Internally every test reports
/// *work units per second* in base units (bytes, FLOPs, operations).
#[derive(Clone, Copy, Debug, Serialize)]
pub enum Unit {
    /// Bytes per second, shown as MB/s (10^6).
    MegabytesPerSec,
    /// Floating-point operations per second, shown as GFLOPS.
    Gflops,
    /// Operations per second, shown as `M <label>/s`.
    MegaOps(&'static str),
    /// Events per second shown as-is with the given label (e.g. `FPS`).
    PerSec(&'static str),
    /// I/O operations per second.
    Iops,
    /// Operations per second, shown inverted as nanoseconds per operation
    /// (used for latency, where lower is better).
    NanosPerOp,
}

impl Unit {
    /// Converts a throughput in base units/second to the display value.
    pub fn display_value(self, throughput: f64) -> f64 {
        match self {
            Unit::MegabytesPerSec | Unit::MegaOps(_) => throughput / 1e6,
            Unit::Gflops => throughput / 1e9,
            Unit::Iops | Unit::PerSec(_) => throughput,
            Unit::NanosPerOp => {
                if throughput > 0.0 {
                    1e9 / throughput
                } else {
                    f64::INFINITY
                }
            }
        }
    }

    /// Display label for the unit.
    pub fn label(self) -> String {
        match self {
            Unit::MegabytesPerSec => "MB/s".into(),
            Unit::Gflops => "GFLOPS".into(),
            Unit::MegaOps(l) => format!("M {l}/s"),
            Unit::Iops => "IOPS".into(),
            Unit::PerSec(l) => l.to_string(),
            Unit::NanosPerOp => "ns".into(),
        }
    }
}

/// Static description of a benchmark.
#[derive(Clone, Debug)]
pub struct BenchInfo {
    /// Stable identifier, e.g. `cpu.st.sha256`. Used to look up the
    /// reference value, so it must never change for a given workload.
    pub id: String,
    /// Human-readable name.
    pub name: String,
    /// Group the test is averaged into.
    pub group: Group,
    /// Display unit.
    pub unit: Unit,
}

/// Why a benchmark could not start.
#[derive(Debug)]
pub enum SetupError {
    /// The hardware/OS does not support this test (e.g. no GPU). The test is
    /// excluded from scoring and the result is marked partial.
    Unsupported(String),
    /// Setup failed unexpectedly. The test counts as failed.
    Failed(String),
}

/// A single benchmark workload.
///
/// Implementations must do a **fixed amount of work** per [`run`] call and
/// report it via [`work_per_run`]. All randomness must come from the `rng`
/// passed to [`setup`] and the seeds passed to [`prepare`].
///
/// [`run`]: Benchmark::run
/// [`work_per_run`]: Benchmark::work_per_run
/// [`setup`]: Benchmark::setup
/// [`prepare`]: Benchmark::prepare
pub trait Benchmark {
    /// Describes the benchmark.
    fn info(&self) -> BenchInfo;
    /// Allocates and generates input data. Untimed.
    fn setup(&mut self, rng: &mut Rng) -> Result<(), SetupError>;
    /// Perturbs inputs for the next iteration using `iter_seed`. Untimed.
    ///
    /// This is what stops hardware from caching or precomputing results
    /// across iterations: every iteration's input is different.
    fn prepare(&mut self, iter_seed: u64) -> Result<(), String> {
        let _ = iter_seed;
        Ok(())
    }
    /// Performs one iteration of the workload. **This is the only timed
    /// part.**
    fn run(&mut self) -> Result<(), String>;
    /// Checks that the most recent [`run`](Benchmark::run) produced a
    /// correct result. Untimed. Returning `Err` fails the test.
    fn verify(&mut self) -> Result<(), String>;
    /// Work performed by one `run`, in the base unit of [`BenchInfo::unit`].
    fn work_per_run(&self) -> f64;
    /// Optional notes about the conditions of the measurement (e.g. "OS
    /// cache could not be bypassed"). Read after the benchmark has run.
    fn notes(&self) -> Vec<String> {
        Vec::new()
    }
    /// Whether each run is expensive for the hardware (e.g. writes a whole
    /// gigabyte to an SSD). Costly benchmarks get exactly one warm-up run,
    /// at most 3 timed runs ([`HarnessConfig::min_iters`] if lower) and no
    /// noise retries,
    /// to limit wear and avoid pushing the device into a degraded state
    /// (exhausted SLC cache, garbage collection) that would distort later
    /// tests.
    fn costly(&self) -> bool {
        false
    }
}

/// Harness parameters. See [`HarnessConfig::standard`] and
/// [`HarnessConfig::quick`].
#[derive(Clone, Debug, Serialize)]
pub struct HarnessConfig {
    /// Minimum warm-up time per test.
    pub warmup: Duration,
    /// Maximum number of warm-up runs (bounds very short workloads).
    pub max_warmup_runs: usize,
    /// Target duration of one timed batch.
    pub budget: Duration,
    /// Minimum number of timed iterations.
    pub min_iters: usize,
    /// Maximum number of timed iterations.
    pub max_iters: usize,
    /// If set, overrides the computed iteration count.
    pub fixed_iters: Option<usize>,
    /// Robust CV above which a batch is considered noisy and re-run.
    pub cv_threshold: f64,
    /// Number of extra batches allowed for a noisy test.
    pub max_retries: usize,
}

impl HarnessConfig {
    /// The default, precision-oriented configuration (full run ≈ 3 min).
    pub fn standard() -> Self {
        Self {
            warmup: Duration::from_millis(600),
            max_warmup_runs: 50,
            budget: Duration::from_millis(2500),
            min_iters: 5,
            max_iters: 30,
            fixed_iters: None,
            cv_threshold: 0.03,
            max_retries: 1,
        }
    }

    /// A faster, noisier configuration (`--quick`).
    pub fn quick() -> Self {
        Self {
            warmup: Duration::from_millis(150),
            max_warmup_runs: 10,
            budget: Duration::from_millis(500),
            min_iters: 3,
            max_iters: 8,
            fixed_iters: None,
            cv_threshold: 0.05,
            max_retries: 0,
        }
    }
}

/// Outcome of a test.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "state", content = "reason", rename_all = "lowercase")]
pub enum Status {
    /// Ran and passed verification.
    Passed,
    /// Ran but produced a wrong result, errored or panicked. Scores 0 and
    /// invalidates its category.
    Failed(String),
    /// Not supported on this system; excluded from scoring.
    Skipped(String),
}

/// Everything measured for one test.
#[derive(Clone, Debug, Serialize)]
pub struct TestResult {
    /// Stable test identifier.
    pub id: String,
    /// Human-readable name.
    pub name: String,
    /// Category.
    pub category: Category,
    /// Group.
    pub group: Group,
    /// Display unit label.
    pub unit: String,
    /// Outcome.
    pub status: Status,
    /// Timed iterations in the kept batch.
    pub iterations: usize,
    /// Batches run (more than 1 means the first was too noisy).
    pub batches: usize,
    /// Work units per iteration (base units).
    pub work_per_run: f64,
    /// Median iteration time in seconds.
    pub median_secs: f64,
    /// Work units per second, computed from the median.
    pub throughput: f64,
    /// Throughput converted to the display unit.
    pub value: f64,
    /// Robust coefficient of variation of the kept batch.
    pub cv: f64,
    /// Every timed sample of the kept batch, in seconds.
    pub samples_secs: Vec<f64>,
    /// Whether the randomly chosen iteration passed verification.
    pub verified: bool,
    /// Score relative to the reference machine (filled in by
    /// [`crate::score`]).
    pub score: Option<f64>,
    /// Warnings attached to this result (noisy, outlier, …).
    pub flags: Vec<String>,
    /// Measurement notes reported by the benchmark itself.
    pub notes: Vec<String>,
}

impl TestResult {
    fn new(info: &BenchInfo) -> Self {
        Self {
            id: info.id.clone(),
            name: info.name.clone(),
            category: info.group.category(),
            group: info.group,
            unit: info.unit.label(),
            status: Status::Skipped("not run".into()),
            iterations: 0,
            batches: 0,
            work_per_run: 0.0,
            median_secs: 0.0,
            throughput: 0.0,
            value: 0.0,
            cv: 0.0,
            samples_secs: Vec::new(),
            verified: false,
            score: None,
            flags: Vec::new(),
            notes: Vec::new(),
        }
    }

    /// Builds a result for a test that was never started (e.g. its category
    /// is unavailable).
    pub fn skipped(info: &BenchInfo, reason: impl Into<String>) -> Self {
        let mut r = Self::new(info);
        r.status = Status::Skipped(reason.into());
        r
    }
}

/// The stage a running test is in, reported to an [`Observer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Allocating and generating inputs.
    Setup,
    /// Untimed warm-up runs.
    Warmup,
    /// A timed batch (`batch` counts from 1).
    Timed {
        /// Batch number (more than 1 when re-running a noisy batch).
        batch: usize,
        /// Iterations in this batch.
        iterations: usize,
    },
}

/// Receives live progress from [`run_benchmark_observed`] and can cancel
/// it. Every method has a no-op default.
pub trait Observer {
    /// The test entered a new phase.
    fn phase(&mut self, phase: Phase) {
        let _ = phase;
    }
    /// A timed iteration finished: its index within the batch, its duration
    /// and the work it performed (so `work / secs` is the live throughput).
    fn sample(&mut self, index: usize, secs: f64, work: f64) {
        let _ = (index, secs, work);
    }
    /// Polled between runs; returning `true` stops the test, which is then
    /// reported as skipped ("cancelled").
    fn cancelled(&self) -> bool {
        false
    }
}

/// An [`Observer`] that ignores everything.
pub struct Silent;

impl Observer for Silent {}

enum Abort {
    Skip(String),
    Fail(String),
    Cancel,
}

impl From<SetupError> for Abort {
    fn from(e: SetupError) -> Self {
        match e {
            SetupError::Unsupported(r) => Abort::Skip(r),
            SetupError::Failed(r) => Abort::Fail(r),
        }
    }
}

struct Measured {
    samples: Vec<f64>,
    batches: usize,
}

/// Reason recorded for tests stopped by an [`Observer`].
pub const CANCELLED: &str = "cancelled";

/// Runs one benchmark through the full protocol and returns its result.
///
/// Panics inside the benchmark are caught and reported as failures, so one
/// broken test (or driver) cannot abort the whole suite.
pub fn run_benchmark(bench: &mut dyn Benchmark, cfg: &HarnessConfig, rng: &mut Rng) -> TestResult {
    run_benchmark_observed(bench, cfg, rng, &mut Silent)
}

/// [`run_benchmark`] with live progress reporting and cancellation.
pub fn run_benchmark_observed(
    bench: &mut dyn Benchmark,
    cfg: &HarnessConfig,
    rng: &mut Rng,
    obs: &mut dyn Observer,
) -> TestResult {
    let info = bench.info();
    let mut res = TestResult::new(&info);
    let outcome = catch_unwind(AssertUnwindSafe(|| measure(&mut *bench, cfg, rng, &mut *obs)));
    match outcome {
        Ok(Ok(m)) => {
            let work = bench.work_per_run();
            let median = stats::median(&m.samples);
            res.status = Status::Passed;
            res.verified = true;
            res.iterations = m.samples.len();
            res.batches = m.batches;
            res.work_per_run = work;
            res.median_secs = median;
            res.throughput = if median > 0.0 { work / median } else { 0.0 };
            res.value = info.unit.display_value(res.throughput);
            res.cv = stats::robust_cv(&m.samples);
            res.samples_secs = m.samples;
            if let Some(shift) = stats::level_shift(&res.samples_secs)
                && shift.abs() > LEVEL_SHIFT_THRESHOLD
            {
                // `shift` is the change in iteration time; report the change
                // in throughput, which is what users care about.
                let perf = 1.0 / (1.0 + shift) - 1.0;
                res.flags.push(format!(
                    "throughput changed {:+.0}% part-way through the test \
                     (thermal/power throttling or a device state change?)",
                    perf * 100.0
                ));
            }
            if res.cv > cfg.cv_threshold {
                res.flags.push(format!(
                    "noisy: ±{:.1}% variation (threshold {:.0}%)",
                    res.cv * 100.0,
                    cfg.cv_threshold * 100.0
                ));
            }
        }
        Ok(Err(Abort::Skip(r))) => res.status = Status::Skipped(r),
        Ok(Err(Abort::Cancel)) => res.status = Status::Skipped(CANCELLED.into()),
        Ok(Err(Abort::Fail(r))) => res.status = Status::Failed(r),
        Err(panic) => {
            let msg = panic
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_else(|| "unknown panic".into());
            res.status = Status::Failed(format!("panicked: {msg}"));
        }
    }
    res.notes = bench.notes();
    res
}

fn check_cancel(obs: &dyn Observer) -> Result<(), Abort> {
    if obs.cancelled() { Err(Abort::Cancel) } else { Ok(()) }
}

fn measure(
    b: &mut dyn Benchmark,
    cfg: &HarnessConfig,
    rng: &mut Rng,
    obs: &mut dyn Observer,
) -> Result<Measured, Abort> {
    obs.phase(Phase::Setup);
    b.setup(rng)?;

    // Warm-up. Verify the very first run so a broken workload fails fast.
    obs.phase(Phase::Warmup);
    let start = Instant::now();
    let mut runs = 0usize;
    let mut last;
    loop {
        check_cancel(obs)?;
        b.prepare(rng.next_u64()).map_err(Abort::Fail)?;
        let t0 = Instant::now();
        b.run().map_err(Abort::Fail)?;
        last = t0.elapsed();
        if runs == 0 {
            b.verify().map_err(|e| Abort::Fail(format!("verification failed (warm-up): {e}")))?;
        }
        runs += 1;
        if start.elapsed() >= cfg.warmup || runs >= cfg.max_warmup_runs || b.costly() {
            break;
        }
    }

    let iters = cfg.fixed_iters.unwrap_or_else(|| {
        if b.costly() {
            return cfg.min_iters.min(3);
        }
        let est = last.as_secs_f64().max(1e-6);
        ((cfg.budget.as_secs_f64() / est).ceil() as usize).clamp(cfg.min_iters, cfg.max_iters)
    });

    let mut best: Option<(f64, Vec<f64>)> = None;
    let mut batches = 0;
    loop {
        obs.phase(Phase::Timed { batch: batches + 1, iterations: iters });
        let samples = timed_batch(b, iters, rng, obs)?;
        batches += 1;
        let cv = stats::robust_cv(&samples);
        if best.as_ref().is_none_or(|(bcv, _)| cv < *bcv) {
            best = Some((cv, samples));
        }
        let best_cv = best.as_ref().map_or(0.0, |(c, _)| *c);
        if best_cv <= cfg.cv_threshold
            || batches > cfg.max_retries
            || cfg.fixed_iters.is_some()
            || b.costly()
        {
            break;
        }
    }
    let (_, samples) = best.expect("at least one batch ran");
    Ok(Measured { samples, batches })
}

fn timed_batch(
    b: &mut dyn Benchmark,
    iters: usize,
    rng: &mut Rng,
    obs: &mut dyn Observer,
) -> Result<Vec<f64>, Abort> {
    // Decide *before* running which iteration gets audited.
    let audit = rng.below(iters as u64) as usize;
    let mut samples = Vec::with_capacity(iters);
    let work = b.work_per_run();
    for i in 0..iters {
        check_cancel(obs)?;
        b.prepare(rng.next_u64()).map_err(Abort::Fail)?;
        let t0 = Instant::now();
        b.run().map_err(Abort::Fail)?;
        let secs = t0.elapsed().as_secs_f64();
        samples.push(secs);
        obs.sample(i, secs, work);
        if i == audit {
            b.verify().map_err(|e| {
                Abort::Fail(format!("verification failed (iteration {}): {e}", i + 1))
            })?;
        }
    }
    Ok(samples)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Dummy {
        runs: usize,
        fail_verify_after: Option<usize>,
    }

    impl Benchmark for Dummy {
        fn info(&self) -> BenchInfo {
            BenchInfo {
                id: "test.dummy".into(),
                name: "dummy".into(),
                group: Group::CpuSingle,
                unit: Unit::MegaOps("ops"),
            }
        }
        fn setup(&mut self, _: &mut Rng) -> Result<(), SetupError> {
            Ok(())
        }
        fn run(&mut self) -> Result<(), String> {
            self.runs += 1;
            // Busy-wait long enough for every platform's clock to see it
            // (Windows' resolution is 100 ns; a trivial loop can read 0).
            let t = Instant::now();
            while t.elapsed() < Duration::from_micros(200) {
                std::hint::spin_loop();
            }
            Ok(())
        }
        fn verify(&mut self) -> Result<(), String> {
            match self.fail_verify_after {
                Some(n) if self.runs > n => Err("wrong answer".into()),
                _ => Ok(()),
            }
        }
        fn work_per_run(&self) -> f64 {
            1000.0
        }
    }

    fn fast_cfg() -> HarnessConfig {
        HarnessConfig {
            warmup: Duration::from_millis(1),
            max_warmup_runs: 2,
            budget: Duration::from_millis(1),
            min_iters: 3,
            max_iters: 3,
            fixed_iters: None,
            cv_threshold: 10.0,
            max_retries: 0,
        }
    }

    #[test]
    fn passing_benchmark() {
        let mut d = Dummy { runs: 0, fail_verify_after: None };
        let r = run_benchmark(&mut d, &fast_cfg(), &mut Rng::new(1));
        assert_eq!(r.status, Status::Passed);
        assert_eq!(r.iterations, 3);
        assert!(r.throughput > 0.0);
    }

    struct CancelNow;
    impl Observer for CancelNow {
        fn cancelled(&self) -> bool {
            true
        }
    }

    #[test]
    fn cancellation_skips_test() {
        let mut d = Dummy { runs: 0, fail_verify_after: None };
        let r = run_benchmark_observed(&mut d, &fast_cfg(), &mut Rng::new(1), &mut CancelNow);
        assert_eq!(r.status, Status::Skipped(CANCELLED.into()));
    }

    #[test]
    fn failed_verification_fails_test() {
        // Passes warm-up verification, fails the spot check.
        let mut d = Dummy { runs: 0, fail_verify_after: Some(1) };
        let r = run_benchmark(&mut d, &fast_cfg(), &mut Rng::new(1));
        assert!(matches!(r.status, Status::Failed(_)));
    }
}
