//! Running a whole suite: the logic shared by the CLI and the GUI.
//!
//! [`run`] builds the suite for the selected categories, drives every test
//! through the harness, checks timer integrity, scores the results and
//! returns a complete [`Report`]. Progress is reported to a
//! [`SuiteObserver`], which is also how a run is cancelled.

use std::path::PathBuf;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::bench::{SuiteOptions, build_suite};
use crate::harness::{
    BenchInfo, Category, HarnessConfig, Observer, Phase, Status, TestResult, run_benchmark_observed,
};
use crate::report::{Report, Settings};
use crate::rng::{Rng, entropy_seed};
use crate::score;
use crate::system::{self, BuildInfo, SystemInfo};

/// Default storage test file size in MiB.
pub const DEFAULT_STORAGE_MIB: u64 = 512;

/// What to run and how.
#[derive(Clone)]
pub struct RunConfig {
    /// Categories to run (any order; duplicates ignored).
    pub categories: Vec<Category>,
    /// Quick mode.
    pub quick: bool,
    /// Fixed timed-iteration count, if any.
    pub iterations: Option<usize>,
    /// Seed; `None` draws one from OS entropy.
    pub seed: Option<u64>,
    /// Thread override for multi-threaded tests.
    pub threads: Option<usize>,
    /// Directory for the storage test file.
    pub storage_dir: PathBuf,
    /// Storage test file size in MiB.
    pub storage_size_mib: u64,
    /// An already-open GPU device to use (the GUI shares its own). `None`
    /// opens one.
    #[cfg(feature = "gpu")]
    pub gpu: Option<std::sync::Arc<crate::bench::gpu::GpuCtx>>,
}

impl RunConfig {
    /// Default settings: every category, standard precision, random seed,
    /// storage test in `storage_dir`.
    pub fn new(storage_dir: PathBuf) -> Self {
        Self {
            categories: Category::ALL.to_vec(),
            quick: false,
            iterations: None,
            seed: None,
            threads: None,
            storage_dir,
            storage_size_mib: DEFAULT_STORAGE_MIB,
            #[cfg(feature = "gpu")]
            gpu: None,
        }
    }
}

/// Everything known when a run starts, before the first test.
#[derive(Clone, Debug)]
pub struct RunStart {
    /// Build description.
    pub build: BuildInfo,
    /// System description (including the GPU adapter, if any).
    pub system: SystemInfo,
    /// Seed of this run.
    pub seed: u64,
    /// Threads used by multi-threaded tests.
    pub threads: usize,
    /// Run-level warnings known up front (non-standard settings, …).
    pub flags: Vec<String>,
    /// Every test that will run, in order.
    pub tests: Vec<BenchInfo>,
}

/// Receives progress from [`run`]. Every method has a no-op default.
pub trait SuiteObserver {
    /// The suite is built and about to start.
    fn started(&mut self, start: &RunStart) {
        let _ = start;
    }
    /// Test number `index` (into [`RunStart::tests`]) is starting.
    fn test_started(&mut self, index: usize, info: &BenchInfo) {
        let _ = (index, info);
    }
    /// The current test changed phase.
    fn phase(&mut self, phase: Phase) {
        let _ = phase;
    }
    /// The current test finished a timed iteration.
    fn sample(&mut self, index: usize, secs: f64, work: f64) {
        let _ = (index, secs, work);
    }
    /// Test number `index` finished. `result.score` is already filled in
    /// (outlier flags are added only in the final report).
    fn test_finished(&mut self, index: usize, result: &TestResult) {
        let _ = (index, result);
    }
    /// Polled frequently; return `true` to stop the run. Remaining tests
    /// are reported as skipped ("cancelled").
    fn cancelled(&self) -> bool {
        false
    }
}

struct Forward<'a>(&'a mut dyn SuiteObserver);

impl Observer for Forward<'_> {
    fn phase(&mut self, phase: Phase) {
        self.0.phase(phase);
    }
    fn sample(&mut self, index: usize, secs: f64, work: f64) {
        self.0.sample(index, secs, work);
    }
    fn cancelled(&self) -> bool {
        self.0.cancelled()
    }
}

/// Runs the suite described by `cfg` and returns the full report.
pub fn run(cfg: RunConfig, obs: &mut dyn SuiteObserver) -> Report {
    let mut categories = cfg.categories.clone();
    categories.sort();
    categories.dedup();
    let threads = cfg.threads.unwrap_or_else(system::logical_threads).max(1);
    let opts = SuiteOptions {
        threads,
        storage_dir: cfg.storage_dir.clone(),
        storage_size: cfg.storage_size_mib.saturating_mul(1 << 20),
        init_gpu: true,
        #[cfg(feature = "gpu")]
        gpu: cfg.gpu.clone(),
    };

    let mut hcfg = if cfg.quick { HarnessConfig::quick() } else { HarnessConfig::standard() };
    hcfg.fixed_iters = cfg.iterations.map(|n| n.max(1));

    let seed = cfg.seed.unwrap_or_else(entropy_seed);
    let mut rng = Rng::new(seed);
    let build = system::build_info();
    let mut sys = system::collect();

    let mut flags = Vec::new();
    if cfg!(debug_assertions) {
        flags.push(
            "DEBUG BUILD: scores are meaningless; build with `cargo build --release`".to_string(),
        );
    }
    if cfg.quick {
        flags.push("quick mode: fewer iterations, lower precision".into());
    }
    if cfg.threads.is_some_and(|t| t != system::logical_threads()) {
        flags.push(format!("multi-thread tests limited to {threads} threads (non-standard)"));
    }
    if cfg.storage_size_mib != DEFAULT_STORAGE_MIB {
        flags.push(format!("non-standard storage file size ({} MiB)", cfg.storage_size_mib));
    }

    let started_unix = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let mono_start = Instant::now();
    let wall_start = SystemTime::now();

    let suite = build_suite(&categories, &opts);
    sys.gpu = suite.gpu_name.clone();
    let tests: Vec<BenchInfo> = suite.benches.iter().map(|b| b.info()).collect();
    obs.started(&RunStart {
        build: build.clone(),
        system: sys.clone(),
        seed,
        threads,
        flags: flags.clone(),
        tests: tests.clone(),
    });

    let mut results = Vec::new();
    for (i, mut bench) in suite.benches.into_iter().enumerate() {
        let info = &tests[i];
        if obs.cancelled() {
            results.push(TestResult::skipped(info, crate::harness::CANCELLED));
            continue;
        }
        obs.test_started(i, info);
        let mut r = run_benchmark_observed(bench.as_mut(), &hcfg, &mut rng, &mut Forward(obs));
        drop(bench); // free large buffers before the next test
        if r.status == Status::Passed
            && let Some(reference) = score::reference_throughput(&r.id)
        {
            r.score = Some(1000.0 * r.throughput / reference);
        }
        obs.test_finished(i, &r);
        results.push(r);
    }
    if obs.cancelled() {
        flags.push("run cancelled before completion".into());
    }

    // Timer integrity: the monotonic clock and the wall clock should agree.
    let mono = mono_start.elapsed().as_secs_f64();
    match wall_start.elapsed() {
        Ok(wall) => {
            let wall = wall.as_secs_f64();
            if (mono - wall).abs() > (0.02 * mono).max(0.5) {
                flags.push(format!(
                    "timer discrepancy: monotonic clock {mono:.1}s vs wall clock {wall:.1}s \
                     (clock adjustment or unreliable timer)"
                ));
            }
        }
        Err(_) => flags.push("wall clock went backwards during the run".into()),
    }

    for r in &mut results {
        r.score = None;
    }
    score::apply_scores(&mut results);
    let summary = score::summarize(&results, &categories);

    Report {
        seed: format!("{seed:016x}"),
        timestamp_unix: started_unix,
        elapsed_secs: mono,
        build,
        system: sys,
        settings: Settings {
            quick: cfg.quick,
            threads,
            storage_size_bytes: opts.storage_size,
            storage_path: cfg.storage_dir.display().to_string(),
            harness: hcfg,
        },
        results,
        summary,
        flags,
    }
}
