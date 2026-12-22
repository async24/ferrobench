//! Runs the real GPU tests. Ignored by default because it needs a GPU (or a
//! software renderer) and takes a minute or two on a slow one:
//!
//! ```sh
//! cargo test --release --test gpu -- --ignored --nocapture
//! ```
//!
//! CI runs it on Mesa's software renderer, which is slower than any GPU
//! worth supporting. That is the point: a job that is too long for a slow
//! GPU makes the operating system reset it, and every GPU test then fails.

#![cfg(feature = "gpu")]

use std::sync::{Arc, Mutex};
use std::time::Duration;

use ferrobench::bench::gpu::GpuCtx;
use ferrobench::harness::{Category, Status};
use ferrobench::runner::{RunConfig, SuiteObserver, run};

/// Unsplit, the longest job takes 3.6 s on the software renderer with a fast
/// 8-core CPU, and more on CI machines. Split, jobs take about 0.2 s, but the
/// first draw also includes compiling the shader, about 0.8 s.
const LONGEST_JOB: Duration = Duration::from_secs(3);

struct Silent;
impl SuiteObserver for Silent {}

#[test]
#[ignore = "needs a GPU"]
fn gpu_tests_pass_without_long_jobs() {
    check(GpuCtx::new().expect("a GPU or software renderer"));
}

/// Old GPUs cannot read storage buffers in vertex shaders.
#[test]
#[ignore = "needs a GPU"]
fn gpu_tests_pass_without_vertex_storage() {
    check(GpuCtx::new().expect("a GPU or software renderer").without_vertex_storage());
}

/// Tests share the GPU, so only one may measure at a time.
static GPU: Mutex<()> = Mutex::new(());

fn check(ctx: GpuCtx) {
    let _turn = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = Arc::new(ctx);
    println!("adapter: {}", ctx.name());

    let mut cfg = RunConfig::new(std::env::temp_dir());
    cfg.categories = vec![Category::Gpu];
    cfg.quick = true;
    cfg.iterations = Some(1);
    cfg.gpu = Some(ctx.clone());
    let report = run(cfg, &mut Silent);

    for r in &report.results {
        println!("{:<24} {:>12.2} {:<8} {:?}", r.name, r.value, r.unit, r.status);
    }
    println!("longest wait: {:?}", ctx.longest_wait());
    assert_eq!(report.results.len(), 5);
    for r in &report.results {
        assert_eq!(r.status, Status::Passed, "{}", r.name);
    }
    assert!(
        ctx.longest_wait() < LONGEST_JOB,
        "a GPU job took {:?}; slow GPUs would be reset (see `pieces_for`)",
        ctx.longest_wait()
    );
}
