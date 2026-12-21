//! The benchmark suite.
//!
//! | Category | Module | Tests |
//! |---|---|---|
//! | CPU | [`cpu`] | SHA-256, LZ compression, prime sieve, matrix multiply, n-body, sort, JSON parse – each single- and multi-threaded |
//! | Memory | [`memory`] | STREAM copy / scale / add / triad, pointer-chase latency |
//! | GPU | `gpu` | FMA compute throughput, VRAM bandwidth, host↔device transfer, raymarched scene, particle storm |
//! | Storage | [`storage`] | sequential write / read, 4 KiB random read / write |

use std::path::PathBuf;

use crate::harness::{BenchInfo, Benchmark, Category, Group, SetupError, Unit};
use crate::rng::Rng;

pub mod cpu;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod memory;
pub mod storage;

/// Options that shape the suite.
#[derive(Clone, Debug)]
pub struct SuiteOptions {
    /// Threads for multi-threaded tests.
    pub threads: usize,
    /// Directory for the storage test file.
    pub storage_dir: PathBuf,
    /// Storage test file size in bytes.
    pub storage_size: u64,
    /// Whether to initialise the GPU (false for `--list`).
    pub init_gpu: bool,
    /// An already-open GPU device to use instead of opening one.
    #[cfg(feature = "gpu")]
    pub gpu: Option<std::sync::Arc<gpu::GpuCtx>>,
}

/// The assembled suite plus anything learned while building it.
pub struct Suite {
    /// Benchmarks in execution order.
    pub benches: Vec<Box<dyn Benchmark>>,
    /// Name of the GPU adapter that will be tested, if any.
    pub gpu_name: Option<String>,
}

/// A placeholder for a test that cannot run on this system/build. Its setup
/// always reports [`SetupError::Unsupported`].
pub struct Unavailable {
    info: BenchInfo,
    reason: String,
}

impl Unavailable {
    /// Creates a placeholder.
    pub fn new(id: &str, name: &str, group: Group, unit: Unit, reason: impl Into<String>) -> Self {
        Self {
            info: BenchInfo { id: id.into(), name: name.into(), group, unit },
            reason: reason.into(),
        }
    }
}

impl Benchmark for Unavailable {
    fn info(&self) -> BenchInfo {
        self.info.clone()
    }
    fn setup(&mut self, _: &mut Rng) -> Result<(), SetupError> {
        Err(SetupError::Unsupported(self.reason.clone()))
    }
    fn run(&mut self) -> Result<(), String> {
        unreachable!()
    }
    fn verify(&mut self) -> Result<(), String> {
        unreachable!()
    }
    fn work_per_run(&self) -> f64 {
        0.0
    }
}

/// Builds the benchmarks for the selected categories, in execution order
/// ([`Category::EXECUTION_ORDER`]).
pub fn build_suite(categories: &[Category], opts: &SuiteOptions) -> Suite {
    let mut benches: Vec<Box<dyn Benchmark>> = Vec::new();
    let mut gpu_name = None;
    for cat in Category::EXECUTION_ORDER.iter().filter(|c| categories.contains(c)) {
        match cat {
            Category::Cpu => benches.extend(cpu::suite(opts.threads)),
            Category::Memory => benches.extend(memory::suite(opts.threads)),
            Category::Gpu => {
                #[cfg(feature = "gpu")]
                {
                    let (b, name) = gpu::suite(opts.init_gpu, opts.gpu.clone());
                    gpu_name = name;
                    benches.extend(b);
                }
                #[cfg(not(feature = "gpu"))]
                {
                    benches.extend(gpu_unavailable("built without the `gpu` feature"));
                }
            }
            Category::Storage => {
                benches.extend(storage::suite(opts.storage_dir.clone(), opts.storage_size))
            }
        }
    }
    Suite { benches, gpu_name }
}

/// Placeholders for the GPU tests (used when GPU support is missing).
pub fn gpu_unavailable(reason: &str) -> Vec<Box<dyn Benchmark>> {
    vec![
        Box::new(Unavailable::new("gpu.fma", "FMA compute", Group::Gpu, Unit::Gflops, reason)),
        Box::new(Unavailable::new(
            "gpu.bandwidth",
            "VRAM bandwidth",
            Group::Gpu,
            Unit::MegabytesPerSec,
            reason,
        )),
        Box::new(Unavailable::new(
            "gpu.transfer",
            "Host<->device transfer",
            Group::Gpu,
            Unit::MegabytesPerSec,
            reason,
        )),
        Box::new(Unavailable::new(
            "gpu.raymarch",
            "Raymarched scene",
            Group::Gpu,
            Unit::PerSec("FPS"),
            reason,
        )),
        Box::new(Unavailable::new(
            "gpu.particles",
            "Particle storm",
            Group::Gpu,
            Unit::PerSec("FPS"),
            reason,
        )),
    ]
}
