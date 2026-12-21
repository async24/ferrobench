//! System and build information embedded in every report, so that results
//! can be compared fairly and audited.

use serde::Serialize;
use sysinfo::{CpuRefreshKind, MemoryRefreshKind, RefreshKind, System};

/// Description of the machine under test.
#[derive(Clone, Debug, Serialize)]
pub struct SystemInfo {
    /// Operating system name and version.
    pub os: String,
    /// Kernel version.
    pub kernel: String,
    /// CPU architecture (`x86_64`, `aarch64`, …).
    pub arch: String,
    /// CPU model string.
    pub cpu: String,
    /// Physical core count, if the OS reports it.
    pub physical_cores: Option<usize>,
    /// Logical hardware threads available to this process.
    pub logical_threads: usize,
    /// Installed RAM in bytes.
    pub total_memory_bytes: u64,
    /// GPU adapter used for the GPU tests, if any.
    pub gpu: Option<String>,
}

/// Collects [`SystemInfo`]. Never fails: unknown fields are reported as
/// "unknown".
pub fn collect() -> SystemInfo {
    let sys = System::new_with_specifics(
        RefreshKind::nothing()
            .with_cpu(CpuRefreshKind::everything())
            .with_memory(MemoryRefreshKind::everything()),
    )
    .ok();
    let cpu = sys
        .as_ref()
        .and_then(|s| s.cpus().first().map(|c| c.brand().trim().to_string()))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".into());
    SystemInfo {
        os: System::long_os_version().unwrap_or_else(|_| std::env::consts::OS.to_string()),
        kernel: System::kernel_version().unwrap_or_else(|_| "unknown".into()),
        arch: std::env::consts::ARCH.to_string(),
        cpu,
        physical_cores: System::physical_core_count().ok(),
        logical_threads: logical_threads(),
        total_memory_bytes: sys.as_ref().map_or(0, |s| s.total_memory()),
        gpu: None,
    }
}

/// Number of hardware threads available to this process.
pub fn logical_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

/// How the running binary was built.
#[derive(Clone, Debug, Serialize)]
pub struct BuildInfo {
    /// ferrobench version.
    pub version: &'static str,
    /// Workload definition version (see [`crate::score::WORKLOAD_VERSION`]).
    pub workload_version: u32,
    /// `rustc --version` of the compiler that built this binary.
    pub rustc: &'static str,
    /// Target triple.
    pub target: &'static str,
    /// Cargo profile (`release` / `debug`).
    pub profile: &'static str,
    /// Notable SIMD features enabled at compile time.
    pub target_features: Vec<&'static str>,
    /// Whether GPU support was compiled in.
    pub gpu_support: bool,
}

/// Returns the [`BuildInfo`] of the running binary.
pub fn build_info() -> BuildInfo {
    let mut target_features = Vec::new();
    macro_rules! feat {
        ($($f:literal),*) => {$(
            if cfg!(target_feature = $f) { target_features.push($f); }
        )*};
    }
    feat!("sse2", "sse4.2", "avx", "avx2", "fma", "avx512f", "neon", "sve", "simd128");
    BuildInfo {
        version: env!("CARGO_PKG_VERSION"),
        workload_version: crate::score::WORKLOAD_VERSION,
        rustc: env!("FERROBENCH_RUSTC_VERSION"),
        target: env!("FERROBENCH_TARGET"),
        profile: env!("FERROBENCH_PROFILE"),
        target_features,
        gpu_support: cfg!(feature = "gpu"),
    }
}
