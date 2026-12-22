//! Report assembly and output (human-readable text and JSON).
//!
//! Output is plain ASCII so it renders identically in every terminal,
//! including legacy Windows consoles.

use std::io::{self, Write};

use serde::Serialize;

use crate::harness::{Group, HarnessConfig, Status, TestResult};
use crate::score::{ScoreStatus, Summary};
use crate::system::{BuildInfo, SystemInfo};

/// Settings a run was performed with.
#[derive(Clone, Debug, Serialize)]
pub struct Settings {
    /// `true` for `--quick`.
    pub quick: bool,
    /// Threads used by multi-threaded tests.
    pub threads: usize,
    /// Storage test file size in bytes.
    pub storage_size_bytes: u64,
    /// Directory the storage test file was created in.
    pub storage_path: String,
    /// Harness parameters.
    pub harness: HarnessConfig,
}

/// A complete benchmark report. This is the JSON schema of `--json`.
#[derive(Clone, Debug, Serialize)]
pub struct Report {
    /// Seed of the run, as hex. Replay with `--seed`.
    pub seed: String,
    /// Unix timestamp (seconds) of the start of the run.
    pub timestamp_unix: u64,
    /// Wall-clock duration of the run in seconds.
    pub elapsed_secs: f64,
    /// How the binary was built.
    pub build: BuildInfo,
    /// The machine under test.
    pub system: SystemInfo,
    /// Run settings.
    pub settings: Settings,
    /// Per-test results.
    pub results: Vec<TestResult>,
    /// Scores.
    pub summary: Summary,
    /// Run-level warnings (non-standard settings, timer discrepancies, …).
    pub flags: Vec<String>,
}

/// Serialises a report as pretty-printed JSON, signed if this is an
/// official release build (see the `submit` module).
pub fn to_json(report: &Report) -> Result<String, String> {
    #[cfg(feature = "submit")]
    return crate::submit::to_json(report);
    #[cfg(not(feature = "submit"))]
    serde_json::to_string_pretty(report).map_err(|e| e.to_string())
}

/// Formats a number with a sensible number of significant digits.
pub fn fmt_value(v: f64) -> String {
    if !v.is_finite() {
        "-".into()
    } else if v >= 1000.0 {
        format!("{v:.0}")
    } else if v >= 100.0 {
        format!("{v:.1}")
    } else if v >= 10.0 {
        format!("{v:.2}")
    } else {
        format!("{v:.3}")
    }
}

fn fmt_score(s: Option<f64>) -> String {
    s.map_or_else(|| "-".into(), |s| format!("{s:.0}"))
}

/// One-line summary of a test, printed as the suite progresses.
pub fn progress_line(r: &TestResult) -> String {
    let body = match &r.status {
        Status::Passed => format!(
            "{:>10} {:<10} +/-{:>4.1}%  {:>4}  {:>6}",
            fmt_value(r.value),
            r.unit,
            r.cv * 100.0,
            "ok",
            fmt_score(r.score),
        ),
        Status::Failed(why) => format!("FAILED: {why}"),
        Status::Skipped(why) => format!("skipped: {why}"),
    };
    let mut line = format!("  {:<30} {body}", r.name);
    for f in &r.flags {
        line.push_str(&format!("\n  {:<30} [!] {f}", ""));
    }
    for n in &r.notes {
        line.push_str(&format!("\n  {:<30} note: {n}", ""));
    }
    line
}

fn status_suffix(s: ScoreStatus) -> &'static str {
    match s {
        ScoreStatus::Complete => "",
        ScoreStatus::Partial => "  (partial)",
        ScoreStatus::Skipped => "  (skipped)",
        ScoreStatus::Invalid => "  (INVALID - a test failed verification)",
    }
}

/// Prints the run header (build + system + seed).
pub fn print_header(
    out: &mut dyn Write,
    build: &BuildInfo,
    sys: &SystemInfo,
    seed: u64,
    threads: usize,
) -> io::Result<()> {
    writeln!(
        out,
        "ferrobench {} (workload v{})  seed 0x{seed:016x}",
        build.version, build.workload_version
    )?;
    writeln!(out, "  Build : {} | {} | {}", build.rustc, build.target, build.profile)?;
    writeln!(out, "  OS    : {} (kernel {}, {})", sys.os, sys.kernel, sys.arch)?;
    let cores = sys.physical_cores.map_or_else(|| "?".to_string(), |c| c.to_string());
    writeln!(
        out,
        "  CPU   : {} ({cores} cores / {} threads; MT tests use {threads})",
        sys.cpu, sys.logical_threads
    )?;
    writeln!(out, "  RAM   : {:.1} GiB", sys.total_memory_bytes as f64 / (1u64 << 30) as f64)?;
    Ok(())
}

/// Prints the final score summary.
pub fn print_summary(out: &mut dyn Write, report: &Report) -> io::Result<()> {
    let s = &report.summary;
    writeln!(out)?;
    writeln!(out, "==================== RESULTS ====================")?;
    for c in &s.categories {
        writeln!(
            out,
            "  {:<10} {:>8}{}",
            c.category.label(),
            fmt_score(c.score),
            status_suffix(c.status)
        )?;
        if c.groups.len() > 1 {
            for g in &c.groups {
                let label = match g.group {
                    Group::CpuSingle => "single-thread",
                    Group::CpuMulti => "multi-thread",
                    other => other.label(),
                };
                writeln!(
                    out,
                    "    {:<14} {:>6}{}",
                    label,
                    fmt_score(g.score),
                    status_suffix(g.status)
                )?;
            }
        }
    }
    writeln!(out, "  -----------------------------------------------")?;
    writeln!(out, "  {:<10} {:>8}{}", "OVERALL", fmt_score(s.overall), status_suffix(s.status))?;
    writeln!(out, "=================================================")?;
    writeln!(
        out,
        "  1000 = reference system. Seed 0x{} | {:.0}s",
        report.seed, report.elapsed_secs
    )?;

    let test_flags: Vec<String> = report
        .results
        .iter()
        .flat_map(|r| r.flags.iter().map(move |f| format!("{}: {f}", r.name)))
        .collect();
    if !report.flags.is_empty() || !test_flags.is_empty() {
        writeln!(out)?;
        writeln!(out, "Flags:")?;
        for f in report.flags.iter().chain(test_flags.iter()) {
            writeln!(out, "  [!] {f}")?;
        }
    }
    Ok(())
}
