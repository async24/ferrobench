//! ferrobench command-line interface. See `ferrobench --help`.

use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, ValueEnum};

use ferrobench::bench::{SuiteOptions, build_suite};
use ferrobench::harness::{BenchInfo, Category, Group, Status, TestResult};
use ferrobench::report;
use ferrobench::runner::{self, DEFAULT_STORAGE_MIB, RunConfig, RunStart, SuiteObserver};
use ferrobench::score::ScoreStatus;
use ferrobench::system;

#[derive(Clone, Copy, Debug, ValueEnum)]
enum CategoryArg {
    Cpu,
    Memory,
    Gpu,
    Storage,
}

impl From<CategoryArg> for Category {
    fn from(c: CategoryArg) -> Self {
        match c {
            CategoryArg::Cpu => Category::Cpu,
            CategoryArg::Memory => Category::Memory,
            CategoryArg::Gpu => Category::Gpu,
            CategoryArg::Storage => Category::Storage,
        }
    }
}

/// Cross-platform CPU / memory / GPU / storage benchmark producing one
/// repeatable score (1000 = reference system).
#[derive(Parser, Debug)]
#[command(name = "ferrobench", version, about, long_about = None)]
struct Cli {
    /// Categories to run. Default: all.
    #[arg(value_enum)]
    categories: Vec<CategoryArg>,

    /// Fewer iterations: about 4x faster, less precise.
    #[arg(long)]
    quick: bool,

    /// Print the report as JSON on stdout (progress still goes to stderr).
    #[arg(long)]
    json: bool,

    /// Also write the JSON report to this file.
    #[arg(long, value_name = "FILE")]
    output: Option<PathBuf>,

    /// Seed for all generated inputs (decimal or 0x-hex). Default: random.
    /// Reuse a report's seed to replay a run exactly.
    #[arg(long, value_parser = parse_seed)]
    seed: Option<u64>,

    /// Directory for the storage test file. Default: current directory.
    /// Pick a directory on the drive you want to measure.
    #[arg(long, value_name = "DIR")]
    storage_path: Option<PathBuf>,

    /// Size of the storage test file in MiB.
    #[arg(long, value_name = "MIB", default_value_t = DEFAULT_STORAGE_MIB)]
    storage_size: u64,

    /// Threads for multi-threaded tests. Default: all hardware threads.
    #[arg(long)]
    threads: Option<usize>,

    /// Use exactly this many timed iterations per test.
    #[arg(long)]
    iterations: Option<usize>,

    /// Submit the result to the public leaderboard at ferrobench.dev under
    /// this nickname (leave the name out to submit anonymously). Needs a
    /// complete run with the default settings and an official release build.
    #[cfg(feature = "submit")]
    #[arg(long, value_name = "NICKNAME", num_args = 0..=1, default_missing_value = "")]
    submit: Option<String>,

    /// List the tests that would run and exit.
    #[arg(long)]
    list: bool,

    /// Developer: print measured throughputs as a reference table for
    /// src/score.rs (see docs/CONTRIBUTING.md).
    #[arg(long, hide = true)]
    print_reference: bool,
}

fn parse_seed(s: &str) -> Result<u64, String> {
    let r = match s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        Some(hex) => u64::from_str_radix(hex, 16),
        None => s.parse(),
    };
    r.map_err(|e| format!("invalid seed '{s}': {e}"))
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Prints progress to stderr as the suite runs.
struct Console {
    current_group: Option<Group>,
}

impl Console {
    fn out(&self, f: impl FnOnce(&mut io::StderrLock) -> io::Result<()>) {
        // Progress output is best-effort: a closed stderr must not abort a run.
        let _ = f(&mut io::stderr().lock());
    }
}

impl SuiteObserver for Console {
    fn started(&mut self, s: &RunStart) {
        self.out(|e| {
            report::print_header(e, &s.build, &s.system, s.seed, s.threads)?;
            if let Some(gpu) = &s.system.gpu {
                writeln!(e, "  GPU   : {gpu}")?;
            }
            for f in &s.flags {
                writeln!(e, "  [!] {f}")?;
            }
            Ok(())
        });
    }

    fn test_started(&mut self, _index: usize, info: &BenchInfo) {
        let new_group = self.current_group != Some(info.group);
        self.current_group = Some(info.group);
        self.out(|e| {
            if new_group {
                writeln!(e, "\n{}", info.group.label())?;
            }
            write!(e, "  {:<30} running...\r", info.name)?;
            e.flush()
        });
    }

    fn test_finished(&mut self, _index: usize, r: &TestResult) {
        self.out(|e| writeln!(e, "{}", report::progress_line(r)));
    }
}

fn run(cli: Cli) -> io::Result<ExitCode> {
    // Fail before a two-minute run, not after it.
    #[cfg(feature = "submit")]
    if cli.submit.is_some() {
        if !ferrobench::submit::can_sign() {
            return Err(io::Error::other(
                "--submit needs an official release build (see the README)",
            ));
        }
        if cli.quick
            || !cli.categories.is_empty()
            || cli.iterations.is_some()
            || cli.threads.is_some()
            || cli.storage_size != DEFAULT_STORAGE_MIB
        {
            return Err(io::Error::other("--submit needs a full run with the default settings"));
        }
    }
    let categories: Vec<Category> = if cli.categories.is_empty() {
        Category::ALL.to_vec()
    } else {
        cli.categories.iter().map(|&c| c.into()).collect()
    };
    let storage_dir = match &cli.storage_path {
        Some(p) => p.clone(),
        None => std::env::current_dir()?,
    };

    if cli.list {
        let opts = SuiteOptions {
            threads: system::logical_threads(),
            storage_dir,
            storage_size: cli.storage_size << 20,
            init_gpu: false,
            #[cfg(feature = "gpu")]
            gpu: None,
        };
        for b in &build_suite(&categories, &opts).benches {
            let i = b.info();
            println!("{:<24} {:<30} {}", i.id, i.name, i.unit.label());
        }
        return Ok(ExitCode::SUCCESS);
    }

    let mut cfg = RunConfig::new(storage_dir);
    cfg.categories = categories;
    cfg.quick = cli.quick;
    cfg.iterations = cli.iterations;
    cfg.seed = cli.seed;
    cfg.threads = cli.threads;
    cfg.storage_size_mib = cli.storage_size;

    let report = runner::run(cfg, &mut Console { current_group: None });

    if cli.print_reference {
        println!("    // ferrobench {} reference, seed {}", report.build.version, report.seed);
        for r in report.results.iter().filter(|r| r.status == Status::Passed) {
            println!("    (\"{}\", {:.6e}),", r.id, r.throughput);
        }
    }

    let json = report::to_json(&report).map_err(io::Error::other)?;
    if let Some(path) = &cli.output {
        std::fs::write(path, &json)?;
        eprintln!("\nJSON report written to {}", path.display());
    }
    if cli.json {
        println!("{json}");
    } else if !cli.print_reference {
        report::print_summary(&mut io::stdout().lock(), &report)?;
    }

    #[cfg(feature = "submit")]
    if let Some(nickname) = &cli.submit {
        match ferrobench::submit::submit(&report, nickname) {
            Ok(url) => eprintln!("\nSubmitted: {url}"),
            Err(e) => {
                eprintln!("\nNot submitted: {e}");
                return Ok(ExitCode::FAILURE);
            }
        }
    }

    Ok(if report.summary.status == ScoreStatus::Invalid {
        ExitCode::from(2)
    } else {
        ExitCode::SUCCESS
    })
}
