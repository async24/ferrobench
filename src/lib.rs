//! # ferrobench
//!
//! A cross-platform hardware benchmark that measures **CPU, memory, GPU and
//! storage** performance and condenses it into one repeatable,
//! tamper-resistant score.
//!
//! The crate is primarily a command-line tool (`ferrobench`), but the
//! library is public so the suite can be embedded or extended.
//!
//! ## Architecture
//!
//! * [`harness`] – the measurement protocol: warm-up, timed iterations,
//!   median and robust-CV statistics, noise retries and randomised
//!   verification.
//! * [`bench`](mod@bench) – the workloads, grouped by category.
//! * [`score`] – reference values and geometric-mean scoring.
//! * [`report`] – text and JSON output.
//! * [`rng`] – the deterministic PRNG all workloads draw their inputs from.
//! * `submit` – signed reports and leaderboard submission.
//! * [`system`] – machine and build description for reports.
//!
//! ## Example
//!
//! ```no_run
//! use ferrobench::{bench, harness, rng::Rng};
//!
//! let mut rng = Rng::new(42);
//! let cfg = harness::HarnessConfig::quick();
//! for mut b in bench::memory::suite(4) {
//!     let r = harness::run_benchmark(b.as_mut(), &cfg, &mut rng);
//!     println!("{}: {:.1} {}", r.name, r.value, r.unit);
//! }
//! ```
//!
//! See `docs/METHODOLOGY.md` and `docs/ANTI_GAMING.md` in the repository
//! for the reasoning behind each design decision.

#![warn(missing_docs)]
// Workload code is frozen once calibrated (see docs/CONTRIBUTING.md); style
// lints that would rewrite hot loops are not worth a re-calibration.
#![allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]

pub mod bench;
pub mod harness;
pub mod report;
pub mod rng;
pub mod runner;
pub mod score;
pub mod stats;
#[cfg(feature = "submit")]
pub mod submit;
pub mod system;
