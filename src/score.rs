//! Turning measurements into scores.
//!
//! ## Method
//!
//! * **Test score** = `1000 × throughput / reference_throughput`. A machine
//!   exactly as fast as the reference system scores 1000 on every test;
//!   twice as fast scores 2000.
//! * **Group score** = geometric mean of its test scores.
//! * **Category score** = geometric mean of its group scores (only the CPU
//!   category has more than one group: single- and multi-thread).
//! * **Overall score** = geometric mean of the category scores.
//!
//! The geometric mean is used at every level because it is the only mean
//! for which "machine A is x% faster than machine B" is independent of the
//! reference machine, and because it damps any single extreme result: being
//! 10× faster on one of eight tests raises the group score by only ~1.33×.
//! That is one of the anti-gaming measures (see `docs/ANTI_GAMING.md`).
//!
//! ## Reference values
//!
//! [`REFERENCE`] holds the median throughput of each test on the reference
//! system (Intel Core i7-10700, AMD Radeon RX 6600, DDR4, NVMe SSD; see
//! `docs/METHODOLOGY.md`). These numbers are tied to
//! [`WORKLOAD_VERSION`]: whenever a workload changes in a way that alters
//! its throughput, bump the version and re-calibrate with
//! `ferrobench --print-reference`.

use serde::Serialize;

use crate::harness::{Category, Group, Status, TestResult};
use crate::stats::geomean;

/// Version of the workload definitions. Scores from different workload
/// versions are **not** comparable.
pub const WORKLOAD_VERSION: u32 = 3;

/// A test whose score exceeds this multiple of the geometric mean of the
/// other tests in its group is flagged as a lopsided result.
pub const OUTLIER_RATIO: f64 = 3.0;

/// Reference throughputs (base units per second) for workload version
/// [`WORKLOAD_VERSION`].
pub const REFERENCE: &[(&str, f64)] = &[
    // Median of 3 full runs, ferrobench 0.1.0, rustc 1.100.1 (20ddd0171 2026-11-25), x86_64-unknown-linux-gnu.
    ("cpu.st.sha256", 2.8831e+08),
    ("cpu.st.lz", 2.8832e+08),
    ("cpu.st.sieve", 7.3924e+08),
    ("cpu.st.matmul", 1.1692e+10),
    ("cpu.st.nbody", 1.8243e+08),
    ("cpu.st.sort", 1.9488e+07),
    ("cpu.st.parse", 5.2093e+08),
    ("cpu.mt.sha256", 2.2205e+09),
    ("cpu.mt.lz", 2.8056e+09),
    ("cpu.mt.sieve", 7.1719e+09),
    ("cpu.mt.matmul", 8.5011e+10),
    ("cpu.mt.nbody", 1.5743e+09),
    ("cpu.mt.sort", 2.0855e+08),
    ("cpu.mt.parse", 4.8237e+09),
    ("mem.copy", 2.5935e+10),
    ("mem.scale", 1.7958e+10),
    ("mem.add", 1.9855e+10),
    ("mem.triad", 1.9800e+10),
    ("mem.latency", 1.2796e+07),
    // GPU: recalibrated for workload v2 (wgpu 30, render tests added),
    // median of 3 GPU-category runs. Render tests re-measured for v3
    // (heavier scenes, ~30 FPS on the reference GPU), median of 5 runs.
    ("gpu.fma", 8.3737e+12),
    ("gpu.bandwidth", 1.9369e+11),
    ("gpu.transfer", 4.9356e+09),
    ("gpu.raymarch", 2.8760e+01),
    ("gpu.particles", 2.9880e+01),
    ("storage.seq_read", 1.4128e+09),
    ("storage.rand_read_4k", 1.4611e+04),
    ("storage.seq_write", 1.0513e+09),
    ("storage.rand_write_4k", 2.0600e+04),
];

/// Looks up the reference throughput of a test.
pub fn reference_throughput(id: &str) -> Option<f64> {
    REFERENCE.iter().find(|(k, _)| *k == id).map(|(_, v)| *v)
}

/// Fills in [`TestResult::score`] for every result and adds outlier flags.
pub fn apply_scores(results: &mut [TestResult]) {
    for r in results.iter_mut() {
        match r.status {
            Status::Passed => match reference_throughput(&r.id) {
                Some(reference) if reference > 0.0 => {
                    r.score = Some(1000.0 * r.throughput / reference);
                }
                _ => r.flags.push("no reference value for this test; excluded from scoring".into()),
            },
            Status::Failed(_) => r.score = Some(0.0),
            Status::Skipped(_) => {}
        }
    }
    flag_outliers(results);
}

fn flag_outliers(results: &mut [TestResult]) {
    for group in Group::ALL {
        let idx: Vec<usize> = results
            .iter()
            .enumerate()
            .filter(|(_, r)| r.group == group && r.status == Status::Passed && r.score.is_some())
            .map(|(i, _)| i)
            .collect();
        if idx.len() < 3 {
            continue;
        }
        let mut flags = Vec::new();
        for &i in &idx {
            let others: Vec<f64> =
                idx.iter().filter(|&&j| j != i).filter_map(|&j| results[j].score).collect();
            let (Some(g), Some(s)) = (geomean(&others), results[i].score) else {
                continue;
            };
            if g > 0.0 && s > OUTLIER_RATIO * g {
                flags.push((
                    i,
                    format!(
                        "outlier: {:.1}x the average of the other {} tests (> {OUTLIER_RATIO}x)",
                        s / g,
                        group.label()
                    ),
                ));
            }
        }
        for (i, f) in flags {
            results[i].flags.push(f);
        }
    }
}

/// State of a category or group score.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ScoreStatus {
    /// Every test ran and passed.
    Complete,
    /// Some tests were skipped (unsupported); the score covers the rest.
    Partial,
    /// Every test was skipped.
    Skipped,
    /// At least one test failed verification or errored; no score.
    Invalid,
}

/// Score of one group.
#[derive(Clone, Debug, Serialize)]
pub struct GroupScore {
    /// The group.
    pub group: Group,
    /// Geometric mean of the group's test scores, if valid.
    pub score: Option<f64>,
    /// Status.
    pub status: ScoreStatus,
}

/// Score of one category.
#[derive(Clone, Debug, Serialize)]
pub struct CategoryScore {
    /// The category.
    pub category: Category,
    /// Geometric mean of the group scores, if valid.
    pub score: Option<f64>,
    /// Status.
    pub status: ScoreStatus,
    /// Group breakdown.
    pub groups: Vec<GroupScore>,
}

/// Final summary of a run.
#[derive(Clone, Debug, Serialize)]
pub struct Summary {
    /// Overall score, or `None` if any category is invalid or nothing ran.
    pub overall: Option<f64>,
    /// Status of the overall score. `Partial` means some categories or
    /// tests were not included, so the number is not directly comparable to
    /// a complete run.
    pub status: ScoreStatus,
    /// Per-category breakdown, for the categories that were selected.
    pub categories: Vec<CategoryScore>,
}

fn group_score(results: &[TestResult], group: Group) -> Option<GroupScore> {
    let tests: Vec<&TestResult> = results.iter().filter(|r| r.group == group).collect();
    if tests.is_empty() {
        return None;
    }
    let failed = tests.iter().any(|r| matches!(r.status, Status::Failed(_)));
    let scores: Vec<f64> =
        tests.iter().filter(|r| r.status == Status::Passed).filter_map(|r| r.score).collect();
    let (score, status) = if failed {
        (None, ScoreStatus::Invalid)
    } else if scores.is_empty() {
        (None, ScoreStatus::Skipped)
    } else if scores.len() < tests.len() {
        (geomean(&scores), ScoreStatus::Partial)
    } else {
        (geomean(&scores), ScoreStatus::Complete)
    };
    Some(GroupScore { group, score, status })
}

fn combine(statuses: impl Iterator<Item = ScoreStatus> + Clone) -> ScoreStatus {
    let all: Vec<ScoreStatus> = statuses.collect();
    if all.contains(&ScoreStatus::Invalid) {
        ScoreStatus::Invalid
    } else if all.iter().all(|s| *s == ScoreStatus::Skipped) {
        ScoreStatus::Skipped
    } else if all.iter().all(|s| *s == ScoreStatus::Complete) {
        ScoreStatus::Complete
    } else {
        ScoreStatus::Partial
    }
}

/// Computes category and overall scores for the selected categories.
pub fn summarize(results: &[TestResult], selected: &[Category]) -> Summary {
    let mut categories = Vec::new();
    for &cat in Category::ALL.iter().filter(|c| selected.contains(c)) {
        let groups: Vec<GroupScore> = Group::ALL
            .iter()
            .filter(|g| g.category() == cat)
            .filter_map(|&g| group_score(results, g))
            .collect();
        if groups.is_empty() {
            continue;
        }
        let status = combine(groups.iter().map(|g| g.status));
        let score = match status {
            ScoreStatus::Invalid | ScoreStatus::Skipped => None,
            _ => {
                let s: Vec<f64> = groups.iter().filter_map(|g| g.score).collect();
                geomean(&s)
            }
        };
        categories.push(CategoryScore { category: cat, score, status, groups });
    }

    let mut status = combine(categories.iter().map(|c| c.status));
    let all_selected = Category::ALL.iter().all(|c| selected.contains(c));
    if status == ScoreStatus::Complete && !all_selected {
        status = ScoreStatus::Partial;
    }
    let overall = match status {
        ScoreStatus::Invalid | ScoreStatus::Skipped => None,
        _ => {
            let s: Vec<f64> = categories.iter().filter_map(|c| c.score).collect();
            geomean(&s)
        }
    };
    if categories.is_empty() {
        status = ScoreStatus::Skipped;
    }
    Summary { overall, status, categories }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::{BenchInfo, Unit};

    fn result(id: &str, group: Group, score: f64) -> TestResult {
        let info = BenchInfo { id: id.into(), name: id.into(), group, unit: Unit::Iops };
        let mut r = TestResult::skipped(&info, "");
        r.status = Status::Passed;
        r.score = Some(score);
        r
    }

    #[test]
    fn outlier_is_flagged() {
        let mut rs = vec![
            result("a", Group::Memory, 1000.0),
            result("b", Group::Memory, 1000.0),
            result("c", Group::Memory, 5000.0),
        ];
        flag_outliers(&mut rs);
        assert!(rs[2].flags.iter().any(|f| f.starts_with("outlier")));
        assert!(rs[0].flags.is_empty());
    }

    #[test]
    fn failure_invalidates_category_and_overall() {
        let mut rs = vec![result("a", Group::Memory, 1000.0), result("b", Group::Memory, 1000.0)];
        rs[1].status = Status::Failed("bad".into());
        let s = summarize(&rs, &[Category::Memory]);
        assert_eq!(s.categories[0].status, ScoreStatus::Invalid);
        assert_eq!(s.overall, None);
    }

    #[test]
    fn partial_when_not_all_categories() {
        let rs = vec![result("a", Group::Memory, 1000.0)];
        let s = summarize(&rs, &[Category::Memory]);
        assert_eq!(s.status, ScoreStatus::Partial);
        assert!((s.overall.unwrap() - 1000.0).abs() < 1e-9);
    }

    #[test]
    fn cpu_combines_single_and_multi() {
        let rs = vec![result("a", Group::CpuSingle, 1000.0), result("b", Group::CpuMulti, 4000.0)];
        let s = summarize(&rs, &[Category::Cpu]);
        assert!((s.categories[0].score.unwrap() - 2000.0).abs() < 1e-9);
    }
}
