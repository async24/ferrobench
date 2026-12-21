//! Small, dependency-free statistics helpers.
//!
//! ferrobench summarises each test with the **median** of its timed samples
//! and measures noise with a **robust coefficient of variation** based on
//! the median absolute deviation (MAD). Both are insensitive to the odd
//! sample disturbed by a background process, which is exactly the property
//! we want for repeatable scores.

/// Median of `xs`. Returns `NaN` for an empty slice.
pub fn median(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return f64::NAN;
    }
    let mut v = xs.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
}

/// Median absolute deviation from the median.
pub fn mad(xs: &[f64]) -> f64 {
    let m = median(xs);
    let dev: Vec<f64> = xs.iter().map(|x| (x - m).abs()).collect();
    median(&dev)
}

/// Robust coefficient of variation: `1.4826 * MAD / median`.
///
/// The factor 1.4826 makes MAD a consistent estimator of the standard
/// deviation for normally distributed data, so the result reads like an
/// ordinary CV ("±x %") while ignoring outliers.
pub fn robust_cv(xs: &[f64]) -> f64 {
    if xs.len() < 2 {
        return 0.0;
    }
    let m = median(xs);
    if m <= 0.0 {
        return 0.0;
    }
    1.4826 * mad(xs) / m
}

/// Detects a step change in a time series: returns
/// `median(second half) / median(first half) - 1`, or `None` with fewer
/// than 6 samples. For iteration *times*, a positive value means the
/// hardware got slower part-way through (typically throttling).
pub fn level_shift(xs: &[f64]) -> Option<f64> {
    if xs.len() < 6 {
        return None;
    }
    let half = xs.len() / 2;
    let a = median(&xs[..half]);
    let b = median(&xs[xs.len() - half..]);
    if a <= 0.0 { None } else { Some(b / a - 1.0) }
}

/// Arithmetic mean. Returns `NaN` for an empty slice.
pub fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len() as f64
}

/// Geometric mean of positive values.
///
/// Returns `None` for an empty slice and `Some(0.0)` if any value is
/// non-positive (a failed test scores zero).
pub fn geomean(xs: &[f64]) -> Option<f64> {
    if xs.is_empty() {
        return None;
    }
    if xs.iter().any(|&x| x <= 0.0 || x.is_nan()) {
        return Some(0.0);
    }
    Some((xs.iter().map(|x| x.ln()).sum::<f64>() / xs.len() as f64).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_odd_even() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0, 2.0, 3.0]), 2.5);
    }

    #[test]
    fn robust_cv_ignores_single_outlier() {
        let xs = [1.0, 1.01, 0.99, 1.0, 10.0];
        assert!(robust_cv(&xs) < 0.02);
    }

    #[test]
    fn level_shift_detects_step() {
        let step = [1.0, 1.0, 1.01, 0.99, 1.8, 1.8, 1.79, 1.81];
        assert!(level_shift(&step).unwrap() > 0.7);
        let flat = [1.0, 1.01, 0.99, 1.0, 1.0, 1.02];
        assert!(level_shift(&flat).unwrap().abs() < 0.05);
        assert_eq!(level_shift(&[1.0, 2.0]), None);
    }

    #[test]
    fn geomean_basics() {
        assert!((geomean(&[1.0, 4.0]).unwrap() - 2.0).abs() < 1e-12);
        assert_eq!(geomean(&[]), None);
        assert_eq!(geomean(&[2.0, 0.0]), Some(0.0));
    }

    #[test]
    fn geomean_damps_single_outlier() {
        // One test 10x faster among 8 lifts the mean only ~1.33x.
        let mut xs = vec![1.0; 8];
        xs[0] = 10.0;
        let g = geomean(&xs).unwrap();
        assert!((g - 10f64.powf(1.0 / 8.0)).abs() < 1e-12);
        assert!(g < 1.34);
    }
}
