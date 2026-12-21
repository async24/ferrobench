//! Segmented sieve of Eratosthenes: integer division, strided stores and
//! L1-resident working sets.
//!
//! Counts the primes in a 2^26-wide window starting at a random position
//! just above 2^32, so the answer differs every iteration and cannot be looked
//! up. **Verification** recounts with a separate, non-segmented sieve.

use super::CpuKernel;
use crate::harness::Unit;
use crate::rng::{Rng, mix64};

const RANGE: u64 = 1 << 26;
/// Odd numbers per segment (segment spans 2 × SEG integers).
const SEG: usize = 1 << 15;
const BASE_MIN: u64 = 1 << 32;
/// Windows start anywhere in [2^32, 2^32 + 2^26): 2^25 possible windows,
/// while the sieving cost (which grows with sqrt(base)) varies by < 0.5 %.
const BASE_SPAN: u64 = 1 << 26;

fn small_primes(limit: usize) -> Vec<u32> {
    let mut is = vec![true; limit + 1];
    is[0] = false;
    if limit >= 1 {
        is[1] = false;
    }
    let mut i = 2;
    while i * i <= limit {
        if is[i] {
            let mut j = i * i;
            while j <= limit {
                is[j] = false;
                j += i;
            }
        }
        i += 1;
    }
    (0..=limit).filter(|&i| is[i]).map(|i| i as u32).collect()
}

/// Counts primes in the odd numbers of `(base, base + range)`, `base` even
/// and > the largest small prime.
fn count_segmented(primes: &[u32], seg: &mut [u8], base: u64, range: u64) -> u64 {
    let mut count = 0u64;
    let end = base + range;
    let mut lo = base;
    while lo < end {
        let hi = (lo + 2 * SEG as u64).min(end);
        let n_odd = ((hi - lo) / 2) as usize;
        let seg = &mut seg[..n_odd];
        seg.fill(1);
        for &p in &primes[1..] {
            let p = p as u64;
            if p * p >= hi {
                break;
            }
            let first = lo + 1;
            let mut start = first.div_ceil(p) * p;
            if start < p * p {
                start = p * p;
            }
            if start.is_multiple_of(2) {
                start += p;
            }
            let mut k = ((start - first) / 2) as usize;
            while k < n_odd {
                seg[k] = 0;
                k += p as usize;
            }
        }
        count += seg.iter().map(|&b| b as u64).sum::<u64>();
        lo = hi;
    }
    count
}

/// Reference count: one flat bitmap over the whole window.
fn count_reference(primes: &[u32], base: u64, range: u64) -> u64 {
    let n_odd = (range / 2) as usize;
    let mut composite = vec![false; n_odd];
    let first = base + 1;
    let end = base + range;
    for &p in primes.iter().skip(1) {
        let p = p as u64;
        if p * p >= end {
            break;
        }
        let mut m = first.div_ceil(p).max(p) * p;
        while m < end {
            if m % 2 == 1 {
                composite[((m - first) / 2) as usize] = true;
            }
            m += p;
        }
    }
    composite.iter().filter(|&&c| !c).count() as u64
}

/// Counts primes in a random 2^26-wide window.
pub struct SieveKernel {
    primes: Vec<u32>,
    seg: Vec<u8>,
    base: u64,
}

impl CpuKernel for SieveKernel {
    const ID: &'static str = "sieve";
    const NAME: &'static str = "Prime sieve";
    const UNIT: Unit = Unit::MegaOps("num");

    fn new(_rng: &mut Rng) -> Self {
        let max = BASE_MIN + BASE_SPAN + RANGE;
        let limit = (max as f64).sqrt() as usize + 2;
        Self { primes: small_primes(limit), seg: vec![0; SEG], base: BASE_MIN }
    }

    fn prepare(&mut self, seed: u64) {
        self.base = (BASE_MIN + mix64(seed) % BASE_SPAN) & !1;
    }

    fn run(&mut self) -> u64 {
        count_segmented(&self.primes, &mut self.seg, self.base, RANGE)
    }

    fn work(&self) -> f64 {
        RANGE as f64
    }

    fn verify(&mut self, _seed: u64, checksum: u64) -> Result<(), String> {
        let reference = count_reference(&self.primes, self.base, RANGE);
        if reference != checksum {
            return Err(format!(
                "prime count {checksum} != reference {reference} for window at {}",
                self.base
            ));
        }
        // Sanity: prime number theorem says ~RANGE/ln(x).
        let expect = RANGE as f64 / (self.base as f64).ln();
        if ((checksum as f64) - expect).abs() / expect > 0.05 {
            return Err(format!("prime count {checksum} implausible (expected ~{expect:.0})"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn is_prime(n: u64) -> bool {
        if n < 2 {
            return false;
        }
        let mut d = 2;
        while d * d <= n {
            if n.is_multiple_of(d) {
                return false;
            }
            d += 1;
        }
        true
    }

    #[test]
    fn small_window_matches_trial_division() {
        let primes = small_primes(100_000);
        let base = 1_000_000_000u64;
        let range = 200_000u64;
        let mut seg = vec![0; SEG];
        let got = count_segmented(&primes, &mut seg, base, range);
        let want = (base + 1..base + range).filter(|&n| is_prime(n)).count() as u64;
        assert_eq!(got, want);
        assert_eq!(count_reference(&primes, base, range), want);
    }
}
