//! Quicksort of 2^20 random 32-bit keys: data-dependent branches that defeat
//! branch prediction, plus streaming memory access.
//!
//! The sort is implemented here (not `slice::sort_unstable`) so a change to
//! the standard library's algorithm cannot shift scores.
//!
//! **Verification** checks the output is ordered and is a permutation of the
//! input (sum and XOR of all keys are unchanged).

use super::CpuKernel;
use crate::harness::Unit;
use crate::rng::{Rng, mix64};

const LEN: usize = 1 << 20;
const INSERTION_THRESHOLD: usize = 24;

fn insertion_sort(v: &mut [u32]) {
    for i in 1..v.len() {
        let x = v[i];
        let mut j = i;
        while j > 0 && v[j - 1] > x {
            v[j] = v[j - 1];
            j -= 1;
        }
        v[j] = x;
    }
}

fn median3(a: u32, b: u32, c: u32) -> u32 {
    a.max(b).min(a.min(b).max(c))
}

/// Hoare-partition quicksort with median-of-three pivot. Recurses into the
/// smaller side and loops on the larger, bounding stack depth to O(log n).
pub fn quicksort(mut v: &mut [u32]) {
    loop {
        let n = v.len();
        if n <= INSERTION_THRESHOLD {
            insertion_sort(v);
            return;
        }
        let pivot = median3(v[0], v[n / 2], v[n - 1]);
        let mut i: isize = -1;
        let mut j: isize = n as isize;
        loop {
            loop {
                i += 1;
                if v[i as usize] >= pivot {
                    break;
                }
            }
            loop {
                j -= 1;
                if v[j as usize] <= pivot {
                    break;
                }
            }
            if i >= j {
                break;
            }
            v.swap(i as usize, j as usize);
        }
        let (left, right) = v.split_at_mut(j as usize + 1);
        if left.len() < right.len() {
            quicksort(left);
            v = right;
        } else {
            quicksort(right);
            v = left;
        }
    }
}

/// Sorts 2^20 fresh random keys per iteration.
pub struct SortKernel {
    data: Vec<u32>,
    sum: u64,
    xor: u32,
}

impl CpuKernel for SortKernel {
    const ID: &'static str = "sort";
    const NAME: &'static str = "Sort";
    const UNIT: Unit = Unit::MegaOps("keys");

    fn new(_rng: &mut Rng) -> Self {
        Self { data: vec![0; LEN], sum: 0, xor: 0 }
    }

    fn prepare(&mut self, seed: u64) {
        let mut r = Rng::new(seed);
        let (mut sum, mut xor) = (0u64, 0u32);
        for x in &mut self.data {
            *x = r.next_u32();
            sum = sum.wrapping_add(*x as u64);
            xor ^= *x;
        }
        self.sum = sum;
        self.xor = xor;
    }

    fn run(&mut self) -> u64 {
        quicksort(&mut self.data);
        mix64(self.data[0] as u64 ^ ((self.data[LEN / 2] as u64) << 32) ^ self.data[LEN - 1] as u64)
    }

    fn work(&self) -> f64 {
        LEN as f64
    }

    fn verify(&mut self, _seed: u64, _checksum: u64) -> Result<(), String> {
        if let Some(i) = self.data.windows(2).position(|w| w[0] > w[1]) {
            return Err(format!("output not sorted at index {i}"));
        }
        let sum = self.data.iter().fold(0u64, |a, &x| a.wrapping_add(x as u64));
        let xor = self.data.iter().fold(0u32, |a, &x| a ^ x);
        if sum != self.sum || xor != self.xor {
            return Err("output is not a permutation of the input".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sorts_various_inputs() {
        let mut r = Rng::new(3);
        let cases: Vec<Vec<u32>> = vec![
            vec![],
            vec![1],
            vec![2, 1],
            vec![5; 1000],
            (0..1000).collect(),
            (0..1000).rev().collect(),
            (0..10_000).map(|_| r.next_u32() % 7).collect(),
            (0..10_000).map(|_| r.next_u32()).collect(),
        ];
        for mut c in cases {
            let mut want = c.clone();
            want.sort();
            quicksort(&mut c);
            assert_eq!(c, want);
        }
    }
}
