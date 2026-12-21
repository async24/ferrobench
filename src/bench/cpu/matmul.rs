//! Blocked double-precision matrix multiplication: dense floating-point
//! throughput with cache blocking, auto-vectorised by the compiler.
//!
//! Computes `C += A·B` `REPS` times on 192×192 matrices. **Verification**
//! recomputes randomly sampled elements of `C` with a naive dot product.

use super::CpuKernel;
use crate::harness::Unit;
use crate::rng::{Rng, mix64};

const N: usize = 192;
const BS: usize = 64;
const REPS: usize = 48;

fn gemm_acc(a: &[f64], b: &[f64], c: &mut [f64]) {
    for ii in (0..N).step_by(BS) {
        for kk in (0..N).step_by(BS) {
            for jj in (0..N).step_by(BS) {
                for i in ii..ii + BS {
                    let crow = &mut c[i * N + jj..i * N + jj + BS];
                    for k in kk..kk + BS {
                        let aik = a[i * N + k];
                        let brow = &b[k * N + jj..k * N + jj + BS];
                        for (cv, bv) in crow.iter_mut().zip(brow) {
                            *cv += aik * bv;
                        }
                    }
                }
            }
        }
    }
}

/// `C += A·B`, repeated.
pub struct MatmulKernel {
    a: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
}

impl MatmulKernel {
    fn checksum(&self) -> u64 {
        let s: f64 = self.c.iter().sum();
        s.to_bits() ^ self.c[N * N / 2 + 7].to_bits().rotate_left(17)
    }
}

impl CpuKernel for MatmulKernel {
    const ID: &'static str = "matmul";
    const NAME: &'static str = "Matrix multiply";
    const UNIT: Unit = Unit::Gflops;

    fn new(rng: &mut Rng) -> Self {
        let mut m = || (0..N * N).map(|_| rng.range_f64(-1.0, 1.0)).collect::<Vec<f64>>();
        let a = m();
        let b = m();
        Self { a, b, c: vec![0.0; N * N] }
    }

    fn prepare(&mut self, seed: u64) {
        let h = mix64(seed);
        let idx = (h % (N * N) as u64) as usize;
        self.a[idx] = ((h >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0;
        self.c.fill(0.0);
    }

    fn run(&mut self) -> u64 {
        for _ in 0..REPS {
            gemm_acc(&self.a, &self.b, &mut self.c);
        }
        self.checksum()
    }

    fn work(&self) -> f64 {
        (2 * N * N * N * REPS) as f64
    }

    fn verify(&mut self, seed: u64, checksum: u64) -> Result<(), String> {
        if checksum != self.checksum() {
            return Err("checksum does not match result matrix".into());
        }
        let mut r = Rng::new(seed ^ 0x5eed);
        for _ in 0..64 {
            let i = r.below(N as u64) as usize;
            let j = r.below(N as u64) as usize;
            let dot: f64 = (0..N).map(|k| self.a[i * N + k] * self.b[k * N + j]).sum();
            let want = dot * REPS as f64;
            let got = self.c[i * N + j];
            let tol = 1e-9 * (want.abs() + 1.0);
            if (got - want).abs() > tol {
                return Err(format!("C[{i}][{j}] = {got}, expected {want}"));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verifies_own_output() {
        let mut k = MatmulKernel::new(&mut Rng::new(1));
        k.prepare(9);
        let c = k.run();
        k.verify(9, c).unwrap();
    }

    #[test]
    fn detects_tampering() {
        let mut k = MatmulKernel::new(&mut Rng::new(1));
        k.prepare(9);
        let _ = k.run();
        k.c.iter_mut().for_each(|x| *x *= 0.5);
        let c = k.checksum();
        assert!(k.verify(9, c).is_err());
    }
}
