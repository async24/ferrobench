//! CPU benchmarks.
//!
//! Each workload is a [`CpuKernel`]: a self-contained unit of work with its
//! own input data. [`CpuBench`] runs one kernel instance on a single thread,
//! or one instance per hardware thread in parallel.
//!
//! In multi-threaded mode the *per-thread* work is fixed, so total work
//! scales with the thread count and the reported throughput is directly
//! comparable across machines with different core counts.
//!
//! All workloads are implemented in this crate rather than pulled from
//! dependencies, so their behaviour is pinned to the ferrobench version.
//! They deliberately use portable scalar/auto-vectorisable Rust, not
//! hand-written intrinsics, so they measure general-purpose performance.

use std::thread;

use crate::harness::{BenchInfo, Benchmark, Group, SetupError, Unit};
use crate::rng::{GOLDEN, Rng, mix64};

pub mod lz;
pub mod matmul;
pub mod nbody;
pub mod parse;
pub mod sha256;
pub mod sieve;
pub mod sort;

/// A CPU workload. One instance runs on one thread.
pub trait CpuKernel: Send + Sized {
    /// Short identifier, e.g. `sha256`.
    const ID: &'static str;
    /// Display name.
    const NAME: &'static str;
    /// Display unit.
    const UNIT: Unit;
    /// Creates the kernel and its input data.
    fn new(rng: &mut Rng) -> Self;
    /// Perturbs the input for the next iteration (untimed).
    fn prepare(&mut self, seed: u64);
    /// Runs the workload once and returns a checksum of the result.
    fn run(&mut self) -> u64;
    /// Work per run, in base units of [`Self::UNIT`].
    fn work(&self) -> f64;
    /// Verifies the most recent run, which was prepared with `seed` and
    /// returned `checksum`.
    fn verify(&mut self, seed: u64, checksum: u64) -> Result<(), String>;
}

/// Runs a [`CpuKernel`] on one thread or on all threads.
pub struct CpuBench<K: CpuKernel> {
    multi: bool,
    threads: usize,
    kernels: Vec<K>,
    seeds: Vec<u64>,
    sums: Vec<u64>,
    rng: Rng,
}

impl<K: CpuKernel> CpuBench<K> {
    /// Creates the benchmark. `threads` is ignored when `multi` is false.
    pub fn new(multi: bool, threads: usize) -> Self {
        let threads = if multi { threads.max(1) } else { 1 };
        Self {
            multi,
            threads,
            kernels: Vec::new(),
            seeds: vec![0; threads],
            sums: vec![0; threads],
            rng: Rng::new(0),
        }
    }
}

impl<K: CpuKernel> Benchmark for CpuBench<K> {
    fn info(&self) -> BenchInfo {
        BenchInfo {
            id: format!("cpu.{}.{}", if self.multi { "mt" } else { "st" }, K::ID),
            name: format!("{} ({})", K::NAME, if self.multi { "multi" } else { "single" }),
            group: if self.multi { Group::CpuMulti } else { Group::CpuSingle },
            unit: K::UNIT,
        }
    }

    fn setup(&mut self, rng: &mut Rng) -> Result<(), SetupError> {
        self.rng = rng.fork();
        let mut forks: Vec<Rng> = (0..self.threads).map(|_| rng.fork()).collect();
        self.kernels = if self.threads == 1 {
            vec![K::new(&mut forks[0])]
        } else {
            thread::scope(|s| {
                let handles: Vec<_> =
                    forks.iter_mut().map(|r| s.spawn(move || K::new(r))).collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("kernel initialisation panicked"))
                    .collect()
            })
        };
        Ok(())
    }

    fn prepare(&mut self, seed: u64) -> Result<(), String> {
        for (i, s) in self.seeds.iter_mut().enumerate() {
            *s = mix64(seed ^ (i as u64).wrapping_mul(GOLDEN));
        }
        if self.threads == 1 {
            self.kernels[0].prepare(self.seeds[0]);
        } else {
            let seeds = &self.seeds;
            thread::scope(|s| {
                for (k, &sd) in self.kernels.iter_mut().zip(seeds.iter()) {
                    s.spawn(move || k.prepare(sd));
                }
            });
        }
        Ok(())
    }

    fn run(&mut self) -> Result<(), String> {
        if self.threads == 1 {
            self.sums[0] = self.kernels[0].run();
        } else {
            thread::scope(|s| {
                for (k, out) in self.kernels.iter_mut().zip(self.sums.iter_mut()) {
                    s.spawn(move || *out = k.run());
                }
            });
        }
        Ok(())
    }

    fn verify(&mut self) -> Result<(), String> {
        // Audit one randomly chosen thread's result.
        let j = self.rng.below(self.threads as u64) as usize;
        let multi = self.multi;
        self.kernels[j]
            .verify(self.seeds[j], self.sums[j])
            .map_err(|e| if multi { format!("thread {j}: {e}") } else { e })
    }

    fn work_per_run(&self) -> f64 {
        self.kernels.first().map_or(0.0, |k| k.work()) * self.threads as f64
    }
}

/// All CPU benchmarks: every kernel single-threaded, then every kernel
/// multi-threaded.
pub fn suite(threads: usize) -> Vec<Box<dyn Benchmark>> {
    let mut v: Vec<Box<dyn Benchmark>> = Vec::new();
    for multi in [false, true] {
        v.push(Box::new(CpuBench::<sha256::Sha256Kernel>::new(multi, threads)));
        v.push(Box::new(CpuBench::<lz::LzKernel>::new(multi, threads)));
        v.push(Box::new(CpuBench::<sieve::SieveKernel>::new(multi, threads)));
        v.push(Box::new(CpuBench::<matmul::MatmulKernel>::new(multi, threads)));
        v.push(Box::new(CpuBench::<nbody::NbodyKernel>::new(multi, threads)));
        v.push(Box::new(CpuBench::<sort::SortKernel>::new(multi, threads)));
        v.push(Box::new(CpuBench::<parse::ParseKernel>::new(multi, threads)));
    }
    v
}
