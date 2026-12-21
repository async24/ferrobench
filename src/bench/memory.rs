//! Memory benchmarks.
//!
//! * **STREAM** (Copy, Scale, Add, Triad), after John McCalpin's STREAM
//!   benchmark: sustained bandwidth on three 128 MiB `f64` arrays (384 MiB
//!   total), far larger than any current CPU cache, using every hardware
//!   thread (one core cannot saturate a modern memory controller).
//!   Arrays are filled with random values so compressed-memory schemes gain
//!   nothing, and Scale/Triad use a new scalar every iteration.
//! * **Latency**: a dependent pointer chase through a single random cycle
//!   over 256 MiB, one 64-byte cache line per node, so every load misses
//!   cache and the prefetcher cannot predict the next address. The cycle is
//!   generated from the run's seed and re-randomised after every audit;
//!   each iteration also starts from a new random node. After exactly `NODES` hops the chase must be
//!   back at its starting node, which is the verification.
//!
//! Bytes are counted the STREAM way: Copy/Scale move 16 B per element,
//! Add/Triad 24 B (write-allocate traffic is not counted).

use std::thread;

use crate::harness::{BenchInfo, Benchmark, Group, SetupError, Unit};
use crate::rng::{Rng, mix64};

const STREAM_LEN: usize = 16 << 20; // elements per array (128 MiB of f64)
const STREAM_REPS: usize = 6;

/// Which STREAM kernel to run.
#[derive(Clone, Copy, Debug)]
pub enum StreamKind {
    /// `c = a`
    Copy,
    /// `b = s * c`
    Scale,
    /// `c = a + b`
    Add,
    /// `a = b + s * c`
    Triad,
}

impl StreamKind {
    fn id(self) -> &'static str {
        match self {
            StreamKind::Copy => "copy",
            StreamKind::Scale => "scale",
            StreamKind::Add => "add",
            StreamKind::Triad => "triad",
        }
    }
    fn bytes_per_elem(self) -> usize {
        match self {
            StreamKind::Copy | StreamKind::Scale => 16,
            StreamKind::Add | StreamKind::Triad => 24,
        }
    }
}

/// One STREAM kernel over three large arrays.
pub struct StreamBench {
    kind: StreamKind,
    threads: usize,
    a: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
    scalar: f64,
    rng: Rng,
}

impl StreamBench {
    /// Creates the benchmark (arrays are allocated in `setup`).
    pub fn new(kind: StreamKind, threads: usize) -> Self {
        Self {
            kind,
            threads: threads.max(1),
            a: Vec::new(),
            b: Vec::new(),
            c: Vec::new(),
            scalar: 1.0,
            rng: Rng::new(0),
        }
    }

    fn chunk(&self) -> usize {
        STREAM_LEN.div_ceil(self.threads)
    }
}

fn fill_random(v: &mut [f64], seed: u64) {
    let mut r = Rng::new(seed);
    for x in v {
        *x = r.range_f64(1.0, 2.0);
    }
}

impl Benchmark for StreamBench {
    fn info(&self) -> BenchInfo {
        let name = match self.kind {
            StreamKind::Copy => "STREAM Copy",
            StreamKind::Scale => "STREAM Scale",
            StreamKind::Add => "STREAM Add",
            StreamKind::Triad => "STREAM Triad",
        };
        BenchInfo {
            id: format!("mem.{}", self.kind.id()),
            name: name.into(),
            group: Group::Memory,
            unit: Unit::MegabytesPerSec,
        }
    }

    fn setup(&mut self, rng: &mut Rng) -> Result<(), SetupError> {
        self.rng = rng.fork();
        let seed = rng.next_u64();
        // vec![0.0; n] maps zeroed pages lazily; filling them from the thread
        // that will later process each chunk places pages on the right NUMA
        // node ("first touch").
        self.a = vec![0.0; STREAM_LEN];
        self.b = vec![0.0; STREAM_LEN];
        self.c = vec![0.0; STREAM_LEN];
        let chunk = self.chunk();
        thread::scope(|s| {
            for (t, ((a, b), c)) in self
                .a
                .chunks_mut(chunk)
                .zip(self.b.chunks_mut(chunk))
                .zip(self.c.chunks_mut(chunk))
                .enumerate()
            {
                s.spawn(move || {
                    let base = mix64(seed ^ t as u64);
                    fill_random(a, base);
                    fill_random(b, base ^ 1);
                    fill_random(c, base ^ 2);
                });
            }
        });
        Ok(())
    }

    fn prepare(&mut self, seed: u64) -> Result<(), String> {
        self.scalar = 1.0 + (mix64(seed) >> 11) as f64 / (1u64 << 53) as f64;
        Ok(())
    }

    fn run(&mut self) -> Result<(), String> {
        let chunk = self.chunk();
        let s = self.scalar;
        let kind = self.kind;
        thread::scope(|sc| {
            for ((a, b), c) in
                self.a.chunks_mut(chunk).zip(self.b.chunks_mut(chunk)).zip(self.c.chunks_mut(chunk))
            {
                sc.spawn(move || {
                    for _ in 0..STREAM_REPS {
                        match kind {
                            StreamKind::Copy => c.copy_from_slice(a),
                            StreamKind::Scale => {
                                for (bi, ci) in b.iter_mut().zip(c.iter()) {
                                    *bi = s * ci;
                                }
                            }
                            StreamKind::Add => {
                                for ((ci, ai), bi) in c.iter_mut().zip(a.iter()).zip(b.iter()) {
                                    *ci = ai + bi;
                                }
                            }
                            StreamKind::Triad => {
                                for ((ai, bi), ci) in a.iter_mut().zip(b.iter()).zip(c.iter()) {
                                    *ai = bi + s * ci;
                                }
                            }
                        }
                        std::hint::black_box(&mut *a);
                        std::hint::black_box(&mut *b);
                        std::hint::black_box(&mut *c);
                    }
                });
            }
        });
        Ok(())
    }

    fn verify(&mut self) -> Result<(), String> {
        let s = self.scalar;
        for _ in 0..4096 {
            let i = self.rng.below(STREAM_LEN as u64) as usize;
            let (got, want) = match self.kind {
                StreamKind::Copy => (self.c[i], self.a[i]),
                StreamKind::Scale => (self.b[i], s * self.c[i]),
                StreamKind::Add => (self.c[i], self.a[i] + self.b[i]),
                StreamKind::Triad => (self.a[i], self.b[i] + s * self.c[i]),
            };
            if got.to_bits() != want.to_bits() {
                return Err(format!("element {i}: got {got}, expected {want}"));
            }
        }
        Ok(())
    }

    fn work_per_run(&self) -> f64 {
        (STREAM_LEN * self.kind.bytes_per_elem() * STREAM_REPS) as f64
    }
}

/// Nodes in the pointer-chase cycle (256 MiB at 64 B per node).
const NODES: usize = 1 << 22;
/// `u32` slots per node: one 64-byte cache line.
const STRIDE: usize = 16;

/// Dependent random pointer chase measuring load-to-use latency.
pub struct LatencyBench {
    next: Vec<u32>,
    start: u32,
    end: u32,
    order: Vec<u32>,
    rng: Rng,
}

impl LatencyBench {
    /// Creates the benchmark (the buffer is allocated in `setup`).
    pub fn new() -> Self {
        Self { next: Vec::new(), start: 0, end: 0, order: Vec::new(), rng: Rng::new(0) }
    }

    /// Links the nodes into one random cycle (Fisher–Yates shuffle of the
    /// visiting order).
    fn build_cycle(&mut self) {
        for (i, o) in self.order.iter_mut().enumerate() {
            *o = i as u32;
        }
        for i in (1..NODES).rev() {
            let j = self.rng.below(i as u64 + 1) as usize;
            self.order.swap(i, j);
        }
        for w in 0..NODES {
            let from = self.order[w] as usize;
            let to = self.order[(w + 1) % NODES];
            self.next[from * STRIDE] = to;
        }
    }
}

impl Default for LatencyBench {
    fn default() -> Self {
        Self::new()
    }
}

impl Benchmark for LatencyBench {
    fn info(&self) -> BenchInfo {
        BenchInfo {
            id: "mem.latency".into(),
            name: "Memory latency".into(),
            group: Group::Memory,
            unit: Unit::NanosPerOp,
        }
    }

    fn setup(&mut self, rng: &mut Rng) -> Result<(), SetupError> {
        self.rng = rng.fork();
        self.next = vec![0; NODES * STRIDE];
        self.order = vec![0; NODES];
        self.build_cycle();
        Ok(())
    }

    fn prepare(&mut self, seed: u64) -> Result<(), String> {
        self.start = (mix64(seed) % NODES as u64) as u32;
        Ok(())
    }

    fn run(&mut self) -> Result<(), String> {
        let next = &self.next;
        let mut p = self.start as usize;
        for _ in 0..NODES {
            p = next[p * STRIDE] as usize;
        }
        self.end = std::hint::black_box(p) as u32;
        Ok(())
    }

    fn verify(&mut self) -> Result<(), String> {
        if self.end != self.start {
            return Err(format!(
                "pointer chase ended at node {} instead of returning to {}",
                self.end, self.start
            ));
        }
        // Re-randomise the cycle so subsequent iterations cannot benefit
        // from anything learned about the previous layout.
        self.build_cycle();
        Ok(())
    }

    fn work_per_run(&self) -> f64 {
        NODES as f64
    }
}

/// All memory benchmarks.
pub fn suite(threads: usize) -> Vec<Box<dyn Benchmark>> {
    vec![
        Box::new(StreamBench::new(StreamKind::Copy, threads)),
        Box::new(StreamBench::new(StreamKind::Scale, threads)),
        Box::new(StreamBench::new(StreamKind::Add, threads)),
        Box::new(StreamBench::new(StreamKind::Triad, threads)),
        Box::new(LatencyBench::new()),
    ]
}
