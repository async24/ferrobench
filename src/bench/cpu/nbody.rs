//! Gravitational n-body simulation: floating-point division and square
//! roots with long dependency chains, typical of physics and simulation
//! code.
//!
//! **Verification** checks that total momentum is conserved (pairwise forces
//! are symmetric, so it must be, up to rounding) and that recomputing the
//! iteration reproduces the exact same state.

use super::CpuKernel;
use crate::harness::Unit;
use crate::rng::{Rng, mix64};

const BODIES: usize = 384;
const STEPS: usize = 160;
const DT: f64 = 1e-3;
const SOFTENING2: f64 = 1e-2;

#[derive(Clone)]
struct State {
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    vx: Vec<f64>,
    vy: Vec<f64>,
    vz: Vec<f64>,
    m: Vec<f64>,
}

impl State {
    fn momentum(&self) -> [f64; 3] {
        let mut p = [0.0; 3];
        for i in 0..self.m.len() {
            p[0] += self.m[i] * self.vx[i];
            p[1] += self.m[i] * self.vy[i];
            p[2] += self.m[i] * self.vz[i];
        }
        p
    }

    fn momentum_scale(&self) -> f64 {
        (0..self.m.len())
            .map(|i| self.m[i] * (self.vx[i].abs() + self.vy[i].abs() + self.vz[i].abs()))
            .sum()
    }

    fn checksum(&self) -> u64 {
        let s: f64 = self.x.iter().sum::<f64>() + self.vy.iter().sum::<f64>();
        s.to_bits() ^ self.z[BODIES / 3].to_bits().rotate_left(29)
    }
}

fn step(s: &mut State, ax: &mut [f64], ay: &mut [f64], az: &mut [f64]) {
    let n = s.m.len();
    ax.fill(0.0);
    ay.fill(0.0);
    az.fill(0.0);
    for i in 0..n {
        let (xi, yi, zi, mi) = (s.x[i], s.y[i], s.z[i], s.m[i]);
        let (mut axi, mut ayi, mut azi) = (0.0, 0.0, 0.0);
        for j in i + 1..n {
            let dx = s.x[j] - xi;
            let dy = s.y[j] - yi;
            let dz = s.z[j] - zi;
            let d2 = dx * dx + dy * dy + dz * dz + SOFTENING2;
            let inv = 1.0 / (d2 * d2.sqrt());
            let fi = s.m[j] * inv;
            let fj = mi * inv;
            axi += dx * fi;
            ayi += dy * fi;
            azi += dz * fi;
            ax[j] -= dx * fj;
            ay[j] -= dy * fj;
            az[j] -= dz * fj;
        }
        ax[i] += axi;
        ay[i] += ayi;
        az[i] += azi;
    }
    for i in 0..n {
        s.vx[i] += ax[i] * DT;
        s.vy[i] += ay[i] * DT;
        s.vz[i] += az[i] * DT;
        s.x[i] += s.vx[i] * DT;
        s.y[i] += s.vy[i] * DT;
        s.z[i] += s.vz[i] * DT;
    }
}

/// Simulates 384 bodies for 160 steps.
pub struct NbodyKernel {
    initial: State,
    state: State,
    acc: [Vec<f64>; 3],
    seed: u64,
}

impl NbodyKernel {
    fn simulate(&mut self, seed: u64) -> u64 {
        self.state.clone_from(&self.initial);
        let i = (mix64(seed) % BODIES as u64) as usize;
        // Perturb one body so every iteration's trajectory is unique.
        self.state.x[i] += ((seed >> 40) as f64) * 1e-12;
        let [ax, ay, az] = &mut self.acc;
        for _ in 0..STEPS {
            step(&mut self.state, ax, ay, az);
        }
        self.state.checksum()
    }
}

impl CpuKernel for NbodyKernel {
    const ID: &'static str = "nbody";
    const NAME: &'static str = "N-body";
    const UNIT: Unit = Unit::MegaOps("pairs");

    fn new(rng: &mut Rng) -> Self {
        let mut v =
            |lo: f64, hi: f64| (0..BODIES).map(|_| rng.range_f64(lo, hi)).collect::<Vec<_>>();
        let initial = State {
            x: v(-1.0, 1.0),
            y: v(-1.0, 1.0),
            z: v(-1.0, 1.0),
            vx: v(-0.1, 0.1),
            vy: v(-0.1, 0.1),
            vz: v(-0.1, 0.1),
            m: v(0.5, 1.5),
        };
        Self {
            state: initial.clone(),
            initial,
            acc: [vec![0.0; BODIES], vec![0.0; BODIES], vec![0.0; BODIES]],
            seed: 0,
        }
    }

    fn prepare(&mut self, seed: u64) {
        self.seed = seed;
    }

    fn run(&mut self) -> u64 {
        self.simulate(self.seed)
    }

    fn work(&self) -> f64 {
        (BODIES * (BODIES - 1) / 2 * STEPS) as f64
    }

    fn verify(&mut self, seed: u64, checksum: u64) -> Result<(), String> {
        let p0 = self.initial.momentum();
        let p = self.state.momentum();
        let tol = 1e-9 * self.initial.momentum_scale().max(1.0);
        for k in 0..3 {
            if (p[k] - p0[k]).abs() > tol {
                return Err(format!("momentum not conserved (axis {k}: {} vs {})", p[k], p0[k]));
            }
        }
        let again = self.simulate(seed);
        if again != checksum {
            return Err("simulation is not reproducible".into());
        }
        Ok(())
    }
}
