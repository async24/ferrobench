//! **Particle storm**: 8.4 million particles (2^23) swirling around sixteen
//! moving gravity wells. Each frame:
//!
//! 1. a compute pass integrates every particle through [`SUBSTEPS`] physics
//!    steps;
//! 2. the 32-bit float accumulation buffer fades by 25 % (motion trails);
//! 3. every particle is drawn as an additively blended disc sprite of
//!    [`SPRITE_RADIUS`] pixels (six vertices each, pulled from the particle
//!    buffers in the vertex shader), coloured by its speed;
//! 4. the result is tone-mapped for display.
//!
//! This loads compute, vertex processing, rasterisation and, above all,
//! high-precision blending, which is what limits real particle-heavy
//! effects. Each run renders [`FRAMES`] frames at 1920×1080 into an
//! offscreen target.
//!
//! Additive blending into a 32-bit float target needs the
//! `FLOAT32_BLENDABLE` device feature (all current desktop GPUs have it; on
//! OpenGL, see [`GpuCtx::has_unreported_float_blending`]). Without it the
//! test is reported as unsupported. Where vertex shaders cannot read storage
//! buffers, the particles are drawn as instances from vertex buffers instead;
//! on the reference GPU both ways score the same. A half-float target
//! would be cheaper, but with this many overlapping sprites its rounding
//! loses a large share of every contribution, so the image and its
//! verification would both be wrong.
//!
//! ## Verification
//!
//! * The particle state before the run is snapshotted. Afterwards the CPU
//!   re-simulates a random, stratified sample of [`VERIFY_SAMPLE`]
//!   particles (one in 32, at offsets the GPU cannot predict) through every
//!   physics step of every frame. At least 99 % must end within 0.02 units
//!   of the GPU's result. Each step depends on the last, so skipping
//!   physics is detected.
//! * The image's total red energy is predicted from the same sample: for
//!   every sampled particle and frame, the CPU computes exactly which pixel
//!   centres its disc covers and the colour it adds, scales by the sampling
//!   ratio, and applies the per-frame fade. The GPU image must match within
//!   5 % (the sampling error is about 0.3 %). Skipping a quarter of the
//!   sprites, shrinking them, or drawing fewer frames all fail.
//! * Particles respawn on a deterministic, hash-driven schedule (once every
//!   `LIFE` frames, staggered), so the cloud never collapses and the cost
//!   of every frame stays the same.

use std::sync::Arc;
use std::time::Instant;

use super::{
    FULLSCREEN_VS, GpuCtx, MAX_PIECES, RENDER_HEIGHT, RENDER_WIDTH, pieces_for, software_note,
    wgsl_f32,
};
use crate::harness::{BenchInfo, Benchmark, Group, SetupError, Unit};
use crate::rng::Rng;

/// Number of particles: two 128 MiB buffers of `vec4<f32>` (position,
/// velocity), the largest size every wgpu backend must support.
pub const PARTICLES: u32 = 1 << 23;
/// Frames rendered per timed run (about 130 ms on the reference GPU).
pub const FRAMES: u32 = 4;
/// Physics steps per frame.
pub const SUBSTEPS: u32 = 4;
/// Sprite radius in pixels.
pub const SPRITE_RADIUS: f32 = 3.75;
/// Particles re-simulated on the CPU during verification.
pub const VERIFY_SAMPLE: usize = (PARTICLES / STRATUM) as usize;
const STRATUM: u32 = 32;
const WELLS: usize = 16;
const SLOT: u64 = 512;
const UNIFORM_FLOATS: usize = WELLS * 4 + 16 + 4;
/// Every particle respawns once per this many frames (deterministically,
/// staggered by particle), which keeps the cloud's distribution, and so the
/// cost of every frame, stationary.
const LIFE: u32 = 240;
const DT: f32 = 1.0 / 120.0;
const DAMP: f32 = 0.999;
const SWIRL: f32 = 0.15;
const PULL: f32 = 0.02;
const SOFT: f32 = 0.5;
const DECAY: f32 = 0.75;
const INTENSITY: f32 = 0.0006;
const VMAX: f32 = 4.0;
const EXPOSURE: f32 = 1.2;
const WG: u32 = 256;
const ACCUM_FMT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
// sRGB: the shader writes linear colour, the hardware encodes it, and egui
// decodes it when sampling the preview (no double gamma).
const DISP_FMT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const BUF_BYTES: u64 = PARTICLES as u64 * 16;

type V3 = [f32; 3];
type M4 = [[f32; 4]; 4]; // row-major

#[derive(Clone, Debug)]
struct Scene {
    /// Orbit phase of each well (random per run).
    phases: [f32; WELLS],
    col_a: V3,
    col_b: V3,
    key: u32,
}

/// One frame's well positions and camera, as uploaded to the GPU.
#[derive(Clone, Copy, Debug)]
struct FrameParams {
    wells: [[f32; 4]; WELLS],
    vp: M4,
    frame: u32,
}

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn normalize(a: V3) -> V3 {
    let l = dot(a, a).sqrt();
    [a[0] / l, a[1] / l, a[2] / l]
}
fn matmul(a: &M4, b: &M4) -> M4 {
    std::array::from_fn(|r| std::array::from_fn(|c| (0..4).map(|k| a[r][k] * b[k][c]).sum()))
}

fn view_proj(time: f32) -> M4 {
    let ang = time * 0.12;
    let eye = [ang.cos() * 16.0, 6.0 + (time * 0.2).sin() * 2.0, ang.sin() * 16.0];
    let f = normalize(sub([0.0, 0.0, 0.0], eye));
    let s = normalize(cross(f, [0.0, 1.0, 0.0]));
    let u = cross(s, f);
    let view: M4 = [
        [s[0], s[1], s[2], -dot(s, eye)],
        [u[0], u[1], u[2], -dot(u, eye)],
        [-f[0], -f[1], -f[2], dot(f, eye)],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let (near, far) = (0.1f32, 100.0f32);
    let h = 1.0 / (60f32.to_radians() * 0.5).tan();
    let w = h / (RENDER_WIDTH as f32 / RENDER_HEIGHT as f32);
    let r = far / (near - far);
    let proj: M4 =
        [[w, 0.0, 0.0, 0.0], [0.0, h, 0.0, 0.0], [0.0, 0.0, r, r * near], [0.0, 0.0, -1.0, 0.0]];
    matmul(&proj, &view)
}

/// Fixed orbit of well `k`: (radius, angular speed, strength). Orbits and
/// strengths set how densely the particles crowd, and so the blending cost;
/// they are fixed so the score does not depend on the seed.
fn orbit(k: usize) -> (f32, f32, f32) {
    // Four strong wells shape the cloud into streams and bright cores;
    // twelve weak ones stir it.
    let radius = if k < 4 { 1.5 + 0.7 * k as f32 } else { 1.0 + 0.5 * (k - 4) as f32 };
    let speed = (0.25 + 0.05 * k as f32) * if k.is_multiple_of(2) { 1.0 } else { -1.0 };
    let strength = if k < 4 { 5.0 + (k % 2) as f32 } else { 0.3 };
    (radius, speed, strength)
}

impl Scene {
    fn random(rng: &mut Rng) -> Self {
        let phases = std::array::from_fn(|_| rng.range_f64(0.0, std::f64::consts::TAU) as f32);
        let warm = rng.range_f64(0.3, 0.6) as f32;
        Self {
            phases,
            col_a: [0.15, 0.35 + warm * 0.3, 1.0],
            col_b: [1.0, warm, 0.12],
            key: rng.next_u32(),
        }
    }

    fn frame(&self, time: f32, frame: u32) -> FrameParams {
        let wells = std::array::from_fn(|k| {
            let (radius, speed, strength) = orbit(k);
            let a = speed * time + self.phases[k];
            [
                radius * a.cos(),
                0.5 * radius * (1.3 * speed * time + self.phases[k]).sin(),
                radius * a.sin(),
                strength,
            ]
        });
        FrameParams { wells, vp: view_proj(time), frame }
    }
}

impl FrameParams {
    fn to_floats(self) -> [f32; UNIFORM_FLOATS] {
        let mut f = [0f32; UNIFORM_FLOATS];
        for (k, w) in self.wells.iter().enumerate() {
            f[k * 4..k * 4 + 4].copy_from_slice(w);
        }
        // WGSL matrices are column-major.
        for c in 0..4 {
            for r in 0..4 {
                f[WELLS * 4 + c * 4 + r] = self.vp[r][c];
            }
        }
        f[WELLS * 4 + 16] = f32::from_bits(self.frame);
        f
    }
}

/// PCG hash, identical to the shader's.
fn hash(x: u32) -> u32 {
    let v = x.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let w = ((v >> ((v >> 28) + 4)) ^ v).wrapping_mul(277_803_737);
    (w >> 22) ^ w
}

fn h01(x: u32) -> f32 {
    (x & 0xffff) as f32 / 65535.0
}

/// Respawns particle `i` at frame `frame` if its lifetime is up, exactly as
/// the shader does.
#[inline]
fn respawn(i: u32, frame: u32, key: u32, p: &mut V3, v: &mut V3) {
    if hash(i.wrapping_mul(2_654_435_761) ^ key).wrapping_add(frame).is_multiple_of(LIFE) {
        let h1 = hash(i ^ frame.wrapping_mul(0x9E37_79B9));
        let h2 = hash(h1);
        let h3 = hash(h2);
        *p = [(h01(h1) * 2.0 - 1.0) * 8.0, h01(h3) * 2.0 - 1.0, (h01(h2) * 2.0 - 1.0) * 8.0];
        *v = [-p[2] * 0.25, 0.0, p[0] * 0.25];
    }
}

/// One frame of physics for one particle, identical in operation order to
/// the shader.
#[inline]
fn step_frame(p: &mut V3, v: &mut V3, wells: &[[f32; 4]; WELLS]) {
    for _ in 0..SUBSTEPS {
        let mut a = [0f32; 3];
        for w in wells {
            let d = [w[0] - p[0], w[1] - p[1], w[2] - p[2]];
            let r2 = dot(d, d) + SOFT;
            let s = w[3] / (r2 * r2.sqrt());
            a = [a[0] + d[0] * s, a[1] + d[1] * s, a[2] + d[2] * s];
        }
        a = [
            a[0] + (-p[2]) * SWIRL - p[0] * PULL,
            a[1] + 0.0 * SWIRL - p[1] * PULL,
            a[2] + p[0] * SWIRL - p[2] * PULL,
        ];
        *v = [v[0] * DAMP + a[0] * DT, v[1] * DAMP + a[1] * DT, v[2] * DAMP + a[2] * DT];
        *p = [p[0] + v[0] * DT, p[1] + v[1] * DT, p[2] + v[2] * DT];
    }
}

/// Number of pixel centres covered by the disc sprite of a particle at `p`
/// (the shader's clipping and coverage rules).
fn covered_pixels(vp: &M4, p: V3) -> u32 {
    let c: [f32; 4] =
        std::array::from_fn(|r| vp[r][0] * p[0] + vp[r][1] * p[1] + vp[r][2] * p[2] + vp[r][3]);
    if c[3] <= 0.0 || c[2] < 0.0 || c[2] > c[3] {
        return 0;
    }
    let (w, h) = (RENDER_WIDTH as f32, RENDER_HEIGHT as f32);
    let sx = (c[0] / c[3] * 0.5 + 0.5) * w;
    let sy = (0.5 - c[1] / c[3] * 0.5) * h;
    let r = SPRITE_RADIUS;
    let x0 = (sx - r).floor().max(0.0) as i32;
    let x1 = (sx + r).ceil().min(w - 1.0) as i32;
    let y0 = (sy - r).floor().max(0.0) as i32;
    let y1 = (sy + r).ceil().min(h - 1.0) as i32;
    let mut n = 0;
    for y in y0..=y1 {
        let dy = (y as f32 + 0.5 - sy) / r;
        for x in x0..=x1 {
            let dx = (x as f32 + 0.5 - sx) / r;
            if dx * dx + dy * dy <= 1.0 {
                n += 1;
            }
        }
    }
    n
}

/// Red-channel colour a particle with velocity `v` adds per covered pixel.
fn red(s: &Scene, v: V3) -> f32 {
    let t = (dot(v, v).sqrt() / VMAX).clamp(0.0, 1.0);
    (s.col_a[0] * (1.0 - t) + s.col_b[0] * t) * INTENSITY
}

fn shader(s: &Scene) -> String {
    let v3 =
        |v: V3| format!("vec3<f32>({}, {}, {})", wgsl_f32(v[0]), wgsl_f32(v[1]), wgsl_f32(v[2]));
    format!(
        r#"
struct Frame {{ wells: array<vec4<f32>, {WELLS}>, vp: mat4x4<f32>, frame: u32, pad0: u32, pad1: u32, pad2: u32 }};
@group(0) @binding(0) var<uniform> fr: Frame;
@group(0) @binding(1) var<storage, read_write> pos: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> vel: array<vec4<f32>>;
@group(1) @binding(0) var<uniform> frr: Frame;
@group(1) @binding(1) var<storage, read> posr: array<vec4<f32>>;
@group(1) @binding(2) var<storage, read> velr: array<vec4<f32>>;
@group(2) @binding(0) var accum: texture_2d<f32>;

const DT: f32 = {dt};
const DAMP: f32 = {damp};
const SWIRL: f32 = {swirl};
const PULL: f32 = {pull};
const SOFT: f32 = {soft};
const COL_A = {col_a};
const COL_B = {col_b};
const KEY: u32 = {key}u;
const LIFE: u32 = {LIFE}u;
const SUBSTEPS: i32 = {SUBSTEPS};
const RADIUS: f32 = {radius};
const VMAX: f32 = {vmax};
const INTENSITY: f32 = {intensity};
const EXPOSURE: f32 = {exposure};
const RES = vec2<f32>({w}.0, {h}.0);
{FULLSCREEN_VS}
fn hash(x: u32) -> u32 {{
    let v = x * 747796405u + 2891336453u;
    let w = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (w >> 22u) ^ w;
}}
fn h01(x: u32) -> f32 {{ return f32(x & 0xffffu) / 65535.0; }}

@compute @workgroup_size({WG})
fn physics(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i >= arrayLength(&pos)) {{ return; }}
    var p = pos[i].xyz;
    var v = vel[i].xyz;
    if ((hash(i * 2654435761u ^ KEY) + fr.frame) % LIFE == 0u) {{
        let h1 = hash(i ^ (fr.frame * 0x9E3779B9u));
        let h2 = hash(h1);
        let h3 = hash(h2);
        p = vec3<f32>((h01(h1) * 2.0 - 1.0) * 8.0, h01(h3) * 2.0 - 1.0, (h01(h2) * 2.0 - 1.0) * 8.0);
        v = vec3<f32>(-p.z * 0.25, 0.0, p.x * 0.25);
    }}
    for (var s = 0; s < SUBSTEPS; s = s + 1) {{
        var a = vec3<f32>(0.0);
        for (var k = 0; k < {WELLS}; k = k + 1) {{
            let w = fr.wells[k];
            let d = w.xyz - p;
            let r2 = dot(d, d) + SOFT;
            a = a + d * (w.w / (r2 * sqrt(r2)));
        }}
        a = a + vec3<f32>(-p.z, 0.0, p.x) * SWIRL - p * PULL;
        v = v * DAMP + a * DT;
        p = p + v * DT;
    }}
    pos[i] = vec4<f32>(p, 1.0);
    vel[i] = vec4<f32>(v, 0.0);
}}

struct VOut {{
    @builtin(position) pos: vec4<f32>,
    @location(0) off: vec2<f32>,
    @location(1) col: vec3<f32>,
}};

// Six vertices per particle: two triangles of a screen-aligned square.
@vertex
fn vs_sprites(@builtin(vertex_index) vi: u32) -> VOut {{
    let i = vi / 6u;
    return sprite(vi % 6u, posr[i].xyz, velr[i].xyz);
}}

// The same for GPUs whose vertex shaders cannot read storage buffers: one
// instance per particle, fed from vertex buffers.
@vertex
fn vs_sprites_instanced(
    @builtin(vertex_index) k: u32,
    @location(0) p: vec4<f32>,
    @location(1) v: vec4<f32>,
) -> VOut {{
    return sprite(k, p.xyz, v.xyz);
}}

fn sprite(k: u32, p: vec3<f32>, v: vec3<f32>) -> VOut {{
    // Corners 0..3 = (-1,-1), (1,-1), (-1,1), (1,1); triangles 0-1-2, 2-1-3.
    let c = select(select(k, 2u, k == 3u), select(1u, 3u, k == 5u), k >= 4u);
    let off = vec2<f32>(select(-1.0, 1.0, (c & 1u) == 1u), select(-1.0, 1.0, (c & 2u) == 2u));
    var clip = frr.vp * vec4<f32>(p, 1.0);
    clip = vec4<f32>(clip.xy + off * (2.0 * RADIUS / RES) * clip.w, clip.zw);
    let t = clamp(length(v) / VMAX, 0.0, 1.0);
    var o: VOut;
    o.pos = clip;
    o.off = off;
    o.col = mix(COL_A, COL_B, t) * INTENSITY;
    return o;
}}

@fragment
fn fs_sprites(v: VOut) -> @location(0) vec4<f32> {{
    if (dot(v.off, v.off) > 1.0) {{ discard; }}
    return vec4<f32>(v.col, 1.0);
}}

@fragment
fn fs_decay() -> @location(0) vec4<f32> {{ return vec4<f32>(0.0); }}

@fragment
fn fs_tonemap(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {{
    let c = textureLoad(accum, vec2<i32>(pos.xy), 0).rgb;
    return vec4<f32>(vec3<f32>(1.0) - exp(-c * EXPOSURE), 1.0);
}}
"#,
        dt = wgsl_f32(DT),
        damp = wgsl_f32(DAMP),
        swirl = wgsl_f32(SWIRL),
        pull = wgsl_f32(PULL),
        soft = wgsl_f32(SOFT),
        col_a = v3(s.col_a),
        col_b = v3(s.col_b),
        key = s.key,
        radius = wgsl_f32(SPRITE_RADIUS),
        vmax = wgsl_f32(VMAX),
        intensity = wgsl_f32(INTENSITY),
        exposure = wgsl_f32(EXPOSURE),
        w = RENDER_WIDTH,
        h = RENDER_HEIGHT,
    )
}

struct State {
    physics: wgpu::ComputePipeline,
    sprites: wgpu::RenderPipeline,
    decay: wgpu::RenderPipeline,
    tonemap: wgpu::RenderPipeline,
    uniforms: wgpu::Buffer,
    pos: wgpu::Buffer,
    vel: wgpu::Buffer,
    snap_pos: wgpu::Buffer,
    snap_vel: wgpu::Buffer,
    bind_compute: wgpu::BindGroup,
    bind_render: wgpu::BindGroup,
    bind_tonemap: wgpu::BindGroup,
    accum: wgpu::Texture,
    accum_view: wgpu::TextureView,
    accum_snapshot: wgpu::Texture,
    display_view: wgpu::TextureView,
    /// Particles are vertex buffers instead of storage buffers when drawn.
    instanced: bool,
    /// Submissions the sprites of each frame are split into (1 on fast GPUs).
    batches: u32,
}

impl State {
    /// Submits what has been recorded so far, waits for it and starts a new
    /// encoder.
    fn flush(ctx: &GpuCtx, enc: &mut wgpu::CommandEncoder) -> Result<(), String> {
        ctx.submit_and_wait(std::mem::replace(enc, ctx.encoder()))
    }

    /// Fades the accumulation buffer and adds every particle's sprite, using
    /// the uniforms at `off`.
    fn draw_sprites(
        &self,
        ctx: &GpuCtx,
        enc: &mut wgpu::CommandEncoder,
        off: u32,
        batches: u32,
    ) -> Result<(), String> {
        let per_batch = PARTICLES / batches;
        for b in 0..batches {
            {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.accum_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    ..Default::default()
                });
                if b == 0 {
                    let k = DECAY as f64;
                    pass.set_blend_constant(wgpu::Color { r: k, g: k, b: k, a: k });
                    pass.set_pipeline(&self.decay);
                    pass.draw(0..3, 0..1);
                }
                pass.set_pipeline(&self.sprites);
                pass.set_bind_group(1, &self.bind_render, &[off]);
                if self.instanced {
                    let bytes = u64::from(per_batch) * 16;
                    let range = u64::from(b) * bytes..u64::from(b + 1) * bytes;
                    pass.set_vertex_buffer(0, self.pos.slice(range.clone()));
                    pass.set_vertex_buffer(1, self.vel.slice(range));
                    pass.draw(0..6, 0..per_batch);
                } else {
                    pass.draw(b * per_batch * 6..(b + 1) * per_batch * 6, 0..1);
                }
            }
            if batches > 1 {
                Self::flush(ctx, enc)?;
            }
        }
        Ok(())
    }
}

/// The particle-storm render test.
pub struct Particles {
    ctx: Arc<GpuCtx>,
    st: Option<State>,
    scene: Option<Scene>,
    rng: Rng,
    time: f32,
    frame: u32,
    frames: Vec<FrameParams>,
}

impl Particles {
    /// Creates the test (GPU resources are created in `setup`).
    pub fn new(ctx: Arc<GpuCtx>) -> Self {
        Self {
            ctx,
            st: None,
            scene: None,
            rng: Rng::new(0),
            time: 0.0,
            frame: 0,
            frames: Vec::new(),
        }
    }
}

fn uniform_entry(binding: u32, vis: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: wgpu::BufferSize::new((UNIFORM_FLOATS * 4) as u64),
        },
        count: None,
    }
}

fn storage_entry(
    binding: u32,
    vis: wgpu::ShaderStages,
    read_only: bool,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn clear_pass(enc: &mut wgpu::CommandEncoder, view: &wgpu::TextureView) {
    enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })],
        ..Default::default()
    });
}

impl Benchmark for Particles {
    fn info(&self) -> BenchInfo {
        BenchInfo {
            id: "gpu.particles".into(),
            name: "Particle storm".into(),
            group: Group::Gpu,
            unit: Unit::PerSec("FPS"),
        }
    }

    fn setup(&mut self, rng: &mut Rng) -> Result<(), SetupError> {
        let ctx = &self.ctx;
        if !ctx.features.contains(wgpu::Features::FLOAT32_BLENDABLE) {
            return Err(SetupError::Unsupported(
                "GPU/backend cannot blend 32-bit float render targets".into(),
            ));
        }
        if ctx.limits.max_storage_buffer_binding_size < BUF_BYTES
            || ctx.limits.max_buffer_size < BUF_BYTES
        {
            return Err(SetupError::Unsupported("GPU storage buffers smaller than 128 MiB".into()));
        }
        self.rng = rng.fork();
        let scene = Scene::random(rng);
        self.time = rng.range_f64(0.0, 100.0) as f32;
        let d = &ctx.device;
        let module = ctx.module(&shader(&scene));

        let cs = wgpu::ShaderStages::COMPUTE;
        let vs = wgpu::ShaderStages::VERTEX;
        let bgl_compute = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                uniform_entry(0, cs),
                storage_entry(1, cs, false),
                storage_entry(2, cs, false),
            ],
        });
        let instanced = !ctx.downlevel.contains(wgpu::DownlevelFlags::VERTEX_STORAGE);
        let render_entries =
            [uniform_entry(0, vs), storage_entry(1, vs, true), storage_entry(2, vs, true)];
        let bgl_render = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: if instanced { &render_entries[..1] } else { &render_entries },
        });
        let bgl_tex = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let layout = |groups: &[Option<&wgpu::BindGroupLayout>]| {
            d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: groups,
                immediate_size: 0,
            })
        };
        let physics = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("particles-physics"),
            layout: Some(&layout(&[Some(&bgl_compute)])),
            module: &module,
            entry_point: Some("physics"),
            compilation_options: Default::default(),
            cache: None,
        });
        let attributes = [0, 1].map(|shader_location| {
            [wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 0,
                shader_location,
            }]
        });
        let vertex_buffers = [0, 1].map(|i: usize| {
            Some(wgpu::VertexBufferLayout {
                array_stride: 16,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &attributes[i],
            })
        });
        let render_pipeline = |label: &str,
                               layout: &wgpu::PipelineLayout,
                               vs: &str,
                               fs: &str,
                               format: wgpu::TextureFormat,
                               blend: Option<wgpu::BlendState>| {
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some(vs),
                    compilation_options: Default::default(),
                    buffers: if vs == "vs_sprites_instanced" { &vertex_buffers } else { &[] },
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let add = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        let fade = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::Zero,
            dst_factor: wgpu::BlendFactor::Constant,
            operation: wgpu::BlendOperation::Add,
        };
        let sprites = render_pipeline(
            "particles-sprites",
            &layout(&[None, Some(&bgl_render)]),
            if instanced { "vs_sprites_instanced" } else { "vs_sprites" },
            "fs_sprites",
            ACCUM_FMT,
            Some(wgpu::BlendState { color: add, alpha: add }),
        );
        let decay = render_pipeline(
            "particles-decay",
            &layout(&[]),
            "vs",
            "fs_decay",
            ACCUM_FMT,
            Some(wgpu::BlendState { color: fade, alpha: fade }),
        );
        let tonemap = render_pipeline(
            "particles-tonemap",
            &layout(&[None, None, Some(&bgl_tex)]),
            "vs",
            "fs_tonemap",
            DISP_FMT,
            None,
        );

        // Initial particles: a thick disc with orbital velocity plus noise.
        let mut init_pos = Vec::with_capacity(PARTICLES as usize * 4);
        let mut init_vel = Vec::with_capacity(PARTICLES as usize * 4);
        for _ in 0..PARTICLES {
            let r = rng.range_f64(2.0, 8.0) as f32;
            let a = rng.range_f64(0.0, std::f64::consts::TAU) as f32;
            let y = rng.range_f64(-1.0, 1.0) as f32;
            let p = [r * a.cos(), y, r * a.sin()];
            let mut n = || rng.range_f64(-0.3, 0.3) as f32;
            init_pos.extend_from_slice(&[p[0], p[1], p[2], 1.0]);
            init_vel.extend_from_slice(&[-p[2] * 0.25 + n(), n(), p[0] * 0.25 + n(), 0.0]);
        }
        let particle_buffer = |data: &[f32]| {
            use wgpu::util::DeviceExt;
            d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(data),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST
                    | if instanced {
                        wgpu::BufferUsages::VERTEX
                    } else {
                        wgpu::BufferUsages::empty()
                    },
            })
        };
        let pos = particle_buffer(&init_pos);
        let vel = particle_buffer(&init_vel);
        drop((init_pos, init_vel));
        let snapshot = || {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: BUF_BYTES,
                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let (snap_pos, snap_vel) = (snapshot(), snapshot());
        let uniforms = d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: SLOT * FRAMES as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ubind = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &uniforms,
            offset: 0,
            size: wgpu::BufferSize::new((UNIFORM_FLOATS * 4) as u64),
        });
        let particle_group = |layout: &wgpu::BindGroupLayout, uniforms_only: bool| {
            let entries = [
                wgpu::BindGroupEntry { binding: 0, resource: ubind.clone() },
                wgpu::BindGroupEntry { binding: 1, resource: pos.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: vel.as_entire_binding() },
            ];
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout,
                entries: if uniforms_only { &entries[..1] } else { &entries },
            })
        };
        let bind_compute = particle_group(&bgl_compute, false);
        let bind_render = particle_group(&bgl_render, instanced);
        let accum = ctx.render_target(ACCUM_FMT);
        let accum_view = accum.create_view(&Default::default());
        let accum_snapshot = ctx.render_target(ACCUM_FMT);
        let bind_tonemap = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bgl_tex,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&accum_view),
            }],
        });
        let display = ctx.render_target(DISP_FMT);
        let display_view = display.create_view(&Default::default());

        let mut st = State {
            physics,
            sprites,
            decay,
            tonemap,
            uniforms,
            pos,
            vel,
            snap_pos,
            snap_vel,
            bind_compute,
            bind_render,
            bind_tonemap,
            accum,
            accum_view,
            accum_snapshot,
            display_view,
            instanced,
            batches: 1,
        };
        // Time one frame's sprites in small batches, then start from black.
        let floats = scene.frame(self.time, 0).to_floats();
        ctx.queue.write_buffer(&st.uniforms, 0, bytemuck::cast_slice(&floats));
        let mut enc = ctx.encoder();
        let start = Instant::now();
        st.draw_sprites(ctx, &mut enc, 0, MAX_PIECES).map_err(SetupError::Failed)?;
        st.batches = pieces_for(start.elapsed().as_secs_f64());
        clear_pass(&mut enc, &st.accum_view);
        ctx.submit_and_wait(enc).map_err(SetupError::Failed)?;

        ctx.publish_preview("Particle storm", Some(st.display_view.clone()));
        self.st = Some(st);
        self.scene = Some(scene);
        Ok(())
    }

    fn prepare(&mut self, _seed: u64) -> Result<(), String> {
        // The simulation is chaotic and continuous, so its state never
        // repeats; the run's seed already randomised the scene and the
        // initial particles, and the verification sample is drawn later.
        let st = self.st.as_ref().expect("setup");
        let scene = self.scene.as_ref().expect("setup");
        let frame_time = SUBSTEPS as f32 * DT;
        self.frames = (0..FRAMES)
            .map(|i| {
                scene.frame(self.time + (i + 1) as f32 * frame_time, self.frame.wrapping_add(i))
            })
            .collect();
        self.time += FRAMES as f32 * frame_time;
        self.frame = self.frame.wrapping_add(FRAMES);
        let mut data = vec![0u8; (SLOT * FRAMES as u64) as usize];
        for (i, f) in self.frames.iter().enumerate() {
            let off = i * SLOT as usize;
            data[off..off + UNIFORM_FLOATS * 4]
                .copy_from_slice(bytemuck::cast_slice(&f.to_floats()));
        }
        self.ctx.queue.write_buffer(&st.uniforms, 0, &data);
        let mut enc = self.ctx.encoder();
        enc.copy_buffer_to_buffer(&st.pos, 0, &st.snap_pos, 0, BUF_BYTES);
        enc.copy_buffer_to_buffer(&st.vel, 0, &st.snap_vel, 0, BUF_BYTES);
        self.ctx.copy_texture(&mut enc, &st.accum, &st.accum_snapshot);
        self.ctx.submit_and_wait(enc)
    }

    fn run(&mut self) -> Result<(), String> {
        let st = self.st.as_ref().expect("setup");
        for f in 0..FRAMES {
            let off = [(f as u64 * SLOT) as u32];
            let mut enc = self.ctx.encoder();
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&st.physics);
                pass.set_bind_group(0, &st.bind_compute, &off);
                pass.dispatch_workgroups(PARTICLES / WG, 1, 1);
            }
            if st.batches > 1 {
                State::flush(&self.ctx, &mut enc)?;
            }
            st.draw_sprites(&self.ctx, &mut enc, off[0], st.batches)?;
            {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &st.display_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    ..Default::default()
                });
                pass.set_pipeline(&st.tonemap);
                pass.set_bind_group(2, &st.bind_tonemap, &[]);
                pass.draw(0..3, 0..1);
            }
            self.ctx.queue.submit([enc.finish()]);
            self.ctx.frame_rendered();
        }
        self.ctx.wait()
    }

    fn verify(&mut self) -> Result<(), String> {
        let st = self.st.as_ref().expect("setup");
        let scene = self.scene.as_ref().expect("setup");
        let start_pos = self.ctx.read_buffer(&st.snap_pos, BUF_BYTES)?;
        let start_vel = self.ctx.read_buffer(&st.snap_vel, BUF_BYTES)?;
        let end_pos = self.ctx.read_buffer(&st.pos, BUF_BYTES)?;
        let start_pos: &[f32] = bytemuck::cast_slice(&start_pos);
        let start_vel: &[f32] = bytemuck::cast_slice(&start_vel);
        let end_pos: &[f32] = bytemuck::cast_slice(&end_pos);

        // One random particle from every block of STRATUM.
        let sample: Vec<u32> = (0..PARTICLES / STRATUM)
            .map(|b| b * STRATUM + self.rng.below(STRATUM as u64) as u32)
            .collect();

        // Re-simulate the sample on all CPU threads. Each thread returns
        // (particles matching the GPU, red energy added per frame).
        let threads = crate::system::logical_threads();
        let chunk = sample.len().div_ceil(threads);
        let frames = &self.frames;
        let key = scene.key;
        let partials: Vec<(usize, Vec<f64>)> = std::thread::scope(|s| {
            let handles: Vec<_> = sample
                .chunks(chunk)
                .map(|ids| {
                    s.spawn(move || {
                        let mut ok = 0;
                        let mut energy = vec![0f64; frames.len()];
                        for &i in ids {
                            let o = i as usize * 4;
                            let mut p = [start_pos[o], start_pos[o + 1], start_pos[o + 2]];
                            let mut v = [start_vel[o], start_vel[o + 1], start_vel[o + 2]];
                            for (f, fp) in frames.iter().enumerate() {
                                respawn(i, fp.frame, key, &mut p, &mut v);
                                step_frame(&mut p, &mut v, &fp.wells);
                                let n = covered_pixels(&fp.vp, p);
                                if n > 0 {
                                    energy[f] += (red(scene, v) * n as f32) as f64;
                                }
                            }
                            let e = [end_pos[o], end_pos[o + 1], end_pos[o + 2]];
                            if (0..3).all(|k| (p[k] - e[k]).abs() <= 0.02) {
                                ok += 1;
                            }
                        }
                        (ok, energy)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().expect("verification thread")).collect()
        });
        let ok: usize = partials.iter().map(|(o, _)| o).sum();
        let frac = ok as f64 / sample.len() as f64;
        if frac < 0.99 {
            return Err(format!(
                "only {:.1}% of sampled particles match the CPU simulation (need 99%)",
                frac * 100.0
            ));
        }

        let red_sum = |tex: &wgpu::Texture| -> Result<f64, String> {
            let px = self.ctx.read_texture(tex, 16)?;
            Ok(px
                .chunks_exact(16)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64)
                .sum())
        };
        let scale = STRATUM as f64;
        let mut expect = red_sum(&st.accum_snapshot)?;
        for f in 0..frames.len() {
            let added: f64 = partials.iter().map(|(_, e)| e[f]).sum();
            expect = expect * DECAY as f64 + added * scale;
        }
        let got = red_sum(&st.accum)?;
        if expect > 0.0 && ((got - expect) / expect).abs() > 0.05 {
            return Err(format!(
                "rendered image energy {got:.0} differs from the expected {expect:.0} by more than 5%"
            ));
        }
        Ok(())
    }

    fn work_per_run(&self) -> f64 {
        FRAMES as f64
    }

    fn notes(&self) -> Vec<String> {
        software_note(&self.ctx)
    }
}

impl Drop for Particles {
    fn drop(&mut self) {
        if self.st.is_some() {
            self.ctx.publish_preview("", None);
        }
    }
}
