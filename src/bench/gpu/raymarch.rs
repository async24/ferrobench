//! **Raymarched scene**: a procedural landscape of pillars and floating orbs,
//! drawn entirely in a fragment shader by sphere-tracing a signed distance
//! field, with soft shadows, ambient occlusion, fog and temporal blending.
//! This loads the GPU's shader cores the way modern pixel-heavy effects do.
//!
//! Each run renders [`FRAMES`] frames at 1920×1080 into an offscreen target.
//! The FPS figure is independent of any window.
//!
//! ## Verification
//!
//! * Each frame blends 60 % of the new image with 40 % of the previous frame
//!   (read from a ping-pong history buffer). So the final image depends on
//!   **every** frame of the run, and skipping frames is detectable.
//! * The history's alpha channel holds a per-pixel hash of the exact pixel
//!   coordinate and the iteration salt. Rendering at a lower resolution and
//!   upscaling would break it.
//! * The CPU re-renders [`VERIFY_PIXELS`] random pixels through the whole
//!   frame sequence, starting from a snapshot of the history taken before the
//!   run, with a line-by-line port of the shader ([`cpu`]). At least 85 % of
//!   pixels must match within 0.08 (on a 0–1 scale): GPU and CPU
//!   transcendental functions differ slightly, which can flip silhouette
//!   pixels. The hash channel must match exactly.
//!
//! Scene colours, the sun direction and the hash key come from the run's
//! seed and are baked into the shader source, so the shader text is
//! different on every run.

use std::sync::Arc;
use std::time::Instant;

use super::{
    FULLSCREEN_VS, GpuCtx, MAX_PIECES, RENDER_HEIGHT, RENDER_WIDTH, f16_to_f32, pieces_for,
    software_note, wgsl_f32,
};
use crate::harness::{BenchInfo, Benchmark, Group, SetupError, Unit};
use crate::rng::Rng;

/// Frames rendered per timed run (about 130 ms on the reference GPU).
pub const FRAMES: u32 = 4;
/// Frames the camera takes to cross one scene cell. A whole number of
/// timed runs, so the cost of consecutive runs repeats exactly.
const PERIOD_FRAMES: u32 = 16;
const CELL: f32 = 6.0;
const PRIMARY_STEPS: u32 = 160;
const REFLECT_STEPS: u32 = 64;
const SHADOW_STEPS: u32 = 64;
const TOWER_REFLECT_DIST: f32 = 2.0;
/// Pixels re-rendered on the CPU during verification.
pub const VERIFY_PIXELS: usize = 192;
const SLOT: u64 = 256; // dynamic-offset stride for per-frame uniforms
const UNIFORM_FLOATS: usize = 20;
const FPS_TIME: f32 = 1.0 / 60.0;
const HIST_FMT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
// sRGB: the shader writes linear colour, the hardware encodes it, and egui
// decodes it when sampling the preview (no double gamma).
const DISP_FMT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// Seed-derived scene constants (baked into the shader).
#[derive(Clone, Copy, Debug)]
pub struct Scene {
    sun: [f32; 3],
    tint: [f32; 3],
    key: u32,
}

impl Scene {
    fn random(rng: &mut Rng) -> Self {
        // The sun direction is fixed: it sets the soft-shadow cost, so a
        // random one would make the score depend on the seed (it did, by
        // ±1.3%). The pillar layout, colours and hash salts stay random.
        let (az, el) = (2.2f32, 0.25f32);
        let sun = cpu::normalize([az.cos() * el.cos(), el.sin(), az.sin() * el.cos()]);
        let hue = rng.next_f64() as f32;
        let tint = [
            0.9 + 0.1 * (hue * std::f32::consts::TAU).cos(),
            0.35 + 0.25 * hue,
            0.08 + 0.3 * (1.0 - hue),
        ];
        Self { sun, tint, key: rng.next_u32() }
    }
}

/// One frame's camera and time, as uploaded to the GPU.
#[derive(Clone, Copy, Debug)]
pub struct FrameParams {
    pos: [f32; 3],
    fwd: [f32; 3],
    right: [f32; 3],
    up: [f32; 3],
    time: f32,
    salt: u32,
}

impl FrameParams {
    fn at(time: f32, salt: u32) -> Self {
        use cpu::{cross, normalize, sub};
        // A straight diagonal flight just above the rooftops (the highest
        // orb tops out at 10.1), pitched 12 degrees down so most rays skim
        // the city to the horizon. The camera crosses exactly one cell in x
        // and z every PERIOD_FRAMES frames, so the per-run cost cycles with
        // a short, fixed period instead of depending on where the run
        // started.
        let speed = CELL / (PERIOD_FRAMES as f32 * FPS_TIME);
        let pos = [time * speed, 11.0, time * speed];
        let target = [time * speed + 8.0, 8.6, time * speed + 8.0];
        let fwd = normalize(sub(target, pos));
        let right = normalize(cross([0.0, 1.0, 0.0], fwd));
        let up = cross(fwd, right);
        Self { pos, fwd, right, up, time, salt }
    }

    fn to_floats(self) -> [f32; UNIFORM_FLOATS] {
        let mut f = [0f32; UNIFORM_FLOATS];
        f[0..3].copy_from_slice(&self.pos);
        f[4..7].copy_from_slice(&self.fwd);
        f[8..11].copy_from_slice(&self.right);
        f[12..15].copy_from_slice(&self.up);
        f[16] = self.time;
        f[17] = f32::from_bits(self.salt);
        f
    }
}

fn shader(s: &Scene) -> String {
    let v3 = |v: [f32; 3]| {
        format!("vec3<f32>({}, {}, {})", wgsl_f32(v[0]), wgsl_f32(v[1]), wgsl_f32(v[2]))
    };
    format!(
        r#"
struct Frame {{
    pos: vec4<f32>, fwd: vec4<f32>, right: vec4<f32>, up: vec4<f32>,
    time: f32, salt: u32, pad0: u32, pad1: u32,
}};
@group(0) @binding(0) var<uniform> fr: Frame;
@group(0) @binding(1) var prev: texture_2d<f32>;

const SUN = {sun};
const TINT = {tint};
const KEY: u32 = {key}u;
const CELL: f32 = {cell};
const RES = vec2<f32>({w}.0, {h}.0);
const PRIMARY_STEPS: i32 = {primary};
const REFLECT_STEPS: i32 = {reflect};
const SHADOW_STEPS: i32 = {shadow};
const TOWER_REFLECT_DIST: f32 = {tower_reflect};
{FULLSCREEN_VS}
fn hash(x: u32) -> u32 {{
    let v = x * 747796405u + 2891336453u;
    let w = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (w >> 22u) ^ w;
}}
fn h01(x: u32) -> f32 {{ return f32(x & 0xffffu) / 65535.0; }}
fn cell_hash(c: vec2<i32>) -> u32 {{
    return hash(bitcast<u32>(c.x) * 73856093u ^ hash(bitcast<u32>(c.y) ^ KEY));
}}
fn tower_height(h: u32) -> f32 {{ return 2.0 + 6.0 * h01(h); }}
fn tower_width(h: u32) -> f32 {{ return 1.3 + 0.4 * h01(h >> 4u); }}
fn orb_y(h: u32, height: f32) -> f32 {{
    return height + 1.3 + 0.3 * sin(fract(fr.time * (0.13 + 0.1 * h01(h >> 16u)) + h01(h >> 8u)) * 6.2831855);
}}

fn sd_round_box(p: vec3<f32>, b: vec3<f32>, r: f32) -> f32 {{
    let q = abs(p) - b;
    return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0) - r;
}}
fn rep(x: f32, s: f32) -> f32 {{ return abs(x - s * floor(x / s + 0.5)); }}

// Distance, material (0 ground, 1 tower, 2 orb, 3 window groove), orb distance.
fn map(p: vec3<f32>) -> vec3<f32> {{
    let base = vec2<i32>(floor(p.xz / CELL - 0.5));
    var res = vec3<f32>(p.y, 0.0, 1e9);
    for (var j = 0; j < 2; j = j + 1) {{
        for (var i = 0; i < 2; i = i + 1) {{
            let cid = base + vec2<i32>(i, j);
            let h = cell_hash(cid);
            let centre = (vec2<f32>(cid) + 0.5) * CELL;
            let q = vec3<f32>(p.x - centre.x, p.y, p.z - centre.y);
            let height = tower_height(h);
            let width = tower_width(h);
            // Bounding box first: it never overestimates the distance, so
            // skipping the detailed tower when it is already farther than
            // the best hit cannot change the result.
            let bq = abs(q - vec3<f32>(0.0, height * 0.5, 0.0)) - vec3<f32>(width + 0.06, height * 0.5 + 0.06, width + 0.06);
            if (length(max(bq, vec3<f32>(0.0))) < res.x) {{
            let t1 = sd_round_box(q - vec3<f32>(0.0, height * 0.25, 0.0), vec3<f32>(width, height * 0.25, width), 0.06);
            let w2 = width * 0.72;
            let t2 = sd_round_box(q - vec3<f32>(0.0, height * 0.65, 0.0), vec3<f32>(w2, height * 0.15, w2), 0.06);
            let w3 = width * 0.45;
            let t3 = sd_round_box(q - vec3<f32>(0.0, height * 0.9, 0.0), vec3<f32>(w3, height * 0.1, w3), 0.06);
            let body = min(t1, min(t2, t3));
            // Window columns are spaced from the nearest tier's own face, so
            // a face always sits between two grooves and is never carved
            // away whole.
            let fw = select(select(w3, w2, t2 < t3), width, t1 < min(t2, t3)) + 0.06;
            let sp = fw / max(floor(fw / 0.4 + 0.5), 1.0);
            let off = fw - 0.5 * sp;
            let slabs = min(rep(q.y, 0.45) - 0.05, min(rep(q.x - off, sp) - 0.04, rep(q.z - off, sp) - 0.04));
            // Keep the grooves off the roofs (no stripes across them).
            let roof_gap = min(abs(q.y - height * 0.5), min(abs(q.y - height * 0.8), abs(q.y - height)));
            let groove = max(max(slabs, -(body + 0.05)), 0.12 - roof_gap);
            let tower = max(body, -groove);
            if (tower < res.x) {{
                res.x = tower;
                res.y = select(1.0, 3.0, -groove > body);
            }}
            }}
            let orb = length(vec3<f32>(q.x, p.y - orb_y(h, height), q.z)) - 0.35;
            res.z = min(res.z, orb);
            if (orb < res.x) {{ res.x = orb; res.y = 2.0; }}
        }}
    }}
    // Objects in cells outside the 2x2 block are at least this far away.
    res.x = min(res.x, 4.0);
    return res;
}}

fn calc_normal(p: vec3<f32>) -> vec3<f32> {{
    let e = 0.002;
    let a = vec3<f32>(e, -e, -e);
    let b = vec3<f32>(-e, -e, e);
    let c = vec3<f32>(-e, e, -e);
    let d = vec3<f32>(e, e, e);
    return normalize(a * map(p + a).x + b * map(p + b).x + c * map(p + c).x + d * map(p + d).x);
}}

fn soft_shadow(ro: vec3<f32>, rd: vec3<f32>) -> f32 {{
    var res = 1.0;
    var t = 0.05;
    for (var i = 0; i < SHADOW_STEPS; i = i + 1) {{
        let h = map(ro + rd * t).x;
        res = min(res, 10.0 * h / t);
        t = t + clamp(h, 0.04, 0.8);
        if (res < 0.005 || t > 24.0) {{ break; }}
    }}
    return clamp(res, 0.0, 1.0);
}}

fn ambient_occlusion(p: vec3<f32>, n: vec3<f32>) -> f32 {{
    var occ = 0.0;
    var sca = 1.0;
    for (var i = 0; i < 5; i = i + 1) {{
        let hr = 0.04 + 0.14 * f32(i);
        let dd = map(p + n * hr).x;
        occ = occ + (hr - dd) * sca;
        sca = sca * 0.75;
    }}
    return clamp(1.0 - 1.8 * occ, 0.0, 1.0);
}}

fn sky(rd: vec3<f32>) -> vec3<f32> {{
    let k = sqrt(clamp(rd.y, 0.0, 1.0));
    return mix(vec3<f32>(0.42, 0.22, 0.2), vec3<f32>(0.015, 0.02, 0.06), k)
        + pow(max(dot(rd, SUN), 0.0), 32.0) * vec3<f32>(0.9, 0.45, 0.2);
}}

// Light from the glowing orbs of the 2x2 nearest cells (unshadowed).
fn orb_light(p: vec3<f32>, n: vec3<f32>) -> vec3<f32> {{
    let base = vec2<i32>(floor(p.xz / CELL - 0.5));
    var acc = 0.0;
    for (var j = 0; j < 2; j = j + 1) {{
        for (var i = 0; i < 2; i = i + 1) {{
            let cid = base + vec2<i32>(i, j);
            let h = cell_hash(cid);
            let centre = (vec2<f32>(cid) + 0.5) * CELL;
            let o = vec3<f32>(centre.x, orb_y(h, tower_height(h)), centre.y);
            let l = o - p;
            let d2 = dot(l, l);
            acc = acc + max(dot(n, l * inverseSqrt(d2)), 0.0) * 3.0 / (1.0 + d2);
        }}
    }}
    return TINT * acc;
}}

fn albedo(m: f32, p: vec3<f32>) -> vec3<f32> {{
    if (m < 0.5) {{
        let g = abs(fract(p.xz / CELL) - 0.5);
        let line = step(0.46, max(g.x, g.y));
        return vec3<f32>(0.05, 0.05, 0.06) + line * vec3<f32>(0.3, 0.25, 0.15);
    }}
    if (m < 1.5) {{
        let h = cell_hash(vec2<i32>(floor(p.xz / CELL)));
        return vec3<f32>(0.22, 0.23, 0.26) + 0.15 * h01(h >> 12u);
    }}
    if (m < 2.5) {{ return TINT * 0.2; }}
    return vec3<f32>(0.04, 0.04, 0.05);
}}

fn emissive(m: f32, p: vec3<f32>) -> vec3<f32> {{
    if (m > 2.5) {{
        let h = cell_hash(vec2<i32>(floor(p.xz / CELL)));
        let fl = bitcast<u32>(i32(floor(p.y / 0.45 + 0.5)));
        let lit = step(0.55, h01(hash(h ^ (fl * 2654435761u))));
        return vec3<f32>(1.0, 0.75, 0.4) * (0.01 + 1.2 * lit);
    }}
    if (m > 1.5 && m < 2.5) {{ return TINT * 2.0; }}
    return vec3<f32>(0.0);
}}

fn fog(col: vec3<f32>, rd: vec3<f32>, t: f32) -> vec3<f32> {{
    return mix(col, sky(rd), 1.0 - exp(-0.00012 * t * t));
}}

fn shade(px: vec2<f32>) -> vec3<f32> {{
    let uv = vec2<f32>((px.x - 0.5 * RES.x) / RES.y, (0.5 * RES.y - px.y) / RES.y);
    let rd = normalize(fr.fwd.xyz * 1.5 + fr.right.xyz * uv.x + fr.up.xyz * uv.y);
    let ro = fr.pos.xyz;
    var t = 0.0;
    var m = -1.0;
    var glow = 0.0;
    for (var i = 0; i < PRIMARY_STEPS; i = i + 1) {{
        let h = map(ro + rd * t);
        glow = glow + 0.004 / (1.0 + 150.0 * h.z * h.z);
        if (h.x < 0.0015 * t) {{ m = h.y; break; }}
        t = t + h.x;
        if (t > 120.0) {{ break; }}
    }}
    if (m < 0.0) {{ return sky(rd) + TINT * glow; }}
    let p = ro + rd * t;
    let n = calc_normal(p);
    let dif = max(dot(n, SUN), 0.0) * soft_shadow(p + n * 0.02, SUN);
    let occ = ambient_occlusion(p, n);
    var col = albedo(m, p) * (occ * vec3<f32>(0.25, 0.27, 0.35) + dif * vec3<f32>(0.75, 0.45, 0.3) + orb_light(p, n))
        + emissive(m, p)
        + pow(max(dot(reflect(rd, n), SUN), 0.0), 48.0) * dif * 0.6;
    if (m < 1.5 || m > 2.5) {{
        // Reflections: the wet street (strong, long range) and the towers'
        // glass (weaker, shorter range).
        let street = m < 0.5;
        let fres = select(0.15, 0.5, street) * (0.3 + 0.7 * pow(1.0 - max(dot(n, -rd), 0.0), 4.0));
        let rmax = select(TOWER_REFLECT_DIST, 60.0, street);
        let rdir = reflect(rd, n);
        let rro = p + n * 0.03;
        var rt = 0.0;
        var rm = -1.0;
        for (var i = 0; i < REFLECT_STEPS; i = i + 1) {{
            let h = map(rro + rdir * rt);
            if (h.x < 0.001 * (rt + 1.0)) {{ rm = h.y; break; }}
            rt = rt + h.x;
            if (rt > rmax) {{ break; }}
        }}
        var rc = sky(rdir);
        if (rm >= 0.0) {{
            let rp = rro + rdir * rt;
            let rn = calc_normal(rp);
            rc = albedo(rm, rp) * (vec3<f32>(0.25, 0.27, 0.35) + max(dot(rn, SUN), 0.0) * vec3<f32>(0.75, 0.45, 0.3) + orb_light(rp, rn))
                + emissive(rm, rp);
            rc = fog(rc, rdir, rt);
        }}
        col = mix(col, rc, fres);
    }}
    return fog(col, rd, t) + TINT * glow;
}}

struct Out {{ @location(0) hist: vec4<f32>, @location(1) disp: vec4<f32> }};

@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> Out {{
    let ip = vec2<i32>(pos.xy);
    // Two-sample rotated-grid supersampling.
    let col = 0.5 * (shade(pos.xy + vec2<f32>(-0.25, 0.25)) + shade(pos.xy + vec2<f32>(0.25, -0.25)));
    let before = textureLoad(prev, ip, 0).rgb;
    let blended = mix(before, col, 0.6);
    let grain = f32(hash(u32(ip.x) * 2654435761u ^ hash(u32(ip.y) ^ fr.salt)) & 1023u);
    var o: Out;
    o.hist = vec4<f32>(blended, grain);
    let mapped = blended / (vec3<f32>(1.0) + blended);
    o.disp = vec4<f32>(mapped, 1.0);
    return o;
}}
"#,
        sun = v3(s.sun),
        tint = v3(s.tint),
        key = s.key,
        cell = wgsl_f32(CELL),
        primary = PRIMARY_STEPS,
        reflect = REFLECT_STEPS,
        shadow = SHADOW_STEPS,
        tower_reflect = wgsl_f32(TOWER_REFLECT_DIST),
        w = RENDER_WIDTH,
        h = RENDER_HEIGHT,
    )
}

/// CPU port of the shader, used for verification. Keep in lock-step with
/// the WGSL source generated by `shader`.
pub mod cpu {
    use super::{
        CELL, FrameParams, PRIMARY_STEPS, REFLECT_STEPS, RENDER_HEIGHT, RENDER_WIDTH, SHADOW_STEPS,
        Scene, TOWER_REFLECT_DIST,
    };

    type V3 = [f32; 3];

    pub(super) fn add(a: V3, b: V3) -> V3 {
        [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
    }
    pub(super) fn sub(a: V3, b: V3) -> V3 {
        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    }
    fn mul(a: V3, s: f32) -> V3 {
        [a[0] * s, a[1] * s, a[2] * s]
    }
    fn mulv(a: V3, b: V3) -> V3 {
        [a[0] * b[0], a[1] * b[1], a[2] * b[2]]
    }
    fn dot(a: V3, b: V3) -> f32 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }
    fn length(a: V3) -> f32 {
        dot(a, a).sqrt()
    }
    pub(super) fn normalize(a: V3) -> V3 {
        mul(a, 1.0 / length(a))
    }
    pub(super) fn cross(a: V3, b: V3) -> V3 {
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    }
    fn mix(a: V3, b: V3, t: f32) -> V3 {
        add(mul(a, 1.0 - t), mul(b, t))
    }
    fn fract(x: f32) -> f32 {
        x - x.floor()
    }
    fn reflect(i: V3, n: V3) -> V3 {
        sub(i, mul(n, 2.0 * dot(n, i)))
    }

    /// PCG hash, identical to the shader's.
    pub fn hash(x: u32) -> u32 {
        let v = x.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        let w = ((v >> ((v >> 28) + 4)) ^ v).wrapping_mul(277_803_737);
        (w >> 22) ^ w
    }
    fn h01(x: u32) -> f32 {
        (x & 0xffff) as f32 / 65535.0
    }

    /// Everything the shading code needs about the scene and the frame.
    struct Ctx<'a> {
        s: &'a Scene,
        time: f32,
    }

    impl Ctx<'_> {
        fn cell_hash(&self, cx: i32, cz: i32) -> u32 {
            hash((cx as u32).wrapping_mul(73_856_093) ^ hash((cz as u32) ^ self.s.key))
        }
        fn orb_y(&self, h: u32, height: f32) -> f32 {
            height
                + 1.3
                + 0.3
                    * (fract(self.time * (0.13 + 0.1 * h01(h >> 16)) + h01(h >> 8)) * 6.283_185_5)
                        .sin()
        }

        fn map(&self, p: V3) -> [f32; 3] {
            let bx = (p[0] / CELL - 0.5).floor() as i32;
            let bz = (p[2] / CELL - 0.5).floor() as i32;
            let mut res = [p[1], 0.0, 1e9];
            for j in 0..2 {
                for i in 0..2 {
                    let (cx, cz) = (bx + i, bz + j);
                    let h = self.cell_hash(cx, cz);
                    let centre = [(cx as f32 + 0.5) * CELL, (cz as f32 + 0.5) * CELL];
                    let q = [p[0] - centre[0], p[1], p[2] - centre[1]];
                    let height = tower_height(h);
                    let width = tower_width(h);
                    let bq = sub(
                        [q[0].abs(), (q[1] - height * 0.5).abs(), q[2].abs()],
                        [width + 0.06, height * 0.5 + 0.06, width + 0.06],
                    );
                    let bound = length([bq[0].max(0.0), bq[1].max(0.0), bq[2].max(0.0)]);
                    if bound < res[0] {
                        let t1 = sd_round_box(
                            sub(q, [0.0, height * 0.25, 0.0]),
                            [width, height * 0.25, width],
                            0.06,
                        );
                        let w2 = width * 0.72;
                        let t2 = sd_round_box(
                            sub(q, [0.0, height * 0.65, 0.0]),
                            [w2, height * 0.15, w2],
                            0.06,
                        );
                        let w3 = width * 0.45;
                        let t3 = sd_round_box(
                            sub(q, [0.0, height * 0.9, 0.0]),
                            [w3, height * 0.1, w3],
                            0.06,
                        );
                        let body = t1.min(t2.min(t3));
                        let fw = if t1 < t2.min(t3) {
                            width
                        } else if t2 < t3 {
                            w2
                        } else {
                            w3
                        } + 0.06;
                        let sp = fw / (fw / 0.4 + 0.5).floor().max(1.0);
                        let off = fw - 0.5 * sp;
                        let slabs = (rep(q[1], 0.45) - 0.05)
                            .min((rep(q[0] - off, sp) - 0.04).min(rep(q[2] - off, sp) - 0.04));
                        let roof_gap = (q[1] - height * 0.5)
                            .abs()
                            .min((q[1] - height * 0.8).abs().min((q[1] - height).abs()));
                        let groove = slabs.max(-(body + 0.05)).max(0.12 - roof_gap);
                        let tower = body.max(-groove);
                        if tower < res[0] {
                            res[0] = tower;
                            res[1] = if -groove > body { 3.0 } else { 1.0 };
                        }
                    }
                    let orb = length([q[0], p[1] - self.orb_y(h, height), q[2]]) - 0.35;
                    res[2] = res[2].min(orb);
                    if orb < res[0] {
                        res[0] = orb;
                        res[1] = 2.0;
                    }
                }
            }
            res[0] = res[0].min(4.0);
            res
        }

        fn calc_normal(&self, p: V3) -> V3 {
            let e = 0.002;
            let a = [e, -e, -e];
            let b = [-e, -e, e];
            let c = [-e, e, -e];
            let d = [e, e, e];
            let m = |o: V3| self.map(add(p, o))[0];
            normalize(add(add(mul(a, m(a)), mul(b, m(b))), add(mul(c, m(c)), mul(d, m(d)))))
        }

        fn soft_shadow(&self, ro: V3, rd: V3) -> f32 {
            let mut res: f32 = 1.0;
            let mut t: f32 = 0.05;
            for _ in 0..SHADOW_STEPS {
                let h = self.map(add(ro, mul(rd, t)))[0];
                res = res.min(10.0 * h / t);
                t += h.clamp(0.04, 0.8);
                if res < 0.005 || t > 24.0 {
                    break;
                }
            }
            res.clamp(0.0, 1.0)
        }

        fn ambient_occlusion(&self, p: V3, n: V3) -> f32 {
            let mut occ = 0.0;
            let mut sca = 1.0;
            for i in 0..5 {
                let hr = 0.04 + 0.14 * i as f32;
                let dd = self.map(add(p, mul(n, hr)))[0];
                occ += (hr - dd) * sca;
                sca *= 0.75;
            }
            (1.0 - 1.8 * occ).clamp(0.0, 1.0)
        }

        fn sky(&self, rd: V3) -> V3 {
            let k = rd[1].clamp(0.0, 1.0).sqrt();
            add(
                mix([0.42, 0.22, 0.2], [0.015, 0.02, 0.06], k),
                mul([0.9, 0.45, 0.2], dot(rd, self.s.sun).max(0.0).powf(32.0)),
            )
        }

        fn orb_light(&self, p: V3, n: V3) -> V3 {
            let bx = (p[0] / CELL - 0.5).floor() as i32;
            let bz = (p[2] / CELL - 0.5).floor() as i32;
            let mut acc = 0.0;
            for j in 0..2 {
                for i in 0..2 {
                    let (cx, cz) = (bx + i, bz + j);
                    let h = self.cell_hash(cx, cz);
                    let o = [
                        (cx as f32 + 0.5) * CELL,
                        self.orb_y(h, tower_height(h)),
                        (cz as f32 + 0.5) * CELL,
                    ];
                    let l = sub(o, p);
                    let d2 = dot(l, l);
                    acc += dot(n, mul(l, 1.0 / d2.sqrt())).max(0.0) * 3.0 / (1.0 + d2);
                }
            }
            mul(self.s.tint, acc)
        }

        fn albedo(&self, m: f32, p: V3) -> V3 {
            if m < 0.5 {
                let gx = (fract(p[0] / CELL) - 0.5).abs();
                let gz = (fract(p[2] / CELL) - 0.5).abs();
                let line = if gx.max(gz) >= 0.46 { 1.0 } else { 0.0 };
                return add([0.05, 0.05, 0.06], mul([0.3, 0.25, 0.15], line));
            }
            if m < 1.5 {
                let h = self.cell_hash((p[0] / CELL).floor() as i32, (p[2] / CELL).floor() as i32);
                let v = 0.15 * h01(h >> 12);
                return [0.22 + v, 0.23 + v, 0.26 + v];
            }
            if m < 2.5 {
                return mul(self.s.tint, 0.2);
            }
            [0.04, 0.04, 0.05]
        }

        fn emissive(&self, m: f32, p: V3) -> V3 {
            if m > 2.5 {
                let h = self.cell_hash((p[0] / CELL).floor() as i32, (p[2] / CELL).floor() as i32);
                let fl = (p[1] / 0.45 + 0.5).floor() as i32 as u32;
                let lit =
                    if h01(hash(h ^ fl.wrapping_mul(2_654_435_761))) >= 0.55 { 1.0 } else { 0.0 };
                return mul([1.0, 0.75, 0.4], 0.01 + 1.2 * lit);
            }
            if m > 1.5 && m < 2.5 {
                return mul(self.s.tint, 2.0);
            }
            [0.0; 3]
        }

        fn fog(&self, col: V3, rd: V3, t: f32) -> V3 {
            mix(col, self.sky(rd), 1.0 - (-0.00012 * t * t).exp())
        }

        fn lit(&self, alb: V3, light: V3, em: V3) -> V3 {
            add(mulv(alb, light), em)
        }

        fn shade(&self, f: &FrameParams, px: f32, py: f32) -> V3 {
            let (w, h) = (RENDER_WIDTH as f32, RENDER_HEIGHT as f32);
            let uv = ((px - 0.5 * w) / h, (0.5 * h - py) / h);
            let rd = normalize(add(add(mul(f.fwd, 1.5), mul(f.right, uv.0)), mul(f.up, uv.1)));
            let ro = f.pos;
            let sun = self.s.sun;
            let mut t = 0.0;
            let mut m = -1.0;
            let mut glow = 0.0;
            for _ in 0..PRIMARY_STEPS {
                let hm = self.map(add(ro, mul(rd, t)));
                glow += 0.004 / (1.0 + 150.0 * hm[2] * hm[2]);
                if hm[0] < 0.0015 * t {
                    m = hm[1];
                    break;
                }
                t += hm[0];
                if t > 120.0 {
                    break;
                }
            }
            if m < 0.0 {
                return add(self.sky(rd), mul(self.s.tint, glow));
            }
            let p = add(ro, mul(rd, t));
            let n = self.calc_normal(p);
            let dif = dot(n, sun).max(0.0) * self.soft_shadow(add(p, mul(n, 0.02)), sun);
            let occ = self.ambient_occlusion(p, n);
            let light = add(
                add(mul([0.25, 0.27, 0.35], occ), mul([0.75, 0.45, 0.3], dif)),
                self.orb_light(p, n),
            );
            let spec = dot(reflect(rd, n), sun).max(0.0).powf(48.0) * dif * 0.6;
            let mut col = add(self.lit(self.albedo(m, p), light, self.emissive(m, p)), [spec; 3]);
            if !(1.5..=2.5).contains(&m) {
                let street = m < 0.5;
                let fres = if street { 0.5 } else { 0.15 }
                    * (0.3 + 0.7 * (1.0 - dot(n, mul(rd, -1.0)).max(0.0)).powf(4.0));
                let rmax = if street { 60.0 } else { TOWER_REFLECT_DIST };
                let rdir = reflect(rd, n);
                let rro = add(p, mul(n, 0.03));
                let mut rt = 0.0;
                let mut rm = -1.0;
                for _ in 0..REFLECT_STEPS {
                    let hm = self.map(add(rro, mul(rdir, rt)));
                    if hm[0] < 0.001 * (rt + 1.0) {
                        rm = hm[1];
                        break;
                    }
                    rt += hm[0];
                    if rt > rmax {
                        break;
                    }
                }
                let mut rc = self.sky(rdir);
                if rm >= 0.0 {
                    let rp = add(rro, mul(rdir, rt));
                    let rn = self.calc_normal(rp);
                    let rlight = add(
                        add([0.25, 0.27, 0.35], mul([0.75, 0.45, 0.3], dot(rn, sun).max(0.0))),
                        self.orb_light(rp, rn),
                    );
                    rc = self.lit(self.albedo(rm, rp), rlight, self.emissive(rm, rp));
                    rc = self.fog(rc, rdir, rt);
                }
                col = mix(col, rc, fres);
            }
            add(self.fog(col, rd, t), mul(self.s.tint, glow))
        }
    }

    fn tower_height(h: u32) -> f32 {
        2.0 + 6.0 * h01(h)
    }
    fn tower_width(h: u32) -> f32 {
        1.3 + 0.4 * h01(h >> 4)
    }
    fn rep(x: f32, s: f32) -> f32 {
        (x - s * (x / s + 0.5).floor()).abs()
    }
    fn sd_round_box(p: V3, b: V3, r: f32) -> f32 {
        let q = sub([p[0].abs(), p[1].abs(), p[2].abs()], b);
        length([q[0].max(0.0), q[1].max(0.0), q[2].max(0.0)]) + q[0].max(q[1].max(q[2])).min(0.0)
            - r
    }

    /// Shades the pixel whose centre is at (`px`, `py`), with the shader's
    /// two-sample supersampling.
    pub fn shade(s: &Scene, f: &FrameParams, px: f32, py: f32) -> V3 {
        let c = Ctx { s, time: f.time };
        let a = c.shade(f, px - 0.25, py + 0.25);
        let b = c.shade(f, px + 0.25, py - 0.25);
        mul(add(a, b), 0.5)
    }

    /// The per-pixel hash stored in the history alpha channel.
    pub fn grain(x: u32, y: u32, salt: u32) -> f32 {
        (hash(x.wrapping_mul(2_654_435_761) ^ hash(y ^ salt)) & 1023) as f32
    }
}

struct State {
    pipeline: wgpu::RenderPipeline,
    uniforms: wgpu::Buffer,
    /// `binds[i]` reads `hist[i]` (and writes the other one).
    binds: [wgpu::BindGroup; 2],
    hist: [wgpu::Texture; 2],
    hist_views: [wgpu::TextureView; 2],
    snapshot: wgpu::Texture,
    _display: wgpu::Texture,
    display_view: wgpu::TextureView,
    /// Horizontal bands each frame is submitted in (1 on fast GPUs).
    bands: u32,
}

impl State {
    /// Renders frame `f` from history `cur` into the other one, in `bands`
    /// submissions.
    fn draw(&self, ctx: &GpuCtx, cur: usize, f: u32, bands: u32) -> Result<(), String> {
        // Bands together cover every pixel, so there is nothing to clear.
        let load =
            if bands == 1 { wgpu::LoadOp::Clear(wgpu::Color::BLACK) } else { wgpu::LoadOp::Load };
        let target = |view| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
            })
        };
        for b in 0..bands {
            let mut enc = ctx.encoder();
            {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    color_attachments: &[
                        target(&self.hist_views[1 - cur]),
                        target(&self.display_view),
                    ],
                    ..Default::default()
                });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &self.binds[cur], &[(f as u64 * SLOT) as u32]);
                if bands > 1 {
                    let y = RENDER_HEIGHT * b / bands;
                    let end = RENDER_HEIGHT * (b + 1) / bands;
                    pass.set_scissor_rect(0, y, RENDER_WIDTH, end - y);
                }
                pass.draw(0..3, 0..1);
            }
            ctx.queue.submit([enc.finish()]);
            if bands > 1 {
                ctx.wait()?;
            }
        }
        Ok(())
    }
}

/// The raymarched-scene render test.
pub struct Raymarch {
    ctx: Arc<GpuCtx>,
    st: Option<State>,
    scene: Option<Scene>,
    rng: Rng,
    /// Index of the history texture holding the latest frame.
    cur: usize,
    /// Animation time of the next frame.
    time: f32,
    frames: Vec<FrameParams>,
    start_cur: usize,
}

impl Raymarch {
    /// Creates the test (GPU resources are created in `setup`).
    pub fn new(ctx: Arc<GpuCtx>) -> Self {
        Self {
            ctx,
            st: None,
            scene: None,
            rng: Rng::new(0),
            cur: 0,
            time: 0.0,
            frames: Vec::new(),
            start_cur: 0,
        }
    }
}

impl Benchmark for Raymarch {
    fn info(&self) -> BenchInfo {
        BenchInfo {
            id: "gpu.raymarch".into(),
            name: "Raymarched scene".into(),
            group: Group::Gpu,
            unit: Unit::PerSec("FPS"),
        }
    }

    fn setup(&mut self, rng: &mut Rng) -> Result<(), SetupError> {
        self.rng = rng.fork();
        let scene = Scene::random(rng);
        self.time = rng.range_f64(0.0, 200.0) as f32;
        let ctx = &self.ctx;
        let d = &ctx.device;

        let module = ctx.module(&shader(&scene));
        let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new((UNIFORM_FLOATS * 4) as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("raymarch"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(HIST_FMT.into()), Some(DISP_FMT.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        let uniforms = d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: SLOT * FRAMES as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let hist = [ctx.render_target(HIST_FMT), ctx.render_target(HIST_FMT)];
        let hist_views =
            [hist[0].create_view(&Default::default()), hist[1].create_view(&Default::default())];
        let bind = |i: usize| {
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &uniforms,
                            offset: 0,
                            size: wgpu::BufferSize::new((UNIFORM_FLOATS * 4) as u64),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&hist_views[i]),
                    },
                ],
            })
        };
        let binds = [bind(0), bind(1)];
        let snapshot = ctx.render_target(HIST_FMT);
        let display = ctx.render_target(DISP_FMT);
        let display_view = display.create_view(&Default::default());

        // Start from a black history.
        let mut enc = ctx.encoder();
        for v in &hist_views {
            enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: v,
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
        ctx.submit_and_wait(enc).map_err(SetupError::Failed)?;

        let mut st = State {
            pipeline,
            uniforms,
            binds,
            hist,
            hist_views,
            snapshot,
            _display: display,
            display_view,
            bands: 1,
        };
        // Time one frame in small bands. The first timed frame overwrites it.
        let floats = FrameParams::at(self.time, 0).to_floats();
        ctx.queue.write_buffer(&st.uniforms, 0, bytemuck::cast_slice(&floats));
        let start = Instant::now();
        st.draw(ctx, 0, 0, MAX_PIECES).map_err(SetupError::Failed)?;
        st.bands = pieces_for(start.elapsed().as_secs_f64());

        ctx.publish_preview("Raymarched scene", Some(st.display_view.clone()));
        self.st = Some(st);
        self.scene = Some(scene);
        self.cur = 0;
        Ok(())
    }

    fn prepare(&mut self, seed: u64) -> Result<(), String> {
        let st = self.st.as_ref().expect("setup");
        let salt = (seed >> 32) as u32;
        // Animation continues smoothly across iterations; the salt changes.
        self.frames =
            (0..FRAMES).map(|i| FrameParams::at(self.time + i as f32 * FPS_TIME, salt)).collect();
        self.time += FRAMES as f32 * FPS_TIME;
        let mut data = vec![0u8; (SLOT * FRAMES as u64) as usize];
        for (i, f) in self.frames.iter().enumerate() {
            let floats = f.to_floats();
            let off = i * SLOT as usize;
            data[off..off + UNIFORM_FLOATS * 4].copy_from_slice(bytemuck::cast_slice(&floats));
        }
        self.ctx.queue.write_buffer(&st.uniforms, 0, &data);
        // Snapshot the starting history for verification.
        let mut enc = self.ctx.encoder();
        self.ctx.copy_texture(&mut enc, &st.hist[self.cur], &st.snapshot);
        self.start_cur = self.cur;
        self.ctx.submit_and_wait(enc)
    }

    fn run(&mut self) -> Result<(), String> {
        let st = self.st.as_ref().expect("setup");
        for f in 0..FRAMES {
            // One submission per frame, like a real renderer (more only on
            // GPUs too slow for that).
            st.draw(&self.ctx, self.cur, f, st.bands)?;
            self.cur = 1 - self.cur;
            self.ctx.frame_rendered();
        }
        self.ctx.wait()
    }

    fn verify(&mut self) -> Result<(), String> {
        let st = self.st.as_ref().expect("setup");
        let scene = self.scene.expect("setup");
        let start = self.ctx.read_texture(&st.snapshot, 8)?;
        let end = self.ctx.read_texture(&st.hist[self.cur], 8)?;
        let texel = |buf: &[u8], x: u32, y: u32| -> [f32; 4] {
            let o = ((y * RENDER_WIDTH + x) * 8) as usize;
            std::array::from_fn(|c| {
                f16_to_f32(u16::from_le_bytes([buf[o + 2 * c], buf[o + 2 * c + 1]]))
            })
        };
        let salt = self.frames.last().map_or(0, |f| f.salt);
        let mut matches = 0;
        for _ in 0..VERIFY_PIXELS {
            let x = self.rng.below(RENDER_WIDTH as u64) as u32;
            let y = self.rng.below(RENDER_HEIGHT as u64) as u32;
            let mut col = {
                let t = texel(&start, x, y);
                [t[0], t[1], t[2]]
            };
            for f in &self.frames {
                let c = cpu::shade(&scene, f, x as f32 + 0.5, y as f32 + 0.5);
                for k in 0..3 {
                    col[k] = col[k] * 0.4 + c[k] * 0.6;
                }
            }
            let got = texel(&end, x, y);
            if got[3] != cpu::grain(x, y, salt) {
                return Err(format!(
                    "pixel ({x},{y}) was not rendered at full resolution for the final frame"
                ));
            }
            if (0..3).all(|k| (got[k] - col[k]).abs() <= 0.08 * (1.0 + col[k].abs())) {
                matches += 1;
            }
        }
        let frac = matches as f64 / VERIFY_PIXELS as f64;
        if frac < 0.85 {
            return Err(format!(
                "only {:.0}% of sampled pixels match the CPU reference (need 85%)",
                frac * 100.0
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

impl Drop for Raymarch {
    fn drop(&mut self) {
        if self.st.is_some() {
            self.ctx.publish_preview("", None);
        }
    }
}
