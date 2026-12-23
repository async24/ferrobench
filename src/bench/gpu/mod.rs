//! GPU benchmarks via [wgpu](https://wgpu.rs), which runs on Vulkan, Metal,
//! DirectX 12 and OpenGL, so the same code covers AMD, NVIDIA, Intel, Apple
//! and mobile GPUs.
//!
//! | Test | What it measures | Unit |
//! |---|---|---|
//! | FMA compute | 8 independent `vec4<f32>` fused-multiply-add chains per invocation | GFLOPS |
//! | VRAM bandwidth | streaming read+write of two 128 MiB buffers in a compute shader | MB/s |
//! | Host↔device transfer | upload 64 MiB, copy into a mappable buffer, read it back | MB/s |
//! | Raymarched scene ([`raymarch`]) | 1920×1080 procedural SDF scene with shadows and temporal blending | FPS |
//! | Particle storm ([`particles`]) | 2^20 particles: compute physics, additive point rendering with trails | FPS |
//!
//! The two render tests draw into an offscreen 1920×1080 target, so their
//! results do not depend on a window, vsync or the compositor. They publish
//! that target through [`GpuCtx::preview`] so a front-end can show the frames
//! live, as `ferrobench-gui` does.
//!
//! ## Anti-gaming
//!
//! * **Shaders are generated at run time** with constants derived from the
//!   run's seed baked into the source. The shader text and its hash differ
//!   on every run, so a driver cannot recognise "the benchmark shader" and
//!   swap in a hand-tuned replacement.
//! * Loop counts and salts come from a uniform buffer, so the compiler
//!   cannot fold the work into constants.
//! * **Results are checked on the CPU.** FMA outputs are recomputed in f64
//!   for randomly chosen invocations; bandwidth output is recomputed for
//!   random elements; transferred data is compared byte for byte. The FMA
//!   constants are chosen so the result depends strongly on the iteration
//!   count, so skipped iterations are detected.

use std::borrow::Cow;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use wgpu::util::DeviceExt;

use crate::harness::{BenchInfo, Benchmark, Group, SetupError, Unit};
use crate::rng::Rng;

pub mod particles;
pub mod raymarch;

/// Width of the offscreen render target used by the render tests.
pub const RENDER_WIDTH: u32 = 1920;
/// Height of the offscreen render target used by the render tests.
pub const RENDER_HEIGHT: u32 = 1080;

/// The frame a render test is currently drawing, for live display.
#[derive(Clone, Debug, Default)]
pub struct Preview {
    /// Incremented whenever `view` is replaced, so a front-end knows when to
    /// re-register the texture.
    pub generation: u64,
    /// The `Rgba8UnormSrgb` display target (`None` when no render test is
    /// running).
    pub view: Option<wgpu::TextureView>,
    /// Name of the test drawing into it.
    pub label: String,
    /// Frames rendered so far by the current test (warm-up included).
    pub frames: u64,
}

/// A wgpu device shared by all GPU tests.
pub struct GpuCtx {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    info: wgpu::AdapterInfo,
    pub(crate) limits: wgpu::Limits,
    pub(crate) downlevel: wgpu::DownlevelFlags,
    pub(crate) features: wgpu::Features,
    preview: Mutex<Preview>,
    longest_wait_ns: AtomicU64,
}

impl GpuCtx {
    /// Wraps a device someone else opened (e.g. the GUI's), so the
    /// benchmarks and the display share one GPU device. The device should
    /// have been requested with the adapter's full limits.
    pub fn from_shared(adapter: &wgpu::Adapter, device: wgpu::Device, queue: wgpu::Queue) -> Self {
        Self {
            features: device.features(),
            device,
            queue,
            info: adapter.get_info(),
            limits: adapter.limits(),
            downlevel: adapter.get_downlevel_capabilities().flags,
            preview: Mutex::new(Preview::default()),
            longest_wait_ns: AtomicU64::new(0),
        }
    }

    /// The device limits to request so every GPU test can run: the
    /// adapter's own limits.
    pub fn required_limits(adapter: &wgpu::Adapter) -> wgpu::Limits {
        adapter.limits()
    }

    /// The optional device features the GPU tests use, where the adapter
    /// has them (tests that need a missing one report themselves as
    /// unsupported).
    pub fn required_features(adapter: &wgpu::Adapter) -> wgpu::Features {
        adapter.features() & wgpu::Features::FLOAT32_BLENDABLE
    }

    /// Opens `adapter` with everything the GPU tests can use.
    pub async fn open_device(
        adapter: &wgpu::Adapter,
    ) -> Result<(wgpu::Device, wgpu::Queue), wgpu::RequestDeviceError> {
        let desc = wgpu::DeviceDescriptor {
            label: Some("ferrobench"),
            required_limits: Self::required_limits(adapter),
            required_features: Self::required_features(adapter),
            ..Default::default()
        };
        #[cfg(not(target_vendor = "apple"))]
        if Self::has_unreported_float_blending(adapter) {
            let desc = wgpu::DeviceDescriptor {
                required_features: desc.required_features | wgpu::Features::FLOAT32_BLENDABLE,
                ..desc.clone()
            };
            // SAFETY: the device is opened from this adapter's own handle,
            // and the driver supports every requested feature: the adapter
            // reports all but float blending, which was checked above.
            unsafe {
                let open = adapter.as_hal::<wgpu::hal::api::Gles>().map(|a| {
                    wgpu::hal::Adapter::open(
                        &*a,
                        desc.required_features,
                        &desc.required_limits,
                        &desc.memory_hints,
                    )
                });
                if let Some(Ok(open)) = open {
                    return adapter.create_device_from_hal(open, &desc);
                }
            }
        }
        adapter.request_device(&desc).await
    }

    /// Whether the GPU can blend 32-bit float targets although wgpu does not
    /// say so. wgpu never reports `FLOAT32_BLENDABLE` on OpenGL, but desktop
    /// OpenGL has required it of every renderable float format since 3.0.
    /// (OpenGL ES needs an extension for it, so ES is left alone.)
    pub fn has_unreported_float_blending(adapter: &wgpu::Adapter) -> bool {
        let info = adapter.get_info();
        info.backend == wgpu::Backend::Gl
            && !info.driver_info.contains("OpenGL ES")
            && !adapter.features().contains(wgpu::Features::FLOAT32_BLENDABLE)
            && adapter
                .get_texture_format_features(wgpu::TextureFormat::Rgba32Float)
                .allowed_usages
                .contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
    }

    /// Pretends vertex shaders cannot read storage buffers, as on some old
    /// GPUs, so the fallback can be tested on any GPU.
    #[doc(hidden)]
    pub fn without_vertex_storage(mut self) -> Self {
        self.downlevel -= wgpu::DownlevelFlags::VERTEX_STORAGE;
        self
    }

    /// A snapshot of the current preview frame.
    pub fn preview(&self) -> Preview {
        self.preview.lock().map(|p| p.clone()).unwrap_or_default()
    }

    pub(crate) fn publish_preview(&self, label: &str, view: Option<wgpu::TextureView>) {
        if let Ok(mut p) = self.preview.lock() {
            p.generation += 1;
            p.view = view;
            p.label = label.to_string();
            p.frames = 0;
        }
    }

    pub(crate) fn frame_rendered(&self) {
        if let Ok(mut p) = self.preview.lock() {
            p.frames += 1;
        }
    }

    /// Opens the highest-performance adapter available.
    pub fn new() -> Result<Self, String> {
        let attempt = std::panic::catch_unwind(|| {
            pollster::block_on(async {
                let instance = wgpu::Instance::default();
                let adapter = instance
                    .request_adapter(&wgpu::RequestAdapterOptions {
                        power_preference: wgpu::PowerPreference::HighPerformance,
                        ..Default::default()
                    })
                    .await
                    .map_err(|e| format!("no GPU adapter: {e}"))?;
                let limits = adapter.limits();
                let info = adapter.get_info();
                let downlevel = adapter.get_downlevel_capabilities().flags;
                let (device, queue) = GpuCtx::open_device(&adapter)
                    .await
                    .map_err(|e| format!("cannot open GPU device: {e}"))?;
                Ok(GpuCtx {
                    features: device.features(),
                    device,
                    queue,
                    info,
                    limits,
                    downlevel,
                    preview: Mutex::new(Preview::default()),
                    longest_wait_ns: AtomicU64::new(0),
                })
            })
        });
        attempt.unwrap_or_else(|_| Err("GPU initialisation panicked".into()))
    }

    /// Adapter description, e.g. `AMD Radeon RX 6600 (Vulkan)`.
    pub fn name(&self) -> String {
        format!("{} ({:?})", self.info.name, self.info.backend)
    }

    pub(crate) fn is_software(&self) -> bool {
        self.info.device_type == wgpu::DeviceType::Cpu
    }

    pub(crate) fn wait(&self) -> Result<(), String> {
        let start = Instant::now();
        let result = self
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .map(|_| ())
            .map_err(|e| format!("GPU poll failed: {e}"));
        self.longest_wait_ns.fetch_max(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        result
    }

    /// The longest single wait for the GPU so far: an upper bound on how
    /// long one job has kept it busy (operating systems reset a GPU that
    /// is stuck on one job).
    pub fn longest_wait(&self) -> Duration {
        Duration::from_nanos(self.longest_wait_ns.load(Ordering::Relaxed))
    }

    pub(crate) fn submit_and_wait(&self, enc: wgpu::CommandEncoder) -> Result<(), String> {
        self.queue.submit([enc.finish()]);
        self.wait()
    }

    pub(crate) fn storage_buffer(&self, size: u64, extra: wgpu::BufferUsages) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::STORAGE | extra,
            mapped_at_creation: false,
        })
    }

    pub(crate) fn uniform(&self, words: [u32; 4]) -> wgpu::Buffer {
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&words),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        })
    }

    pub(crate) fn pipeline(&self, src: String) -> wgpu::ComputePipeline {
        let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(src)),
        });
        self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        })
    }

    pub(crate) fn bind(
        &self,
        p: &wgpu::ComputePipeline,
        bufs: &[&wgpu::Buffer],
    ) -> wgpu::BindGroup {
        let layout = p.get_bind_group_layout(0);
        let entries: Vec<wgpu::BindGroupEntry> = bufs
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &entries,
        })
    }

    pub(crate) fn dispatch(
        &self,
        enc: &mut wgpu::CommandEncoder,
        p: &wgpu::ComputePipeline,
        bg: &wgpu::BindGroup,
        groups: u32,
    ) {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(p);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(groups, 1, 1);
    }

    pub(crate) fn encoder(&self) -> wgpu::CommandEncoder {
        self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None })
    }

    /// Maps `staging` (MAP_READ) and copies its contents into `out`.
    pub(crate) fn read_staging(
        &self,
        staging: &wgpu::Buffer,
        out: &mut [u8],
    ) -> Result<(), String> {
        let slice = staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.wait()?;
        rx.recv()
            .map_err(|_| "map callback dropped".to_string())?
            .map_err(|e| format!("buffer map failed: {e}"))?;
        {
            let view = slice.get_mapped_range().map_err(|e| format!("mapped range: {e}"))?;
            out.copy_from_slice(&view);
        }
        staging.unmap();
        Ok(())
    }

    /// Copies `src` to a fresh staging buffer and reads it back.
    pub(crate) fn read_buffer(&self, src: &wgpu::Buffer, size: u64) -> Result<Vec<u8>, String> {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.encoder();
        enc.copy_buffer_to_buffer(src, 0, &staging, 0, size);
        self.submit_and_wait(enc)?;
        let mut out = vec![0u8; size as usize];
        self.read_staging(&staging, &mut out)?;
        Ok(out)
    }
}

/// Vertex shader drawing one triangle that covers the whole viewport
/// (`draw(0..3, 0..1)`), shared by the render tests.
pub(crate) const FULLSCREEN_VS: &str = r#"
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    return vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
}
"#;

/// Converts an IEEE 754 half-precision value to f32.
pub(crate) fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = match (exp, man) {
        (0, 0) => sign,
        (0, m) => {
            // Subnormal: normalise.
            let shift = m.leading_zeros() - 21;
            let m = (m << shift) & 0x3ff;
            sign | ((113 - shift) << 23) | (m << 13)
        }
        (31, 0) => sign | 0x7f80_0000,
        (31, m) => sign | 0x7f80_0000 | (m << 13),
        (e, m) => sign | ((e + 112) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

impl GpuCtx {
    /// Creates a 2D render target at the render resolution.
    pub(crate) fn render_target(&self, format: wgpu::TextureFormat) -> wgpu::Texture {
        self.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: RENDER_WIDTH,
                height: RENDER_HEIGHT,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    }

    /// Copies a whole render-resolution texture (`bytes_per_pixel` must
    /// make a row a multiple of 256 bytes, true for 4 and 8 at 1920 wide)
    /// into host memory.
    pub(crate) fn read_texture(
        &self,
        tex: &wgpu::Texture,
        bytes_per_pixel: u32,
    ) -> Result<Vec<u8>, String> {
        let row = RENDER_WIDTH * bytes_per_pixel;
        debug_assert_eq!(row % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT, 0);
        let size = (row * RENDER_HEIGHT) as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.encoder();
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(RENDER_HEIGHT),
                },
            },
            wgpu::Extent3d { width: RENDER_WIDTH, height: RENDER_HEIGHT, depth_or_array_layers: 1 },
        );
        self.submit_and_wait(enc)?;
        let mut out = vec![0u8; size as usize];
        self.read_staging(&staging, &mut out)?;
        Ok(out)
    }

    /// Copies one texture to another of the same size and format.
    pub(crate) fn copy_texture(
        &self,
        enc: &mut wgpu::CommandEncoder,
        src: &wgpu::Texture,
        dst: &wgpu::Texture,
    ) {
        enc.copy_texture_to_texture(
            src.as_image_copy(),
            dst.as_image_copy(),
            wgpu::Extent3d { width: RENDER_WIDTH, height: RENDER_HEIGHT, depth_or_array_layers: 1 },
        );
    }

    /// Compiles a WGSL module.
    pub(crate) fn module(&self, src: &str) -> wgpu::ShaderModule {
        self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(src.to_string())),
        })
    }
}

/// Formats an f32 as a WGSL literal that parses back to the exact same
/// value (Rust's `{:?}` is shortest-round-trip).
pub(crate) fn wgsl_f32(v: f32) -> String {
    let s = format!("{v:?}");
    if s.contains('.') || s.contains('e') { format!("{s}f") } else { format!("{s}.0f") }
}

/// Most pieces one GPU job is split into.
pub(crate) const MAX_PIECES: u32 = 64;

/// How many submissions to split a job into, given its estimated duration.
///
/// Operating systems reset a GPU that is stuck on one job for too long
/// (from about 0.6 s in Linux's Intel driver, 2 s on Windows). Slow GPUs
/// need seconds for some of these workloads, so there the job is submitted
/// in pieces of about 50 ms. The total work is the same. GPUs that finish
/// well within the limit get one piece, so splitting never affects them.
///
/// Always a power of two, at most [`MAX_PIECES`].
pub(crate) fn pieces_for(full_secs: f64) -> u32 {
    const SINGLE_JOB_SECS: f64 = 0.3;
    const PIECE_SECS: f64 = 0.05;
    if full_secs <= SINGLE_JOB_SECS {
        return 1;
    }
    let wanted = (full_secs / PIECE_SECS).ceil().min(MAX_PIECES as f64) as u32;
    wanted.next_power_of_two()
}

const WG: u32 = 256;

// --------------------------------------------------------------------------
// FMA compute throughput
// --------------------------------------------------------------------------

const FMA_INVOCATIONS: u32 = 1 << 20;
const FMA_ITERS: u32 = 8192;
const FMA_CHAINS: usize = 8;

struct FmaState {
    pipeline: wgpu::ComputePipeline,
    /// One bind group per submission, each covering an equal slice of the
    /// input and output (a single one covering everything on fast GPUs).
    binds: Vec<wgpu::BindGroup>,
    params: wgpu::Buffer,
    output: wgpu::Buffer,
    input: Vec<f32>,
    a: [[f32; 4]; FMA_CHAINS],
    b: [[f32; 4]; FMA_CHAINS],
}

/// FMA throughput test.
pub struct GpuFma {
    ctx: Arc<GpuCtx>,
    st: Option<FmaState>,
    salt: u32,
    rng: Rng,
}

impl GpuFma {
    fn shader(a: &[[f32; 4]; FMA_CHAINS], b: &[[f32; 4]; FMA_CHAINS]) -> String {
        let mut consts = String::new();
        let v4 = |x: &[f32; 4]| {
            format!(
                "vec4<f32>({}, {}, {}, {})",
                wgsl_f32(x[0]),
                wgsl_f32(x[1]),
                wgsl_f32(x[2]),
                wgsl_f32(x[3])
            )
        };
        for c in 0..FMA_CHAINS {
            consts.push_str(&format!("const A{c} = {};\nconst B{c} = {};\n", v4(&a[c]), v4(&b[c])));
        }
        let init: String = (0..FMA_CHAINS)
            .map(|c| format!("    var x{c} = base + vec4<f32>({});\n", wgsl_f32(c as f32 * 0.125)))
            .collect();
        let body: String =
            (0..FMA_CHAINS).map(|c| format!("        x{c} = fma(x{c}, A{c}, B{c});\n")).collect();
        let sum: Vec<String> = (0..FMA_CHAINS).map(|c| format!("x{c}")).collect();
        format!(
            r#"
struct Params {{ iters: u32, salt: u32, pad0: u32, pad1: u32 }};
@group(0) @binding(0) var<storage, read> inp: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> outp: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> params: Params;
{consts}
@compute @workgroup_size({WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i >= arrayLength(&outp)) {{ return; }}
    let base = inp[i] + vec4<f32>(f32(params.salt & 1023u) * 0.0009765625);
{init}
    for (var k: u32 = 0u; k < params.iters; k = k + 1u) {{
{body}    }}
    outp[i] = {sum};
}}
"#,
            sum = sum.join(" + ")
        )
    }
}

impl Benchmark for GpuFma {
    fn info(&self) -> BenchInfo {
        BenchInfo {
            id: "gpu.fma".into(),
            name: "FMA compute".into(),
            group: Group::Gpu,
            unit: Unit::Gflops,
        }
    }

    fn setup(&mut self, rng: &mut Rng) -> Result<(), SetupError> {
        self.rng = rng.fork();
        let mut a = [[0f32; 4]; FMA_CHAINS];
        let mut b = [[0f32; 4]; FMA_CHAINS];
        for c in 0..FMA_CHAINS {
            for l in 0..4 {
                // A close to 1 so the result still depends strongly on the
                // iteration count after 8192 steps (A^8192 in [0.44, 0.85]).
                let av = rng.range_f64(0.99990, 0.99998) as f32;
                let fixed_point = rng.range_f64(2.0, 10.0);
                a[c][l] = av;
                b[c][l] = (fixed_point * (1.0 - av as f64)) as f32;
            }
        }
        let n = FMA_INVOCATIONS as usize * 4;
        let input: Vec<f32> = (0..n).map(|_| rng.next_f64() as f32).collect();
        let ctx = &self.ctx;
        let pipeline = ctx.pipeline(Self::shader(&a, &b));
        let inbuf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&input),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let output = ctx.storage_buffer((n * 4) as u64, wgpu::BufferUsages::COPY_SRC);
        let params = ctx.uniform([FMA_ITERS, 0, 0, 0]);
        let slices = |pieces: u32| -> Vec<wgpu::BindGroup> {
            let layout = pipeline.get_bind_group_layout(0);
            let len = (n * 4) as u64 / pieces as u64;
            (0..pieces as u64)
                .map(|i| {
                    let slice = |buffer| {
                        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer,
                            offset: i * len,
                            size: wgpu::BufferSize::new(len),
                        })
                    };
                    ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &layout,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: slice(&inbuf) },
                            wgpu::BindGroupEntry { binding: 1, resource: slice(&output) },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: params.as_entire_binding(),
                            },
                        ],
                    })
                })
                .collect()
        };
        // Time a few small slices (the first only wakes the GPU up).
        let probe = slices(MAX_PIECES);
        let mut start = Instant::now();
        for (i, bind) in probe[..5].iter().enumerate() {
            if i == 1 {
                start = Instant::now();
            }
            let mut enc = ctx.encoder();
            ctx.dispatch(&mut enc, &pipeline, bind, FMA_INVOCATIONS / WG / MAX_PIECES);
            ctx.submit_and_wait(enc).map_err(SetupError::Failed)?;
        }
        let full = start.elapsed().as_secs_f64() / 4.0 * MAX_PIECES as f64;
        let binds = slices(pieces_for(full));
        self.st = Some(FmaState { pipeline, binds, params, output, input, a, b });
        Ok(())
    }

    fn prepare(&mut self, seed: u64) -> Result<(), String> {
        self.salt = (seed >> 32) as u32;
        let st = self.st.as_ref().expect("setup");
        self.ctx.queue.write_buffer(
            &st.params,
            0,
            bytemuck::cast_slice(&[FMA_ITERS, self.salt, 0, 0]),
        );
        self.ctx.queue.submit([]);
        self.ctx.wait()
    }

    fn run(&mut self) -> Result<(), String> {
        let st = self.st.as_ref().expect("setup");
        let groups = FMA_INVOCATIONS / WG / st.binds.len() as u32;
        for bind in &st.binds {
            let mut enc = self.ctx.encoder();
            self.ctx.dispatch(&mut enc, &st.pipeline, bind, groups);
            self.ctx.submit_and_wait(enc)?;
        }
        Ok(())
    }

    fn verify(&mut self) -> Result<(), String> {
        let st = self.st.as_ref().expect("setup");
        let bytes = self.ctx.read_buffer(&st.output, FMA_INVOCATIONS as u64 * 16)?;
        let out: &[f32] = bytemuck::cast_slice(&bytes);
        let salt_add = (self.salt & 1023) as f32 * 0.000_976_562_5;
        for _ in 0..256 {
            let i = self.rng.below(FMA_INVOCATIONS as u64) as usize;
            for l in 0..4 {
                let base = st.input[i * 4 + l] + salt_add;
                let mut sum = 0f64;
                for c in 0..FMA_CHAINS {
                    let mut x = (base + c as f32 * 0.125) as f64;
                    let (a, b) = (st.a[c][l] as f64, st.b[c][l] as f64);
                    for _ in 0..FMA_ITERS {
                        x = x * a + b;
                    }
                    sum += x;
                }
                let got = out[i * 4 + l] as f64;
                if !got.is_finite() || (got - sum).abs() > 1e-2 * sum.abs() {
                    return Err(format!("invocation {i} lane {l}: GPU {got}, CPU reference {sum}"));
                }
            }
        }
        Ok(())
    }

    fn work_per_run(&self) -> f64 {
        FMA_INVOCATIONS as f64 * FMA_ITERS as f64 * FMA_CHAINS as f64 * 4.0 * 2.0
    }

    fn notes(&self) -> Vec<String> {
        software_note(&self.ctx)
    }
}

pub(crate) fn software_note(ctx: &GpuCtx) -> Vec<String> {
    if ctx.is_software() {
        vec![format!("adapter '{}' is a software renderer, not a GPU", ctx.info.name)]
    } else {
        Vec::new()
    }
}

// --------------------------------------------------------------------------
// VRAM bandwidth
// --------------------------------------------------------------------------

const BW_TARGET: u64 = 128 << 20;
const BW_PASSES: usize = 32; // must be even

struct BwState {
    pipeline: wgpu::ComputePipeline,
    ab: wgpu::BindGroup,
    ba: wgpu::BindGroup,
    params: wgpu::Buffer,
    pristine: wgpu::Buffer,
    a: wgpu::Buffer,
    initial: Vec<u32>,
    mul: [u32; 4],
    size: u64,
    /// Passes per submission (all of them on fast GPUs).
    batch: usize,
}

impl BwState {
    /// Runs passes `from..to` as one submission and waits for it.
    fn passes(&self, ctx: &GpuCtx, from: usize, to: usize) -> Result<(), String> {
        let groups = (self.size / 16 / WG as u64) as u32;
        let mut enc = ctx.encoder();
        for p in from..to {
            let bg = if p % 2 == 0 { &self.ab } else { &self.ba };
            ctx.dispatch(&mut enc, &self.pipeline, bg, groups);
        }
        ctx.submit_and_wait(enc)
    }
}

/// VRAM bandwidth test (ping-pong between two buffers).
pub struct GpuBandwidth {
    ctx: Arc<GpuCtx>,
    st: Option<BwState>,
    salt: u32,
    rng: Rng,
}

impl GpuBandwidth {
    fn elems(&self) -> u64 {
        self.st.as_ref().map_or(0, |s| s.size / 16)
    }
}

impl Benchmark for GpuBandwidth {
    fn info(&self) -> BenchInfo {
        BenchInfo {
            id: "gpu.bandwidth".into(),
            name: "VRAM bandwidth".into(),
            group: Group::Gpu,
            unit: Unit::MegabytesPerSec,
        }
    }

    fn setup(&mut self, rng: &mut Rng) -> Result<(), SetupError> {
        self.rng = rng.fork();
        let ctx = &self.ctx;
        let max_wg = ctx.limits.max_compute_workgroups_per_dimension as u64;
        let size = BW_TARGET
            .min(ctx.limits.max_storage_buffer_binding_size)
            .min(ctx.limits.max_buffer_size)
            .min(max_wg * WG as u64 * 16);
        let size = size / (16 * WG as u64) * (16 * WG as u64);
        if size < (16 << 20) {
            return Err(SetupError::Unsupported(format!(
                "GPU storage buffers too small ({size} B)"
            )));
        }
        let mul: [u32; 4] = std::array::from_fn(|_| rng.next_u32() | 1);
        let src = format!(
            r#"
struct Params {{ salt: u32, pad0: u32, pad1: u32, pad2: u32 }};
@group(0) @binding(0) var<storage, read> src: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<u32>>;
@group(0) @binding(2) var<uniform> params: Params;
const MUL = vec4<u32>({}u, {}u, {}u, {}u);
@compute @workgroup_size({WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i >= arrayLength(&dst)) {{ return; }}
    dst[i] = src[i] * MUL + vec4<u32>(params.salt);
}}
"#,
            mul[0], mul[1], mul[2], mul[3]
        );
        let pipeline = ctx.pipeline(src);
        let n = (size / 4) as usize;
        let initial: Vec<u32> = (0..n).map(|_| rng.next_u32()).collect();
        let pristine = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&initial),
            usage: wgpu::BufferUsages::COPY_SRC,
        });
        let usage = wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let a = ctx.storage_buffer(size, usage);
        let b = ctx.storage_buffer(size, usage);
        let params = ctx.uniform([0; 4]);
        let ab = ctx.bind(&pipeline, &[&a, &b, &params]);
        let ba = ctx.bind(&pipeline, &[&b, &a, &params]);
        let mut st =
            BwState { pipeline, ab, ba, params, pristine, a, initial, mul, size, batch: BW_PASSES };
        // Time two passes (after two that wake the GPU up). `prepare`
        // restores the buffers.
        st.passes(ctx, 0, 2).map_err(SetupError::Failed)?;
        let start = Instant::now();
        st.passes(ctx, 0, 2).map_err(SetupError::Failed)?;
        let full = start.elapsed().as_secs_f64() / 2.0 * BW_PASSES as f64;
        st.batch = (BW_PASSES / pieces_for(full) as usize).max(1);
        self.st = Some(st);
        Ok(())
    }

    fn prepare(&mut self, seed: u64) -> Result<(), String> {
        self.salt = (seed >> 32) as u32;
        let st = self.st.as_ref().expect("setup");
        self.ctx.queue.write_buffer(&st.params, 0, bytemuck::cast_slice(&[self.salt, 0, 0, 0]));
        let mut enc = self.ctx.encoder();
        enc.copy_buffer_to_buffer(&st.pristine, 0, &st.a, 0, st.size);
        self.ctx.submit_and_wait(enc)
    }

    fn run(&mut self) -> Result<(), String> {
        let st = self.st.as_ref().expect("setup");
        for from in (0..BW_PASSES).step_by(st.batch) {
            st.passes(&self.ctx, from, from + st.batch)?;
        }
        Ok(())
    }

    fn verify(&mut self) -> Result<(), String> {
        // After an even number of passes the result is back in buffer A.
        let st = self.st.as_ref().expect("setup");
        let bytes = self.ctx.read_buffer(&st.a, st.size)?;
        let out: &[u32] = bytemuck::cast_slice(&bytes);
        for _ in 0..4096 {
            let i = self.rng.below(self.elems() * 4) as usize;
            let mut x = st.initial[i];
            for _ in 0..BW_PASSES {
                x = x.wrapping_mul(st.mul[i % 4]).wrapping_add(self.salt);
            }
            if out[i] != x {
                return Err(format!("element {i}: GPU {:#x}, expected {x:#x}", out[i]));
            }
        }
        Ok(())
    }

    fn work_per_run(&self) -> f64 {
        self.st.as_ref().map_or(0.0, |s| (s.size * 2 * BW_PASSES as u64) as f64)
    }

    fn notes(&self) -> Vec<String> {
        let mut n = software_note(&self.ctx);
        if let Some(s) = &self.st
            && s.size != BW_TARGET
        {
            n.push(format!("buffer size limited to {} MiB by the device", s.size >> 20));
        }
        n
    }
}

// --------------------------------------------------------------------------
// Host <-> device transfer
// --------------------------------------------------------------------------

const XFER_SIZE: usize = 64 << 20;

struct XferState {
    device_buf: wgpu::Buffer,
    staging: wgpu::Buffer,
    host_in: Vec<u8>,
    host_out: Vec<u8>,
}

/// Upload + read-back round trip.
pub struct GpuTransfer {
    ctx: Arc<GpuCtx>,
    st: Option<XferState>,
}

impl Benchmark for GpuTransfer {
    fn info(&self) -> BenchInfo {
        BenchInfo {
            id: "gpu.transfer".into(),
            name: "Host<->device transfer".into(),
            group: Group::Gpu,
            unit: Unit::MegabytesPerSec,
        }
    }

    fn setup(&mut self, rng: &mut Rng) -> Result<(), SetupError> {
        let ctx = &self.ctx;
        let mut host_in = vec![0u8; XFER_SIZE];
        rng.fill_bytes(&mut host_in);
        let device_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: XFER_SIZE as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: XFER_SIZE as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.st = Some(XferState { device_buf, staging, host_in, host_out: vec![0u8; XFER_SIZE] });
        Ok(())
    }

    fn prepare(&mut self, seed: u64) -> Result<(), String> {
        // Stamp every 4 KiB so each upload carries new data.
        let st = self.st.as_mut().expect("setup");
        for (k, chunk) in st.host_in.chunks_exact_mut(4096).enumerate() {
            chunk[..8].copy_from_slice(&crate::rng::mix64(seed ^ k as u64).to_le_bytes());
        }
        st.host_out.fill(0);
        Ok(())
    }

    fn run(&mut self) -> Result<(), String> {
        let st = self.st.as_mut().expect("setup");
        self.ctx.queue.write_buffer(&st.device_buf, 0, &st.host_in);
        let mut enc = self.ctx.encoder();
        enc.copy_buffer_to_buffer(&st.device_buf, 0, &st.staging, 0, XFER_SIZE as u64);
        self.ctx.submit_and_wait(enc)?;
        self.ctx.read_staging(&st.staging, &mut st.host_out)
    }

    fn verify(&mut self) -> Result<(), String> {
        let st = self.st.as_ref().expect("setup");
        match st.host_in.iter().zip(&st.host_out).position(|(a, b)| a != b) {
            Some(i) => Err(format!("read-back differs from upload at byte {i}")),
            None => Ok(()),
        }
    }

    fn work_per_run(&self) -> f64 {
        (2 * XFER_SIZE) as f64
    }

    fn notes(&self) -> Vec<String> {
        software_note(&self.ctx)
    }
}

/// Builds the GPU tests on `shared` if given, otherwise on a newly opened
/// device. Returns placeholders if no GPU can be opened.
pub fn suite(init: bool, shared: Option<Arc<GpuCtx>>) -> (Vec<Box<dyn Benchmark>>, Option<String>) {
    if !init {
        return (super::gpu_unavailable("not initialised"), None);
    }
    let ctx = match shared {
        Some(c) => c,
        None => match GpuCtx::new() {
            Ok(c) => Arc::new(c),
            Err(e) => return (super::gpu_unavailable(&e), None),
        },
    };
    let name = ctx.name();
    (
        vec![
            Box::new(GpuFma { ctx: ctx.clone(), st: None, salt: 0, rng: Rng::new(0) }),
            Box::new(GpuBandwidth { ctx: ctx.clone(), st: None, salt: 0, rng: Rng::new(0) }),
            Box::new(GpuTransfer { ctx: ctx.clone(), st: None }),
            Box::new(raymarch::Raymarch::new(ctx.clone())),
            Box::new(particles::Particles::new(ctx)),
        ],
        Some(name),
    )
}

impl std::fmt::Debug for GpuCtx {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuCtx").field("adapter", &self.info.name).finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::{MAX_PIECES, f16_to_f32, pieces_for};

    #[test]
    fn long_jobs_are_split() {
        // The reference GPU (65 ms) and anything a few times slower: unsplit.
        assert_eq!(pieces_for(0.065), 1);
        assert_eq!(pieces_for(0.3), 1);
        assert_eq!(pieces_for(0.31), 8);
        assert_eq!(pieces_for(3.0), 64);
        assert_eq!(pieces_for(1e9), MAX_PIECES);
        assert!(MAX_PIECES.is_power_of_two());
    }

    #[test]
    fn half_floats() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert_eq!(f16_to_f32(0x3555), 0.333_251_95);
        assert_eq!(f16_to_f32(0x0001), 5.960_464_5e-8); // smallest subnormal
        assert_eq!(f16_to_f32(0x6400), 1024.0);
    }
}
