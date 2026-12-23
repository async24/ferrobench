//! `ferrobench-gui`: the graphical front-end.
//!
//! The GUI runs exactly the same suite as the CLI, through
//! [`ferrobench::runner::run`], on a background thread. It shares its own
//! wgpu device with the GPU tests, so the render tests' offscreen frames can
//! be shown live without any copies. Scores are not affected by the window:
//! frames are timed offscreen at a fixed 1920×1080, and the UI repaints only
//! about 10 times a second during non-GPU tests.
//!
//! Options (for automation and testing; all optional):
//!
//! ```text
//! ferrobench-gui [--start] [--quick] [--only cpu,memory,gpu,storage]
//!                [--json PATH] [--exit] [--screenshots DIR]
//! ```
//!
//! `--start` begins a run immediately; `--json` saves the report when it
//! finishes; `--exit` closes the window afterwards; `--screenshots` saves a
//! PNG of the window every few seconds (used to check the UI in CI-less
//! environments).

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use eframe::egui::{self, Color32, RichText, Sense, Stroke, pos2, vec2};
use eframe::egui_wgpu::{self, WgpuSetup};
use eframe::wgpu;
use winit::event_loop::EventLoop;

use ferrobench::bench::gpu::{GpuCtx, RENDER_HEIGHT, RENDER_WIDTH};
use ferrobench::harness::{BenchInfo, Category, Group, Phase, Status, TestResult};
use ferrobench::report::{Report, fmt_value, print_summary, to_json};
use ferrobench::runner::{self, RunConfig, RunStart, SuiteObserver};
use ferrobench::score::ScoreStatus;
#[cfg(feature = "submit")]
use ferrobench::submit;
use ferrobench::system::{self, SystemInfo};

const ACCENT: Color32 = Color32::from_rgb(255, 140, 40);
const OK: Color32 = Color32::from_rgb(90, 200, 120);
const BAD: Color32 = Color32::from_rgb(235, 80, 70);
const WARN: Color32 = Color32::from_rgb(240, 190, 60);
const DIM: Color32 = Color32::from_gray(140);
/// Samples kept for the live graph.
const GRAPH_SAMPLES: usize = 64;

/// Command-line options.
#[derive(Default, Clone)]
struct Args {
    start: bool,
    quick: bool,
    only: Option<Vec<Category>>,
    json: Option<PathBuf>,
    exit: bool,
    screenshots: Option<PathBuf>,
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args::default();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--start" => a.start = true,
            "--quick" => a.quick = true,
            "--exit" => a.exit = true,
            "--only" => {
                let v = it.next().ok_or("--only needs a value")?;
                let mut cats = Vec::new();
                for name in v.split(',') {
                    let c = Category::ALL
                        .iter()
                        .find(|c| c.label().eq_ignore_ascii_case(name.trim()))
                        .ok_or_else(|| format!("unknown category '{name}'"))?;
                    cats.push(*c);
                }
                a.only = Some(cats);
            }
            "--json" => a.json = Some(it.next().ok_or("--json needs a path")?.into()),
            "--screenshots" => {
                a.screenshots = Some(it.next().ok_or("--screenshots needs a folder")?.into())
            }
            "-h" | "--help" => {
                println!(
                    "ferrobench-gui [--start] [--quick] [--only cpu,memory,gpu,storage] \
                     [--json PATH] [--exit] [--screenshots DIR]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown option '{other}' (see --help)")),
        }
    }
    Ok(a)
}

fn main() -> eframe::Result {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("ferrobench-gui: {e}");
            std::process::exit(64);
        }
    };
    let wgpu_setup = egui_wgpu::WgpuSetupCreateNew {
        power_preference: wgpu::PowerPreference::HighPerformance,
        // Request the adapter's full limits so every GPU test can run on the
        // shared device, exactly as on the CLI's own device.
        device_descriptor: Arc::new(|adapter| wgpu::DeviceDescriptor {
            label: Some("ferrobench-gui"),
            required_limits: GpuCtx::required_limits(adapter),
            required_features: GpuCtx::required_features(adapter),
            ..Default::default()
        }),
        ..egui_wgpu::WgpuSetupCreateNew::without_display_handle()
    };
    let mut options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("ferrobench")
            .with_inner_size([1280.0, 800.0])
            .with_min_inner_size([900.0, 600.0]),
        renderer: eframe::Renderer::Wgpu,
        wgpu_options: egui_wgpu::WgpuConfiguration {
            wgpu_setup: WgpuSetup::CreateNew(wgpu_setup),
            ..Default::default()
        },
        ..Default::default()
    };
    let event_loop = EventLoop::<eframe::UserEvent>::with_user_event().build()?;
    if let Some(setup) = opengl_setup(&event_loop) {
        options.wgpu_options.wgpu_setup = setup;
    }
    let mut app = eframe::create_native(
        "ferrobench",
        options,
        Box::new(|cc| Ok(Box::new(App::new(cc, args)))),
        &event_loop,
    );
    event_loop.run_app(&mut app)?;
    Ok(())
}

/// Opens the GPU ourselves when it only has OpenGL and needs
/// [`GpuCtx::open_device`]'s float blending; egui cannot do that. `None`
/// leaves the choice of GPU to egui.
fn opengl_setup(event_loop: &EventLoop<eframe::UserEvent>) -> Option<WgpuSetup> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let display = event_loop.owned_display_handle();
        let instance = pollster::block_on(WgpuSetup::from_display_handle(display).new_instance());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .ok()?;
        if !GpuCtx::has_unreported_float_blending(&adapter) {
            return None;
        }
        let (device, queue) = pollster::block_on(GpuCtx::open_device(&adapter)).ok()?;
        Some(WgpuSetup::Existing(egui_wgpu::WgpuSetupExisting { instance, adapter, device, queue }))
    }))
    .ok()
    .flatten()
}

// ---------------------------------------------------------------------------
// State shared with the benchmark thread
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum RowState {
    Pending,
    Running,
    Done,
}

struct Row {
    info: BenchInfo,
    state: RowState,
    result: Option<TestResult>,
    /// Live throughput of the latest timed iteration (display units).
    live: Option<f64>,
}

#[derive(Default)]
struct Live {
    start: Option<RunStart>,
    rows: Vec<Row>,
    current: Option<usize>,
    phase: Option<Phase>,
    /// (seconds, display-unit throughput) of the current test's samples.
    samples: Vec<(f64, f64)>,
    samples_in_batch: usize,
    report: Option<Report>,
}

struct Observer {
    live: Arc<Mutex<Live>>,
    cancel: Arc<AtomicBool>,
    ctx: egui::Context,
}

impl Observer {
    fn with(&self, f: impl FnOnce(&mut Live)) {
        if let Ok(mut l) = self.live.lock() {
            f(&mut l);
        }
    }
}

impl SuiteObserver for Observer {
    fn started(&mut self, start: &RunStart) {
        self.with(|l| {
            l.rows = start
                .tests
                .iter()
                .map(|info| Row {
                    info: info.clone(),
                    state: RowState::Pending,
                    result: None,
                    live: None,
                })
                .collect();
            l.start = Some(start.clone());
        });
        self.ctx.request_repaint();
    }

    fn test_started(&mut self, index: usize, _info: &BenchInfo) {
        self.with(|l| {
            l.current = Some(index);
            l.phase = Some(Phase::Setup);
            l.samples.clear();
            l.samples_in_batch = 0;
            if let Some(r) = l.rows.get_mut(index) {
                r.state = RowState::Running;
            }
        });
        self.ctx.request_repaint();
    }

    fn phase(&mut self, phase: Phase) {
        self.with(|l| {
            l.phase = Some(phase);
            l.samples_in_batch = 0;
            if matches!(phase, Phase::Timed { .. }) {
                l.samples.clear();
            }
        });
    }

    fn sample(&mut self, _index: usize, secs: f64, work: f64) {
        self.with(|l| {
            let Some(cur) = l.current else { return };
            let unit = l.rows[cur].info.unit;
            let v = unit.display_value(work / secs);
            l.rows[cur].live = Some(v);
            l.samples.push((secs, v));
            if l.samples.len() > GRAPH_SAMPLES {
                l.samples.remove(0);
            }
            l.samples_in_batch += 1;
        });
    }

    fn test_finished(&mut self, index: usize, result: &TestResult) {
        self.with(|l| {
            if let Some(r) = l.rows.get_mut(index) {
                r.state = RowState::Done;
                r.result = Some(result.clone());
            }
            l.current = None;
            l.phase = None;
        });
        self.ctx.request_repaint();
    }

    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }
}

// ---------------------------------------------------------------------------
// The app
// ---------------------------------------------------------------------------

enum Screen {
    Setup,
    Running,
    Results,
}

struct Run {
    live: Arc<Mutex<Live>>,
    cancel: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
    started: Instant,
}

/// Live FPS of the preview, measured from the frame counter.
#[derive(Default)]
struct FpsMeter {
    generation: u64,
    last_frames: u64,
    last_at: Option<Instant>,
    fps: f64,
}

impl FpsMeter {
    fn update(&mut self, generation: u64, frames: u64) {
        let now = Instant::now();
        if generation != self.generation {
            *self = Self { generation, last_frames: frames, last_at: Some(now), fps: 0.0 };
            return;
        }
        let Some(t) = self.last_at else {
            self.last_at = Some(now);
            return;
        };
        let dt = now.duration_since(t).as_secs_f64();
        if dt >= 0.25 {
            let inst = frames.saturating_sub(self.last_frames) as f64 / dt;
            self.fps = if self.fps == 0.0 { inst } else { self.fps * 0.5 + inst * 0.5 };
            self.last_frames = frames;
            self.last_at = Some(now);
        }
    }
}

/// The "Submit to leaderboard" row on the results screen.
#[cfg(feature = "submit")]
#[derive(Default)]
struct Submission {
    nickname: String,
    pending: Option<std::sync::mpsc::Receiver<Result<String, String>>>,
    outcome: Option<Result<String, String>>,
}

#[cfg(feature = "submit")]
impl Submission {
    /// Forgets the last submission, but keeps the nickname.
    fn reset(&mut self) {
        self.pending = None;
        self.outcome = None;
    }

    fn show(&mut self, ui: &mut egui::Ui, report: &Report) {
        use std::sync::mpsc::{TryRecvError, channel};
        if let Some(rx) = &self.pending {
            match rx.try_recv() {
                Ok(outcome) => {
                    self.outcome = Some(outcome);
                    self.pending = None;
                }
                Err(TryRecvError::Disconnected) => {
                    self.outcome = Some(Err("submission failed".into()));
                    self.pending = None;
                }
                Err(TryRecvError::Empty) => {}
            }
        }
        let eligible = submit::eligible(report);
        ui.horizontal(|ui| {
            let open =
                eligible.is_ok() && self.pending.is_none() && !matches!(self.outcome, Some(Ok(_)));
            if ui.add_enabled(open, egui::Button::new("Submit to leaderboard")).clicked() {
                let (tx, rx) = channel();
                let (report, nickname) = (report.clone(), self.nickname.clone());
                let ctx = ui.ctx().clone();
                std::thread::spawn(move || {
                    let _ = tx.send(submit::submit(&report, &nickname));
                    ctx.request_repaint();
                });
                self.outcome = None;
                self.pending = Some(rx);
            }
            ui.add_enabled(
                open,
                egui::TextEdit::singleline(&mut self.nickname)
                    .hint_text("nickname (optional)")
                    .char_limit(submit::MAX_NICKNAME)
                    .desired_width(180.0),
            );
            match (&eligible, &self.outcome) {
                (Err(why), _) => {
                    ui.label(RichText::new(why).color(DIM));
                }
                (_, Some(Ok(url))) => {
                    ui.label(RichText::new("Submitted:").color(OK));
                    ui.hyperlink(url);
                }
                (_, Some(Err(e))) => {
                    ui.label(RichText::new(format!("Not submitted: {e}")).color(BAD));
                }
                _ if self.pending.is_some() => {
                    ui.label(RichText::new("Submitting...").color(DIM));
                }
                _ => {
                    ui.label(
                        RichText::new("Publishes scores and system details on ferrobench.dev")
                            .color(DIM),
                    );
                }
            }
        });
    }
}

struct App {
    render_state: Option<egui_wgpu::RenderState>,
    gpu: Option<Arc<GpuCtx>>,
    system: SystemInfo,
    screen: Screen,
    selected: [bool; 4],
    quick: bool,
    storage_dir: String,
    run: Option<Run>,
    report: Option<Report>,
    /// Rows of the last run (kept for the results screen).
    last_rows: Vec<Row>,
    preview_tex: Option<(u64, egui::TextureId)>,
    fps: FpsMeter,
    save_path: String,
    message: Option<(String, Color32)>,
    #[cfg(feature = "submit")]
    submission: Submission,
    args: Args,
    last_shot: Option<Instant>,
    shots: Arc<Mutex<u32>>,
    exit_at: Option<Instant>,
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>, args: Args) -> Self {
        let mut visuals = egui::Visuals::dark();
        visuals.selection.bg_fill = ACCENT.linear_multiply(0.6);
        cc.egui_ctx.set_visuals(visuals);

        let render_state = cc.wgpu_render_state.clone();
        let gpu = render_state.as_ref().map(|rs| {
            Arc::new(GpuCtx::from_shared(&rs.adapter, rs.device.clone(), rs.queue.clone()))
        });
        let mut sys = system::collect();
        sys.gpu = gpu.as_ref().map(|g| g.name());
        let storage_dir =
            std::env::current_dir().unwrap_or_else(|_| std::env::temp_dir()).display().to_string();
        Self {
            render_state,
            gpu,
            system: sys,
            screen: Screen::Setup,
            selected: [true; 4],
            quick: false,
            storage_dir,
            run: None,
            report: None,
            last_rows: Vec::new(),
            preview_tex: None,
            fps: FpsMeter::default(),
            save_path: String::new(),
            message: None,
            #[cfg(feature = "submit")]
            submission: Submission::default(),
            args,
            last_shot: None,
            shots: Arc::new(Mutex::new(0)),
            exit_at: None,
        }
        .with_args()
    }

    fn with_args(mut self) -> Self {
        self.quick = self.args.quick;
        if let Some(only) = &self.args.only {
            for (i, c) in Category::ALL.iter().enumerate() {
                self.selected[i] = only.contains(c);
            }
        }
        self
    }

    /// Saves a PNG of the window every few seconds with `--screenshots`.
    fn maybe_screenshot(&mut self, ctx: &egui::Context) {
        let Some(dir) = self.args.screenshots.clone() else { return };
        if self.last_shot.is_some_and(|t| t.elapsed() < Duration::from_secs(2)) {
            return;
        }
        self.last_shot = Some(Instant::now());
        let shots = self.shots.clone();
        ctx.request_screenshot(move |img| {
            let n = shots.lock().map(|mut n| {
                *n += 1;
                *n
            });
            let path = dir.join(format!("shot-{:03}.png", n.unwrap_or(0)));
            let [w, h] = img.resolution();
            let rgba: Vec<u8> = img.pixels().iter().flat_map(|c| c.to_array()).collect();
            if let Err(e) = std::fs::write(&path, png::encode(w as u32, h as u32, &rgba)) {
                eprintln!("screenshot {}: {e}", path.display());
            }
        });
        ctx.request_repaint_after(Duration::from_secs(2));
    }

    fn start(&mut self, ctx: &egui::Context) {
        let categories: Vec<Category> = Category::ALL
            .iter()
            .zip(self.selected)
            .filter_map(|(c, on)| on.then_some(*c))
            .collect();
        let mut cfg = RunConfig::new(PathBuf::from(self.storage_dir.trim()));
        cfg.categories = categories;
        cfg.quick = self.quick;
        cfg.gpu = self.gpu.clone();

        let live = Arc::new(Mutex::new(Live::default()));
        let cancel = Arc::new(AtomicBool::new(false));
        let mut obs = Observer { live: live.clone(), cancel: cancel.clone(), ctx: ctx.clone() };
        let handle = std::thread::Builder::new()
            .name("ferrobench-run".into())
            .spawn(move || {
                let report = runner::run(cfg, &mut obs);
                obs.with(|l| l.report = Some(report));
                obs.ctx.request_repaint();
            })
            .expect("spawn benchmark thread");
        self.run = Some(Run { live, cancel, handle: Some(handle), started: Instant::now() });
        self.report = None;
        self.message = None;
        #[cfg(feature = "submit")]
        self.submission.reset();
        self.screen = Screen::Running;
    }

    /// Moves to the results screen once the worker has delivered its report.
    fn poll_run(&mut self) {
        let Some(run) = &mut self.run else { return };
        let done = match run.live.lock() {
            Ok(mut l) => l.report.take().map(|r| (r, std::mem::take(&mut l.rows))),
            Err(_) => None,
        };
        if let Some((report, rows)) = done {
            if let Some(h) = run.handle.take() {
                let _ = h.join();
            }
            self.save_path = PathBuf::from(&self.storage_dir)
                .join(format!("ferrobench-{}.json", report.seed))
                .display()
                .to_string();
            if let Some(path) = &self.args.json {
                match to_json(&report) {
                    Ok(json) => {
                        if let Err(e) = std::fs::write(path, json) {
                            eprintln!("ferrobench-gui: cannot write {}: {e}", path.display());
                        }
                    }
                    Err(e) => eprintln!("ferrobench-gui: {e}"),
                }
            }
            self.report = Some(report);
            self.last_rows = rows;
            self.run = None;
            self.screen = Screen::Results;
            if self.args.exit {
                self.exit_at = Some(Instant::now() + Duration::from_secs(2));
            }
        }
    }

    /// Keeps the egui texture pointing at the GPU test's current frame.
    fn sync_preview(&mut self) -> Option<(egui::TextureId, String, u64)> {
        let (gpu, rs) = (self.gpu.as_ref()?, self.render_state.as_ref()?);
        let p = gpu.preview();
        self.fps.update(p.generation, p.frames);
        let current_gen = self.preview_tex.map(|(g, _)| g);
        if current_gen != Some(p.generation) {
            let mut renderer = rs.renderer.write();
            match (&p.view, self.preview_tex) {
                (Some(view), Some((_, id))) => {
                    renderer.update_egui_texture_from_wgpu_texture(
                        &rs.device,
                        view,
                        wgpu::FilterMode::Linear,
                        id,
                    );
                    self.preview_tex = Some((p.generation, id));
                }
                (Some(view), None) => {
                    let id = renderer.register_native_texture(
                        &rs.device,
                        view,
                        wgpu::FilterMode::Linear,
                    );
                    self.preview_tex = Some((p.generation, id));
                }
                (None, Some((_, id))) => {
                    renderer.free_texture(&id);
                    self.preview_tex = None;
                }
                (None, None) => {}
            }
        }
        let id = self.preview_tex.map(|(_, id)| id)?;
        p.view.as_ref()?;
        Some((id, p.label, p.frames))
    }

    // -- screens -----------------------------------------------------------

    fn setup_screen(&mut self, ui: &mut egui::Ui) {
        ui.add_space(8.0);
        ui.columns(2, |cols| {
            let ui = &mut cols[0];
            section(ui, "This system");
            system_grid(ui, &self.system);
            ui.add_space(16.0);
            section(ui, "About the score");
            ui.label(
                "Each test measures a fixed amount of work and is checked for correctness. \
                 1000 is the reference machine; double the speed is 2000. The run takes \
                 about 2 minutes (under a minute in quick mode).",
            );
            ui.add_space(4.0);
            ui.label(
                RichText::new(
                    "Close other programs for repeatable results. The GPU tests render \
                     offscreen at 1920x1080 regardless of window size.",
                )
                .color(DIM),
            );

            let ui = &mut cols[1];
            section(ui, "Run");
            for (i, c) in Category::ALL.iter().enumerate() {
                let enabled = *c != Category::Gpu || self.gpu.is_some();
                ui.add_enabled(enabled, egui::Checkbox::new(&mut self.selected[i], c.label()));
            }
            ui.add_space(6.0);
            ui.checkbox(&mut self.quick, "Quick mode (lower precision, not for comparisons)");
            ui.add_space(10.0);
            ui.label("Storage test folder (needs 512 MiB free):");
            ui.add(egui::TextEdit::singleline(&mut self.storage_dir).desired_width(f32::INFINITY));
            ui.add_space(16.0);
            let any = self.selected.iter().any(|s| *s);
            let start = ui.add_enabled(
                any,
                egui::Button::new(RichText::new("  Start benchmark  ").size(22.0).strong())
                    .fill(ACCENT.linear_multiply(0.7))
                    .min_size(vec2(240.0, 52.0)),
            );
            if start.clicked() {
                self.start(ui.ctx());
            }
            if self.report.is_some() && ui.button("Back to last results").clicked() {
                self.screen = Screen::Results;
            }
        });
    }

    fn running_screen(&mut self, ui: &mut egui::Ui) {
        let preview = self.sync_preview();
        let Some(run) = &self.run else { return };
        let elapsed = run.started.elapsed().as_secs();
        let cancel = run.cancel.clone();
        let Ok(live) = run.live.lock() else { return };

        let total = live.rows.len().max(1);
        let done = live.rows.iter().filter(|r| r.state == RowState::Done).count();
        let within = match live.phase {
            Some(Phase::Setup) | None => 0.0,
            Some(Phase::Warmup) => 0.1,
            Some(Phase::Timed { iterations, .. }) => {
                0.1 + 0.9 * (live.samples_in_batch as f32 / iterations.max(1) as f32).min(1.0)
            }
        };
        let progress =
            (done as f32 + if live.current.is_some() { within } else { 0.0 }) / total as f32;

        egui::Panel::left("tests").resizable(false).exact_size(400.0).show(ui, |ui| {
            ui.add_space(6.0);
            let stopping = cancel.load(Ordering::Relaxed);
            ui.horizontal(|ui| {
                ui.heading(if stopping { "Stopping..." } else { "Running" });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.add_enabled(!stopping, egui::Button::new("Stop")).clicked() {
                        cancel.store(true, Ordering::Relaxed);
                    }
                    ui.label(
                        RichText::new(format!("{}:{:02}", elapsed / 60, elapsed % 60)).color(DIM),
                    );
                });
            });
            ui.add(egui::ProgressBar::new(progress).show_percentage());
            ui.add_space(6.0);
            egui::ScrollArea::vertical().show(ui, |ui| test_table(ui, &live.rows, true));
        });

        let current = live.current.map(|i| &live.rows[i]);
        let graph_h = if preview.is_some() { 170.0 } else { 260.0 };
        egui::Panel::bottom("graph").resizable(false).exact_size(graph_h).show(ui, |ui| {
            ui.add_space(4.0);
            if let Some(row) = current {
                let phase = match live.phase {
                    Some(Phase::Setup) => "preparing".to_string(),
                    Some(Phase::Warmup) => "warming up".to_string(),
                    Some(Phase::Timed { batch, iterations }) => {
                        let retry = if batch > 1 { " (re-run: first batch was noisy)" } else { "" };
                        format!("iteration {} / {iterations}{retry}", live.samples_in_batch)
                    }
                    None => String::new(),
                };
                ui.horizontal(|ui| {
                    ui.label(RichText::new(&row.info.name).strong());
                    ui.label(RichText::new(phase).color(DIM));
                });
                graph(ui, &live.samples, &row.info.unit.label());
            }
        });

        egui::CentralPanel::default().show(ui, |ui| match (&preview, current) {
            (Some((id, label, frames)), row) => {
                // Prefer the measured rate of the last timed iteration; the
                // frame counter also counts untimed pauses (verification).
                let fps = row.and_then(|r| r.live).unwrap_or(self.fps.fps);
                viewport(ui, *id, label, fps, *frames);
            }
            (None, Some(row)) => {
                ui.vertical_centered(|ui| {
                    ui.add_space(ui.available_height() * 0.25);
                    ui.label(RichText::new(row.info.group.label()).color(DIM).size(18.0));
                    ui.label(RichText::new(&row.info.name).size(34.0).strong());
                    let v = row.live.map_or_else(|| "...".into(), fmt_value);
                    ui.label(
                        RichText::new(format!("{v} {}", row.info.unit.label()))
                            .size(48.0)
                            .color(ACCENT),
                    );
                });
            }
            (None, None) => {
                ui.centered_and_justified(|ui| ui.label(RichText::new("Preparing...").size(24.0)));
            }
        });
    }

    fn results_screen(&mut self, ui: &mut egui::Ui) {
        let Some(report) = &self.report else { return };
        let mut action = None;
        egui::Panel::top("results-actions").show(ui, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if ui.button("New run").clicked() {
                    action = Some(Action::NewRun);
                }
                ui.separator();
                if ui.button("Copy summary").clicked() {
                    action = Some(Action::Copy);
                }
                ui.separator();
                if ui.button("Save JSON to").clicked() {
                    action = Some(Action::Save);
                }
                ui.add(egui::TextEdit::singleline(&mut self.save_path).desired_width(420.0));
                if let Some((m, c)) = &self.message {
                    ui.label(RichText::new(m).color(*c));
                }
            });
            #[cfg(feature = "submit")]
            {
                ui.add_space(4.0);
                self.submission.show(ui, report);
            }
            ui.add_space(4.0);
        });

        egui::CentralPanel::default().show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.columns(2, |cols| {
                    overall_card(&mut cols[0], report);
                    cols[0].add_space(16.0);
                    category_bars(&mut cols[0], report);
                    cols[0].add_space(16.0);
                    flags_list(&mut cols[0], report);

                    section(&mut cols[1], "Tests");
                    test_table(&mut cols[1], &self.last_rows, false);
                    cols[1].add_space(16.0);
                    section(&mut cols[1], "System");
                    system_grid(&mut cols[1], &report.system);
                    cols[1].label(
                        RichText::new(format!(
                            "ferrobench {} | workload v{} | seed 0x{} | {:.0} s",
                            report.build.version,
                            report.build.workload_version,
                            report.seed,
                            report.elapsed_secs
                        ))
                        .color(DIM),
                    );
                });
            });
        });

        match action {
            Some(Action::NewRun) => self.screen = Screen::Setup,
            Some(Action::Copy) => {
                let mut buf = Vec::new();
                let _ = print_summary(&mut buf, report);
                ui.ctx().copy_text(String::from_utf8_lossy(&buf).into_owned());
                self.message = Some(("Summary copied".into(), OK));
            }
            Some(Action::Save) => {
                let res = to_json(report).and_then(|s| {
                    std::fs::write(self.save_path.trim(), s).map_err(|e| e.to_string())
                });
                self.message = Some(match res {
                    Ok(()) => ("Saved".into(), OK),
                    Err(e) => (format!("Save failed: {e}"), BAD),
                });
            }
            None => {}
        }
    }
}

enum Action {
    NewRun,
    Copy,
    Save,
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        if self.args.start {
            self.args.start = false;
            self.start(ui.ctx());
        }
        self.poll_run();
        self.maybe_screenshot(ui.ctx());
        if let Some(t) = self.exit_at {
            if Instant::now() >= t {
                ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
            } else {
                ui.ctx().request_repaint_after(Duration::from_millis(200));
            }
        }
        egui::Panel::top("header").show(ui, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new("ferrobench").size(22.0).strong().color(ACCENT));
                let b = system::build_info();
                ui.label(
                    RichText::new(format!("v{} | workload v{}", b.version, b.workload_version))
                        .color(DIM),
                );
                if cfg!(debug_assertions) {
                    ui.label(
                        RichText::new("DEBUG BUILD - scores are meaningless").color(BAD).strong(),
                    );
                }
            });
            ui.add_space(4.0);
        });
        match self.screen {
            Screen::Setup => {
                egui::CentralPanel::default().show(ui, |ui| self.setup_screen(ui)).inner
            }
            Screen::Running => self.running_screen(ui),
            Screen::Results => self.results_screen(ui),
        }

        // Repaint pacing: every display frame while a render test is on
        // screen, ~10 fps otherwise, so the UI itself costs the CPU tests
        // almost nothing.
        if matches!(self.screen, Screen::Running) {
            if self.preview_tex.is_some() {
                ui.ctx().request_repaint();
            } else {
                ui.ctx().request_repaint_after(Duration::from_millis(100));
            }
        }
    }

    fn on_exit(&mut self) {
        if let Some(run) = &mut self.run {
            run.cancel.store(true, Ordering::Relaxed);
            if let Some(h) = run.handle.take() {
                let _ = h.join(); // lets the storage test delete its file
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Widgets
// ---------------------------------------------------------------------------

fn section(ui: &mut egui::Ui, title: &str) {
    ui.label(RichText::new(title).size(17.0).strong());
    ui.separator();
}

fn system_grid(ui: &mut egui::Ui, s: &SystemInfo) {
    egui::Grid::new(ui.next_auto_id()).num_columns(2).spacing([16.0, 4.0]).show(ui, |ui| {
        let row = |ui: &mut egui::Ui, k: &str, v: String| {
            ui.label(RichText::new(k).color(DIM));
            ui.label(v);
            ui.end_row();
        };
        row(ui, "CPU", s.cpu.clone());
        let cores = s.physical_cores.map_or_else(|| "?".into(), |c| c.to_string());
        row(ui, "Cores", format!("{cores} cores / {} threads", s.logical_threads));
        row(ui, "Memory", format!("{:.1} GiB", s.total_memory_bytes as f64 / (1u64 << 30) as f64));
        row(ui, "GPU", s.gpu.clone().unwrap_or_else(|| "none available".into()));
        row(ui, "OS", format!("{} ({}, {})", s.os, s.kernel, s.arch));
    });
}

fn status_colour(r: &TestResult) -> Color32 {
    match r.status {
        Status::Passed if r.flags.is_empty() => OK,
        Status::Passed => WARN,
        Status::Failed(_) => BAD,
        Status::Skipped(_) => DIM,
    }
}

fn test_table(ui: &mut egui::Ui, rows: &[Row], compact: bool) {
    egui::Grid::new(ui.next_auto_id()).num_columns(4).striped(true).spacing([12.0, 5.0]).show(
        ui,
        |ui| {
            let mut last_group = None;
            for row in rows {
                if last_group != Some(row.info.group) {
                    last_group = Some(row.info.group);
                    ui.label(RichText::new(row.info.group.label()).color(ACCENT).strong());
                    ui.end_row();
                }
                let (dot, colour) = match (&row.state, &row.result) {
                    (RowState::Pending, _) => ("o", DIM),
                    (RowState::Running, _) => (">", ACCENT),
                    (RowState::Done, Some(r)) => ("*", status_colour(r)),
                    (RowState::Done, None) => ("*", DIM),
                };
                ui.horizontal(|ui| {
                    ui.label(RichText::new(dot).color(colour).monospace());
                    ui.label(&row.info.name);
                });
                let unit = row.info.unit.label();
                match (&row.state, &row.result) {
                    (RowState::Running, _) => {
                        ui.label(
                            row.live.map_or_else(
                                || "...".into(),
                                |v| format!("{} {unit}", fmt_value(v)),
                            ),
                        );
                        ui.label("");
                    }
                    (RowState::Done, Some(r)) => match &r.status {
                        Status::Passed => {
                            ui.label(format!("{} {unit}", fmt_value(r.value)));
                            ui.label(
                                RichText::new(
                                    r.score.map_or_else(|| "-".into(), |s| format!("{s:.0}")),
                                )
                                .strong(),
                            );
                        }
                        Status::Failed(why) => {
                            ui.label(RichText::new("FAILED").color(BAD)).on_hover_text(why);
                            ui.label("0");
                        }
                        Status::Skipped(why) => {
                            ui.label(RichText::new("skipped").color(DIM)).on_hover_text(why);
                            ui.label("-");
                        }
                    },
                    _ => {
                        ui.label("");
                        ui.label("");
                    }
                }
                if !compact
                    && let Some(r) = &row.result
                    && r.status == Status::Passed
                {
                    ui.label(RichText::new(format!("+/- {:.1}%", r.cv * 100.0)).color(DIM));
                }
                ui.end_row();
            }
        },
    );
}

/// Live bar graph of throughput per timed iteration.
fn graph(ui: &mut egui::Ui, samples: &[(f64, f64)], unit: &str) {
    let size = ui.available_size() - vec2(0.0, 4.0);
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, 4.0, Color32::from_gray(22));
    if samples.is_empty() {
        p.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "waiting for timed iterations",
            egui::FontId::proportional(14.0),
            DIM,
        );
        return;
    }
    let max = samples.iter().map(|s| s.1).fold(0.0, f64::max) * 1.15;
    let n = GRAPH_SAMPLES as f32;
    let w = rect.width() / n;
    for (i, (_, v)) in samples.iter().enumerate() {
        let h = (v / max) as f32 * (rect.height() - 20.0);
        let x = rect.left() + i as f32 * w;
        p.rect_filled(
            egui::Rect::from_min_max(
                pos2(x + 1.0, rect.bottom() - h),
                pos2(x + w - 1.0, rect.bottom()),
            ),
            1.0,
            ACCENT.linear_multiply(0.8),
        );
    }
    let mut sorted: Vec<f64> = samples.iter().map(|s| s.1).collect();
    sorted.sort_by(f64::total_cmp);
    let median = sorted[sorted.len() / 2];
    let y = rect.bottom() - (median / max) as f32 * (rect.height() - 20.0);
    p.line_segment([pos2(rect.left(), y), pos2(rect.right(), y)], Stroke::new(1.0, Color32::WHITE));
    p.text(
        pos2(rect.left() + 6.0, rect.top() + 4.0),
        egui::Align2::LEFT_TOP,
        format!(
            "median {} {unit}   last {} {unit}   last iteration {:.1} ms",
            fmt_value(median),
            fmt_value(samples.last().map_or(0.0, |s| s.1)),
            samples.last().map_or(0.0, |s| s.0 * 1000.0)
        ),
        egui::FontId::monospace(13.0),
        Color32::WHITE,
    );
}

/// The GPU test's live frame, letterboxed, with an FPS overlay.
fn viewport(ui: &mut egui::Ui, id: egui::TextureId, label: &str, fps: f64, frames: u64) {
    let avail = ui.available_size();
    let aspect = RENDER_WIDTH as f32 / RENDER_HEIGHT as f32;
    let size = if avail.x / avail.y > aspect {
        vec2(avail.y * aspect, avail.y)
    } else {
        vec2(avail.x, avail.x / aspect)
    };
    let rect = egui::Rect::from_center_size(ui.max_rect().center(), size);
    let p = ui.painter();
    p.rect_filled(ui.max_rect(), 0.0, Color32::BLACK);
    p.image(id, rect, egui::Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
    let overlay = egui::Rect::from_min_size(rect.min + vec2(12.0, 12.0), vec2(290.0, 78.0));
    p.rect_filled(overlay, 6.0, Color32::from_black_alpha(170));
    p.text(
        overlay.min + vec2(10.0, 8.0),
        egui::Align2::LEFT_TOP,
        label,
        egui::FontId::proportional(18.0),
        Color32::WHITE,
    );
    p.text(
        overlay.min + vec2(10.0, 32.0),
        egui::Align2::LEFT_TOP,
        format!("{fps:6.1} FPS"),
        egui::FontId::monospace(26.0),
        ACCENT,
    );
    p.text(
        overlay.min + vec2(170.0, 40.0),
        egui::Align2::LEFT_TOP,
        format!("{}x{}\nframe {frames}", RENDER_WIDTH, RENDER_HEIGHT),
        egui::FontId::monospace(12.0),
        DIM,
    );
    ui.allocate_rect(ui.max_rect(), Sense::hover());
}

fn score_text(s: Option<f64>) -> String {
    s.map_or_else(|| "-".into(), |s| format!("{s:.0}"))
}

fn status_note(s: ScoreStatus) -> Option<(&'static str, Color32)> {
    match s {
        ScoreStatus::Complete => None,
        ScoreStatus::Partial => Some(("partial - not every test or category ran", WARN)),
        ScoreStatus::Skipped => Some(("skipped", DIM)),
        ScoreStatus::Invalid => Some(("INVALID - a test failed verification", BAD)),
    }
}

fn overall_card(ui: &mut egui::Ui, report: &Report) {
    egui::Frame::group(ui.style()).fill(Color32::from_gray(28)).inner_margin(16.0).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.label(RichText::new("OVERALL SCORE").color(DIM));
        ui.label(
            RichText::new(score_text(report.summary.overall)).size(72.0).strong().color(ACCENT),
        );
        if let Some((note, c)) = status_note(report.summary.status) {
            ui.label(RichText::new(note).color(c).strong());
        }
        ui.label(RichText::new("1000 = reference system").color(DIM));
    });
}

fn category_bars(ui: &mut egui::Ui, report: &Report) {
    section(ui, "Categories");
    let max = report
        .summary
        .categories
        .iter()
        .flat_map(|c| std::iter::once(c.score).chain(c.groups.iter().map(|g| g.score)))
        .flatten()
        .fold(1000.0f64, f64::max)
        * 1.1;
    let bar = |ui: &mut egui::Ui,
               label: &str,
               score: Option<f64>,
               status: ScoreStatus,
               big: bool| {
        ui.horizontal(|ui| {
            let text = RichText::new(label);
            ui.add_sized(
                vec2(130.0, 20.0),
                egui::Label::new(if big { text.strong() } else { text.color(DIM) }),
            );
            let w = ui.available_width() - 70.0;
            let h = if big { 22.0 } else { 12.0 };
            let (rect, _) = ui.allocate_exact_size(vec2(w, h), Sense::hover());
            let p = ui.painter();
            p.rect_filled(rect, 3.0, Color32::from_gray(35));
            if let Some(s) = score {
                let fill =
                    egui::Rect::from_min_size(rect.min, vec2(rect.width() * (s / max) as f32, h));
                p.rect_filled(fill, 3.0, if big { ACCENT } else { ACCENT.linear_multiply(0.5) });
            }
            let x = rect.left() + rect.width() * (1000.0 / max) as f32;
            p.line_segment(
                [pos2(x, rect.top() - 2.0), pos2(x, rect.bottom() + 2.0)],
                Stroke::new(1.0, Color32::WHITE),
            );
            let mut t = RichText::new(score_text(score)).monospace();
            if big {
                t = t.strong().size(18.0);
            }
            if status == ScoreStatus::Invalid {
                t = t.color(BAD);
            }
            ui.label(t).on_hover_text(status_note(status).map_or("complete", |n| n.0));
        });
    };
    for c in &report.summary.categories {
        bar(ui, c.category.label(), c.score, c.status, true);
        if c.groups.len() > 1 {
            for g in &c.groups {
                let label = match g.group {
                    Group::CpuSingle => "  single-thread",
                    Group::CpuMulti => "  multi-thread",
                    other => other.label(),
                };
                bar(ui, label, g.score, g.status, false);
            }
        }
        ui.add_space(4.0);
    }
    ui.label(RichText::new("White line: reference system (1000)").color(DIM).small());
}

fn flags_list(ui: &mut egui::Ui, report: &Report) {
    let test_flags: Vec<String> = report
        .results
        .iter()
        .flat_map(|r| r.flags.iter().map(move |f| format!("{}: {f}", r.name)))
        .collect();
    if report.flags.is_empty() && test_flags.is_empty() {
        return;
    }
    section(ui, "Flags");
    for f in report.flags.iter().chain(test_flags.iter()) {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("[!]").color(WARN).monospace());
            ui.label(f);
        });
    }
    ui.label(
        RichText::new(
            "Flags mark results that may not be representative (noise, throttling, \
             unusually lopsided performance). See docs/ANTI_GAMING.md.",
        )
        .color(DIM)
        .small(),
    );
}

/// Minimal PNG encoder (stored deflate blocks, no compression), so the
/// screenshot option needs no extra dependency.
mod png {
    fn crc32(data: &[u8]) -> u32 {
        let mut c = !0u32;
        for &b in data {
            c ^= b as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            }
        }
        !c
    }

    fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend_from_slice(kind);
        out.extend_from_slice(data);
        let crc = crc32(&out[start..]);
        out.extend_from_slice(&crc.to_be_bytes());
    }

    /// Encodes 8-bit RGBA pixels, row by row.
    pub fn encode(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
        let mut raw = Vec::with_capacity((w as usize * 4 + 1) * h as usize);
        for row in rgba.chunks_exact(w as usize * 4) {
            raw.push(0); // filter: none
            raw.extend_from_slice(row);
        }
        let mut z = vec![0x78, 0x01];
        let blocks: Vec<&[u8]> = raw.chunks(65_535).collect();
        for (i, b) in blocks.iter().enumerate() {
            z.push(u8::from(i + 1 == blocks.len()));
            z.extend_from_slice(&(b.len() as u16).to_le_bytes());
            z.extend_from_slice(&(!(b.len() as u16)).to_le_bytes());
            z.extend_from_slice(b);
        }
        let (mut a, mut b) = (1u32, 0u32);
        for &x in &raw {
            a = (a + x as u32) % 65_521;
            b = (b + a) % 65_521;
        }
        z.extend_from_slice(&((b << 16) | a).to_be_bytes());

        let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&w.to_be_bytes());
        ihdr.extend_from_slice(&h.to_be_bytes());
        ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
        chunk(&mut out, b"IHDR", &ihdr);
        chunk(&mut out, b"IDAT", &z);
        chunk(&mut out, b"IEND", &[]);
        out
    }
}
