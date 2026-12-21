//! Storage benchmarks.
//!
//! All four tests share one temporary file (default 512 MiB) created in the
//! directory given by `--storage-path` (default: the current directory) and
//! deleted afterwards.
//!
//! | Test | Pattern | Unit |
//! |---|---|---|
//! | Sequential read  | 1 MiB blocks over the whole file | MB/s |
//! | Random read 4K   | 4096 reads at random 4 KiB-aligned offsets, queue depth 1 | IOPS |
//! | Sequential write | 1 MiB blocks over the whole file, then `fsync` | MB/s |
//! | Random write 4K  | 4096 writes at random 4 KiB-aligned offsets, then `fsync` | IOPS |
//!
//! ## Measuring the device, not the OS cache
//!
//! The file is opened for **direct I/O** where the platform supports it:
//! `O_DIRECT` (Linux, Android, FreeBSD), `F_NOCACHE` (macOS/iOS),
//! `FILE_FLAG_NO_BUFFERING` (Windows). Buffers and offsets are 4 KiB-aligned
//! as those APIs require. If direct I/O is refused (some filesystems do
//! not support it), ferrobench falls back to buffered I/O, asks the kernel
//! to drop the file's cached pages before each read pass where possible,
//! and attaches a note to the result.
//!
//! ## Anti-gaming
//!
//! Every 4 KiB sector starts with a 16-byte stamp derived from the
//! iteration seed and the sector number, and the rest is random data. So
//! every sector is **unique** (deduplication gains nothing) and
//! **incompressible** (transparent compression gains nothing). Reads fold
//! the stamps into a checksum that is compared against what was written,
//! so a device that returns stale or fabricated data fails verification.

use std::alloc::{Layout, alloc_zeroed, dealloc, handle_alloc_error};
use std::cell::RefCell;
use std::fs::{File, OpenOptions};
use std::io;
use std::ops::{Deref, DerefMut};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::rc::Rc;

use crate::harness::{BenchInfo, Benchmark, Group, SetupError, Unit};
use crate::rng::{GOLDEN, Rng, mix64};

const SECTOR: usize = 4096;
const BLOCK: usize = 1 << 20;
const POOL: usize = 64 << 20;
const RAND_OPS: usize = 4096;
const ALIGN: usize = 4096;

/// A heap buffer aligned to 4 KiB, as direct I/O requires.
pub struct AlignedBuf {
    ptr: NonNull<u8>,
    len: usize,
}

impl AlignedBuf {
    /// Allocates `len` zeroed bytes (`len` > 0).
    pub fn new(len: usize) -> Self {
        let layout = Layout::from_size_align(len.max(1), ALIGN).expect("valid layout");
        // SAFETY: layout has non-zero size.
        let p = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(p).unwrap_or_else(|| handle_alloc_error(layout));
        Self { ptr, len }
    }
}

impl Deref for AlignedBuf {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        // SAFETY: ptr is valid for len bytes for the lifetime of self.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl DerefMut for AlignedBuf {
    fn deref_mut(&mut self) -> &mut [u8] {
        // SAFETY: ptr is valid for len bytes and uniquely borrowed.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        let layout = Layout::from_size_align(self.len.max(1), ALIGN).expect("valid layout");
        // SAFETY: allocated in `new` with the same layout.
        unsafe { dealloc(self.ptr.as_ptr(), layout) }
    }
}

// SAFETY: AlignedBuf owns its allocation exclusively, like Vec<u8>.
unsafe impl Send for AlignedBuf {}

// ---------------------------------------------------------------------------
// Platform layer
// ---------------------------------------------------------------------------

mod platform {
    use super::*;

    #[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
    pub fn add_direct_flag(o: &mut OpenOptions) {
        use std::os::unix::fs::OpenOptionsExt;
        o.custom_flags(libc::O_DIRECT);
    }

    #[cfg(windows)]
    pub fn add_direct_flag(o: &mut OpenOptions) {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
        o.custom_flags(FILE_FLAG_NO_BUFFERING);
    }

    #[cfg(not(any(target_os = "linux", target_os = "android", target_os = "freebsd", windows)))]
    pub fn add_direct_flag(_o: &mut OpenOptions) {}

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub fn post_open_direct(f: &File) -> io::Result<()> {
        use std::os::unix::io::AsRawFd;
        // SAFETY: valid fd; F_NOCACHE takes an int argument.
        let r = unsafe { libc::fcntl(f.as_raw_fd(), libc::F_NOCACHE, 1) };
        if r == -1 { Err(io::Error::last_os_error()) } else { Ok(()) }
    }

    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    pub fn post_open_direct(_f: &File) -> io::Result<()> {
        Ok(())
    }

    /// Whether this platform has any direct-I/O mechanism we use.
    pub const HAS_DIRECT: bool = cfg!(any(
        target_os = "linux",
        target_os = "android",
        target_os = "freebsd",
        target_os = "macos",
        target_os = "ios",
        windows
    ));

    /// Best-effort: ask the OS to drop cached pages of `f`.
    #[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
    pub fn drop_cache(f: &File) {
        use std::os::unix::io::AsRawFd;
        // SAFETY: valid fd; advisory call.
        unsafe {
            libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
        }
    }

    #[cfg(not(any(target_os = "linux", target_os = "android", target_os = "freebsd")))]
    pub fn drop_cache(_f: &File) {}

    /// Detects RAM-backed filesystems where "storage" results would really
    /// measure memory.
    #[cfg(target_os = "linux")]
    pub fn ram_backed(dir: &Path) -> bool {
        use std::os::unix::ffi::OsStrExt;
        let Ok(c) = std::ffi::CString::new(dir.as_os_str().as_bytes()) else {
            return false;
        };
        // SAFETY: zeroed statfs is a valid out-parameter.
        let mut st: libc::statfs = unsafe { std::mem::zeroed() };
        // SAFETY: c is a valid C string, st a valid out-pointer.
        if unsafe { libc::statfs(c.as_ptr(), &mut st) } != 0 {
            return false;
        }
        const TMPFS_MAGIC: i64 = 0x0102_1994;
        const RAMFS_MAGIC: i64 = 0x8584_58f6;
        let t = st.f_type as i64;
        t == TMPFS_MAGIC || t == RAMFS_MAGIC
    }

    #[cfg(not(target_os = "linux"))]
    pub fn ram_backed(_dir: &Path) -> bool {
        false
    }

    #[cfg(unix)]
    pub fn read_at(f: &File, buf: &mut [u8], off: u64) -> io::Result<()> {
        use std::os::unix::fs::FileExt;
        f.read_exact_at(buf, off)
    }

    #[cfg(unix)]
    pub fn write_at(f: &File, buf: &[u8], off: u64) -> io::Result<()> {
        use std::os::unix::fs::FileExt;
        f.write_all_at(buf, off)
    }

    #[cfg(windows)]
    pub fn read_at(f: &File, buf: &mut [u8], off: u64) -> io::Result<()> {
        use std::os::windows::fs::FileExt;
        let mut done = 0;
        while done < buf.len() {
            let n = f.seek_read(&mut buf[done..], off + done as u64)?;
            if n == 0 {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
            done += n;
        }
        Ok(())
    }

    #[cfg(windows)]
    pub fn write_at(f: &File, buf: &[u8], off: u64) -> io::Result<()> {
        use std::os::windows::fs::FileExt;
        let mut done = 0;
        while done < buf.len() {
            let n = f.seek_write(&buf[done..], off + done as u64)?;
            if n == 0 {
                return Err(io::ErrorKind::WriteZero.into());
            }
            done += n;
        }
        Ok(())
    }

    #[cfg(not(any(unix, windows)))]
    pub fn read_at(f: &File, buf: &mut [u8], off: u64) -> io::Result<()> {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = f;
        f.seek(SeekFrom::Start(off))?;
        f.read_exact(buf)
    }

    #[cfg(not(any(unix, windows)))]
    pub fn write_at(f: &File, buf: &[u8], off: u64) -> io::Result<()> {
        use std::io::{Seek, SeekFrom, Write};
        let mut f = f;
        f.seek(SeekFrom::Start(off))?;
        f.write_all(buf)
    }
}

// ---------------------------------------------------------------------------
// Shared file context
// ---------------------------------------------------------------------------

#[inline]
fn tag(seed: u64, sector: u64) -> u64 {
    mix64(seed ^ sector.wrapping_mul(GOLDEN))
}

#[inline]
fn stamp(buf: &mut [u8], seed: u64, sector: u64) {
    buf[..8].copy_from_slice(&tag(seed, sector).to_le_bytes());
    buf[8..16].copy_from_slice(&sector.to_le_bytes());
}

#[inline]
fn read_stamp(buf: &[u8]) -> (u64, u64) {
    (
        u64::from_le_bytes(buf[..8].try_into().expect("8 bytes")),
        u64::from_le_bytes(buf[8..16].try_into().expect("8 bytes")),
    )
}

#[inline]
fn fold(acc: u64, t: u64, sector: u64) -> u64 {
    acc.wrapping_add(t ^ sector.rotate_left(32))
}

struct StorageCtx {
    dir: PathBuf,
    size: u64,
    path: PathBuf,
    file: Option<File>,
    direct: bool,
    ram_backed: bool,
    pool: Option<AlignedBuf>,
    /// Seed of the last complete sequential write, i.e. what every sector
    /// currently contains. `None` once random writes have mixed it.
    content_seed: Option<u64>,
    open_error: Option<String>,
}

type Shared = Rc<RefCell<StorageCtx>>;

impl StorageCtx {
    fn blocks(&self) -> u64 {
        self.size / BLOCK as u64
    }

    fn sectors(&self) -> u64 {
        self.size / SECTOR as u64
    }

    fn open(path: &Path, direct: bool) -> io::Result<File> {
        let mut o = OpenOptions::new();
        o.read(true).write(true).create(true).truncate(false);
        if direct {
            platform::add_direct_flag(&mut o);
        }
        let f = o.open(path)?;
        if direct {
            platform::post_open_direct(&f)?;
        }
        Ok(f)
    }

    /// Opens (once) the test file, preferring direct I/O, and generates the
    /// random data pool.
    fn ensure_ready(&mut self, rng: &mut Rng) -> Result<(), SetupError> {
        if let Some(e) = &self.open_error {
            return Err(SetupError::Failed(e.clone()));
        }
        if self.file.is_some() {
            return Ok(());
        }
        if !self.dir.is_dir() {
            let e = format!("storage path {} is not a directory", self.dir.display());
            self.open_error = Some(e.clone());
            return Err(SetupError::Failed(e));
        }
        self.ram_backed = platform::ram_backed(&self.dir);
        self.path = self.dir.join(format!(".ferrobench-{}.tmp", std::process::id()));

        let mut probe = AlignedBuf::new(SECTOR);
        let try_direct = |path: &Path, probe: &mut AlignedBuf| -> io::Result<File> {
            let f = Self::open(path, true)?;
            f.set_len(SECTOR as u64)?;
            platform::write_at(&f, probe, 0)?;
            platform::read_at(&f, probe, 0)?;
            Ok(f)
        };
        let file = if platform::HAS_DIRECT {
            match try_direct(&self.path, &mut probe) {
                Ok(f) => {
                    self.direct = true;
                    Ok(f)
                }
                Err(_) => Self::open(&self.path, false),
            }
        } else {
            Self::open(&self.path, false)
        };
        let file = file.and_then(|f| f.set_len(self.size).map(|_| f)).map_err(|e| {
            let msg = format!("cannot create test file in {}: {e}", self.dir.display());
            self.open_error = Some(msg.clone());
            SetupError::Failed(msg)
        })?;
        self.file = Some(file);

        let mut pool = AlignedBuf::new(POOL);
        rng.fill_bytes(&mut pool);
        self.pool = Some(pool);
        Ok(())
    }

    fn file(&self) -> &File {
        self.file.as_ref().expect("storage file opened in setup")
    }

    /// Writes the whole file sequentially with sectors stamped by `seed`.
    fn write_sequential(&mut self, seed: u64) -> io::Result<()> {
        let blocks = self.blocks();
        let pool_blocks = (POOL / BLOCK) as u64;
        let file = self.file.as_ref().expect("opened");
        let pool = self.pool.as_mut().expect("pool");
        for b in 0..blocks {
            let off = ((b % pool_blocks) as usize) * BLOCK;
            let blk = &mut pool[off..off + BLOCK];
            for s in 0..BLOCK / SECTOR {
                let sector = b * (BLOCK / SECTOR) as u64 + s as u64;
                stamp(&mut blk[s * SECTOR..], seed, sector);
            }
            platform::write_at(file, blk, b * BLOCK as u64)?;
        }
        file.sync_data()?;
        self.content_seed = Some(seed);
        Ok(())
    }

    fn expected_full_fold(&self, seed: u64) -> u64 {
        (0..self.sectors()).fold(0, |acc, s| fold(acc, tag(seed, s), s))
    }

    fn notes(&self) -> Vec<String> {
        let mut n = Vec::new();
        if self.ram_backed {
            n.push("storage path is on a RAM-backed filesystem (tmpfs); results measure memory, not a disk. Use --storage-path".into());
        }
        if self.file.is_some() && !self.direct {
            n.push("direct I/O unavailable here; OS caching may inflate read results".into());
        }
        n
    }

    /// Makes sure the file holds a known sequential pattern (for readers).
    fn ensure_content(&mut self, rng: &mut Rng) -> Result<u64, SetupError> {
        if let Some(s) = self.content_seed {
            return Ok(s);
        }
        let seed = rng.next_u64();
        self.write_sequential(seed)
            .map_err(|e| SetupError::Failed(format!("writing test file: {e}")))?;
        Ok(seed)
    }
}

impl Drop for StorageCtx {
    fn drop(&mut self) {
        if self.file.take().is_some() {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

// ---------------------------------------------------------------------------
// Benchmarks
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    SeqWrite,
    SeqRead,
    RandRead,
    RandWrite,
}

/// One storage test.
pub struct StorageBench {
    kind: Kind,
    ctx: Shared,
    rng: Rng,
    iter_seed: u64,
    offsets: Vec<u64>,
    io_buf: Option<AlignedBuf>,
    acc: u64,
}

impl StorageBench {
    fn new(kind: Kind, ctx: Shared) -> Self {
        Self {
            kind,
            ctx,
            rng: Rng::new(0),
            iter_seed: 0,
            offsets: Vec::new(),
            io_buf: None,
            acc: 0,
        }
    }
}

fn io_err(e: io::Error) -> String {
    format!("I/O error: {e}")
}

impl Benchmark for StorageBench {
    fn info(&self) -> BenchInfo {
        let (id, name, unit) = match self.kind {
            Kind::SeqWrite => ("storage.seq_write", "Sequential write", Unit::MegabytesPerSec),
            Kind::SeqRead => ("storage.seq_read", "Sequential read", Unit::MegabytesPerSec),
            Kind::RandRead => ("storage.rand_read_4k", "Random read 4K QD1", Unit::Iops),
            Kind::RandWrite => ("storage.rand_write_4k", "Random write 4K QD1", Unit::Iops),
        };
        BenchInfo { id: id.into(), name: name.into(), group: Group::Storage, unit }
    }

    fn setup(&mut self, rng: &mut Rng) -> Result<(), SetupError> {
        self.rng = rng.fork();
        let mut ctx = self.ctx.borrow_mut();
        ctx.ensure_ready(rng)?;
        match self.kind {
            Kind::SeqWrite => {}
            Kind::SeqRead => {
                ctx.ensure_content(rng)?;
                self.io_buf = Some(AlignedBuf::new(BLOCK));
            }
            Kind::RandRead | Kind::RandWrite => {
                ctx.ensure_content(rng)?;
                self.io_buf = Some(AlignedBuf::new(SECTOR));
            }
        }
        Ok(())
    }

    fn prepare(&mut self, seed: u64) -> Result<(), String> {
        self.iter_seed = seed;
        let ctx = self.ctx.borrow();
        if matches!(self.kind, Kind::RandRead | Kind::RandWrite) {
            let mut r = Rng::new(seed);
            let n = ctx.sectors();
            self.offsets.clear();
            self.offsets.extend((0..RAND_OPS).map(|_| r.below(n)));
        }
        if !ctx.direct && matches!(self.kind, Kind::SeqRead | Kind::RandRead) {
            platform::drop_cache(ctx.file());
        }
        Ok(())
    }

    fn run(&mut self) -> Result<(), String> {
        match self.kind {
            Kind::SeqWrite => {
                self.ctx.borrow_mut().write_sequential(self.iter_seed).map_err(io_err)?;
            }
            Kind::SeqRead => {
                let ctx = self.ctx.borrow();
                let file = ctx.file();
                let buf = self.io_buf.as_mut().expect("buffer");
                let mut acc = 0u64;
                for b in 0..ctx.blocks() {
                    platform::read_at(file, buf, b * BLOCK as u64).map_err(io_err)?;
                    for s in 0..BLOCK / SECTOR {
                        let (t, idx) = read_stamp(&buf[s * SECTOR..]);
                        acc = fold(acc, t, idx);
                    }
                }
                self.acc = acc;
            }
            Kind::RandRead => {
                let ctx = self.ctx.borrow();
                let file = ctx.file();
                let buf = self.io_buf.as_mut().expect("buffer");
                let mut acc = 0u64;
                for &sector in &self.offsets {
                    platform::read_at(file, buf, sector * SECTOR as u64).map_err(io_err)?;
                    let (t, idx) = read_stamp(buf);
                    acc = fold(acc, t, idx);
                }
                self.acc = acc;
            }
            Kind::RandWrite => {
                let mut ctx = self.ctx.borrow_mut();
                ctx.content_seed = None;
                let pool_sectors = (POOL / SECTOR) as u64;
                let buf = self.io_buf.as_mut().expect("buffer");
                for &sector in &self.offsets {
                    let p = ((sector % pool_sectors) as usize) * SECTOR;
                    let pool = ctx.pool.as_ref().expect("pool");
                    buf.copy_from_slice(&pool[p..p + SECTOR]);
                    stamp(buf, self.iter_seed, sector);
                    platform::write_at(ctx.file(), buf, sector * SECTOR as u64).map_err(io_err)?;
                }
                ctx.file().sync_data().map_err(io_err)?;
            }
        }
        Ok(())
    }

    fn verify(&mut self) -> Result<(), String> {
        let ctx = self.ctx.borrow();
        match self.kind {
            Kind::SeqWrite => {
                // Read back random sectors and check their stamps.
                let mut buf = AlignedBuf::new(SECTOR);
                for _ in 0..64 {
                    let s = self.rng.below(ctx.sectors());
                    platform::read_at(ctx.file(), &mut buf, s * SECTOR as u64).map_err(io_err)?;
                    if read_stamp(&buf) != (tag(self.iter_seed, s), s) {
                        return Err(format!("sector {s} does not contain the data just written"));
                    }
                }
                Ok(())
            }
            Kind::SeqRead => {
                let seed = ctx.content_seed.ok_or("file content unknown")?;
                if self.acc != ctx.expected_full_fold(seed) {
                    return Err("data read back differs from data written".into());
                }
                Ok(())
            }
            Kind::RandRead => {
                let seed = ctx.content_seed.ok_or("file content unknown")?;
                let want = self.offsets.iter().fold(0, |a, &s| fold(a, tag(seed, s), s));
                if self.acc != want {
                    return Err("data read back differs from data written".into());
                }
                Ok(())
            }
            Kind::RandWrite => {
                let mut buf = AlignedBuf::new(SECTOR);
                for _ in 0..64 {
                    let s = self.offsets[self.rng.below(self.offsets.len() as u64) as usize];
                    platform::read_at(ctx.file(), &mut buf, s * SECTOR as u64).map_err(io_err)?;
                    if read_stamp(&buf) != (tag(self.iter_seed, s), s) {
                        return Err(format!("sector {s} does not contain the data just written"));
                    }
                }
                Ok(())
            }
        }
    }

    fn work_per_run(&self) -> f64 {
        let ctx = self.ctx.borrow();
        match self.kind {
            Kind::SeqWrite | Kind::SeqRead => (ctx.blocks() * BLOCK as u64) as f64,
            Kind::RandRead | Kind::RandWrite => RAND_OPS as f64,
        }
    }

    fn notes(&self) -> Vec<String> {
        self.ctx.borrow().notes()
    }

    fn costly(&self) -> bool {
        self.kind == Kind::SeqWrite
    }
}

/// All storage benchmarks, sharing one test file of `size` bytes in `dir`.
/// `size` is rounded down to a whole number of MiB (minimum 64 MiB).
pub fn suite(dir: PathBuf, size: u64) -> Vec<Box<dyn Benchmark>> {
    let size = (size / BLOCK as u64).max(64) * BLOCK as u64;
    let ctx = Rc::new(RefCell::new(StorageCtx {
        dir,
        size,
        path: PathBuf::new(),
        file: None,
        direct: false,
        ram_backed: false,
        pool: None,
        content_seed: None,
        open_error: None,
    }));
    // Reads first: they then always see data written exactly once, just
    // before, instead of a drive worn down by the write tests.
    [Kind::SeqRead, Kind::RandRead, Kind::SeqWrite, Kind::RandWrite]
        .into_iter()
        .map(|k| Box::new(StorageBench::new(k, ctx.clone())) as Box<dyn Benchmark>)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::{HarnessConfig, Status, run_benchmark};

    #[test]
    fn storage_suite_runs_and_verifies() {
        let dir = std::env::temp_dir();
        let mut cfg = HarnessConfig::quick();
        cfg.fixed_iters = Some(2);
        cfg.warmup = std::time::Duration::ZERO;
        let mut rng = Rng::new(11);
        for mut b in suite(dir, 64 << 20) {
            let r = run_benchmark(b.as_mut(), &cfg, &mut rng);
            assert_eq!(r.status, Status::Passed, "{}: {:?}", r.name, r.status);
        }
    }

    #[test]
    fn aligned_buf_is_aligned() {
        let b = AlignedBuf::new(10_000);
        assert_eq!(b.as_ptr() as usize % ALIGN, 0);
        assert_eq!(b.len(), 10_000);
    }
}
