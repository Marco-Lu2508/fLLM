//! Direct file reads with several reads in flight.
//!
//! A memory-mapped model file is read by page faults: the kernel decides the read size and the queue depth, and on Linux a fault on
//! a cold NVMe reads about 128 KiB at queue depth one. `docs/moe-streaming.md` section 4 measured 45 MB/s for 4 KiB faults one after
//! another against about 5 GB/s for buffered random reads on the same drive. This module reads ranges of the model file with
//! `pread` from a small thread pool, so the depth is ours: a token's expert ranges of one layer, or the rows of a lookup table, are
//! issued together and overlap.
//!
//! Two ways to read, and the choice is the caller's:
//! * **Buffered** (the shared reader, the expert queue, the startup fill): the reads fill the page cache that the mapped views
//!   are faulted from, so `mincore`, eviction and the fault path stay valid and no byte is read twice. At queue depth a buffered
//!   read on this drive is as fast as an unbuffered one for these sizes (docs/direct-reads.md).
//! * **Direct** (`O_DIRECT` on Linux, `F_NOCACHE` on macOS, `FILE_FLAG_NO_BUFFERING` on Windows): reads past the page cache into
//!   owned buffers the caller consumes. Used by the table path when the user asks for it and the probe measures it fast; the
//!   hot-row cache in `table_read` keeps frequent rows in RAM.
//!
//! Rules that every read path in this module follows:
//! * **Never wrong data.** A short read is continued, a read past the end of the file is an error for that request, and a failed
//!   read is never reported as success with holes or zeros.
//! * **Refused direct reads fall back loudly, once.** Some file systems refuse unbuffered reads (tmpfs, some network and overlay
//!   file systems). At open time the module probes one aligned read; if the file system refuses, it prints why and switches that
//!   file to buffered `pread`. A runtime error in the middle of a request is an error, not a silent retry with different data.
//! * **Unaligned requests work everywhere.** Direct reads must start and end on the sector alignment (4096 bytes here, more where
//!   the file system asks for it). The reader rounds the request out to whole aligned blocks, keeps a small cache of the last
//!   block per worker, and copies the requested slice out.
//! * **Cancellation is cheap.** Every request carries an `Arc<AtomicBool>`; a cancelled request stops issuing new reads and its
//!   caller gets `Cancelled`. Reads already in flight finish (a few milliseconds). Single-row table reads run to completion
//!   (see `Embedding::row` in `rust_decoder.rs`): there is no per-request flag to connect them to, and one row is microseconds.
//! * **The warm case does not get slower.** Callers probe residency with one `mincore` over the whole range first (see
//!   [`crate::expert_cache::missing_runs`]); ranges that are already in the page cache are never re-read here. This module is
//!   only entered for ranges that are cold or predicted cold.
//!
//! The design (ticket with issue/collect split, page deduplication idea, thread pool instead of io_uring) follows the Strata
//! engine's direct reader (`engine/include/strata/ngram/ple_reader.hpp`, `engine/include/strata/platform/direct_file.hpp`; MIT
//! licence, see `THIRD_PARTY.md`). No new dependency: Linux `pread` on an `O_DIRECT` descriptor from a bounded thread pool gives
//! the same queue depth as io_uring for these read sizes, without a new crate.

use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;

/// How the reader was opened and what a report should say about it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Unbuffered reads past the page cache (`O_DIRECT` / `F_NOCACHE` / `FILE_FLAG_NO_BUFFERING`).
    Direct,
    /// The file system refused unbuffered reads (or the platform has none): ordinary buffered `pread`.
    Buffered,
}

impl Mode {
    pub fn label(self) -> &'static str {
        match self {
            Mode::Direct => "direct (past the page cache)",
            Mode::Buffered => "buffered (the file system refused direct reads)",
        }
    }
}

/// One aligned block read and its file offset (the rounded request the caller asked for).
#[derive(Clone, Debug)]
pub struct Block {
    pub offset: u64,
    pub data: Vec<u8>,
}

/// What one request returned, or why it did not.
#[derive(Debug)]
pub enum ReadError {
    /// The request was cancelled before it finished.
    Cancelled,
    /// A drive or file system error in the middle of the request.
    Io(io::Error),
    /// The range starts past the end of the file (or the file shrank while reading).
    UnexpectedEof { offset: u64, wanted: usize, got: usize },
}

impl std::fmt::Display for ReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            ReadError::Cancelled => write!(f, "read cancelled"),
            ReadError::Io(e) => write!(f, "read failed: {e}"),
            ReadError::UnexpectedEof { offset, wanted, got } => {
                write!(f, "unexpected end of file at offset {offset}: wanted {wanted} bytes, got {got} (did the model file shrink while the server runs?)")
            }
        }
    }
}

impl std::error::Error for ReadError {}

impl From<io::Error> for ReadError {
    fn from(e: io::Error) -> Self {
        ReadError::Io(e)
    }
}

pub type ReadResult<T> = Result<T, ReadError>;

/// Counters a caller can show beside a timing, so a measurement proves the feature was active.
#[derive(Default)]
pub struct Stats {
    /// Ranges submitted (one per layer or table gather, not per block).
    pub requests: AtomicU64,
    /// Aligned blocks read from storage.
    pub blocks: AtomicU64,
    /// Bytes handed to the operating system for reads (rounded blocks, so close to bytes from storage).
    pub bytes_os: AtomicU64,
    /// Bytes the callers asked for.
    pub bytes_wanted: AtomicU64,
    /// Requests that were cancelled before finishing.
    pub cancelled: AtomicU64,
    /// Requests that failed with an error in the middle.
    pub errors: AtomicU64,
    /// Ranges skipped because every block was already resident (the warm case: no read issued).
    pub skipped_resident: AtomicU64,
    /// Bytes of ranges skipped as resident.
    pub skipped_bytes: AtomicU64,
    /// Microseconds spent inside submissions (queueing to the pool).
    pub submit_us: AtomicU64,
    /// Microseconds callers spent waiting for their ranges.
    pub wait_us: AtomicU64,
    /// Reads issued by the startup fill.
    pub warm_blocks: AtomicU64,
    pub warm_bytes: AtomicU64,
    /// Largest number of block reads in flight at once (the queue depth a measurement reached).
    pub max_in_flight: AtomicU64,
    /// Block reads started.
    pub started: AtomicU64,
    /// Block reads skipped because a worker's last-block cache hit.
    pub cached_blocks: AtomicU64,
    /// Block reads in flight right now.
    in_flight: AtomicU64,
    /// Tests hold every read this long, so that the queue depth does not depend on the speed of the drive.
    #[cfg(test)]
    pub(crate) hold_ms: AtomicU64,
}

impl Stats {
    pub fn snapshot_line(&self) -> String {
        format!(
            "requests {} blocks {} bytes {} (wanted {}) cancelled {} errors {} skipped-resident {} ({} bytes) warm-blocks {} warm-bytes {} max-in-flight {} started {} cached {}",
            self.requests.load(Relaxed),
            self.blocks.load(Relaxed),
            self.bytes_os.load(Relaxed),
            self.bytes_wanted.load(Relaxed),
            self.cancelled.load(Relaxed),
            self.errors.load(Relaxed),
            self.skipped_resident.load(Relaxed),
            self.skipped_bytes.load(Relaxed),
            self.warm_blocks.load(Relaxed),
            self.warm_bytes.load(Relaxed),
            self.max_in_flight.load(Relaxed),
            self.started.load(Relaxed),
            self.cached_blocks.load(Relaxed),
        )
    }
}

/// The alignment direct reads of one file need (offset and length multiples), at least 4096.
pub fn sector_alignment(path: &Path) -> usize {
    imp::sector_alignment(path)
}

/// One file opened for direct reads, plus the pool that reads it.
///
/// The pool is shared (one per path, see [`DirectReader::shared`]) because a model file is read by the table path, the expert
/// path and the startup fill at the same time, and they must not each open their own queue. Dropping the last handle ends the
/// workers after the queued work.
///
/// For mapped model files the pool reads **buffered**: the point of the expert queue is to bring the pages into the page cache
/// that the compute threads fault from, and an unbuffered read (`O_DIRECT`) would throw the data away after copying it out. So
/// `shared` forces buffered mode; [`DirectReader::open`] keeps the caller's mode for table rows, where the bytes are consumed
/// from the reader itself (and even there a buffered read is usually faster, see docs/direct-reads.md). Buffered reads fill the
/// cache, so residency (`mincore`), eviction and the fault path all stay valid, and no second read of the same bytes happens.
pub struct DirectReader {
    inner: Arc<Inner>,
}

struct Inner {
    path: PathBuf,
    mode: Mode,
    /// Why direct mode was refused, when it was (printed once at open, kept for reports).
    refused: Option<String>,
    alignment: usize,
    file_len: u64,
    block: usize,
    pool: Pool,
    stats: Arc<Stats>,
}

impl DirectReader {
    /// Open `path` and probe whether unbuffered reads work. `block` is the aligned block size (rounded up to the alignment);
    /// `workers` is the queue depth (0 means a default of 4).
    ///
    /// A refusal (tmpfs, network or overlay file system, `EINVAL` on the probe) is printed with its reason and falls back to
    /// buffered reads for this file. An error that is not a refusal (a missing file) is returned.
    pub fn open(path: &Path, block: usize, workers: usize) -> io::Result<Arc<Self>> {
        Self::open_in_mode(path, block, workers, false).map(|r| r.expect("an opened reader"))
    }

    /// Like [`DirectReader::open`], but reads through the page cache on purpose (the expert queue and the startup fill:
    /// the pages must stay). The probe is then skipped and the mode reports buffered.
    #[cfg(test)]
    pub(crate) fn open_buffered(path: &Path, block: usize, workers: usize) -> io::Result<Arc<Self>> {
        Self::open_in_mode(path, block, workers, true).map(|r| r.expect("an opened reader"))
    }

    fn open_in_mode(path: &Path, block: usize, workers: usize, force_buffered: bool) -> io::Result<Option<Arc<Self>>> {
        let alignment = sector_alignment(path);
        let block = block.max(alignment);
        let (mode, refused) = if force_buffered {
            (Mode::Buffered, None)
        } else {
            imp::probe(path, alignment)
        };
        let file_len = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        if let Some(why) = &refused {
            eprintln!(
                "[fllm-rs] direct reads refused for {} ({why}); using buffered reads for this file instead (docs/direct-reads.md)",
                path.display()
            );
        }
        let stats = Arc::new(Stats::default());
        let pool = Pool::spawn(path.to_path_buf(), mode, workers, Arc::clone(&stats));
        Ok(Some(Arc::new(Self {
            inner: Arc::new(Inner {
                path: path.to_path_buf(),
                mode,
                refused,
                alignment,
                file_len,
                block,
                pool,
                stats,
            }),
        })))
    }

    /// The reader for `path` from the process-wide registry, opened on first use. `None` when the file cannot be opened at all
    /// (the caller then uses the mapped bytes, which is the path every model took before this module existed).
    ///
    /// The shared reader is **buffered**: the expert queue and the startup fill need the pages to stay in the page
    /// cache. Buffered reads at queue depth measured on this drive are as fast as unbuffered ones for these sizes
    /// (docs/direct-reads.md), and they keep `mincore` and eviction meaningful.
    pub fn shared(path: &Path) -> Option<Arc<Self>> {
        Self::shared_keyed(path, true)
    }

    /// The reader for `path` used by lookup tables: probed, so an unbuffered file system gives unbuffered reads
    /// (the bytes are consumed by the caller, nothing needs the page cache). Kept apart from [`DirectReader::shared`]
    /// in the registry, because the expert queue reads the same file buffered on purpose and the two modes are
    /// different readers with different pools.
    pub fn shared_for_tables(path: &Path) -> Option<Arc<Self>> {
        Self::shared_keyed(path, false)
    }

    fn shared_keyed(path: &Path, buffered: bool) -> Option<Arc<Self>> {
        static REGISTRY: Mutex<Option<HashMap<(PathBuf, bool), Weak>>> = Mutex::new(None);
        type Weak = std::sync::Weak<DirectReader>;
        let key = (path.to_path_buf(), buffered);
        {
            let mut reg = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
            let map = reg.get_or_insert_with(HashMap::new);
            if let Some(weak) = map.get(&key) {
                if let Some(r) = weak.upgrade() {
                    return Some(r);
                }
            }
        }
        let reader = Self::open_in_mode(path, DEFAULT_BLOCK, DEFAULT_WORKERS, buffered).ok()??;
        let mut reg = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
        reg.get_or_insert_with(HashMap::new).insert(key, Arc::downgrade(&reader));
        Some(reader)
    }

    pub fn mode(&self) -> Mode {
        self.inner.mode
    }

    /// Why direct reads were refused for this file, if they were.
    pub fn refused(&self) -> Option<&str> {
        self.inner.refused.as_deref()
    }

    pub fn path(&self) -> &Path {
        &self.inner.path
    }

    pub fn len(&self) -> u64 {
        self.inner.file_len
    }

    pub fn is_empty(&self) -> bool {
        self.inner.file_len == 0
    }

    pub fn alignment(&self) -> usize {
        self.inner.alignment
    }

    pub fn stats(&self) -> &Arc<Stats> {
        &self.inner.stats
    }

    /// One line for the start report: what reads this file, and why.
    pub fn describe(&self) -> String {
        format!(
            "direct reader {}: {} (alignment {} bytes, block {} bytes)",
            self.inner.path.display(),
            self.inner.mode.label(),
            self.inner.alignment,
            self.inner.block,
        )
    }

    /// Read `[offset, offset + len)` exactly (short only past the end of the file, see `ReadError`).
    /// Blocks run on the pool in parallel; `cancel` stops issuing new blocks.
    pub fn read_range(&self, offset: u64, len: usize, cancel: &Arc<AtomicBool>) -> ReadResult<Vec<u8>> {
        let started = Instant::now();
        let s = &self.inner.stats;
        s.requests.fetch_add(1, Relaxed);
        s.bytes_wanted.fetch_add(len as u64, Relaxed);
        let result = self.read_range_inner(offset, len, cancel, false);
        s.wait_us.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
        match &result {
            Err(ReadError::Cancelled) => {
                s.cancelled.fetch_add(1, Relaxed);
            }
            Err(_) => {
                s.errors.fetch_add(1, Relaxed);
            }
            Ok(_) => {}
        }
        result
    }

    /// Read several ranges at once (the missing experts of one layer, the rows of one token): the blocks of all ranges go to
    /// the pool together, so the queue stays deep. Returns one buffer per range, in order. An error in any range fails the call.
    pub fn read_ranges(&self, ranges: &[(u64, usize)], cancel: &Arc<AtomicBool>) -> ReadResult<Vec<Vec<u8>>> {
        let started = Instant::now();
        let s = &self.inner.stats;
        s.requests.fetch_add(1, Relaxed);
        for &(_, len) in ranges {
            s.bytes_wanted.fetch_add(len as u64, Relaxed);
        }
        let result = self.read_many_inner(ranges, cancel, false);
        s.wait_us.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
        match &result {
            Err(ReadError::Cancelled) => {
                s.cancelled.fetch_add(1, Relaxed);
            }
            Err(_) => {
                s.errors.fetch_add(1, Relaxed);
            }
            Ok(_) => {}
        }
        result
    }

    /// The rounded blocks one range needs: `(file offset, bytes)` pairs. Every block is `block` bytes except the
    /// last one of the aligned span, which is shorter when the span ends mid-block. The block that holds the end of the
    /// file comes back shorter; that is an error only when the requested bytes themselves lie past the end.
    fn blocks_of(&self, offset: u64, len: usize) -> Vec<(u64, usize)> {
        if len == 0 {
            return Vec::new();
        }
        let align = self.inner.alignment as u64;
        let block = self.inner.block as u64;
        let start = offset / align * align;
        let end = offset.saturating_add(len as u64);
        let end_aligned = end.div_ceil(align) * align;
        let mut out = Vec::new();
        let mut at = start;
        while at < end_aligned {
            let want = (block).min(end_aligned - at);
            out.push((at, want as usize));
            at += block;
        }
        out
    }

    fn read_range_inner(&self, offset: u64, len: usize, cancel: &Arc<AtomicBool>, warm: bool) -> ReadResult<Vec<u8>> {
        if cancel.load(Relaxed) {
            return Err(ReadError::Cancelled);
        }
        if len == 0 {
            return Ok(Vec::new());
        }
        // Aligned requests take the same block path as unaligned ones: `blocks_of` splits them into block-sized
        // pieces, so `read_blocks` can run them on several workers at once.
        let blocks = self.blocks_of(offset, len);
        let got = self.inner.pool.read_blocks(&blocks, cancel, warm)?;
        let mut out = vec![0u8; len];
        let filled = assemble(offset, len, &blocks, &got, &mut out);
        if filled < len {
            return Err(ReadError::UnexpectedEof { offset, wanted: len, got: filled });
        }
        Ok(out)
    }

    fn read_many_inner(&self, ranges: &[(u64, usize)], cancel: &Arc<AtomicBool>, warm: bool) -> ReadResult<Vec<Vec<u8>>> {
        if cancel.load(Relaxed) {
            return Err(ReadError::Cancelled);
        }
        // one block map for every range: blocks shared between ranges are read once
        let mut plan: Vec<(u64, usize)> = Vec::new();
        for &(offset, len) in ranges {
            plan.extend(self.blocks_of(offset, len));
        }
        plan = coalesce(&plan);
        let got = self.inner.pool.read_blocks(&plan, cancel, warm)?;
        // The got blocks are sorted and coalesced, so each requested range is covered by one or more of them.
        // Slice each range out by binary search on the block start, not by an exact-offset map (a merged block
        // starts before the range).
        let mut out = Vec::with_capacity(ranges.len());
        for &(offset, len) in ranges {
            if len == 0 {
                out.push(Vec::new());
                continue;
            }
            let mut buf = vec![0u8; len];
            let want_end = offset + len as u64;
            let from = got.partition_point(|b| b.offset + b.data.len() as u64 <= offset);
            let mut filled = 0usize;
            for block in &got[from..] {
                if block.offset >= want_end {
                    break;
                }
                let piece_start = block.offset;
                let piece_end = block.offset + block.data.len() as u64;
                let copy_start = piece_start.max(offset);
                let copy_end = piece_end.min(want_end);
                if copy_end <= copy_start {
                    continue;
                }
                let src = (copy_start - piece_start) as usize;
                let dst = (copy_start - offset) as usize;
                let n = (copy_end - copy_start) as usize;
                buf[dst..dst + n].copy_from_slice(&block.data[src..src + n]);
                filled += n;
            }
            if filled < len {
                return Err(ReadError::UnexpectedEof { offset, wanted: len, got: filled });
            }
            out.push(buf);
        }
        Ok(out)
    }

    /// Read `rows` of a table with row size `row_bytes` starting at `table_offset`, together in one deep queue. Row `i` of the
    /// result is the row `rows[i]`. A row past the table end is an error (the table geometry was validated at load; a short
    /// file is a truncated model, not a zero row).
    pub fn read_rows(&self, table_offset: u64, row_bytes: usize, rows: &[u64], cancel: &Arc<AtomicBool>) -> ReadResult<Vec<Vec<u8>>> {
        let ranges: Vec<(u64, usize)> = rows.iter().map(|&r| (table_offset.saturating_add(r.saturating_mul(row_bytes as u64)), row_bytes)).collect();
        // rows on the same aligned block share one block read inside read_ranges
        self.read_ranges(&ranges, cancel)
    }

    /// Fill the page cache with `[offset, offset + len)` in large sequential pieces on the pool (the startup fill). Stops when
    /// `cancel` is set or `budget` bytes were issued. Returns the bytes issued. This is the `posix_fadvise(WILLNEED)` fill done
    /// by reading: reading is what brings pages in on every platform, and the block cache of the pool keeps it one deep queue.
    pub fn warm_range(&self, offset: u64, len: usize, budget: u64, cancel: &Arc<AtomicBool>) -> u64 {
        let mut issued = 0u64;
        let mut at = offset;
        let end = offset.saturating_add(len as u64);
        let align = self.inner.alignment as u64;
        at -= at % align;
        while at < end && issued < budget && !cancel.load(Relaxed) {
            let take = ((end - at).min(16 << 20) as usize).min((budget - issued) as usize);
            if take == 0 {
                break;
            }
            match self.read_range_inner(at, take, cancel, true) {
                Ok(_) => {
                    issued += take as u64;
                    at += take as u64;
                }
                Err(_) => break,
            }
        }
        issued
    }
}

/// Sort ranges by offset and join neighbours (touching or overlapping) into one larger read. Adjacent experts of one
/// layer in one file are often contiguous; one big read is cheaper than many small ones, and digestion of the result
/// (`read_many_inner`) still slices them back out by offset.
pub fn coalesce(ranges: &[(u64, usize)]) -> Vec<(u64, usize)> {
    let mut sorted: Vec<(u64, usize)> = ranges.iter().copied().filter(|&(_, len)| len > 0).collect();
    sorted.sort();
    let mut out: Vec<(u64, usize)> = Vec::new();
    for (off, len) in sorted {
        match out.last_mut() {
            Some(last) if off <= last.0.saturating_add(last.1 as u64) => {
                let end = last.0 + last.1 as u64;
                let new_end = (off + len as u64).max(end);
                last.1 = (new_end - last.0) as usize;
            }
            _ => out.push((off, len)),
        }
    }
    out
}

/// Copy the requested slice out of the aligned blocks `got` (assembled in block order). Returns the bytes copied: fewer than `len` when
/// the file ends inside the range.
fn assemble(offset: u64, len: usize, blocks: &[(u64, usize)], got: &[Block], out: &mut [u8]) -> usize {
    debug_assert_eq!(out.len(), len);
    debug_assert_eq!(blocks.len(), got.len());
    let mut filled = 0;
    for block in got {
        if block.data.is_empty() {
            continue;
        }
        // file bytes [block.offset, block.offset + piece) map to out [(block.offset - offset), ...), clipped to the request
        let piece_start = block.offset;
        let piece_end = block.offset + block.data.len() as u64;
        let want_start = offset;
        let want_end = offset + len as u64;
        let copy_file_start = piece_start.max(want_start);
        let copy_file_end = piece_end.min(want_end);
        if copy_file_end <= copy_file_start {
            continue;
        }
        let src = (copy_file_start - piece_start) as usize;
        let dst = (copy_file_start - want_start) as usize;
        let n = ((copy_file_end - copy_file_start) as usize).min(block.data.len() - src).min(out.len() - dst);
        out[dst..dst + n].copy_from_slice(&block.data[src..src + n]);
        filled += n;
    }
    filled
}

pub const DEFAULT_BLOCK: usize = 1 << 20;
pub const DEFAULT_WORKERS: usize = 4;

/// A bounded thread pool doing the actual `pread`s. One job per block: the blocks of a request are distributed over all
/// workers, so the depth is the configured worker count (counted in `Stats::max_in_flight`), never one. Cancellation is
/// checked between blocks: in-flight blocks (one per worker) finish.
struct Pool {
    tx: Option<mpsc::Sender<Job>>,
    stats: Arc<Stats>,
}

enum Job {
    ReadBlock { offset: u64, len: usize, cancel: Arc<AtomicBool>, reply: mpsc::SyncSender<ReadResult<Block>> },
}

impl Pool {
    fn spawn(path: PathBuf, mode: Mode, workers: usize, stats: Arc<Stats>) -> Self {
        let workers = workers.clamp(1, 16);
        let (tx, rx) = mpsc::channel::<Job>();
        let queue = Arc::new(Mutex::new(Some(rx)));
        let mut handles = Vec::new();
        for _ in 0..workers {
            let queue = Arc::clone(&queue);
            let path = path.clone();
            let stats = Arc::clone(&stats);
            let handle = std::thread::Builder::new()
                .name("fllm-direct-io".into())
                .spawn(move || {
                    // each worker opens its own descriptor: pread does not move a shared offset, but Windows overlapped
                    // reads keep per-handle state in the OVERLAPPED struct, and a private handle is the portable rule.
                    let Ok(file) = FileBox::open(&path, mode) else { return };
                    let mut cache: Option<Block> = None;
                    loop {
                        // take one job from the shared receiver
                        let job = {
                            let guard = queue.lock().unwrap_or_else(|e| e.into_inner());
                            match guard.as_ref().and_then(|r| r.recv().ok()) {
                                Some(j) => j,
                                None => return,
                            }
                        };
                        let Job::ReadBlock { offset, len, cancel, reply } = job;
                        let result = if cancel.load(Relaxed) {
                            Err(ReadError::Cancelled)
                        } else if let Some(c) = &cache {
                            if c.offset == offset && c.data.len() >= len {
                                stats.cached_blocks.fetch_add(1, Relaxed);
                                Ok(Block { offset, data: c.data[..len].to_vec() })
                            } else {
                                read_one(&file, offset, len, &cancel, &stats, &mut cache)
                            }
                        } else {
                            read_one(&file, offset, len, &cancel, &stats, &mut cache)
                        };
                        let _ = reply.send(result);
                    }
                });
            if let Ok(h) = handle {
                handles.push(h);
            }
        }
        // join handles are kept by dropping them detached; shutdown is by dropping the channel (workers see `None`).
        drop(handles);
        Self { tx: Some(tx), stats }
    }

    fn read_blocks(&self, blocks: &[(u64, usize)], cancel: &Arc<AtomicBool>, warm: bool) -> ReadResult<Vec<Block>> {
        let started = Instant::now();
        let out = self.read_blocks_inner(blocks, cancel, warm);
        self.stats.submit_us.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
        out
    }

    fn read_blocks_inner(&self, blocks: &[(u64, usize)], cancel: &Arc<AtomicBool>, warm: bool) -> ReadResult<Vec<Block>> {
        if blocks.is_empty() {
            return Ok(Vec::new());
        }
        let Some(tx) = &self.tx else { return Err(ReadError::Io(io::Error::new(io::ErrorKind::BrokenPipe, "direct reader pool is shut down"))) };
        // One job per block, all submitted before any reply is collected, so every worker takes one and reads in
        // parallel (the old code sent one job with all blocks, which one worker then read alone at depth one).
        let (reply_tx, reply_rx) = mpsc::sync_channel::<ReadResult<Block>>(blocks.len());
        for &(offset, len) in blocks {
            if cancel.load(Relaxed) {
                return Err(ReadError::Cancelled);
            }
            tx.send(Job::ReadBlock { offset, len, cancel: Arc::clone(cancel), reply: reply_tx.clone() })
                .map_err(|_| ReadError::Io(io::Error::new(io::ErrorKind::BrokenPipe, "direct reader pool is shut down")))?;
        }
        // The replies arrive in completion order, not block order; sort by offset on the way out (blocks are unique).
        let mut out: Vec<Block> = Vec::with_capacity(blocks.len());
        let mut first_err: Option<ReadError> = None;
        for _ in 0..blocks.len() {
            match reply_rx.recv() {
                Ok(Ok(block)) => out.push(block),
                Ok(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                Err(_) => {
                    first_err = first_err.or(Some(ReadError::Io(io::Error::new(io::ErrorKind::BrokenPipe, "direct reader worker ended early"))));
                    break;
                }
            }
        }
        if let Some(e) = first_err {
            return Err(e);
        }
        out.sort_by_key(|b| b.offset);
        self.stats.blocks.fetch_add(out.len() as u64, Relaxed);
        let bytes: u64 = out.iter().map(|b| b.data.len() as u64).sum();
        self.stats.bytes_os.fetch_add(bytes, Relaxed);
        if warm {
            self.stats.warm_blocks.fetch_add(out.len() as u64, Relaxed);
            self.stats.warm_bytes.fetch_add(bytes, Relaxed);
        }
        Ok(out)
    }
}

fn read_one(file: &FileBox, offset: u64, len: usize, cancel: &Arc<AtomicBool>, stats: &Stats, cache: &mut Option<Block>) -> ReadResult<Block> {
    // Count the read in flight around the syscall (the queue depth a measurement reached).
    let now = stats.in_flight.fetch_add(1, Relaxed) + 1;
    stats.started.fetch_add(1, Relaxed);
    stats.max_in_flight.fetch_max(now, Relaxed);
    #[cfg(test)]
    std::thread::sleep(std::time::Duration::from_millis(stats.hold_ms.load(Relaxed)));
    // O_DIRECT also wants the buffer itself sector-aligned; a plain Vec<u8> is not.
    // Read into a 4096-aligned scratch buffer and copy the block out.
    let mut scratch = imp::AlignedBuf::new(len);
    let result = file.read_at_most(&mut scratch[..], offset, cancel);
    stats.in_flight.fetch_sub(1, Relaxed);
    // the block that holds the end of the file comes back shorter: the caller compares with what it asked for
    let buf: Vec<u8> = scratch[..result?].to_vec();
    *cache = Some(Block { offset, data: buf.clone() });
    Ok(Block { offset, data: buf })
}

impl Drop for Pool {
    fn drop(&mut self) {
        // Dropping the sender ends the channel; the workers see `None` and exit after the queued work.
        self.tx.take();
    }
}

/// One open file for `pread`-style reads.
trait OpenFile: Sized {
    fn open(path: &Path, mode: Mode) -> io::Result<Self>;
    /// Fills `buf` from `offset` and returns the bytes read: fewer than `buf.len()` only when the file ends inside the buffer
    /// (short reads before that are continued here).
    fn read_at_most(&self, buf: &mut [u8], offset: u64, cancel: &Arc<AtomicBool>) -> ReadResult<usize>;
}

#[cfg(unix)]
mod imp {
    use super::*;
    #[cfg(target_os = "macos")]
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::FileExt;

    #[cfg(target_os = "macos")]
    extern "C" {
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    }

    /// The value depends on the processor family: 0o40000 is `O_DIRECTORY` on ARM and PowerPC.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    const O_DIRECT: i32 = if cfg!(any(target_arch = "aarch64", target_arch = "arm")) {
        0o200000
    } else if cfg!(any(target_arch = "powerpc", target_arch = "powerpc64")) {
        0o400000
    } else if cfg!(any(target_arch = "mips", target_arch = "mips64")) {
        0o100000
    } else {
        0o40000
    };
    #[cfg(target_os = "macos")]
    const F_NOCACHE: i32 = 2;

    pub fn sector_alignment(path: &Path) -> usize {
        // Linux: STATX_DIOALIGN gives the file system alignment; without it (or on macOS) 4096 is the safe floor, and the probe
        // below proves a 4096-aligned read works. A drive that needs more refuses the probe and the file falls back buffered.
        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            if let Some(a) = statx_dioalign(path) {
                return a.clamp(4096, 1 << 20);
            }
        }
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        let _ = path;
        4096
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn statx_dioalign(path: &Path) -> Option<usize> {
        // struct statx is large; read only the dio fields at their offsets (kernel struct statx layout, stable since 5.4 for these).
        #[repr(C)]
        struct StatxTimestamp {
            sec: i64,
            nsec: u32,
            _pad: i32,
        }
        #[repr(C)]
        struct Statx {
            mask: u32,
            blksize: u32,
            attributes: u64,
            nlink: u32,
            uid: u32,
            gid: u32,
            mode: u16,
            _spare0: [u16; 1],
            ino: u64,
            size: u64,
            blocks: u64,
            attributes_mask: u64,
            atime: StatxTimestamp,
            btime: StatxTimestamp,
            ctime: StatxTimestamp,
            mtime: StatxTimestamp,
            rdev_major: u32,
            rdev_minor: u32,
            dev_major: u32,
            dev_minor: u32,
            mnt_id: u64,
            dio_mem_align: u32,
            dio_offset_align: u32,
            spare3: [u64; 12],
        }
        extern "C" {
            fn statx(dirfd: i32, path: *const u8, flags: i32, mask: u32, buf: *mut Statx) -> i32;
        }
        const AT_FDCWD: i32 = -100;
        const STATX_DIOALIGN: u32 = 0x2000;
        let cpath = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).ok()?;
        let mut st = Statx {
            mask: 0,
            blksize: 0,
            attributes: 0,
            nlink: 0,
            uid: 0,
            gid: 0,
            mode: 0,
            _spare0: [0],
            ino: 0,
            size: 0,
            blocks: 0,
            attributes_mask: 0,
            atime: StatxTimestamp { sec: 0, nsec: 0, _pad: 0 },
            btime: StatxTimestamp { sec: 0, nsec: 0, _pad: 0 },
            ctime: StatxTimestamp { sec: 0, nsec: 0, _pad: 0 },
            mtime: StatxTimestamp { sec: 0, nsec: 0, _pad: 0 },
            rdev_major: 0,
            rdev_minor: 0,
            dev_major: 0,
            dev_minor: 0,
            mnt_id: 0,
            dio_mem_align: 0,
            dio_offset_align: 0,
            spare3: [0; 12],
        };
        // Links are followed: the model cache of Hugging Face consists of them.
        // SAFETY: `st` is a valid statx buffer; the path is NUL terminated.
        let r = unsafe { statx(AT_FDCWD, cpath.as_ptr().cast(), 0, STATX_DIOALIGN, &mut st) };
        if r != 0 || st.mask & STATX_DIOALIGN == 0 {
            return None;
        }
        let a = (st.dio_mem_align).max(st.dio_offset_align);
        (a > 0 && a.is_power_of_two()).then_some(a as usize)
    }

    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    fn statx_dioalign(_path: &Path) -> Option<usize> {
        None
    }

    pub struct UnixFile {
        file: std::fs::File,
    }

    pub type PlatformFile = UnixFile;

    impl super::OpenFile for UnixFile {
        fn open(path: &Path, mode: Mode) -> io::Result<Self> {
            let mut opts = std::fs::OpenOptions::new();
            opts.read(true);
            #[cfg(any(target_os = "linux", target_os = "android", target_os = "macos"))]
            {
                use std::os::unix::fs::OpenOptionsExt;
                if mode == Mode::Direct {
                    #[cfg(any(target_os = "linux", target_os = "android"))]
                    opts.custom_flags(O_DIRECT);
                    // macOS has no O_DIRECT; F_NOCACHE is set with fcntl after open.
                }
            }
            let file = opts.open(path)?;
            #[cfg(target_os = "macos")]
            if mode == Mode::Direct {
                // SAFETY: F_NOCACHE on our own descriptor; failure means the file system refused it.
                let r = unsafe { fcntl(file.as_raw_fd(), F_NOCACHE, 1) };
                if r != 0 {
                    return Err(io::Error::last_os_error());
                }
            }
            Ok(Self { file })
        }

        fn read_at_most(&self, buf: &mut [u8], offset: u64, cancel: &Arc<AtomicBool>) -> ReadResult<usize> {
            let mut done = 0usize;
            while done < buf.len() {
                if cancel.load(Relaxed) {
                    return Err(ReadError::Cancelled);
                }
                let n = self
                    .file
                    .read_at(&mut buf[done..], offset + done as u64)
                    .map_err(ReadError::Io)?;
                done += n;
                if n == 0 || (done < buf.len() && self.file.metadata().is_ok_and(|m| offset + done as u64 >= m.len())) {
                    break; // the end of the file; an unbuffered read must not go on from there, because the offset is off the sector grid
                }
            }
            Ok(done)
        }
    }

    fn probe_one(path: &Path, alignment: usize) -> io::Result<()> {
        let file = UnixFile::open(path, Mode::Direct)?;
        let file_len = file.file.metadata().map(|m| m.len()).unwrap_or(0);
        if file_len < alignment as u64 {
            return Ok(());
        }
        // Probe at offset 0 with a full aligned block: a probe in the last partial block would be refused for its
        // short length, not for the file system, and would misreport a good drive as buffered.
        let at = 0u64;
        // O_DIRECT wants the buffer sector-aligned too; a plain Vec<u8> is only 16-byte aligned, so probe with an aligned one.
        let mut aligned = AlignedBuf::new(alignment);
        file.file.read_exact_at(&mut aligned[..], at)?;
        Ok(())
    }

    pub struct AlignedBuf {
        raw: Vec<u8>,
        skip: usize,
        len: usize,
    }

    impl AlignedBuf {
        pub fn new(len: usize) -> Self {
            // Over-allocate and start at a 4096 boundary inside the same allocation (a copy into a fresh Vec would
            // lose the alignment again). The Vec keeps the base allocation alive; `skip` is the offset to alignment.
            let raw = vec![0u8; len + 4096];
            let base = raw.as_ptr() as usize;
            let skip = (align_up(base, 4096) - base) as usize;
            Self { raw, skip, len }
        }
    }

    impl std::ops::Deref for AlignedBuf {
        type Target = [u8];
        fn deref(&self) -> &[u8] {
            &self.raw[self.skip..self.skip + self.len]
        }
    }
    impl std::ops::DerefMut for AlignedBuf {
        fn deref_mut(&mut self) -> &mut [u8] {
            &mut self.raw[self.skip..self.skip + self.len]
        }
    }

    fn align_up(v: usize, a: usize) -> usize {
        v.div_ceil(a) * a
    }

    pub fn probe(path: &Path, alignment: usize) -> (Mode, Option<String>) {
        match probe_one(path, alignment) {
            Ok(()) => (Mode::Direct, None),
            Err(e) => {
                let raw = e;
                let why = format!("{raw} (kind {})", raw.kind() as u8);
                (Mode::Buffered, Some(why))
            }
        }
    }
}

#[cfg(windows)]
mod imp {
    use super::*;
    use std::ffi::c_void;
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::AsRawHandle;

    const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
    const FILE_FLAG_OVERLAPPED: u32 = 0x4000_0000;
    const ERROR_IO_PENDING: i32 = 997;
    /// A read that starts at or past the end of the file.
    const ERROR_HANDLE_EOF: i32 = 38;

    #[repr(C)]
    struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset: u32,
        offset_high: u32,
        event: *mut c_void,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn ReadFile(handle: *mut c_void, buf: *mut u8, to_read: u32, read: *mut u32, overlapped: *mut Overlapped) -> i32;
        fn GetOverlappedResult(handle: *mut c_void, overlapped: *mut Overlapped, transferred: *mut u32, wait: i32) -> i32;
        fn GetLastError() -> u32;
    }

    pub fn sector_alignment(_path: &Path) -> usize {
        // Windows: 4096 is the contract this module programs to; a volume needing more refuses the probe and falls back.
        4096
    }

    pub struct WinFile {
        handle: *mut c_void,
        mode: Mode,
        _file: std::fs::File,
    }

    pub type PlatformFile = WinFile;

    // SAFETY: the raw handle is owned by `_file`; the OVERLAPPED is stack-local per call and waited on before return.
    unsafe impl Send for WinFile {}
    unsafe impl Sync for WinFile {}

    impl super::OpenFile for WinFile {
        fn open(path: &Path, mode: Mode) -> io::Result<Self> {
            let mut opts = std::fs::OpenOptions::new();
            opts.read(true);
            if mode == Mode::Direct {
                opts.custom_flags(FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED);
            }
            let file = opts.open(path)?;
            let handle = file.as_raw_handle();
            Ok(Self { handle, mode, _file: file })
        }

        fn read_at_most(&self, buf: &mut [u8], offset: u64, cancel: &Arc<AtomicBool>) -> ReadResult<usize> {
            let mut done = 0usize;
            while done < buf.len() {
                if cancel.load(Relaxed) {
                    return Err(ReadError::Cancelled);
                }
                if self.mode == Mode::Direct {
                    // The OVERLAPPED offset is absolute: a continued read after a short transfer must advance by `done`.
                    let at = offset + done as u64;
                    let mut ov = Overlapped { internal: 0, internal_high: 0, offset: at as u32, offset_high: (at >> 32) as u32, event: std::ptr::null_mut() };
                    let mut transferred: u32 = 0;
                    // SAFETY: `buf` is valid for the whole call; the overlapped call is waited on before it returns.
                    let started = unsafe { ReadFile(self.handle, buf[done..].as_mut_ptr(), (buf.len() - done) as u32, &mut transferred, &mut ov) };
                    if started == 0 {
                        // ERROR_IO_PENDING means the read is in flight: wait for it. Any other error is real.
                        // SAFETY: `ov` describes the in-flight read above.
                        let err = unsafe { GetLastError() } as i32;
                        if err == ERROR_HANDLE_EOF {
                            break;
                        }
                        if err != ERROR_IO_PENDING {
                            return Err(ReadError::Io(io::Error::from_raw_os_error(err)));
                        }
                        // SAFETY: wait for the overlapped read to finish.
                        let ok = unsafe { GetOverlappedResult(self.handle, &mut ov, &mut transferred, 1) };
                        if ok == 0 {
                            let e = io::Error::last_os_error();
                            if e.raw_os_error() == Some(ERROR_HANDLE_EOF) {
                                break;
                            }
                            return Err(ReadError::Io(e));
                        }
                    }
                    done += transferred as usize;
                    if transferred == 0 || (done < buf.len() && self._file.metadata().is_ok_and(|m| offset + done as u64 >= m.len())) {
                        break; // the end of the file; an unbuffered read must not go on from there, because the offset is off the sector grid
                    }
                } else {
                    // Buffered fallback on Windows: seek this worker's own handle, then read. Each worker owns its
                    // handle, so the seek does not race another worker.
                    use std::io::{Read, Seek, SeekFrom};
                    let mut f = &self._file;
                    f.seek(SeekFrom::Start(offset + done as u64)).map_err(ReadError::Io)?;
                    match f.read(&mut buf[done..]) {
                        Ok(0) => break,
                        Ok(n) => done += n,
                        Err(e) => return Err(ReadError::Io(e)),
                    }
                }
            }
            Ok(done)
        }
    }

    /// A 4096-aligned buffer (Windows direct reads want aligned buffers too). Same shape as the Unix one.
    pub struct AlignedBuf {
        raw: Vec<u8>,
        skip: usize,
        len: usize,
    }

    impl AlignedBuf {
        pub fn new(len: usize) -> Self {
            let raw = vec![0u8; len + 4096];
            let base = raw.as_ptr() as usize;
            let skip = (align_up(base, 4096) - base) as usize;
            Self { raw, skip, len }
        }
    }

    impl std::ops::Deref for AlignedBuf {
        type Target = [u8];
        fn deref(&self) -> &[u8] {
            &self.raw[self.skip..self.skip + self.len]
        }
    }
    impl std::ops::DerefMut for AlignedBuf {
        fn deref_mut(&mut self) -> &mut [u8] {
            &mut self.raw[self.skip..self.skip + self.len]
        }
    }

    fn align_up(v: usize, a: usize) -> usize {
        v.div_ceil(a) * a
    }

    fn probe_one(path: &Path, alignment: usize) -> io::Result<()> {
        let file = WinFile::open(path, Mode::Direct)?;
        let file_len = file._file.metadata().map(|m| m.len()).unwrap_or(0);
        if file_len < alignment as u64 {
            return Ok(());
        }
        // Probe at offset 0 with a full aligned block (the same rule as Unix: the last partial block would be
        // refused for its short length, not for the file system).
        let mut aligned = AlignedBuf::new(alignment);
        file.read_at_most(&mut aligned[..], 0, &Arc::new(AtomicBool::new(false))).map_err(|e| match e {
            ReadError::Io(io) => io,
            ReadError::Cancelled => io::Error::new(io::ErrorKind::Interrupted, "probe cancelled"),
            ReadError::UnexpectedEof { offset, wanted, got } => io::Error::new(io::ErrorKind::UnexpectedEof, format!("probe at {offset}: wanted {wanted}, got {got}")),
        })?;
        Ok(())
    }

    pub fn probe(path: &Path, alignment: usize) -> (Mode, Option<String>) {
        match probe_one(path, alignment) {
            Ok(()) => (Mode::Direct, None),
            Err(e) => (Mode::Buffered, Some(format!("{e} (kind {})", e.kind() as u8))),
        }
    }
}

#[cfg(not(any(unix, windows)))]
mod imp {
    use super::*;
    pub fn sector_alignment(_path: &Path) -> usize {
        4096
    }
    pub struct StubFile(std::fs::File);
    pub type PlatformFile = StubFile;
    impl super::OpenFile for StubFile {
        fn open(path: &Path, _mode: Mode) -> io::Result<Self> {
            Ok(Self(std::fs::File::open(path)?))
        }
        fn read_at_most(&self, _buf: &mut [u8], _offset: u64, _cancel: &Arc<AtomicBool>) -> ReadResult<usize> {
            Err(ReadError::Io(io::Error::new(io::ErrorKind::Unsupported, "direct reads are not available on this platform")))
        }
    }
    pub fn probe(_path: &Path, _alignment: usize) -> (Mode, Option<String>) {
        (Mode::Buffered, Some("no direct-read platform code".into()))
    }
}

use imp::PlatformFile;

trait OpenFileDyn: Send + Sync {
    fn read_at_most_dyn(&self, buf: &mut [u8], offset: u64, cancel: &Arc<AtomicBool>) -> ReadResult<usize>;
}

impl<T: OpenFile + Send + Sync> OpenFileDyn for T {
    fn read_at_most_dyn(&self, buf: &mut [u8], offset: u64, cancel: &Arc<AtomicBool>) -> ReadResult<usize> {
        self.read_at_most(buf, offset, cancel)
    }
}

struct FileBox(Option<Box<dyn OpenFileDyn>>);

impl FileBox {
    fn open(path: &Path, mode: Mode) -> io::Result<Self> {
        let f: Box<dyn OpenFileDyn> = Box::new(PlatformFile::open(path, mode)?);
        Ok(Self(Some(f)))
    }
    fn read_at_most(&self, buf: &mut [u8], offset: u64, cancel: &Arc<AtomicBool>) -> ReadResult<usize> {
        match &self.0 {
            Some(f) => f.read_at_most_dyn(buf, offset, cancel),
            None => Err(ReadError::Io(io::Error::new(io::ErrorKind::BrokenPipe, "file not open"))),
        }
    }
}

/// Sequential read-ahead advice for a mapped range: `MADV_SEQUENTIAL` (Linux/macOS), `PrefetchVirtualMemory` with sequential
/// intent is the same call the expert cache already makes on Windows. Returned whether the hint was accepted.
pub fn sequential_advice(ptr: usize, len: usize) -> bool {
    crate::expert_cache::sequential_advice(ptr, len)
}

/// Short probe of a file's unbuffered read rate: reads `n` aligned blocks spread over the file at queue depth `workers` and
/// returns `(rows per second, bytes per second)` for choosing ram/direct/buffered. The caller decides what the numbers mean;
/// this only measures. On a file system that refused direct reads the probe measures buffered reads and says so via the mode.
pub fn probe_rate(path: &Path, alignment: usize, workers: usize) -> (f64, f64, Mode, Option<String>) {
    probe_rate_at(path, 0, alignment, workers)
}

/// Like [`probe_rate`], but the probe reads stay inside `[table_offset, table_offset + table_len)` when a table length is
/// known through the reader's file length: the offsets are spread over the whole file when no table range is given, and
/// over the table range otherwise. The generator is xorshift64* (a multiply, so the low bits move); the old shift-only
/// generator left its low bits fixed and could cluster.
pub fn probe_rate_at(path: &Path, table_offset: u64, alignment: usize, workers: usize) -> (f64, f64, Mode, Option<String>) {
    let (mode, refused) = imp::probe(path, alignment);
    let Ok(reader) = DirectReader::open(path, alignment.max(4096), workers) else {
        return (0.0, 0.0, mode, refused);
    };
    let file_len = reader.len();
    if file_len == 0 {
        return (0.0, 0.0, mode, refused);
    }
    let block = alignment as u64;
    let n = 256u64;
    let start_block = (table_offset / block).min(file_len / block);
    let span_blocks = ((file_len - start_block * block) / block).max(1);
    let offsets = probe_offsets(span_blocks, start_block, block, n);
    let ranges: Vec<(u64, usize)> = offsets.iter().map(|&at| (at, alignment)).collect();
    let cancel = Arc::new(AtomicBool::new(false));
    let started = Instant::now();
    let got = reader.read_ranges(&ranges, &cancel);
    let elapsed = started.elapsed().as_secs_f64().max(1e-9);
    match got {
        Ok(_) => (n as f64 / elapsed, (n as f64 * alignment as f64) / elapsed, mode, refused),
        Err(_) => (0.0, 0.0, mode, refused),
    }
}

/// The probe offsets: `n` aligned blocks spread over `[start_block, start_block + span_blocks)` by xorshift64*
/// (an xor-shift followed by a multiply, so every bit moves; the old shift-only generator never changed its low bits).
pub fn probe_offsets(span_blocks: u64, start_block: u64, block: u64, n: u64) -> Vec<u64> {
    let mut x = 0x9e3779b97f4a7c15u64;
    let mut out = Vec::with_capacity(n as usize);
    for _ in 0..n {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        let r = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
        out.push((start_block + r % span_blocks.max(1)) * block);
    }
    out
}

#[cfg(test)]
mod tests;
