//! Lookup-table rows (token embedding with its own head, n-gram table, per-layer embeddings) read from the SSD.
//!
//! A token reads a few rows of each large table. Through the page cache those rows fault in one page at a time (with the
//! kernel's read-ahead around every row, which is why large tables get `MADV_RANDOM` in `expert_cache::gather_table`). This
//! module reads the rows of one token (or of one prompt chunk) together with the direct reader: one deep queue, rows on the
//! same aligned block read once, nothing held in RAM beyond their raw bytes.
//!
//! The choice is made once at load from measured facts, and the start report says what was chosen and why:
//! * the whole table in RAM only when the user asked for it (`Ram`): auto never copies a table into private memory,
//!   because the page cache already holds a fitting table and can be reclaimed, while a private copy cannot;
//! * direct reads when the table does not fit, the file system accepts them, and a short probe measured them at a useful rate;
//! * the page cache otherwise (`Cached`, the behaviour before this module).
//!
//! `--table-io` (or `FLLM_TABLE_IO`) overrides the choice. `Auto` is the default and stays `Cached` unless the table does
//! not fit and the probe measures direct faster, so a mode that is not measured pays nothing.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use crate::direct_read::{DirectReader, Mode, ReadError};
use crate::expert_cache::{effective_available_bytes, TableMode};

/// Tables smaller than this keep the page cache in every mode: after a short time they are cached anyway, and a direct read
/// of a warm row would only be slower.
pub const DIRECT_TABLE_MIN: u64 = 64 << 20;
/// A direct probe slower than this (rows of one page per second) is not worth bypassing the cache for.
const PROBE_ROWS_PER_SEC_MIN: f64 = 15_000.0;
/// Hot-row cache for direct tables: rows asked again and again (frequent tokens) must not go to the drive each time.
/// Bounded by bytes (default 64 MiB, `FLLM_TABLE_ROW_CACHE_MB` overrides, 0 disables); hits are counted.
const ROW_CACHE_DEFAULT_MB: u64 = 64;

fn row_cache_budget() -> u64 {
    std::env::var("FLLM_TABLE_ROW_CACHE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).map(|mb| mb << 20).unwrap_or(ROW_CACHE_DEFAULT_MB << 20)
}

/// A small bounded cache of raw table rows with hit/miss counters (CLOCK eviction, O(1) hits).
///
/// Slots form a ring keyed by row in a hash map; each occupied slot carries a reference bit. A hit sets the
/// bit and returns a slice of the stored row (no copy here: the caller copies it while holding the cache
/// lock, one copy). Insertion moves the clock hand on, clearing reference bits, until enough unreferenced rows
/// are evicted, and takes one of the emptied slots. Neither scans or moves the other rows.
pub struct RowCache {
    budget: u64,
    bytes: u64,
    slots: Vec<Option<(u64, Vec<u8>)>>,
    refs: Vec<bool>,
    index: HashMap<u64, usize>,
    /// Slots emptied by an eviction.
    free: Vec<usize>,
    hand: usize,
    pub hits: AtomicU64,
    pub misses: AtomicU64,
}

impl RowCache {
    pub fn new(budget: u64) -> Self {
        Self { budget, bytes: 0, slots: Vec::new(), refs: Vec::new(), index: HashMap::new(), free: Vec::new(), hand: 0, hits: AtomicU64::new(0), misses: AtomicU64::new(0) }
    }
    /// The cached row, if any, as a slice of the cache (the caller copies it out under the lock).
    pub fn get(&mut self, row: u64) -> Option<&[u8]> {
        let slot = *self.index.get(&row)?;
        self.hits.fetch_add(1, Relaxed);
        if let Some(b) = self.refs.get_mut(slot) { *b = true; }
        self.slots.get(slot).and_then(|s| s.as_ref()).map(|(_, v)| v.as_slice())
    }
    /// Remember a row (evicting through the clock hand until it fits). A row larger than the budget is never cached.
    pub fn put(&mut self, row: u64, data: Vec<u8>) {
        if self.budget == 0 || data.len() as u64 > self.budget {
            return;
        }
        if let Some(&slot) = self.index.get(&row) {
            if slot < self.slots.len() {
                if let Some(Some((_, old))) = self.slots.get(slot) {
                    self.bytes -= old.len() as u64;
                }
                let len = data.len() as u64;
                self.slots[slot] = Some((row, data));
                self.bytes += len;
                if slot >= self.refs.len() { self.refs.resize(slot + 1, false); }
                self.refs[slot] = true;
                return;
            }
        }
        let need = data.len() as u64;
        while self.bytes + need > self.budget && !self.index.is_empty() {
            let slot = self.hand % self.slots.len();
            self.hand = slot + 1;
            if std::mem::take(&mut self.refs[slot]) {
                continue;
            }
            if let Some((victim, old)) = self.slots[slot].take() {
                self.bytes -= old.len() as u64;
                self.index.remove(&victim);
                self.free.push(slot);
            }
        }
        // An emptied slot is used again before the ring grows, so the ring never holds more slots than rows were cached at once.
        // A fresh row starts unreferenced; only a hit (`get`) sets the bit.
        let slot = match self.free.pop() {
            Some(slot) => {
                self.slots[slot] = Some((row, data));
                self.refs[slot] = false;
                slot
            }
            None => {
                self.slots.push(Some((row, data)));
                self.refs.push(false);
                self.slots.len() - 1
            }
        };
        self.index.insert(row, slot);
        self.bytes += need;
    }
    /// Forget every row (a vocabulary shard keeps a different slice of the table than the whole one did).
    pub fn clear(&mut self) {
        self.slots.clear();
        self.refs.clear();
        self.index.clear();
        self.free.clear();
        self.bytes = 0;
        self.hand = 0;
    }
    pub fn len_bytes(&self) -> u64 { self.bytes }
    pub fn len(&self) -> usize { self.index.len() }
    pub fn is_empty(&self) -> bool { self.index.is_empty() }
}

#[derive(Clone, Debug)]
pub struct TablePlan {
    pub mode: TableMode,
    /// The concrete choice for this table (`Cached`, `Direct` or `Ram`), and why.
    pub chosen: TableMode,
    pub why: String,
    pub table_bytes: u64,
    pub probe_rows_per_sec: Option<f64>,
}

static PLANS: OnceLock<Mutex<Vec<TablePlan>>> = OnceLock::new();

fn plans() -> &'static Mutex<Vec<TablePlan>> {
    PLANS.get_or_init(|| Mutex::new(Vec::new()))
}

/// Decide how one table is read. `path` and `table_offset` locate it in its file; `ram_free` is what RAM may still take
/// (usually the expert budget plus the dense weights are subtracted by the caller through `effective_available_bytes`).
/// The decision is logged (one line) and remembered for the start report.
pub fn plan_table(name: &str, path: Option<&std::path::Path>, table_offset: u64, table_bytes: u64, requested: TableMode) -> TablePlan {
    let (chosen, why, probe) = choose(path, table_offset, table_bytes, requested);
    let plan = TablePlan { mode: requested, chosen, why: why.clone(), table_bytes, probe_rows_per_sec: probe };
    eprintln!("[fllm-rs] lookup table {name}: {:.1} GiB, read mode {} ({why})", table_bytes as f64 / (1u64 << 30) as f64, chosen.label());
    plans().lock().unwrap_or_else(|e| e.into_inner()).push(plan.clone());
    plan
}

fn choose(path: Option<&std::path::Path>, table_offset: u64, table_bytes: u64, requested: TableMode) -> (TableMode, String, Option<f64>) {
    match requested {
        TableMode::Cached => return (TableMode::Cached, "page cache (chosen by the user)".into(), None),
        TableMode::Ram => return (TableMode::Ram, "whole table in RAM (chosen by the user)".into(), None),
        TableMode::Direct => {
            return match path {
                Some(p) => match DirectReader::shared_for_tables(p) {
                    Some(r) if r.mode() == Mode::Direct => (TableMode::Direct, "unbuffered reads (chosen by the user)".into(), None),
                    Some(r) => (TableMode::Cached, format!("page cache: the file system refused direct reads ({})", r.refused().unwrap_or("unknown reason")), None),
                    None => (TableMode::Cached, "page cache: the file could not be opened for direct reads".into(), None),
                },
                None => (TableMode::Cached, "page cache: the table is not file-backed".into(), None),
            }
        }
        TableMode::Auto => {}
    }
    // Auto: keep the mapping when the table fits (the page cache holds it and can be reclaimed; a private RAM copy
    // cannot be given back, and copying doubles residency). Direct only when the table does not fit and the probe is fast.
    let free = effective_available_bytes();
    if table_bytes > 0 && table_bytes < free {
        return (TableMode::Cached, format!("page cache: table of {} bytes fits in {} bytes of free memory, so the mapping is kept (auto never copies a fitting table into RAM)", table_bytes, free), None);
    }
    if table_bytes < DIRECT_TABLE_MIN {
        return (TableMode::Cached, format!("page cache: table of {} bytes is below the {}-byte direct threshold", table_bytes, DIRECT_TABLE_MIN), None);
    }
    let Some(path) = path else {
        return (TableMode::Cached, "page cache: the table is not file-backed".into(), None);
    };
    if !cfg!(target_os = "linux") {
        return (TableMode::Cached, "page cache: unbuffered reads are only chosen automatically on Linux, where they were measured (--table-io direct asks for them)".into(), None);
    }
    let alignment = crate::direct_read::sector_alignment(path);
    // The probe reads the table's own range (table_offset), not the whole file from 0.
    let (rows_per_sec, _bytes_per_sec, mode, refused) = crate::direct_read::probe_rate_at(path, table_offset, alignment, 4);
    match mode {
        Mode::Buffered => (TableMode::Cached, format!("page cache: the file system refused direct reads ({})", refused.unwrap_or_default()), Some(rows_per_sec)),
        Mode::Direct if rows_per_sec >= PROBE_ROWS_PER_SEC_MIN => (
            TableMode::Direct,
            format!("unbuffered reads: probe measured {:.0} rows/s past the page cache", rows_per_sec),
            Some(rows_per_sec),
        ),
        Mode::Direct => (
            TableMode::Cached,
            format!("page cache: probe measured only {:.0} rows/s directly (below {:.0})", rows_per_sec, PROBE_ROWS_PER_SEC_MIN),
            Some(rows_per_sec),
        ),
    }
}

/// Rows of one table read for one token or chunk, in the mode the plan chose.
///
/// `read_rows` normally receives the raw file bytes of the wanted rows. A `Ram` table has its bytes copied at load into
/// `ram`; a `Cached` table reads the mapped slice; a `Direct` table goes through the reader with a bounded hot-row cache.
pub struct TableReader {
    pub plan: TablePlan,
    pub path: Option<PathBuf>,
    pub table_offset: u64,
    pub row_bytes: usize,
    pub ram: Option<Arc<Vec<u8>>>,
    /// Hot rows for direct tables (frequent tokens), bounded by bytes.
    row_cache: Mutex<RowCache>,
    /// This table's own probed reader for direct rows (kept apart from the experts' buffered reader; opened lazily).
    reader: OnceLock<Option<Arc<DirectReader>>>,
}

impl TableReader {
    pub fn new(plan: TablePlan, path: Option<PathBuf>, table_offset: u64, row_bytes: usize, ram_bytes: Option<Vec<u8>>) -> Self {
        Self { plan, path, table_offset, row_bytes, ram: ram_bytes.map(Arc::new), row_cache: Mutex::new(RowCache::new(row_cache_budget())), reader: OnceLock::new() }
    }

    fn direct_reader(&self) -> Result<&Arc<DirectReader>, String> {
        let path = self.path.as_ref().ok_or("direct table without a file (internal error)")?;
        self.reader.get_or_init(|| DirectReader::shared_for_tables(path)).as_ref().ok_or_else(|| format!("cannot open {} for direct table reads", path.display()))
    }

    /// Hot-row cache counters (hits, misses, bytes held) for a measurement beside the timing.
    pub fn row_cache_stats(&self) -> (u64, u64, u64) {
        let c = self.row_cache.lock().unwrap_or_else(|e| e.into_inner());
        (c.hits.load(Relaxed), c.misses.load(Relaxed), c.len_bytes())
    }

    /// The raw bytes of `rows`, in order. An error names the row and the file; there is no silent zero row.
    pub fn rows(&self, rows: &[u64], cancel: &Arc<AtomicBool>) -> Result<Vec<Vec<u8>>, String> {
        match self.plan.chosen {
            TableMode::Ram => {
                let ram = self.ram.as_ref().ok_or("RAM table without bytes (internal error)")?;
                let mut out = Vec::with_capacity(rows.len());
                for &r in rows {
                    let start = (r as usize).checked_mul(self.row_bytes).ok_or("table row overflow")?;
                    let end = start.checked_add(self.row_bytes).ok_or("table row overflow")?;
                    out.push(ram.get(start..end).ok_or_else(|| format!("table row {r} is outside the RAM copy"))?.to_vec());
                }
                Ok(out)
            }
            TableMode::Direct => {
                // Frequent rows come from the bounded hot-row cache; only the misses go to the drive, together in one queue.
                let reader = self.direct_reader()?;
                let path = self.path.as_ref().map(|p| p.display().to_string()).unwrap_or_default();
                let mut out: Vec<Option<Vec<u8>>> = vec![None; rows.len()];
                let mut missing_idx: Vec<usize> = Vec::new();
                let mut missing_rows: Vec<u64> = Vec::new();
                {
                    let mut cache = self.row_cache.lock().unwrap_or_else(|e| e.into_inner());
                    for (i, &r) in rows.iter().enumerate() {
                        if let Some(v) = cache.get(r) {
                            out[i] = Some(v.to_vec());
                        } else {
                            cache.misses.fetch_add(1, Relaxed);
                            missing_idx.push(i);
                            missing_rows.push(r);
                        }
                    }
                }
                if !missing_rows.is_empty() {
                    let got = reader.read_rows(self.table_offset, self.row_bytes, &missing_rows, cancel).map_err(|e: ReadError| match e {
                        ReadError::Cancelled => "table read cancelled".to_string(),
                        other => format!("table read failed in {path}: {other}"),
                    })?;
                    let mut cache = self.row_cache.lock().unwrap_or_else(|e| e.into_inner());
                    for (j, &i) in missing_idx.iter().enumerate() {
                        cache.put(missing_rows[j], got[j].clone());
                        out[i] = Some(got[j].clone());
                    }
                }
                Ok(out.into_iter().map(|v| v.ok_or_else(|| "table row missing after read (internal error)".to_string())).collect::<Result<Vec<_>, _>>()?)
            }
            _ => Err("cached table rows must come from the mapping, not this reader".into()),
        }
    }

    pub fn is_direct(&self) -> bool {
        self.plan.chosen == TableMode::Direct
    }

    pub fn is_ram(&self) -> bool {
        self.plan.chosen == TableMode::Ram
    }

    /// The raw bytes of one row of a RAM table, as a slice of the resident copy (no copy of the row).
    /// `None` when this is not a RAM table; an error names the row.
    pub fn ram_row(&self, row: u64) -> Result<Option<&[u8]>, String> {
        if !self.is_ram() { return Ok(None); }
        let ram = self.ram.as_ref().ok_or("RAM table without bytes (internal error)")?;
        let start = (row as usize).checked_mul(self.row_bytes).ok_or("table row overflow")?;
        let end = start.checked_add(self.row_bytes).ok_or("table row overflow")?;
        ram.get(start..end).map(Some).ok_or_else(|| format!("table row {row} is outside the RAM copy"))
    }

    /// Keep only the rows `first_row..first_row + held` of the table (a vocabulary shard): the file offset moves by the dropped
    /// rows, a RAM copy of the whole table is cut to the same rows, and the cached rows are forgotten, because their ids now name
    /// other rows. Called by the tensor-parallel shard before the table is read.
    pub fn keep_rows(&mut self, first_row: usize, held: usize) -> Result<(), String> {
        let start = first_row.checked_mul(self.row_bytes).ok_or("table row overflow")?;
        let end = held.checked_mul(self.row_bytes).and_then(|n| n.checked_add(start)).ok_or("table row overflow")?;
        if let Some(ram) = &self.ram {
            let kept = ram.get(start..end).ok_or_else(|| format!("table rows {first_row}..{} are outside the RAM copy", first_row + held))?.to_vec();
            self.ram = Some(Arc::new(kept));
        }
        self.table_offset += start as u64;
        self.row_cache.lock().unwrap_or_else(|e| e.into_inner()).clear();
        Ok(())
    }
}

/// Copy a table into RAM (used only when the plan chose `Ram` for a file-backed table the user put there). Prints the
/// size and the expected reading time, then reads it; the caller cannot miss how long a large RAM copy takes.
pub fn load_ram(path: &std::path::Path, offset: u64, len: usize) -> Result<Vec<u8>, String> {
    use std::io::{Read, Seek, SeekFrom};
    eprintln!("[fllm-rs] loading {} bytes of a lookup table into RAM from {} (this takes a moment on a large table; --table-io cached avoids it)", len, path.display());
    let mut f = std::fs::File::open(path).map_err(|e| format!("cannot open {} to load a lookup table into RAM: {e}", path.display()))?;
    f.seek(SeekFrom::Start(offset)).map_err(|e| format!("cannot seek in {}: {e}", path.display()))?;
    let mut buf = vec![0u8; len];
    f.read_exact(&mut buf).map_err(|e| format!("cannot read {} into RAM: {e}", path.display()))?;
    Ok(buf)
}

/// All table plans decided so far, for the start report.
pub fn decided() -> Vec<TablePlan> {
    plans().lock().map(|p| p.clone()).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_keeps_the_mapping_for_a_fitting_table() {
        // A fitting table stays cached in auto (no private RAM copy); ram is a user choice only.
        let plan = TablePlan { mode: TableMode::Auto, chosen: TableMode::Cached, why: String::new(), table_bytes: 1 << 20, probe_rows_per_sec: None };
        assert_eq!(plan.chosen, TableMode::Cached);
        // The choice function itself: a small table with a file path must not probe or copy.
        let (chosen, _, _) = choose(Some(std::path::Path::new("/nonexistent/model.gguf")), 0, 1 << 20, TableMode::Auto);
        assert_eq!(chosen, TableMode::Cached, "auto must keep the mapping for a fitting table");
    }

    #[test]
    fn row_cache_hits_evicts_by_recency_and_stays_bounded() {
        let mut c = RowCache::new(12);
        c.put(1, vec![1u8; 6]);
        c.put(2, vec![2u8; 6]);
        assert_eq!(c.get(1), Some(&[1u8; 6][..]));
        assert_eq!(c.hits.load(Relaxed), 1);
        c.put(3, vec![3u8; 6]);
        // CLOCK: the hit set row 1's reference bit, so the sweep clears it and evicts the unreferenced row 2.
        assert_eq!(c.get(2), None, "the unreferenced row is evicted first");
        assert_eq!(c.get(1), Some(&[1u8; 6][..]), "the referenced row survives the sweep");
        assert_eq!(c.get(3), Some(&[3u8; 6][..]));
        assert!(c.len_bytes() <= 12);
        // A row larger than the budget is never cached.
        c.put(9, vec![9u8; 100]);
        assert_eq!(c.get(9), None);
        // Zero budget disables the cache.
        let mut z = RowCache::new(0);
        z.put(1, vec![1u8; 4]);
        assert_eq!(z.get(1), None);
    }

    #[test]
    fn direct_rows_hit_the_cache_on_the_second_read() {
        // Real file, real reader: the second read of a row comes from the hot-row cache (no drive read).
        let dir = std::env::temp_dir().join(format!("fllm-table-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("table.gguf");
        let data: Vec<u8> = (0..(1 << 20)).map(|i| (i % 251) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        let plan = TablePlan { mode: TableMode::Direct, chosen: TableMode::Direct, why: String::new(), table_bytes: data.len() as u64, probe_rows_per_sec: None };
        let reader = TableReader::new(plan, Some(path.clone()), 0, 1024, None);
        let cancel = Arc::new(AtomicBool::new(false));
        let first = reader.rows(&[7, 42], &cancel).unwrap();
        let (hits1, misses1, _) = reader.row_cache_stats();
        assert_eq!((hits1, misses1), (0, 2), "first read misses");
        let second = reader.rows(&[7, 42], &cancel).unwrap();
        assert_eq!(first, second);
        let (hits2, misses2, _) = reader.row_cache_stats();
        assert_eq!((hits2, misses2), (2, 2), "second read hits both rows");
        let _ = std::fs::remove_dir_all(dir);
    }
    #[test]
    fn requested_direct_uses_an_unbuffered_reader_where_the_file_system_allows_it() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("rd-{}.bin", std::process::id()));
        std::fs::write(&path, vec![7u8; 8 << 20]).unwrap();
        let probe = DirectReader::open(&path, 1 << 20, 4).unwrap();
        let (chosen, why, _) = choose(Some(&path), 0, 8 << 20, TableMode::Direct);
        let plan = TablePlan { mode: TableMode::Direct, chosen: TableMode::Direct, why: String::new(), table_bytes: 8 << 20, probe_rows_per_sec: None };
        let t = TableReader::new(plan, Some(path.clone()), 0, 4096, None);
        let used = t.direct_reader().map(|r| r.mode()).unwrap_or(Mode::Buffered);
        println!("probe {:?} chosen {:?} ({why}) reader {:?}", probe.mode(), chosen, used);
        let _ = std::fs::remove_file(&path);
        // The plan, the log and the reader must agree: a direct plan only where the reader really is direct.
        if probe.mode() == Mode::Direct {
            assert_eq!(chosen, TableMode::Direct, "requested direct, probe direct, but chosen {chosen:?} ({why})");
            assert_eq!(used, Mode::Direct, "a direct plan must read through an unbuffered reader, got {used:?}");
        }
    }

    #[test]
    fn a_full_row_cache_reuses_its_slots() {
        // 4096 rows fit; 40000 different rows pass through. The ring must not grow and an insertion must not walk the whole ring.
        let mut c = RowCache::new(4096 * 64);
        for r in 0..4096u64 { c.put(r, vec![1u8; 64]); }
        let at = std::time::Instant::now();
        for r in 4096..44096u64 { c.put(r, vec![2u8; 64]); }
        let us = at.elapsed().as_secs_f64() * 1e6 / 40000.0;
        println!("slots {} rows {} insertion {us:.2} us", c.slots.len(), c.len());
        assert_eq!(c.len(), 4096);
        assert_eq!(c.slots.len(), 4096, "evicted slots are used again");
    }

    #[test]
    fn row_cache_hit_is_fast_with_a_full_cache() {
        let mut c = RowCache::new(64 << 20);
        for r in 0..65536u64 { c.put(r, vec![0u8; 1024]); }
        let at = std::time::Instant::now();
        let mut sum = 0usize;
        for r in 0..2000u64 { sum += c.get((r * 7919) % 65536).map(|v| v.len()).unwrap_or(0); }
        assert_eq!(sum, 2000 * 1024);
        let us = at.elapsed().as_secs_f64() * 1e6 / 2000.0;
        println!("row cache hit: {us:.2} us (incl. the 1024-byte copy out)");
        assert!(us < 5.0, "a hit took {us:.2} us with 65536 cached rows (target below 0.5 us plus the copy)");
    }

}
