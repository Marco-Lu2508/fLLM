// Tests for the direct reader. They run against real files in the scratch dir (tmpfs refuses O_DIRECT, which is itself one of
// the cases under test).
use super::*;
use std::io::Write;
use std::path::PathBuf;

fn scratch_file(name: &str, bytes: &[u8]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("fllm-direct-test-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("model.gguf");
    let mut f = std::fs::File::create(&path).unwrap();
    f.write_all(bytes).unwrap();
    path
}

fn pattern(len: usize) -> Vec<u8> {
    (0..len).map(|i| ((i * 31 + 7) % 251) as u8).collect()
}

#[test]
fn unaligned_range_matches_plain_read() {
    let data = pattern(1 << 20);
    let path = scratch_file("unaligned", &data);
    let reader = DirectReader::open(&path, 4096, 2).unwrap();
    let cancel = Arc::new(AtomicBool::new(false));
    for &(off, len) in &[(17u64, 100usize), (4095, 8194), (12345, 500_000), ((1 << 20) - 100, 100)] {
        let got = reader.read_range(off, len, &cancel).unwrap();
        assert_eq!(&got[..], &data[off as usize..off as usize + len], "range {off}+{len}");
    }
}

#[test]
fn past_end_of_file_is_an_error_not_zeros() {
    let data = pattern(8192);
    let path = scratch_file("eof", &data);
    let reader = DirectReader::open(&path, 4096, 1).unwrap();
    let cancel = Arc::new(AtomicBool::new(false));
    let err = reader.read_range(4096, 8192, &cancel).unwrap_err();
    assert!(matches!(err, ReadError::UnexpectedEof { .. }), "{err}");
    // a full range inside the file still works afterwards
    let got = reader.read_range(0, 8192, &cancel).unwrap();
    assert_eq!(got, data);
}

#[test]
fn rows_together_match_plain_reads() {
    let data = pattern(1 << 20);
    let path = scratch_file("rows", &data);
    let reader = DirectReader::open(&path, 4096, 4).unwrap();
    let cancel = Arc::new(AtomicBool::new(false));
    let row_bytes = 90usize;
    let rows: Vec<u64> = vec![0, 1, 45, 46, 1000, 5000, 11600];
    let got = reader.read_rows(0, row_bytes, &rows, &cancel).unwrap();
    for (i, &r) in rows.iter().enumerate() {
        let start = (r as usize) * row_bytes;
        assert_eq!(&got[i][..], &data[start..start + row_bytes], "row {r}");
    }
}

#[test]
fn cancelled_request_stops() {
    let data = pattern(8 << 20);
    let path = scratch_file("cancel", &data);
    let reader = DirectReader::open(&path, 4096, 2).unwrap();
    let cancel = Arc::new(AtomicBool::new(true));
    let err = reader.read_range(0, 1 << 20, &cancel).unwrap_err();
    assert!(matches!(err, ReadError::Cancelled), "{err}");
}

#[test]
fn truncated_file_is_an_error() {
    let data = pattern(1 << 20);
    let path = scratch_file("trunc", &data);
    let reader = DirectReader::open(&path, 4096, 1).unwrap();
    // Truncate while the reader is open, the way a damaged download breaks in real use.
    std::fs::OpenOptions::new().write(true).open(&path).unwrap().set_len(4096).unwrap();
    let cancel = Arc::new(AtomicBool::new(false));
    let err = reader.read_range(8192, 4096, &cancel).unwrap_err();
    assert!(matches!(err, ReadError::UnexpectedEof { .. }), "{err}");
}

#[test]
fn randomised_ranges_match_plain_reads() {
    let data = pattern(4 << 20);
    let path = scratch_file("rand", &data);
    let reader = DirectReader::open(&path, 16384, 4).unwrap();
    let cancel = Arc::new(AtomicBool::new(false));
    let mut x = 0x1234_5678_9abc_def0u64;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    for _ in 0..200 {
        let off = next() % (data.len() as u64 - 1);
        let len = (next() % 70000) as usize + 1;
        let len = len.min(data.len() - off as usize);
        let got = reader.read_range(off, len, &cancel).unwrap();
        assert_eq!(&got[..], &data[off as usize..off as usize + len], "range {off}+{len}");
    }
}

#[test]
fn ranges_together_match_plain_reads_and_stats_count() {
    let data = pattern(2 << 20);
    let path = scratch_file("many", &data);
    let reader = DirectReader::open(&path, 4096, 4).unwrap();
    let cancel = Arc::new(AtomicBool::new(false));
    let ranges: Vec<(u64, usize)> = (0..32).map(|i| (((i * 65537) % (1 << 20)) as u64, 5000 + i * 977)).collect();
    let got = reader.read_ranges(&ranges, &cancel).unwrap();
    for (i, &(off, len)) in ranges.iter().enumerate() {
        assert_eq!(&got[i][..], &data[off as usize..off as usize + len], "range {i}");
    }
    let s = reader.stats();
    assert!(s.requests.load(Relaxed) >= 1);
    assert!(s.blocks.load(Relaxed) > 0, "blocks {}", s.blocks.load(Relaxed));
    assert!(s.bytes_os.load(Relaxed) > 0, "bytes_os {}", s.bytes_os.load(Relaxed));
}

/// Model files rarely end on a 4 KiB boundary: the bytes of the last, partial block must be readable, and what lies past the end is an error.
#[test]
fn the_last_partial_block_of_a_file_is_readable() {
    let cancel = Arc::new(AtomicBool::new(false));
    for size in [(1usize << 20) + 1234, (1 << 20) + 512, 100] {
        let data = pattern(size);
        let path = scratch_file(&format!("tail{size}"), &data);
        for reader in [DirectReader::open(&path, 4096, 2).unwrap(), DirectReader::open_buffered(&path, 1 << 20, 2).unwrap()] {
            let mode = reader.mode();
            let from = size.saturating_sub(5000);
            assert_eq!(reader.read_range(from as u64, size - from, &cancel).unwrap(), data[from..], "{mode:?} range, size {size}");
            let got = reader.read_ranges(&[(0, 50), (size as u64 - 50, 50)], &cancel).unwrap();
            assert_eq!((&got[0][..], &got[1][..]), (&data[..50], &data[size - 50..]), "{mode:?} ranges, size {size}");
            let last = (size / 10 - 1) as u64;
            let rows = reader.read_rows(0, 10, &[0, last], &cancel).unwrap();
            assert_eq!(rows[1], data[last as usize * 10..][..10], "{mode:?} rows, size {size}");
            let err = reader.read_range(size as u64 - 10, 11, &cancel).unwrap_err();
            assert!(matches!(err, ReadError::UnexpectedEof { .. }), "{mode:?} size {size}: {err}");
            let err = reader.read_ranges(&[(size as u64 - 10, 11)], &cancel).unwrap_err();
            assert!(matches!(err, ReadError::UnexpectedEof { .. }), "{mode:?} size {size}: {err}");
        }
    }
}

/// The queue must be as deep as configured: every worker has a read in flight at the same time, and never more reads than workers.
/// Each read is held for a few milliseconds, so the result does not depend on how fast the drive or the page cache answers.
#[test]
fn queue_reaches_the_configured_depth() {
    let data = pattern(16 << 20);
    let path = scratch_file("depth", &data);
    let ranges: Vec<(u64, usize)> = (0..64).map(|i| (i * 262144, 4096)).collect();
    for workers in [1u64, 4, 8] {
        let reader = DirectReader::open(&path, 4096, workers as usize).unwrap();
        reader.stats().hold_ms.store(10, Relaxed);
        reader.read_ranges(&ranges, &Arc::new(AtomicBool::new(false))).unwrap();
        assert_eq!(reader.stats().max_in_flight.load(Relaxed), workers, "reads in flight at once");
        assert_eq!(reader.stats().started.load(Relaxed), 64);
    }
}

/// ext4, xfs and btrfs take unbuffered reads. A wrong flag value (it differs between x86 and ARM) looks like a refusal of the file system.
#[cfg(target_os = "linux")]
#[test]
fn a_refusal_of_unbuffered_reads_comes_from_the_file_system() {
    let path = scratch_file("flag", &pattern(8192));
    let reader = DirectReader::open(&path, 4096, 1).unwrap();
    let why = reader.refused().unwrap_or("");
    assert!(!why.contains("os error 20"), "the flag means O_DIRECTORY here: {why}");
}

/// Neighbouring blocks of one layer are read as one larger read, not one job each.
#[test]
fn neighbouring_ranges_coalesce_into_larger_reads() {
    let merged = coalesce(&[(0, 4096), (4096, 4096), (8192, 4096), (1 << 20, 4096), (1 << 20 | 4096, 8192)]);
    assert_eq!(merged, vec![(0, 12288), (1 << 20, 12288)]);
    assert_eq!(coalesce(&[]), Vec::<(u64, usize)>::new());
    assert_eq!(coalesce(&[(4096, 4096), (0, 4096)]), vec![(0, 8192)]);
}

/// The expert queue reads the cold ranges and drops the result: every page must be in memory afterwards for the compute threads.
#[cfg(target_os = "linux")]
#[test]
fn queued_experts_are_in_memory_afterwards() {
    let path = std::env::temp_dir().join(format!("fllm-queued-{}.bin", std::process::id()));
    let n = 64usize << 20;
    std::fs::write(&path, (0..n).map(|i| ((i * 31) >> 7) as u8).collect::<Vec<u8>>()).unwrap();
    let file = std::fs::File::open(&path).unwrap();
    file.sync_all().unwrap();
    extern "C" {
        fn posix_fadvise(fd: i32, off: i64, len: i64, advice: i32) -> i32;
        fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    }
    use std::os::fd::AsRawFd;
    let drop_cache = || unsafe { posix_fadvise(file.as_raw_fd(), 0, 0, 4) };
    drop_cache();
    let map = unsafe { mmap(std::ptr::null_mut(), n, 1, 1, file.as_raw_fd(), 0) };
    assert!(map as isize != -1);
    let ranges: Vec<(u64, usize)> = (0..16).map(|i| (i * (4 << 20), 2 << 20)).collect();
    let cold = ranges.iter().filter(|&&(o, l)| crate::expert_cache::missing_runs(map as usize + o as usize, l).is_empty()).count();
    // The expert queue uses the shared buffered reader: the pages must be there afterwards for the mapped reads.
    let reader = DirectReader::shared(&path).unwrap();
    reader.read_ranges(&ranges, &Arc::new(AtomicBool::new(false))).unwrap();
    let after = ranges.iter().filter(|&&(o, l)| crate::expert_cache::missing_runs(map as usize + o as usize, l).is_empty()).count();
    println!("mode {:?}: resident before {cold} of 16, after the queued read {after} of 16, bytes from the drive {}", reader.mode(), reader.stats().bytes_os.load(Relaxed));
    // queue depth: the same ranges with one and with eight workers
    for workers in [1usize, 8, 1, 8, 1, 8] {
        let r = DirectReader::open(&path, 128 << 10, workers).unwrap();
        let t = Instant::now();
        r.read_ranges(&ranges, &Arc::new(AtomicBool::new(false))).unwrap();
        println!("{workers} workers: {:.0} MB/s", 32.0 * 1.048576 / t.elapsed().as_secs_f64());
    }
    // the same bytes by eight plain threads
    let t = Instant::now();
    std::thread::scope(|s| for part in ranges.chunks(2) { let p = &path; s.spawn(move || { let r = DirectReader::open(p, 128 << 10, 1).unwrap(); r.read_ranges(part, &Arc::new(AtomicBool::new(false))).unwrap(); }); });
    println!("eight requests at once: {:.0} MB/s", 32.0 * 1.048576 / t.elapsed().as_secs_f64());
    let _ = std::fs::remove_file(&path);
    assert!(after == 16, "{after} of 16 ranges are in memory: the read was for nothing");
}

/// Bench (ignored by default): cold random-read rate at each depth/mode on a real file.
/// Run: FLLM_WHERE=local cargo-slot test --release -- depth_bench --ignored --nocapture
/// with FLLM_BENCH_FILE set. Reads /proc/self/io read_bytes around each cell.
#[cfg(target_os = "linux")]
#[test]
#[ignore]
fn depth_bench() {
    let path = std::env::var("FLLM_BENCH_FILE").expect("FLLM_BENCH_FILE");
    let path = std::path::PathBuf::from(path);
    extern "C" { fn posix_fadvise(fd: i32, off: i64, len: i64, advice: i32) -> i32; }
    use std::os::fd::AsRawFd;
    let f = std::fs::File::open(&path).unwrap();
    let drop_cache = || unsafe { posix_fadvise(f.as_raw_fd(), 0, 0, 4) };
    let read_bytes = || std::fs::read_to_string("/proc/self/io").unwrap_or_default().lines().find_map(|l| l.strip_prefix("read_bytes:")).and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0);
    let ranges: Vec<(u64, usize)> = {
        let mut x = 0x1234_5678_9abc_def0u64;
        let mut next = move || { x ^= x >> 12; x ^= x << 25; x ^= x >> 27; x.wrapping_mul(0x2545_f491_4f6c_dd1d) };
        let len = std::fs::metadata(&path).unwrap().len();
        (0..256).map(|_| ((next() % (len / (1 << 18))).saturating_mul(1 << 18), 1 << 18)).collect()
    };
    for mode_name in ["buffered", "direct"] {
        for workers in [1usize, 4, 8] {
            for block in [128usize << 10, 1 << 20] {
                drop_cache();
                let reader = if mode_name == "buffered" { DirectReader::open_buffered(&path, block, workers).unwrap() } else { DirectReader::open(&path, block, workers).unwrap() };
                println!("{mode_name} workers={workers} block={block} mode={:?}", reader.mode());
                let before = read_bytes();
                let t = Instant::now();
                reader.read_ranges(&ranges, &Arc::new(AtomicBool::new(false))).unwrap();
                let el = t.elapsed().as_secs_f64();
                let rb = read_bytes().saturating_sub(before);
                let total = ranges.iter().map(|r| r.1 as u64).sum::<u64>();
                println!("{mode_name} workers={workers} block={} : {:.0} MB/s (wanted {:.0} MB, drive {:.1} MiB, max_in_flight {})",
                    block, total as f64 / el / 1e6, total as f64 / 1e6, rb as f64 / 1048576.0, reader.stats().max_in_flight.load(Relaxed));
                drop(reader);
            }
        }
    }
}

/// Bench (ignored): rows per second for direct rows vs page faults on a large table file.
/// Run with FLLM_BENCH_FILE pointing at a >=8 GiB file the caller wrote; the bench drops
/// the page cache with posix_fadvise(DONTNEED), then reads 20000 random 8 KiB rows in
/// batches of 32 through the reader, and the same rows by faulting a mapping one page
/// at a time. Delete the file afterwards.
#[cfg(target_os = "linux")]
#[test]
#[ignore]
fn rows_bench() {
    let path = std::env::var("FLLM_BENCH_FILE").expect("FLLM_BENCH_FILE");
    let path = std::path::PathBuf::from(path);
    let file_len = std::fs::metadata(&path).unwrap().len();
    assert!(file_len >= (8 << 30), "need an 8 GiB table file, got {file_len}");
    extern "C" {
        fn posix_fadvise(fd: i32, off: i64, len: i64, advice: i32) -> i32;
        fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    }
    use std::os::fd::AsRawFd;
    let f = std::fs::File::open(&path).unwrap();
    let drop_cache = || unsafe { posix_fadvise(f.as_raw_fd(), 0, 0, 4) };
    let read_bytes = || std::fs::read_to_string("/proc/self/io").unwrap_or_default().lines().find_map(|l| l.strip_prefix("read_bytes:")).and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0);
    let row_bytes = 8192usize;
    let nrows = (file_len / row_bytes as u64) as usize;
    let mut x = 0x9e3779b97f4a7c15u64;
    let mut rows: Vec<u64> = Vec::with_capacity(20000);
    for _ in 0..20000 {
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        rows.push(x.wrapping_mul(0x2545_f491_4f6c_dd1d) % nrows as u64);
    }
    // Direct rows in batches of 32, cold.
    let reader = DirectReader::open(&path, 4096, 4).unwrap();
    drop_cache();
    let before = read_bytes();
    let t = Instant::now();
    for chunk in rows.chunks(32) {
        let got = reader.read_rows(0, row_bytes, chunk, &Arc::new(AtomicBool::new(false))).unwrap();
        assert_eq!(got.len(), chunk.len());
    }
    let el = t.elapsed().as_secs_f64();
    let rb = read_bytes().saturating_sub(before);
    println!("direct rows: {:.0} rows/s in {:.2}s, drive {:.1} MiB, mode {:?}", rows.len() as f64 / el, el, rb as f64 / 1048576.0, reader.mode());
    // Buffered (shared) rows in batches of 32, cold.
    let reader = DirectReader::shared(&path).unwrap();
    drop_cache();
    let before = read_bytes();
    let t = Instant::now();
    for chunk in rows.chunks(32) {
        let got = reader.read_rows(0, row_bytes, chunk, &Arc::new(AtomicBool::new(false))).unwrap();
        assert_eq!(got.len(), chunk.len());
    }
    let el = t.elapsed().as_secs_f64();
    let rb = read_bytes().saturating_sub(before);
    println!("buffered rows: {:.0} rows/s in {:.2}s, drive {:.1} MiB, mode {:?}", rows.len() as f64 / el, el, rb as f64 / 1048576.0, reader.mode());
    // Page faults: touch one page per row, cold.
    drop_cache();
    let map = unsafe { mmap(std::ptr::null_mut(), file_len as usize, 1, 1, f.as_raw_fd(), 0) };
    assert!(map as isize != -1);
    let before = read_bytes();
    let t = Instant::now();
    let mut sum = 0u8;
    for &r in &rows {
        sum = sum.wrapping_add(unsafe { *map.add((r as usize) * row_bytes) });
    }
    let el = t.elapsed().as_secs_f64();
    let rb = read_bytes().saturating_sub(before);
    println!("faults: {:.0} rows/s in {:.2}s, drive {:.1} MiB (sum {sum})", rows.len() as f64 / el, el, rb as f64 / 1048576.0);
}

/// Bench (ignored): page-cache cost of table reads on a file larger than free memory.
/// Run with FLLM_BENCH_FILE pointing at a file bigger than the free RAM (written by the caller).
/// Buffered queued reads fill the page cache, so the same rows fault in afterwards; unbuffered
/// reads keep the cache for the experts. The resident share after each path is counted with
/// mincore over an mmap of the file part read.
#[cfg(target_os = "linux")]
#[test]
#[ignore]
fn table_cache_cost_bench() {
    let path = std::env::var("FLLM_BENCH_FILE").expect("FLLM_BENCH_FILE");
    let path = std::path::PathBuf::from(path);
    let file_len = std::fs::metadata(&path).unwrap().len();
    extern "C" {
        fn posix_fadvise(fd: i32, off: i64, len: i64, advice: i32) -> i32;
        fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    }
    use std::os::fd::AsRawFd;
    let f = std::fs::File::open(&path).unwrap();
    let drop_all = || unsafe { posix_fadvise(f.as_raw_fd(), 0, 0, 4) };
    let part_len = 256usize << 20;
    let part_off = (file_len / 2) & !(part_len as u64 - 1);
    let row_bytes = 8192usize;
    let rows: Vec<u64> = (0..4096u64).map(|i| part_off / row_bytes as u64 + i * 61 % (part_len as u64 / row_bytes as u64)).collect();
    let read_bytes = || std::fs::read_to_string("/proc/self/io").unwrap_or_default().lines().find_map(|l| l.strip_prefix("read_bytes:")).and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0);
    for (label, buffered) in [("buffered (queued table reads fill the cache)", true), ("direct (unbuffered table reads)", false)] {
        drop_all();
        let reader = if buffered { DirectReader::open_buffered(&path, 4096, 4).unwrap() } else { DirectReader::open(&path, 4096, 4).unwrap() };
        let before = read_bytes();
        let t = Instant::now();
        for chunk in rows.chunks(32) { reader.read_rows(0, row_bytes, chunk, &Arc::new(AtomicBool::new(false))).unwrap(); }
        let el = t.elapsed().as_secs_f64();
        let map = unsafe { mmap(std::ptr::null_mut(), part_len, 1, 1, f.as_raw_fd(), part_off as i64) };
        assert!(map as isize != -1);
        let resident_pages = {
            let bmp = crate::expert_cache::resident_bitmap(map as usize, part_len).unwrap_or_default();
            bmp.iter().filter(|&&b| b != 0).count()
        };
        let total_pages = part_len / 4096;
        println!("{label}: {:.0} rows/s mode {:?}; drive {:.1} MiB; resident afterwards {} of {} pages ({:.0} MiB in the page cache)", rows.len() as f64 / el, reader.mode(), read_bytes().saturating_sub(before) as f64 / 1048576.0, resident_pages, total_pages, resident_pages as f64 * 4096.0 / 1048576.0);
        drop(reader);
    }
}
