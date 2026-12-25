# Reading model data straight from the SSD

`docs/moe-streaming.md` section 4 measured the old way on an NVMe drive: a token's cold experts arrive by page faults, one page
after another, at 45 MB/s, while the same drive reads about 5 GB/s of random buffered data. The drive is not slow; the queue is
one deep. This page describes the read path for models larger than the memory: queued reads for the rows of the large lookup tables
and for the cold experts of a layer, plus a sequential mode and a startup fill of the page cache.

## What was there before

* Expert weights are memory-mapped file views; a token faults in the pages it routes to (see `expert_cache.rs`).
* Large lookup tables (the 28.8 GB n-gram table of Qwen3.8-Flash-Next reads a few rows per token) get `MADV_RANDOM` from 64 MiB
  on, so one row fault does not pull the kernel's 128 KiB read-ahead around it. The rows still arrive one fault at a time.
* The optional read-ahead hints (`FLLM_EXPERT_DEMAND`, `FLLM_EXPERT_PREFETCH`) ask the kernel to bring pages in; measured at
  4.2 GB under a cgroup limit they did not beat the kernel's own LRU, and they stay off.

## What is added

`rust/engine/src/direct_read.rs` is one reader for all three platforms. It reads ranges with `pread` from a small thread pool
(default 4 workers): one job per block, all submitted before any reply is collected, so the blocks of a request spread over all
workers and the queue depth is the configured worker count (counted in `Stats::max_in_flight`). Neighbouring blocks are coalesced
into larger reads before they are issued. No new dependency: four `pread` threads give the same depth as io_uring for these read
sizes. The design (issue rows, collect later; deduplicate blocks inside one request) follows the Strata engine's
`direct_file.hpp` and `ple_reader.hpp` (MIT; see `THIRD_PARTY.md`, licence text `licenses/strata-MIT.txt`).

Two ways to read, and the choice is the caller's:

* **Buffered** (the shared reader used by the expert queue and the startup fill): the reads fill the page cache that the mapped
  views are faulted from, so `mincore`, eviction and the fault path stay valid and no byte is read twice. At queue depth a
  buffered read on this drive is as fast as an unbuffered one for these sizes (see Measurements), so the expert queue reads
  buffered on purpose. An unbuffered read would be
  thrown away after copying it out, and the compute threads would fault the same bytes a second time.
* **Direct** (`O_DIRECT` on Linux with sector-aligned buffers, `F_NOCACHE` on macOS, `FILE_FLAG_NO_BUFFERING` with overlapped
  `ReadFile` on Windows): reads past the page cache into owned buffers the caller consumes. Used by the table path when the user
  asks for it and the probe measures it fast.

Unaligned requests work everywhere: the reader rounds a range out to whole aligned blocks, reads those, and copies the wanted
slice out. Short reads are continued. A read past the end of the file, or a file truncated while the server runs, is an error
for that request, never a buffer of zeros reported as success.

**A file system that refuses direct reads** (tmpfs, some network and overlay file systems, `EINVAL` on the probe) is handled at
open: the module probes one aligned read, prints why it was refused, and uses buffered `pread` for that file. The start report
states the mode per file. A drive error in the middle of a request is an error for that request; it is not retried silently
with different data. A failed queued expert read is counted (`fllm_expert_cache_queue_errors_total`), reported once, and the
compute then faults the pages as before.

**Cancellation**: every multi-block request carries a flag; a cancelled request stops issuing new blocks and its caller gets an
error. Reads already in flight (one per worker) finish. Single-row table reads run to completion: there is no per-request flag
to connect them to, and one row is microseconds at queue depth.

**The warm case does not get slower**: residency is one `mincore` over the whole range (`missing_runs` in `expert_cache.rs`:
one call, one byte per page), and only the missing page runs are read. Ranges already in the page cache are never re-read.
A warm model therefore issues no queued reads at all.

### Lookup tables

`rust/engine/src/table_read.rs` decides once per large table how its rows are read, and logs the choice with its reason:

* `ram`: the whole table is copied into RAM at load, with a message naming the size. User choice only: auto never copies a
  fitting table into private memory, because the page cache already holds it and can be reclaimed while a private copy cannot.
* `direct`: rows are read past the page cache through the table's own probed reader (kept apart in the reader registry
  from the experts' buffered reader, which fills the page cache on purpose), a token's rows (or a prompt chunk's) in one deep
  queue; frequent rows are kept in a small bounded hot-row cache (64 MiB by default, `FLLM_TABLE_ROW_CACHE_MB` overrides,
  hits counted). Chosen automatically only on Linux, when the table does not fit in free memory, is at least 64 MiB, the file system
  accepts unbuffered reads, and a 256-block probe measured at least 15,000 rows/s. The probe reads stay inside the table's
  own range (`table_offset`) and are spread by xorshift64* over it. Asking for `direct` on a file system that refuses
  unbuffered reads falls back to `cached` and says why, so no log line claims a mode the reader does not use. Measured on a
  12 GiB file (larger than the free memory here, 4096 random 8 KiB rows): buffered queued reads left 32 MiB of the read part
  in the page cache, unbuffered reads left 0 bytes, at 9,033 against 11,649 rows/s cold. Keeping the cache free for the
  experts is why tables read unbuffered while experts read buffered.
* `cached`: the mapped bytes through the page cache, dequantized straight from the mapping with no raw copy of the row. This
  is the fallback for every refusal, probe failure, small table, fitting table, and non-file-backed table, and what auto
  chooses for a table that fits.

`--table-io auto|cached|direct|ram` (or `FLLM_TABLE_IO`) overrides. Auto is the default. The gather in `Embedding::rows` and the
Qwen4 PLE gather read all of a chunk's rows together in direct mode. A tied token embedding that is also the output head stays
on the mapping in every mode: the head reads all of it per token.

### Cold experts

With `--expert-io direct` (or `FLLM_EXPERT_QUEUE=1`), when the router of a layer has chosen its experts, the cold page runs of
that layer are read together by the background thread with the deep queue (buffered, so the pages stay for the mapped reads),
before they are used. Resident runs are skipped and counted (`fllm_expert_cache_queued_skipped_total`). Stale requests (the
pass has moved on) are dropped instead of competing with the experts the current pass needs.

With `--expert-io sequential` (or `FLLM_EXPERT_SEQUENTIAL=1`), expert ranges get `MADV_SEQUENTIAL` instead: the kernel reads
ahead in large pieces for the mapped views, with no direct reads and no copies. This is the mode Strata measured for follow-up
turns on a cold cache.

`--expert-io faults` is the old behaviour. Auto (the default) is faults for experts: the queue is opt-in (see Measurements for
what it would take for auto to change).

### Startup fill

`--warm-start` (or `FLLM_EXPERT_WARM_START=1`, off by default) starts a background thread at load that reads the expert ranges
that fit the memory budget in 16 MiB pieces with the shared buffered reader. Each piece is waited on, then counted only for the
pages `mincore` shows resident on the mapped view; the fill pauses while a request was routed in the last 50 ms, so requests are
read first, but the pause is bounded (at most 2 s per piece), so steady traffic cannot starve it forever. How far it got is in
the log (a line at start naming the budget, per-piece progress in `fllm_expert_cache_warm_progress_bytes`, paused milliseconds
in `fllm_expert_cache_warm_paused_ms_total`, and a done line with the verified bytes); its verified bytes are counted
(`fllm_expert_cache_warm_bytes_total`). Dropping the cache cancels it. It never delays the first request.

Counters beside every timing: the expert cache metrics (`/metrics`) show queued experts/bytes, skipped-resident ranges, queued
read errors, warm-start bytes, and bytes the process read from storage (`/proc/self/io`); the reader's own counters (requests,
blocks, bytes from storage, cancelled, errors, largest in-flight depth) are in its start report line and available to tests.

## Switches

| Switch | Default | Effect |
|---|---|---|
| `--table-io auto\|cached\|direct\|ram` | auto | How lookup-table rows are read. Auto keeps the mapping for a fitting table and goes direct only when it does not fit and the probe is fast; the start log says what and why. |
| `FLLM_TABLE_IO` | auto | Same as `--table-io`. |
| `--expert-io auto\|faults\|direct\|sequential` | auto (faults) | How cold expert ranges are read. Direct queues the cold page runs; sequential sets `MADV_SEQUENTIAL`. |
| `FLLM_EXPERT_QUEUE=1`, `FLLM_EXPERT_SEQUENTIAL=1` | off | The old spellings of `direct` and `sequential`. |
| `--warm-start`, `--no-warm-start` | off | Background page-cache fill at start, up to the expert budget. |
| `FLLM_EXPERT_WARM_START=1` | off | Same, by environment. |

## Platforms

| | direct read | refused fallback | run here |
|---|---|---|---|
| Linux | `O_DIRECT` + thread pool, `STATX_DIOALIGN` | buffered `pread`, printed once | yes |
| macOS | `F_NOCACHE` + `pread` | buffered `pread` | compiled only (shared Unix code), not run |
| Windows | `FILE_FLAG_NO_BUFFERING` overlapped | buffered reads on the worker's handle | compiled only, not run |

What runs by default (no switch) on each platform: nothing new. The expert queue and the startup fill stay off by
default on every platform (`--expert-io faults` is the default); the table choice is automatic and keeps the page
cache for a fitting table, going unbuffered only when the table does not fit and the probe measures it fast. On
Windows and macOS the same defaults apply: the buffered queued reads and the probed unbuffered table reads run only
behind `--expert-io direct`, `--warm-start`, or a measured `--table-io direct`/`auto` choice, exactly as on Linux.
The reader tests run on Linux CI; the Windows and macOS modules are compile-checked (see below) and their tests are
portable (temporary files, no Linux-only calls outside `#[cfg(target_os = "linux")]` benches).

The reader tests (`direct_read::tests`) run on the build machines: unaligned ranges, end of file, a truncated file while the
reader is open, cancellation, refused direct mode (tmpfs paths refuse `O_DIRECT` and fall back buffered, with the refusal
printed), rows together, a randomised comparison against plain reads (200 ranges over a 4 MiB pattern file), the configured
queue depth at 1/4/8 workers, coalescing of neighbouring ranges, and a residency check (cold ranges queued through the
shared reader are resident afterwards). The Windows and macOS modules plus `expert_cache/os.rs` are checked without a full
cross build by compiling standalone copies with `rustc --emit metadata` for the linux, windows-gnu and apple-darwin targets
(the `xcheck` script in the work log).

## Measurements

Floor first, on this container's drive (shared host, so every rate below is what a run here can count on, not the drive's
best; load was 4 to 12 during the runs). Cold random reads of 256 blocks (64 MiB wanted) through this reader, page cache
dropped with `posix_fadvise(DONTNEED)` before each cell, drive bytes counted with `/proc/self/io` `read_bytes`:

| Path | Rate | Largest depth reached |
|---|---|---|
| buffered, 1 worker, 128 KiB blocks | 365 MB/s | 1 |
| buffered, 4 workers, 128 KiB | 805 MB/s | 4 |
| buffered, 8 workers, 128 KiB | 1291 MB/s | 8 |
| buffered, 4 workers, 1 MiB | 1079 MB/s | 4 |
| buffered, 8 workers, 1 MiB | 1472 MB/s | 8 |
| direct, 1 worker, 128 KiB | 441 MB/s | 1 |
| direct, 4 workers, 1 MiB | 1083 MB/s | 4 |
| direct, 8 workers, 1 MiB | 1518 MB/s | 8 |

Buffered and direct are within the noise of each other at the same depth: the depth, not the bypass, is what pays. The default
block (1 MiB) at depth 4 is 1079 MB/s buffered; depth 8 reaches about 1.4 GB/s. Bytes read from the drive equalled the wanted
bytes in every cell (63 MiB wanted, 63 MiB read): the queued path does not read more than the faults would.

Bytes per token for OLMoE at the 2 GiB cgroup limit are in `docs/moe-streaming.md` section 4 (about 105 to 150 MB read per
token cold): at 1.4 GB/s that is 75 to 110 ms of pure drive time. The queue is the whole gap, and the queued path's job is to
issue at depth four so the drive, not the fault loop, sets the pace.

Table rows on an 8 GiB file written for the measurement (random data, own table, page cache dropped, 20,000 random 8 KiB rows
in batches of 32):

| Path | Rows/s | Bytes read from the drive |
|---|---|---|
| direct rows (reader) | 19,733 | 156 MiB |
| buffered rows (reader) | 19,806 | 155 MiB |
| page faults, one page per row | 3,184 | 6,911 MiB |

Direct and buffered rows are equally fast here and about six times the fault rate, reading 45 times fewer bytes (the fault
path pulls the kernel read-ahead around every row). A cold re-measurement on the 12 GiB file (cache dropped per arm,
4096 random 8 KiB rows) gave 11,649 rows/s unbuffered against 9,033 rows/s buffered, with 32.6 against 39.6 MiB read
from the drive: the depth pays, the bypass itself is within the noise, and unbuffered keeps the page cache free. This is the 28.8 GB table case at a smaller scale: rows through the reader
do not depend on the table fitting in memory. Frequent rows additionally hit the bounded hot-row cache (second read of the
same rows: all hits, no drive reads; see the `table_read` tests).

End to end (release build, this container, OLMoE Q4_K_M 4.21 GB, page cache dropped before each server start,
alternating faults/queued, identical output in every cell; 8 valid pairs in each regime):

Model fits (`--expert-cache-mb auto`; nothing is cold, so the queue issues nothing):

| Run | First prompt | Follow-up |
|---|---|---|
| faults | median 12129 ms, spread 27 % (9540 to 12864) | median 3817 ms, spread 78 % (1884 to 4853) |
| queued | median 12090 ms, spread 18 % (10582 to 12707) | median 3788 ms, spread 50 % (2175 to 4075) |

Model does not fit (`--expert-cache-mb 1024`, 28 % of the experts in budget; queued cells queued about 2290 experts
and 8.7 GB with zero queue errors, drive bytes about 9.1 GB in both arms):

| Run | First prompt | Follow-up |
|---|---|---|
| faults | median 12529 ms, spread 17 % (11486 to 13579) | median 12351 ms, spread 6 % (11909 to 12649) |
| queued | median 12860 ms, spread 11 % (12031 to 13407) | median 12846 ms, spread 46 % (12140 to 18086) |

Paired differences (queued minus faults) in the does-not-fit regime: first prompt median +547 ms, follow-up median
+599 ms, with two pairs each way faster. The host carried
other work during these runs (load 8 to 25), so they do not show a gain and do not exclude one. The defaults therefore stay:
faults for experts, warm start off, and the table choice automatic (cached when the table fits; unbuffered, on Linux only, when
it does not fit and the probe measures it fast). `--expert-io direct` and `--warm-start`
are there to be measured on such a machine. What is proven regardless of the host noise: the queue reads at depth,
fills the page cache the compute faults from for experts (16 of 16 ranges resident afterwards in the reader test,
where an unbuffered queue left 0 of 16), reads table rows unbuffered without filling the cache (0 pages resident
afterwards against 32 MiB buffered, measured above), skips resident ranges, produces identical output, counts its
errors, and reads no more bytes from the drive than the faults.

Not run: a Qwen3.8-Flash-Next-class 28.8 GB n-gram table (no such file here; the table path is covered by the reader tests,
the hot-row cache tests, the 8 GiB row measurement above, and the `Ram`/`Cached` choices on OLMoE's 58 MB embedding), macOS
and Windows runs (compiled only), and SATA or network drives.
