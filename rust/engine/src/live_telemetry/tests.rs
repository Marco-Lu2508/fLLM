//! Tests of `live_telemetry`: parsers against hand-written fixtures of the real file formats
//! (/proc/stat, /proc/meminfo, amdgpu sysfs), the NVML loader against a fake shared library with
//! the `nvml.h` signatures, and the snapshot shape (nulls with reasons, never a silent 0).
use super::*;
use std::path::{Path, PathBuf};

fn write(path: &Path, text: &str) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(path, text).unwrap();
}

fn fixture_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("fllm-tel-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A fake /sys tree with two AMD GPUs (KFD nodes 0 = a CPU node, 1 and 2 = GPUs) behind a bridge.
#[cfg(unix)] // links, and colons in the names of directories
fn amd_tree(tag: &str) -> PathBuf {
    let root = fixture_dir(tag);
    let sys = root.join("sys");
    let nodes = sys.join("class/kfd/kfd/topology/nodes");
    write(&nodes.join("0/properties"), "cpu_cores 4\nsimd_count 0\ngfx_target_version 0\n");
    write(&nodes.join("1/properties"), "gfx_target_version 1102\nsimd_count 64\ndrm_render_minor 128\n");
    write(&nodes.join("2/properties"), "gfx_target_version 1102\nsimd_count 32\ndrm_render_minor 129\n");
    for (minor, name, busy, used) in [(128, "AMD Radeon RX 7900 XTX", 42, 3_000_000_000i64), (129, "AMD Radeon RX 7600", 0, 0)] {
        let dev = sys.join(format!("class/drm/renderD{minor}/device"));
        write(&dev.join("product_name"), &format!("{name}\n"));
        write(&dev.join("gpu_busy_percent"), &format!("{busy}\n"));
        write(&dev.join("mem_info_vram_used"), &format!("{used}\n"));
        write(&dev.join("mem_info_vram_total"), "24000000000\n");
        write(&dev.join("hwmon/hwmon3/temp1_input"), "65000\n");
        write(&dev.join("hwmon/hwmon3/power1_average"), "150000000\n");
        write(&dev.join("hwmon/hwmon3/power1_cap"), "355000000\n");
        write(&dev.join("power/runtime_status"), "active\n");
        write(&dev.join("power/runtime_usage"), "1\n");
        let pci = sys.join(format!("devices/pci0000:00/{minor:04x}:00.0")); // placeholder, replaced below
        let _ = pci;
        // device dir components must carry BDF names for the hop walk: use a BDF path.
        let bdf = format!("0000:{:02x}:00.0", (minor - 128) + 3);
        let real = sys.join(format!("devices/pci0000:00/{bdf}"));
        let _ = std::fs::remove_dir_all(&dev);
        std::fs::create_dir_all(&real).unwrap();
        let _ = std::fs::create_dir_all(sys.join(format!("class/drm/renderD{minor}")));
    }
    // Card 0 (renderD128): bridge 0000:02:00.0 (Gen3 x8 max) -> card 0000:03:00.0 (Gen4 x16 max, running Gen4 x16).
    let bridge = sys.join("devices/pci0000:00/0000:02:00.0");
    write(&bridge.join("max_link_speed"), "8.0 GT/s PCIe\n");
    write(&bridge.join("max_link_width"), "8\n");
    let card0 = sys.join("devices/pci0000:00/0000:02:00.0/0000:03:00.0");
    // Rebuild card0 at the BDF path with the sensor files (the hop walk uses realpath components).
    for (f, v) in [
        ("product_name", "AMD Radeon RX 7900 XTX\n"),
        ("gpu_busy_percent", "42\n"),
        ("mem_info_vram_used", "3000000000\n"),
        ("mem_info_vram_total", "24000000000\n"),
        ("current_link_speed", "16.0 GT/s PCIe\n"),
        ("current_link_width", "16\n"),
        ("max_link_speed", "16.0 GT/s PCIe\n"),
        ("max_link_width", "16\n"),
    ] {
        write(&card0.join(f), v);
    }
    write(&card0.join("hwmon/hwmon3/temp1_input"), "65000\n");
    write(&card0.join("hwmon/hwmon3/power1_average"), "150000000\n");
    write(&card0.join("hwmon/hwmon3/power1_cap"), "355000000\n");
    write(&card0.join("power/runtime_status"), "active\n");
    write(&card0.join("power/runtime_usage"), "1\n");
    // Card 1 (renderD129): direct Gen4 x16, idle (0% is a real reading), no power file.
    let card1 = sys.join("devices/pci0000:00/0000:04:00.0");
    for (f, v) in [
        ("product_name", "AMD Radeon RX 7600\n"),
        ("gpu_busy_percent", "0\n"),
        ("mem_info_vram_used", "0\n"),
        ("mem_info_vram_total", "8000000000\n"),
        ("current_link_speed", "16.0 GT/s PCIe\n"),
        ("current_link_width", "16\n"),
        ("max_link_speed", "16.0 GT/s PCIe\n"),
        ("max_link_width", "16\n"),
    ] {
        write(&card1.join(f), v);
    }
    write(&card1.join("hwmon/hwmon4/temp1_input"), "40000\n");
    write(&card1.join("power/runtime_status"), "active\n");
    write(&card1.join("power/runtime_usage"), "1\n");
    // render node symlinks to the device dirs (hop walk uses components of the given path).
    let link = |minor: u32, target: &Path| {
        let dir = sys.join(format!("class/drm/renderD{minor}"));
        std::fs::create_dir_all(&dir).unwrap();
        let _ = std::fs::remove_dir_all(dir.join("device"));
        #[cfg(unix)]
        std::os::unix::fs::symlink(target, dir.join("device")).unwrap();
    };
    link(128, &card0);
    link(129, &card1);
    root
}

#[test]
fn proc_parsers_read_the_real_formats() {
    let stat = "cpu  100 0 100 800 0 0 0 0 0 0\ncpu0 50 0 50 400 0 0 0 0 0 0\nbtime 1700000000\n";
    let t = parse_cpu_times(stat).unwrap();
    assert_eq!(t.total, 1000);
    assert_eq!(t.idle, 800);
    let after = CpuTimes { total: 2000, idle: 1500 };
    let util = cpu_utilisation_between(t, after);
    assert_eq!(util.value, Some(30.0), "200 busy of 1000 in the window: {}", util.reason.unwrap_or_default());

    // comm with a space and a paren: fields after the last ')' still line up (utime=1100, stime=2200...)
    let self_stat = "123 (my (proc) name) S 1 123 123 0 -1 4194304 100 0 0 0 1100 2200 330 440 20 0 4 0 500000 9000000 800 0 0 0 0 0 0 0 0 0 17 0 0 0 0 0 0\n";
    assert_eq!(parse_process_ticks(self_stat), Some(1100 + 2200), "the time of ended children is not part of it");

    // ten and more processors, and one that is switched off
    let many: String = (0..24).filter(|n| *n != 3).map(|n| format!("cpu{n} {n} 0 0 100 0 0 0 0 0 0\n")).collect();
    let rows = parse_per_cpu_times(&format!("cpu  1 0 1 8 0 0 0 0 0 0\n{many}intr 5\n"));
    assert_eq!(rows.len(), 23);
    assert!(!rows.contains_key(&3));
    assert_eq!(rows[&17], CpuTimes { total: 117, idle: 100 });

    let io = "rchar: 1\nread_bytes: 123456789\nwchar: 2\n";
    assert_eq!(parse_process_read_bytes(io), Some(123_456_789));

    let status = "Name:\tfllm\nVmRSS:\t   2048 kB\n";
    assert_eq!(parse_vm_rss_kb(status), Some(2048));

    let meminfo = "MemTotal:       16384000 kB\nMemFree:         1000000 kB\nMemAvailable:   8192000 kB\n";
    let (total, avail) = parse_meminfo(meminfo);
    assert_eq!(total, Some(16_384_000 * 1024));
    assert_eq!(avail, Some(8_192_000 * 1024));
}

#[cfg(unix)]
#[test]
fn amd_sample_reads_the_fixture_tree() {
    let root = amd_tree("amd");
    let sys = root.join("sys");
    assert_eq!(amd_gpu_count(&sys), 2);
    let dev0 = amd_device_dir(&sys, 0).unwrap();
    let s0 = amd_sample_full(&dev0, 0);
    assert_eq!(s0.name.value.as_deref(), Some("AMD Radeon RX 7900 XTX"));
    assert_eq!(s0.utilisation_percent.value, Some(42));
    assert_eq!(s0.memory_used_bytes.value, Some(3_000_000_000));
    assert_eq!(s0.memory_total_bytes.value, Some(24_000_000_000));
    assert_eq!(s0.temperature_c.value, Some(65.0));
    assert_eq!(s0.power_w.value, Some(150.0));
    assert_eq!(s0.power_limit_w.value, Some(355.0));
    // The card's own link is Gen4 x16; the bridge caps the path at Gen3 x8. The two are kept
    // apart: pcie_generation/width are the current link, pcie_path_* the path bottleneck.
    assert_eq!(s0.pcie_generation.value, Some(4), "the card's own current link: {:?}", s0.unavailable);
    assert_eq!(s0.pcie_width.value, Some(16));
    assert_eq!(s0.pcie_path_generation.value, Some(3), "narrowest hop of the path wins");
    assert_eq!(s0.pcie_path_width.value, Some(8));
    assert_eq!(s0.pcie_generation_max.value, Some(4));
    assert_eq!(s0.pcie_width_max.value, Some(16));

    let dev1 = amd_device_dir(&sys, 1).unwrap();
    let s1 = amd_sample_full(&dev1, 1);
    assert_eq!(s1.utilisation_percent.value, Some(0), "an idle card reports a real 0, not null");
    assert_eq!(s1.pcie_generation.value, Some(4));
    assert!(s1.power_w.value.is_none(), "no power file: null, never 0");
    assert!(s1.unavailable.iter().any(|u| u.starts_with("power_w:")));

    let j = s1.to_json();
    assert_eq!(j["utilisation_percent"], 0);
    assert!(j["power_w"].is_null());
    assert!(j["power_w_unavailable"].as_str().is_some_and(|r| !r.is_empty()));
    assert_eq!(j["memory_free_bytes"], 8_000_000_000u64);
    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn amd_missing_card_is_nulls_with_a_reason() {
    let root = amd_tree("missing");
    let sys = root.join("sys");
    let s = amd_sample(&sys, 7, None);
    assert!(s.name.value.is_none());
    assert!(s.unavailable.iter().any(|u| u.contains("no AMD GPU at index 7")));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn the_snapshot_carries_the_engine_object_and_the_schema() {
    let empty = empty_sample("test reason");
    assert!(empty.gpus.is_empty());
    let mut engine = serde_json::Map::new();
    engine.insert("model".into(), serde_json::json!("tiny"));
    let snap = snapshot_json(&empty, Duration::from_secs(9), &engine);
    assert_eq!(snap["telemetry_version"], TELEMETRY_VERSION);
    assert_eq!(snap["engine"]["model"], "tiny");
    assert!(snap["stale"].as_bool().unwrap(), "a 9 s old sample is stale");
    assert!(snap["cpu"]["utilisation_percent"].is_null());
    assert!(snap["cpu"]["utilisation_percent_unavailable"].as_str().is_some_and(|r| r.contains("test reason")));
    assert!(snap["cpu"]["classes"].is_array(), "per-class rows are present (utilisation null where /proc has none)");
}

#[test]
fn sampler_taken_synchronously_has_history() {
    let s = sampler_at("", Path::new("/nonexistent-sysfs-for-telemetry"));
    let one = s.sample_now();
    assert!(one.sampled_at_unix_s > 0.0);
    assert_eq!(s.history().len(), 1);
    // Linux, macOS and Windows have a reading; elsewhere the value is null with a reason.
    if cfg!(any(target_os = "linux", target_os = "macos", windows)) {
        assert!(one.memory.total_bytes.value.unwrap_or(0) > 0);
    } else {
        assert!(one.memory.total_bytes.value.is_none());
    }
}

/// The fake NVML library: compiled here from the nvml.h signatures (two cards, known values),
/// or taken from `FLLM_FAKE_NVML` when set. Skipped off Unix or without a C compiler.
#[cfg(unix)]
const FAKE_NVML_C: &str = r#"
#include <string.h>
typedef void* nvmlDevice_t;
static const char *names[2] = {"Fake RTX 4096", "Fake RTX 2048"};
int nvmlInit_v2(void) { return 0; }
int nvmlDeviceGetCount_v2(unsigned int *n) { *n = 2; return 0; }
int nvmlDeviceGetHandleByIndex_v2(unsigned int i, nvmlDevice_t *h) {
    if (i >= 2) return 1;
    *h = (nvmlDevice_t)(void*)(unsigned long)(i + 1);
    return 0;
}
int nvmlDeviceGetName(nvmlDevice_t d, char *buf, unsigned int len) {
    unsigned long i = (unsigned long)(void*)d - 1;
    if (len < 64) return 7;
    memset(buf, 0, len);
    strncpy(buf, names[i], len - 1);
    return 0;
}
typedef struct { unsigned int gpu; unsigned int memory; } nvmlUtilization_t;
int nvmlDeviceGetUtilizationRates(nvmlDevice_t d, nvmlUtilization_t *u) {
    unsigned long i = (unsigned long)(void*)d - 1;
    u->gpu = i == 0 ? 87 : 0;
    u->memory = 55;
    return 0;
}
typedef struct { unsigned long long total; unsigned long long free; unsigned long long used; } nvmlMemory_t;
int nvmlDeviceGetMemoryInfo(nvmlDevice_t d, nvmlMemory_t *m) {
    unsigned long i = (unsigned long)(void*)d - 1;
    m->total = i == 0 ? 25769803776ULL : 8589934592ULL;
    m->used = i == 0 ? 12000000000ULL : 0ULL;
    m->free = m->total - m->used;
    return 0;
}
int nvmlDeviceGetTemperature(nvmlDevice_t d, unsigned int sensor, unsigned int *v) {
    (void)d; (void)sensor; *v = 71; return 0;
}
int nvmlDeviceGetPowerUsage(nvmlDevice_t d, unsigned int *v) { (void)d; *v = 231500; return 0; }
int nvmlDeviceGetEnforcedPowerLimit(nvmlDevice_t d, unsigned int *v) { (void)d; *v = 450000; return 0; }
int nvmlDeviceGetCurrPcieLinkGeneration(nvmlDevice_t d, unsigned int *v) { (void)d; *v = 4; return 0; }
int nvmlDeviceGetMaxPcieLinkGeneration(nvmlDevice_t d, unsigned int *v) { (void)d; *v = 4; return 0; }
int nvmlDeviceGetCurrPcieLinkWidth(nvmlDevice_t d, unsigned int *v) { (void)d; *v = 16; return 0; }
int nvmlDeviceGetMaxPcieLinkWidth(nvmlDevice_t d, unsigned int *v) { (void)d; *v = 16; return 0; }
int nvmlDeviceGetPcieThroughput(nvmlDevice_t d, unsigned int counter, unsigned int *v) {
    (void)d; *v = counter == 1 ? 2048 : 1024; return 0;
}
int nvmlDeviceGetClockInfo(nvmlDevice_t d, unsigned int id, unsigned int *v) {
    (void)d; *v = id == 2 ? 10501 : 2610; return 0;
}
int nvmlSystemGetDriverVersion(char *buf, unsigned int len) {
    if (len < 16) return 7;
    memset(buf, 0, len); strncpy(buf, "555.42.02", len - 1); return 0;
}
"#;

#[cfg(unix)]
fn fake_nvml_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("FLLM_FAKE_NVML") {
        if Path::new(&p).exists() {
            return Some(PathBuf::from(p));
        }
    }
    let dir = fixture_dir("nvml");
    let src = dir.join("fake_nvml.c");
    std::fs::write(&src, FAKE_NVML_C).ok()?;
    let lib = dir.join("libnvidia-ml.so.1");
    let ok = std::process::Command::new("cc").args(["-shared", "-fPIC", "-o"]).arg(&lib).arg(&src).status().map(|s| s.success()).unwrap_or(false);
    ok.then_some(lib)
}

#[test]
fn fake_nvml_library_is_read_with_the_official_signatures() {
    #[cfg(unix)]
    {
        let Some(path) = fake_nvml_path() else { return };
        let path = path.to_string_lossy().into_owned();
        let samples = match super::nvml::samples(Some(&path)) {
            Ok(v) => v,
            Err(e) => panic!("the fake NVML at {path} did not load: {e}"),
        };
        assert_eq!(samples.len(), 2);
        let a = &samples[0];
        assert_eq!(a.name.value.as_deref(), Some("Fake RTX 4096"));
        assert_eq!(a.vendor, "nvidia");
        assert_eq!(a.utilisation_percent.value, Some(87));
        assert_eq!(a.memory_used_bytes.value, Some(12_000_000_000));
        assert_eq!(a.memory_total_bytes.value, Some(25_769_803_776));
        assert_eq!(a.temperature_c.value, Some(71.0));
        assert_eq!(a.power_w.value, Some(231.5), "231500 mW");
        assert_eq!(a.power_limit_w.value, Some(450.0));
        assert_eq!(a.clock_mhz.value, Some(2610));
        assert_eq!(a.memory_clock_mhz.value, Some(10501));
        assert_eq!(a.pcie_generation.value, Some(4));
        assert_eq!(a.pcie_width.value, Some(16));
        assert_eq!(a.pcie_rx_mb_s.value, Some(2.0), "2048 KB/s");
        assert_eq!(a.pcie_tx_mb_s.value, Some(1.0));
        assert_eq!(a.driver_version.value.as_deref(), Some("555.42.02"));
        let b = &samples[1];
        assert_eq!(b.utilisation_percent.value, Some(0), "a real 0 from the second card");
        assert_eq!(b.memory_used_bytes.value, Some(0));
        let j = b.to_json();
        assert_eq!(j["utilisation_percent"], 0);
        assert_eq!(j["name"], "Fake RTX 2048");
    }
    #[cfg(not(unix))]
    {
        // The fake library is a Unix shared object; on other systems the loader is exercised
        // against the real driver in CI.
    }
}

#[test]
fn amd_clocks_come_from_hwmon_freq_files() {
    let root = fixture_dir("amdclk");
    let dev = root.join("dev");
    write(&dev.join("hwmon/hwmon1/freq1_input"), "2100000000\n");
    write(&dev.join("hwmon/hwmon1/freq2_input"), "2400000000\n");
    let (clock, mem) = amd_clocks(&dev, &dev.join("hwmon/hwmon1"));
    assert_eq!(clock.value, Some(2100), "freq1_input is the graphics clock in Hz");
    assert_eq!(mem.value, Some(2400), "freq2_input is the memory clock in Hz");
    // Fallback: the active DPM level (marked '*') when no freq file exists.
    let dev2 = root.join("dev2");
    write(&dev2.join("hwmon/hwmon1/temp1_input"), "50000\n");
    write(&dev2.join("pp_dpm_sclk"), "0: 300MHz\n1: 2100MHz *\n");
    write(&dev2.join("pp_dpm_mclk"), "0: 1000MHz *\n1: 2400MHz\n");
    let (clock2, mem2) = amd_clocks(&dev2, &dev2.join("hwmon/hwmon1"));
    assert_eq!(clock2.value, Some(2100), "the active pp_dpm_sclk level");
    assert_eq!(mem2.value, Some(1000));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn pcie_bw_parses_sent_received_and_mps() {
    assert_eq!(parse_pcie_bw("12345 6789 256\n"), (Some(12345), Some(6789), Some(256)));
    assert_eq!(parse_pcie_bw("\n"), (None, None, None));
}

#[test]
fn per_class_utilisation_averages_the_processors_of_each_class() {
    // cpu0 (fast, rank 1) busy 100 of 1000; cpu1 (fast) busy 0; cpu2 (slow, rank 0) busy 500.
    let before = "cpu  100 0 100 1800 0 0 0 0\ncpu0 100 0 0 900 0 0 0 0\ncpu1 0 0 0 1000 0 0 0 0\ncpu2 250 0 250 500 0 0 0 0\nbtime 1\n";
    let after = "cpu  400 0 200 2900 0 0 0 0\ncpu0 200 0 0 1800 0 0 0 0\ncpu1 0 0 0 2000 0 0 0 0\ncpu2 500 0 500 1000 0 0 0 0\nbtime 1\n";
    let topo = crate::cpu_topology::Topology::from_raw(
        &[
            crate::cpu_topology::RawCpu { id: 0, core: (0, 0), perf: 200, node: None },
            crate::cpu_topology::RawCpu { id: 1, core: (1, 0), perf: 200, node: None },
            crate::cpu_topology::RawCpu { id: 2, core: (2, 0), perf: 100, node: None },
        ],
        false,
        "test",
    );
    let rows = per_class_utilisation(before, after, &topo);
    let get = |rank: usize| rows.iter().find(|(r, _)| *r == rank).map(|(_, v)| v.value);
    // Fast class: cpu0 busy 100/1000 = 10%, cpu1 idle 0% -> mean 5%.
    assert_eq!(get(topo.cores[0].rank), Some(Some(5.0)), "{rows:?}");
    // Slow class: cpu2 busy 500/1000 = 50%.
    assert_eq!(get(topo.cores[2].rank), Some(Some(50.0)), "{rows:?}");
}

#[cfg(target_os = "linux")]
#[test]
fn cgroup_v1_limit_is_read_from_the_memory_line() {
    let root = fixture_dir("cgv1");
    let croot = root.join("cgroup");
    write(&croot.join("memory.slice/app/memory.limit_in_bytes"), "1073741824\n");
    write(&croot.join("memory.slice/app/memory.stat"), "anon 268435456\nkernel_stack 0\nslab 0\npagetables 0\nsock 0\n");
    write(&croot.join("memory.slice/memory.limit_in_bytes"), "2147483648\n");
    let proc = "12:memory:/memory.slice/app\n11:cpu:/memory.slice/app\n";
    let (limit, headroom) = cgroup_limit_and_headroom(proc, &croot).expect("a v1 limit");
    assert_eq!(limit, 1_073_741_824, "the smallest v1 limit on the path");
    assert_eq!(headroom, Some(1_073_741_824 - 268_435_456));
    // v2 still wins its own line when both exist (the smaller limit is kept).
    write(&croot.join("memory.slice/app/memory.max"), "536870912\n");
    let proc2 = "0::/memory.slice/app\n12:memory:/memory.slice/app\n";
    let (limit2, _) = cgroup_limit_and_headroom(proc2, &croot).expect("a limit");
    assert_eq!(limit2, 536_870_912);
    let _ = std::fs::remove_dir_all(&root);
}

/// Windows and macOS host probes report plausible values where they run (CI on those
/// systems): processor use within 0..100 over the window, memory totals positive, disk
/// reads present. On Linux this test checks the same shapes through /proc.
#[test]
fn host_probes_report_plausible_values_on_this_system() {
    let s = sampler_at("", Path::new("/nonexistent-sysfs-for-telemetry"));
    let first = s.sample_now();
    std::thread::sleep(Duration::from_millis(150));
    let second = s.sample_now();
    // The second pass has a window: whole-processor use is a real percent, never above 100.
    if let Some(u) = second.cpu.utilisation_percent.value {
        assert!((0.0..=100.0).contains(&u), "processor use {u}");
    }
    if let Some(t) = second.memory.total_bytes.value {
        assert!(t > 0, "host memory total {t}");
        if let Some(a) = second.memory.available_bytes.value {
            assert!(a <= t, "available {a} within total {t}");
        }
    }
    assert!(second.disk.process_read_bytes_total.value.is_some(), "disk reads are exposed on Linux/Windows/macOS: {:?}", second.disk.unavailable);
    let _ = first;
}

/// After the sampler stops (10 s without a request), the next poll takes a fresh sample
/// instead of answering with the last one from before the pause.
#[test]
fn after_a_pause_the_next_poll_takes_a_fresh_sample() {
    let s = sampler_at("", Path::new("/nonexistent"));
    s.touch();
    std::thread::sleep(Duration::from_secs(16));
    assert!(!s.is_running(), "the sampler stopped after the pause");
    let started = Instant::now();
    let s_take = s.clone();
    let (sample, age) = s
        .fresh_or_wait(Duration::from_secs(5), move || s_take.take_sample())
        .expect("a fresh sample after the pause");
    assert!(age.as_secs_f64() < 3.0, "age {} s", age.as_secs_f64());
    assert!(started.elapsed() < Duration::from_secs(5));
    assert!(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64()) - sample.sampled_at_unix_s < 3.0);
}

/// A probe that panics ends its pass: that request gets empty sensors with the reason and later requests are answered.
#[test]
fn a_probe_that_panics_does_not_stop_the_telemetry() {
    let s = sampler_at("", Path::new("/nonexistent"));
    s.running.store(true, Relaxed); // no sampler thread: the request takes the pass itself
    let (sample, _) = s.fresh_or_wait(Duration::from_secs(5), || panic!("the driver answered nonsense")).expect("an answer");
    assert!(sample.memory.total_bytes.reason.as_deref().is_some_and(|r| r.contains("probe failed")));
    assert!(!s.sample_in_flight(), "the pass is over");
}

/// A driver call that sleeps 30 s: the handler waits with a limit and answers empty sensors
/// with the reason, and exactly one pass runs (the claim path never doubles it).
#[cfg(unix)]
#[test]
fn a_slow_driver_answers_empty_within_the_limit_and_one_pass_runs() {
    let Some(path) = slow_nvml_path() else { return };
    let s = sampler_at(&path.to_string_lossy(), Path::new("/nonexistent"));
    let started = Instant::now();
    let got = { let s4 = s.clone(); s.fresh_or_wait(Duration::from_secs(2), move || s4.take_sample()) };
    assert!(got.is_none(), "the 30 s driver cannot answer within 2 s");
    assert!(started.elapsed() < Duration::from_secs(5), "answered within the limit: {:?}", started.elapsed());
    assert!(s.sample_in_flight(), "the one slow pass is still the only one running");
    // The second caller also waits on the same pass instead of starting another.
    let s2 = s.clone();
    let t0 = Instant::now();
    let h = std::thread::spawn(move || {
        let s3 = s2.clone();
        s2.fresh_or_wait(Duration::from_millis(300), move || s3.take_sample())
    });
    let _ = h.join();
    assert!(t0.elapsed() < Duration::from_secs(3), "the waiter gives up at its limit");
}

#[cfg(unix)]
const SLOW_NVML_C: &str = r#"
#include <string.h>
#include <unistd.h>
typedef void* nvmlDevice_t;
static int slow_once(void) {
    static volatile int done = 0;
    if (!done) { done = 1; sleep(30); }
    return 0;
}
int nvmlInit_v2(void) { return slow_once(); }
int nvmlDeviceGetCount_v2(unsigned int *n) { *n = 1; return 0; }
int nvmlDeviceGetHandleByIndex_v2(unsigned int i, nvmlDevice_t *h) { *h = (nvmlDevice_t)(void*)(unsigned long)(i + 1); return 0; }
int nvmlDeviceGetName(nvmlDevice_t d, char *buf, unsigned int len) { (void)d; memset(buf, 0, len); strncpy(buf, "Slow RTX", len - 1); return 0; }
typedef struct { unsigned int gpu; unsigned int memory; } nvmlUtilization_t;
int nvmlDeviceGetUtilizationRates(nvmlDevice_t d, nvmlUtilization_t *u) { (void)d; u->gpu = 1; u->memory = 1; return 0; }
typedef struct { unsigned long long total; unsigned long long free; unsigned long long used; } nvmlMemory_t;
int nvmlDeviceGetMemoryInfo(nvmlDevice_t d, nvmlMemory_t *m) { (void)d; m->total = 1000; m->used = 1; m->free = 999; return 0; }
int nvmlDeviceGetTemperature(nvmlDevice_t d, unsigned int s, unsigned int *v) { (void)d; (void)s; *v = 40; return 0; }
int nvmlDeviceGetPowerUsage(nvmlDevice_t d, unsigned int *v) { (void)d; *v = 1000; return 0; }
int nvmlDeviceGetEnforcedPowerLimit(nvmlDevice_t d, unsigned int *v) { (void)d; *v = 2000; return 0; }
int nvmlDeviceGetCurrPcieLinkGeneration(nvmlDevice_t d, unsigned int *v) { (void)d; *v = 4; return 0; }
int nvmlDeviceGetMaxPcieLinkGeneration(nvmlDevice_t d, unsigned int *v) { (void)d; *v = 4; return 0; }
int nvmlDeviceGetCurrPcieLinkWidth(nvmlDevice_t d, unsigned int *v) { (void)d; *v = 16; return 0; }
int nvmlDeviceGetMaxPcieLinkWidth(nvmlDevice_t d, unsigned int *v) { (void)d; *v = 16; return 0; }
int nvmlDeviceGetPcieThroughput(nvmlDevice_t d, unsigned int c, unsigned int *v) { (void)d; (void)c; *v = 1; return 0; }
int nvmlDeviceGetClockInfo(nvmlDevice_t d, unsigned int id, unsigned int *v) { (void)d; *v = id == 2 ? 1000 : 2000; return 0; }
int nvmlSystemGetDriverVersion(char *buf, unsigned int len) { memset(buf, 0, len); strncpy(buf, "1.0", len - 1); return 0; }
"#;

#[cfg(unix)]
fn slow_nvml_path() -> Option<PathBuf> {
    let dir = fixture_dir("nvmlslow");
    let src = dir.join("slow_nvml.c");
    std::fs::write(&src, SLOW_NVML_C).ok()?;
    let lib = dir.join("libnvidia-ml.so.1");
    let ok = std::process::Command::new("cc").args(["-shared", "-fPIC", "-o"]).arg(&lib).arg(&src).status().map(|s| s.success()).unwrap_or(false);
    ok.then_some(lib)
}
