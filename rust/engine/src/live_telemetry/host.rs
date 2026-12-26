//! Readings of the operating system: processor time, memory, and the bytes this process read.
//!
//! Linux reads `/proc`, macOS and Windows ask the system through the declarations of `libc` and `windows-sys`.
//! The time of this process is counted in ticks of a hundredth of a second. Every function returns `None` when the system does not answer, never a zero in its place.
use super::CpuTimes;

#[cfg(target_os = "linux")]
mod system {
    use super::super::{parse_cpu_times, parse_meminfo, parse_process_read_bytes, parse_process_ticks, parse_vm_rss_kb};
    use super::{CpuTimes, Memory};

    fn read(path: &str) -> Option<String> {
        std::fs::read_to_string(path).ok()
    }
    pub fn cpu_times() -> Option<CpuTimes> {
        parse_cpu_times(&read("/proc/stat")?)
    }
    pub fn process_ticks() -> Option<u64> {
        parse_process_ticks(&read("/proc/self/stat")?)
    }
    pub fn process_read_bytes() -> Option<u64> {
        parse_process_read_bytes(&read("/proc/self/io")?)
    }
    pub fn memory() -> Memory {
        let (total, available) = parse_meminfo(&read("/proc/meminfo").unwrap_or_default());
        let resident = read("/proc/self/status").and_then(|s| parse_vm_rss_kb(&s)).map(|kib| kib * 1024);
        Memory { total, available, resident }
    }
}

#[cfg(target_os = "macos")]
// libc points to another crate for the Mach calls; its declarations stay correct
#[allow(deprecated)]
mod system {
    use super::{CpuTimes, Memory};
    use std::mem::{size_of, zeroed};

    /// The port of this machine. Each call of `mach_host_self` takes another reference, so it is asked for once.
    fn host() -> libc::mach_port_t {
        static HOST: std::sync::OnceLock<libc::mach_port_t> = std::sync::OnceLock::new();
        // SAFETY: the call has no arguments and no preconditions
        *HOST.get_or_init(|| unsafe { libc::mach_host_self() })
    }

    pub fn cpu_times() -> Option<CpuTimes> {
        let mut processors: libc::natural_t = 0;
        let mut info: libc::processor_info_array_t = std::ptr::null_mut();
        let mut length: libc::mach_msg_type_number_t = 0;
        // SAFETY: the three results are valid for writing; the system allocates the array it returns
        let code = unsafe { libc::host_processor_info(host(), libc::PROCESSOR_CPU_LOAD_INFO, &mut processors, &mut info, &mut length) };
        if code != libc::KERN_SUCCESS || info.is_null() {
            return None;
        }
        // SAFETY: the system returned `length` integers at `info`
        let ticks = unsafe { std::slice::from_raw_parts(info, length as usize) };
        let (mut total, mut idle) = (0u64, 0u64);
        // the counters are unsigned, the array is declared with signed integers
        for processor in ticks.as_chunks::<{ libc::CPU_STATE_MAX as usize }>().0 {
            total += processor.iter().map(|t| u64::from(*t as u32)).sum::<u64>();
            idle += u64::from(processor[libc::CPU_STATE_IDLE as usize] as u32);
        }
        // SAFETY: gives back the array of this call; it is not read after this line
        unsafe { libc::vm_deallocate(libc::mach_task_self(), info as libc::vm_address_t, length as usize * size_of::<libc::integer_t>()) };
        (processors > 0).then_some(CpuTimes { total, idle })
    }

    pub fn process_ticks() -> Option<u64> {
        // SAFETY: rusage is plain data, and the call fills it
        let usage = unsafe {
            let mut usage: libc::rusage = zeroed();
            (libc::getrusage(libc::RUSAGE_SELF, &mut usage) == 0).then_some(usage)?
        };
        let micros = |t: libc::timeval| t.tv_sec as u64 * 1_000_000 + t.tv_usec as u64;
        Some((micros(usage.ru_utime) + micros(usage.ru_stime)) / 10_000)
    }

    fn process_usage() -> Option<libc::rusage_info_v2> {
        // SAFETY: the structure belongs to the version that is asked for, and the call fills it
        unsafe {
            let mut usage: libc::rusage_info_v2 = zeroed();
            let code = libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V2, (&raw mut usage).cast());
            (code == 0).then_some(usage)
        }
    }

    pub fn process_read_bytes() -> Option<u64> {
        process_usage().map(|u| u.ri_diskio_bytesread)
    }

    pub fn memory() -> Memory {
        let mut total = 0u64;
        let mut size = size_of::<u64>();
        // SAFETY: `hw.memsize` is a 64-bit number, and `size` says how much room there is
        let code = unsafe { libc::sysctlbyname(c"hw.memsize".as_ptr(), (&raw mut total).cast(), &mut size, std::ptr::null_mut(), 0) };
        // SAFETY: the count says how many integers the structure holds; the call fills at most that many
        let available = unsafe {
            let mut pages: libc::vm_statistics64 = zeroed();
            let mut count = libc::HOST_VM_INFO64_COUNT;
            let code = libc::host_statistics64(host(), libc::HOST_VM_INFO64, (&raw mut pages).cast(), &mut count);
            let page = libc::sysconf(libc::_SC_PAGESIZE);
            // the free pages contain the ones that were read ahead; inactive pages are given back when memory is needed
            (code == libc::KERN_SUCCESS && page > 0).then(|| (u64::from(pages.free_count) + u64::from(pages.inactive_count)) * page as u64)
        };
        Memory { total: (code == 0 && total > 0).then_some(total), available, resident: process_usage().map(|u| u.ri_resident_size) }
    }
}

#[cfg(windows)]
mod system {
    use super::{CpuTimes, Memory};
    use std::mem::{size_of, zeroed};
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessIoCounters, GetProcessTimes, GetSystemTimes, IO_COUNTERS};

    /// Units of 100 ns.
    fn units(t: FILETIME) -> u64 {
        u64::from(t.dwHighDateTime) << 32 | u64::from(t.dwLowDateTime)
    }

    pub fn cpu_times() -> Option<CpuTimes> {
        // SAFETY: plain data, and the call fills all three
        let (idle, kernel, user) = unsafe {
            let (mut idle, mut kernel, mut user): (FILETIME, FILETIME, FILETIME) = zeroed();
            (GetSystemTimes(&mut idle, &mut kernel, &mut user) != 0).then_some((idle, kernel, user))?
        };
        // the kernel time contains the idle time
        Some(CpuTimes { total: units(kernel) + units(user), idle: units(idle) })
    }

    pub fn process_ticks() -> Option<u64> {
        // SAFETY: plain data, and the call fills all four; the handle of the own process needs no closing
        let (kernel, user) = unsafe {
            let (mut created, mut ended, mut kernel, mut user): (FILETIME, FILETIME, FILETIME, FILETIME) = zeroed();
            (GetProcessTimes(GetCurrentProcess(), &mut created, &mut ended, &mut kernel, &mut user) != 0).then_some((kernel, user))?
        };
        Some((units(kernel) + units(user)) / 100_000)
    }

    pub fn process_read_bytes() -> Option<u64> {
        // SAFETY: plain data, and the call fills it
        unsafe {
            let mut counters: IO_COUNTERS = zeroed();
            (GetProcessIoCounters(GetCurrentProcess(), &mut counters) != 0).then_some(counters.ReadTransferCount)
        }
    }

    pub fn memory() -> Memory {
        // SAFETY: both structures carry their own size, which the calls check before they write
        let (machine, process) = unsafe {
            let mut machine = MEMORYSTATUSEX { dwLength: size_of::<MEMORYSTATUSEX>() as u32, ..zeroed() };
            let mut process = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..zeroed() };
            let size = process.cb;
            (
                (GlobalMemoryStatusEx(&mut machine) != 0).then_some(machine),
                (K32GetProcessMemoryInfo(GetCurrentProcess(), &mut process, size) != 0).then_some(process),
            )
        };
        Memory { total: machine.map(|m| m.ullTotalPhys), available: machine.map(|m| m.ullAvailPhys), resident: process.map(|p| p.WorkingSetSize as u64) }
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
mod system {
    use super::{CpuTimes, Memory};

    pub fn cpu_times() -> Option<CpuTimes> {
        None
    }
    pub fn process_ticks() -> Option<u64> {
        None
    }
    pub fn process_read_bytes() -> Option<u64> {
        None
    }
    pub fn memory() -> Memory {
        Memory::default()
    }
}

/// Memory in bytes: of the machine, what a program can still get, and what this process holds.
#[derive(Debug, Clone, Copy, Default)]
pub struct Memory {
    pub total: Option<u64>,
    pub available: Option<u64>,
    pub resident: Option<u64>,
}

pub use system::{cpu_times, memory, process_read_bytes, process_ticks};

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    /// Runs on each system the tests run on: a wrong structure or a wrong unit gives values outside these bounds.
    #[test]
    #[cfg(any(target_os = "linux", target_os = "macos", windows))]
    fn the_readings_of_this_machine_are_plausible() {
        let m = memory();
        let (total, available, resident) = (m.total.unwrap(), m.available.unwrap(), m.resident.unwrap());
        assert!((1 << 29..1 << 46).contains(&total), "{m:?}");
        assert!(available > 0 && available < total, "{m:?}");
        assert!((1 << 20..total).contains(&resident), "{m:?}");

        let block = vec![1u8; 64 << 20];
        let grown = memory().resident.unwrap();
        assert!(std::hint::black_box(&block).iter().all(|b| *b == 1));
        assert!(grown > 64 << 20, "a block of 64 MiB is in use, resident {grown}");

        let (cpu, ticks, start) = (cpu_times().unwrap(), process_ticks().unwrap(), Instant::now());
        while start.elapsed() < Duration::from_millis(600) {
            std::hint::black_box((0..10_000u64).sum::<u64>());
        }
        let (cpu_after, used, seconds) = (cpu_times().unwrap(), process_ticks().unwrap() - ticks, start.elapsed().as_secs_f64());
        let processors = std::thread::available_parallelism().unwrap().get() as f64;
        // one thread computed all the time; other tests of this process may add theirs, a busy machine may take some away
        assert!(used >= 6 && (used as f64) < seconds * 200.0 * processors + 10.0, "{used} ticks in {seconds} s");
        let share = super::super::cpu_utilisation_between(cpu, cpu_after).value.unwrap();
        assert!(share > 0.0 && share <= 100.0, "{share} % of {processors} processors, {cpu:?} to {cpu_after:?}");
        assert!(cpu_after.idle < cpu_after.total);

        let before = process_read_bytes();
        #[cfg(not(target_os = "linux"))] // a container may hide this file
        assert!(before.is_some());
        assert!(process_read_bytes() >= before);
    }
}
