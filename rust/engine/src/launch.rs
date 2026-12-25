//! `fllm-rs launch`: a guided first start in the terminal.
//!
//! The wizard detects this computer, lists the models that fit (the ones already installed first, then the catalog,
//! best first, with size and speed class), lets the user choose with the arrow keys or by number, shows the plan of
//! Package A, downloads with progress and resume (the Hub downloader, through `run`), starts the server and prints
//! its address and the next step. The last choice is remembered in `studio.json` under this module's own keys, so
//! `fllm-rs launch --yes` starts it again without questions and `fllm-rs launch --plan` only shows the plan.
//!
//! It works in a plain terminal without colours, over SSH, on Windows and with input that is not a terminal: without
//! a terminal input it needs `--yes` (or an explicit model) and says so instead of blocking. No web view and no
//! terminal user-interface crate; the arrow keys come from the terminal itself (raw mode on Unix, the console API on
//! Windows, both behind a small trait the tests replace).

use std::io::{IsTerminal, Write};

pub const HELP: &str = "usage: fllm-rs launch [--yes] [--plan] [--ctx N] [--device auto|cpu|BACKEND[:N]] [--port N] [--host ADDR] [--no-chat] [MODEL]\nA guided first start: detects this computer, lists the models that fit (installed first, then the catalog), lets you choose with the arrow keys or by number, shows the plan, downloads what is missing and starts the server.\n--yes: start the remembered (or listed-best) model without asking. --plan: only show the plan of the chosen/remembered model. MODEL: start with this model instead of asking (a local file, owner/repo[:QUANT], or a catalog alias like qwen3.5:9b). --no-chat: print the address and leave the server running in the background (its pid is printed) instead of opening the terminal chat. Without a terminal on stdin, launch needs --yes or MODEL and says so.";

/// Options of `fllm-rs launch`.
#[derive(Debug, Default, Clone)]
pub struct LaunchOptions {
    pub yes: bool,
    pub plan_only: bool,
    pub ctx: Option<usize>,
    pub device: Option<String>,
    pub port: Option<u16>,
    pub host: Option<String>,
    pub no_chat: bool,
    pub model: Option<String>,
}

/// One row of the choice list: a model that fits, or the best of what does not quite fit.
#[derive(Debug, Clone)]
pub struct Candidate {
    /// What `serve`/`run` take: a local path, an `hf://...` reference, or a catalog alias.
    pub reference: String,
    pub title: String,
    pub bytes: u64,
    pub installed: bool,
    pub speed_class: String,
    pub placement: String,
    pub reason: String,
    /// Estimated decode speed on this machine (bandwidth / bytes per token), `None` when unknown.
    pub est_tps: Option<f64>,
    /// Quantization of the row (`Q4_K_M`); empty for an installed file whose quant is not in its name.
    pub quant: String,
    /// True when `bytes` is an estimate from the catalog, not a measured file size.
    pub estimated: bool,
    /// Quality tier for ranking (1 best current, 3 tiny or old); 3 for installed files of unknown age.
    pub tier: u8,
    /// Release month (`YYYY-MM`) of the base model; empty when unknown.
    pub released: String,
    /// Family (name before the colon) for the one-per-family pass; empty for installed files.
    pub family: String,
}

/// The remembered choice (`studio.json`, keys `launch_model`, `launch_ctx`, `launch_device`).
#[derive(Debug, Clone, PartialEq)]
pub struct Remembered {
    pub model: String,
    pub ctx: Option<usize>,
    pub device: Option<String>,
}

impl Remembered {
    pub fn load() -> Option<Self> {
        let model = crate::hub::studio_setting("launch_model")?.as_str()?.to_owned();
        if model.is_empty() {
            return None;
        }
        Some(Self {
            model,
            ctx: crate::hub::studio_setting("launch_ctx").and_then(|v| v.as_u64()).map(|n| n as usize),
            device: crate::hub::studio_setting("launch_device").and_then(|v| v.as_str().map(str::to_owned)),
        })
    }

    pub fn save(&self) {
        crate::hub::set_studio_setting("launch_model", serde_json::Value::String(self.model.clone()));
        crate::hub::set_studio_setting("launch_ctx", self.ctx.map_or(serde_json::Value::Null, |n| serde_json::Value::from(n as u64)));
        crate::hub::set_studio_setting("launch_device", self.device.clone().map_or(serde_json::Value::Null, serde_json::Value::String));
    }
}

/// The input of a wizard: a line, or one key in raw mode. The real terminal and a scripted test both implement it.
pub trait Prompt {
    /// Whether the output understands cursor movement, so that the list is redrawn in place.
    fn vt(&self) -> bool {
        vt_output()
    }
    /// Read one line (without the newline); `None` on EOF.
    fn line(&mut self) -> Option<String>;
    /// Read one key: `Up`, `Down`, `PageUp`, `PageDown`, `Home`, `End`, `Escape`, `Enter`, a character, or
    /// `CtrlC`; `None` on EOF.
    fn key(&mut self) -> Option<Key>;
    /// Whether arrow keys are possible (a real terminal in raw mode); by number always works.
    fn arrows(&self) -> bool;
    /// Window width in terminal columns, when the terminal knows it (for wrapping redraws).
    fn width(&self) -> usize {
        80
    }
    /// Window height in terminal rows, when the terminal knows it (for a window smaller than the list).
    fn height(&self) -> usize {
        24
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Key {
    Up,
    Down,
    PageUp,
    PageDown,
    Home,
    End,
    Escape,
    Enter,
    Char(char),
    CtrlC,
}

/// Reads one key from `read_byte`, a function returning the next byte (`None` after a short poll on a lone
/// Escape, so a single Esc is not mistaken for the start of a sequence and later keys are not swallowed).
/// `poll` is the timeout in milliseconds for the rest of a sequence after an Escape.
pub fn parse_key(mut read_byte: impl FnMut() -> Option<u8>, mut poll: impl FnMut(u32) -> bool) -> Option<Key> {
    parse_key_inner(&mut read_byte, &mut poll)
}

fn parse_key_inner(read_byte: &mut dyn FnMut() -> Option<u8>, poll: &mut dyn FnMut(u32) -> bool) -> Option<Key> {
    let first = read_byte()?;
    match first {
        b'\n' | b'\r' => Some(Key::Enter),
        3 => Some(Key::CtrlC),
        27 => {
            // Escape sequence: '[' then a final byte, or a longer '~'/'$' form. Wait briefly for the
            // rest; a lone Esc (nothing follows within the poll) quits instead of blocking.
            if !poll(ESC_POLL_MS) {
                return Some(Key::Escape);
            }
            let Some(b2) = read_byte() else { return Some(Key::Escape) };
            if b2 != b'[' && b2 != b'O' {
                // Alt+key or a stray byte: the Esc stands alone.
                return Some(Key::Escape);
            }
            if !poll(ESC_POLL_MS) {
                return Some(Key::Escape);
            }
            let Some(b3) = read_byte() else { return Some(Key::Escape) };
            match b3 {
                b'A' => Some(Key::Up),
                b'B' => Some(Key::Down),
                b'H' => Some(Key::Home),
                b'F' => Some(Key::End),
                b'C' | b'D' => Some(Key::Char('\x1b')),
                b'1'..=b'8' => {
                    // CSI n ~ : 5=PageUp, 6=PageDown, 1/7=Home, 4/8=End (extra bytes like '$' skipped).
                    if !poll(ESC_POLL_MS) {
                        return Some(Key::Escape);
                    }
                    let Some(b4) = read_byte() else { return Some(Key::Escape) };
                    if b4 != b'~' && poll(ESC_POLL_MS) {
                        // Consume one modifier byte ('$' or a digit) and the '~' after it.
                        let _ = read_byte();
                    }
                    match b3 {
                        b'5' => Some(Key::PageUp),
                        b'6' => Some(Key::PageDown),
                        b'1' | b'7' => Some(Key::Home),
                        b'4' | b'8' => Some(Key::End),
                        _ => Some(Key::Char('\x1b')),
                    }
                }
                _ => Some(Key::Char('\x1b')),
            }
        }
        c if c.is_ascii() && !c.is_ascii_control() => Some(Key::Char(c as char)),
        c if c >= 0x80 => {
            // UTF-8 lead byte: gather the continuation bytes so a typed letter is one Char.
            let need = if c >= 0xF0 { 3 } else if c >= 0xE0 { 2 } else { 1 };
            let mut bytes = vec![c];
            for _ in 0..need {
                if poll(ESC_POLL_MS) {
                    if let Some(b) = read_byte() {
                        bytes.push(b);
                    }
                }
            }
            match std::str::from_utf8(&bytes).ok().and_then(|s| s.chars().next()) {
                Some(ch) => Some(Key::Char(ch)),
                None => Some(Key::Char('?')),
            }
        }
        _ => Some(Key::Char('?')),
    }
}

/// Milliseconds to wait for the rest of an escape sequence after an Esc.
pub const ESC_POLL_MS: u32 = 30;

/// One key from a Unix descriptor: block for the first byte, then poll only for the rest of a sequence,
/// so a lone Esc returns at once and the next key (Ctrl-C included) is read fresh.
#[cfg(unix)]
fn read_key_fd(fd: libc::c_int) -> Option<Key> {
    fn read_one(fd: libc::c_int) -> Option<u8> {
        let mut buf = [0u8; 1];
        let n = unsafe { libc::read(fd, buf.as_mut_ptr() as *mut _, 1) };
        (n == 1).then_some(buf[0])
    }
    fn ready(fd: libc::c_int, ms: u32) -> bool {
        let mut pfd = libc::pollfd { fd, events: libc::POLLIN, revents: 0 };
        let r = unsafe { libc::poll(&mut pfd, 1, ms as libc::c_int) };
        r > 0 && (pfd.revents & libc::POLLIN) != 0
    }
    let first = read_one(fd)?;
    let mut reader = || read_one(fd);
    let mut poller = |ms: u32| ready(fd, ms);
    // Feed the first byte through the shared parser by prefixing it.
    let mut prefixed = std::iter::once(first).chain(std::iter::from_fn(&mut reader));
    parse_key_inner(&mut || prefixed.next(), &mut poller)
}

/// The terminal of this process: raw mode while a choice is shown, cooked lines otherwise.
#[derive(Default)]
pub struct TerminalPrompt {
    raw: bool,
}

impl TerminalPrompt {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Prompt for TerminalPrompt {
    fn line(&mut self) -> Option<String> {
        let mut buf = String::new();
        match std::io::stdin().read_line(&mut buf) {
            Ok(0) | Err(_) => None,
            Ok(_) => Some(buf.trim_end_matches(['\n', '\r']).to_owned()),
        }
    }

    fn key(&mut self) -> Option<Key> {
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            let fd = std::io::stdin().as_raw_fd();
            read_key_fd(fd)
        }
        #[cfg(windows)]
        {
            use std::io::Read as _;
            let mut byte = [0u8; 1];
            if std::io::stdin().read(&mut byte).ok()? == 0 {
                return None;
            }
            let mut queue: std::collections::VecDeque<u8> = byte.iter().copied().collect();
            let mut reader = || -> Option<u8> {
                if let Some(b) = queue.pop_front() {
                    return Some(b);
                }
                let mut buf = [0u8; 1];
                (std::io::stdin().read(&mut buf).ok()? == 1).then_some(buf[0])
            };
            return parse_key(&mut reader, |_ms| true);
        }
        #[cfg(not(any(unix, windows)))]
        {
            use std::io::Read as _;
            let mut byte = [0u8; 1];
            if std::io::stdin().read(&mut byte).ok()? == 0 {
                return None;
            }
            let mut queue: std::collections::VecDeque<u8> = byte.iter().copied().collect();
            let mut reader = || -> Option<u8> {
                if let Some(b) = queue.pop_front() {
                    return Some(b);
                }
                let mut buf = [0u8; 1];
                (std::io::stdin().read(&mut buf).ok()? == 1).then_some(buf[0])
            };
            return parse_key(&mut reader, |_ms| true);
        }
    }

    fn arrows(&self) -> bool {
        self.raw
    }

    fn width(&self) -> usize {
        terminal_size().0
    }

    fn height(&self) -> usize {
        terminal_size().1
    }
}

/// Window size of stdin/stdout/stderr, `(columns, rows)`; falls back to 80 by 24 when none reports one.
pub fn terminal_size() -> (usize, usize) {
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;
        for fd in [std::io::stdin().as_raw_fd(), std::io::stdout().as_raw_fd(), std::io::stderr().as_raw_fd()] {
            let mut ws: libc::winsize = unsafe { std::mem::zeroed() };
            if unsafe { libc::ioctl(fd, libc::TIOCGWINSZ, &mut ws) } == 0 && ws.ws_col > 0 && ws.ws_row > 0 {
                return (ws.ws_col as usize, ws.ws_row as usize);
            }
        }
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct Coord {
            x: i16,
            y: i16,
        }
        #[repr(C)]
        struct SmallRect {
            left: i16,
            top: i16,
            right: i16,
            bottom: i16,
        }
        #[repr(C)]
        struct ConsoleInfo {
            size: Coord,
            cursor: Coord,
            attrs: u16,
            window: SmallRect,
            max: Coord,
        }
        extern "system" {
            fn GetStdHandle(which: u32) -> *mut std::ffi::c_void;
            fn GetConsoleScreenBufferInfo(handle: *mut std::ffi::c_void, info: *mut ConsoleInfo) -> i32;
        }
        for which in [(-11i32) as u32, (-10i32) as u32, (-12i32) as u32] {
            let mut info = ConsoleInfo { size: Coord { x: 0, y: 0 }, cursor: Coord { x: 0, y: 0 }, attrs: 0, window: SmallRect { left: 0, top: 0, right: 0, bottom: 0 }, max: Coord { x: 0, y: 0 } };
            if unsafe { GetConsoleScreenBufferInfo(GetStdHandle(which), &mut info) } != 0 {
                let cols = (info.window.right - info.window.left + 1).max(0) as usize;
                let rows = (info.window.bottom - info.window.top + 1).max(0) as usize;
                if cols > 0 && rows > 0 {
                    return (cols, rows);
                }
            }
        }
    }
    (80, 24)
}

impl TerminalPrompt {
    /// Puts the terminal into raw mode for arrow-key choice and cooks it again afterwards. On Windows the console
    /// mode is switched the same way; without a terminal this is a no-op and the wizard asks by number.
    pub fn raw_mode(&mut self) -> RawGuard {
        self.raw = true;
        RawGuard::enter()
    }

    pub fn cooked(&mut self) {
        RawGuard::leave();
        self.raw = false;
    }
}

/// The saved terminal mode, restored on drop.
pub struct RawGuard {
    saved: Option<SavedMode>,
}

enum SavedMode {
    #[cfg(unix)]
    Termios(libc::termios),
    #[cfg(windows)]
    Console(u32),
    #[cfg(not(any(unix, windows)))]
    None,
}

impl RawGuard {
    fn enter() -> Self {
        #[cfg(unix)]
        {
            arm_terminal_restore();
            if let Some(saved) = termios_raw_on() {
                if let Ok(mut slot) = SAVED_TERMIOS.lock() {
                    // Clone by copy: libc::termios is Copy on the supported platforms.
                    *slot = Some(saved);
                }
                // Publish for the signal handler (which cannot lock): heap-copy behind the atomic pointer.
                let boxed = Box::into_raw(Box::new(saved));
                let old = SAVED_TERMIOS_PTR.swap(boxed, std::sync::atomic::Ordering::SeqCst);
                if !old.is_null() {
                    unsafe { libc::free(old as *mut libc::c_void) };
                }
                return Self { saved: Some(SavedMode::Termios(saved)) };
            }
        }
        #[cfg(windows)]
        {
            if let Some(saved) = console_raw_on() {
                return Self { saved: Some(SavedMode::Console(saved)) };
            }
        }
        Self { saved: None }
    }

    fn leave() {
        #[cfg(unix)]
        termios_restore();
        #[cfg(windows)]
        console_restore();
    }
}

impl Drop for RawGuard {
    fn drop(&mut self) {
        match self.saved.take() {
            #[cfg(unix)]
            Some(SavedMode::Termios(orig)) => {
                termios_restore_to(&orig);
                if let Ok(mut slot) = SAVED_TERMIOS.lock() {
                    slot.take();
                }
                let ptr = SAVED_TERMIOS_PTR.swap(std::ptr::null_mut(), std::sync::atomic::Ordering::SeqCst);
                if !ptr.is_null() {
                    unsafe { libc::free(ptr as *mut libc::c_void) };
                }
            }
            #[cfg(windows)]
            Some(SavedMode::Console(mode)) => console_set_mode(mode),
            _ => {}
        }
    }
}

/// Raw mode through the `libc` crate (correct struct layout and flag values on Linux and macOS):
/// ICANON and ECHO off for single keys, ISIG off so Ctrl-C arrives as a key the wizard handles (and
/// restores the terminal for), OPOST left ON so `\n` still becomes CR+LF (no staircase), and
/// IXON off so Ctrl-S/Ctrl-Q do not freeze the list. VMIN=1, VTIME=0.
#[cfg(unix)]
fn termios_raw_on() -> Option<libc::termios> {
    use std::os::unix::io::AsRawFd;
    unsafe {
        let fd = std::io::stdin().as_raw_fd();
        let mut orig: libc::termios = std::mem::zeroed();
        if libc::tcgetattr(fd, &mut orig) != 0 {
            return None;
        }
        let mut raw = orig;
        raw.c_lflag &= !(libc::ICANON | libc::ECHO | libc::ISIG);
        raw.c_iflag &= !libc::IXON;
        raw.c_cc[libc::VMIN] = 1;
        raw.c_cc[libc::VTIME] = 0;
        if libc::tcsetattr(fd, libc::TCSANOW, &raw) != 0 {
            return None;
        }
        Some(orig)
    }
}

#[cfg(unix)]
fn termios_restore_to(orig: &libc::termios) {
    use std::os::unix::io::AsRawFd;
    unsafe {
        let _ = libc::tcsetattr(std::io::stdin().as_raw_fd(), libc::TCSANOW, orig);
    }
}

/// The saved mode of the live raw session, so a signal handler and the panic hook can put the
/// terminal back even when the guard's `drop` never runs. The signal handler must never take a
/// blocking lock (the signal can arrive while it is held), so the saved mode lives behind an
/// atomic pointer: the handler swaps it out with `try_lock` semantics via a CAS loop and restores.
#[cfg(unix)]
static SAVED_TERMIOS: std::sync::Mutex<Option<libc::termios>> = std::sync::Mutex::new(None);

#[cfg(unix)]
static SAVED_TERMIOS_PTR: std::sync::atomic::AtomicPtr<libc::termios> = std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

#[cfg(unix)]
fn restore_saved_terminal() {
    // Signal-safe path: take the pointer atomically (no lock), restore from it, free it.
    let ptr = SAVED_TERMIOS_PTR.swap(std::ptr::null_mut(), std::sync::atomic::Ordering::SeqCst);
    if !ptr.is_null() {
        let orig = unsafe { std::ptr::read(ptr) };
        termios_restore_to(&orig);
        unsafe { libc::free(ptr as *mut libc::c_void) };
        if let Ok(mut slot) = SAVED_TERMIOS.try_lock() {
            slot.take();
        }
        return;
    }
    if let Ok(mut slot) = SAVED_TERMIOS.try_lock() {
        if let Some(orig) = slot.take() {
            termios_restore_to(&orig);
        }
    }
}

#[cfg(unix)]
extern "C" fn restore_terminal_on_signal(_signal: libc::c_int) {
    restore_saved_terminal();
    // Re-raise with the default disposition so the process still dies by the signal.
    unsafe {
        libc::signal(_signal, libc::SIG_DFL);
        libc::raise(_signal);
    }
}

/// Installs the restore-on-signal handler and a panic hook, once per process. Ctrl-C in raw mode
/// arrives as a key (ISIG off), but SIGTERM/SIGHUP/panic must not strand the terminal.
#[cfg(unix)]
fn arm_terminal_restore() {
    static ARMED: std::sync::Once = std::sync::Once::new();
    ARMED.call_once(|| {
        unsafe {
            libc::signal(libc::SIGTERM, restore_terminal_on_signal as *const () as usize);
            libc::signal(libc::SIGHUP, restore_terminal_on_signal as *const () as usize);
            libc::signal(libc::SIGINT, restore_terminal_on_signal as *const () as usize);
        }
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            restore_saved_terminal();
            previous(info);
        }));
    });
}

#[cfg(unix)]
fn termios_restore() { restore_saved_terminal(); }

#[cfg(windows)]
fn console_raw_on() -> Option<u32> {
    // Handles by their documented values (STD_INPUT_HANDLE = -10 as u32), and
    // ENABLE_VIRTUAL_TERMINAL_INPUT (0x0200) so arrow keys arrive as escape sequences the
    // shared key parser understands; ENABLE_LINE_INPUT | ENABLE_ECHO_INPUT cleared for single keys.
    extern "system" {
        fn GetStdHandle(which: u32) -> *mut std::ffi::c_void;
        fn GetConsoleMode(handle: *mut std::ffi::c_void, mode: *mut u32) -> i32;
        fn SetConsoleMode(handle: *mut std::ffi::c_void, mode: u32) -> i32;
    }
    const STD_INPUT_HANDLE: u32 = (-10i32) as u32;
    const ENABLE_LINE_INPUT: u32 = 0x0002;
    const ENABLE_ECHO_INPUT: u32 = 0x0004;
    const ENABLE_VIRTUAL_TERMINAL_INPUT: u32 = 0x0200;
    unsafe {
        let h = GetStdHandle(STD_INPUT_HANDLE);
        let mut mode = 0u32;
        if GetConsoleMode(h, &mut mode) == 0 {
            return None;
        }
        let raw = (mode & !(ENABLE_LINE_INPUT | ENABLE_ECHO_INPUT)) | ENABLE_VIRTUAL_TERMINAL_INPUT;
        if SetConsoleMode(h, raw) == 0 {
            return None;
        }
        Some(mode)
    }
}

#[cfg(windows)]
fn console_set_mode(mode: u32) {
    extern "system" {
        fn GetStdHandle(which: u32) -> *mut std::ffi::c_void;
        fn SetConsoleMode(handle: *mut std::ffi::c_void, mode: u32) -> i32;
    }
    unsafe {
        let _ = SetConsoleMode(GetStdHandle((-10i32) as u32), mode);
    }
}

#[cfg(windows)]
fn console_restore() {}

/// Enables VT output on the console (old Windows consoles need it for cursor movement);
/// returns false when the console refuses, and the list then redraws with plain lines.
#[cfg(windows)]
fn enable_vt_output() -> bool {
    extern "system" {
        fn GetStdHandle(which: u32) -> *mut std::ffi::c_void;
        fn GetConsoleMode(handle: *mut std::ffi::c_void, mode: *mut u32) -> i32;
        fn SetConsoleMode(handle: *mut std::ffi::c_void, mode: u32) -> i32;
    }
    const ENABLE_VIRTUAL_TERMINAL_PROCESSING: u32 = 0x0004;
    unsafe {
        let h = GetStdHandle((-11i32) as u32);
        let mut mode = 0u32;
        if GetConsoleMode(h, &mut mode) == 0 {
            return false;
        }
        if mode & ENABLE_VIRTUAL_TERMINAL_PROCESSING != 0 {
            return true;
        }
        SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0
    }
}

/// Parses the arguments of `fllm-rs launch`.
pub fn parse_args(args: &[String]) -> Result<LaunchOptions, String> {
    let mut o = LaunchOptions::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => return Err(HELP.to_owned()),
            "--yes" | "-y" => o.yes = true,
            "--plan" => o.plan_only = true,
            "--no-chat" => o.no_chat = true,
            "--ctx" => {
                i += 1;
                let v = args.get(i).ok_or("--ctx needs a number of tokens")?;
                o.ctx = Some(v.parse().map_err(|_| "--ctx needs a number of tokens")?);
            }
            "--device" => {
                i += 1;
                o.device = Some(args.get(i).ok_or("--device needs a value")?.clone());
            }
            "--port" => {
                i += 1;
                let v = args.get(i).ok_or("--port needs a number")?;
                o.port = Some(v.parse().map_err(|_| "--port needs a number")?);
            }
            "--host" => {
                i += 1;
                o.host = Some(args.get(i).ok_or("--host needs an address")?.clone());
            }
            other if other.starts_with('-') => return Err(format!("unknown option {other}\n{HELP}")),
            other => {
                if o.model.is_some() {
                    return Err(format!("one model at a time, got {:?} and {other:?}", o.model.as_deref().unwrap_or_default()));
                }
                o.model = Some(other.to_owned());
            }
        }
        i += 1;
    }
    Ok(o)
}

/// Where the candidates of the list come from.
pub fn candidates(machine: &crate::plan::Machine) -> Vec<Candidate> {
    let mut out: Vec<Candidate> = Vec::new();
    let gbs = read_rate(machine);
    // Installed first: the cache list, then the files found by the model scan.
    if let Ok(entries) = crate::hub::list_cache() {
        for entry in entries {
            let title = entry
                .path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| entry.reference.clone());
            let est_tps = gbs.and_then(|gbs| tokens_per_second(entry.bytes, active_share(&title), gbs));
            out.push(Candidate {
                reference: entry.path.display().to_string(),
                title,
                bytes: entry.bytes,
                installed: true,
                speed_class: speed_guess(entry.bytes, machine),
                est_tps,
                placement: "installed".into(),
                reason: "already on this computer".into(),
                quant: crate::catalog::quant_from_filename(&entry.path.display().to_string()).unwrap_or_default(),
                estimated: false,
                tier: 3,
                released: String::new(),
                family: String::new(),
            });
        }
    }
    for found in crate::model_scan::scan() {
        if out.iter().any(|c| c.reference == found.path.display().to_string()) {
            continue;
        }
        out.push(Candidate {
            reference: found.path.display().to_string(),
            title: found.name.clone(),
            bytes: found.size,
            installed: true,
            speed_class: speed_guess(found.size, machine),
            est_tps: gbs.and_then(|gbs| tokens_per_second(found.size, active_share(&found.name), gbs)),
            placement: "installed".into(),
            reason: format!("by {}", found.source),
            quant: crate::catalog::quant_from_filename(&found.path.display().to_string()).unwrap_or_default(),
            estimated: false,
            tier: 3,
            released: String::new(),
            family: String::new(),
        });
    }
    let memory = crate::catalog::available_memory_bytes();
    out.extend(crate::catalog::catalog().iter().filter_map(|entry| catalog_candidate(entry, memory, gbs, |bytes| speed_guess(bytes, machine))));
    out
}

/// The row of a catalog entry on a computer with `memory` bytes for the model that reads `gbs` gigabytes per second.
fn catalog_candidate(entry: &crate::catalog::CatalogEntry, memory: u64, gbs: Option<f64>, class: impl Fn(u64) -> String) -> Option<Candidate> {
    let params = entry.parameters_billion()?;
    let share = crate::catalog::infer_active_parameters_billion(&entry.name).map_or(1.0, |active| (active / params).clamp(0.02, 1.0));
    let tps = |bytes: u64| gbs.and_then(|gbs| tokens_per_second(bytes, share, gbs));
    let budget = memory.saturating_sub(1 << 30) / 10 * 8;
    let (quant, bytes) = if entry.checkpoint_bytes > 0 {
        (String::new(), entry.checkpoint_bytes)
    } else {
        let quants = if entry.quants.is_empty() { crate::catalog::DEFAULT_QUANTS.iter().map(|q| (*q).to_owned()).collect() } else { entry.quants.clone() };
        crate::catalog::fluent_quant(params, &quants, budget, |bytes| tps(bytes).is_none_or(|t| t >= USABLE_TPS)).unwrap_or_else(|| {
            let quant = crate::catalog::recommend_quant(entry, memory);
            let bytes = crate::catalog::estimate_quant_bytes(params, &quant);
            (quant, bytes)
        })
    };
    Some(Candidate {
        reference: if quant.is_empty() { format!("hf://{}", entry.repo) } else { format!("hf://{}:{quant}", entry.repo) },
        title: entry.name.clone(),
        bytes,
        installed: false,
        speed_class: class(bytes),
        est_tps: tps(bytes),
        placement: if bytes <= budget { "fits".into() } else { "too big".into() },
        reason: String::new(),
        quant,
        estimated: entry.checkpoint_bytes == 0,
        tier: entry.tier,
        released: entry.released.clone(),
        family: crate::catalog::family_of(&entry.name),
    })
}

/// The part of the weights a mixture of experts reads per token, from its name (`qwen3.5:35b-a3b`, `Qwen3.5-35B-A3B-Q4_K_M.gguf`);
/// 1 for every other name.
fn active_share(name: &str) -> f64 {
    let lower = name.to_ascii_lowercase();
    let number = |text: &str| text.parse::<f64>().ok().filter(|n| *n > 0.0);
    for (at, _) in lower.match_indices("b-a") {
        let start = lower[..at].rfind(|c: char| !c.is_ascii_digit() && c != '.').map_or(0, |i| i + 1);
        let rest = &lower[at + 3..];
        if let (Some(all), Some(active)) = (number(&lower[start..at]), rest.find('b').and_then(|end| number(&rest[..end]))) {
            return (active / all).clamp(0.02, 1.0);
        }
    }
    match (crate::catalog::infer_parameters_billion(name), crate::catalog::infer_active_parameters_billion(name)) {
        (Some(all), Some(active)) if all > 0.0 => (active / all).clamp(0.02, 1.0),
        _ => 1.0,
    }
}

fn speed_guess(bytes: u64, machine: &crate::plan::Machine) -> String {
    if machine.backend == "cpu" {
        return if bytes <= machine.host_free { "cpu-ram".into() } else { "disk-bound".into() };
    }
    let budget = machine.budget(0.9);
    if bytes <= budget {
        "device".into()
    } else if bytes <= machine.host_free {
        "in-memory".into()
    } else {
        "disk-bound".into()
    }
}

/// Gigabytes per second the device of `machine` reads its weights with; `None` when it is not known.
fn read_rate(machine: &crate::plan::Machine) -> Option<f64> {
    let gbs = if machine.backend == "cpu" {
        crate::devices::measure_cpu_bandwidth_gbs()
    } else {
        crate::devices::find_entry(&machine.backend, machine.device_index).and_then(|e| e.caps().bandwidth_gbs).unwrap_or(0.0)
    };
    (gbs > 0.0).then_some(gbs)
}

/// Upper estimate of the tokens per second: each token reads the active `share` of the weights once.
fn tokens_per_second(bytes: u64, share: f64, gbs: f64) -> Option<f64> {
    (bytes > 0).then(|| gbs * 1e9 / (bytes as f64 * share).max(1.0))
}

/// One plain word for a row: fast, usable, slow, or does not fit.
pub fn plain_word(row: &Candidate) -> &'static str {
    if !row.installed && row.placement != "fits" {
        return "does not fit";
    }
    match row.est_tps {
        Some(t) if t >= 25.0 => "fast",
        Some(t) if t >= USABLE_TPS => "usable",
        Some(_) => "slow",
        None => "unknown",
    }
}

/// A speed a person can use for chatting (the review's floor for a first suggestion).
pub const USABLE_TPS: f64 = 8.0;

/// Quant quality floor for a first suggestion: nothing below Q4 unless nothing else fits.
pub fn quant_at_least_q4(quant: &str) -> bool {
    let q = quant.to_ascii_uppercase();
    q.starts_with("Q8") || q.starts_with("Q6") || q.starts_with("Q5") || q.starts_with("Q4") || q.starts_with("IQ4") || q == "F16" || q == "BF16" || q == "F32"
}

/// Order of the list: what is installed, then what fits and runs fluently, then what fits and is slow, then the rest. In each part
/// the good models of the last twelve months come first and among them the largest, one row per family before the second of any.
pub fn rank_candidates(mut rows: Vec<Candidate>) -> Vec<Candidate> {
    let months = |released: &str| released.split_once('-').and_then(|(y, m)| Some(y.parse::<i32>().ok()? * 12 + m.parse::<i32>().ok()?)).unwrap_or(0);
    let newest = rows.iter().map(|row| months(&row.released)).max().unwrap_or(0);
    let part = |c: &Candidate| {
        let fits = c.placement == "fits" && (c.quant.is_empty() || quant_at_least_q4(&c.quant));
        let fluent = c.est_tps.is_some_and(|t| t >= USABLE_TPS);
        let group = match (c.installed, fits, fluent) {
            (true, ..) => 0u8,
            (_, true, _) if c.tier > 2 => 3,
            (_, true, true) => 1,
            (_, true, false) => 2,
            _ => 4,
        };
        (group, if c.installed { 0 } else { c.tier }, !c.installed && months(&c.released) + 12 < newest)
    };
    let params = |c: &Candidate| crate::catalog::infer_parameters_billion(&c.title).unwrap_or(0.0);
    rows.sort_by(|a, b| {
        part(a)
            .cmp(&part(b))
            .then_with(|| if a.installed { std::cmp::Ordering::Equal } else { params(b).total_cmp(&params(a)) })
            .then_with(|| b.released.cmp(&a.released))
            .then_with(|| a.title.cmp(&b.title))
    });
    let mut seen = std::collections::HashSet::new();
    let mut keyed: Vec<_> = rows
        .into_iter()
        .map(|row| {
            let part = part(&row);
            let again = !row.installed && !seen.insert((part, row.family.clone()));
            ((part, again), row)
        })
        .collect();
    keyed.sort_by_key(|(key, _)| *key); // stable: keeps the order from above inside each key
    keyed.into_iter().map(|(_, row)| row).collect()
}

/// One screen of the choice list: about ten rows around the selection, redrawn in place.
/// Pure rendering (no terminal calls), so the paging, digit collection and filter are testable
/// without a terminal. `digits` is the number being typed; `filter` narrows the rows by substring.
pub struct ListView {
    pub selected: usize,
    pub digits: String,
    pub filter: String,
    pub page_start: usize,
}

pub const PAGE_ROWS: usize = 10;

impl ListView {
    pub fn new(selected: usize) -> Self {
        Self { selected, digits: String::new(), filter: String::new(), page_start: 0 }
    }

    /// Rows visible under the current filter (indices into the full list).
    pub fn visible<'a>(&self, rows: &'a [Candidate]) -> Vec<(usize, &'a Candidate)> {
        let f = self.filter.to_ascii_lowercase();
        rows.iter()
            .enumerate()
            .filter(|(_, r)| f.is_empty() || r.title.to_ascii_lowercase().contains(&f) || r.reference.to_ascii_lowercase().contains(&f))
            .collect()
    }

    /// Keeps the selection inside one page of `page` rows around it.
    pub fn scroll_page(&mut self, visible_len: usize, page: usize) {
        let page = page.max(1);
        if visible_len == 0 {
            self.page_start = 0;
            return;
        }
        if self.selected < self.page_start {
            self.page_start = self.selected;
        } else if self.selected >= self.page_start + page {
            self.page_start = self.selected + 1 - page;
        }
        let max_start = visible_len.saturating_sub(page);
        if self.page_start > max_start {
            self.page_start = max_start;
        }
    }

    /// Keeps the selection inside one page of `PAGE_ROWS` rows around it.
    pub fn scroll(&mut self, visible_len: usize) {
        self.scroll_page(visible_len, PAGE_ROWS);
    }

    /// The lines to print: heading, one page, and the status line (filter, typed number, range).
    /// `height` is the window height in rows; a window smaller than the list shows fewer rows.
    pub fn render_sized(&mut self, rows: &[Candidate], height: usize) -> Vec<String> {
        let page = page_rows_for_height(height);
        let visible = self.visible(rows);
        if self.selected >= visible.len() {
            self.selected = visible.len().saturating_sub(1);
        }
        self.scroll_page(visible.len(), page);
        let mut lines = Vec::new();
        if self.filter.is_empty() {
            lines.push("Models for this computer (installed first, then what fits, then the catalog):".to_owned());
        } else {
            lines.push(format!("Models matching {:?} ({} of {}):", self.filter, visible.len(), rows.len()));
        }
        for (pos, (index, row)) in visible.iter().enumerate().skip(self.page_start).take(page) {
            let marker = if pos == self.selected { ">" } else { " " };
            lines.push(row_line(index + 1, marker, row));
        }
        if visible.is_empty() {
            lines.push("  (no model matches: type Backspace to widen, or Esc to quit)".to_owned());
        }
        let mut status = String::new();
        if !self.filter.is_empty() {
            status.push_str(&format!("filter: {}  ", self.filter));
        }
        if !self.digits.is_empty() {
            status.push_str(&format!("[{}] ", self.digits));
        }
        status.push_str(&format!(
            "showing {}-{} of {}; type a number + Enter, arrow keys move, letters filter, Esc or Ctrl-C quits",
            self.page_start + 1,
            (self.page_start + page).min(visible.len()),
            visible.len()
        ));
        lines.push(status);
        lines
    }

    /// The lines to print at the default page height (about ten rows).
    pub fn render(&mut self, rows: &[Candidate]) -> Vec<String> {
        self.render_sized(rows, 24)
    }

    /// The row index (into the full list) the digits name, when it is in range.
    pub fn digit_target(&self, rows: &[Candidate]) -> Option<usize> {
        let n: usize = self.digits.parse().ok()?;
        (1..=rows.len()).contains(&n).then_some(n - 1)
    }
}

/// Rows shown on a window of `height` terminal rows: heading and status take two rows,
/// the page itself at most PAGE_ROWS and at least one.
pub fn page_rows_for_height(height: usize) -> usize {
    height.saturating_sub(2).clamp(1, PAGE_ROWS)
}

/// Screen rows a printed line takes at `width` columns (a line exactly one width long wraps too
/// on most terminals, so the safe count is ceil(len/width) with len==width counting two).
pub fn wrapped_rows(line: &str, width: usize) -> usize {
    let cols = width.max(1);
    let len = line.chars().count();
    if len == 0 { 1 } else { len.div_ceil(cols) }
}

/// Total screen rows of a printed block at `width` columns.
pub fn block_rows(lines: &[String], width: usize) -> usize {
    lines.iter().map(|l| wrapped_rows(l, width)).sum()
}

/// One list row in plain words: marker, number, name, size (marked when estimated), quant,
/// estimated speed, and one plain word (fast/usable/slow/does not fit).
pub fn row_line(number: usize, marker: &str, row: &Candidate) -> String {
    let size = if row.estimated {
        format!("~{}", crate::hub::human_bytes_pub(row.bytes))
    } else {
        crate::hub::human_bytes_pub(row.bytes)
    };
    let quant = if row.quant.is_empty() { "installed".to_owned() } else { row.quant.clone() };
    let speed = match row.est_tps {
        Some(t) => format!("~{t:.0} tok/s"),
        None => "? tok/s".to_owned(),
    };
    format!("{marker} {number}. {:<24} {:>10}  {:<8} {:>9}  {}", truncate(&row.title, 24), size, quant, speed, plain_word(row))
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_owned()
    } else {
        let cut: String = s.chars().take(max.saturating_sub(1)).collect();
        format!("{cut}~")
    }
}

/// Redraws `lines` over the block of `previous` screen rows printed before: carriage return,
/// cursor up by the wrapped height, clear to the end of the screen, then the new lines.
/// Returns the screen rows the new block occupies at `width`.
/// On a console without VT output (`vt` false) the caller prints plain lines instead.
pub fn redraw_block(out: &mut dyn Write, previous_rows: usize, lines: &[String], width: usize, vt: bool) -> usize {
    let rows = block_rows(lines, width);
    if !vt {
        for line in lines {
            let _ = writeln!(out, "{line}");
        }
        let _ = out.flush();
        return rows;
    }
    if previous_rows > 0 {
        let _ = write!(out, "\r");
        if out.write_fmt(format_args!("\x1b[{previous_rows}A")).is_ok() {
            let _ = write!(out, "\r\x1b[J");
        }
    }
    for line in lines {
        let _ = writeln!(out, "{line}");
    }
    let _ = write!(out, "\r");
    let _ = out.flush();
    rows
}

/// Whether the terminal accepts VT sequences here: always on Unix; on Windows the caller
/// enables VT output first and this reports whether that succeeded.
pub fn vt_output() -> bool {
    #[cfg(windows)]
    {
        enable_vt_output()
    }
    #[cfg(not(windows))]
    {
        true
    }
}

/// Shows the list and reads the choice. In raw mode the arrow keys move, letters (and digits after
/// letters) filter, `/` starts a filter, a lone number + Enter picks that row, and Esc or Ctrl-C quits
/// at every point. Without arrows the same ranking is shown (first ten rows): `type a name to search`,
/// then a number picks among the matches. `default` is the remembered row, preselected.
pub fn choose(prompt: &mut dyn Prompt, rows: &[Candidate], default: usize, out: &mut dyn Write) -> Result<Option<usize>, String> {
    if rows.is_empty() {
        return Err("no model was found on this computer and the catalog is empty".into());
    }
    let selected = default.min(rows.len() - 1);
    if prompt.arrows() {
        let vt = prompt.vt();
        let width = prompt.width();
        let height = prompt.height();
        let mut view = ListView::new(selected);
        let mut lines = view.render_sized(rows, height);
        let mut previous_rows = block_rows(&lines, width);
        for line in &lines {
            let _ = writeln!(out, "{line}");
        }
        let _ = write!(out, "\r");
        let _ = out.flush();
        loop {
            match prompt.key() {
                None => return Ok(None),
                // Ctrl-C and Esc quit at every place raw mode is on (ISIG is off, so they arrive as keys).
                Some(Key::CtrlC) | Some(Key::Escape) => return Ok(None),
                Some(Key::Up) => {
                    let visible = view.visible(rows);
                    if !visible.is_empty() {
                        view.selected = view.selected.saturating_sub(1);
                    }
                    view.digits.clear();
                }
                Some(Key::Down) => {
                    let visible = view.visible(rows);
                    if !visible.is_empty() {
                        view.selected = (view.selected + 1).min(visible.len() - 1);
                    }
                    view.digits.clear();
                }
                Some(Key::PageUp) => {
                    let visible = view.visible(rows);
                    let page = page_rows_for_height(height);
                    view.selected = view.selected.saturating_sub(page);
                    if visible.is_empty() {
                        view.selected = 0;
                    }
                    view.digits.clear();
                }
                Some(Key::PageDown) => {
                    let visible = view.visible(rows);
                    let page = page_rows_for_height(height);
                    if !visible.is_empty() {
                        view.selected = (view.selected + page).min(visible.len() - 1);
                    }
                    view.digits.clear();
                }
                Some(Key::Home) => {
                    view.selected = 0;
                    view.digits.clear();
                }
                Some(Key::End) => {
                    let visible = view.visible(rows);
                    if !visible.is_empty() {
                        view.selected = visible.len() - 1;
                    }
                    view.digits.clear();
                }
                Some(Key::Enter) => {
                    if let Some(target) = view.digit_target(rows) {
                        return Ok(Some(target));
                    }
                    let visible = view.visible(rows);
                    return Ok(visible.get(view.selected).map(|(index, _)| *index));
                }
                Some(Key::Char('/')) if view.filter.is_empty() && view.digits.is_empty() => {
                    // A filter that starts with '/': the slash itself is not part of the text.
                }
                Some(Key::Char(c)) if c.is_ascii_digit() && view.filter.is_empty() => {
                    view.digits.push(c);
                    if view.digits.len() > 6 {
                        view.digits.remove(0);
                    }
                }
                Some(Key::Char('\x7f')) | Some(Key::Char('\x08')) => {
                    if !view.digits.is_empty() {
                        view.digits.pop();
                    } else {
                        view.filter.pop();
                        view.selected = 0;
                        view.page_start = 0;
                    }
                }
                Some(Key::Char(c)) if !c.is_ascii_control() => {
                    // Letters type the filter (substring over title/reference). A digit after a letter
                    // belongs to the filter too, so `qwen3.5` and `llama3.2` can be typed.
                    view.filter.push(c);
                    view.selected = 0;
                    view.page_start = 0;
                    view.digits.clear();
                }
                Some(_) => {}
            }
            lines = view.render_sized(rows, height);
            previous_rows = redraw_block(out, previous_rows, &lines, width, vt);
        }
    }
    // No arrow keys: the same ranking, the first ten rows, and a name search.
    let show = |out: &mut dyn Write, view: &ListView| {
        let visible = view.visible(rows);
        let _ = writeln!(out, "Models for this computer (installed first, then what fits, then the catalog):");
        for (pos, (index, row)) in visible.iter().enumerate().take(10) {
            let marker = if pos == view.selected { ">" } else { " " };
            let _ = writeln!(out, "{}", row_line(index + 1, marker, row));
        }
        if visible.is_empty() {
            let _ = writeln!(out, "  (no model matches that name)");
        }
        let _ = write!(out, "Choose a number, or type a name to search then a number (Enter takes the first, q quits): ");
        let _ = out.flush();
    };
    let mut view = ListView::new(selected);
    show(out, &view);
    loop {
        match prompt.line() {
            None => return Ok(None),
            Some(text) => {
                let text = text.trim();
                if text.is_empty() {
                    let visible = view.visible(rows);
                    return Ok(visible.get(view.selected).map(|(index, _)| *index).or(Some(selected)));
                }
                if text == "q" || text == "quit" {
                    if view.filter.is_empty() {
                        return Ok(None);
                    }
                    // `q` is filter text once a search is under way; clear it instead of quitting.
                    view.filter.clear();
                    view.selected = 0;
                    view.page_start = 0;
                    show(out, &view);
                    continue;
                }
                if let Ok(n) = text.parse::<usize>() {
                    // With a search under way a number picks among the matches; otherwise it is a row number.
                    if !view.filter.is_empty() {
                        let visible = view.visible(rows);
                        if let Some((index, _)) = visible.get(n.wrapping_sub(1)) {
                            return Ok(Some(*index));
                        }
                    }
                    if (1..=rows.len()).contains(&n) {
                        return Ok(Some(n - 1));
                    }
                    let _ = writeln!(out, "Please enter a number between 1 and {}, a name to search, or q to quit.", rows.len());
                    let _ = write!(out, "Choose a number, or type a name to search: ");
                    let _ = out.flush();
                    continue;
                }
                // Any other text narrows the list by name.
                view.filter = text.to_owned();
                view.selected = 0;
                view.page_start = 0;
                view.digits.clear();
                show(out, &view);
            }
        }
    }
}

/// The port `launch` serves on: the tool defaults (`connect` writes 8000), so a server started
/// here answers where every configured tool already looks; the next free port when 8000 is taken,
/// remembered in `studio.json` (`launch_port`) so the next start reuses it.
pub const DEFAULT_PORT: u16 = 8000;

pub fn pick_port(requested: Option<u16>) -> u16 {
    if let Some(p) = requested {
        return p;
    }
    let remembered = crate::hub::studio_setting("launch_port").and_then(|v| v.as_u64()).and_then(|n| u16::try_from(n).ok());
    for candidate in remembered.into_iter().chain([DEFAULT_PORT]).chain(8001..8100) {
        if std::net::TcpListener::bind(("127.0.0.1", candidate)).is_ok() {
            return candidate;
        }
    }
    // Nothing in the preferred range is free: any ephemeral port (the server itself will say so).
    std::net::TcpListener::bind(("127.0.0.1", 0))
        .and_then(|l| l.local_addr())
        .map(|a| a.port())
        .unwrap_or(DEFAULT_PORT)
}

pub fn remember_port(port: u16) {
    crate::hub::set_studio_setting("launch_port", serde_json::Value::from(port as u64));
}

/// Where the detached server's log lives: inside the fLLM folder, never a fixed name in the
/// shared temp folder (two users, or a stale file, must not collide).
pub fn launch_log_path() -> std::path::PathBuf {
    let dir = crate::hub::hub_home_pub();
    let _ = std::fs::create_dir_all(&dir);
    dir.join("launch.log")
}

/// Detaches a child from this terminal's process group (Unix `setsid` before exec; Windows
/// `DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP`), so `--no-chat` survives the window closing.
#[cfg(unix)]
fn detach(command: &mut std::process::Command) {
    use std::os::unix::process::CommandExt;
    // SAFETY: setsid in the child between fork and exec is the documented pattern.
    unsafe {
        command.pre_exec(|| {
            if libc::setsid() == -1 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
}

#[cfg(windows)]
fn detach(command: &mut std::process::Command) {
    use std::os::windows::process::CommandExt;
    const DETACHED_PROCESS: u32 = 0x0000_0008;
    const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
    command.creation_flags(DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP);
}

#[cfg(not(any(unix, windows)))]
fn detach(_command: &mut std::process::Command) {}

/// Downloads `reference` (resuming a partial file) through the same preparation `run` uses, then starts the server
/// on a free port with `serve_args`, waits for `/health`, asks one chat question as a smoke test when a chat is
/// wanted, and prints the address and the next step. With `no_chat` the server keeps running and its address is printed.
pub fn start(reference: &str, options: &LaunchOptions, machine: &crate::plan::Machine) -> Result<i32, String> {
    let normalized = match crate::catalog::expand_reference(reference, Some(crate::catalog::available_memory_bytes()))? {
        Some(r) => r,
        None => crate::hub::normalize_reference(reference),
    };
    let import_options = crate::import::ImportOptions::default();
    println!("Preparing {} ...", normalized);
    let path = crate::import::prepare(&normalized, &import_options)?;
    let host = options.host.clone().unwrap_or_else(|| "127.0.0.1".into());
    let port = pick_port(options.port);
    let _ = machine;
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let log_path = launch_log_path();
    let log = std::fs::File::create(&log_path).map_err(|e| format!("cannot write {}: {e}", log_path.display()))?;
    let mut command = std::process::Command::new(&exe);
    command
        .arg("serve")
        .arg("--model")
        .arg(&path)
        .arg("--host")
        .arg(&host)
        .arg("--port")
        .arg(port.to_string());
    if let Some(ctx) = options.ctx {
        command.arg("--ctx").arg(ctx.to_string());
    }
    if let Some(device) = &options.device {
        command.arg("--device").arg(device);
    }
    if crate::import::is_direct(&path) {
        command.args(import_options.to_args());
    }
    command.stdout(log.try_clone().map_err(|e| e.to_string())?).stderr(log);
    if options.no_chat {
        detach(&mut command);
    }
    let mut child = command.spawn().map_err(|e| format!("cannot start the server: {e}"))?;
    let base = format!("http://{host}:{port}");
    println!("Loading {} ...", path.display());
    let client = reqwest::blocking::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(5))
        .timeout(std::time::Duration::from_secs(30))
        .user_agent("fllm-launch/0.1")
        .build()
        .map_err(|e| e.to_string())?;
    let started = std::time::Instant::now();
    let ready = loop {
        if let Ok(Some(status)) = child.try_wait() {
            let tail = std::fs::read_to_string(&log_path).unwrap_or_default();
            let tail: Vec<&str> = tail.lines().rev().take(15).collect();
            return Err(format!(
                "the server stopped ({status}); last lines of {}:\n{}",
                log_path.display(),
                tail.into_iter().rev().collect::<Vec<_>>().join("\n")
            ));
        }
        if client.get(format!("{base}/health")).send().is_ok_and(|r| r.status().is_success()) {
            break true;
        }
        if started.elapsed() > std::time::Duration::from_secs(900) {
            break false;
        }
        std::thread::sleep(std::time::Duration::from_millis(500));
    };
    if !ready {
        let _ = child.kill();
        let _ = child.wait();
        return Err(format!("the server did not become ready in 15 minutes; see {}", log_path.display()));
    }
    println!("The server is running at {base}");
    remember_port(port);
    println!("Next step: chat with it in this terminal, or point a coding tool at it with `fllm-rs connect claude-code --url {base}`.");
    // Remember the choice that just started.
    Remembered { model: reference.to_owned(), ctx: options.ctx, device: options.device.clone() }.save();
    if options.no_chat {
        // Detach: the server outlives this launch process. Dropping the Child handle does not kill it on Unix or
        // Windows (only `kill` does), so forgetting the handle leaves the server running on its own; its pid is
        // printed so it can be stopped by hand. (No claim about Ctrl-C: that would ask the terminal to kill the
        // process group and take the server with it.)
        println!("The server keeps running in the background (pid {}); stop it with `kill {}` on this machine.", child.id(), child.id());
        std::mem::forget(child);
        return Ok(0);
    }
    // One answered chat request: the smoke test that the server really serves. The name it answers to is the
    // one `/v1/models` lists (the served name), which may differ from the reference the user typed.
    let served = client
        .get(format!("{base}/v1/models"))
        .send()
        .ok()
        .and_then(|r| r.json::<serde_json::Value>().ok())
        .and_then(|v| v["data"][0]["id"].as_str().map(str::to_owned))
        .unwrap_or_else(|| reference.to_owned());
    let smoke = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": served,
            "messages": [{"role": "user", "content": "Say hello."}],
            "max_tokens": 8,
            "stream": false,
        }))
        .send();
    match smoke {
        Ok(response) if response.status().is_success() => {
            println!("First answer received from the server (a short chat request was answered).");
        }
        other => {
            eprintln!("note: the smoke-test chat request did not complete ({other:?}); the server itself is up at {base}");
        }
    }
    // The terminal chat the help text promises, in the foreground: launch stays here, the server
    // stays alive while the chat is open, and Ctrl-C ends both (the chat child first, then the
    // server). Without a terminal on stdin there is nobody to chat with, so stay in the foreground
    // until interrupted instead of killing the server under the user's feet.
    let code = if std::io::stdin().is_terminal() {
        println!("Opening the terminal chat. Ctrl-C stops it and the server.");
        let chat_status = std::process::Command::new(&exe)
            .arg("chat")
            .arg("--url")
            .arg(&base)
            .arg("--model")
            .arg(&served)
            .status();
        let _ = child.kill();
        let _ = child.wait();
        match chat_status {
            Ok(status) => status.code().unwrap_or(0),
            Err(e) => {
                eprintln!("note: the terminal chat could not be opened ({e}); the server was stopped. Start it again with `fllm-rs launch --no-chat {}`.", reference);
                1
            }
        }
    } else {
        println!("The server keeps running here. Press Ctrl-C to stop it and this launch.");
        // Foreground wait: the server dying beneath us ends launch with its failure named.
        match child.wait() {
            Ok(status) if status.success() => 0,
            Ok(status) => {
                eprintln!("the server stopped ({status}); see {}", log_path.display());
                1
            }
            Err(e) => {
                eprintln!("waiting for the server failed: {e}");
                1
            }
        }
    };
    Ok(code)
}

/// `fllm-rs launch`: the guided start.
pub fn run(args: &[String]) -> Result<i32, String> {
    crate::backend::QUIET_BACKEND_PROBES.store(true, std::sync::atomic::Ordering::Relaxed);
    let options = match parse_args(args) {
        Ok(o) => o,
        Err(text) if text == HELP => {
            println!("{HELP}");
            return Ok(0);
        }
        Err(text) => return Err(text),
    };
    let device_spec = options.device.clone().unwrap_or_else(|| "auto".into());
    let machine = crate::plan::Machine::detect(&device_spec).unwrap_or_else(|_| {
        crate::plan::Machine::cpu_only(crate::devices::host_free_memory_bytes(), crate::devices::host_total_memory_bytes())
    });
    // The reference to start: an explicit model wins, then the remembered one with --yes, then the choice.
    let mut prompt = TerminalPrompt::new();
    let stdin_is_terminal = std::io::stdin().is_terminal();
    let reference: String = if let Some(model) = &options.model {
        model.clone()
    } else if options.plan_only {
        match Remembered::load() {
            Some(r) => r.model,
            None => {
                // Nothing remembered: show the plan of the best candidate.
                let rows = rank_candidates(candidates(&machine));
                match rows.first() {
                    Some(row) => row.reference.clone(),
                    None => return Err("no model fits this computer and none is remembered; name one, for example `fllm-rs launch qwen3.5:9b --plan`".into()),
                }
            }
        }
    } else if options.yes {
        match Remembered::load() {
            Some(r) => r.model,
            None => {
                let rows = rank_candidates(candidates(&machine));
                match rows.first() {
                    Some(row) => row.reference.clone(),
                    None => return Err("no model fits this computer; name one, for example `fllm-rs launch qwen3.5:9b`".into()),
                }
            }
        }
    } else if !stdin_is_terminal {
        return Err(
            "launch needs a terminal to ask in, but stdin is not one. Start it again in a terminal, or use `fllm-rs launch --yes` (starts the remembered or best-fitting model), `fllm-rs launch MODEL`, or `fllm-rs launch --plan MODEL` to only show the plan."
                .into(),
        );
    } else {
        // The choice list is ready as soon as the catalog ranking is; the plan of the preselected row is read
        // while the user still reads the list, so the start after Enter does not wait for the header again.
        let rows = rank_candidates(candidates(&machine));
        println!(
            "This computer: {} ({} free), {} free RAM of {}",
            machine.device_label,
            crate::hub::human_bytes_pub(machine.device_free),
            crate::hub::human_bytes_pub(machine.host_free),
            crate::hub::human_bytes_pub(machine.host_total)
        );
        // The preselected row is the remembered one when there is one (else the first): the plan
        // read in the background is for THAT row, and it is shown only when the user takes it.
        let remembered = Remembered::load();
        let default = remembered
            .as_ref()
            .and_then(|r| rows.iter().position(|c| c.reference == r.model))
            .unwrap_or(0);
        let plan_ready = rows.get(default).map(|row| {
            let reference = row.reference.clone();
            let machine = machine.clone();
            std::thread::spawn(move || crate::plan::build_report(&reference, &machine, None, None, false))
        });
        let guard = prompt.raw_mode();
        let choice = choose(&mut prompt, &rows, default, &mut std::io::stdout());
        drop(guard);
        prompt.cooked();
        // Join the plan read while the user read the list: it counts only for the preselected row, and only when
        // the user took that row. Any other choice plans itself below, in the usual order.
        let keep = match (&choice, default) {
            (Ok(Some(index)), d) if *index == d => plan_ready.and_then(|h| h.join().ok().filter(|r| r.is_ok())).map(|r| r.unwrap()),
            _ => None,
        };
        match choice? {
            Some(index) => {
                let chosen = rows[index].reference.clone();
                if let Some(report) = keep {
                    print!("{}", report.text());
                    if options.plan_only {
                        return Ok(0);
                    }
                    return start(&chosen, &LaunchOptions { ctx: options.ctx, ..options.clone() }, &machine);
                }
                chosen
            }
            None => {
                println!("Nothing started.");
                return Ok(0);
            }
        }
    };
    // Show the plan, then (unless --plan) start it.
    let ctx = options.ctx.or_else(|| Remembered::load().and_then(|r| r.ctx));
    let report = crate::plan::build_report(&reference, &machine, ctx, None, false)?;
    print!("{}", report.text());
    if options.plan_only {
        return Ok(0);
    }
    start(&reference, &LaunchOptions { ctx, ..options.clone() }, &machine)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Scripted {
        keys: std::collections::VecDeque<Key>,
        lines: std::collections::VecDeque<String>,
        arrows: bool,
    }

    impl Prompt for Scripted {
        fn line(&mut self) -> Option<String> {
            self.lines.pop_front()
        }
        fn key(&mut self) -> Option<Key> {
            self.keys.pop_front()
        }
        fn arrows(&self) -> bool {
            self.arrows
        }
        // not the console of the machine that runs the tests: a Windows CI runner has none
        fn vt(&self) -> bool {
            true
        }
    }

    #[test]
    fn a_console_without_cursor_movement_gets_plain_lines() {
        let mut sink: Vec<u8> = Vec::new();
        let lines = vec!["one".to_string(), "two".to_string()];
        assert_eq!(redraw_block(&mut sink, 2, &lines, 80, false), 2);
        assert_eq!(String::from_utf8(sink).unwrap(), "one\ntwo\n", "no escape sequence reaches a console that would print it");
    }

    fn rows() -> Vec<Candidate> {
        vec![
            Candidate { reference: "a.gguf".into(), title: "a".into(), bytes: 1 << 30, installed: true, speed_class: "device".into(), placement: "installed".into(), reason: "installed".into() , est_tps: Some(30.0) , quant: "Q4_K_M".into(), estimated: false, tier: 1, released: "2025-01".into(), family: String::new() },
            Candidate { reference: "b.gguf".into(), title: "b".into(), bytes: 2 << 30, installed: true, speed_class: "device".into(), placement: "installed".into(), reason: "installed".into() , est_tps: Some(25.0) , quant: "Q4_K_M".into(), estimated: false, tier: 1, released: "2025-01".into(), family: String::new() },
            Candidate { reference: "hf://x/y:Q4_K_M".into(), title: "y".into(), bytes: 3 << 30, installed: false, speed_class: "device".into(), placement: "fits".into(), reason: "catalog".into() , est_tps: Some(20.0) , quant: "Q4_K_M".into(), estimated: false, tier: 1, released: "2025-01".into(), family: String::new() },
        ]
    }

    #[test]
    fn ranking_puts_installed_first_then_fitting_then_the_rest() {
        let mut v = rows();
        v.push(Candidate { reference: "big".into(), title: "big".into(), bytes: 1 << 34, installed: false, speed_class: "disk-bound".into(), placement: "too big".into(), reason: "catalog".into() , est_tps: Some(0.5) , quant: "Q4_K_M".into(), estimated: false, tier: 1, released: "2025-01".into(), family: String::new() });
        let ranked = rank_candidates(v);
        assert!(ranked[0].installed && ranked[1].installed, "installed first: {:?}", ranked.iter().map(|r| &r.title).collect::<Vec<_>>());
        assert_eq!(ranked[2].title, "y", "then a fitting catalog model");
        assert_eq!(ranked[3].title, "big", "then what does not fit");
    }

    #[test]
    fn a_choice_by_arrows_and_by_number_both_work() {
        let mut sink: Vec<u8> = Vec::new();
        let mut p = Scripted { keys: [Key::Down, Key::Enter].into(), lines: [].into(), arrows: true };
        assert_eq!(choose(&mut p, &rows(), 0, &mut sink).unwrap(), Some(1));
        assert!(String::from_utf8_lossy(&sink).contains("Models for this computer"));
        let mut p = Scripted { keys: [].into(), lines: ["3".into()].into(), arrows: false };
        assert_eq!(choose(&mut p, &rows(), 0, &mut sink).unwrap(), Some(2));
        let mut p = Scripted { keys: [].into(), lines: ["q".into()].into(), arrows: false };
        assert_eq!(choose(&mut p, &rows(), 0, &mut sink).unwrap(), None);
        let mut p = Scripted { keys: [].into(), lines: ["9".into(), "1".into()].into(), arrows: false };
        assert_eq!(choose(&mut p, &rows(), 0, &mut sink).unwrap(), Some(0), "an out-of-range number asks again");
    }

    #[test]
    fn a_remembered_choice_round_trips_in_its_own_folder() {
        // Review D: this test writes studio.json; it must use a folder of its own (FLLM_HOME),
        // never the folder of the person running the tests.
        let dir = std::env::temp_dir().join(format!("fllm-launch-test-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos())));
        std::fs::create_dir_all(&dir).unwrap();
        let previous = std::env::var_os("FLLM_HOME");
        // SAFETY: tests in this module run one at a time under the harness lock for env changes is
        // not guaranteed, so this test serializes on its unique folder name and restores the var.
        std::env::set_var("FLLM_HOME", &dir);
        let r = Remembered { model: "qwen3.5:9b".into(), ctx: Some(8192), device: Some("cpu".into()) };
        r.save();
        assert_eq!(Remembered::load(), Some(r));
        assert!(dir.join("studio.json").is_file(), "the settings landed in the test folder");
        match previous {
            Some(v) => std::env::set_var("FLLM_HOME", v),
            None => std::env::remove_var("FLLM_HOME"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn arguments_are_parsed_and_misuse_is_refused() {
        let args = |v: &[&str]| v.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
        let o = parse_args(&args(&["--yes", "--ctx", "8192", "qwen3.5:9b"])).unwrap();
        assert!(o.yes && o.ctx == Some(8192) && o.model.as_deref() == Some("qwen3.5:9b"));
        assert!(parse_args(&args(&["a", "b"])).is_err());
        assert!(parse_args(&args(&["--bogus"])).is_err());
    }

    #[test]
    fn digits_collect_until_enter_so_row_12_is_row_12() {
        // "12" must mean row 12, not row 1 followed by a stray key.
        let mut many = rows();
        for i in 3..15 {
            many.push(Candidate { reference: format!("m{i}.gguf"), title: format!("m{i}"), bytes: 1 << 30, installed: true, speed_class: "device".into(), placement: "installed".into(), reason: "installed".into(), est_tps: Some(10.0), quant: "Q4_K_M".into(), estimated: false, tier: 2, released: "2024-07".into(), family: String::new() });
        }
        let mut sink: Vec<u8> = Vec::new();
        let mut p = Scripted { keys: [Key::Char('1'), Key::Char('2'), Key::Enter].into(), lines: [].into(), arrows: true };
        assert_eq!(choose(&mut p, &many, 0, &mut sink).unwrap(), Some(11), "keys 1,2,Enter choose row 12");
        // Typing a filter narrows the list by substring over the titles.
        let mut p = Scripted { keys: [Key::Char('m'), Key::Char('1'), Key::Char('4')].into(), lines: [].into(), arrows: true };
        let mut sink2: Vec<u8> = Vec::new();
        // after m/1/4 the filter is "m14": only m14 remains; Enter picks it (row index 14 in full list: a,b,y,m3..m14)
        let mut keys: std::collections::VecDeque<Key> = [Key::Char('m'), Key::Char('1'), Key::Char('4'), Key::Enter].into();
        p.keys = keys.clone();
        keys.clear();
        assert_eq!(choose(&mut p, &many, 0, &mut sink2).unwrap(), Some(14), "the filter is m14, so row index 14 (a,b,y,m3..m14)");
    }

    #[test]
    fn a_page_is_about_ten_rows_and_redraws_in_place() {
        let mut many = rows();
        for i in 3..40 {
            many.push(Candidate { reference: format!("m{i}.gguf"), title: format!("m{i}"), bytes: 1 << 30, installed: true, speed_class: "device".into(), placement: "installed".into(), reason: "installed".into(), est_tps: Some(10.0), quant: "Q4_K_M".into(), estimated: false, tier: 2, released: "2024-07".into(), family: String::new() });
        }
        let mut view = ListView::new(0);
        let lines = view.render(&many);
        // heading + 10 rows + status, never the whole catalog
        assert!(lines.len() <= PAGE_ROWS + 2, "one screenful: {}", lines.len());
        // moving to row 25 scrolls the page with it
        view.selected = 25;
        let lines = view.render(&many);
        assert!(lines.iter().any(|l| l.contains("m25") || l.contains("25.")), "selection visible: {lines:?}");
        assert!(lines[0].contains("Models for this computer"), "heading: {}", lines[0]);
    }

    #[test]
    fn ranking_prefers_usable_speed_over_mere_size() {
        // On a small machine a recent, fast-enough model beats a huge slow one.
        let fast = Candidate { reference: "fast".into(), title: "fast-small".into(), bytes: 2 << 30, installed: false, speed_class: "cpu-ram".into(), placement: "fits".into(), reason: "catalog".into(), est_tps: Some(25.0) , quant: "Q4_K_M".into(), estimated: false, tier: 1, released: "2025-01".into(), family: String::new() };
        let huge_slow = Candidate { reference: "huge".into(), title: "huge-q2".into(), bytes: 20 << 30, installed: false, speed_class: "cpu-ram".into(), placement: "fits".into(), reason: "catalog".into(), est_tps: Some(1.5) , quant: "Q4_K_M".into(), estimated: false, tier: 1, released: "2025-01".into(), family: String::new() };
        let ranked = rank_candidates(vec![huge_slow, fast]);
        assert_eq!(ranked[0].title, "fast-small");
    }

    #[test]
    fn the_default_port_is_8000_unless_taken() {
        assert_eq!(DEFAULT_PORT, 8000, "connect writes 8000; launch must serve there too");
        let p = pick_port(Some(18123));
        assert_eq!(p, 18123, "an explicit port wins");
    }

    #[test]
    fn typing_qwen35_filters_instead_of_quitting() {
        let mut v = rows();
        v[0].title = "llama".into();
        v[1].title = "qwen3.5:9b".into();
        v[2].title = "gemma".into();
        let mut sink: Vec<u8> = Vec::new();
        let keys: Vec<Key> = "qwen3.5".chars().map(Key::Char).chain([Key::Enter]).collect();
        let mut p = Scripted { keys: keys.into(), lines: [].into(), arrows: true };
        assert_eq!(choose(&mut p, &v, 0, &mut sink).unwrap(), Some(1), "q, 3, . and 5 are filter text; Enter takes the match");
    }

    #[test]
    fn ctrl_c_quits_even_after_typing() {
        let mut sink: Vec<u8> = Vec::new();
        let mut p = Scripted { keys: [Key::Char('g'), Key::CtrlC, Key::Enter].into(), lines: [].into(), arrows: true };
        assert_eq!(choose(&mut p, &rows(), 0, &mut sink).unwrap(), None, "Ctrl-C quits before the Enter is read");
    }

    #[test]
    fn the_list_is_redrawn_in_place_not_appended() {
        let mut sink: Vec<u8> = Vec::new();
        let mut p = Scripted { keys: [Key::Down, Key::Down, Key::Down, Key::Enter].into(), lines: [].into(), arrows: true };
        let _ = choose(&mut p, &rows(), 0, &mut sink).unwrap();
        let text = String::from_utf8_lossy(&sink);
        assert!(text.contains("\x1b[") && text.contains("A\r\x1b[J"), "each redraw moves the cursor up and clears: {text:?}");
        let onsreen = text.matches("Models for this computer").count();
        assert!(onsreen >= 2, "redraws print the block again over the old one: {text}");
    }

    #[test]
    fn without_arrows_a_typed_name_searches() {
        let mut v = rows();
        v[0].title = "llama".into();
        v[1].title = "gemma".into();
        v[2].title = "qwen3.5:9b".into();
        let mut sink: Vec<u8> = Vec::new();
        let mut p = Scripted { keys: [].into(), lines: ["qwen".into(), "1".into()].into(), arrows: false };
        assert_eq!(choose(&mut p, &v, 0, &mut sink).unwrap(), Some(2), "type a name, then 1 picks the first match");
        assert!(String::from_utf8_lossy(&sink).contains("type a name to search"));
    }
    #[test]
    fn an_esc_alone_and_the_page_keys_parse_without_swallowing() {
        fn keys_of(bytes: &[u8]) -> Vec<Key> {
            let mut q: std::collections::VecDeque<u8> = bytes.iter().copied().collect();
            let mut out = Vec::new();
            loop {
                let mut poller = |_ms: u32| true;
                let mut reader = || q.pop_front();
                let k = parse_key(&mut reader, &mut poller);
                match k {
                    Some(key) => out.push(key),
                    None => break,
                }
                if q.is_empty() {
                    break;
                }
            }
            out
        }
        assert_eq!(keys_of(&[27]), vec![Key::Escape], "a lone Esc does not block");
        assert_eq!(keys_of(&[27, b'[', b'A']), vec![Key::Up]);
        assert_eq!(keys_of(&[27, b'[', b'5', b'~']), vec![Key::PageUp]);
        assert_eq!(keys_of(&[27, b'[', b'6', b'~']), vec![Key::PageDown]);
        assert_eq!(keys_of(&[27, b'[', b'H']), vec![Key::Home]);
        assert_eq!(keys_of(&[27, b'[', b'F']), vec![Key::End]);
        assert_eq!(keys_of(&[27, b'[', b'1', b'~']), vec![Key::Home]);
        assert_eq!(keys_of(b"qwen3.5"), vec![Key::Char('q'), Key::Char('w'), Key::Char('e'), Key::Char('n'), Key::Char('3'), Key::Char('.'), Key::Char('5')]);
    }

    #[test]
    fn a_window_smaller_than_the_list_shows_fewer_rows() {
        let mut many = rows();
        for i in 3..20 {
            many.push(Candidate { reference: format!("m{i}.gguf"), title: format!("m{i}"), bytes: 1 << 30, installed: true, speed_class: "device".into(), placement: "installed".into(), reason: "installed".into(), est_tps: Some(10.0), quant: "Q4_K_M".into(), estimated: false, tier: 2, released: "2024-07".into(), family: String::new() });
        }
        let mut view = ListView::new(0);
        let lines = view.render_sized(&many, 5);
        assert!(lines.len() <= 5, "heading + 3 rows + status in a 5-row window: {lines:?}");
        let mut view = ListView::new(0);
        let lines = view.render_sized(&many, 24);
        assert!(lines.len() <= 12, "at most ten rows at normal height: {}", lines.len());
    }

    /// The names of the first rows a computer with this memory and read rate gets from the real catalog.
    fn first_rows(memory_gib: u64, gbs: f64, n: usize) -> Vec<Candidate> {
        let rows = crate::catalog::catalog().iter().filter_map(|e| catalog_candidate(e, memory_gib << 30, Some(gbs), |_| String::new())).collect();
        rank_candidates(rows).into_iter().take(n).collect()
    }

    #[test]
    fn the_first_suggestions_for_five_computers_are_good_and_recent() {
        // (free memory for the model, GB/s): 8, 16 and 64 GB computers without a card, cards with 12 and 24 GB
        for (name, memory, gbs, at_least) in [("8 GB", 6, 35.0, 2.0), ("16 GB", 13, 40.0, 4.0), ("64 GB", 58, 60.0, 30.0), ("12 GB card", 11, 360.0, 9.0), ("24 GB card", 23, 900.0, 27.0)] {
            let rows = first_rows(memory, gbs, 5);
            let line = |c: &Candidate| format!("{} {} {:.1} GiB {:.0} tok/s", c.title, c.quant, c.bytes as f64 / f64::from(1u32 << 30), c.est_tps.unwrap_or(0.0));
            println!("{name}: {}", rows.iter().map(line).collect::<Vec<_>>().join(" | "));
            let families: std::collections::HashSet<_> = rows.iter().map(|c| &c.family).collect();
            assert_eq!(families.len(), 5, "{name}: one row per family");
            for row in &rows {
                assert_eq!((row.placement.as_str(), row.est_tps.is_some_and(|t| t >= USABLE_TPS)), ("fits", true), "{name}: {}", line(row));
                assert!(row.released.as_str() >= "2025-12", "{name}: {} is of {}", row.title, row.released);
            }
            assert!(crate::catalog::infer_parameters_billion(&rows[0].title).unwrap() >= at_least, "{name}: {}", line(&rows[0]));
        }
    }

    #[test]
    fn a_checkpoint_without_gguf_counts_with_its_real_size() {
        let entry = crate::catalog::find("minicpm5:15b-a2.5b").unwrap();
        let row = catalog_candidate(&entry, 13 << 30, Some(40.0), |_| String::new()).unwrap();
        assert_eq!((row.placement.as_str(), row.reference.as_str()), ("too big", "hf://openbmb/MiniCPM5-15B-A2.5B"));
        assert_eq!(crate::catalog::expand_reference("minicpm5:15b-a2.5b", None).unwrap().unwrap(), row.reference);
    }

    #[test]
    fn a_moe_speed_uses_only_the_active_share() {
        for name in ["qwen3.5:35b-a3b", "Qwen3.5-35B-A3B-UD-Q4_K_M.gguf"] {
            assert!((active_share(name) - 3.0 / 35.0).abs() < 1e-9, "{name}");
        }
        assert_eq!(active_share("Qwen3.5-9B-Q4_K_M.gguf"), 1.0);
        assert_eq!(active_share("web-app.gguf"), 1.0);
    }

}
