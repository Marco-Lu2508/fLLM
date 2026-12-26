//! Row 47 of PARITY.md: the app fetches its own new version. The bundle of the release that fits
//! this installation is downloaded, checked against the `.sha256` file of the release, unpacked
//! next to the data, and put in place when you press *Restart*.
//!
//! **The same build:** an installation with the CUDA engine gets the CUDA bundle, one with the AMD
//! engine the AMD bundle, a standard one the standard bundle. A release that has no bundle of that
//! build is not replaced by another one: you are told, and the page of the release is offered.
//!
//! **What this does not do:** the check is the checksum that the release publishes next to the
//! file, which finds a damaged or cut-off download. It is not a signature of the maker: the
//! bundles carry a Sigstore signature that this app does not verify.
//!
//! **The one rule for a pending update** (code, card text and PARITY.md say the same): the
//! journal is written and synced *before* the first file moves, with the complete plan and
//! the state `installing`; the exe is replaced last, as shortly as possible; the state then
//! becomes `installed`. A start that finds `installing` puts the previous version back (so
//! every interruption leaves a version that starts). A start that finds `installed` offers
//! *Roll back* and *Keep this version* for that one run; a second healthy start keeps the
//! update by itself and deletes the previous files, so they never stay forever. The deletion
//! has a state of its own, `keeping`: a start that finds it goes on deleting, because the
//! previous version is no longer complete. On Windows
//! the exe swap is two renames (the running file cannot be overwritten): if the power fails
//! between them the new exe sits beside the old one as `<name>.fllm-new`, the running program
//! cannot start, and the way out is to rename that file over the missing exe by hand (or
//! start the previous exe, which the journal kept as `<name>.fllm-old`).

use futures::StreamExt;
use sha2::{Digest, Sha256};
use serde_json::Value;
use std::path::{Path, PathBuf};

/// The graphics build of an installation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Variant {
    #[default]
    Base,
    Cuda,
    Amd,
}

impl Variant {
    pub fn label(self) -> &'static str {
        match self {
            Variant::Base => "standard",
            Variant::Cuda => "CUDA",
            Variant::Amd => "AMD (HIP)",
        }
    }

    /// The word in `variant.txt` of a bundle.
    pub fn from_marker(text: &str) -> Option<Variant> {
        match text.trim().to_ascii_lowercase().as_str() {
            "base" | "standard" => Some(Variant::Base),
            "cuda" | "nvidia" => Some(Variant::Cuda),
            "amd" | "hip" | "rocm" => Some(Variant::Amd),
            _ => None,
        }
    }

    /// The backends the engine says it was built with (`... backends: cpu,vulkan,cuda`).
    pub fn from_build_info(info: &str) -> Variant {
        let backends = info.rsplit_once("backends:").map_or("", |(_, b)| b).to_ascii_lowercase();
        if backends.split([',', ' ']).any(|b| b == "cuda") {
            Variant::Cuda
        } else if backends.split([',', ' ']).any(|b| b == "hip" || b == "rocm") {
            Variant::Amd
        } else {
            Variant::Base
        }
    }

    /// What this installation is: the marker of the bundle beside the program first, then what the engine says.
    pub fn detect(beside: Option<&Path>, build_info: &str) -> Variant {
        beside
            .and_then(|d| std::fs::read_to_string(d.join("variant.txt")).ok())
            .and_then(|t| Variant::from_marker(&t))
            .unwrap_or_else(|| Variant::from_build_info(build_info))
    }
}

/// The file of the bundle for a system and a build, or `None` when there is none.
pub fn asset_name(os: &str, arch: &str, variant: Variant) -> Option<String> {
    let (system, ext, suffix) = match (os, arch) {
        ("linux", "x86_64") => ("linux-x86_64", "tar.gz", [("", Variant::Base), ("-cuda", Variant::Cuda), ("-rocm", Variant::Amd)]),
        ("windows", "x86_64") => ("windows-x86_64", "zip", [("", Variant::Base), ("-cuda", Variant::Cuda), ("-hip", Variant::Amd)]),
        // one build only
        ("macos", "aarch64") => return (variant == Variant::Base).then(|| "fllm-desktop-macos-aarch64.tar.gz".to_string()),
        _ => return None,
    };
    let suffix = suffix.iter().find(|(_, v)| *v == variant)?.0;
    Some(format!("fllm-desktop-{system}{suffix}.{ext}"))
}

/// What is to be fetched.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    pub name: String,
    pub url: String,
    pub sum_url: String,
    pub size: u64,
}

/// The bundle of `release` for this system and build, with its checksum file.
pub fn plan(release: &crate::updates::Release, os: &str, arch: &str, variant: Variant) -> Result<Plan, String> {
    let Some(name) = asset_name(os, arch, variant) else {
        return Err(format!("There is no ready-made {} bundle of the app for this system. Open the download page.", variant.label()));
    };
    let Some(file) = release.asset(&name) else {
        let again = if variant == Variant::Base { String::new() } else { format!(" Your {} app is not replaced by a different build.", variant.label()) };
        return Err(format!("Version {} has no {} bundle of the app ({name}).{again} Open the download page.", release.tag.trim_start_matches('v'), variant.label()));
    };
    let Some(sum) = release.asset(&format!("{name}.sha256")) else {
        return Err(format!("Version {} has no checksum for {name}, so the download could not be checked. Open the download page.", release.tag.trim_start_matches('v')));
    };
    Ok(Plan { name, url: file.url.clone(), sum_url: sum.url.clone(), size: file.size })
}

/// Where in the fetching things are.
#[derive(Debug, Clone, PartialEq)]
pub enum Phase {
    Download { written: u64, total: u64 },
    Verify,
    Unpack,
}

/// The first word of a `.sha256` file: 64 hexadecimal digits.
pub fn parse_sum(text: &str) -> Option<String> {
    let word = text.split_whitespace().next()?;
    (word.len() == 64 && word.bytes().all(|b| b.is_ascii_hexdigit())).then(|| word.to_ascii_lowercase())
}

/// Fetches, checks and unpacks `plan` into `root/<version>`; the folder holds a file `.complete` when it is whole.
pub async fn stage(plan: &Plan, root: &Path, version: &str, mut progress: impl FnMut(Phase)) -> Result<PathBuf, String> {
    let dest = root.join(version);
    let archive = root.join(&plan.name);
    tokio::fs::create_dir_all(root).await.map_err(|e| format!("The folder for the update could not be made: {e}"))?;
    let client = reqwest::Client::builder().user_agent(concat!("fllm-app/", env!("CARGO_PKG_VERSION"))).connect_timeout(std::time::Duration::from_secs(20)).build().map_err(|e| e.to_string())?;

    let want = {
        let resp = client.get(&plan.sum_url).send().await.and_then(|r| r.error_for_status()).map_err(|e| format!("The checksum could not be fetched: {e}"))?;
        parse_sum(&resp.text().await.map_err(|e| e.to_string())?).ok_or("The checksum file of the release is not readable.")?
    };

    let resp = client.get(&plan.url).send().await.and_then(|r| r.error_for_status()).map_err(|e| format!("The download failed: {e}"))?;
    let total = resp.content_length().unwrap_or(plan.size);
    let mut file = tokio::fs::File::create(&archive).await.map_err(|e| format!("The download could not be saved: {e}"))?;
    let mut hash = Sha256::new();
    let mut written = 0u64;
    let mut last = 0u64;
    let mut body = resp.bytes_stream();
    use tokio::io::AsyncWriteExt;
    while let Some(chunk) = body.next().await {
        let chunk = chunk.map_err(|e| format!("The download broke off: {e}"))?;
        hash.update(&chunk);
        file.write_all(&chunk).await.map_err(|e| format!("The download could not be saved: {e}"))?;
        written += chunk.len() as u64;
        // about a hundred steps, not one for every piece
        if written - last >= (total / 100).max(65_536) {
            last = written;
            progress(Phase::Download { written, total });
        }
    }
    file.flush().await.map_err(|e| e.to_string())?;
    drop(file);
    progress(Phase::Download { written, total: total.max(written) });

    progress(Phase::Verify);
    let got = format!("{:x}", hash.finalize());
    if got != want {
        let _ = tokio::fs::remove_file(&archive).await;
        return Err("The download does not match the checksum of the release, so it was thrown away. Try again.".into());
    }

    progress(Phase::Unpack);
    let (a, d) = (archive.clone(), dest.clone());
    let unpacked = tokio::task::spawn_blocking(move || {
        if d.exists() {
            std::fs::remove_dir_all(&d).map_err(|e| e.to_string())?;
        }
        std::fs::create_dir_all(&d).map_err(|e| e.to_string())?;
        unpack(&a, &d)?;
        std::fs::write(d.join(".complete"), b"").map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?;
    let _ = tokio::fs::remove_file(&archive).await;
    unpacked.map_err(|e| {
        let _ = std::fs::remove_dir_all(&dest);
        format!("The download could not be unpacked: {e}")
    })?;
    Ok(dest)
}

/// Unpacks a `.zip` or a `.tar.gz` into `dest`; a name that leads out of `dest` is refused.
pub fn unpack(archive: &Path, dest: &Path) -> Result<(), String> {
    let name = archive.file_name().and_then(|n| n.to_str()).unwrap_or("");
    if name.ends_with(".zip") {
        let mut zip = zip::ZipArchive::new(std::fs::File::open(archive).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        for i in 0..zip.len() {
            let mut entry = zip.by_index(i).map_err(|e| e.to_string())?;
            let Some(rel) = entry.enclosed_name() else { return Err(format!("the archive has a file outside its folder: {}", entry.name().map(|n| n.to_string()).unwrap_or_default())) };
            let out = dest.join(rel);
            if entry.is_dir() {
                std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
                continue;
            }
            if let Some(parent) = out.parent() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            let mut file = std::fs::File::create(&out).map_err(|e| e.to_string())?;
            std::io::copy(&mut entry, &mut file).map_err(|e| e.to_string())?;
            #[cfg(unix)]
            if let Some(mode) = entry.unix_mode() {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&out, std::fs::Permissions::from_mode(mode)).map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    } else if name.ends_with(".tar.gz") {
        let gz = flate2::read::GzDecoder::new(std::fs::File::open(archive).map_err(|e| e.to_string())?);
        let mut tar = tar::Archive::new(gz);
        tar.set_preserve_permissions(true);
        for entry in tar.entries().map_err(|e| e.to_string())? {
            let mut entry = entry.map_err(|e| e.to_string())?;
            // `unpack_in` leaves out what would land outside `dest` and says so with `false`
            if !entry.unpack_in(dest).map_err(|e| e.to_string())? {
                return Err(format!("the archive has a file outside its folder: {}", entry.path().map(|p| p.display().to_string()).unwrap_or_default()));
            }
        }
        Ok(())
    } else {
        Err(format!("{name} is neither a .zip nor a .tar.gz"))
    }
}

/// The ending of a file that was replaced and waits to be deleted.
pub const OLD: &str = ".fllm-old";

/// Marks one filesystem step of an update. In tests a chosen step panics, so that a test sees the folder as a power
/// loss would leave it; the state belongs to the thread, because the tests run side by side.
#[cfg(not(test))]
fn crash_step() {}

#[cfg(test)]
thread_local! {
    static STEP_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static CRASH_AT: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
    static HALF_COPY: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
    static FREE_SPACE_OVERRIDE: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn crash_step() {
    let n = STEP_COUNT.get() + 1;
    STEP_COUNT.set(n);
    if n == CRASH_AT.get() {
        panic!("power loss at step {n}");
    }
}

/// The journal of an update that was put in place but not yet kept: `update-pending.json` in
/// the install folder. It names the previous version, the new one, and the exe, and exists
/// from the moment the new files are in place until the new app commits (below).
pub const PENDING: &str = "update-pending.json";

/// The state of a journal while the previous files are deleted.
const KEEPING: &str = "keeping";

/// One journalled update: what rolled back, to what.
#[derive(Debug, Clone, PartialEq)]
pub struct Pending {
    pub from_version: String,
    pub to_version: String,
    pub exe: String,
    /// The exe existed before the update (false: the update only added it).
    pub exe_existed: bool,
    /// Files the update only added (relative paths): a rollback removes them.
    pub added: Vec<String>,
    /// Files that had a previous copy (relative paths): a rollback puts that copy back.
    pub replaced: Vec<String>,
    /// `installing` while the files move, `installed` once they are in place. A journal in
    /// `installing` is rolled back by the next start; one in `installed` waits for the user.
    /// `rolling-back` and `keeping`: the next start finishes what the user (or the second start) chose.
    pub state: String,
}


/// The free bytes of the volume holding `dir` (the nearest existing ancestor), or `None` when
/// the system does not say. Unix asks `df` (as the engine does); Windows asks the API; other
/// systems say nothing and the check is skipped rather than guessed.
pub fn free_bytes(dir: &Path) -> Option<u64> {
    #[cfg(test)]
    if let Some(bytes) = FREE_SPACE_OVERRIDE.get() {
        return Some(bytes);
    }
    let mut at = dir;
    while !at.exists() {
        at = at.parent()?;
    }
    free_bytes_of(at)
}

#[cfg(unix)]
fn free_bytes_of(dir: &Path) -> Option<u64> {
    let out = std::process::Command::new("df").arg("-Pk").arg(dir).output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    let line = text.lines().rfind(|l| !l.trim().is_empty())?;
    line.split_whitespace().nth(3)?.parse::<u64>().ok()?.checked_mul(1024)
}

#[cfg(windows)]
fn free_bytes_of(dir: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    extern "system" {
        fn GetDiskFreeSpaceExW(dir: *const u16, available: *mut u64, total: *mut u64, free: *mut u64) -> i32;
    }
    let wide: Vec<u16> = dir.as_os_str().encode_wide().chain(Some(0)).collect();
    let (mut available, mut total, mut free) = (0u64, 0u64, 0u64);
    // SAFETY: `wide` is a NUL-terminated path and the three out pointers are valid for the call.
    let ok = unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut available, &mut total, &mut free) };
    (ok != 0).then_some(available)
}

#[cfg(not(any(unix, windows)))]
fn free_bytes_of(_dir: &Path) -> Option<u64> {
    None
}

/// Whether `needed` bytes fit on the volume of `dir` (plus `margin` bytes of headroom), when
/// the system says how much is free; `None` when it does not say.
pub fn fits_with_margin(dir: &Path, needed: u64, margin: u64) -> Option<bool> {
    free_bytes(dir).map(|free| free >= needed.saturating_add(margin))
}

/// Puts the files of `stage` over those of `install`. A file in use cannot be written but can
/// be renamed, so every file that is there is renamed to `<name>.fllm-old` first and the new one
/// is copied in its place; when something fails everything is put back.
///
/// The journal (see the module rule) is written and synced before the first rename, with the
/// complete plan, so a power loss at any point is recoverable by [`recover`]. The exe is moved
/// last: its new copy is written beside it and synced, then the old one is renamed aside and
/// the new one renamed over it (one rename on Unix). `stage` is removed on success.
/// `from_version`/`to_version` are the journal's entries (empty strings keep the journal from
/// being written, for callers that only swap files).
pub fn apply(stage: &Path, install: &Path, exe_name: &str) -> Result<usize, String> {
    apply_with(stage, install, exe_name, "", "")
}

/// [`apply`] with the journaled versions.
pub fn apply_with(stage: &Path, install: &Path, exe_name: &str, from_version: &str, to_version: &str) -> Result<usize, String> {
    if !stage.join(".complete").is_file() {
        return Err("The new version is not whole (it was not unpacked to the end).".into());
    }
    // a macOS bundle is signed as a whole: when the install holds one (the exe inside it,
    // or a `<name>.app` folder directly under install) and the stage holds the new bundle
    // as one folder, the bundle folder is replaced as one unit (below)
    let bundle = bundle_root(&install.join(exe_name)).or_else(|| {
        std::fs::read_dir(install).ok().and_then(|entries| {
            entries.flatten().map(|e| e.path()).find(|p| {
                p.is_dir()
                    && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.ends_with(".app"))
                    && p.join("Contents/MacOS").join(exe_name).is_file()
            })
        })
    });
    if let Some(bundle) = &bundle {
        if let Some(staged) = bundle.file_name().and_then(|n| n.to_str()).map(|n| stage.join(n)).filter(|d| d.is_dir()) {
            return apply_bundle(stage, bundle, &staged, exe_name, from_version, to_version);
        }
    }
    if !stage.join(exe_name).is_file() {
        return Err(format!("The new version has no {exe_name}."));
    }
    // the folder must be one that may be changed
    let probe = install.join(".fllm-write-test");
    std::fs::write(&probe, b"").map_err(|e| format!("fLLM is installed where it cannot be changed ({}): {e}. Download the new version from its page.", install.display()))?;
    let _ = std::fs::remove_file(&probe);
    let mut files = Vec::new();
    collect(stage, stage, &mut files)?;
    files.sort();
    // the exe goes last: it is the file the next start runs, so until it is in place the
    // previous version still starts (and on Windows, once it is gone, nobody can repair it)
    files.retain(|f| f != Path::new(exe_name));
    if stage.join(exe_name).is_file() {
        files.push(PathBuf::from(exe_name));
    }
    // an earlier update that was never committed is finished first (its previous files are
    // dropped, as a healthy start would): two journals must never pile up
    if pending(install).is_some() {
        commit(install)?;
    }
    let exe_existed = install.join(exe_name).is_file();
    let total: u64 = files.iter().map(|rel| std::fs::metadata(stage.join(rel)).map_or(0, |m| m.len())).sum();
    // the new files plus the kept-aside previous ones must fit before anything moves
    if fits_with_margin(install, total, 16 * 1024 * 1024) == Some(false) {
        return Err(format!("There is not enough free disk space to install the update ({} MB needed). Free some space, then try again.", total / 1_000_000));
    }
    for rel in &files {
        clear_leftover(&install.join(rel))?;
    }
    let journaled = !from_version.is_empty() || !to_version.is_empty();
    let (mut replaced, mut added): (Vec<String>, Vec<String>) = (Vec::new(), Vec::new());
    for rel in &files {
        if install.join(rel).exists() {
            replaced.push(journal_path(rel));
        } else {
            added.push(journal_path(rel));
        }
    }
    let mut pending = Pending {
        from_version: from_version.to_owned(),
        to_version: to_version.to_owned(),
        exe: exe_name.to_owned(),
        exe_existed,
        added: added.clone(),
        replaced: replaced.clone(),
        state: "installing".into(),
    };
    // the journal first, synced: from here on a power loss is recoverable, because the plan
    // is on disk before the first file moves
    if journaled {
        write_pending(install, &pending).map_err(|e| format!("The update was not installed, nothing was changed: the journal could not be written ({e})."))?;
    }
    let put_back = |install: &Path, made: &[PathBuf], moved: &[(PathBuf, PathBuf)]| {
        for t in made {
            let _ = std::fs::remove_file(t);
        }
        for (target, old) in moved.iter().rev() {
            let aside = PathBuf::from(format!("{}{OLD}.new", target.display()));
            let _ = std::fs::remove_file(&aside);
            if target.exists() {
                let _ = std::fs::rename(target, &aside);
            }
            let _ = std::fs::rename(old, target);
            let _ = std::fs::remove_file(&aside);
        }
        let _ = install;
    };
    let mut moved: Vec<(PathBuf, PathBuf)> = Vec::new();
    let mut made: Vec<PathBuf> = Vec::new();
    let result = (|| -> Result<(), String> {
        for rel in &files {
            let target = install.join(rel);
            if let Some(parent) = target.parent() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            crash_step();
            if rel.as_os_str() == exe_name {
                // the exe last and as shortly as possible: copy beside it and sync, then
                // move the old one aside and the new one over (one rename on Unix)
                let staged_new = PathBuf::from(format!("{}.fllm-new", target.display()));
                let _ = std::fs::remove_file(&staged_new);
                #[cfg(test)]
                if HALF_COPY.get() == files.iter().position(|f| f == rel).unwrap_or(usize::MAX) {
                    let data = std::fs::read(stage.join(rel)).unwrap();
                    std::fs::write(&staged_new, &data[..data.len() / 2]).unwrap();
                    panic!("power loss mid-copy");
                }
                made.push(staged_new.clone());
                std::fs::copy(stage.join(rel), &staged_new).map_err(|e| format!("{} could not be written: {e}", rel.display()))?;
                sync_file(&staged_new)?;
                crash_step();
                if target.exists() {
                    let old = PathBuf::from(format!("{}{OLD}", target.display()));
                    let _ = std::fs::remove_file(&old);
                    std::fs::rename(&target, &old).map_err(|e| format!("{} could not be moved aside: {e}", rel.display()))?;
                    moved.push((target.clone(), old));
                    crash_step();
                }
                #[cfg(unix)]
                {
                    std::fs::rename(&staged_new, &target).map_err(|e| format!("{} could not be put in place: {e}", rel.display()))?;
                }
                #[cfg(not(unix))]
                {
                    let _ = std::fs::remove_file(&target);
                    std::fs::rename(&staged_new, &target).map_err(|e| format!("{} could not be put in place: {e}", rel.display()))?;
                }
                made.push(target);
                crash_step();
                continue;
            }
            if target.exists() {
                let old = PathBuf::from(format!("{}{OLD}", target.display()));
                let _ = std::fs::remove_file(&old);
                std::fs::rename(&target, &old).map_err(|e| format!("{} could not be moved aside: {e}", rel.display()))?;
                moved.push((target.clone(), old));
                crash_step();
            }
            #[cfg(test)]
            if HALF_COPY.get() == files.iter().position(|f| f == rel).unwrap_or(usize::MAX) {
                let data = std::fs::read(stage.join(rel)).unwrap();
                std::fs::write(&target, &data[..data.len() / 2]).unwrap();
                panic!("power loss mid-copy");
            }
            made.push(target.clone());
            std::fs::copy(stage.join(rel), &target).map_err(|e| format!("{} could not be written: {e}", rel.display()))?;
            sync_file(&target)?;
            crash_step();
        }
        Ok(())
    })();
    if let Err(e) = result {
        put_back(install, &made, &moved);
        if journaled {
            // the journal goes with the files: nothing half-installed is left behind
            remove_pending(install);
        }
        return Err(format!("The update was not installed, nothing was changed: {e}"));
    }
    if journaled {
        pending.state = "installed".into();
        if let Err(e) = write_pending(install, &pending) {
            put_back(install, &made, &moved);
            remove_pending(install);
            return Err(format!("The update was not kept, nothing was changed back in place: the journal could not be finished ({e}). The previous version was put back."));
        }
    }
    let _ = std::fs::remove_dir_all(stage);
    Ok(files.len())
}

/// Flushes a file to the disk (a synced copy survives a power loss; a buffered one may not).
fn sync_file(path: &Path) -> Result<(), String> {
    // Windows flushes only through a handle that may write, and gives none for a read-only file
    #[cfg(windows)]
    let file = match std::fs::metadata(path) {
        Ok(m) if m.permissions().readonly() => return Ok(()),
        _ => std::fs::OpenOptions::new().append(true).open(path),
    };
    #[cfg(not(windows))]
    let file = std::fs::File::open(path);
    file.map_err(|e| e.to_string())?.sync_all().map_err(|e| e.to_string())
}

/// The place where the previous copy of `target` waits.
fn old_path(target: &Path) -> PathBuf {
    PathBuf::from(format!("{}{OLD}", target.display()))
}

/// Removes what an older update left at the place for the previous copy of `target`. Has to happen before the journal is
/// written: a rollback takes whatever is there for the previous version.
fn clear_leftover(target: &Path) -> Result<(), String> {
    let old = old_path(target);
    match std::fs::symlink_metadata(&old) {
        Err(_) => Ok(()),
        Ok(m) => if m.is_dir() { std::fs::remove_dir_all(&old) } else { std::fs::remove_file(&old) }
            .map_err(|e| format!("The update was not installed, nothing was changed: {} of an earlier update could not be deleted ({e}). Close every fLLM window and server, then try again.", old.display())),
    }
}

/// The folder beside a bundle (where its journal sits: next to the bundle, never inside it,
/// so writing the journal cannot invalidate the signature).
fn beside(bundle: &Path) -> &Path {
    bundle.parent().unwrap_or(bundle)
}

/// The journal of a bundle update: the bundle folder itself is the one replaced unit.
fn bundle_pending(bundle: &Path, from_version: &str, to_version: &str, exe_name: &str) -> Pending {
    let name = bundle.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    Pending {
        from_version: from_version.to_owned(),
        to_version: to_version.to_owned(),
        exe: format!("{name}/Contents/MacOS/{exe_name}"),
        exe_existed: true,
        added: Vec::new(),
        replaced: vec![name],
        state: "installed".into(),
    }
}


/// Puts a new bundle over the old one as one unit: the old folder is renamed aside
/// (`<name>.fllm-old` beside it), the new one copied in; any failure puts the old folder
/// back. The journal sits beside the bundle (see `beside`), outside the signature.
fn apply_bundle(stage: &Path, bundle: &Path, staged: &Path, exe_name: &str, from_version: &str, to_version: &str) -> Result<usize, String> {
    let parent = beside(bundle);
    let probe = parent.join(".fllm-write-test");
    std::fs::write(&probe, b"").map_err(|e| format!("fLLM is installed where it cannot be changed ({}): {e}. Download the new version from its page.", parent.display()))?;
    let _ = std::fs::remove_file(&probe);
    if pending(parent).is_some() {
        commit(parent)?;
    }
    let mut total = 0u64;
    fn size_of(dir: &Path, total: &mut u64) {
        let Ok(entries) = std::fs::read_dir(dir) else { return };
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                size_of(&p, total);
            } else {
                *total += std::fs::metadata(&p).map_or(0, |m| m.len());
            }
        }
    }
    size_of(staged, &mut total);
    if fits_with_margin(parent, total, 16 * 1024 * 1024) == Some(false) {
        return Err(format!("There is not enough free disk space to install the update ({} MB needed). Free some space, then try again.", total / 1_000_000));
    }
    clear_leftover(bundle)?;
    let journaled = !from_version.is_empty() || !to_version.is_empty();
    // the journal first, synced, beside the bundle (never inside the signature)
    let mut pending = bundle_pending(bundle, from_version, to_version, exe_name);
    pending.state = "installing".into();
    if journaled {
        write_pending(parent, &pending).map_err(|e| format!("The update was not installed, nothing was changed: the journal could not be written ({e})."))?;
    }
    let aside = old_path(bundle);
    if let Err(e) = std::fs::rename(bundle, &aside) {
        if journaled {
            remove_pending(parent);
        }
        return Err(format!("The update was not installed, nothing was changed: the app bundle could not be moved aside ({e})."));
    }
    crash_step();
    if let Err(e) = copy_dir_all(staged, bundle) {
        let _ = std::fs::remove_dir_all(bundle);
        let _ = std::fs::rename(&aside, bundle);
        if journaled {
            remove_pending(parent);
        }
        return Err(format!("The update was not installed, nothing was changed: {e}"));
    }
    crash_step();
    if journaled {
        pending.state = "installed".into();
        if let Err(e) = write_pending(parent, &pending) {
            // take the update back at once: the previous bundle goes in again
            let aside_new = PathBuf::from(format!("{}{OLD}.new", bundle.display()));
            let _ = std::fs::remove_dir_all(&aside_new);
            let _ = std::fs::rename(bundle, &aside_new);
            let _ = std::fs::rename(&aside, bundle);
            let _ = std::fs::remove_dir_all(&aside_new);
            remove_pending(parent);
            return Err(format!("The update was not kept: the journal could not be finished ({e}). The previous version was put back."));
        }
    }
    let _ = std::fs::remove_dir_all(stage);
    Ok(1)
}


/// Copies a folder tree (the bundle copy of `apply_bundle`). A symbolic link stays a link:
/// copying through it would turn a framework link into a second copy of the files and break
/// the signature of the bundle. A copied file is synced before the copy counts as done.
fn copy_dir_all(from: &Path, to: &Path) -> Result<(), String> {
    std::fs::create_dir_all(to).map_err(|e| e.to_string())?;
    for entry in std::fs::read_dir(from).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let (src, dst) = (entry.path(), to.join(entry.file_name()));
        let kind = std::fs::symlink_metadata(&src).map(|m| m.file_type()).map_err(|e| e.to_string())?;
        if kind.is_symlink() {
            let target = std::fs::read_link(&src).map_err(|e| e.to_string())?;
            #[cfg(unix)]
            std::os::unix::fs::symlink(&target, &dst).map_err(|e| format!("{} could not be linked: {e}", dst.display()))?;
            #[cfg(not(unix))]
            {
                let _ = target;
                std::fs::copy(&src, &dst).map_err(|e| format!("{} could not be written: {e}", dst.display()))?;
            }
        } else if kind.is_dir() {
            copy_dir_all(&src, &dst)?;
        } else {
            std::fs::copy(&src, &dst).map_err(|e| format!("{} could not be written: {e}", dst.display()))?;
            sync_file(&dst)?;
        }
        crash_step();
    }
    Ok(())
}


/// Whether no `.fllm-old` copy sits beside `path`: after an interrupted rollback the previous
/// exe is already in place and its kept-aside copy is gone, which is how the rest of the
/// rollback knows the exe swap is done (every other file is put back from its own copy, so
/// only the exe needs this check).
fn tgt_is_new(path: &Path) -> bool {
    path.is_file() && !PathBuf::from(format!("{}{OLD}", path.display())).exists()
}

/// A relative path as the journal stores it: components joined by `/`, on every system (a
/// journal is read back on the system that wrote the update, but `/` keeps it comparable in
/// tests and logs; `install.join` accepts it unchanged on Windows too).
fn journal_path(rel: &Path) -> String {
    rel.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect::<Vec<_>>().join("/")
}

/// The macOS app bundle of an install, if the exe sits in one: `.../fLLM.app/Contents/MacOS/fllm-app`
/// belongs to `.../fLLM.app`. A bundle is signed as a whole, so an update replaces it as one
/// unit (the folder is renamed aside and the new one copied in), never file by file inside it.
/// `None` outside a bundle (and on every other system, where the exe's folder is the install).
pub fn bundle_root(exe: &Path) -> Option<PathBuf> {
    let mut at = exe.parent()?;
    loop {
        if at.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.ends_with(".app")) {
            return Some(at.to_path_buf());
        }
        at = at.parent()?;
    }
}

/// The folder that holds the journal for a path: when the path is the folder of an exe inside
/// a bundle (`Contents/MacOS`), the bundle's parent; the path itself otherwise. `pending`,
/// `recover`, `commit`, `rollback` and `clean_up` all resolve through here, so no caller can
/// look in the wrong folder.
fn install_folder_of(install: &Path) -> PathBuf {
    let mut at = install.to_path_buf();
    loop {
        if at.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.ends_with(".app")) {
            return at.parent().map(Path::to_path_buf).unwrap_or(at);
        }
        match at.parent() {
            Some(parent) => at = parent.to_path_buf(),
            None => return install.to_path_buf(),
        }
    }
}

/// The journal of a pending update in `install`, if it is whole and readable.
pub fn pending(install: &Path) -> Option<Pending> {
    // every caller asks through here, so the folder of the exe inside a bundle is resolved
    // to the bundle's parent (where the journal sits) -- see `install_folder`
    let install = install_folder_of(install);
    let text = std::fs::read_to_string(install.join(PENDING)).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    let list = |key: &str| -> Vec<String> {
        // paths are stored with `/` (see `journal_path`); a journal written on another system
        // may carry `\`, which `install.join` still resolves there
        v.get(key).and_then(Value::as_array).map_or_else(Vec::new, |a| a.iter().filter_map(Value::as_str).map(str::to_owned).collect())
    };
    Some(Pending {
        from_version: v.get("from_version")?.as_str()?.to_owned(),
        to_version: v.get("to_version")?.as_str()?.to_owned(),
        exe: v.get("exe")?.as_str()?.to_owned(),
        exe_existed: v.get("exe_existed")?.as_bool()?,
        added: list("added"),
        replaced: list("replaced"),
        // a journal written before the state existed was written after the files were in place
        state: v.get("state").and_then(Value::as_str).unwrap_or("installed").to_owned(),
    })
}

fn write_pending(install: &Path, pending: &Pending) -> Result<(), String> {
    let text = serde_json::json!({
        "from_version": pending.from_version,
        "to_version": pending.to_version,
        "exe": pending.exe,
        "exe_existed": pending.exe_existed,
        "added": pending.added,
        "replaced": pending.replaced,
        "state": pending.state,
    })
    .to_string();
    let tmp = install.join(format!("{PENDING}.tmp"));
    std::fs::write(&tmp, text).map_err(|e| e.to_string())?;
    crash_step();
    sync_file(&tmp)?;
    std::fs::rename(&tmp, install.join(PENDING)).map_err(|e| e.to_string())?;
    // the new name is on the disk before a file moves
    #[cfg(unix)]
    let _ = std::fs::File::open(install).and_then(|d| d.sync_all());
    crash_step();
    Ok(())
}


fn remove_pending(install: &Path) {
    let _ = std::fs::remove_file(install.join(PENDING));
    let _ = std::fs::remove_file(install.join(format!("{PENDING}.tmp")));
}

/// Keeps a pending update: the previous files (`.fllm-old`) and the journal go. Called from
/// the update card's *Keep this version* button, by the second healthy start, and by
/// `apply_with` before a newer update replaces a still-pending one. The journal says `keeping`
/// before the first previous file goes, so that an interruption is finished and not rolled back.
pub fn commit(install: &Path) -> Result<(), String> {
    let install = &install_folder_of(install);
    if let Some(mut p) = pending(install).filter(|p| p.state != KEEPING) {
        p.state = KEEPING.into();
        write_pending(install, &p).map_err(|e| format!("The previous version was not deleted: the journal could not be written ({e})."))?;
    }
    delete_old_files(install);
    remove_pending(install);
    clear_start(install);
    Ok(())
}

/// Puts the previous version back: files the update only added are removed, the new exe is
/// moved aside and the previous one put in its place, then every other replaced file gets its
/// previous copy back, byte for byte (the old files were never edited, only renamed), and the
/// journal goes. A running exe cannot be overwritten on Windows: the new exe is renamed aside
/// first (the same trick `apply` uses everywhere). A start that finds this rollback half done
/// (the journal still says `installing`) runs it to the end.
pub fn rollback(install: &Path, pending: &Pending) -> Result<(), String> {
    let install = &install_folder_of(install);
    // stamp the journal before the first file moves: a rollback that is itself interrupted
    // is recognised by `recover` (state `rolling-back`) and run to the end, at whatever
    // step the power went off
    match pending.state.as_str() {
        KEEPING => return Err("The previous version is already being deleted, so it cannot be put back.".into()),
        "installed" => {
            let mut stamped = pending.clone();
            stamped.state = "rolling-back".into();
            write_pending(install, &stamped).map_err(|e| format!("Nothing was changed: the journal could not be written ({e})."))?;
        }
        // `installing` is taken back by every start as well
        _ => {}
    }
    // a bundle update journalled the bundle folder itself as the replaced unit: put the
    // previous folder back as one piece (the new one is renamed aside, never overwritten
    // file by file inside a signed bundle)
    if pending.replaced.iter().any(|r| r.ends_with(".app")) {
        return rollback_bundle(install, pending);
    }
    let others: Vec<&String> = pending.replaced.iter().filter(|r| r.as_str() != pending.exe.as_str() && !r.ends_with(&format!("{}{OLD}", ""))).collect();
    // files the update only added go first (the new exe among the other files, not with the exe swap)
    for rel in pending.added.iter().filter(|r| r.as_str() != pending.exe.as_str()) {
        let target = install.join(rel);
        if target.is_file() {
            std::fs::remove_file(&target).map_err(|e| format!("{rel} could not be removed: {e}"))?;
            crash_step();
        }
    }
    // every replaced file except the exe, then the exe itself last (the file that must start):
    // a new exe is moved aside, the previous exe renamed in; an only-added exe goes
    let exe_old = install.join(format!("{}{OLD}", pending.exe));
    let exe_target = install.join(&pending.exe);
    // the synced copy of a swap that never finished
    let _ = std::fs::remove_file(format!("{}.fllm-new", exe_target.display()));
    for rel in &others {
        let old = install.join(format!("{rel}{OLD}"));
        let target = install.join(rel);
        if !old.is_file() {
            continue;
        }
        if target.exists() {
            let aside = PathBuf::from(format!("{}{OLD}.new", target.display()));
            let _ = std::fs::remove_file(&aside);
            std::fs::rename(&target, &aside).map_err(|e| format!("{rel} could not be moved aside: {e}"))?;
            crash_step();
            if let Err(e) = std::fs::rename(&old, &target) {
                let _ = std::fs::rename(&aside, &target);
                return Err(format!("{rel} could not be put back: {e}"));
            }
            let _ = std::fs::remove_file(&aside);
        } else if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            std::fs::rename(&old, &target).map_err(|e| format!("{rel} could not be put back: {e}"))?;
        } else {
            std::fs::rename(&old, &target).map_err(|e| format!("{rel} could not be put back: {e}"))?;
        }
        crash_step();
    }
    if pending.exe_existed {
        if !exe_old.is_file() && tgt_is_new(&exe_target) {
            // the previous exe is already in place (an interrupted rollback put it there):
            // everything else is done too, so the journal only has to go
        } else if exe_old.is_file() {
            if exe_target.exists() {
                let aside = PathBuf::from(format!("{}{OLD}.new", exe_target.display()));
                let _ = std::fs::remove_file(&aside);
                std::fs::rename(&exe_target, &aside).map_err(|e| format!("{} could not be moved aside: {e}", pending.exe))?;
                crash_step();
                if let Err(e) = std::fs::rename(&exe_old, &exe_target) {
                    let _ = std::fs::rename(&aside, &exe_target);
                    return Err(format!("{} could not be put back: {e}", pending.exe));
                }
                crash_step();
                let _ = std::fs::remove_file(&aside);
            } else if let Some(parent) = exe_target.parent() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                std::fs::rename(&exe_old, &exe_target).map_err(|e| format!("{} could not be put back: {e}", pending.exe))?;
                crash_step();
            } else {
                std::fs::rename(&exe_old, &exe_target).map_err(|e| format!("{} could not be put back: {e}", pending.exe))?;
                crash_step();
            }
        }
    } else {
        // the update only added the exe: it goes
        if exe_target.is_file() {
            let aside = PathBuf::from(format!("{}{OLD}.new", exe_target.display()));
            let _ = std::fs::remove_file(&aside);
            if std::fs::remove_file(&exe_target).is_err() {
                let _ = std::fs::rename(&exe_target, &aside);
                let _ = std::fs::remove_file(&aside);
            }
            crash_step();
        }
    }
    remove_pending(install);
    clear_start(install);
    Ok(())
}


/// Puts the previous bundle folder back as one unit (see `apply_bundle`): the new bundle is
/// renamed aside, the previous one renamed in, and the journal goes.
fn rollback_bundle(install: &Path, pending: &Pending) -> Result<(), String> {
    let name = pending.replaced.iter().find(|r| r.ends_with(".app")).cloned().unwrap_or_default();
    let bundle = install.join(&name);
    let aside_old = PathBuf::from(format!("{}{OLD}", bundle.display()));
    if !aside_old.is_dir() {
        // a rollback that was itself interrupted after the previous bundle went back:
        // the folder in place is the previous one, so the rollback is already done
        let aside_new = PathBuf::from(format!("{}{OLD}.new", bundle.display()));
        if bundle.is_dir() {
            let _ = std::fs::remove_dir_all(&aside_new);
            remove_pending(install);
            clear_start(install);
            return Ok(());
        }
        return Err(format!("The previous app bundle ({name}{OLD}) is not there, so it cannot be put back."));
    }
    let aside_new = PathBuf::from(format!("{}{OLD}.new", bundle.display()));
    let _ = std::fs::remove_dir_all(&aside_new);
    if bundle.exists() {
        std::fs::rename(&bundle, &aside_new).map_err(|e| format!("The new app bundle could not be moved aside: {e}"))?;
        crash_step();
    }
    if let Err(e) = std::fs::rename(&aside_old, &bundle) {
        if aside_new.exists() {
            let _ = std::fs::rename(&aside_new, &bundle);
        }
        return Err(format!("The previous app bundle could not be put back: {e}"));
    }
    crash_step();
    let _ = std::fs::remove_dir_all(&aside_new);
    remove_pending(install);
    clear_start(install);
    Ok(())
}

fn delete_old_files(dir: &Path) {
    fn walk(dir: &Path, depth: u32) {
        let Ok(entries) = std::fs::read_dir(dir) else { return };
        for e in entries.flatten() {
            let p = e.path();
            let is_old = p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.ends_with(OLD));
            if p.is_dir() && !is_old && depth < 4 {
                walk(&p, depth + 1);
            } else if is_old {
                // a kept-aside bundle folder is a directory: remove it as one
                let _ = if p.is_dir() { std::fs::remove_dir_all(&p) } else { std::fs::remove_file(&p) };
                crash_step();
            }
        }
    }
    walk(dir, 0);
}

/// The folder that holds an update's journal for an exe path: beside a macOS bundle when the
/// exe sits in one (the journal must never sit inside the signed bundle), the exe's own folder
/// everywhere else. Every caller (apply, recover, the update card, the start) asks here, so
/// they can never disagree about where the journal is.
pub fn install_folder(exe: &Path) -> PathBuf {
    match bundle_root(exe) {
        Some(bundle) => bundle.parent().map(Path::to_path_buf).unwrap_or_else(|| bundle.clone()),
        None => exe.parent().map(Path::to_path_buf).unwrap_or_default(),
    }
}

/// Whether a healthy start already saw the pending update (the marker an update leaves in
/// the install folder on its first start; `recover` reads it to tell a first start, which
/// offers the choice, from a second one, which keeps the update by itself).
fn mark_start(install: &Path) {
    let _ = std::fs::write(install.join("update-seen"), b"");
}
fn install_starts(install: &Path) -> Option<()> {
    install.join("update-seen").is_file().then_some(())
}
fn clear_start(install: &Path) {
    let _ = std::fs::remove_file(install.join("update-seen"));
}

/// Repairs an install after an interrupted update, before anything else runs:
///
/// - a journal in state `installing` (the power went off while the files moved, or while a
///   rollback ran): everything is taken back, so the previous version starts;
/// - `keeping`: the deletion of the previous files goes on;
/// - a whole journal in state `installed`: the update is **not** committed here; the caller
///   offers *Roll back* / *Keep* for this run, and the next healthy start keeps it by itself
///   (see the module rule) — the returned pending is counted, so the caller can tell a first
///   start from a second one;
/// - no readable journal but `.fllm-old` files beside a missing exe: the previous files are
///   put back from the `.fllm-old` set itself (the list is read from the folder, so a torn
///   journal write still rolls back), never deleted.
pub fn recover(install: &Path, exe_name: &str) -> Result<Option<Pending>, String> {
    let install = &install_folder_of(install);
    match pending(install) {
        Some(p) if p.state == "installing" || p.state == "rolling-back" => {
            rollback(install, &p)?;
            Ok(None)
        }
        Some(p) if p.state == KEEPING => {
            commit(install)?;
            Ok(None)
        }
        Some(p) => {
            // the second healthy start: the first start already offered Roll back / Keep for
            // this journal (it returned it), so this start keeps the update by itself
            if install_starts(install).is_some() {
                commit(install)?;
                return Ok(None);
            }
            mark_start(install);
            // the files are in place, but the exe is not: nobody could have started this
            // update, so it is taken back at once (the window between the two renames on
            // Windows leaves exactly this, plus the synced new exe beside it)
            let exe_missing = !install.join(&p.exe).is_file();
            if exe_missing && (p.exe_existed || install.join(format!("{}.fllm-new", install.join(&p.exe).display())).is_file()) {
                rollback(install, &p)?;
                return Ok(None);
            }
            Ok(Some(p))
        }
        None => {
            // no readable journal: an update that was never journalled to the end. Put the
            // previous files back if the exe is gone; otherwise the leftovers are dropped by
            // `clean_up` as before (an update from before journals existed).
            let exe_missing = !install.join(exe_name).is_file();
            let prev_there = install.join(format!("{}{OLD}", exe_name)).is_file();
            if exe_missing && prev_there {
                let mut replaced = Vec::new();
                collect_old(install, install, &mut replaced);
                let p = Pending {
                    from_version: String::new(),
                    to_version: String::new(),
                    exe: exe_name.to_owned(),
                    exe_existed: true,
                    added: Vec::new(),
                    replaced,
                    state: "installing".into(),
                };
                rollback(install, &p)?;
            }
            remove_pending(install);
            Ok(None)
        }
    }
}

/// The relative paths of every `.fllm-old` file under `dir` (the rollback plan of a journal-less
/// leftover: the folder itself is the list).
fn collect_old(root: &Path, dir: &Path, out: &mut Vec<String>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for e in entries.flatten() {
        let p = e.path();
        let name = e.file_name().to_string_lossy().into_owned();
        if name.ends_with(OLD) {
            if let Ok(rel) = p.strip_prefix(root) {
                let rel = journal_path(rel);
                if let Some(base) = rel.strip_suffix(OLD) {
                    out.push(base.to_owned());
                }
            }
        } else if p.is_dir() {
            collect_old(root, &p, out);
        }
    }
}


fn collect(root: &Path, dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    for entry in std::fs::read_dir(dir).map_err(|e| e.to_string())? {
        let path = entry.map_err(|e| e.to_string())?.path();
        if path.is_dir() {
            collect(root, &path, out)?;
        } else if path.file_name().is_some_and(|n| n != ".complete") {
            out.push(path.strip_prefix(root).map_err(|e| e.to_string())?.to_path_buf());
        }
    }
    Ok(())
}

/// At the start: a journal-less `.fllm-old` set is deleted (updates from before journals
/// existed), and so are the downloads of versions that are not newer than this one. A
/// journalled update waits for the user's choice on the first run (see the module rule);
/// on the second healthy start it is kept by itself, so the previous files (hundreds of MB)
/// never stay forever.
pub fn clean_up(install: &Path, stage_root: &Path, current: &str) {
    let install = &install_folder_of(install);
    if pending(install).is_none() {
        delete_old_files(install);
    }
    let Ok(entries) = std::fs::read_dir(stage_root) else { return };
    let now = crate::updates::parse_version(current);
    for e in entries.flatten() {
        let p = e.path();
        let name = e.file_name().to_string_lossy().into_owned();
        let keep = p.is_dir() && crate::updates::parse_version(&name).zip(now).is_some_and(|(v, c)| v > c);
        if !keep {
            let _ = if p.is_dir() { std::fs::remove_dir_all(&p) } else { std::fs::remove_file(&p) };
        }
    }
}


/// The unpacked version of a release that is already waiting, if it is whole.
pub fn waiting(stage_root: &Path, version: &str) -> Option<PathBuf> {
    let dir = stage_root.join(version);
    dir.join(".complete").is_file().then_some(dir)
}

/// The name of the program file as it is on disk (a running program that was replaced is named `... (deleted)` by Linux).
pub fn exe_name(current: &Path) -> String {
    let name = current.file_name().and_then(|n| n.to_str()).unwrap_or("fllm-app");
    name.trim_end_matches(" (deleted)").to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::updates::{Asset, Release};

    fn release(names: &[&str]) -> Release {
        Release {
            tag: "v0.3.0".into(),
            url: "page".into(),
            version: (0, 3, 0),
            assets: names.iter().map(|n| Asset { name: n.to_string(), url: format!("https://x/{n}"), size: 10 }).collect(),
        }
    }

    #[test]
    fn the_bundle_is_the_one_of_the_same_build() {
        let name = |os, arch, v| asset_name(os, arch, v);
        assert_eq!(name("windows", "x86_64", Variant::Base).unwrap(), "fllm-desktop-windows-x86_64.zip");
        assert_eq!(name("windows", "x86_64", Variant::Cuda).unwrap(), "fllm-desktop-windows-x86_64-cuda.zip");
        assert_eq!(name("windows", "x86_64", Variant::Amd).unwrap(), "fllm-desktop-windows-x86_64-hip.zip");
        assert_eq!(name("linux", "x86_64", Variant::Cuda).unwrap(), "fllm-desktop-linux-x86_64-cuda.tar.gz");
        assert_eq!(name("linux", "x86_64", Variant::Amd).unwrap(), "fllm-desktop-linux-x86_64-rocm.tar.gz");
        assert_eq!(name("linux", "x86_64", Variant::Base).unwrap(), "fllm-desktop-linux-x86_64.tar.gz");
        assert_eq!(name("macos", "aarch64", Variant::Base).unwrap(), "fllm-desktop-macos-aarch64.tar.gz");
        assert_eq!(name("macos", "aarch64", Variant::Cuda), None, "no CUDA on a Mac");
        assert_eq!(name("macos", "x86_64", Variant::Base), None);
        assert_eq!(name("linux", "aarch64", Variant::Base), None);
    }

    #[test]
    fn a_cuda_app_never_gets_the_standard_bundle() {
        let only_standard = release(&["fllm-desktop-windows-x86_64.zip", "fllm-desktop-windows-x86_64.zip.sha256"]);
        let err = plan(&only_standard, "windows", "x86_64", Variant::Cuda).unwrap_err();
        assert!(err.contains("has no CUDA bundle") && err.contains("not replaced by a different build"), "{err}");
        let both = release(&["fllm-desktop-windows-x86_64.zip", "fllm-desktop-windows-x86_64.zip.sha256", "fllm-desktop-windows-x86_64-cuda.zip", "fllm-desktop-windows-x86_64-cuda.zip.sha256"]);
        assert_eq!(plan(&both, "windows", "x86_64", Variant::Cuda).unwrap().name, "fllm-desktop-windows-x86_64-cuda.zip");
        assert_eq!(plan(&both, "windows", "x86_64", Variant::Base).unwrap().name, "fllm-desktop-windows-x86_64.zip", "and a standard app never the CUDA one");
        let no_sum = release(&["fllm-desktop-windows-x86_64.zip"]);
        assert!(plan(&no_sum, "windows", "x86_64", Variant::Base).unwrap_err().contains("no checksum"));
        assert!(plan(&both, "freebsd", "x86_64", Variant::Base).unwrap_err().contains("no ready-made"));
    }

    #[test]
    fn the_build_is_read_from_the_marker_or_from_the_engine() {
        assert_eq!(Variant::from_build_info("fllm-rs 0.2.2 (git abc, 2026-11-01) features: avx512 backends: cpu,vulkan,cuda"), Variant::Cuda);
        assert_eq!(Variant::from_build_info("fllm-rs 0.2.2 (git abc, 2026-11-01) features: none backends: cpu,vulkan,hip"), Variant::Amd);
        assert_eq!(Variant::from_build_info("fllm-rs 0.2.2 (git abc, 2026-11-01) features: none backends: cpu,vulkan"), Variant::Base);
        assert_eq!(Variant::from_build_info(""), Variant::Base);
        // a feature that only has the letters in it is not the backend
        assert_eq!(Variant::from_build_info("fllm-rs 0.2.2 (git cuda1234, 2026-11-01) features: cudarc backends: cpu"), Variant::Base);
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(Variant::detect(Some(dir.path()), "backends: cpu,cuda"), Variant::Cuda, "no marker: the engine decides");
        std::fs::write(dir.path().join("variant.txt"), "amd\n").unwrap();
        assert_eq!(Variant::detect(Some(dir.path()), "backends: cpu,cuda"), Variant::Amd, "the marker of the bundle decides first");
        std::fs::write(dir.path().join("variant.txt"), "nonsense").unwrap();
        assert_eq!(Variant::detect(Some(dir.path()), "backends: cpu"), Variant::Base, "an unreadable marker is ignored");
    }

    #[test]
    fn a_checksum_file_is_read_like_sha256sum_writes_it() {
        let sum = "A".repeat(64);
        assert_eq!(parse_sum(&format!("{sum}  fllm-desktop.zip\n")), Some("a".repeat(64)));
        assert_eq!(parse_sum("short  file"), None);
        assert_eq!(parse_sum(""), None);
        assert_eq!(parse_sum(&format!("{}g", "a".repeat(63))), None);
    }

    fn tar_gz(files: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        {
            let gz = flate2::write::GzEncoder::new(&mut out, flate2::Compression::fast());
            let mut tar = tar::Builder::new(gz);
            for (name, data) in files {
                let mut header = tar::Header::new_gnu();
                header.set_size(data.len() as u64);
                header.set_mode(0o755);
                header.set_cksum();
                tar.append_data(&mut header, name, *data).unwrap();
            }
            tar.into_inner().unwrap().finish().unwrap();
        }
        out
    }

    fn zip_of(files: &[(&str, &[u8])]) -> Vec<u8> {
        use std::io::Write;
        let mut out = std::io::Cursor::new(Vec::new());
        {
            let mut zip = zip::ZipWriter::new(&mut out);
            let options = zip::write::SimpleFileOptions::default().unix_permissions(0o755);
            for (name, data) in files {
                zip.start_file(*name, options).unwrap();
                zip.write_all(data).unwrap();
            }
            zip.finish().unwrap();
        }
        out.into_inner()
    }

    #[test]
    fn both_kinds_of_archive_are_unpacked_with_their_folders() {
        let dir = tempfile::tempdir().unwrap();
        let files: [(&str, &[u8]); 3] = [("fllm-app", b"app"), ("fllm-rs", b"engine"), ("sub/lib.dll", b"dll")];
        std::fs::write(dir.path().join("a.tar.gz"), tar_gz(&files)).unwrap();
        std::fs::write(dir.path().join("a.zip"), zip_of(&files)).unwrap();
        for (archive, out) in [("a.tar.gz", "t"), ("a.zip", "z")] {
            let dest = dir.path().join(out);
            std::fs::create_dir_all(&dest).unwrap();
            unpack(&dir.path().join(archive), &dest).unwrap();
            assert_eq!(std::fs::read(dest.join("fllm-rs")).unwrap(), b"engine", "{archive}");
            assert_eq!(std::fs::read(dest.join("sub/lib.dll")).unwrap(), b"dll", "{archive}");
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                assert_eq!(std::fs::metadata(dest.join("fllm-app")).unwrap().permissions().mode() & 0o111, 0o111, "{archive}: still runnable");
            }
        }
        std::fs::write(dir.path().join("a.rar"), b"x").unwrap();
        assert!(unpack(&dir.path().join("a.rar"), dir.path()).unwrap_err().contains("neither"));
    }

    #[test]
    fn a_zip_that_leads_out_of_its_folder_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("evil.zip"), zip_of(&[("../outside.txt", b"x")])).unwrap();
        let dest = dir.path().join("d");
        std::fs::create_dir_all(&dest).unwrap();
        assert!(unpack(&dir.path().join("evil.zip"), &dest).unwrap_err().contains("outside"));
        assert!(!dir.path().join("outside.txt").exists());
    }

    fn staged(files: &[(&str, &str)], complete: bool) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for (name, data) in files {
            let p = dir.path().join(name);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, data).unwrap();
        }
        if complete {
            std::fs::write(dir.path().join(".complete"), b"").unwrap();
        }
        dir
    }

    #[test]
    fn the_new_files_replace_the_old_ones_and_the_old_ones_wait_to_be_deleted() {
        let install = staged(&[("fllm-app", "old app"), ("fllm-rs", "old engine"), ("keep.txt", "mine")], false);
        let stage = staged(&[("fllm-app", "new app"), ("fllm-rs", "new engine"), ("sub/new.dll", "dll")], true);
        let n = apply(stage.path(), install.path(), "fllm-app").unwrap();
        assert_eq!(n, 3);
        let read = |p: &str| std::fs::read_to_string(install.path().join(p)).unwrap();
        assert_eq!((read("fllm-app").as_str(), read("fllm-rs").as_str(), read("sub/new.dll").as_str(), read("keep.txt").as_str()), ("new app", "new engine", "dll", "mine"));
        assert_eq!(read("fllm-app.fllm-old"), "old app", "the old one is still there, as a file that can be deleted");
        assert!(!stage.path().exists(), "the unpacked copy is gone");
        clean_up(install.path(), &install.path().join("none"), "0.2.2");
        assert!(!install.path().join("fllm-app.fllm-old").exists() && !install.path().join("fllm-rs.fllm-old").exists(), "deleted at the next start");
        assert_eq!(read("fllm-app"), "new app");
    }

    #[test]
    fn an_incomplete_or_wrong_stage_changes_nothing() {
        let install = staged(&[("fllm-app", "old")], false);
        let half = staged(&[("fllm-app", "new")], false);
        assert!(apply(half.path(), install.path(), "fllm-app").unwrap_err().contains("not whole"));
        let wrong = staged(&[("other", "new")], true);
        assert!(apply(wrong.path(), install.path(), "fllm-app").unwrap_err().contains("has no fllm-app"));
        assert_eq!(std::fs::read_to_string(install.path().join("fllm-app")).unwrap(), "old");
        assert!(half.path().exists(), "what was not installed is not deleted");
    }

    #[cfg(unix)]
    #[test]
    fn a_failure_in_the_middle_puts_everything_back() {
        use std::os::unix::fs::PermissionsExt;
        let install = staged(&[("fllm-app", "old app"), ("fllm-rs", "old engine")], false);
        let stage = staged(&[("fllm-app", "new app"), ("fllm-rs", "new engine"), ("zlocked/x.txt", "x")], true);
        // a folder of the install that exists and cannot be written to: the last file fails
        std::fs::create_dir_all(install.path().join("zlocked")).unwrap();
        std::fs::set_permissions(install.path().join("zlocked"), std::fs::Permissions::from_mode(0o500)).unwrap();
        let root = std::process::Command::new("id").arg("-u").output().map(|o| String::from_utf8_lossy(&o.stdout).trim() == "0").unwrap_or(false);
        let result = apply(stage.path(), install.path(), "fllm-app");
        std::fs::set_permissions(install.path().join("zlocked"), std::fs::Permissions::from_mode(0o700)).unwrap();
        if root {
            return; // root writes anywhere: nothing to see
        }
        assert!(result.unwrap_err().contains("nothing was changed"));
        assert_eq!(std::fs::read_to_string(install.path().join("fllm-app")).unwrap(), "old app");
        assert_eq!(std::fs::read_to_string(install.path().join("fllm-rs")).unwrap(), "old engine");
        assert!(!install.path().join("fllm-app.fllm-old").exists());
    }

    #[test]
    fn an_interrupted_update_always_leaves_a_version_that_starts() {
        // the full cycle: apply journals, rollback restores byte for byte, commit keeps the new one
        let install = staged(&[("fllm-app", "old app"), ("fllm-rs", "old engine"), ("keep.txt", "mine")], false);
        let stage = staged(&[("fllm-app", "new app"), ("fllm-rs", "new engine"), ("sub/new.dll", "dll")], true);
        apply_with(stage.path(), install.path(), "fllm-app", "0.2.2", "0.3.0").unwrap();
        let p = pending(install.path()).expect("the journal is there");
        assert_eq!((p.from_version.as_str(), p.to_version.as_str()), ("0.2.2", "0.3.0"));
        assert!(p.replaced.contains(&"fllm-app".to_string()) && p.added.contains(&"sub/new.dll".to_string()), "{p:?}");
        rollback(install.path(), &p).unwrap();
        let read = |p2: &str| std::fs::read_to_string(install.path().join(p2)).unwrap();
        assert_eq!((read("fllm-app").as_str(), read("fllm-rs").as_str(), read("keep.txt").as_str()), ("old app", "old engine", "mine"), "byte-identical after rollback");
        assert!(!install.path().join("sub/new.dll").exists(), "the added file is gone");
        assert!(pending(install.path()).is_none() && !install.path().join("fllm-app.fllm-old").exists());

        // killed right after applying: recover keeps the pending update (the new exe starts),
        // and clean_up does not commit it: the previous files stay until the user keeps the
        // new version or rolls back
        let install = staged(&[("fllm-app", "old app"), ("fllm-rs", "old engine")], false);
        let stage = staged(&[("fllm-app", "new app"), ("fllm-rs", "new engine")], true);
        apply_with(stage.path(), install.path(), "fllm-app", "0.2.2", "0.3.0").unwrap();
        let kept = recover(install.path(), "fllm-app").unwrap().expect("the journal waits");
        assert_eq!(kept.to_version, "0.3.0");
        assert!(install.path().join("fllm-app.fllm-old").is_file(), "the previous files wait during the first run");
        // the second healthy start keeps the update by itself (the module rule)
        assert!(recover(install.path(), "fllm-app").unwrap().is_none(), "the second healthy start keeps it");
        assert_eq!(std::fs::read_to_string(install.path().join("fllm-app")).unwrap(), "new app");
        assert!(pending(install.path()).is_none() && !install.path().join("fllm-app.fllm-old").exists(), "kept by the second start: previous files gone");

        // killed mid-apply with the exe gone: recover rolls the journal back at once
        let install = staged(&[("fllm-app", "old app"), ("fllm-rs", "old engine")], false);
        let stage = staged(&[("fllm-app", "new app"), ("fllm-rs", "new engine")], true);
        apply_with(stage.path(), install.path(), "fllm-app", "0.2.2", "0.3.0").unwrap();
        std::fs::remove_file(install.path().join("fllm-app")).unwrap();
        assert!(recover(install.path(), "fllm-app").unwrap().is_none(), "rolled back, nothing pending");
        assert_eq!(std::fs::read_to_string(install.path().join("fllm-app")).unwrap(), "old app", "the previous version starts");
        assert!(!install.path().join("fllm-app.fllm-new").exists(), "no synced copy is left behind");

        // killed while writing the journal (torn file, no readable journal): still recoverable
        let install = staged(&[("fllm-app", "old app")], false);
        std::fs::write(install.path().join("update-pending.json"), b"{").unwrap();
        std::fs::write(install.path().join("fllm-app.fllm-old"), b"old app").unwrap();
        recover(install.path(), "fllm-app").unwrap();
        assert_eq!(std::fs::read_to_string(install.path().join("fllm-app")).unwrap(), "old app");
        assert!(!install.path().join("update-pending.json").exists());

        // a journal-less leftover (an update from before journals) is dropped at the start
        let install = staged(&[("fllm-app", "new app"), ("fllm-app.fllm-old", "old app")], false);
        clean_up(install.path(), &install.path().join("none"), "0.3.0");
        assert!(!install.path().join("fllm-app.fllm-old").exists());
        assert_eq!(std::fs::read_to_string(install.path().join("fllm-app")).unwrap(), "new app");
    }

    #[test]
    fn a_update_without_enough_disk_space_changes_nothing() {
        let install = staged(&[("fllm-app", "old")], false);
        let stage = staged(&[("fllm-app", "new")], true);
        FREE_SPACE_OVERRIDE.set(Some(0));
        let refused = apply_with(stage.path(), install.path(), "fllm-app", "0.2.2", "0.3.0");
        FREE_SPACE_OVERRIDE.set(None);
        assert!(refused.unwrap_err().contains("not enough free disk space"), "refused before anything moved");
        assert_eq!(std::fs::read_to_string(install.path().join("fllm-app")).unwrap(), "old", "the old version is untouched");
        assert!(stage.path().exists(), "and the staged copy is still there to retry with");
    }

    #[test]
    fn a_bundle_is_replaced_as_one_unit_and_the_journal_sits_beside_it() {
        // a macOS-shaped install: <root>/fLLM.app/Contents/MacOS/fllm-app
        let root = tempfile::tempdir().unwrap();
        let bundle = root.path().join("fLLM.app");
        let macos = bundle.join("Contents/MacOS");
        std::fs::create_dir_all(&macos).unwrap();
        std::fs::write(macos.join("fllm-app"), "old app").unwrap();
        std::fs::write(bundle.join("Contents/Info.plist"), "old plist").unwrap();
        assert_eq!(bundle_root(&macos.join("fllm-app")), Some(bundle.clone()), "the exe belongs to the bundle");
        assert_eq!(bundle_root(&root.path().join("fllm-app")), None, "no bundle outside one");

        // the stage holds the new bundle as one folder, beside the .complete marker
        let stage = tempfile::tempdir().unwrap();
        let staged_bundle = stage.path().join("fLLM.app");
        std::fs::create_dir_all(staged_bundle.join("Contents/MacOS")).unwrap();
        std::fs::write(staged_bundle.join("Contents/MacOS/fllm-app"), "new app").unwrap();
        std::fs::write(staged_bundle.join("Contents/Info.plist"), "new plist").unwrap();
        std::fs::write(stage.path().join(".complete"), b"").unwrap();

        // install is the folder beside the bundle (where the exe path resolves into it)
        apply_with(stage.path(), root.path(), "fllm-app", "0.2.2", "0.3.0").unwrap();
        assert_eq!(std::fs::read_to_string(bundle.join("Contents/MacOS/fllm-app")).unwrap(), "new app");
        assert_eq!(std::fs::read_to_string(root.path().join("fLLM.app.fllm-old/Contents/MacOS/fllm-app")).unwrap(), "old app", "the previous bundle waits as one folder");
        let p = pending(root.path()).expect("the journal is beside the bundle, never inside it");
        assert!(!bundle.join(PENDING).exists(), "nothing journalled inside the signed bundle");
        assert_eq!(p.replaced, vec!["fLLM.app".to_string()]);

        rollback(root.path(), &p).unwrap();
        assert_eq!(std::fs::read_to_string(bundle.join("Contents/MacOS/fllm-app")).unwrap(), "old app", "byte-identical bundle back");
        assert_eq!(std::fs::read_to_string(bundle.join("Contents/Info.plist")).unwrap(), "old plist");
        assert!(!root.path().join("fLLM.app.fllm-old").exists());

        // journal paths are stored with `/` and resolve back on any separator
        let rel = Path::new("sub").join("lib.dll");
        assert_eq!(journal_path(&rel), "sub/lib.dll");
        assert_eq!(journal_path(Path::new("fllm-app")), "fllm-app");
    }

    #[test]
    fn the_start_deletes_downloads_that_are_not_newer() {
        let root = tempfile::tempdir().unwrap();
        for v in ["0.2.1", "0.2.2", "0.3.0"] {
            std::fs::create_dir_all(root.path().join(v)).unwrap();
        }
        std::fs::write(root.path().join("fllm-desktop-linux-x86_64.tar.gz"), b"half").unwrap();
        let install = tempfile::tempdir().unwrap();
        clean_up(install.path(), root.path(), "0.2.2");
        assert!(!root.path().join("0.2.1").exists() && !root.path().join("0.2.2").exists());
        assert!(root.path().join("0.3.0").exists(), "a newer one that waits stays");
        assert!(!root.path().join("fllm-desktop-linux-x86_64.tar.gz").exists(), "a cut-off download goes");
        assert!(waiting(root.path(), "0.3.0").is_none(), "and it only counts when it is whole");
        std::fs::write(root.path().join("0.3.0/.complete"), b"").unwrap();
        assert!(waiting(root.path(), "0.3.0").is_some());
        assert_eq!(exe_name(Path::new("/opt/fllm/fllm-app (deleted)")), "fllm-app");
    }
    // --- interruption tests: after every single step the folder is the whole old or the
    // whole new version, never a mixture (the journal is written first, the exe is
    // replaced last, and a rollback that was itself interrupted is finished by recover) ---

    fn tree(root: &Path) -> Tree {
        fn walk(root: &Path, dir: &Path, out: &mut std::collections::BTreeMap<String, Vec<u8>>) {
            let Ok(entries) = std::fs::read_dir(dir) else { return };
            for e in entries.flatten() {
                let p = e.path();
                let name = e.file_name().to_string_lossy().into_owned();
                if name == PENDING || name == format!("{PENDING}.tmp") || name == ".complete" || name == ".fllm-write-test" || name == "update-seen" {
                    continue;
                }
                let rel = p.strip_prefix(root).unwrap().to_string_lossy().replace('\\', "/");
                let Ok(md) = std::fs::symlink_metadata(&p) else { continue };
                if md.file_type().is_symlink() {
                    let target = std::fs::read_link(&p).map(|t| t.to_string_lossy().into_owned()).unwrap_or_default();
                    out.insert(rel, format!("link:{target}").into_bytes());
                } else if md.is_dir() {
                    if name.ends_with(OLD) {
                        continue;
                    }
                    walk(root, &p, out);
                } else if name.ends_with(OLD) || name.ends_with(".fllm-new") || name.ends_with(&format!("{OLD}.new")) {
                    continue;
                } else {
                    out.insert(rel, std::fs::read(&p).unwrap_or_default());
                }
            }
        }
        let mut out = std::collections::BTreeMap::new();
        walk(root, root, &mut out);
        out
    }

    fn snap(files: &[(&str, &str)]) -> Tree {
        files.iter().map(|(k, v)| ((*k).to_owned(), v.as_bytes().to_vec())).collect()
    }

    fn has_old(root: &Path) -> bool {
        fn walk(dir: &Path) -> bool {
            let Ok(entries) = std::fs::read_dir(dir) else { return false };
            entries.flatten().any(|e| {
                let p = e.path();
                let name = e.file_name().to_string_lossy().into_owned();
                name.contains(OLD) || (p.is_dir() && walk(&p))
            })
        }
        walk(root)
    }

    type Tree = std::collections::BTreeMap<String, Vec<u8>>;
    type Layout = (tempfile::TempDir, tempfile::TempDir, Tree, Tree);

    fn layout_a() -> Layout {
        let install = staged(&[("fllm-app", "old-app"), ("fllm-rs", "old-engine"), ("keep.txt", "mine"), ("lib/core.dll", "old-dll")], false);
        let stage = staged(&[("fllm-app", "new-app"), ("fllm-rs", "new-engine"), ("lib/core.dll", "new-dll"), ("sub/new.txt", "new-file")], true);
        let old = snap(&[("fllm-app", "old-app"), ("fllm-rs", "old-engine"), ("keep.txt", "mine"), ("lib/core.dll", "old-dll")]);
        let new = snap(&[("fllm-app", "new-app"), ("fllm-rs", "new-engine"), ("keep.txt", "mine"), ("lib/core.dll", "new-dll"), ("sub/new.txt", "new-file")]);
        (install, stage, old, new)
    }

    fn bundle_layout() -> Layout {
        let root = tempfile::tempdir().unwrap();
        let stage = tempfile::tempdir().unwrap();
        let write = |base: &Path, files: &[(&str, &str)]| {
            for (name, data) in files {
                let p = base.join(name);
                std::fs::create_dir_all(p.parent().unwrap()).unwrap();
                std::fs::write(&p, data).unwrap();
            }
        };
        let old_files: &[(&str, &str)] = &[("fLLM.app/Contents/MacOS/fllm-app", "old-app"), ("fLLM.app/Contents/Info.plist", "old-plist"), ("fLLM.app/Contents/Frameworks/Foo.framework/Versions/A/Foo", "old-fw"), ("keep.txt", "mine")];
        let new_files: &[(&str, &str)] = &[("fLLM.app/Contents/MacOS/fllm-app", "new-app"), ("fLLM.app/Contents/Info.plist", "new-plist"), ("fLLM.app/Contents/Frameworks/Foo.framework/Versions/A/Foo", "new-fw"), ("keep.txt", "mine")];
        write(root.path(), old_files);
        write(stage.path(), new_files);
        #[cfg(unix)]
        for base in [root.path(), stage.path()] {
            let link = base.join("fLLM.app/Contents/Frameworks/Foo.framework/Versions/Current");
            let _ = std::fs::remove_file(&link);
            std::os::unix::fs::symlink("A", &link).unwrap();
        }
        std::fs::write(stage.path().join(".complete"), b"").unwrap();
        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut old = snap(old_files);
        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut new = snap(new_files);
        #[cfg(unix)]
        {
            old.insert("fLLM.app/Contents/Frameworks/Foo.framework/Versions/Current".into(), b"link:A".to_vec());
            new.insert("fLLM.app/Contents/Frameworks/Foo.framework/Versions/Current".into(), b"link:A".to_vec());
        }
        (root, stage, old, new)
    }

    fn crash_reset() {
        STEP_COUNT.set(0);
        CRASH_AT.set(usize::MAX);
        HALF_COPY.set(usize::MAX);
    }
    fn crash_arm(step: usize) {
        crash_reset();
        CRASH_AT.set(step);
    }
    fn crash_steps() -> usize {
        STEP_COUNT.get()
    }
    fn crash_half(index: usize) {
        HALF_COPY.set(index);
    }

    fn crashed(f: impl FnOnce()) -> bool {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err()
    }

    #[test]
    fn every_interruption_of_a_file_update_leaves_the_old_or_the_new_version() {
        let (install, stage, _o, _n) = layout_a();
        crash_reset();
        apply_with(stage.path(), install.path(), "fllm-app", "0.2.2", "0.3.0").unwrap();
        let total = crash_steps();
        assert!(total >= 6, "steps counted: {total}");
        let (_i, _s, old, new) = layout_a();
        for k in 1..=total {
            let (install, stage, _, _) = layout_a();
            crash_arm(k);
            assert!(crashed(|| {
                let _ = apply_with(stage.path(), install.path(), "fllm-app", "0.2.2", "0.3.0");
            }), "step {k}");
            crash_reset();
            recover(install.path(), "fllm-app").unwrap();
            let got = tree(install.path());
            assert!(got == old || got == new, "step {k}/{total}: mixture {:?}", got.keys().collect::<Vec<_>>());
            assert!(got.contains_key("fllm-app"), "step {k}: the exe is there");
        }
    }

    #[test]
    fn every_interruption_of_a_bundle_update_leaves_the_old_or_the_new_bundle() {
        let (root, stage, _o, _n) = bundle_layout();
        crash_reset();
        apply_with(stage.path(), root.path(), "fllm-app", "0.2.2", "0.3.0").unwrap();
        let total = crash_steps();
        assert!(total >= 3, "steps counted: {total}");
        let (_r, _s, old, new) = bundle_layout();
        for k in 1..=total {
            let (root, stage, _, _) = bundle_layout();
            crash_arm(k);
            assert!(crashed(|| {
                let _ = apply_with(stage.path(), root.path(), "fllm-app", "0.2.2", "0.3.0");
            }), "step {k}");
            crash_reset();
            recover(root.path(), "fllm-app").unwrap();
            let got = tree(root.path());
            assert!(got == old || got == new, "step {k}/{total}: mixture {:?}", got.keys().collect::<Vec<_>>());
        }
    }

    #[test]
    fn an_interruption_during_rollback_still_ends_with_the_old_version() {
        let (install, stage, old, _n) = layout_a();
        apply_with(stage.path(), install.path(), "fllm-app", "0.2.2", "0.3.0").unwrap();
        let p = pending(install.path()).unwrap();
        crash_reset();
        rollback(install.path(), &p).unwrap();
        let total = crash_steps();
        assert!(total >= 3, "steps counted: {total}");
        for k in 1..=total {
            let (install, stage, _, _) = layout_a();
            apply_with(stage.path(), install.path(), "fllm-app", "0.2.2", "0.3.0").unwrap();
            let p = pending(install.path()).unwrap();
            crash_arm(k);
            assert!(crashed(|| {
                let _ = rollback(install.path(), &p);
            }), "step {k}");
            crash_reset();
            recover(install.path(), "fllm-app").unwrap();
            // a crash before the stamp landed (the first two steps write and rename the
            // journal) leaves the finished new version with its journal waiting -- the
            // rollback simply never started; every later step ends with the old version
            let got = tree(install.path());
            assert!(got == old || (k <= 2 && pending(install.path()).is_some()), "rollback step {k}/{total}: {:?}", got.keys().collect::<Vec<_>>());
            if k > 2 {
                assert_eq!(got, old, "rollback step {k}/{total}");
                assert!(pending(install.path()).is_none(), "step {k}: the journal is gone");
            }
        }
    }

    /// Keeping an update deletes the previous files one by one: a start that finds this half done goes on with it. Putting the
    /// remaining ones back would mix two versions.
    #[test]
    fn an_interruption_while_the_update_is_kept_ends_with_the_new_version() {
        for layout in [layout_a as fn() -> Layout, bundle_layout] {
            let (install, stage, _o, new) = layout();
            apply_with(stage.path(), install.path(), "fllm-app", "0.2.2", "0.3.0").unwrap();
            crash_reset();
            commit(install.path()).unwrap();
            let total = crash_steps();
            assert!(total >= 1, "steps counted: {total}");
            for k in 1..=total {
                let (install, stage, _, _) = layout();
                apply_with(stage.path(), install.path(), "fllm-app", "0.2.2", "0.3.0").unwrap();
                crash_arm(k);
                assert!(crashed(|| {
                    let _ = commit(install.path());
                }), "step {k}");
                crash_reset();
                let waits = recover(install.path(), "fllm-app").unwrap();
                assert_eq!(tree(install.path()), new, "step {k}/{total}");
                // either the choice is still open with every previous file, or the update is kept
                assert_eq!(waits.is_some(), has_old(install.path()), "step {k}/{total}");
                if let Some(p) = waits {
                    rollback(install.path(), &p).unwrap();
                    assert_eq!(tree(install.path()), layout().2, "step {k}/{total}: the open choice still leads back");
                }
            }
        }
    }

    /// A previous file that an older update could not delete is not the previous version of this one.
    #[test]
    fn leftovers_of_an_older_update_never_come_back() {
        let stale = |root: &Path| {
            if root.join("fLLM.app").is_dir() {
                std::fs::create_dir_all(root.join("fLLM.app.fllm-old/Contents/MacOS")).unwrap();
                std::fs::write(root.join("fLLM.app.fllm-old/Contents/MacOS/fllm-app"), "ancient").unwrap();
            } else {
                for f in ["fllm-app", "fllm-rs", "lib/core.dll", "sub/new.txt"] {
                    let p = root.join(format!("{f}{OLD}"));
                    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
                    std::fs::write(p, "ancient").unwrap();
                }
            }
        };
        for layout in [layout_a as fn() -> Layout, bundle_layout] {
            let (install, stage, old, new) = layout();
            stale(install.path());
            crash_reset();
            apply_with(stage.path(), install.path(), "fllm-app", "0.2.2", "0.3.0").unwrap();
            let total = crash_steps();
            for k in 1..=total {
                let (install, stage, _, _) = layout();
                stale(install.path());
                crash_arm(k);
                assert!(crashed(|| {
                    let _ = apply_with(stage.path(), install.path(), "fllm-app", "0.2.2", "0.3.0");
                }), "step {k}");
                crash_reset();
                recover(install.path(), "fllm-app").unwrap();
                let got = tree(install.path());
                assert!(got == old || got == new, "step {k}/{total}: {got:?}");
            }
        }
    }

    /// The new copy of the program that waits for its rename goes with the update that is taken back.
    #[test]
    fn a_rolled_back_update_leaves_no_new_copy_of_the_program() {
        let (install, stage, _o, _n) = layout_a();
        crash_reset();
        apply_with(stage.path(), install.path(), "fllm-app", "0.2.2", "0.3.0").unwrap();
        for k in 1..=crash_steps() {
            let (install, stage, old, _) = layout_a();
            crash_arm(k);
            assert!(crashed(|| {
                let _ = apply_with(stage.path(), install.path(), "fllm-app", "0.2.2", "0.3.0");
            }));
            crash_reset();
            recover(install.path(), "fllm-app").unwrap();
            if tree(install.path()) == old {
                assert!(!install.path().join("fllm-app.fllm-new").exists(), "step {k}");
            }
        }
    }

    #[test]
    fn a_half_copied_file_is_never_the_installed_one() {
        let (_i, _s, old, new) = layout_a();
        for index in 0..4 {
            let (install, stage, _, _) = layout_a();
            crash_reset();
            crash_half(index);
            assert!(crashed(|| {
                let _ = apply_with(stage.path(), install.path(), "fllm-app", "0.2.2", "0.3.0");
            }), "file {index}");
            crash_reset();
            recover(install.path(), "fllm-app").unwrap();
            let got = tree(install.path());
            assert!(got == old || got == new, "file {index}: mixture");
        }
    }

    #[test]
    fn a_journal_that_cannot_be_written_takes_the_update_back() {
        let (install, stage, old, _) = layout_a();
        // the journal temp file cannot be written: the update must not be left in place
        std::fs::create_dir_all(install.path().join(format!("{PENDING}.tmp"))).unwrap();
        let err = apply_with(stage.path(), install.path(), "fllm-app", "0.2.2", "0.3.0").unwrap_err();
        assert!(err.contains("journal") || err.contains("nothing was changed") || err.contains("could not be written"), "{err}");
        assert_eq!(tree(install.path()), old, "nothing moved when the journal cannot be written");
        assert!(stage.path().exists(), "the staged copy stays for a retry");
        assert!(!has_old(install.path()), "no previous files are kept aside without a journal");

        let (root, stage, old_b, _) = bundle_layout();
        std::fs::create_dir_all(root.path().join(format!("{PENDING}.tmp"))).unwrap();
        assert!(apply_with(stage.path(), root.path(), "fllm-app", "0.2.2", "0.3.0").is_err());
        assert_eq!(tree(root.path()), old_b, "the bundle is untouched");
        assert!(!has_old(root.path()));
    }

    #[test]
    fn a_journal_less_leftover_with_a_missing_exe_is_put_back_not_deleted() {
        let install = staged(&[("fllm-rs", "new-engine"), ("fllm-rs.fllm-old", "old-engine"), ("fllm-app.fllm-old", "old-app")], false);
        recover(install.path(), "fllm-app").unwrap();
        assert_eq!(std::fs::read_to_string(install.path().join("fllm-app")).unwrap(), "old-app", "the previous exe is back");
        assert_eq!(std::fs::read_to_string(install.path().join("fllm-rs")).unwrap(), "old-engine", "and the previous engine with it");
        assert!(!install.path().join("fllm-app.fllm-old").exists());
    }

    #[test]
    fn a_healthy_second_start_keeps_the_update_by_itself() {
        let (install, stage, _o, new) = layout_a();
        apply_with(stage.path(), install.path(), "fllm-app", "0.2.2", "0.3.0").unwrap();
        assert!(recover(install.path(), "fllm-app").unwrap().is_some(), "the first start offers Roll back / Keep");
        assert!(install.path().join("fllm-app.fllm-old").is_file(), "the previous files wait during the first run");
        assert!(recover(install.path(), "fllm-app").unwrap().is_none(), "the second healthy start keeps the update");
        assert!(pending(install.path()).is_none());
        assert!(!has_old(install.path()), "the previous files are gone, the current version is kept");
        assert!(pending(install.path()).is_none());
        assert_eq!(tree(install.path()), new);
    }

    #[test]
    fn an_update_after_a_rollback_offers_the_choice_again() {
        for layout in [layout_a as fn() -> Layout, bundle_layout] {
            let (install, stage, _, _) = layout();
            apply_with(stage.path(), install.path(), "fllm-app", "0.2.2", "0.3.0").unwrap();
            let p = recover(install.path(), "fllm-app").unwrap().expect("the first start");
            rollback(install.path(), &p).unwrap();
            let (_, stage, _, _) = layout();
            apply_with(stage.path(), install.path(), "fllm-app", "0.2.2", "0.3.1").unwrap();
            assert!(recover(install.path(), "fllm-app").unwrap().is_some(), "the first start of the next update");
        }
    }

    #[test]
    fn a_second_update_over_a_pending_one_leaves_no_mixture() {
        let (install, stage, _o, v2) = layout_a();
        apply_with(stage.path(), install.path(), "fllm-app", "0.2.2", "0.3.0").unwrap();
        // a second update while the first still waits: the first is kept, then the second lands whole
        let stage3 = staged(&[("fllm-app", "v3-app"), ("fllm-rs", "v3-engine"), ("lib/core.dll", "v3-dll")], true);
        apply_with(stage3.path(), install.path(), "fllm-app", "0.3.0", "0.4.0").unwrap();
        let kept = recover(install.path(), "fllm-app").unwrap();
        assert!(kept.is_some());
        commit(install.path()).unwrap();
        let mut expect = v2.clone();
        expect.insert("fllm-app".into(), b"v3-app".to_vec());
        expect.insert("fllm-rs".into(), b"v3-engine".to_vec());
        expect.insert("lib/core.dll".into(), b"v3-dll".to_vec());
        assert_eq!(tree(install.path()), expect);
        assert!(!has_old(install.path()));

        // and interrupted: the second update rolls back to the second version, not a mixture
        let (install, stage, _o, v2) = layout_a();
        apply_with(stage.path(), install.path(), "fllm-app", "0.2.2", "0.3.0").unwrap();
        let stage3 = staged(&[("fllm-app", "v3-app"), ("fllm-rs", "v3-engine"), ("lib/core.dll", "v3-dll")], true);
        crash_arm(4);
        assert!(crashed(|| {
            let _ = apply_with(stage3.path(), install.path(), "fllm-app", "0.3.0", "0.4.0");
        }));
        crash_reset();
        recover(install.path(), "fllm-app").unwrap();
        assert_eq!(tree(install.path()), v2, "back to the pending version, whole");
        assert!(install.path().join("sub/new.txt").is_file(), "the file the first update added is still there");
    }

    #[cfg(unix)]
    #[test]
    fn links_in_a_bundle_stay_links() {
        let (root, stage, _o, _n) = bundle_layout();
        apply_with(stage.path(), root.path(), "fllm-app", "0.2.2", "0.3.0").unwrap();
        let current = root.path().join("fLLM.app/Contents/Frameworks/Foo.framework/Versions/Current");
        assert!(std::fs::symlink_metadata(&current).unwrap().file_type().is_symlink(), "Versions/Current is still a link");
        assert_eq!(std::fs::read_link(&current).unwrap(), Path::new("A"));
        assert_eq!(std::fs::read_to_string(current.join("Foo")).unwrap(), "new-fw");
    }

    #[test]
    fn the_caller_looks_for_the_journal_where_apply_writes_it_on_macos() {
        // the exe path of a bundle: Contents/MacOS is the exe folder, the bundle parent
        // is where the journal belongs (one helper must give that folder to every caller)
        let (root, stage, _o, _n) = bundle_layout();
        apply_with(stage.path(), root.path(), "fllm-app", "0.2.2", "0.3.0").unwrap();
        let macos = root.path().join("fLLM.app/Contents/MacOS");
        assert!(pending(&macos).is_some(), "the folder of the exe finds the journal");
    }
}

