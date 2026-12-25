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

/// The journal of an update that was put in place but not yet kept: `update-pending.json` in
/// the install folder. It names the previous version, the new one, and the exe, and exists
/// from the moment the new files are in place until the new app commits (below).
pub const PENDING: &str = "update-pending.json";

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
}

/// The free bytes of the volume holding `dir` (the nearest existing ancestor), or `None` when
/// the system does not say. Unix asks `df` (as the engine does); Windows asks the API; other
/// systems say nothing and the check is skipped rather than guessed.
pub fn free_bytes(dir: &Path) -> Option<u64> {
    if let Some(bytes) = *FREE_SPACE_OVERRIDE.lock().unwrap_or_else(|e| e.into_inner()) {
        return Some(bytes);
    }
    let mut at = dir;
    while !at.exists() {
        at = at.parent()?;
    }
    free_bytes_of(at)
}

/// Test hook: pretend the volume holds `bytes` free bytes (`None` takes the real answer back).
pub fn set_free_bytes_override(bytes: Option<u64>) {
    *FREE_SPACE_OVERRIDE.lock().unwrap_or_else(|e| e.into_inner()) = bytes;
}

static FREE_SPACE_OVERRIDE: std::sync::Mutex<Option<u64>> = std::sync::Mutex::new(None);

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

/// Puts the files of `stage` over those of `install`. A file in use cannot be written but can be
/// renamed, so every file that is there is renamed to `<name>.fllm-old` first and the new one is
/// copied in its place; when something fails everything is put back.
///
/// The previous files stay as `.fllm-old` beside the new ones, and an `update-pending.json`
/// journal is written, until [`commit`] drops them: the new app runs first, and only then is
/// the update kept (inside `clean_up` at the next start, or from the *Roll back* button's
/// counterpart action). `stage` is removed on success; `from_version`/`to_version` are the
/// journal's entries (empty strings keep the journal from being written, for callers that
/// only swap files).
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
    // an earlier update that was never committed is finished first (its previous files are
    // dropped, as a healthy start would): two journals must never pile up
    if let Some(old) = pending(install) {
        let _ = commit(install, &old);
    }
    files.sort();
    let exe_existed = install.join(exe_name).is_file();
    let total: u64 = files.iter().map(|rel| std::fs::metadata(stage.join(rel)).map_or(0, |m| m.len())).sum();
    // the new files plus the kept-aside previous ones must fit before anything moves
    if fits_with_margin(install, total, 16 * 1024 * 1024) == Some(false) {
        return Err(format!("There is not enough free disk space to install the update ({} MB needed). Free some space, then try again.", total / 1_000_000));
    }
    let mut moved: Vec<(PathBuf, PathBuf)> = Vec::new();
    let mut made: Vec<PathBuf> = Vec::new();
    let result = (|| -> Result<(), String> {
        for rel in &files {
            let target = install.join(rel);
            if let Some(parent) = target.parent() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            if target.exists() {
                let old = PathBuf::from(format!("{}{OLD}", target.display()));
                let _ = std::fs::remove_file(&old);
                std::fs::rename(&target, &old).map_err(|e| format!("{} could not be moved aside: {e}", rel.display()))?;
                moved.push((target.clone(), old));
            }
            std::fs::copy(stage.join(rel), &target).map_err(|e| format!("{} could not be written: {e}", rel.display()))?;
            made.push(target);
        }
        Ok(())
    })();
    if let Err(e) = result {
        for t in &made {
            let _ = std::fs::remove_file(t);
        }
        for (target, old) in moved.iter().rev() {
            // a file just copied in cannot be removed on Windows when it is the running exe:
            // move it aside first, then put the previous one back (the same order rollback uses)
            let aside = PathBuf::from(format!("{}{OLD}.new", target.display()));
            let _ = std::fs::remove_file(&aside);
            if target.exists() {
                let _ = std::fs::rename(&target, &aside);
            }
            let _ = std::fs::rename(old, target);
            let _ = std::fs::remove_file(&aside);
        }
        return Err(format!("The update was not installed, nothing was changed: {e}"));
    }
    // journal first (temp file, then rename): from here on the previous files are the
    // `.fllm-old` set of this update, and the next start either commits or rolls back
    if !from_version.is_empty() || !to_version.is_empty() {
        let replaced: Vec<String> = moved.iter().map(|(target, _)| target.strip_prefix(install).map_or_else(|_| String::new(), journal_path)).collect();
        let added: Vec<String> = files
            .iter()
            .filter(|rel| !moved.iter().any(|(target, _)| target == &install.join(rel)))
            .map(|rel| journal_path(rel))
            .collect();
        let pending = Pending { from_version: from_version.to_owned(), to_version: to_version.to_owned(), exe: exe_name.to_owned(), exe_existed, added, replaced };
        if let Err(e) = write_pending(install, &pending) {
            return Err(format!("The update was installed, but its journal could not be written ({e}); nothing was changed back. The previous files are the .fllm-old ones beside the new ones."));
        }
    }
    let _ = std::fs::remove_dir_all(stage);
    Ok(files.len())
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
    if let Some(old) = pending(parent) {
        let _ = commit(parent, &old);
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
    let aside = PathBuf::from(format!("{}{OLD}", bundle.display()));
    let _ = std::fs::remove_dir_all(&aside);
    std::fs::rename(bundle, &aside).map_err(|e| format!("The previous app bundle could not be moved aside: {e}"))?;
    if let Err(e) = copy_dir_all(staged, bundle) {
        let _ = std::fs::remove_dir_all(bundle);
        let _ = std::fs::rename(&aside, bundle);
        return Err(format!("The update was not installed, nothing was changed: {e}"));
    }
    if !from_version.is_empty() || !to_version.is_empty() {
        let pending = bundle_pending(bundle, from_version, to_version, exe_name);
        if let Err(e) = write_pending(parent, &pending) {
            return Err(format!("The update was installed, but its journal could not be written ({e}); nothing was changed back. The previous bundle is beside the new one."));
        }
    }
    let _ = std::fs::remove_dir_all(stage);
    Ok(1)
}

/// Copies a folder tree (the bundle copy of `apply_bundle`).
fn copy_dir_all(from: &Path, to: &Path) -> Result<(), String> {
    std::fs::create_dir_all(to).map_err(|e| e.to_string())?;
    for entry in std::fs::read_dir(from).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let (src, dst) = (entry.path(), to.join(entry.file_name()));
        if src.is_dir() {
            copy_dir_all(&src, &dst)?;
        } else {
            std::fs::copy(&src, &dst).map_err(|e| format!("{} could not be written: {e}", dst.display()))?;
        }
    }
    Ok(())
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

/// The journal of a pending update in `install`, if it is whole and readable.
pub fn pending(install: &Path) -> Option<Pending> {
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
    })
    .to_string();
    let tmp = install.join(format!("{PENDING}.tmp"));
    std::fs::write(&tmp, text).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, install.join(PENDING)).map_err(|e| e.to_string())
}

fn remove_pending(install: &Path) {
    let _ = std::fs::remove_file(install.join(PENDING));
    let _ = std::fs::remove_file(install.join(format!("{PENDING}.tmp")));
}

/// Keeps a pending update: the previous files (`.fllm-old`) and the journal go. Called from
/// the update card's *Keep this version* button (and by `apply_with` before a newer update
/// replaces a still-pending one). A no-op without a journal.
pub fn commit(install: &Path, pending: &Pending) -> Result<(), String> {
    let _ = pending;
    delete_old_files(install);
    remove_pending(install);
    Ok(())
}

/// Puts the previous version back: every `.fllm-old` file replaces the new one at its place,
/// files the update only added are removed, and the journal goes. Byte-identical afterwards
/// (the old files were never edited, only renamed). A running exe cannot be overwritten on
/// Windows: the new exe is renamed aside first (the same trick `apply` uses everywhere).
pub fn rollback(install: &Path, pending: &Pending) -> Result<(), String> {
    // a bundle update journalled the bundle folder itself as the replaced unit: put the
    // previous folder back as one piece (the new one is renamed aside, never overwritten
    // file by file inside a signed bundle)
    if pending.replaced.iter().any(|r| r.ends_with(".app")) {
        return rollback_bundle(install, pending);
    }
    // files the update only added go first (the new exe among them when it is new)
    for rel in &pending.added {
        let target = install.join(rel);
        if target.is_file() {
            std::fs::remove_file(&target).map_err(|e| format!("{rel} could not be removed: {e}"))?;
        }
    }
    if !pending.exe_existed && !pending.added.iter().any(|r| r == &pending.exe) {
        let target = install.join(&pending.exe);
        if target.is_file() {
            let _ = std::fs::remove_file(&target);
        }
    }
    // every replaced file gets its previous copy back, byte for byte (it was only renamed)
    for rel in &pending.replaced {
        let old = install.join(format!("{rel}{OLD}"));
        let target = install.join(rel);
        if !old.is_file() {
            continue;
        }
        if target.exists() {
            // a running exe cannot be overwritten (Windows): move the new one aside first
            let aside = PathBuf::from(format!("{}{OLD}.new", target.display()));
            let _ = std::fs::remove_file(&aside);
            std::fs::rename(&target, &aside).map_err(|e| format!("{rel} could not be moved aside: {e}"))?;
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
    }
    remove_pending(install);
    Ok(())
}

/// Puts the previous bundle folder back as one unit (see `apply_bundle`): the new bundle is
/// renamed aside, the previous one renamed in, and the journal goes.
fn rollback_bundle(install: &Path, pending: &Pending) -> Result<(), String> {
    let name = pending.replaced.iter().find(|r| r.ends_with(".app")).cloned().unwrap_or_default();
    let bundle = install.join(&name);
    let aside_old = PathBuf::from(format!("{}{OLD}", bundle.display()));
    if !aside_old.is_dir() {
        return Err(format!("The previous app bundle ({name}{OLD}) is not there, so it cannot be put back."));
    }
    let aside_new = PathBuf::from(format!("{}{OLD}.new", bundle.display()));
    let _ = std::fs::remove_dir_all(&aside_new);
    if bundle.exists() {
        std::fs::rename(&bundle, &aside_new).map_err(|e| format!("The new app bundle could not be moved aside: {e}"))?;
    }
    if let Err(e) = std::fs::rename(&aside_old, &bundle) {
        if aside_new.exists() {
            let _ = std::fs::rename(&aside_new, &bundle);
        }
        return Err(format!("The previous app bundle could not be put back: {e}"));
    }
    let _ = std::fs::remove_dir_all(&aside_new);
    remove_pending(install);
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
            }
        }
    }
    walk(dir, 0);
}

/// Repairs an install after an interrupted update, before anything else runs:
///
/// - a torn journal write (no readable journal, but `.fllm-old` files beside a new exe):
///   the update is taken back, so the previous version starts;
/// - a whole journal: the update is **not** committed here; the caller decides (commit when
///   the new app runs well, roll back from the button). Only a journal whose target exe is
///   missing while its previous exe sits in `.fllm-old` is rolled back at once, so every
///   interruption leaves a version that starts.
pub fn recover(install: &Path, exe_name: &str) -> Result<Option<Pending>, String> {
    match pending(install) {
        Some(p) => {
            let exe_missing = !install.join(exe_name).is_file();
            let prev_there = install.join(format!("{}{OLD}", exe_name)).is_file();
            if exe_missing && prev_there {
                rollback(install, &p)?;
                return Ok(None);
            }
            Ok(Some(p))
        }
        None => {
            // no readable journal: a `.fllm-old` set without one means the update never
            // finished being journalled; put the previous files back if the exe is gone
            let exe_missing = !install.join(exe_name).is_file();
            let prev_there = install.join(format!("{}{OLD}", exe_name)).is_file();
            if exe_missing && prev_there {
                let p = Pending { from_version: String::new(), to_version: String::new(), exe: exe_name.to_owned(), exe_existed: true, added: Vec::new(), replaced: Vec::new() };
                rollback(install, &p)?;
            }
            remove_pending(install);
            Ok(None)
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
/// journalled update is **not** committed here: its previous files stay until the user
/// keeps the new version or rolls back (the buttons of the update card), so a bad update
/// can be taken back after the first start too.
pub fn clean_up(install: &Path, stage_root: &Path, current: &str) {
    if pending(install).is_none() {
        delete_old_files(install);
    }
    let Ok(entries) = std::fs::read_dir(stage_root) else { return };
    let now = crate::updates::parse_version(current);
    for e in entries.flatten() {
        let p = e.path();
        let name = e.file_name().to_string_lossy().to_string();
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
        assert!(recover(install.path(), "fllm-app").unwrap().is_some(), "the new version starts, the journal waits");
        clean_up(install.path(), &install.path().join("none"), "0.3.0");
        assert_eq!(std::fs::read_to_string(install.path().join("fllm-app")).unwrap(), "new app");
        assert!(pending(install.path()).is_some() && install.path().join("fllm-app.fllm-old").is_file(), "not committed by the start: the user still chooses");
        commit(install.path(), &kept).unwrap();
        assert!(pending(install.path()).is_none() && !install.path().join("fllm-app.fllm-old").exists(), "kept by the user: previous files gone");

        // killed mid-apply with the exe gone: recover rolls the journal back at once
        let install = staged(&[("fllm-app", "old app"), ("fllm-rs", "old engine")], false);
        let stage = staged(&[("fllm-app", "new app"), ("fllm-rs", "new engine")], true);
        apply_with(stage.path(), install.path(), "fllm-app", "0.2.2", "0.3.0").unwrap();
        std::fs::remove_file(install.path().join("fllm-app")).unwrap();
        assert!(recover(install.path(), "fllm-app").unwrap().is_none(), "rolled back, nothing pending");
        assert_eq!(std::fs::read_to_string(install.path().join("fllm-app")).unwrap(), "old app", "the previous version starts");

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
        set_free_bytes_override(Some(0));
        let refused = apply_with(stage.path(), install.path(), "fllm-app", "0.2.2", "0.3.0");
        set_free_bytes_override(None);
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
}
