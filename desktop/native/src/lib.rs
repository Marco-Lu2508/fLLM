//! fLLM desktop app, native: the Studio written in Rust with iced, without a web view.
//!
//! The window talks to an fLLM server over HTTP (the same `/v1` API every client uses), so everything the server can do is in reach and the
//! window stays small. This first stage is the chat; Models, Settings and Code follow (see `README.md`).

pub mod api;
pub mod amdnpu;
pub mod app;
pub mod assistants;
pub mod artifacts;
pub mod chatlist;
pub mod create;
pub mod engine_settings;
pub mod gpucheck;
pub mod hero;
pub mod md;
pub mod npu;
pub mod models;
pub mod monitor;
pub mod palette;
pub mod prompts;
pub mod providers;
pub mod connect;
pub mod mcp;
pub mod runtime;
pub mod generalcards;
pub mod modeldetails;
pub mod modelpicker;
pub mod clipboard_image;
pub mod instance;
pub mod pastsearch;
pub mod selfupdate;
pub mod firststart;
pub mod firststart_strings;
pub mod firststart_view;
pub mod gpudetect;
pub mod updates;
pub mod sessions;
pub mod desktop;
pub mod desktopcards;
pub mod shell;
pub mod settingssearch;
pub mod skills;
pub mod search;
pub mod localapi;
pub mod memory;
pub mod promptlib;
pub mod speech;
pub mod voice;
pub mod voice_app;
pub mod tools;
pub mod usage;
pub mod research;
pub mod rag;
pub mod rich;
pub mod settings;
pub mod tex;
pub mod shortcuts;
pub mod tour;
pub mod sidecar;
pub mod store;
pub mod theme;
pub mod i18n;

/// Starts the window.
/// Restores the user's own `LD_LIBRARY_PATH` at the very start of the
/// program. Inside the AppImage, AppRun puts our bundled libraries first
/// (in `$FLLM_APPIMAGE_LIB`, see packaging/build-linux-installers.sh) so the
/// app binary itself finds them at load time; but that value must not leak
/// into the engine, the probe programs, the file dialog or a browser the
/// app starts. Called before any thread or child exists, it puts the
/// variable back to the user's own value (or removes it), so every child
/// this process ever starts sees the user's environment, not ours. The
/// libraries already loaded stay loaded (the dynamic loader has done its
/// work before main); only the environment is restored.
pub fn restore_library_path() {
    if let Ok(ours) = std::env::var("FLLM_APPIMAGE_LIB") {
        if ours.is_empty() {
            std::env::remove_var("LD_LIBRARY_PATH");
        } else {
            std::env::set_var("LD_LIBRARY_PATH", ours);
        }
        std::env::remove_var("FLLM_APPIMAGE_LIB");
    }
}

pub fn run() -> iced::Result {
    restore_library_path();
    app::run()
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_child_sees_the_users_library_path_not_the_appimages() {
        // The child branch: a tiny helper program re-invoked with the
        // marker env. It is a separate, dependency-free binary (see
        // the `[[bin]]` entry in Cargo.toml), so it runs on a host
        // without the app's sound library: `restore_library_path`
        // only touches the environment, which the helper prints.
        // This process's environment is never touched.
        if std::env::var_os("FLLM_TEST_CHILD_RESTORE").is_some() {
            restore_library_path();
            match std::env::var("LD_LIBRARY_PATH") {
                Ok(v) => println!("{v}"),
                Err(_) => println!("(none)"),
            }
            std::process::exit(0);
        }
        // The child is this test binary re-invoked with the marker
        // env (see run_child): it needs no sound library to print
        // its environment, because the marker branch above runs
        // before any test framework work and exits. The dynamic
        // loader still has to resolve this binary's libraries to
        // start it at all, which is why the run uses the standalone
        // helper binary when it exists and this re-invocation only
        // as the same-machine fallback.
        let (helper, helper_is_self) = helper_exe_or_self();
        let run_child = |ld: Option<&str>, ours: Option<&str>| -> String {
            let mut cmd = std::process::Command::new(&helper);
            if helper_is_self {
                cmd.arg("--exact");
                cmd.arg("tests::a_child_sees_the_users_library_path_not_the_appimages");
                cmd.arg("--nocapture");
            }
            cmd.env("FLLM_TEST_CHILD_RESTORE", "1");
            match ld { Some(v) => { cmd.env("LD_LIBRARY_PATH", v); } None => { cmd.env_remove("LD_LIBRARY_PATH"); } }
            match ours { Some(v) => { cmd.env("FLLM_APPIMAGE_LIB", v); } None => { cmd.env_remove("FLLM_APPIMAGE_LIB"); } }
            let out = cmd.output().unwrap();
            assert!(out.status.success(), "child ran: {}", String::from_utf8_lossy(&out.stderr));
            let text = String::from_utf8_lossy(&out.stdout);
            text.lines().find(|l| *l == "/home/user/lib" || *l == "/keep/me" || *l == "(none)").unwrap_or("").to_string()
        };
        assert_eq!(run_child(Some("/appimage/usr/lib:/home/user/lib"), Some("/home/user/lib")), "/home/user/lib");
        assert_eq!(run_child(Some("/appimage/usr/lib"), Some("")), "(none)");
        assert_eq!(run_child(Some("/keep/me"), None), "/keep/me");
    }

    /// The helper binary of this test: built by the same cargo run
    /// (the `[[bin]]` entry in Cargo.toml) into the target directory,
    /// beside the test binaries (`debug/`, and `debug/deps/` for the
    /// hashed test binary). Both places are tried; a missing helper
    /// is a build problem and says so by name instead of a bare
    /// "not found" from the spawn.
    fn helper_exe_or_self() -> (std::path::PathBuf, bool) {
        match find_helper() {
            Some(p) => (p, false),
            None => (std::env::current_exe().unwrap(), true),
        }
    }

    fn find_helper() -> Option<std::path::PathBuf> {
        let exe = std::env::current_exe().unwrap();
        let name = if cfg!(windows) { "fllm-libpath-helper.exe" } else { "fllm-libpath-helper" };
        let mut dir = exe.parent().map(|d| d.to_path_buf());
        for _ in 0..7 {
            let d = dir?;
            let c = d.join(name);
            if c.exists() {
                return Some(c);
            }
            dir = d.parent().map(|p| p.to_path_buf());
        }
        None
    }

}
