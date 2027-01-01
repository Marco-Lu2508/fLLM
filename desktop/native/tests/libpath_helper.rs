//! Test helper for `a_child_sees_the_users_library_path_not_the_appimages`
//! in lib.rs: restores the user's library path exactly like the app
//! does at startup and prints the result. It links nothing of the
//! app (no sound library, no GUI), so the test runs on a host where
//! the app binary itself cannot start. Built only for the tests,
//! never packaged (see the `[[bin]]` entry in Cargo.toml).

fn restore_library_path() {
    if let Ok(ours) = std::env::var("FLLM_APPIMAGE_LIB") {
        if ours.is_empty() {
            std::env::remove_var("LD_LIBRARY_PATH");
        } else {
            std::env::set_var("LD_LIBRARY_PATH", ours);
        }
        std::env::remove_var("FLLM_APPIMAGE_LIB");
    }
}

fn main() {
    restore_library_path();
    match std::env::var("LD_LIBRARY_PATH") {
        Ok(v) => println!("{v}"),
        Err(_) => println!("(none)"),
    }
}
