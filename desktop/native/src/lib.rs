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
pub mod code;
pub mod create;
pub mod engine_settings;
pub mod gpucheck;
pub mod hero;
pub mod md;
pub mod npu;
pub mod models;
pub mod palette;
pub mod prompts;
pub mod providers;
pub mod connect;
pub mod mcp;
pub mod runtime;
pub mod agents;
pub mod autoapprove;
pub mod commands;
pub mod review;
pub mod specs;
pub mod browser;
pub mod generalcards;
pub mod modeldetails;
pub mod modelpicker;
pub mod clipboard_image;
pub mod instance;
pub mod pastsearch;
pub mod selfupdate;
pub mod updates;
pub mod sessions;
pub mod browsercards;
pub mod desktop;
pub mod desktopcards;
pub mod shell;
pub mod computer;
pub mod jobs;
pub mod learn;
pub mod toolcard;
pub mod learncards;
pub mod loopguard;
pub mod subagents;
pub mod hooks;
pub mod plugins;
pub mod settingssearch;
pub mod skills;
pub mod search;
pub mod localapi;
pub mod memory;
pub mod promptlib;
pub mod speech;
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

/// Starts the window.
pub fn run() -> iced::Result {
    app::run()
}
