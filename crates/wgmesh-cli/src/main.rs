//! `wgmesh` command line interface.
//!
//! Provides mesh inspection, ordered cleanup stages and QEM simplification,
//! with global backend selection, JSON reporting and an explicit unsupported
//! stub for the remaining bench command.

#![forbid(unsafe_code)]

mod cli;

use std::process::ExitCode;

fn main() -> ExitCode {
    let parsed = cli::Cli::parse_and_validate();
    match cli::run(parsed) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            let message = error.to_string().replace(['\r', '\n'], " ");
            eprintln!("{message}");
            ExitCode::from(1)
        }
    }
}
