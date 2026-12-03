//! `lob`: command-line tool for vendor data.

#![deny(unsafe_code)]

mod oxarchive;

use std::process::ExitCode;

use anyhow::{Context, bail};
use clap::{Parser, Subcommand};

#[derive(Debug, Parser)]
#[command(name = "lob", version, about = "Data tooling for LOB forecasting")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// 0xArchive: historical Hyperliquid market data
    #[command(subcommand)]
    Oxarchive(oxarchive::Command),
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> anyhow::Result<()> {
    load_env()?;
    match cli.command {
        Command::Oxarchive(command) => oxarchive::run(command),
    }
}

/// Loads `.env` from the working directory or one of its parents, if there is one.
fn load_env() -> anyhow::Result<()> {
    match dotenvy::dotenv() {
        Ok(_) => Ok(()),
        Err(e) if e.not_found() => Ok(()),
        Err(dotenvy::Error::Io(e)) => Err(e).context("cannot read .env"),

        // A parse error quotes the offending line, which may hold a secret
        Err(_) => bail!("cannot parse .env"),
    }
}

#[cfg(test)]
mod tests {
    use clap::CommandFactory;
    use rstest::rstest;

    use super::*;

    #[rstest]
    fn test_command_definition_is_consistent() {
        Cli::command().debug_assert();
    }
}
