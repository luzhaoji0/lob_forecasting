//! `lob`: command-line tool for vendor data and the arrays built from it.

#![deny(unsafe_code)]

mod oxarchive;
mod preprocess;

use std::{env, path::PathBuf, process::ExitCode};

use anyhow::{Context, bail};
use chrono::{DateTime, NaiveDate, NaiveTime};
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
    /// Arrays of events, features and targets built from stored market data
    #[command(subcommand)]
    Preprocess(preprocess::Command),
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
        Command::Preprocess(command) => preprocess::run(command),
    }
}

/// Returns the root of the data tree: `explicit`, or `$HOME/data` without one.
fn data_root(explicit: Option<PathBuf>) -> anyhow::Result<PathBuf> {
    match explicit {
        Some(data_root) => Ok(data_root),
        None => Ok(PathBuf::from(env::var_os("HOME").context("HOME is not set")?).join("data")),
    }
}

fn parse_time_ms(value: &str) -> Result<i64, String> {
    if let Ok(time) = DateTime::parse_from_rfc3339(value) {
        return Ok(time.timestamp_millis());
    }
    value
        .parse::<NaiveDate>()
        .map(|date| date.and_time(NaiveTime::MIN).and_utc().timestamp_millis())
        .map_err(|_| "expected RFC 3339 such as 2026-11-10T15:00:00Z, or YYYY-MM-DD".to_owned())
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

    #[rstest]
    #[case("2026-11-10T15:00:00Z", 1_794_322_800_000)]
    #[case("2026-11-10T16:00:00.250+01:00", 1_794_322_800_250)]
    #[case("2026-11-10", 1_794_268_800_000)]
    fn test_time_is_parsed_as_utc_milliseconds(#[case] value: &str, #[case] expected: i64) {
        assert_eq!(parse_time_ms(value), Ok(expected));
    }

    #[rstest]
    #[case("2026-11-10 15:00")]
    #[case("1794322800000")]
    #[case("")]
    fn test_other_time_formats_are_rejected(#[case] value: &str) {
        assert!(parse_time_ms(value).is_err());
    }

    #[rstest]
    fn test_explicit_data_root_is_kept() {
        let root = data_root(Some(PathBuf::from("/data"))).unwrap();

        assert_eq!(root, PathBuf::from("/data"));
    }
}
