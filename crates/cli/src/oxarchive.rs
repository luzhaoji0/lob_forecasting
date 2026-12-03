//! `lob oxarchive`: account usage and data pulls.

use std::{
    env,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::Context;
use chrono::{DateTime, NaiveDate, NaiveTime};
use clap::{Args, Subcommand, ValueEnum};
use lob_forecasting_oxarchive::{
    Budget, Client, Credential, Dataset, Entry, Instrument, Plan, Store, pull,
};

#[derive(Debug, Subcommand)]
pub(crate) enum Command {
    /// Show the credits used and left in the current billing period
    Usage,
    /// Download market data into the data tree and record it in manifests
    Pull(PullArgs),
}

#[derive(Debug, Args)]
pub(crate) struct PullArgs {
    /// Venue symbol, such as BTC
    #[arg(long)]
    symbol: String,

    /// Datasets to download, comma-separated [default: all]
    #[arg(long, value_enum, value_delimiter = ',')]
    datasets: Vec<DatasetArg>,

    /// Start of the window in UTC, inclusive: RFC 3339 or YYYY-MM-DD
    #[arg(long, value_parser = parse_time_ms)]
    start: i64,

    /// End of the window in UTC, exclusive: RFC 3339 or YYYY-MM-DD
    #[arg(long, value_parser = parse_time_ms)]
    end: i64,

    /// Most credits the run may spend
    #[arg(long, required_unless_present = "dry_run")]
    max_credits: Option<u64>,

    /// Number of partitions downloaded at once, at most the plan's concurrent request limit
    #[arg(long, default_value_t = 3)]
    workers: usize,

    /// List the partitions without downloading anything
    #[arg(long)]
    dry_run: bool,

    /// Root of the data tree [default: $HOME/data]
    #[arg(long)]
    data_root: Option<PathBuf>,

    /// Root of the manifest tree
    #[arg(long, default_value = "data_manifests")]
    manifest_root: PathBuf,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum DatasetArg {
    L4Diffs,
    L4Checkpoints,
    Trades,
    Funding,
    OpenInterest,
}

impl From<DatasetArg> for Dataset {
    fn from(dataset: DatasetArg) -> Self {
        match dataset {
            DatasetArg::L4Diffs => Self::L4Diffs,
            DatasetArg::L4Checkpoints => Self::L4Checkpoints,
            DatasetArg::Trades => Self::Trades,
            DatasetArg::Funding => Self::Funding,
            DatasetArg::OpenInterest => Self::OpenInterest,
        }
    }
}

pub(crate) fn run(command: Command) -> anyhow::Result<()> {
    match command {
        Command::Usage => usage(),
        Command::Pull(args) => run_pull(args),
    }
}

fn client() -> anyhow::Result<Client> {
    Ok(Client::new(Credential::from_env()?))
}

fn usage() -> anyhow::Result<()> {
    let usage = client()?.usage().context("cannot read account usage")?;
    println!(
        "{}: {} of {} credits used, {} left, {} requests, {} requests/s allowed",
        usage.period_month,
        usage.credits_used,
        usage.credits_limit,
        usage.credits_remaining,
        usage.total_requests,
        usage.rps_limit
    );
    Ok(())
}

fn run_pull(args: PullArgs) -> anyhow::Result<()> {
    let store = Store {
        data_root: match args.data_root {
            Some(data_root) => data_root,
            None => PathBuf::from(env::var_os("HOME").context("HOME is not set")?).join("data"),
        },
        manifest_root: args.manifest_root,
    };
    let datasets: Vec<Dataset> = if args.datasets.is_empty() {
        Dataset::ALL.to_vec()
    } else {
        args.datasets.into_iter().map(Dataset::from).collect()
    };
    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .context("system clock is before 1970")?
        .as_millis();
    let now_ms = i64::try_from(now_ms).context("system clock is out of range")?;
    let instrument = Instrument::new(&args.symbol)?;
    let plan = Plan::new(&store, instrument, &datasets, args.start..args.end, now_ms)
        .context("cannot plan the pull")?;

    println!(
        "{} to download, {} already stored, under {}",
        plan.pending().len(),
        plan.stored().len(),
        store.data_root.display()
    );
    let Some(max_credits) = args.max_credits.filter(|_| !args.dry_run) else {
        for partition in plan.pending() {
            println!("  {}", partition.data_path(plan.instrument()));
        }
        return Ok(());
    };

    let client = client()?;
    let budget = Budget::new(max_credits);
    let mut totals = Totals::default();
    let mut on_stored = |entry: &Entry| {
        totals.add(entry);
        println!(
            "  {}: {} rows, {} bytes, {} pages, {} credits",
            entry.path, entry.rows, entry.bytes, entry.pages, entry.credits
        );
    };
    let result = pull::run(&client, &store, plan, &budget, args.workers, &mut on_stored);
    println!(
        "{} files, {} rows, {} bytes stored; {} of {max_credits} credits spent",
        totals.files,
        totals.rows,
        totals.bytes,
        budget.spent()
    );
    result.context("pull stopped early; run the same command again to resume")
}

#[derive(Debug, Default)]
struct Totals {
    files: u64,
    rows: u64,
    bytes: u64,
}

impl Totals {
    fn add(&mut self, entry: &Entry) {
        self.files += 1;
        self.rows += entry.rows;
        self.bytes += entry.bytes;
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

#[cfg(test)]
mod tests {
    use clap::Parser;
    use rstest::rstest;

    use super::*;
    use crate::Cli;

    fn parse(extra: &[&str]) -> Result<Cli, clap::Error> {
        let base = ["lob", "oxarchive", "pull", "--symbol", "BTC"];
        Cli::try_parse_from(base.iter().chain(extra))
    }

    fn pull_args(extra: &[&str]) -> PullArgs {
        match parse(extra).unwrap().command {
            crate::Command::Oxarchive(Command::Pull(args)) => args,
            crate::Command::Oxarchive(Command::Usage) => panic!("parsed as usage"),
        }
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
    fn test_pull_defaults() {
        let window = [
            "--start",
            "2026-11-10",
            "--end",
            "2026-11-11",
            "--max-credits",
            "500",
        ];

        let args = pull_args(&window);

        assert_eq!(
            (args.start, args.end),
            (1_794_268_800_000, 1_794_355_200_000)
        );
        assert_eq!(args.max_credits, Some(500));
        assert_eq!(args.workers, 3);
        assert!(args.datasets.is_empty());
        assert!(!args.dry_run);
        assert_eq!(args.data_root, None);
        assert_eq!(args.manifest_root, PathBuf::from("data_manifests"));
    }

    #[rstest]
    fn test_datasets_are_comma_separated() {
        let extra = [
            "--start",
            "2026-11-10",
            "--end",
            "2026-11-11",
            "--dry-run",
            "--datasets",
            "l4-diffs,l4-checkpoints,open-interest",
        ];

        let args = pull_args(&extra);

        let datasets: Vec<Dataset> = args.datasets.into_iter().map(Dataset::from).collect();
        assert_eq!(
            datasets,
            [
                Dataset::L4Diffs,
                Dataset::L4Checkpoints,
                Dataset::OpenInterest
            ]
        );
    }

    #[rstest]
    fn test_credit_cap_is_required_unless_dry_run() {
        let window = ["--start", "2026-11-10", "--end", "2026-11-11"];

        let without_cap = parse(&window);
        let dry_run = pull_args(&[window.as_slice(), &["--dry-run"]].concat());

        assert!(without_cap.is_err());
        assert_eq!(dry_run.max_credits, None);
    }
}
