//! `lob oxarchive`: account usage, data pulls and verification.

use std::{
    env,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

use std::ops::Range;

use anyhow::{Context, bail};
use chrono::{DateTime, NaiveDate, NaiveTime};
use clap::{Args, Subcommand, ValueEnum};
use lob_forecasting_oxarchive::{
    Budget, Client, Credential, Dataset, Entry, Instrument, Plan, Store, pull,
    verify::{self, CheckpointStatus, FileStatus},
};

#[derive(Debug, Subcommand)]
pub(crate) enum Command {
    /// Show the credits used and left in the current billing period
    Usage,
    /// Download market data into the data tree and record it in manifests
    Pull(PullArgs),
    /// Check stored files against their manifests and replay the L4 book between checkpoints
    Verify(VerifyArgs),
}

#[derive(Debug, Args)]
struct TargetArgs {
    /// Venue symbol, such as BTC
    #[arg(long)]
    symbol: String,

    /// Datasets, comma-separated [default: all]
    #[arg(long, value_enum, value_delimiter = ',')]
    datasets: Vec<DatasetArg>,

    /// Start of the window in UTC, inclusive: RFC 3339 or YYYY-MM-DD
    #[arg(long, value_parser = parse_time_ms)]
    start: i64,

    /// End of the window in UTC, exclusive: RFC 3339 or YYYY-MM-DD
    #[arg(long, value_parser = parse_time_ms)]
    end: i64,

    /// Root of the data tree [default: $HOME/data]
    #[arg(long)]
    data_root: Option<PathBuf>,

    /// Root of the manifest tree
    #[arg(long, default_value = "data_manifests")]
    manifest_root: PathBuf,
}

#[derive(Debug, Args)]
pub(crate) struct PullArgs {
    #[command(flatten)]
    target: TargetArgs,

    /// Most credits the run may spend
    #[arg(long, required_unless_present = "dry_run")]
    max_credits: Option<u64>,

    /// Number of partitions downloaded at once, at most the plan's concurrent request limit
    #[arg(long, default_value_t = 3)]
    workers: usize,

    /// List the partitions without downloading anything
    #[arg(long)]
    dry_run: bool,
}

#[derive(Debug, Args)]
pub(crate) struct VerifyArgs {
    #[command(flatten)]
    target: TargetArgs,
}

#[derive(Debug)]
struct Target {
    store: Store,
    instrument: Instrument,
    datasets: Vec<Dataset>,
    window: Range<i64>,
}

impl TargetArgs {
    fn resolve(self) -> anyhow::Result<Target> {
        let data_root = match self.data_root {
            Some(data_root) => data_root,
            None => PathBuf::from(env::var_os("HOME").context("HOME is not set")?).join("data"),
        };
        let datasets = if self.datasets.is_empty() {
            Dataset::ALL.to_vec()
        } else {
            self.datasets.into_iter().map(Dataset::from).collect()
        };
        Ok(Target {
            store: Store {
                data_root,
                manifest_root: self.manifest_root,
            },
            instrument: Instrument::new(&self.symbol)?,
            datasets,
            window: self.start..self.end,
        })
    }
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
        Command::Verify(args) => run_verify(args),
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
    let Target {
        store,
        instrument,
        datasets,
        window,
    } = args.target.resolve()?;
    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .context("system clock is before 1970")?
        .as_millis();
    let now_ms = i64::try_from(now_ms).context("system clock is out of range")?;
    let plan =
        Plan::new(&store, instrument, &datasets, window, now_ms).context("cannot plan the pull")?;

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

fn run_verify(args: VerifyArgs) -> anyhow::Result<()> {
    let Target {
        store,
        instrument,
        datasets,
        window,
    } = args.target.resolve()?;
    let (mut intact, mut unrecorded, mut problems) = (0_u64, 0_u64, 0_u64);

    for (_, entry) in verify::recorded(&store, &instrument, &datasets, &window)? {
        let Some(entry) = entry else {
            unrecorded += 1;
            continue;
        };
        let problem = match verify::check_file(&store.data_root, &entry)? {
            FileStatus::Intact => {
                intact += 1;
                continue;
            }
            FileStatus::Missing => "missing",
            FileStatus::SizeDiffers => "size differs from the manifest",
            FileStatus::DigestDiffers => "SHA-256 differs from the manifest",
            FileStatus::RowCountDiffers => "row count differs from the manifest",
        };
        problems += 1;
        println!("  {}: {problem}", entry.path);
    }
    println!("files: {intact} intact, {problems} damaged, {unrecorded} partitions not recorded");

    if datasets.contains(&Dataset::L4Diffs) {
        let mut on_hour = |hour: &verify::HourReplay| {
            let checkpoint = match hour.checkpoint {
                CheckpointStatus::Absent => "no checkpoint".to_owned(),
                CheckpointStatus::Anchor => "checkpoint starts the replay".to_owned(),
                CheckpointStatus::Reproduced => "checkpoint reproduced".to_owned(),
                CheckpointStatus::Diverged(difference) => format!(
                    "checkpoint DIFFERS: {} missing, {} unexpected, {} changed, {} requeued",
                    difference.missing,
                    difference.unexpected,
                    difference.changed,
                    difference.requeued
                ),
            };
            let diverged = matches!(hour.checkpoint, CheckpointStatus::Diverged(_));
            if diverged || hour.out_of_order > 0 || hour.rejected > 0 {
                problems += 1;
            }
            println!(
                "  {}: {} diffs, {} out of order, {} refused, {checkpoint}",
                hour.partition.data_path(&instrument),
                hour.diffs,
                hour.out_of_order,
                hour.rejected
            );
        };
        verify::replay(&store.data_root, &instrument, &window, &mut on_hour)
            .context("cannot replay the L4 book")?;
    }

    if problems > 0 {
        bail!("{problems} problems found");
    }
    Ok(())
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
            crate::Command::Oxarchive(other) => panic!("parsed as {other:?}"),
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
            (args.target.start, args.target.end),
            (1_794_268_800_000, 1_794_355_200_000)
        );
        assert_eq!(args.max_credits, Some(500));
        assert_eq!(args.workers, 3);
        assert!(args.target.datasets.is_empty());
        assert!(!args.dry_run);
        assert_eq!(args.target.data_root, None);
        assert_eq!(args.target.manifest_root, PathBuf::from("data_manifests"));
    }

    #[rstest]
    fn test_datasets_are_comma_separated() {
        let extra = [
            "--start",
            "2026-11-10",
            "--end",
            "2026-11-11",
            "--dry-run",
            "--data-root",
            "/data",
            "--datasets",
            "l4-diffs,l4-checkpoints,open-interest",
        ];

        let target = pull_args(&extra).target.resolve().unwrap();

        assert_eq!(
            target.datasets,
            [
                Dataset::L4Diffs,
                Dataset::L4Checkpoints,
                Dataset::OpenInterest
            ]
        );
        assert_eq!(target.window, 1_794_268_800_000..1_794_355_200_000);
        assert_eq!(target.instrument.symbol(), "BTC");
    }

    #[rstest]
    fn test_verify_takes_the_same_target_as_pull() {
        let arguments = [
            "lob",
            "oxarchive",
            "verify",
            "--symbol",
            "BTC",
            "--start",
            "2026-11-10T15:00:00Z",
            "--end",
            "2026-11-10T17:00:00Z",
            "--data-root",
            "/data",
        ];

        let cli = Cli::try_parse_from(arguments).unwrap();

        let crate::Command::Oxarchive(Command::Verify(args)) = cli.command else {
            panic!("parsed as another command");
        };
        let target = args.target.resolve().unwrap();
        assert_eq!(target.datasets, Dataset::ALL);
        assert_eq!(target.window, 1_794_322_800_000..1_794_330_000_000);
        assert_eq!(target.store.data_root, PathBuf::from("/data"));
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
