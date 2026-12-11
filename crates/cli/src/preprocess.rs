//! `lob preprocess`: arrays of events, features and targets built from stored market data.

use std::{
    fs, io,
    num::{NonZeroU32, NonZeroUsize},
    path::{Path, PathBuf},
    thread,
    time::Instant,
};

use anyhow::Context;
use chrono::DateTime;
use clap::{Args, Subcommand};
use lob_forecasting_oxarchive::Instrument;
use lob_forecasting_preprocess::{
    BuildStore, Category, Grid, HourReport, Outcome, Request, Summary,
};

use crate::{data_root, parse_time_ms};

#[derive(Debug, Subcommand)]
pub(crate) enum Command {
    /// Build the event arrays
    Events(BuildArgs),
    /// Build the feature arrays
    Features(BuildArgs),
    /// Build the target arrays
    Targets(BuildArgs),
    /// Build events, features and targets from one replay of each hour
    All(BuildArgs),
    /// List the builds on disk, oldest first
    List(ListArgs),
}

#[derive(Debug, Args)]
pub(crate) struct BuildArgs {
    /// Venue symbol, such as BTC
    #[arg(long)]
    symbol: String,

    /// Smallest price increment of the instrument
    #[arg(long)]
    tick: f64,

    /// Largest distance from the best price of its side, in ticks, at which an event is
    /// recorded
    #[arg(long)]
    max_depth_ticks: u32,

    /// Recorded events per row of features
    #[arg(long)]
    feature_stride: NonZeroU32,

    /// Recorded events per row of targets
    #[arg(long)]
    target_stride: NonZeroU32,

    /// Start of the window in UTC, inclusive: RFC 3339 or YYYY-MM-DD
    #[arg(long, value_parser = parse_time_ms)]
    start: i64,

    /// End of the window in UTC, exclusive: RFC 3339 or YYYY-MM-DD
    #[arg(long, value_parser = parse_time_ms)]
    end: i64,

    /// Root of the data tree [default: $HOME/data]
    #[arg(long)]
    data_root: Option<PathBuf>,

    /// Root of the built arrays
    #[arg(long, default_value = "data/preprocessed")]
    preprocessed_root: PathBuf,

    /// Hours built at once [default: the number of processors]
    #[arg(long)]
    jobs: Option<NonZeroUsize>,

    /// Remove the directories of these builds first; only the hours of this run are built again
    #[arg(long)]
    force: bool,
}

#[derive(Debug, Args)]
pub(crate) struct ListArgs {
    /// Root of the built arrays
    #[arg(long, default_value = "data/preprocessed")]
    preprocessed_root: PathBuf,
}

pub(crate) fn run(command: Command) -> anyhow::Result<()> {
    match command {
        Command::Events(args) => run_build(args, &[Category::Events]),
        Command::Features(args) => run_build(args, &[Category::Features]),
        Command::Targets(args) => run_build(args, &[Category::Targets]),
        Command::All(args) => run_build(args, &Category::ALL),
        Command::List(args) => list(&args),
    }
}

fn run_build(args: BuildArgs, categories: &[Category]) -> anyhow::Result<()> {
    let started = Instant::now();
    let on_hour = |report: &HourReport| {
        if let Some(line) = hour_line(report) {
            println!("  {line}");
        }
    };
    let summary = build(args, categories, &on_hour)?;

    for build in &summary.builds {
        let totals = Totals::of(&summary, build.category);
        println!(
            "{}: {} hours built with {} rows, {} already built, {} without data, in {}",
            build.category.as_str(),
            totals.built,
            totals.rows,
            totals.existing,
            totals.missing,
            build.dir.display()
        );
        for hash in &build.evicted {
            println!("  removed the older build {hash}");
        }
    }
    println!("{:.1} s", started.elapsed().as_secs_f64());
    Ok(())
}

fn build(
    args: BuildArgs,
    categories: &[Category],
    on_hour: &(dyn Fn(&HourReport) + Sync),
) -> anyhow::Result<Summary> {
    let instrument = Instrument::new(&args.symbol)?;
    let data_root = data_root(args.data_root)?;
    let jobs = match args.jobs {
        Some(jobs) => jobs.get(),
        None => thread::available_parallelism().map_or(1, NonZeroUsize::get),
    };
    let request = Request {
        data_root: &data_root,
        store: &BuildStore::new(&args.preprocessed_root),
        instrument: &instrument,
        tick: args.tick,
        grid: Grid {
            max_depth_ticks: args.max_depth_ticks,
            feature_stride: args.feature_stride,
            target_stride: args.target_stride,
        },
        categories,
        window: args.start..args.end,
        force: args.force,
        jobs,
        keep: 3,
    };
    lob_forecasting_preprocess::run(&request, on_hour)
        .context("build stopped; hours already written are kept and skipped by the next run")
}

/// Returns the line printed for an array that was written; `None` for any other outcome.
fn hour_line(report: &HourReport) -> Option<String> {
    let Outcome::Built {
        rows,
        unanchored,
        rejected,
    } = report.outcome
    else {
        return None;
    };
    let hour = DateTime::from_timestamp_millis(report.start_ms)?.format("%Y-%m-%d/%H");
    let mut line = format!("{} {hour}: {rows} rows", report.category.as_str());
    if unanchored > 0 {
        line += &format!(", {unanchored} diffs before the first checkpoint left out");
    }
    if rejected > 0 {
        line += &format!(", {rejected} diffs refused");
    }
    Some(line)
}

/// Hours of one category in a run, by outcome.
#[derive(Debug, Default, PartialEq, Eq)]
struct Totals {
    built: usize,
    rows: usize,
    existing: usize,
    missing: usize,
}

impl Totals {
    fn of(summary: &Summary, category: Category) -> Self {
        let mut totals = Self::default();
        let hours = summary.hours.iter();
        for report in hours.filter(|report| report.category == category) {
            match report.outcome {
                Outcome::Built { rows, .. } => {
                    totals.built += 1;
                    totals.rows += rows;
                }
                Outcome::Exists => totals.existing += 1,
                Outcome::NoSource => totals.missing += 1,
            }
        }
        totals
    }
}

fn list(args: &ListArgs) -> anyhow::Result<()> {
    let store = BuildStore::new(&args.preprocessed_root);
    for category in Category::ALL {
        let builds = store.list(category).context("cannot list the builds")?;
        for build in builds {
            let dir = args
                .preprocessed_root
                .join(category.as_str())
                .join(&build.hash);
            let hours =
                hour_files(&dir).with_context(|| format!("cannot list {}", dir.display()))?;
            println!("{}: {hours} hours", dir.display());
        }
    }
    Ok(())
}

/// Returns the number of hour arrays in the day directories of the build directory `dir`.
fn hour_files(dir: &Path) -> io::Result<usize> {
    let mut hours = 0;
    for day in fs::read_dir(dir)? {
        let day = day?.path();
        if !day.is_dir() {
            continue;
        }
        for file in fs::read_dir(day)? {
            if file?.path().extension().is_some_and(|ext| ext == "npy") {
                hours += 1;
            }
        }
    }
    Ok(hours)
}

#[cfg(test)]
mod tests {
    use clap::Parser;
    use rstest::rstest;
    use tempfile::TempDir;

    use super::*;
    use crate::Cli;

    fn command(arguments: &[&str]) -> Command {
        let base = ["lob", "preprocess"];
        match Cli::try_parse_from(base.iter().chain(arguments))
            .unwrap()
            .command
        {
            crate::Command::Preprocess(command) => command,
            other @ crate::Command::Oxarchive(_) => panic!("parsed as {other:?}"),
        }
    }

    /// The arguments a build cannot leave out, over two hours without stored data.
    const REQUIRED: [[&str; 2]; 7] = [
        ["--symbol", "BTC"],
        ["--tick", "0.5"],
        ["--max-depth-ticks", "20"],
        ["--feature-stride", "5"],
        ["--target-stride", "1"],
        ["--start", "2026-11-10T15:00:00Z"],
        ["--end", "2026-11-10T17:00:00Z"],
    ];

    /// The command line of a build of every category: the required arguments without
    /// `left_out`, then `extra`.
    fn build_all(extra: &[&'static str], left_out: Option<&str>) -> Vec<&'static str> {
        let kept = REQUIRED.iter().filter(|[flag, _]| Some(*flag) != left_out);
        let mut arguments = vec!["lob", "preprocess", "all"];
        arguments.extend(kept.flatten());
        arguments.extend(extra);
        arguments
    }

    /// Arguments of a build over two hours without stored data, into `dir`.
    fn build_args(dir: &TempDir, category: &str) -> BuildArgs {
        let (data, preprocessed) = (dir.path().join("data"), dir.path().join("preprocessed"));
        let roots = [
            "--data-root",
            data.to_str().unwrap(),
            "--preprocessed-root",
            preprocessed.to_str().unwrap(),
        ];
        let arguments = [&[category], REQUIRED.as_flattened(), &roots].concat();
        match command(&arguments) {
            Command::Events(args)
            | Command::Features(args)
            | Command::Targets(args)
            | Command::All(args) => args,
            Command::List(args) => panic!("parsed as {args:?}"),
        }
    }

    fn report(category: Category, outcome: Outcome) -> HourReport {
        HourReport {
            start_ms: 1_794_322_800_000,
            category,
            outcome,
        }
    }

    fn built(rows: usize, unanchored: u64, rejected: u64) -> Outcome {
        Outcome::Built {
            rows,
            unanchored,
            rejected,
        }
    }

    #[rstest]
    fn test_build_defaults() {
        let arguments = [&["events"], REQUIRED.as_flattened()].concat();

        let Command::Events(args) = command(&arguments) else {
            panic!("parsed as another command");
        };

        assert_eq!(args.symbol, "BTC");
        assert_eq!(args.tick, 0.5);
        assert_eq!(args.max_depth_ticks, 20);
        assert_eq!(
            (args.feature_stride.get(), args.target_stride.get()),
            (5, 1)
        );
        assert_eq!(
            (args.start, args.end),
            (1_794_322_800_000, 1_794_330_000_000)
        );
        assert_eq!(args.data_root, None);
        assert_eq!(args.preprocessed_root, PathBuf::from("data/preprocessed"));
        assert_eq!(args.jobs, None);
        assert!(!args.force);
    }

    #[rstest]
    #[case("--jobs", "0")]
    #[case("--start", "yesterday")]
    #[case("--feature-stride", "0")]
    #[case("--target-stride", "0")]
    #[case("--max-depth-ticks", "1.5")]
    #[case("--tick", "one")]
    fn test_arguments_outside_their_range_are_refused(
        #[case] flag: &'static str,
        #[case] value: &'static str,
    ) {
        let accepted = Cli::try_parse_from(build_all(&["--jobs", "2"], None));

        let parsed = Cli::try_parse_from(build_all(&[flag, value], Some(flag)));

        assert!(accepted.is_ok());
        assert!(parsed.is_err());
    }

    #[rstest]
    fn test_build_without_one_of_its_required_arguments_is_refused() {
        for [flag, _] in REQUIRED {
            let parsed = Cli::try_parse_from(build_all(&[], Some(flag)));

            assert!(parsed.is_err(), "{flag}");
        }
    }

    #[rstest]
    fn test_window_without_data_creates_no_build(dir: TempDir) {
        let args = build_args(&dir, "all");
        let preprocessed = args.preprocessed_root.clone();

        let summary = build(args, &Category::ALL, &|_| {}).unwrap();

        let categories: Vec<_> = summary.builds.iter().map(|build| build.category).collect();
        assert_eq!(categories, Category::ALL);
        for build in &summary.builds {
            assert!(build.dir.starts_with(&preprocessed));
            assert!(!build.dir.exists());
            let missing = Totals {
                missing: 2,
                ..Totals::default()
            };
            assert_eq!(Totals::of(&summary, build.category), missing);
        }
    }

    #[rstest]
    fn test_single_category_command_builds_only_that_category(dir: TempDir) {
        let args = build_args(&dir, "targets");
        let preprocessed = args.preprocessed_root.clone();

        let summary = build(args, &[Category::Targets], &|_| {}).unwrap();

        assert_eq!(summary.builds.len(), 1);
        assert_eq!(summary.builds[0].category, Category::Targets);
        assert!(
            summary.builds[0]
                .dir
                .starts_with(preprocessed.join("targets"))
        );
    }

    #[rstest]
    fn test_symbol_that_names_no_instrument_is_an_error_before_writing(dir: TempDir) {
        let mut args = build_args(&dir, "events");
        args.symbol = "BTC-USD".to_owned();
        let preprocessed = args.preprocessed_root.clone();

        let error = build(args, &[Category::Events], &|_| {}).unwrap_err();

        let message = "symbol \"BTC-USD\" is empty or has a character";
        assert!(error.to_string().starts_with(message), "{error}");
        assert!(!preprocessed.exists());
    }

    #[rstest]
    fn test_tick_of_zero_is_an_error_before_writing(dir: TempDir) {
        let mut args = build_args(&dir, "events");
        args.tick = 0.0;
        let preprocessed = args.preprocessed_root.clone();

        let error = build(args, &[Category::Events], &|_| {}).unwrap_err();

        let message = format!("{error:#}");
        assert!(
            message.ends_with("tick must be a positive number, not 0"),
            "{message}"
        );
        assert!(!preprocessed.exists());
    }

    #[rstest]
    #[case(built(120, 0, 0), Some("features 2026-11-10/15: 120 rows"))]
    #[case(
        built(7, 3, 0),
        Some("features 2026-11-10/15: 7 rows, 3 diffs before the first checkpoint left out")
    )]
    #[case(
        built(7, 3, 2),
        Some(
            "features 2026-11-10/15: 7 rows, 3 diffs before the first checkpoint left out, 2 \
             diffs refused"
        )
    )]
    #[case(Outcome::Exists, None)]
    #[case(Outcome::NoSource, None)]
    fn test_only_a_written_hour_has_a_line(#[case] outcome: Outcome, #[case] line: Option<&str>) {
        let report = report(Category::Features, outcome);

        assert_eq!(hour_line(&report).as_deref(), line);
    }

    #[rstest]
    fn test_totals_count_the_hours_of_one_category() {
        let summary = Summary {
            builds: Vec::new(),
            hours: vec![
                report(Category::Events, built(10, 0, 0)),
                report(Category::Events, built(5, 1, 0)),
                report(Category::Events, Outcome::Exists),
                report(Category::Events, Outcome::NoSource),
                report(Category::Targets, built(2, 0, 0)),
            ],
        };

        let events = Totals {
            built: 2,
            rows: 15,
            existing: 1,
            missing: 1,
        };
        assert_eq!(Totals::of(&summary, Category::Events), events);
        assert_eq!(Totals::of(&summary, Category::Features), Totals::default());
    }

    #[rstest]
    fn test_hour_files_are_counted_across_days(dir: TempDir) {
        for file in [
            "2026-11-10/22.npy",
            "2026-11-10/23.npy",
            "2026-11-11/00.npy",
        ] {
            let path = dir.path().join(file);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, "").unwrap();
        }
        fs::write(dir.path().join("config.json"), "{}").unwrap();
        fs::write(dir.path().join("2026-11-11/.00.npy.tmp"), "").unwrap();

        assert_eq!(hour_files(dir.path()).unwrap(), 3);
    }

    #[rstest]
    fn test_listing_a_root_without_builds_succeeds(dir: TempDir) {
        let args = ListArgs {
            preprocessed_root: dir.path().join("preprocessed"),
        };

        list(&args).unwrap();
    }

    #[rstest::fixture]
    fn dir() -> TempDir {
        TempDir::new().unwrap()
    }
}
