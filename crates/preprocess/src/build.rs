//! Builds the arrays of every hour of a time window.

use std::{
    ops::Range,
    panic,
    path::{Path, PathBuf},
    sync::{
        Mutex, PoisonError,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread,
};

use chrono::{DateTime, Utc};
use lob_forecasting_oxarchive::{Dataset, Instrument, Partition};

use crate::{
    error::Error,
    events::{self, Field},
    npy::{Column, Records},
    spec::{Category, Grid, Spec},
    store::{self, BuildStore},
    stream::{HourStream, Phase, Step},
};

/// What to build, from which data, into which store.
#[derive(Clone, Debug)]
pub struct Request<'a> {
    /// Root of the vendor data tree.
    pub data_root: &'a Path,
    /// Where the builds are kept.
    pub store: &'a BuildStore,
    /// What to compute.
    pub spec: &'a Spec,
    /// Hours to build: every hour that overlaps this half-open range of Unix milliseconds.
    pub window: Range<i64>,
    /// Removes the existing build first, so that every hour is built again.
    pub force: bool,
    /// Hours built at the same time; at least one.
    pub jobs: usize,
    /// Builds kept per category; the oldest beyond that are removed once an hour is written.
    pub keep: usize,
    /// Revision of the code, recorded in the configuration of a build it creates.
    pub code_revision: Option<&'a str>,
    /// Creation time recorded in the configuration of a build it creates.
    pub now: DateTime<Utc>,
}

/// What happened to the array of one hour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// The array was written.
    Built {
        /// Rows of the array.
        rows: usize,
        /// Diffs of the hour that come before the first checkpoint and are not in the array.
        unanchored: u64,
        /// Diffs the replayed book refused, in the hour or the hour before it.
        rejected: u64,
    },
    /// The array was there already and was left as it is.
    Exists,
    /// The hour has no diff file.
    NoSource,
}

/// Outcome of one hour of one category.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HourReport {
    /// First millisecond of the hour.
    pub start_ms: i64,
    /// Category of the array.
    pub category: Category,
    /// What happened to the array.
    pub outcome: Outcome,
}

/// Result of a [`run`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Summary {
    /// Directory of the build.
    pub dir: PathBuf,
    /// Names of the build directories removed to stay within [`Request::keep`].
    pub evicted: Vec<String>,
    /// One report per hour, in time order.
    pub hours: Vec<HourReport>,
}

/// Builds the events array of every hour of the window that does not have one yet.
///
/// Each hour is replayed on its own, after the hour before it, from the first stored checkpoint
/// of the two. `on_hour` is called as each hour completes, from the thread that built it.
///
/// # Errors
///
/// Returns an error if the spec names an unknown source or field, the build directory holds
/// another build or other columns, or a file cannot be read or written. Hours completed before
/// the error stay on disk.
pub fn run(
    request: &Request<'_>,
    on_hour: &(dyn Fn(&HourReport) + Sync),
) -> Result<Summary, Error> {
    let spec = request.spec;
    let instrument = instrument(&spec.source)?;
    let build = spec.build(Category::Events);
    let columns = columns(&fields(spec)?);

    // Refuses columns that cannot form an array before anything is written
    Records::new(&columns)?;
    if request.force {
        request.store.remove(&build)?;
    }
    let dir = request
        .store
        .open(&build, &columns, request.code_revision, request.now)?;

    let hours = Partition::covering(Dataset::L4Diffs, &request.window)?;
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let evicted: Mutex<Option<Vec<String>>> = Mutex::new(None);
    let worker = || -> Result<Vec<HourReport>, Error> {
        let mut reports = Vec::new();
        while !failed.load(Ordering::Relaxed) {
            let Some(hour) = hours.get(next.fetch_add(1, Ordering::Relaxed)) else {
                break;
            };
            let built = build_hour(request, &instrument, &columns, &dir, hour.start_ms()).and_then(
                |outcome| {
                    let mut evicted = evicted.lock().unwrap_or_else(PoisonError::into_inner);
                    if matches!(outcome, Outcome::Built { .. }) && evicted.is_none() {
                        *evicted = Some(request.store.evict(&build, request.keep)?);
                    }
                    Ok(outcome)
                },
            );
            let outcome = built.inspect_err(|_| failed.store(true, Ordering::Relaxed))?;
            let report = HourReport {
                start_ms: hour.start_ms(),
                category: Category::Events,
                outcome,
            };
            on_hour(&report);
            reports.push(report);
        }
        Ok(reports)
    };
    let results: Vec<_> = thread::scope(|scope| {
        #[expect(
            clippy::needless_collect,
            reason = "every worker is spawned before the first is joined"
        )]
        let workers: Vec<_> = (0..request.jobs.max(1))
            .map(|_| scope.spawn(worker))
            .collect();
        let join = |worker: thread::ScopedJoinHandle<'_, _>| {
            worker
                .join()
                .unwrap_or_else(|payload| panic::resume_unwind(payload))
        };
        workers.into_iter().map(join).collect()
    });

    let mut hours = Vec::new();
    for reports in results {
        hours.extend(reports?);
    }
    hours.sort_by_key(|report| report.start_ms);
    let evicted = evicted.into_inner().unwrap_or_else(PoisonError::into_inner);
    Ok(Summary {
        dir,
        evicted: evicted.unwrap_or_default(),
        hours,
    })
}

fn build_hour(
    request: &Request<'_>,
    instrument: &Instrument,
    columns: &[Column],
    dir: &Path,
    start_ms: i64,
) -> Result<Outcome, Error> {
    let start = DateTime::from_timestamp_millis(start_ms)
        .ok_or(lob_forecasting_oxarchive::Error::InvalidTime(start_ms))?;
    let path = store::hour_path(dir, start);
    if path.is_file() {
        return Ok(Outcome::Exists);
    }
    let Some(mut stream) = HourStream::open(request.data_root, instrument, start_ms)? else {
        return Ok(Outcome::NoSource);
    };
    let recorded = Recorded::new(&request.spec.grid, request.spec.tick);
    let mut fields = fields(request.spec)?;
    let mut records = Records::new(columns)?;

    // Fields see the events of the hour before, so their running state is current when the
    // hour starts, but those rows are not kept.
    let mut warmup = Records::new(columns)?;
    while let Some(step) = stream.next_step()? {
        if !recorded.holds(&step) {
            continue;
        }
        let records = match step.phase {
            Phase::Hour => &mut records,
            Phase::Warmup => {
                warmup.clear();
                &mut warmup
            }
        };
        records.push(|row| {
            for field in &mut fields {
                field.write(&step, row);
            }
        });
    }
    store::save(&records, &path)?;
    let skipped = stream.skipped();
    Ok(Outcome::Built {
        rows: records.rows(),
        unanchored: skipped.unanchored,
        rejected: skipped.rejected,
    })
}

/// The events an events array holds, which are also the events a grid counts.
struct Recorded {
    max_depth: Option<f64>,
}

impl Recorded {
    fn new(grid: &Grid, tick: f64) -> Self {
        // Half a tick of slack absorbs the rounding of a price difference
        let max_depth = grid
            .max_depth_ticks
            .map(|ticks| (f64::from(ticks) + 0.5) * tick);
        Self { max_depth }
    }

    fn holds(&self, step: &Step) -> bool {
        match (self.max_depth, step.depth()) {
            (Some(max_depth), Some(depth)) => depth <= max_depth,
            _ => true,
        }
    }
}

fn fields(spec: &Spec) -> Result<Vec<Box<dyn Field>>, Error> {
    let fields = spec.events.fields.iter();
    fields
        .map(|definition| events::field(definition, spec.tick))
        .collect()
}

fn columns(fields: &[Box<dyn Field>]) -> Vec<Column> {
    fields.iter().flat_map(|field| field.columns()).collect()
}

/// Returns the stored instrument whose directory under the data root is `source`.
fn instrument(source: &str) -> Result<Instrument, Error> {
    let unknown = || Error::InvalidSpec(format!("source {source} is not a stored instrument"));
    let symbol = source
        .rsplit('/')
        .next()
        .and_then(|dir| dir.strip_suffix("-USD"))
        .ok_or_else(unknown)?;
    Instrument::new(symbol)
        .ok()
        .filter(|instrument| instrument.dir() == source)
        .ok_or_else(unknown)
}

#[cfg(test)]
mod tests {
    use std::{fs, sync::Mutex};

    use chrono::TimeZone;
    use lob_forecasting_oxarchive::layout::HOUR_MS;
    use rstest::{fixture, rstest};
    use tempfile::TempDir;

    use super::*;
    use crate::stream::testing::{
        HOUR_MS_15, NEW, diff, order, store_checkpoint, store_diffs, store_two_hours,
    };

    const SPEC: &str = r#"{
        "source": "0xarchive/hyperliquid/perp/BTC-USD",
        "tick": 1.0,
        "grid": { "max_depth_ticks": 20, "stride": 5 },
        "events": {
            "fields": ["row", "kind", "side", "depth", "size", "gap_ms", "mid_change", "at_best"]
        },
        "features": [],
        "target": "mid_change"
    }"#;

    type Event = (u32, u8, i8, f32, f32, f32, f32, u8);

    #[fixture]
    fn dir() -> TempDir {
        tempfile::tempdir().unwrap()
    }

    fn spec(text: &str) -> Spec {
        Spec::parse(text, Path::new("spec.json")).unwrap()
    }

    fn store(dir: &TempDir) -> BuildStore {
        BuildStore::new(&dir.path().join("processed"))
    }

    /// Builds `hours` hours from [`HOUR_MS_15`] out of the data stored under `dir`.
    fn build(dir: &TempDir, spec: &Spec, hours: i64, force: bool) -> Result<Summary, Error> {
        let request = Request {
            data_root: dir.path(),
            store: &store(dir),
            spec,
            window: HOUR_MS_15..HOUR_MS_15 + hours * HOUR_MS,
            force,
            jobs: 2,
            keep: 3,
            code_revision: Some("05f081f"),
            now: Utc.with_ymd_and_hms(2026, 12, 6, 0, 0, 0).unwrap(),
        };
        run(&request, &|_| {})
    }

    /// The content of an events file with all eight fields that holds `events`.
    fn file(events: &[Event]) -> Vec<u8> {
        let mut records = Records::new(&columns(&fields(&spec(SPEC)).unwrap())).unwrap();
        for event in events {
            records.push(|row| {
                row.u32(event.0);
                row.u8(event.1);
                row.i8(event.2);
                for value in [event.3, event.4, event.5, event.6] {
                    row.f32(value);
                }
                row.u8(event.7);
            });
        }
        let mut file = Vec::new();
        records.write_to(&mut file).unwrap();
        file
    }

    const fn report(hour: i64, outcome: Outcome) -> HourReport {
        HourReport {
            start_ms: HOUR_MS_15 + hour * HOUR_MS,
            category: Category::Events,
            outcome,
        }
    }

    const fn built(rows: usize, unanchored: u64, rejected: u64) -> Outcome {
        Outcome::Built {
            rows,
            unanchored,
            rejected,
        }
    }

    #[rstest]
    fn test_hour_is_built_from_the_events_within_the_depth_limit(dir: TempDir) {
        store_two_hours(dir.path());

        let summary = build(&dir, &spec(SPEC), 2, false).unwrap();

        let hash = spec(SPEC).build(Category::Events).hash();
        assert_eq!(summary.dir, dir.path().join("processed/events").join(hash));
        assert_eq!(
            summary.hours,
            [report(0, built(5, 0, 1)), report(1, Outcome::NoSource)]
        );
        assert_eq!(summary.evicted, [""; 0]);
        let expected = [
            // 3 600 008 ms after the last event of the hour before
            (0, 2, 1, 0.0, 1.0, 3_600_008.0, 0.0, 1),
            (1, 2, 1, 0.0, 3.0, 0.0, -0.5, 1),
            (2, 3, 1, 0.0, 0.0, 0.0, 0.0, 1),
            (3, 3, 1, 0.0, 0.0, 0.0, 0.0, 1),
            (6, 1, -1, 0.0, 4.0, 5.0, 0.5, 1),
        ];
        let written = fs::read(summary.dir.join("2026-11-10/15.npy")).unwrap();
        assert_eq!(written, file(&expected));
        assert!(!summary.dir.join("2026-11-10/16.npy").exists());
    }

    #[rstest]
    fn test_grid_without_a_depth_limit_records_every_event(dir: TempDir) {
        store_two_hours(dir.path());
        let spec = spec(&SPEC.replace(r#""max_depth_ticks": 20, "#, ""));

        let summary = build(&dir, &spec, 1, false).unwrap();

        assert_eq!(summary.hours, [report(0, built(6, 0, 1))]);
        let expected = [
            (0, 2, 1, 0.0, 1.0, 3_600_008.0, 0.0, 1),
            (1, 2, 1, 0.0, 3.0, 0.0, -0.5, 1),
            (2, 3, 1, 0.0, 0.0, 0.0, 0.0, 1),
            (3, 3, 1, 0.0, 0.0, 0.0, 0.0, 1),
            (5, 0, 1, 39.0, 7.0, 1.0, 0.0, 0),
            (6, 1, -1, 0.0, 4.0, 4.0, 0.5, 1),
        ];
        let written = fs::read(summary.dir.join("2026-11-10/15.npy")).unwrap();
        assert_eq!(written, file(&expected));
    }

    #[rstest]
    fn test_built_hour_is_left_alone_unless_forced(dir: TempDir) {
        store_two_hours(dir.path());
        let first = build(&dir, &spec(SPEC), 1, false).unwrap();
        let path = first.dir.join("2026-11-10/15.npy");
        let built_file = fs::read(&path).unwrap();
        fs::write(&path, "edited").unwrap();

        let again = build(&dir, &spec(SPEC), 1, false).unwrap();
        let kept = fs::read(&path).unwrap();
        let forced = build(&dir, &spec(SPEC), 1, true).unwrap();

        assert_eq!(again.hours, [report(0, Outcome::Exists)]);
        assert_eq!(kept, b"edited");
        assert_eq!(forced.hours, [report(0, built(5, 0, 1))]);
        assert_eq!(fs::read(&path).unwrap(), built_file);
    }

    #[rstest]
    fn test_hours_are_built_independently_and_reported_in_time_order(dir: TempDir) {
        store_two_hours(dir.path());
        store_diffs(dir.path(), 1, &[diff(1, 30, 5, 99.0, NEW(1.0))]);
        store_checkpoint(dir.path(), 3, 40, &[order(1, 100.0, 1.0)]);
        store_diffs(
            dir.path(),
            3,
            &[
                diff(3, 40, 1, 100.0, NEW(1.0)),
                diff(3, 41, 2, 100.0, NEW(1.0)),
            ],
        );
        let seen = Mutex::new(Vec::new());
        let request = Request {
            data_root: dir.path(),
            store: &store(&dir),
            spec: &spec(SPEC),
            window: HOUR_MS_15 - HOUR_MS..HOUR_MS_15 + 4 * HOUR_MS,
            force: false,
            jobs: 3,
            keep: 3,
            code_revision: None,
            now: Utc.with_ymd_and_hms(2026, 12, 6, 0, 0, 0).unwrap(),
        };

        let summary = run(&request, &|report| seen.lock().unwrap().push(*report)).unwrap();

        let expected = [
            report(-1, built(2, 1, 0)),
            report(0, built(5, 0, 1)),
            // Neither hour 1 nor hour 0 has a checkpoint
            report(1, built(0, 1, 0)),
            report(2, Outcome::NoSource),
            report(3, built(1, 1, 0)),
        ];
        assert_eq!(summary.hours, expected);
        let mut seen = seen.into_inner().unwrap();
        seen.sort_by_key(|report| report.start_ms);
        assert_eq!(seen, expected);
    }

    #[rstest]
    fn test_oldest_builds_are_removed_once_an_hour_is_written(dir: TempDir) {
        store_two_hours(dir.path());
        let with_depth = |ticks: u32| {
            let grid = format!(r#""max_depth_ticks": {ticks}, "#);
            spec(&SPEC.replace(r#""max_depth_ticks": 20, "#, &grid))
        };
        let now = |day| Utc.with_ymd_and_hms(2026, 12, day, 0, 0, 0).unwrap();
        let store = store(&dir);
        let run_at = |spec: &Spec, hours: Range<i64>, day| {
            let request = Request {
                data_root: dir.path(),
                store: &store,
                spec,
                window: HOUR_MS_15 + hours.start * HOUR_MS..HOUR_MS_15 + hours.end * HOUR_MS,
                force: false,
                jobs: 1,
                keep: 3,
                code_revision: None,
                now: now(day),
            };
            run(&request, &|_| {}).unwrap()
        };
        for day in 1..=3 {
            run_at(&with_depth(day), 0..1, day);
        }
        let hash = |ticks| with_depth(ticks).build(Category::Events).hash();
        let stored = || {
            let builds = store.list(Category::Events).unwrap();
            builds
                .into_iter()
                .map(|build| build.hash)
                .collect::<Vec<_>>()
        };

        let nothing_written = run_at(&with_depth(4), 1..2, 4);
        let after_nothing = stored();
        let written = run_at(&with_depth(5), 0..1, 5);

        assert_eq!(nothing_written.evicted, [""; 0]);
        assert_eq!(after_nothing, [hash(1), hash(2), hash(3), hash(4)]);
        assert_eq!(written.evicted, [hash(1), hash(2)]);
        assert_eq!(stored(), [hash(3), hash(4), hash(5)]);
    }

    #[rstest]
    #[case(
        r#""BTC-USD""#,
        "invalid spec: source \"BTC-USD\" is not a stored instrument"
    )]
    #[case(
        r#""0xarchive/hyperliquid/spot/BTC-USD""#,
        "invalid spec: source \"0xarchive/hyperliquid/spot/BTC-USD\" is not a stored instrument"
    )]
    #[case(
        r#""0xarchive/hyperliquid/perp/BTC""#,
        "invalid spec: source \"0xarchive/hyperliquid/perp/BTC\" is not a stored instrument"
    )]
    fn test_source_that_is_not_a_stored_instrument_is_refused(
        dir: TempDir,
        #[case] source: &str,
        #[case] message: &str,
    ) {
        let spec = spec(&SPEC.replace(r#""0xarchive/hyperliquid/perp/BTC-USD""#, source));

        let error = build(&dir, &spec, 1, false).unwrap_err();

        assert_eq!(error.to_string(), message.replace('"', ""));
        assert!(!dir.path().join("processed").exists());
    }

    #[rstest]
    #[case(
        r#""at_best"]"#,
        r#""at_best", "queue"]"#,
        "invalid spec: unknown event field queue"
    )]
    #[case(
        r#""at_best"]"#,
        r#""at_best", "kind"]"#,
        "invalid columns: column kind is repeated"
    )]
    fn test_fields_that_cannot_be_built_are_refused_before_writing(
        dir: TempDir,
        #[case] from: &str,
        #[case] to: &str,
        #[case] message: &str,
    ) {
        store_two_hours(dir.path());

        let error = build(&dir, &spec(&SPEC.replace(from, to)), 1, false).unwrap_err();

        assert_eq!(error.to_string(), message);
        assert!(!dir.path().join("processed").exists());
    }
}
