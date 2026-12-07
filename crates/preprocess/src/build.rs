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
use lob_forecasting_core::l4_book::L4Book;
use lob_forecasting_oxarchive::{Dataset, Instrument, Partition};

use crate::{
    error::Error,
    events::{self, Field},
    features::{self, Feature},
    npy::{Column, Records},
    spec::{Build, Category, Grid, Spec},
    store::{self, BuildStore},
    stream::{HourStream, Kind, Phase, Step},
    targets::{self, Path as FuturePath, Target},
};

/// Points of the hour after between two checks of whether every target can be computed.
const REACH_CHECK_POINTS: usize = 64;

/// What to build, from which data, into which store.
#[derive(Clone, Debug)]
pub struct Request<'a> {
    /// Root of the vendor data tree.
    pub data_root: &'a Path,
    /// Where the builds are kept.
    pub store: &'a BuildStore,
    /// What to compute.
    pub spec: &'a Spec,
    /// Categories to build.
    pub categories: &'a [Category],
    /// Hours to build: every hour that overlaps this half-open range of Unix milliseconds.
    pub window: Range<i64>,
    /// Removes the existing builds first, so that every hour is built again.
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
        /// Diffs the replayed book refused, in the hour or the hours replayed around it.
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

/// The build of one category that a [`run`] wrote to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuildReport {
    /// Category of the build.
    pub category: Category,
    /// Directory of the build.
    pub dir: PathBuf,
    /// Names of the build directories removed to stay within [`Request::keep`].
    pub evicted: Vec<String>,
}

/// Result of a [`run`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Summary {
    /// One report per requested category, events first, then features, then targets.
    pub builds: Vec<BuildReport>,
    /// One report per hour and requested category, in time order.
    pub hours: Vec<HourReport>,
}

struct Plan {
    category: Category,
    build: Build,
    columns: Vec<Column>,
    dir: PathBuf,
    evicted: Mutex<Option<Vec<String>>>,
}

/// Builds the arrays of the requested categories for every hour of the window that does not
/// have them yet.
///
/// Each hour is replayed on its own, after the hour before it, from the first stored checkpoint
/// of the two; all categories of the hour come from that one replay. Features and targets have
/// one row per grid point: row `i` follows recorded event `stride * (i + 1) - 1` of the hour.
/// Targets continue the replay into the hour after until each can be computed; one the stored
/// data does not reach is NaN. `on_hour` is called for each category as an hour completes, from
/// the thread that built it.
///
/// # Errors
///
/// Returns an error if the spec names an unknown source, field, feature, target or parameter,
/// a build directory holds another build or other columns, or a file cannot be read or
/// written. Hours completed before the error stay on disk.
pub fn run(
    request: &Request<'_>,
    on_hour: &(dyn Fn(&HourReport) + Sync),
) -> Result<Summary, Error> {
    let spec = request.spec;
    let instrument = instrument(&spec.source)?;

    // Every category is checked before anything is written or removed
    let mut layouts = Vec::new();
    for category in Category::ALL {
        if request.categories.contains(&category) {
            let columns = columns(spec, category)?;
            Records::new(&columns)?;
            layouts.push((category, columns));
        }
    }
    let mut plans = Vec::new();
    for (category, columns) in layouts {
        let build = spec.build(category);
        if request.force {
            request.store.remove(&build)?;
        }
        let dir = request
            .store
            .open(&build, &columns, request.code_revision, request.now)?;
        plans.push(Plan {
            category,
            build,
            columns,
            dir,
            evicted: Mutex::new(None),
        });
    }

    let hours = Partition::covering(Dataset::L4Diffs, &request.window)?;
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let build_next = |hour: &Partition| -> Result<Vec<HourReport>, Error> {
        let outcomes = build_hour(request, &instrument, &plans, hour.start_ms())?;
        let mut reports = Vec::new();
        for (plan, outcome) in plans.iter().zip(outcomes) {
            let mut evicted = plan.evicted.lock().unwrap_or_else(PoisonError::into_inner);
            if matches!(outcome, Outcome::Built { .. }) && evicted.is_none() {
                *evicted = Some(request.store.evict(&plan.build, request.keep)?);
            }
            reports.push(HourReport {
                start_ms: hour.start_ms(),
                category: plan.category,
                outcome,
            });
        }
        Ok(reports)
    };
    let worker = || -> Result<Vec<HourReport>, Error> {
        let mut reports = Vec::new();
        while !failed.load(Ordering::Relaxed) {
            let Some(hour) = hours.get(next.fetch_add(1, Ordering::Relaxed)) else {
                break;
            };
            let built = build_next(hour).inspect_err(|_| failed.store(true, Ordering::Relaxed))?;
            built.iter().for_each(on_hour);
            reports.extend(built);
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

    // The sort is stable, so the categories of an hour stay in the order of the plans
    hours.sort_by_key(|report| report.start_ms);
    let builds = plans.into_iter().map(|plan| {
        let evicted = plan.evicted.into_inner();
        BuildReport {
            category: plan.category,
            dir: plan.dir,
            evicted: evicted
                .unwrap_or_else(PoisonError::into_inner)
                .unwrap_or_default(),
        }
    });
    Ok(Summary {
        builds: builds.collect(),
        hours,
    })
}

/// Builds the arrays of one hour that are not on disk and returns one outcome per plan.
fn build_hour(
    request: &Request<'_>,
    instrument: &Instrument,
    plans: &[Plan],
    start_ms: i64,
) -> Result<Vec<Outcome>, Error> {
    let (root, spec) = (request.data_root, request.spec);
    let start = DateTime::from_timestamp_millis(start_ms)
        .ok_or(lob_forecasting_oxarchive::Error::InvalidTime(start_ms))?;
    let paths: Vec<PathBuf> = plans
        .iter()
        .map(|plan| store::hour_path(&plan.dir, start))
        .collect();
    let mut outcomes: Vec<Option<Outcome>> = paths
        .iter()
        .map(|path| path.is_file().then_some(Outcome::Exists))
        .collect();
    if !HourStream::has_source(root, instrument, start_ms)? {
        for outcome in &mut outcomes {
            outcome.get_or_insert(Outcome::NoSource);
        }
    }
    let pending = |category| {
        let plans = plans.iter().zip(&outcomes);
        plans
            .filter(|(plan, outcome)| plan.category == category && outcome.is_none())
            .map(|(plan, _)| plan.columns.as_slice())
            .next()
    };
    let mut events = pending(Category::Events)
        .map(|columns| EventRows::new(spec, columns))
        .transpose()?;
    let mut features = pending(Category::Features)
        .map(|columns| FeatureRows::new(spec, columns))
        .transpose()?;
    let mut targets = pending(Category::Targets)
        .map(|columns| TargetRows::new(spec, columns))
        .transpose()?;
    let ahead = targets.is_some();
    let stream = match (&events, &features, &targets) {
        (None, None, None) => None,
        _ => HourStream::open(root, instrument, start_ms, ahead)?,
    };
    let Some(mut stream) = stream else {
        return Ok(outcomes.into_iter().flatten().collect());
    };

    let recorded = Recorded::new(&spec.grid, spec.tick);
    let mut recorded_in_hour: u32 = 0;
    let mut points_ahead: usize = 0;
    while let Some(step) = stream.next_step()? {
        let is_recorded = recorded.holds(&step);
        let mut is_grid_point = false;
        if is_recorded && step.phase != Phase::Ahead {
            if let Some(events) = &mut events {
                events.record(&step);
            }
            if let Some(features) = &mut features {
                features.observe(&step);
            }
            if step.phase == Phase::Hour {
                recorded_in_hour += 1;
                is_grid_point = recorded_in_hour.is_multiple_of(spec.grid.stride);
            }

            // A step leaves a book behind, so the stream has one here
            if is_grid_point
                && let Some(features) = &mut features
                && let Some(book) = stream.book()
            {
                features.emit(book);
            }
        }
        if let Some(targets) = &mut targets
            && step.phase != Phase::Warmup
            && (is_recorded || step.kind == Kind::Execute)
        {
            targets.follow(&step, is_grid_point);
            if step.phase == Phase::Ahead {
                if points_ahead.is_multiple_of(REACH_CHECK_POINTS) && targets.reached() {
                    break;
                }
                points_ahead += 1;
            }
        }
    }

    let skipped = stream.skipped();
    let arrays = [
        (Category::Events, events.map(|events| events.rows)),
        (Category::Features, features.map(|features| features.rows)),
        (Category::Targets, targets.map(TargetRows::finish)),
    ];
    for (category, records) in arrays {
        let Some(records) = records else {
            continue;
        };
        for ((plan, path), outcome) in plans.iter().zip(&paths).zip(&mut outcomes) {
            if plan.category == category {
                store::save(&records, path)?;
                *outcome = Some(Outcome::Built {
                    rows: records.rows(),
                    unanchored: skipped.unanchored,
                    rejected: skipped.rejected,
                });
            }
        }
    }
    Ok(outcomes.into_iter().flatten().collect())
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

struct EventRows {
    fields: Vec<Box<dyn Field>>,
    rows: Records,
    warmup: Records,
}

impl EventRows {
    fn new(spec: &Spec, columns: &[Column]) -> Result<Self, Error> {
        Ok(Self {
            fields: fields(spec)?,
            rows: Records::new(columns)?,
            warmup: Records::new(columns)?,
        })
    }

    /// Writes the row of a recorded event. Fields see the events of the hour before, so their
    /// running state is current when the hour starts, but those rows are not kept.
    fn record(&mut self, step: &Step) {
        let rows = match step.phase {
            Phase::Hour => &mut self.rows,
            Phase::Warmup | Phase::Ahead => {
                self.warmup.clear();
                &mut self.warmup
            }
        };
        rows.push(|row| {
            for field in &mut self.fields {
                field.write(step, row);
            }
        });
    }
}

struct FeatureRows {
    features: Vec<Box<dyn Feature>>,
    rows: Records,
}

impl FeatureRows {
    fn new(spec: &Spec, columns: &[Column]) -> Result<Self, Error> {
        Ok(Self {
            features: features(spec)?,
            rows: Records::new(columns)?,
        })
    }

    fn observe(&mut self, step: &Step) {
        for feature in &mut self.features {
            feature.observe(step);
        }
    }

    /// Writes the row of the grid point at the last event observed.
    fn emit(&mut self, book: &L4Book) {
        self.rows.push(|row| {
            for feature in &self.features {
                feature.write(book, row);
            }
        });
    }
}

struct TargetRows {
    target: Box<dyn Target>,
    path: FuturePath,
    grid: Vec<usize>,
    rows: Records,
}

impl TargetRows {
    fn new(spec: &Spec, columns: &[Column]) -> Result<Self, Error> {
        Ok(Self {
            target: targets::target(&spec.target)?,
            path: FuturePath::default(),
            grid: Vec::new(),
            rows: Records::new(columns)?,
        })
    }

    fn follow(&mut self, step: &Step, is_grid_point: bool) {
        let at = self.path.push(step);
        if is_grid_point {
            self.grid.push(at);
        }
    }

    /// Returns whether the path reaches far enough for the target of every grid point. The
    /// last grid point is the one whose future ends last.
    fn reached(&self) -> bool {
        let last = self.grid.last();
        last.is_none_or(|at| self.target.compute(&self.path, *at).is_some())
    }

    /// Returns the targets of every grid point; NaN where the path ends too early.
    fn finish(mut self) -> Records {
        for at in &self.grid {
            let target = self.target.compute(&self.path, *at);
            self.rows.push(|row| row.f32(target.unwrap_or(f32::NAN)));
        }
        self.rows
    }
}

fn fields(spec: &Spec) -> Result<Vec<Box<dyn Field>>, Error> {
    let fields = spec.events.fields.iter();
    fields
        .map(|definition| events::field(definition, spec.tick))
        .collect()
}

fn features(spec: &Spec) -> Result<Vec<Box<dyn Feature>>, Error> {
    spec.features.iter().map(features::feature).collect()
}

fn columns(spec: &Spec, category: Category) -> Result<Vec<Column>, Error> {
    Ok(match category {
        Category::Events => {
            let fields = fields(spec)?;
            fields.iter().flat_map(|field| field.columns()).collect()
        }
        Category::Features => {
            let features = features(spec)?;
            let columns = features.iter().flat_map(|feature| feature.columns());
            columns.collect()
        }
        Category::Targets => vec![targets::target(&spec.target)?.column()],
    })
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
        HOUR_MS_15, NEW, REMOVE, UPDATE, diff, order, store_checkpoint, store_diffs,
        store_two_hours,
    };

    const SPEC: &str = r#"{
        "source": "0xarchive/hyperliquid/perp/BTC-USD",
        "tick": 1.0,
        "grid": { "max_depth_ticks": 20, "stride": 2 },
        "events": {
            "fields": ["row", "kind", "side", "depth", "size", "gap_ms", "mid_change", "at_best"]
        },
        "features": [
            "spread",
            { "name": "imbalance", "params": { "levels": 1 } },
            { "name": "imbalance", "params": { "levels": 2 } },
            { "name": "flow_imbalance", "params": { "window": 2 } },
            { "name": "trade_imbalance", "params": { "window": 2 } },
            { "name": "mid_change", "params": { "window": 2 } },
            { "name": "volatility", "params": { "window": 5 } },
            { "name": "elapsed_ms", "params": { "window": 2 } }
        ],
        "target": { "name": "mid_change", "params": { "clock": "trades", "horizon": 1 } }
    }"#;

    const EVENTS: &[Category] = &[Category::Events];
    const FILE: &str = "2026-11-10/15.npy";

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

    /// Builds `hours`, counted from [`HOUR_MS_15`], out of the data stored under `dir`.
    fn build(
        dir: &TempDir,
        spec: &Spec,
        categories: &[Category],
        hours: Range<i64>,
        force: bool,
    ) -> Result<Summary, Error> {
        let request = Request {
            data_root: dir.path(),
            store: &store(dir),
            spec,
            categories,
            window: HOUR_MS_15 + hours.start * HOUR_MS..HOUR_MS_15 + hours.end * HOUR_MS,
            force,
            jobs: 2,
            keep: 3,
            code_revision: Some("ab01234"),
            now: Utc.with_ymd_and_hms(2026, 12, 6, 0, 0, 0).unwrap(),
        };
        run(&request, &|_| {})
    }

    /// Stores the hour after [`store_two_hours`]: an ask at 103, then a fill of the whole best
    /// ask at 102, which moves the mid price from 100.5 to 101.
    fn store_hour_after(root: &Path) {
        store_diffs(
            root,
            1,
            &[
                diff(1, 30, 53, -103.0, NEW(1.0)),
                diff(1, 31, 51, -102.0, UPDATE(0.0)),
                diff(1, 31, 51, -102.0, REMOVE),
            ],
        );
    }

    /// The content of an events file with all eight fields that holds `events`.
    fn events_file(events: &[Event]) -> Vec<u8> {
        let mut records = Records::new(&columns(&spec(SPEC), Category::Events).unwrap()).unwrap();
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

    /// The content of the file of `category`, all of whose columns are `f32`, that holds
    /// `rows`.
    fn floats_file(spec: &Spec, category: Category, rows: &[&[f32]]) -> Vec<u8> {
        let mut records = Records::new(&columns(spec, category).unwrap()).unwrap();
        for values in rows {
            records.push(|row| values.iter().for_each(|value| row.f32(*value)));
        }
        let mut file = Vec::new();
        records.write_to(&mut file).unwrap();
        file
    }

    fn written(summary: &Summary, category: Category) -> Vec<u8> {
        let build = summary
            .builds
            .iter()
            .find(|build| build.category == category);
        fs::read(build.unwrap().dir.join(FILE)).unwrap()
    }

    const fn report(hour: i64, category: Category, outcome: Outcome) -> HourReport {
        HourReport {
            start_ms: HOUR_MS_15 + hour * HOUR_MS,
            category,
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

        let summary = build(&dir, &spec(SPEC), EVENTS, 0..2, false).unwrap();

        let hash = spec(SPEC).build(Category::Events).hash();
        assert_eq!(
            summary.builds,
            [BuildReport {
                category: Category::Events,
                dir: dir.path().join("processed/events").join(hash),
                evicted: Vec::new(),
            }]
        );
        assert_eq!(
            summary.hours,
            [
                report(0, Category::Events, built(5, 0, 1)),
                report(1, Category::Events, Outcome::NoSource)
            ]
        );
        let expected = [
            // 3 600 008 ms after the last event of the hour before
            (0, 2, 1, 0.0, 1.0, 3_600_008.0, 0.0, 1),
            (1, 2, 1, 0.0, 3.0, 0.0, -0.5, 1),
            (2, 3, 1, 0.0, 0.0, 0.0, 0.0, 1),
            (3, 3, 1, 0.0, 0.0, 0.0, 0.0, 1),
            (6, 1, -1, 0.0, 4.0, 5.0, 0.5, 1),
        ];
        assert_eq!(written(&summary, Category::Events), events_file(&expected));
        assert!(!summary.builds[0].dir.join("2026-11-10/16.npy").exists());
        assert!(!dir.path().join("processed/features").exists());
        assert!(!dir.path().join("processed/targets").exists());
    }

    #[rstest]
    fn test_grid_without_a_depth_limit_records_every_event(dir: TempDir) {
        store_two_hours(dir.path());
        let spec = spec(&SPEC.replace(r#""max_depth_ticks": 20, "#, ""));

        let summary = build(&dir, &spec, EVENTS, 0..1, false).unwrap();

        assert_eq!(summary.hours, [report(0, Category::Events, built(6, 0, 1))]);
        let expected = [
            (0, 2, 1, 0.0, 1.0, 3_600_008.0, 0.0, 1),
            (1, 2, 1, 0.0, 3.0, 0.0, -0.5, 1),
            (2, 3, 1, 0.0, 0.0, 0.0, 0.0, 1),
            (3, 3, 1, 0.0, 0.0, 0.0, 0.0, 1),
            (5, 0, 1, 39.0, 7.0, 1.0, 0.0, 0),
            (6, 1, -1, 0.0, 4.0, 4.0, 0.5, 1),
        ];
        assert_eq!(written(&summary, Category::Events), events_file(&expected));
    }

    #[rstest]
    fn test_features_and_targets_have_a_row_per_grid_point(dir: TempDir) {
        store_two_hours(dir.path());
        store_hour_after(dir.path());
        let spec = spec(SPEC);

        let summary = build(&dir, &spec, &Category::ALL, 0..1, false).unwrap();

        assert_eq!(
            summary.hours,
            [
                report(0, Category::Events, built(5, 0, 1)),
                report(0, Category::Features, built(2, 0, 1)),
                report(0, Category::Targets, built(2, 0, 1)),
            ]
        );
        let categories: Vec<_> = summary.builds.iter().map(|build| build.category).collect();
        assert_eq!(categories, Category::ALL);

        // Grid points follow recorded events 1 and 3 of the hour: the fill that empties the
        // best bid at 100, and the removal of the second order filled there. Both leave bids
        // 2 @ 99 and asks 4 @ 101, 5 @ 102.
        let features: [&[f32]; 2] = [
            &[
                2.0,
                -2.0 / 6.0,
                -7.0 / 11.0,
                -4.0,
                -1.0,
                -0.5,
                f32::NAN,
                3_600_008.0,
            ],
            &[2.0, -2.0 / 6.0, -7.0 / 11.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        ];
        assert_eq!(
            written(&summary, Category::Features),
            floats_file(&spec, Category::Features, &features)
        );

        // The next fill is in the hour after, where the mid price becomes 101 from 100
        assert_eq!(
            written(&summary, Category::Targets),
            floats_file(&spec, Category::Targets, &[&[1.0], &[1.0]])
        );
    }

    #[rstest]
    fn test_targets_follow_each_grid_point_to_its_own_horizon(dir: TempDir) {
        store_two_hours(dir.path());
        store_hour_after(dir.path());
        let every_event = spec(&SPEC.replace(r#""stride": 2"#, r#""stride": 1"#));
        let two_fills = spec(
            &SPEC
                .replace(r#""stride": 2"#, r#""stride": 1"#)
                .replace(r#""horizon": 1"#, r#""horizon": 2"#),
        );
        let targets = &[Category::Targets];

        let one = build(&dir, &every_event, targets, 0..1, false).unwrap();
        let two = build(&dir, &two_fills, targets, 0..1, false).unwrap();

        // Mid after each recorded event: 100.5, 100, 100, 100, 100.5; the first two are fills
        let expected: [&[f32]; 5] = [&[-0.5], &[1.0], &[1.0], &[1.0], &[0.5]];
        assert_eq!(
            written(&one, Category::Targets),
            floats_file(&every_event, Category::Targets, &expected)
        );

        // Only the first event has two fills after it; the hour after holds one
        let nan = f32::NAN;
        let expected: [&[f32]; 5] = [&[0.5], &[nan], &[nan], &[nan], &[nan]];
        assert_eq!(
            written(&two, Category::Targets),
            floats_file(&two_fills, Category::Targets, &expected)
        );
    }

    #[rstest]
    fn test_targets_past_the_stored_data_are_nan(dir: TempDir) {
        store_two_hours(dir.path());
        let spec = spec(&SPEC.replace(r#""stride": 2"#, r#""stride": 1"#));

        let summary = build(&dir, &spec, &[Category::Targets], 0..1, false).unwrap();

        // The hour after is not stored, and only the first event has a fill after it
        assert_eq!(
            summary.hours,
            [report(0, Category::Targets, built(5, 0, 1))]
        );
        let nan = f32::NAN;
        let expected: [&[f32]; 5] = [&[-0.5], &[nan], &[nan], &[nan], &[nan]];
        assert_eq!(
            written(&summary, Category::Targets),
            floats_file(&spec, Category::Targets, &expected)
        );
    }

    #[rstest]
    fn test_category_is_built_the_same_alone_as_with_the_others(dir: TempDir) {
        store_two_hours(dir.path());
        store_hour_after(dir.path());
        let spec = spec(SPEC);
        let together = build(&dir, &spec, &Category::ALL, 0..1, false).unwrap();
        let files = Category::ALL.map(|category| written(&together, category));

        for (category, file) in Category::ALL.into_iter().zip(files) {
            let alone = build(&dir, &spec, &[category], 0..1, true).unwrap();

            assert_eq!(alone.builds.len(), 1);
            assert_eq!(written(&alone, category), file);
        }
    }

    #[rstest]
    fn test_built_hour_is_left_alone_unless_forced(dir: TempDir) {
        store_two_hours(dir.path());
        let first = build(&dir, &spec(SPEC), EVENTS, 0..1, false).unwrap();
        let path = first.builds[0].dir.join(FILE);
        let built_file = fs::read(&path).unwrap();
        fs::write(&path, "edited").unwrap();

        let again = build(&dir, &spec(SPEC), EVENTS, 0..1, false).unwrap();
        let kept = fs::read(&path).unwrap();
        let forced = build(&dir, &spec(SPEC), EVENTS, 0..1, true).unwrap();

        assert_eq!(again.hours, [report(0, Category::Events, Outcome::Exists)]);
        assert_eq!(kept, b"edited");
        assert_eq!(forced.hours, [report(0, Category::Events, built(5, 0, 1))]);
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
            categories: EVENTS,
            window: HOUR_MS_15 - HOUR_MS..HOUR_MS_15 + 4 * HOUR_MS,
            force: false,
            jobs: 3,
            keep: 3,
            code_revision: None,
            now: Utc.with_ymd_and_hms(2026, 12, 6, 0, 0, 0).unwrap(),
        };

        let summary = run(&request, &|report| seen.lock().unwrap().push(*report)).unwrap();

        let expected = [
            (-1, built(2, 1, 0)),
            (0, built(5, 0, 1)),
            // Neither hour 1 nor hour 0 has a checkpoint
            (1, built(0, 1, 0)),
            (2, Outcome::NoSource),
            (3, built(1, 1, 0)),
        ]
        .map(|(hour, outcome)| report(hour, Category::Events, outcome));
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
        let store = store(&dir);
        let run_at = |spec: &Spec, hours: Range<i64>, day| {
            let request = Request {
                data_root: dir.path(),
                store: &store,
                spec,
                categories: EVENTS,
                window: HOUR_MS_15 + hours.start * HOUR_MS..HOUR_MS_15 + hours.end * HOUR_MS,
                force: false,
                jobs: 1,
                keep: 3,
                code_revision: None,
                now: Utc.with_ymd_and_hms(2026, 12, day, 0, 0, 0).unwrap(),
            };
            run(&request, &|_| {}).unwrap().builds.remove(0).evicted
        };
        for day in 1..=3 {
            run_at(&with_depth(day), 0..1, day);
        }
        let hash = |ticks| with_depth(ticks).build(Category::Events).hash();
        let stored = || {
            let builds = store.list(Category::Events).unwrap();
            let hashes = builds.into_iter().map(|build| build.hash);
            hashes.collect::<Vec<_>>()
        };

        let nothing_written = run_at(&with_depth(4), 1..2, 4);
        let after_nothing = stored();
        let written = run_at(&with_depth(5), 0..1, 5);

        assert_eq!(nothing_written, [""; 0]);
        assert_eq!(after_nothing, [hash(1), hash(2), hash(3), hash(4)]);
        assert_eq!(written, [hash(1), hash(2)]);
        assert_eq!(stored(), [hash(3), hash(4), hash(5)]);
    }

    #[rstest]
    #[case("BTC-USD")]
    #[case("0xarchive/hyperliquid/spot/BTC-USD")]
    #[case("0xarchive/hyperliquid/perp/BTC")]
    fn test_source_that_is_not_a_stored_instrument_is_refused(dir: TempDir, #[case] source: &str) {
        let spec = spec(&SPEC.replace("0xarchive/hyperliquid/perp/BTC-USD", source));

        let error = build(&dir, &spec, EVENTS, 0..1, false).unwrap_err();

        assert_eq!(
            error.to_string(),
            format!("invalid spec: source {source} is not a stored instrument")
        );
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
    #[case(
        r#""spread","#,
        r#""spread", "microprice","#,
        "invalid spec: unknown feature microprice"
    )]
    #[case(
        r#""spread","#,
        r#""spread", "spread","#,
        "invalid columns: column spread is repeated"
    )]
    #[case(
        r#""clock": "trades""#,
        r#""clock": "blocks""#,
        "invalid spec: target mid_change: unknown variant `blocks`, expected `trades`"
    )]
    fn test_spec_that_cannot_be_built_is_refused_before_writing(
        dir: TempDir,
        #[case] from: &str,
        #[case] to: &str,
        #[case] message: &str,
    ) {
        store_two_hours(dir.path());
        let spec = spec(&SPEC.replace(from, to));

        let error = build(&dir, &spec, &Category::ALL, 0..1, false).unwrap_err();

        assert_eq!(error.to_string(), message);
        assert!(!dir.path().join("processed").exists());
    }

    #[rstest]
    fn test_category_that_is_not_requested_is_not_checked(dir: TempDir) {
        store_two_hours(dir.path());
        let spec = spec(&SPEC.replace(r#""spread","#, r#""microprice","#));

        let summary = build(&dir, &spec, EVENTS, 0..1, false).unwrap();

        assert_eq!(summary.hours, [report(0, Category::Events, built(5, 0, 1))]);
    }
}
