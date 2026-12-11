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

use chrono::DateTime;
use lob_forecasting_core::l4_book::L4Book;
use lob_forecasting_oxarchive::{Dataset, Instrument, Partition};

use crate::{
    config::{Category, Config, Definition, Grid},
    error::Error,
    events::{self, Field},
    features::{self, Feature},
    npy::{Column, Records},
    store::{self, BuildStore},
    stream::{EventType, HourStream, Phase, Step},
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
    /// Instrument whose stored data is replayed.
    pub instrument: &'a Instrument,
    /// Smallest price increment of the instrument: a positive finite number.
    pub tick: f64,
    /// Recorded events and grid points.
    pub grid: Grid,
    /// Categories to build.
    pub categories: &'a [Category],
    /// Hours to build: every hour that overlaps this half-open range of Unix milliseconds.
    pub window: Range<i64>,
    /// Removes the directories of the builds first; only the hours of the window are built again.
    pub force: bool,
    /// Hours built at the same time; at least one.
    pub jobs: usize,
    /// Builds kept per category; the oldest beyond that are removed once an hour is written.
    pub keep: usize,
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
    /// The hour has no diff file or no trades file.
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
    config: Config,
    columns: Vec<Column>,
    dir: PathBuf,
    evicted: Mutex<Option<Vec<String>>>,
}

/// Builds the arrays of the requested categories for every hour of the window that does not
/// have them yet.
///
/// Each hour is replayed on its own, after the hour before it, from the first stored checkpoint
/// found; all categories of the hour come from that one replay. An hour without its diff file
/// or its trades file is not built in any category, and a window in which no hour has both
/// files creates no build directory. Features and targets have one row per grid point of
/// their own stride: row `i` follows recorded event `stride * i` of the hour. Targets continue
/// the replay into the hour after until each can be computed; one the stored data does not
/// reach is NaN.
/// `on_hour` is called for each category as an hour completes, from the thread that built it.
///
/// # Errors
///
/// Returns an error if the tick is not a positive finite number, a build directory holds
/// another `config.json` than its build, or a file cannot be read or written. Hours completed
/// before the error stay on disk.
pub fn run(
    request: &Request<'_>,
    on_hour: &(dyn Fn(&HourReport) + Sync),
) -> Result<Summary, Error> {
    if !(request.tick.is_finite() && request.tick > 0.0) {
        return Err(Error::InvalidTick(request.tick));
    }
    let source = request.instrument.dir();

    // Every category is checked before anything is written or removed
    let mut layouts = Vec::new();
    for category in Category::ALL {
        if request.categories.contains(&category) {
            let definitions = definitions(category, request.tick);
            let config = Config::new(category, &source, request.tick, request.grid, &definitions);
            let columns: Vec<Column> = definitions
                .into_iter()
                .map(|definition| definition.column)
                .collect();
            Records::new(&columns)?;
            layouts.push((category, config, columns));
        }
    }
    let hours = Partition::covering(Dataset::L4Diffs, &request.window)?;
    let mut has_source = false;
    for hour in &hours {
        let (root, instrument) = (request.data_root, request.instrument);
        has_source |= HourStream::has_source(root, instrument, hour.start_ms())?;
    }
    let mut plans = Vec::new();
    for (category, config, columns) in layouts {
        if request.force {
            request.store.remove(&config)?;
        }

        // A build with no hour to write is not created, so it is not one of the builds kept
        let dir = if has_source {
            request.store.open(&config)?
        } else {
            request.store.dir(&config)
        };
        plans.push(Plan {
            category,
            config,
            columns,
            dir,
            evicted: Mutex::new(None),
        });
    }

    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let build_next = |hour: &Partition| -> Result<Vec<HourReport>, Error> {
        let outcomes = build_hour(request, &plans, hour.start_ms())?;
        let mut reports = Vec::new();
        for (plan, outcome) in plans.iter().zip(outcomes) {
            let mut evicted = plan.evicted.lock().unwrap_or_else(PoisonError::into_inner);
            if matches!(outcome, Outcome::Built { .. }) && evicted.is_none() {
                *evicted = Some(request.store.evict(&plan.config, request.keep)?);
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
fn build_hour(request: &Request<'_>, plans: &[Plan], start_ms: i64) -> Result<Vec<Outcome>, Error> {
    let (root, instrument) = (request.data_root, request.instrument);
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
        .map(|columns| EventRows::new(events::fields(request.tick), columns))
        .transpose()?;
    let mut features = pending(Category::Features)
        .map(|columns| FeatureRows::new(features::features(), columns))
        .transpose()?;
    let mut targets = pending(Category::Targets)
        .map(|columns| TargetRows::new(targets::target(), columns))
        .transpose()?;
    let ahead = targets.is_some();
    let stream = match (&events, &features, &targets) {
        (None, None, None) => None,
        _ => HourStream::open(root, instrument, start_ms, ahead)?,
    };
    let Some(mut stream) = stream else {
        return Ok(outcomes.into_iter().flatten().collect());
    };

    let recorded = Recorded::new(request.grid, request.tick);
    let mut recorded_in_hour: u32 = 0;
    let mut points_ahead: usize = 0;
    while let Some(step) = stream.next_step()? {
        let is_recorded = recorded.holds(&step);
        let (mut is_feature_point, mut is_target_point) = (false, false);
        if is_recorded && step.phase != Phase::Ahead {
            if let Some(events) = &mut events {
                events.record(&step);
            }
            if let Some(features) = &mut features {
                features.observe(&step);
            }
            if step.phase == Phase::Hour {
                let grid = request.grid;
                is_feature_point = recorded_in_hour.is_multiple_of(grid.feature_stride.get());
                is_target_point = recorded_in_hour.is_multiple_of(grid.target_stride.get());
                recorded_in_hour += 1;
            }

            // A step leaves a book behind, so the stream has one here
            if is_feature_point
                && let Some(features) = &mut features
                && let Some(book) = stream.book()
            {
                features.emit(book);
            }
        }
        if let Some(targets) = &mut targets
            && step.phase != Phase::Warmup
            && (is_recorded || step.event_type == EventType::Fill)
        {
            targets.follow(&step, is_target_point);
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
    /// Largest depth of a recorded event, in price units.
    max_depth: f64,
}

impl Recorded {
    fn new(grid: Grid, tick: f64) -> Self {
        // Half a tick of slack absorbs the rounding of a price difference
        let max_depth = (f64::from(grid.max_depth_ticks) + 0.5) * tick;
        Self { max_depth }
    }

    fn holds(&self, step: &Step) -> bool {
        step.depth().is_none_or(|depth| depth <= self.max_depth)
    }
}

struct EventRows {
    fields: Vec<Box<dyn Field>>,
    rows: Records,
    warmup: Records,
}

impl EventRows {
    fn new(fields: Vec<Box<dyn Field>>, columns: &[Column]) -> Result<Self, Error> {
        Ok(Self {
            fields,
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
    fn new(features: Vec<Box<dyn Feature>>, columns: &[Column]) -> Result<Self, Error> {
        Ok(Self {
            features,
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
    fn new(target: Box<dyn Target>, columns: &[Column]) -> Result<Self, Error> {
        Ok(Self {
            target,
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

/// Returns the definitions of `category` in column order.
fn definitions(category: Category, tick: f64) -> Vec<Definition> {
    match category {
        Category::Events => {
            let fields = events::fields(tick);
            fields.iter().map(|field| field.definition()).collect()
        }
        Category::Features => {
            let features = features::features();
            features
                .iter()
                .map(|feature| feature.definition())
                .collect()
        }
        Category::Targets => vec![targets::target().definition()],
    }
}

#[cfg(test)]
mod tests {
    use std::{
        fs::{self, File},
        sync::Mutex,
    };

    use chrono::{TimeZone, Utc};
    use lob_forecasting_oxarchive::layout::HOUR_MS;
    use rstest::{fixture, rstest};
    use tempfile::TempDir;

    use super::*;
    use crate::{
        config::testing::{grid, strides},
        stream::testing::{
            HOUR_MS_15, NEW, REMOVE, UPDATE, diff, fill, instrument, order, store_checkpoint,
            store_diffs, store_trades, store_two_hours, two_hours_fills,
        },
    };

    const EVENTS: &[Category] = &[Category::Events];
    const FILE: &str = "2026-11-10/15.npy";

    const SUBMIT: u8 = EventType::Submit.code();
    const CANCEL: u8 = EventType::Cancel.code();
    const FILL: u8 = EventType::Fill.code();
    const BID: i8 = 1;
    const ASK: i8 = -1;

    type Event = (u8, i8, f32, f32, f32, f32, u8);

    #[fixture]
    fn dir() -> TempDir {
        tempfile::tempdir().unwrap()
    }

    fn store(dir: &TempDir) -> BuildStore {
        BuildStore::new(&dir.path().join("preprocessed"))
    }

    fn config(category: Category, grid: Grid) -> Config {
        let definitions = definitions(category, 1.0);
        Config::new(category, &instrument().dir(), 1.0, grid, &definitions)
    }

    fn columns(category: Category) -> Vec<Column> {
        let definitions = definitions(category, 1.0);
        definitions
            .into_iter()
            .map(|definition| definition.column)
            .collect()
    }

    /// A request for `hours`, counted from [`HOUR_MS_15`], of the data stored under `dir`,
    /// with a tick of 1.
    fn request<'a>(
        dir: &'a TempDir,
        store: &'a BuildStore,
        instrument: &'a Instrument,
        grid: Grid,
        categories: &'a [Category],
        hours: Range<i64>,
    ) -> Request<'a> {
        Request {
            data_root: dir.path(),
            store,
            instrument,
            tick: 1.0,
            grid,
            categories,
            window: HOUR_MS_15 + hours.start * HOUR_MS..HOUR_MS_15 + hours.end * HOUR_MS,
            force: false,
            jobs: 2,
            keep: 3,
        }
    }

    fn build(
        dir: &TempDir,
        grid: Grid,
        categories: &[Category],
        hours: Range<i64>,
        force: bool,
    ) -> Result<Summary, Error> {
        let (store, instrument) = (store(dir), instrument());
        let request = Request {
            force,
            ..request(dir, &store, &instrument, grid, categories, hours)
        };
        run(&request, &|_| {})
    }

    /// Stores the hour after [`store_two_hours`]: an ask at 103, then ten fills of 0.5 of the
    /// best ask, 5 at 102, one per block from 31 to 40. The tenth empties it, which moves the
    /// mid price from 100.5 to 101. The trades file gains those fills.
    fn store_hour_after(root: &Path) {
        let mut diffs = vec![diff(1, 30, 53, -103.0, NEW(1.0))];
        let mut fills = two_hours_fills();
        for nth in 1..=10 {
            let left = 5.0 - 0.5 * f64::from(nth);
            diffs.push(diff(1, 30 + nth, 51, -102.0, UPDATE(left)));
            fills.push(fill(1, 30 + nth, 51, 0.5));
        }
        diffs.push(diff(1, 40, 51, -102.0, REMOVE));
        store_diffs(root, 1, &diffs);
        store_trades(root, &fills);
    }

    /// The content of an events file that holds `events`, given with depth, size and gap
    /// before their logs.
    fn events_file(events: &[Event]) -> Vec<u8> {
        let mut records = Records::new(&columns(Category::Events)).unwrap();
        for event in events {
            records.push(|row| {
                row.u8(event.0);
                row.i8(event.1);
                for value in [event.2, event.3, event.4] {
                    row.f32(f64::from(value).ln_1p() as f32);
                }
                row.f32(event.5);
                row.u8(event.6);
            });
        }
        let mut file = Vec::new();
        records.write_to(&mut file).unwrap();
        file
    }

    /// The content of the file of `category`, all of whose columns are `f32`, that holds
    /// `rows`.
    fn floats_file(category: Category, rows: &[&[f32]]) -> Vec<u8> {
        let mut records = Records::new(&columns(category)).unwrap();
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
        let grid = grid(20, 2);

        let summary = build(&dir, grid, EVENTS, 0..2, false).unwrap();

        let hash = config(Category::Events, grid).hash();
        assert_eq!(
            summary.builds,
            [BuildReport {
                category: Category::Events,
                dir: dir.path().join("preprocessed/events").join(hash),
                evicted: Vec::new(),
            }]
        );
        assert_eq!(
            summary.hours,
            [
                report(0, Category::Events, built(3, 0, 1)),
                report(1, Category::Events, Outcome::NoSource)
            ]
        );
        let expected = [
            // 3 600 008 ms after the last event of the hour before
            (FILL, BID, 0.0, 1.0, 3_600_008.0, 0.0, 1),
            (FILL, BID, 0.0, 3.0, 0.0, -0.5, 1),
            (CANCEL, ASK, 0.0, 4.0, 5.0, 0.5, 1),
        ];
        assert_eq!(written(&summary, Category::Events), events_file(&expected));
        assert!(!summary.builds[0].dir.join("2026-11-10/16.npy").exists());
        assert!(!dir.path().join("preprocessed/features").exists());
        assert!(!dir.path().join("preprocessed/targets").exists());
    }

    #[rstest]
    fn test_event_at_the_depth_limit_is_recorded_and_one_tick_past_it_is_not(dir: TempDir) {
        store_two_hours(dir.path());

        let at_limit = build(&dir, grid(39, 2), EVENTS, 0..1, false).unwrap();
        let past_limit = build(&dir, grid(38, 2), EVENTS, 0..1, false).unwrap();

        assert_eq!(
            at_limit.hours,
            [report(0, Category::Events, built(4, 0, 1))]
        );
        let expected = [
            (FILL, BID, 0.0, 1.0, 3_600_008.0, 0.0, 1),
            (FILL, BID, 0.0, 3.0, 0.0, -0.5, 1),
            (SUBMIT, BID, 39.0, 7.0, 1.0, 0.0, 0),
            (CANCEL, ASK, 0.0, 4.0, 4.0, 0.5, 1),
        ];
        assert_eq!(written(&at_limit, Category::Events), events_file(&expected));
        assert_eq!(
            past_limit.hours,
            [report(0, Category::Events, built(3, 0, 1))]
        );
    }

    #[rstest]
    fn test_features_and_targets_have_a_row_per_grid_point(dir: TempDir) {
        store_two_hours(dir.path());
        store_hour_after(dir.path());

        let summary = build(&dir, grid(20, 2), &Category::ALL, 0..1, false).unwrap();

        assert_eq!(
            summary.hours,
            [
                report(0, Category::Events, built(3, 0, 1)),
                report(0, Category::Features, built(2, 0, 1)),
                report(0, Category::Targets, built(2, 0, 1)),
            ]
        );
        let categories: Vec<_> = summary.builds.iter().map(|build| build.category).collect();
        assert_eq!(categories, Category::ALL);

        // The grid points follow recorded events 0 and 2 of the hour. The first, a fill of 1 of
        // the 4 at the best bid, leaves bids 3 @ 100, 2 @ 99 and asks 4 @ 101, 5 @ 102. The
        // last, the cancel of the ask at 101, leaves bids 2 @ 99, 7 @ 60 and asks 5 @ 102.
        // The windows of four other features are not full. The realized volatility holds the
        // mid change of -0.5 of the ask at 101 in the hour before, decayed by each fill since,
        // then the -0.5 of the second fill and the 0.5 of the cancel.
        let nan = f32::NAN;
        let decay = 0.5_f64.powf(1.0 / 500.0);
        let first = (0.25 * decay).sqrt() as f32;
        let last = (0.25 * decay * decay + 0.25 + 0.25).sqrt() as f32;
        let ratio = |above: f64, below: f64| (above / below) as f32;
        let features: [&[f32]; 2] = [
            &[
                1.0,
                ratio(-1.0, 7.0),
                ratio(-4.0, 14.0),
                nan,
                nan,
                nan,
                first,
                nan,
            ],
            &[
                3.0,
                ratio(-3.0, 7.0),
                ratio(4.0, 14.0),
                nan,
                nan,
                nan,
                last,
                nan,
            ],
        ];
        assert_eq!(
            written(&summary, Category::Features),
            floats_file(Category::Features, &features)
        );

        // The tenth fill after the first event is the ninth of the hour after, which leaves
        // the mid at 100.5 as it was. The tenth after the last is the last of the hour after,
        // where the mid price becomes 101 from 100.5.
        assert_eq!(
            written(&summary, Category::Targets),
            floats_file(Category::Targets, &[&[0.0], &[0.5]])
        );
    }

    #[rstest]
    fn test_features_and_targets_follow_their_own_stride(dir: TempDir) {
        store_two_hours(dir.path());
        store_hour_after(dir.path());

        let summary = build(&dir, strides(20, 3, 1), &Category::ALL, 0..1, false).unwrap();

        // Of the three recorded events, features follow event 0 and targets follow each
        assert_eq!(
            summary.hours,
            [
                report(0, Category::Events, built(3, 0, 1)),
                report(0, Category::Features, built(1, 0, 1)),
                report(0, Category::Targets, built(3, 0, 1)),
            ]
        );
        let expected: [&[f32]; 3] = [&[0.0], &[1.0], &[0.5]];
        assert_eq!(
            written(&summary, Category::Targets),
            floats_file(Category::Targets, &expected)
        );
        let text = |build: &BuildReport| fs::read_to_string(build.dir.join("config.json")).unwrap();
        assert!(text(&summary.builds[1]).contains(r#""stride": 3 }"#));
        assert!(text(&summary.builds[2]).contains(r#""stride": 1 }"#));
    }

    #[rstest]
    fn test_targets_follow_each_grid_point_to_its_own_horizon(dir: TempDir) {
        store_two_hours(dir.path());
        store_hour_after(dir.path());

        let summary = build(&dir, grid(20, 1), &[Category::Targets], 0..1, false).unwrap();

        // Mid after each recorded event: 100.5, 100, 100.5; the first two are fills. The tenth
        // fill after the first event is the ninth of the hour after, which leaves the mid at
        // 100.5; the tenth fill after the other two is the last, which moves it to 101.
        let expected: [&[f32]; 3] = [&[0.0], &[1.0], &[0.5]];
        assert_eq!(
            written(&summary, Category::Targets),
            floats_file(Category::Targets, &expected)
        );
    }

    #[rstest]
    fn test_targets_past_the_stored_data_are_nan(dir: TempDir) {
        store_two_hours(dir.path());

        let summary = build(&dir, grid(20, 1), &[Category::Targets], 0..1, false).unwrap();

        // The hour after is not stored, and no event has ten fills after it
        assert_eq!(
            summary.hours,
            [report(0, Category::Targets, built(3, 0, 1))]
        );
        let nan = f32::NAN;
        let expected: [&[f32]; 3] = [&[nan], &[nan], &[nan]];
        assert_eq!(
            written(&summary, Category::Targets),
            floats_file(Category::Targets, &expected)
        );
    }

    #[rstest]
    fn test_category_is_built_the_same_alone_as_with_the_others(dir: TempDir) {
        store_two_hours(dir.path());
        store_hour_after(dir.path());
        let grid = grid(20, 2);
        let together = build(&dir, grid, &Category::ALL, 0..1, false).unwrap();
        let files = Category::ALL.map(|category| written(&together, category));

        for (category, file) in Category::ALL.into_iter().zip(files) {
            let alone = build(&dir, grid, &[category], 0..1, true).unwrap();

            assert_eq!(alone.builds.len(), 1);
            assert_eq!(written(&alone, category), file);
        }
    }

    #[rstest]
    fn test_built_hour_is_left_alone_unless_forced(dir: TempDir) {
        store_two_hours(dir.path());
        let grid = grid(20, 2);
        let first = build(&dir, grid, EVENTS, 0..1, false).unwrap();
        let path = first.builds[0].dir.join(FILE);
        let built_file = fs::read(&path).unwrap();
        fs::write(&path, "edited").unwrap();

        let again = build(&dir, grid, EVENTS, 0..1, false).unwrap();
        let kept = fs::read(&path).unwrap();
        let forced = build(&dir, grid, EVENTS, 0..1, true).unwrap();

        assert_eq!(again.hours, [report(0, Category::Events, Outcome::Exists)]);
        assert_eq!(kept, b"edited");
        assert_eq!(forced.hours, [report(0, Category::Events, built(3, 0, 1))]);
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
        let (store, instrument) = (store(&dir), instrument());
        let request = Request {
            jobs: 3,
            ..request(&dir, &store, &instrument, grid(20, 2), EVENTS, -1..4)
        };

        let record = |report: &HourReport| seen.lock().unwrap().push(*report);
        let summary = run(&request, &record).unwrap();

        let expected = [
            (-1, built(2, 1, 0)),
            (0, built(3, 0, 1)),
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
    fn test_hour_without_a_trades_file_is_skipped_in_every_category(dir: TempDir) {
        // Hour 8 is the last hour of the day of the trades file, hour 9 the first of the next
        const LAST_OF_DAY: i64 = 8;
        store_trades(dir.path(), &[]);
        for hour in [LAST_OF_DAY, LAST_OF_DAY + 1] {
            let orders = [order(1, 100.0, 1.0), order(51, -102.0, 1.0)];
            store_checkpoint(dir.path(), hour, 10, &orders);
            store_diffs(dir.path(), hour, &[diff(hour, 20, 2, 99.0, NEW(1.0))]);
        }
        let hours = LAST_OF_DAY..LAST_OF_DAY + 2;

        let summary = build(&dir, grid(20, 1), &Category::ALL, hours, false).unwrap();

        let expected = [
            (LAST_OF_DAY, built(1, 0, 0)),
            (LAST_OF_DAY + 1, Outcome::NoSource),
        ]
        .map(|(hour, outcome)| Category::ALL.map(|category| report(hour, category, outcome)));
        assert_eq!(summary.hours, expected.concat());
        for build in &summary.builds {
            assert!(build.dir.join("2026-11-10/23.npy").is_file());
            assert!(!build.dir.join("2026-11-11").exists());
        }
    }

    #[rstest]
    fn test_oldest_builds_are_removed_once_an_hour_is_written(dir: TempDir) {
        store_two_hours(dir.path());
        let (store, instrument) = (store(&dir), instrument());
        let run_at = |ticks: u32, hours: Range<i64>| {
            let request = Request {
                jobs: 1,
                ..request(&dir, &store, &instrument, grid(ticks, 2), EVENTS, hours)
            };
            run(&request, &|_| {}).unwrap().builds.remove(0)
        };
        for ticks in 1..=3 {
            let build = run_at(ticks, 0..1);

            // The age of a build is the modification time of its configuration file
            let config = File::options()
                .write(true)
                .open(build.dir.join("config.json"))
                .unwrap();
            let created = Utc.with_ymd_and_hms(2026, 12, ticks, 0, 0, 0).unwrap();
            config.set_modified(created.into()).unwrap();
        }
        let hash = |ticks| config(Category::Events, grid(ticks, 2)).hash();
        let stored = || {
            let builds = store.list(Category::Events).unwrap();
            let hashes = builds.into_iter().map(|build| build.hash);
            hashes.collect::<Vec<_>>()
        };

        let without_data = run_at(4, 1..2);
        let after_without_data = stored();
        let written = run_at(5, 0..1);

        assert_eq!(without_data.evicted, [""; 0]);
        assert!(!without_data.dir.exists());
        assert_eq!(after_without_data, [hash(1), hash(2), hash(3)]);
        assert_eq!(written.evicted, [hash(1)]);
        assert_eq!(stored(), [hash(2), hash(3), hash(5)]);
    }

    #[rstest]
    #[case(0.0)]
    #[case(-1.0)]
    #[case(f64::NAN)]
    #[case(f64::INFINITY)]
    fn test_tick_that_is_not_a_positive_number_is_refused_before_writing(
        dir: TempDir,
        #[case] tick: f64,
    ) {
        store_two_hours(dir.path());
        let (store, instrument) = (store(&dir), instrument());
        let request = Request {
            tick,
            ..request(&dir, &store, &instrument, grid(20, 2), EVENTS, 0..1)
        };

        let error = run(&request, &|_| {}).unwrap_err();

        assert_eq!(
            error.to_string(),
            format!("tick must be a positive number, not {tick}")
        );
        assert!(!dir.path().join("preprocessed").exists());
    }

    #[rstest]
    fn test_run_builds_the_fields_features_and_target_of_the_crate(dir: TempDir) {
        store_two_hours(dir.path());
        let (store, instrument) = (store(&dir), instrument());
        let grid = grid(20, 2);
        let request = request(&dir, &store, &instrument, grid, &Category::ALL, 0..1);

        let summary = run(&request, &|_| {}).unwrap();

        assert_eq!(
            summary.hours,
            [
                report(0, Category::Events, built(3, 0, 1)),
                report(0, Category::Features, built(2, 0, 1)),
                report(0, Category::Targets, built(2, 0, 1)),
            ]
        );
        let names = |category| -> Vec<String> {
            let columns = columns(category);
            columns.into_iter().map(|column| column.name).collect()
        };
        assert_eq!(
            names(Category::Events),
            [
                "event_type",
                "side",
                "log_depth",
                "log_size",
                "log_gap_ms",
                "mid_change",
                "at_best"
            ]
        );
        assert_eq!(
            names(Category::Features),
            [
                "spread",
                "imbalance_1_level",
                "imbalance_5_levels",
                "flow_imbalance_500_events",
                "trade_imbalance_500_events",
                "mid_change_500_events",
                "realized_volatility_half_life_500_fills",
                "elapsed_ms_500_events",
            ]
        );
        assert_eq!(names(Category::Targets), ["mid_change_10_fills"]);
        for build in &summary.builds {
            let config = config(build.category, grid);
            assert_eq!(build.dir, store.dir(&config));
            let file = fs::read_to_string(build.dir.join("config.json")).unwrap();
            assert_eq!(file, config.text());
        }
        let target = fs::read_to_string(summary.builds[2].dir.join("config.json")).unwrap();
        assert!(target.contains(r#""params": { "clock": "trades", "horizon_fills": 10 }"#));
    }
}
