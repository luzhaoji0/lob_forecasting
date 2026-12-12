//! Downloads partitions into the data tree and records them in manifests.

use std::{
    collections::{BTreeMap, btree_map::Entry as Slot},
    fs::{self, File},
    ops::Range,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        mpsc,
    },
    thread,
};

use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use crate::{
    client::{Client, PageQuery, RetryPolicy, TimeWindow, Transport},
    error::Error,
    layout::{Dataset, Instrument, Partition},
    manifest::{Entry, Manifest},
    models::{FundingRate, L4Checkpoint, L4Diff, OpenInterest, PagedRow, Trade},
    replay::{Delivery, Replayer, WEBSOCKET_PATH},
    table::Table,
    writer::{TableWriter, tmp_path},
};

// Consecutive hours of L4 diffs covered by one replay: long enough that the start snapshot of a
// few seconds is a small share, short enough to share a pull evenly between connections
const REPLAY_HOURS: usize = 6;

type Stored = (Partition, Result<(Entry, Transfer), Error>);

/// What fetching one stored partition took; reported, not recorded in the manifest.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Transfer {
    /// Pages fetched, or replay messages received while the file was written.
    pub pages: u32,
    /// Credits billed for the pages; for a replay, the documented upper bound of one credit per
    /// message.
    pub credits: u64,
}

/// WebSocket replays that download the L4 diffs of a pull in place of the REST route.
#[derive(Clone, Copy, Debug)]
pub struct Replays<'a> {
    /// Client for the replays.
    pub replayer: &'a Replayer,
    /// Replays run at once, at most the plan's WebSocket connection limit.
    pub connections: usize,
    /// Attempts and delays for a replay whose connection fails; finished hours are kept and the
    /// replay restarts at the first unfinished one.
    pub retry: RetryPolicy,
}

/// Where data files and manifests are kept.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Store {
    /// Root of the data tree.
    pub data_root: PathBuf,
    /// Root of the manifest tree.
    pub manifest_root: PathBuf,
}

/// Credits one run may spend.
///
/// Before each request the worst-case cost of the page is set aside, so the cap holds with any
/// number of workers.
#[derive(Debug)]
pub struct Budget {
    cap: u64,
    committed: AtomicU64,
}

impl Budget {
    /// Creates a budget of `cap` credits.
    #[must_use]
    pub const fn new(cap: u64) -> Self {
        Self {
            cap,
            committed: AtomicU64::new(0),
        }
    }

    /// Returns the credits billed so far, plus those set aside for requests in flight.
    #[must_use]
    pub fn spent(&self) -> u64 {
        self.committed.load(Ordering::Relaxed)
    }

    fn reserve(&self, credits: u64) -> Result<(), Error> {
        self.committed
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |committed| {
                committed
                    .checked_add(credits)
                    .filter(|total| *total <= self.cap)
            })
            .map(drop)
            .map_err(|committed| Error::CreditCapReached {
                cap: self.cap,
                spent: committed,
            })
    }

    fn settle(&self, reserved: u64, billed: u64) {
        self.committed.fetch_add(billed, Ordering::Relaxed);
        self.committed.fetch_sub(reserved, Ordering::Relaxed);
    }
}

/// The partitions of a pull, split by whether they are already stored.
///
/// A partition is stored when its manifest entry exists and the data file has the recorded size.
#[derive(Debug)]
pub struct Plan {
    instrument: Instrument,
    pending: Vec<Partition>,
    stored: Vec<Partition>,
    manifests: BTreeMap<String, Manifest>,
}

impl Plan {
    /// Plans every partition of `datasets` that overlaps `window`, a half-open range of Unix
    /// milliseconds, ordered by dataset and then by time.
    ///
    /// Partitions are whole hours or days, so the window is widened to their boundaries.
    ///
    /// # Errors
    ///
    /// Returns an error if the window is empty, a partition ends after `now_ms`, or a manifest
    /// cannot be read.
    pub fn new(
        store: &Store,
        instrument: Instrument,
        datasets: &[Dataset],
        window: Range<i64>,
        now_ms: i64,
    ) -> Result<Self, Error> {
        let invalid = |reason| Error::InvalidWindow {
            start_ms: window.start,
            end_ms: window.end,
            reason,
        };
        if window.is_empty() {
            return Err(invalid("the end is not after the start"));
        }
        let mut plan = Self {
            instrument,
            pending: Vec::new(),
            stored: Vec::new(),
            manifests: BTreeMap::new(),
        };
        for dataset in Dataset::ALL
            .into_iter()
            .filter(|dataset| datasets.contains(dataset))
        {
            for partition in Partition::covering(dataset, &window)? {
                if partition.end_ms() > now_ms {
                    return Err(invalid("a partition has not ended yet"));
                }
                plan.add(store, partition)?;
            }
        }
        Ok(plan)
    }

    /// Returns the instrument being pulled.
    #[must_use]
    pub const fn instrument(&self) -> &Instrument {
        &self.instrument
    }

    /// Returns the partitions still to download.
    #[must_use]
    pub fn pending(&self) -> &[Partition] {
        &self.pending
    }

    /// Returns the partitions that are already stored.
    #[must_use]
    pub fn stored(&self) -> &[Partition] {
        &self.stored
    }

    fn add(&mut self, store: &Store, partition: Partition) -> Result<(), Error> {
        let manifest_path = partition.manifest_path(&self.instrument);
        if !self.manifests.contains_key(&manifest_path) {
            let manifest = Manifest::load(&store.manifest_root.join(&manifest_path))?;
            self.manifests.insert(manifest_path.clone(), manifest);
        }
        let data_path = partition.data_path(&self.instrument);
        let recorded = self.manifests[&manifest_path].get(&data_path);
        let on_disk = stored_rows(&store.data_root.join(&data_path));
        if recorded.is_some_and(|entry| on_disk == Some(entry.rows)) {
            self.stored.push(partition);
        } else {
            self.pending.push(partition);
        }
        Ok(())
    }
}

/// Downloads the L4 diffs of `plan` on up to `replays.connections` WebSocket replays and its
/// other pending partitions on up to `workers` REST threads, at the same time.
///
/// Each partition is written to its data file and then recorded in its manifest, which is saved
/// before `on_stored` is called with the new entry. After the first failure no further partition
/// or replay is started; those already in flight run to their end.
///
/// A replay is billed per message, which is known only on arrival, so the cap can be exceeded by
/// the messages of the replays in flight when it is reached.
///
/// # Errors
///
/// Returns the first failure: a request or replay that failed, a response that broke the paging
/// or replay contract, a file that could not be written, or [`Error::CreditCapReached`] when
/// `budget` cannot cover the next page or message.
pub fn run<T: Transport>(
    client: &Client<T>,
    replays: &Replays<'_>,
    store: &Store,
    plan: Plan,
    budget: &Budget,
    workers: usize,
    on_stored: &mut dyn FnMut(&Entry, Transfer),
) -> Result<(), Error> {
    let Plan {
        instrument,
        pending,
        mut manifests,
        ..
    } = plan;
    let (replayed, pending): (Vec<Partition>, Vec<Partition>) = pending
        .into_iter()
        .partition(|partition| partition.dataset() == Dataset::L4Diffs);
    let runs = consecutive_runs(&replayed);
    let next = AtomicUsize::new(0);
    let next_run = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let mut first_error = None;

    thread::scope(|scope| {
        let (sender, receiver) = mpsc::channel::<Stored>();
        for _ in 0..replays.connections.clamp(1, runs.len().max(1)) {
            let sender = sender.clone();
            let (instrument, runs, next_run, failed) = (&instrument, &runs, &next_run, &failed);
            scope.spawn(move || {
                while !failed.load(Ordering::Relaxed) {
                    let Some(hours) = runs.get(next_run.fetch_add(1, Ordering::Relaxed)) else {
                        break;
                    };
                    let job = ReplayJob::new(&store.data_root, instrument, hours, budget);
                    if !job.run(replays, &sender) {
                        failed.store(true, Ordering::Relaxed);
                    }
                }
            });
        }
        for _ in 0..workers.clamp(1, pending.len().max(1)) {
            let sender = sender.clone();
            let (instrument, pending, next, failed) = (&instrument, &pending, &next, &failed);
            scope.spawn(move || {
                while !failed.load(Ordering::Relaxed) {
                    let Some(partition) = pending.get(next.fetch_add(1, Ordering::Relaxed)) else {
                        break;
                    };
                    let result = fetch(client, &store.data_root, instrument, *partition, budget);
                    if result.is_err() {
                        failed.store(true, Ordering::Relaxed);
                    }
                    if sender.send((*partition, result)).is_err() {
                        break;
                    }
                }
            });
        }
        drop(sender);

        for (partition, result) in receiver {
            let recorded = result.and_then(|(entry, transfer)| {
                let manifest_path = partition.manifest_path(&instrument);
                record(&mut manifests, &store.manifest_root, manifest_path, entry)
                    .map(|entry| (entry, transfer))
            });
            match recorded {
                Ok((entry, transfer)) => on_stored(&entry, transfer),
                Err(e) => {
                    failed.store(true, Ordering::Relaxed);
                    first_error.get_or_insert(e);
                }
            }
        }
    });

    first_error.map_or(Ok(()), Err)
}

fn consecutive_runs(hours: &[Partition]) -> Vec<Vec<Partition>> {
    let mut runs: Vec<Vec<Partition>> = Vec::new();
    for &hour in hours {
        match runs.last_mut() {
            Some(run)
                if run.len() < REPLAY_HOURS
                    && run
                        .last()
                        .is_some_and(|last| last.end_ms() == hour.start_ms()) =>
            {
                run.push(hour);
            }
            _ => runs.push(vec![hour]),
        }
    }
    runs
}

struct HourFile {
    file_path: PathBuf,
    writer: TableWriter<L4Diff>,
    messages: u32,
}

/// The replays of a run of consecutive hours of L4 diffs, one data file per hour.
struct ReplayJob<'a> {
    data_root: &'a Path,
    instrument: &'a Instrument,
    hours: &'a [Partition],
    budget: &'a Budget,
    /// Index in `hours` of the hour being written.
    next: usize,
    file: Option<HourFile>,
}

impl<'a> ReplayJob<'a> {
    fn new(
        data_root: &'a Path,
        instrument: &'a Instrument,
        hours: &'a [Partition],
        budget: &'a Budget,
    ) -> Self {
        Self {
            data_root,
            instrument,
            hours,
            budget,
            next: 0,
            file: None,
        }
    }

    /// Replays every hour, sending each finished one; returns whether all of them were stored.
    fn run(mut self, replays: &Replays<'_>, sender: &mpsc::Sender<Stored>) -> bool {
        let mut attempt = 1;
        loop {
            let Some(&first) = self.hours.get(self.next) else {
                return true;
            };
            let window = TimeWindow {
                start_ms: first.start_ms(),
                end_ms: self.hours[self.hours.len() - 1].end_ms() - 1,
            };
            let symbol = self.instrument.symbol();
            let result = replays
                .replayer
                .replay(symbol, window, &mut |delivery| {
                    self.deliver(delivery, sender)
                })
                .and_then(|()| {
                    while self.next < self.hours.len() {
                        self.finish_hour(sender)?;
                    }
                    Ok(())
                });
            let Err(e) = result else {
                return true;
            };
            if let Some(file) = self.file.take() {
                // The temporary file is only a leftover; failing to remove it must not hide `e`
                fs::remove_file(tmp_path(&file.file_path)).ok();
            }
            if matches!(e, Error::Transport(_)) && attempt < replays.retry.max_attempts {
                thread::sleep(replays.retry.backoff(attempt));
                attempt += 1;
                continue;
            }
            let failed = self.hours[self.next.min(self.hours.len() - 1)];
            sender.send((failed, Err(e))).ok();
            return false;
        }
    }

    fn deliver(&mut self, delivery: Delivery, sender: &mpsc::Sender<Stored>) -> Result<(), Error> {
        self.budget.reserve(1)?;
        self.budget.settle(1, 1);
        self.file()?.messages += 1;
        let Delivery::Diffs(diffs) = delivery else {
            return Ok(());
        };
        let mut rest = diffs.as_slice();
        while let Some(diff) = rest.first() {
            let hour_end = self.hours[self.next].end_ms();
            if diff.ts_ms >= hour_end {
                self.finish_hour(sender)?;
                if self.next == self.hours.len() {
                    return Err(Error::Protocol {
                        path: WEBSOCKET_PATH.to_owned(),
                        reason: "record outside the requested window",
                        request_id: String::new(),
                    });
                }
                continue;
            }
            let inside = rest.partition_point(|diff| diff.ts_ms < hour_end);
            self.file()?.writer.write(&rest[..inside])?;
            rest = &rest[inside..];
        }
        Ok(())
    }

    fn file(&mut self) -> Result<&mut HourFile, Error> {
        let file = match self.file.take() {
            Some(file) => file,
            None => self.open()?,
        };
        Ok(self.file.insert(file))
    }

    fn open(&self) -> Result<HourFile, Error> {
        let file_path = self
            .data_root
            .join(self.hours[self.next].data_path(self.instrument));
        Ok(HourFile {
            writer: TableWriter::create(&file_path)?,
            file_path,
            messages: 0,
        })
    }

    fn finish_hour(&mut self, sender: &mpsc::Sender<Stored>) -> Result<(), Error> {
        let file = match self.file.take() {
            Some(file) => file,
            None => self.open()?,
        };
        let hour = self.hours[self.next];
        let entry = Entry::new(hour, self.instrument, file.writer.finish()?);
        let transfer = Transfer {
            pages: file.messages,
            credits: u64::from(file.messages),
        };
        sender.send((hour, Ok((entry, transfer)))).ok();
        self.next += 1;
        Ok(())
    }
}

fn record(
    manifests: &mut BTreeMap<String, Manifest>,
    manifest_root: &Path,
    manifest_path: String,
    entry: Entry,
) -> Result<Entry, Error> {
    let manifest = match manifests.entry(manifest_path) {
        Slot::Occupied(slot) => slot.into_mut(),
        Slot::Vacant(slot) => {
            let loaded = Manifest::load(&manifest_root.join(slot.key()))?;
            slot.insert(loaded)
        }
    };
    manifest.insert(entry.clone());
    manifest.save()?;
    Ok(entry)
}

fn fetch<T: Transport>(
    client: &Client<T>,
    data_root: &Path,
    instrument: &Instrument,
    partition: Partition,
    budget: &Budget,
) -> Result<(Entry, Transfer), Error> {
    let job = Job {
        data_root,
        instrument,
        partition,
        budget,
    };
    match partition.dataset() {
        // `run` hands every partition of L4 diffs to a replay, never to this function
        Dataset::L4Diffs => unreachable!("L4 diffs are replayed, not paged"),
        Dataset::L4Checkpoints => job.download::<L4Checkpoint, T>(client, Paging::FirstRecord),
        Dataset::Trades => job.download::<Trade, T>(client, Paging::All),
        Dataset::Funding => job.download::<FundingRate, T>(client, Paging::All),
        Dataset::OpenInterest => job.download::<OpenInterest, T>(client, Paging::All),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Paging {
    /// Follow cursors until the window is exhausted, with the largest page the route accepts.
    All,
    /// Keep only the first record of the window.
    FirstRecord,
}

struct Job<'a> {
    data_root: &'a Path,
    instrument: &'a Instrument,
    partition: Partition,
    budget: &'a Budget,
}

impl Job<'_> {
    fn download<R: Table + PagedRow, T: Transport>(
        &self,
        client: &Client<T>,
        paging: Paging,
    ) -> Result<(Entry, Transfer), Error> {
        let file_path = self
            .data_root
            .join(self.partition.data_path(self.instrument));
        let result = self.stream::<R, T>(client, paging, &file_path);
        if result.is_err() {
            // The temporary file is only a leftover; failing to remove it must not hide `result`
            fs::remove_file(tmp_path(&file_path)).ok();
        }
        result
    }

    fn stream<R: Table + PagedRow, T: Transport>(
        &self,
        client: &Client<T>,
        paging: Paging,
        file_path: &Path,
    ) -> Result<(Entry, Transfer), Error> {
        let window = self.partition.window();
        let limit = match paging {
            Paging::All => R::MAX_LIMIT,
            Paging::FirstRecord => 1,
        };
        let page_bound = u64::from(limit).div_ceil(R::ROWS_PER_CREDIT).max(1);
        let symbol = self.instrument.symbol();
        let protocol = |reason, request_id| Error::Protocol {
            path: R::ROUTE.replace("{symbol}", symbol),
            reason,
            request_id,
        };

        let mut writer = TableWriter::<R>::create(file_path)?;
        let (mut pages, mut credits) = (0, 0);
        let mut cursor: Option<String> = None;
        loop {
            self.budget.reserve(page_bound)?;
            let query = PageQuery {
                window,
                cursor: cursor.as_deref(),
                limit,
            };
            let page = client.page::<R>(symbol, &query).inspect_err(|_| {
                self.budget.settle(page_bound, 0);
            })?;
            let billed = page.billed_credits();
            self.budget.settle(page_bound, billed);
            pages += 1;
            credits += billed;

            let inside = |record: &R| (window.start_ms..=window.end_ms).contains(&record.ts_ms());
            if !page.rows.iter().all(inside) {
                return Err(protocol(
                    "record outside the requested window",
                    page.request_id,
                ));
            }
            writer.write(&page.rows)?;
            if paging == Paging::FirstRecord {
                break;
            }
            match page.next_cursor {
                None => break,
                Some(_) if page.rows.is_empty() => {
                    return Err(protocol("empty page with has_more set", page.request_id));
                }
                Some(next) if cursor.as_ref() == Some(&next) => {
                    return Err(protocol("cursor did not advance", page.request_id));
                }
                Some(next) => cursor = Some(next),
            }
        }

        let entry = Entry::new(self.partition, self.instrument, writer.finish()?);
        Ok((entry, Transfer { pages, credits }))
    }
}

/// Returns the number of rows in the footer of the Parquet file at `path`; `None` when there is
/// no readable Parquet file.
fn stored_rows(path: &Path) -> Option<u64> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(path).ok()?).ok()?;
    u64::try_from(builder.metadata().file_metadata().num_rows()).ok()
}

#[cfg(test)]
mod tests {
    use rstest::{fixture, rstest};
    use serde_json::{Value, json};
    use tempfile::TempDir;

    use super::*;
    use crate::manifest::Source;
    use crate::{
        client::testing::{FakeTransport, client},
        layout::{DAY_MS, HOUR_MS},
        replay::testing::{FakeConnector, batch, completed, replayer, snapshot, started},
    };

    // 2026-11-10T15:00:00Z
    const HOUR_15_MS: i64 = 1_794_322_800_000;
    // 2026-11-10T00:00:00Z
    const DAY_10_MS: i64 = HOUR_15_MS - 15 * HOUR_MS;
    const NOW_MS: i64 = HOUR_15_MS + 30 * DAY_MS;
    const DIFFS_15: &str = "0xarchive/hyperliquid/perp/BTC-USD/l4_book/diffs/2026-11-10/15.parquet";
    const TRADES_10: &str = "0xarchive/hyperliquid/perp/BTC-USD/trades/2026-11-10.parquet";
    const TRADES_MANIFEST: &str = "0xarchive/hyperliquid/perp/BTC-USD/trades/2026-11.jsonl";

    #[fixture]
    fn dir() -> TempDir {
        tempfile::tempdir().unwrap()
    }

    fn store(dir: &TempDir) -> Store {
        Store {
            data_root: dir.path().join("data"),
            manifest_root: dir.path().join("data_manifests"),
        }
    }

    fn plan(store: &Store, datasets: &[Dataset], window: Range<i64>) -> Plan {
        Plan::new(
            store,
            Instrument::new("BTC").unwrap(),
            datasets,
            window,
            NOW_MS,
        )
        .unwrap()
    }

    fn page(data: &[Value], next_cursor: Option<&str>) -> String {
        json!({
            "success": true,
            "data": data,
            "meta": {
                "count": data.len(),
                "has_more": next_cursor.is_some(),
                "next_cursor": next_cursor,
                "request_id": "req-1",
            },
        })
        .to_string()
    }

    fn trade(timestamp: &str) -> Value {
        json!({
            "coin": "BTC",
            "symbol": "BTC",
            "side": "B",
            "price": "74388",
            "size": "0.01011",
            "timestamp": timestamp,
        })
    }

    fn no_replays(replayer: &Replayer) -> Replays<'_> {
        Replays {
            replayer,
            connections: 1,
            retry: RetryPolicy {
                max_attempts: 2,
                base_delay: std::time::Duration::ZERO,
                max_delay: std::time::Duration::ZERO,
            },
        }
    }

    fn pull(
        transport: &FakeTransport,
        store: &Store,
        plan: Plan,
        cap: u64,
    ) -> Vec<(Entry, Transfer)> {
        try_pull(transport, store, plan, &Budget::new(cap), 1).unwrap()
    }

    fn try_pull(
        transport: &FakeTransport,
        store: &Store,
        plan: Plan,
        budget: &Budget,
        workers: usize,
    ) -> Result<Vec<(Entry, Transfer)>, Error> {
        let replayer = replayer(FakeConnector::default());
        let mut stored = Vec::new();
        let mut on_stored = |entry: &Entry, transfer| stored.push((entry.clone(), transfer));
        run(
            &client(transport),
            &no_replays(&replayer),
            store,
            plan,
            budget,
            workers,
            &mut on_stored,
        )?;
        Ok(stored)
    }

    fn files(root: &Path) -> Vec<String> {
        let mut found = Vec::new();
        let mut pending = vec![root.to_owned()];
        while let Some(dir) = pending.pop() {
            for file in fs::read_dir(dir).into_iter().flatten().map(Result::unwrap) {
                if file.file_type().unwrap().is_dir() {
                    pending.push(file.path());
                } else {
                    let relative = file.path().strip_prefix(root).unwrap().to_owned();
                    found.push(relative.to_str().unwrap().to_owned());
                }
            }
        }
        found.sort();
        found
    }

    #[rstest]
    fn test_plan_widens_the_window_to_whole_partitions(dir: TempDir) {
        let window = HOUR_15_MS + 60_000..HOUR_15_MS + HOUR_MS + 1;

        let plan = plan(&store(&dir), &[Dataset::Trades, Dataset::L4Diffs], window);

        let starts: Vec<(Dataset, i64)> = plan
            .pending()
            .iter()
            .map(|partition| (partition.dataset(), partition.start_ms()))
            .collect();
        assert_eq!(
            starts,
            [
                (Dataset::L4Diffs, HOUR_15_MS),
                (Dataset::L4Diffs, HOUR_15_MS + HOUR_MS),
                (Dataset::Trades, HOUR_15_MS - 15 * HOUR_MS),
            ]
        );
        assert!(plan.stored().is_empty());
    }

    #[rstest]
    #[case(HOUR_15_MS..HOUR_15_MS, NOW_MS, "the end is not after the start")]
    #[case(HOUR_15_MS..HOUR_15_MS + 1, HOUR_15_MS + HOUR_MS - 1, "a partition has not ended yet")]
    fn test_plan_rejects_empty_and_unfinished_windows(
        dir: TempDir,
        #[case] window: Range<i64>,
        #[case] now_ms: i64,
        #[case] expected: &str,
    ) {
        let instrument = Instrument::new("BTC").unwrap();

        let result = Plan::new(
            &store(&dir),
            instrument,
            &[Dataset::L4Diffs],
            window,
            now_ms,
        );

        assert!(matches!(result, Err(Error::InvalidWindow { reason, .. }) if reason == expected));
    }

    #[rstest]
    fn test_pages_are_followed_by_cursor_into_one_file(dir: TempDir) {
        let store = store(&dir);
        let first = page(&[trade("2026-11-10T00:00:00.020Z")], Some("cursor 2"));
        let second = page(&[trade("2026-11-10T23:59:59.999Z")], None);
        let transport = FakeTransport::default()
            .respond(200, &first)
            .respond(200, &second);
        let plan = plan(&store, &[Dataset::Trades], HOUR_15_MS..HOUR_15_MS + 1);

        let stored = pull(&transport, &store, plan, 100);

        let urls = transport.urls();
        assert_eq!(urls.len(), 2);
        assert!(urls[0].ends_with(
            "/v1/hyperliquid/trades/BTC?start=1794268800000&end=1794355199999&limit=50000"
        ));
        assert!(urls[1].ends_with("&limit=50000&cursor=cursor%202"));
        let (entry, transfer) = &stored[0];
        assert_eq!(stored.len(), 1);
        assert_eq!(entry.path, TRADES_10);
        assert_eq!(entry.rows, 2);
        assert_eq!(
            *transfer,
            Transfer {
                pages: 2,
                credits: 2
            }
        );
        assert_eq!(
            entry.ts_ms_range,
            Some((DAY_10_MS + 20, DAY_10_MS + DAY_MS - 1))
        );
        assert_eq!(entry.block_range, None);
        assert_eq!(
            entry.source,
            Source {
                dataset: "trades".to_owned(),
                symbol: "BTC".to_owned(),
                start_ms: DAY_10_MS,
                end_ms: DAY_10_MS + DAY_MS - 1,
                api_version: "2026-10-01".to_owned(),
            }
        );
        assert_eq!(files(&store.data_root), [TRADES_10]);
    }

    #[rstest]
    fn test_stored_partition_is_recorded_in_its_monthly_manifest(dir: TempDir) {
        let store = store(&dir);
        let transport = FakeTransport::default().respond(200, &page(&[], None));
        let plan = plan(&store, &[Dataset::Trades], HOUR_15_MS..HOUR_15_MS + 1);

        let stored = pull(&transport, &store, plan, 100);

        assert_eq!(files(&store.manifest_root), [TRADES_MANIFEST]);
        let manifest = Manifest::load(&store.manifest_root.join(TRADES_MANIFEST)).unwrap();
        let entry = &stored[0].0;
        assert_eq!(manifest.entries().collect::<Vec<_>>(), [entry]);
        assert_eq!((entry.rows, entry.ts_ms_range), (0, None));
    }

    #[rstest]
    fn test_second_run_requests_nothing(dir: TempDir) {
        let store = store(&dir);
        let window = HOUR_15_MS..HOUR_15_MS + 1;
        let transport = FakeTransport::default().respond(200, &page(&[], None));
        pull(
            &transport,
            &store,
            plan(&store, &[Dataset::Trades], window.clone()),
            100,
        );

        let again = plan(&store, &[Dataset::Trades], window);
        let (pending, done) = (again.pending().len(), again.stored().len());
        let stored = pull(&transport, &store, again, 100);

        assert_eq!((pending, done), (0, 1));
        assert!(stored.is_empty());
        assert_eq!(transport.urls().len(), 1);
    }

    #[rstest]
    fn test_file_without_manifest_entry_is_pulled_again(dir: TempDir) {
        let store = store(&dir);
        let orphan = store.data_root.join(TRADES_10);
        fs::create_dir_all(orphan.parent().unwrap()).unwrap();
        fs::write(&orphan, b"interrupted before the manifest was saved").unwrap();
        let transport = FakeTransport::default().respond(200, &page(&[], None));
        let plan = plan(&store, &[Dataset::Trades], HOUR_15_MS..HOUR_15_MS + 1);

        let stored = pull(&transport, &store, plan, 100);

        assert_eq!(stored.len(), 1);
        assert_eq!(stored_rows(&orphan), Some(0));
    }

    #[rstest]
    fn test_checkpoint_keeps_the_first_record_and_ignores_the_cursor(dir: TempDir) {
        let store = store(&dir);
        let body = include_str!("../test_data/l4_checkpoint_page.json");
        let transport = FakeTransport::default().respond(200, body);
        let plan = plan(
            &store,
            &[Dataset::L4Checkpoints],
            HOUR_15_MS..HOUR_15_MS + 1,
        );

        let stored = pull(&transport, &store, plan, 1);

        let urls = transport.urls();
        assert_eq!(urls.len(), 1);
        assert!(urls[0].ends_with(
            "/v1/hyperliquid/orderbook/BTC/l4/history?start=1794322800000&end=1794326399999&limit=1"
        ));
        let (entry, transfer) = &stored[0];
        assert_eq!((entry.rows, transfer.pages, transfer.credits), (4, 1, 1));
        assert_eq!(entry.block_range, Some((1_216_268_997, 1_216_268_997)));
    }

    #[rstest]
    fn test_daily_datasets_use_their_own_routes_and_limits(dir: TempDir) {
        let store = store(&dir);
        let transport = FakeTransport::default()
            .respond(200, &page(&[], None))
            .respond(200, &page(&[], None))
            .respond(200, &page(&[], None));
        let datasets = [Dataset::Trades, Dataset::Funding, Dataset::OpenInterest];
        let plan = plan(&store, &datasets, HOUR_15_MS..HOUR_15_MS + 1);

        pull(&transport, &store, plan, 100);

        let day = "start=1794268800000&end=1794355199999";
        let targets: Vec<String> = transport
            .urls()
            .iter()
            .map(|url| url.split_once("/v1/hyperliquid/").unwrap().1.to_owned())
            .collect();
        assert_eq!(
            targets,
            [
                format!("trades/BTC?{day}&limit=50000"),
                format!("funding/BTC?{day}&limit=1000"),
                format!("openinterest/BTC?{day}&limit=1000"),
            ]
        );
        assert_eq!(
            files(&store.data_root),
            [
                "0xarchive/hyperliquid/perp/BTC-USD/funding/2026-11-10.parquet",
                "0xarchive/hyperliquid/perp/BTC-USD/open_interest/2026-11-10.parquet",
                "0xarchive/hyperliquid/perp/BTC-USD/trades/2026-11-10.parquet",
            ]
        );
    }

    #[rstest]
    fn test_cap_stops_before_the_page_it_cannot_cover(dir: TempDir) {
        let store = store(&dir);
        let first = page(&[trade("2026-11-10T00:00:00.020Z")], Some("cursor-2"));
        let transport = FakeTransport::default().respond(200, &first);
        let plan = plan(&store, &[Dataset::Trades], HOUR_15_MS..HOUR_15_MS + 1);
        // A page of trades may bill up to 50 credits
        let budget = Budget::new(50);

        let result = try_pull(&transport, &store, plan, &budget, 1);

        assert!(matches!(
            result,
            Err(Error::CreditCapReached { cap: 50, spent: 1 })
        ));
        assert_eq!(budget.spent(), 1);
        assert_eq!(transport.urls().len(), 1);
        assert!(files(&store.data_root).is_empty());
        assert!(files(&store.manifest_root).is_empty());
    }

    #[rstest]
    fn test_failed_request_releases_its_reservation(dir: TempDir) {
        let store = store(&dir);
        let rejected = include_str!("../test_data/error_invalid_parameter.json");
        let transport = FakeTransport::default().respond(400, rejected);
        let plan = plan(&store, &[Dataset::Trades], HOUR_15_MS..HOUR_15_MS + 1);
        let budget = Budget::new(100);

        let result = try_pull(&transport, &store, plan, &budget, 1);

        assert!(matches!(result, Err(Error::Api { status: 400, .. })));
        assert_eq!(budget.spent(), 0);
        assert!(files(&store.data_root).is_empty());
    }

    #[rstest]
    fn test_failure_keeps_earlier_partitions_and_starts_no_more(dir: TempDir) {
        let store = store(&dir);
        let rejected = include_str!("../test_data/error_invalid_parameter.json");
        let transport = FakeTransport::default()
            .respond(200, &page(&[], None))
            .respond(400, rejected);
        let window = DAY_10_MS..DAY_10_MS + 3 * DAY_MS;
        let plan = plan(&store, &[Dataset::Trades], window.clone());

        let result = try_pull(&transport, &store, plan, &Budget::new(1_000), 1);

        assert!(matches!(result, Err(Error::Api { status: 400, .. })));
        assert_eq!(transport.urls().len(), 2);
        assert_eq!(files(&store.data_root), [TRADES_10]);
        let again = self::plan(&store, &[Dataset::Trades], window);
        assert_eq!((again.stored().len(), again.pending().len()), (1, 2));
    }

    #[rstest]
    #[case(page(&[trade("2026-11-11T00:00:00.000Z")], None), "record outside the requested window")]
    #[case(page(&[], Some("cursor-2")), "empty page with has_more set")]
    fn test_page_that_breaks_the_contract_fails_the_partition(
        dir: TempDir,
        #[case] body: String,
        #[case] expected: &str,
    ) {
        let store = store(&dir);
        let transport = FakeTransport::default().respond(200, &body);
        let plan = plan(&store, &[Dataset::Trades], HOUR_15_MS..HOUR_15_MS + 1);

        let result = try_pull(&transport, &store, plan, &Budget::new(100), 1);

        assert!(matches!(result, Err(Error::Protocol { reason, .. }) if reason == expected));
        assert!(files(&store.data_root).is_empty());
    }

    #[rstest]
    fn test_repeated_cursor_fails_instead_of_looping(dir: TempDir) {
        let store = store(&dir);
        let body = page(&[trade("2026-11-10T00:00:00.020Z")], Some("cursor-2"));
        let transport = FakeTransport::default()
            .respond(200, &body)
            .respond(200, &body);
        let plan = plan(&store, &[Dataset::Trades], HOUR_15_MS..HOUR_15_MS + 1);

        let result = try_pull(&transport, &store, plan, &Budget::new(100), 1);

        assert!(matches!(
            result,
            Err(Error::Protocol {
                reason: "cursor did not advance",
                ..
            })
        ));
    }

    #[rstest]
    fn test_workers_store_every_partition_once(dir: TempDir) {
        let store = store(&dir);
        let mut transport = FakeTransport::default();
        for _ in 0..8 {
            transport = transport.respond(200, &page(&[], None));
        }
        let plan = plan(
            &store,
            &[Dataset::Trades],
            DAY_10_MS..DAY_10_MS + 8 * DAY_MS,
        );
        let budget = Budget::new(1_000);

        let stored = try_pull(&transport, &store, plan, &budget, 3).unwrap();

        let mut stored: Vec<Entry> = stored.into_iter().map(|(entry, _)| entry).collect();
        stored.sort_by(|a, b| a.path.cmp(&b.path));
        let days: Vec<&str> = stored
            .iter()
            .map(|entry| &entry.path[TRADES_10.len() - 18..])
            .collect();
        assert_eq!(
            days,
            [
                "2026-11-10.parquet",
                "2026-11-11.parquet",
                "2026-11-12.parquet",
                "2026-11-13.parquet",
                "2026-11-14.parquet",
                "2026-11-15.parquet",
                "2026-11-16.parquet",
                "2026-11-17.parquet"
            ]
        );
        assert_eq!(budget.spent(), 8);
        let manifest = Manifest::load(&store.manifest_root.join(TRADES_MANIFEST)).unwrap();
        assert_eq!(manifest.entries().cloned().collect::<Vec<_>>(), stored);
    }

    fn replay_pull(
        connector: FakeConnector,
        store: &Store,
        plan: Plan,
        budget: &Budget,
    ) -> Result<Vec<(Entry, Transfer)>, Error> {
        let replayer = replayer(connector);
        let replays = Replays {
            replayer: &replayer,
            connections: 1,
            retry: RetryPolicy {
                max_attempts: 2,
                base_delay: std::time::Duration::ZERO,
                max_delay: std::time::Duration::ZERO,
            },
        };
        let transport = FakeTransport::default();
        let mut stored = Vec::new();
        let mut on_stored = |entry: &Entry, transfer| stored.push((entry.clone(), transfer));
        run(
            &client(&transport),
            &replays,
            store,
            plan,
            budget,
            1,
            &mut on_stored,
        )?;
        Ok(stored)
    }

    #[rstest]
    fn test_replay_splits_its_diffs_into_one_file_per_hour(dir: TempDir) {
        let store = store(&dir);
        let connector = FakeConnector::default().connection(&[
            started(),
            snapshot(),
            batch(&[(HOUR_15_MS - 1, 99), (HOUR_15_MS + 20, 100)]),
            batch(&[(HOUR_15_MS + HOUR_MS - 1, 101), (HOUR_15_MS + HOUR_MS, 102)]),
            completed(),
        ]);
        let sent = connector.sent();
        let plan = plan(
            &store,
            &[Dataset::L4Diffs],
            HOUR_15_MS..HOUR_15_MS + 3 * HOUR_MS,
        );
        let budget = Budget::new(100);

        let stored = replay_pull(connector, &store, plan, &budget).unwrap();

        let summary: Vec<_> = stored
            .iter()
            .map(|(entry, transfer)| (entry.rows, entry.block_range, transfer.pages))
            .collect();
        assert_eq!(
            summary,
            [
                (2, Some((100, 101)), 3),
                (1, Some((102, 102)), 0),
                (0, None, 0)
            ]
        );
        assert_eq!(budget.spent(), 3);
        assert_eq!(stored[0].0.path, DIFFS_15);
        assert_eq!(
            stored[0].0.source,
            Source {
                dataset: "l4_book/diffs".to_owned(),
                symbol: "BTC".to_owned(),
                start_ms: HOUR_15_MS,
                end_ms: HOUR_15_MS + HOUR_MS - 1,
                api_version: "2026-10-01".to_owned(),
            }
        );
        assert_eq!(sent.lock().unwrap().len(), 1);
        assert_eq!(files(&store.data_root).len(), 3);
    }

    #[rstest]
    fn test_dropped_replay_keeps_finished_hours_and_restarts_at_the_next(dir: TempDir) {
        let store = store(&dir);
        let connector = FakeConnector::default()
            .connection(&[
                started(),
                batch(&[(HOUR_15_MS + 20, 100), (HOUR_15_MS + HOUR_MS, 101)]),
            ])
            .connection(&[
                started(),
                batch(&[(HOUR_15_MS + HOUR_MS, 101)]),
                completed(),
            ]);
        let sent = connector.sent();
        let plan = plan(
            &store,
            &[Dataset::L4Diffs],
            HOUR_15_MS..HOUR_15_MS + 2 * HOUR_MS,
        );

        let stored = replay_pull(connector, &store, plan, &Budget::new(100)).unwrap();

        let rows: Vec<u64> = stored.iter().map(|(entry, _)| entry.rows).collect();
        assert_eq!(rows, [1, 1]);
        let starts: Vec<i64> = sent
            .lock()
            .unwrap()
            .iter()
            .map(|command| {
                serde_json::from_str::<Value>(command).unwrap()["start"]
                    .as_i64()
                    .unwrap()
            })
            .collect();
        assert_eq!(starts, [HOUR_15_MS, HOUR_15_MS + HOUR_MS]);
        assert_eq!(stored[1].0.source.start_ms, HOUR_15_MS + HOUR_MS);
        assert_eq!(files(&store.data_root).len(), 2);
    }

    #[rstest]
    fn test_replay_that_keeps_failing_stores_nothing_of_its_hour(dir: TempDir) {
        let store = store(&dir);
        let connector = FakeConnector::default()
            .refuse("HTTP 429")
            .refuse("HTTP 429");
        let plan = plan(&store, &[Dataset::L4Diffs], HOUR_15_MS..HOUR_15_MS + 1);

        let result = replay_pull(connector, &store, plan, &Budget::new(100));

        assert!(matches!(result, Err(Error::Transport(_))));
        assert!(files(&store.data_root).is_empty());
        assert!(files(&store.manifest_root).is_empty());
    }

    #[rstest]
    fn test_replay_stops_at_the_credit_cap(dir: TempDir) {
        let store = store(&dir);
        let connector = FakeConnector::default().connection(&[
            started(),
            snapshot(),
            batch(&[(HOUR_15_MS + 20, 100)]),
            completed(),
        ]);
        let plan = plan(&store, &[Dataset::L4Diffs], HOUR_15_MS..HOUR_15_MS + 1);
        let budget = Budget::new(1);

        let result = replay_pull(connector, &store, plan, &budget);

        assert!(matches!(
            result,
            Err(Error::CreditCapReached { cap: 1, .. })
        ));
        assert!(files(&store.data_root).is_empty());
    }
}
