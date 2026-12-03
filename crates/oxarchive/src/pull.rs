//! Downloads partitions into the data tree and records them in manifests.

use std::{
    collections::{BTreeMap, btree_map::Entry as Slot},
    fs,
    ops::Range,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        mpsc,
    },
    thread,
};

use crate::{
    client::{API_VERSION, Client, PageQuery, Transport},
    error::Error,
    layout::{Dataset, Instrument, Partition},
    manifest::{Entry, Manifest, SourceRequest},
    models::{FundingRate, L4Checkpoint, L4Diff, OpenInterest, Trade},
    table::Table,
    writer::{TableWriter, tmp_path},
};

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
            let mut partition = Partition::containing(dataset, window.start)?;
            while partition.start_ms() < window.end {
                if partition.end_ms() > now_ms {
                    return Err(invalid("a partition has not ended yet"));
                }
                plan.add(store, partition)?;
                partition = Partition::containing(dataset, partition.end_ms())?;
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
        let on_disk = fs::metadata(store.data_root.join(&data_path)).map(|file| file.len());
        if recorded.is_some_and(|entry| on_disk.is_ok_and(|bytes| bytes == entry.bytes)) {
            self.stored.push(partition);
        } else {
            self.pending.push(partition);
        }
        Ok(())
    }
}

/// Downloads the pending partitions of `plan` on up to `workers` threads.
///
/// Each partition is written to its data file and then recorded in its manifest, which is saved
/// before `on_stored` is called with the new entry. After the first failure no further partition
/// is started; partitions already in flight run to their end.
///
/// # Errors
///
/// Returns the first failure: a request that failed, a response that broke the paging contract,
/// a file that could not be written, or [`Error::CreditCapReached`] when `budget` cannot cover
/// the next page.
pub fn run<T: Transport>(
    client: &Client<T>,
    store: &Store,
    plan: Plan,
    budget: &Budget,
    workers: usize,
    on_stored: &mut dyn FnMut(&Entry),
) -> Result<(), Error> {
    let Plan {
        instrument,
        pending,
        mut manifests,
        ..
    } = plan;
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let mut first_error = None;

    thread::scope(|scope| {
        let (sender, receiver) = mpsc::channel();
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
            let recorded = result.and_then(|entry| {
                let manifest_path = partition.manifest_path(&instrument);
                record(&mut manifests, &store.manifest_root, manifest_path, entry)
            });
            match recorded {
                Ok(entry) => on_stored(&entry),
                Err(e) => {
                    failed.store(true, Ordering::Relaxed);
                    first_error.get_or_insert(e);
                }
            }
        }
    });

    first_error.map_or(Ok(()), Err)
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
) -> Result<Entry, Error> {
    let job = Job {
        data_root,
        instrument,
        partition,
        budget,
    };
    match partition.dataset() {
        Dataset::L4Diffs => job.download::<L4Diff, T>(client, Paging::All),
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
    fn download<R: Table, T: Transport>(
        &self,
        client: &Client<T>,
        paging: Paging,
    ) -> Result<Entry, Error> {
        let data_path = self.partition.data_path(self.instrument);
        let file_path = self.data_root.join(&data_path);
        let result = self.stream::<R, T>(client, paging, data_path, &file_path);
        if result.is_err() {
            // The temporary file is only a leftover; failing to remove it must not hide `result`
            fs::remove_file(tmp_path(&file_path)).ok();
        }
        result
    }

    fn stream<R: Table, T: Transport>(
        &self,
        client: &Client<T>,
        paging: Paging,
        data_path: String,
        file_path: &Path,
    ) -> Result<Entry, Error> {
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

        let request = SourceRequest {
            route: R::ROUTE.to_owned(),
            symbol: symbol.to_owned(),
            start_ms: window.start_ms,
            end_ms: window.end_ms,
            limit,
            api_version: API_VERSION.to_owned(),
        };
        Ok(Entry::new(
            data_path,
            writer.finish()?,
            request,
            pages,
            credits,
        ))
    }
}

#[cfg(test)]
mod tests {
    use rstest::{fixture, rstest};
    use serde_json::{Value, json};
    use tempfile::TempDir;

    use super::*;
    use crate::{
        client::testing::{FakeTransport, client},
        layout::{DAY_MS, HOUR_MS},
    };

    // 2026-11-10T15:00:00Z
    const HOUR_15_MS: i64 = 1_794_322_800_000;
    const NOW_MS: i64 = HOUR_15_MS + 30 * DAY_MS;
    const DIFFS_15: &str = "0xarchive/hyperliquid/perp/BTC-USD/l4_book/diffs/2026-11-10/15.parquet";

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

    fn diff(timestamp: &str, block_number: u64) -> Value {
        json!({
            "timestamp": timestamp,
            "block_number": block_number,
            "seq": 0,
            "oid": block_number + 1_000,
            "user_address": "0x023a3d058020fb76cca98f01b3c48c8938a22355",
            "coin": "BTC",
            "side": "B",
            "price": 74387.0,
            "diff_type": "new",
            "new_size": 0.5,
        })
    }

    fn pull(transport: &FakeTransport, store: &Store, plan: Plan, cap: u64) -> Vec<Entry> {
        try_pull(transport, store, plan, &Budget::new(cap), 1).unwrap()
    }

    fn try_pull(
        transport: &FakeTransport,
        store: &Store,
        plan: Plan,
        budget: &Budget,
        workers: usize,
    ) -> Result<Vec<Entry>, Error> {
        let mut stored = Vec::new();
        let mut on_stored = |entry: &Entry| stored.push(entry.clone());
        run(
            &client(transport),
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
        let first = page(&[diff("2026-11-10T15:00:00.020Z", 100)], Some("cursor 2"));
        let second = page(&[diff("2026-11-10T15:59:59.999Z", 101)], None);
        let transport = FakeTransport::default()
            .respond(200, &first)
            .respond(200, &second);
        let plan = plan(&store, &[Dataset::L4Diffs], HOUR_15_MS..HOUR_15_MS + 1);

        let stored = pull(&transport, &store, plan, 100);

        let urls = transport.urls();
        assert_eq!(urls.len(), 2);
        assert!(urls[0].ends_with(
            "/v1/hyperliquid/orderbook/BTC/l4/diffs?start=1794322800000&end=1794326399999&limit=10000"
        ));
        assert!(urls[1].ends_with("&limit=10000&cursor=cursor%202"));
        let entry = &stored[0];
        assert_eq!(stored.len(), 1);
        assert_eq!(entry.path, DIFFS_15);
        assert_eq!((entry.rows, entry.pages, entry.credits), (2, 2, 2));
        assert_eq!(
            entry.ts_ms_range,
            Some((HOUR_15_MS + 20, HOUR_15_MS + HOUR_MS - 1))
        );
        assert_eq!(entry.block_range, Some((100, 101)));
        assert_eq!(
            entry.request,
            SourceRequest {
                route: "/v1/hyperliquid/orderbook/{symbol}/l4/diffs".to_owned(),
                symbol: "BTC".to_owned(),
                start_ms: HOUR_15_MS,
                end_ms: HOUR_15_MS + HOUR_MS - 1,
                limit: 10_000,
                api_version: "2026-10-01".to_owned(),
            }
        );
        assert_eq!(files(&store.data_root), [DIFFS_15]);
        assert_eq!(
            fs::metadata(store.data_root.join(DIFFS_15)).unwrap().len(),
            entry.bytes
        );
    }

    #[rstest]
    fn test_stored_partition_is_recorded_in_its_monthly_manifest(dir: TempDir) {
        let store = store(&dir);
        let transport = FakeTransport::default().respond(200, &page(&[], None));
        let plan = plan(&store, &[Dataset::L4Diffs], HOUR_15_MS..HOUR_15_MS + 1);

        let stored = pull(&transport, &store, plan, 100);

        let manifest_path = "0xarchive/hyperliquid/perp/BTC-USD/l4_book/diffs/2026-11.jsonl";
        assert_eq!(files(&store.manifest_root), [manifest_path]);
        let manifest = Manifest::load(&store.manifest_root.join(manifest_path)).unwrap();
        assert_eq!(manifest.entries().collect::<Vec<_>>(), [&stored[0]]);
        assert_eq!((stored[0].rows, stored[0].ts_ms_range), (0, None));
    }

    #[rstest]
    fn test_second_run_requests_nothing(dir: TempDir) {
        let store = store(&dir);
        let window = HOUR_15_MS..HOUR_15_MS + 1;
        let transport = FakeTransport::default().respond(200, &page(&[], None));
        pull(
            &transport,
            &store,
            plan(&store, &[Dataset::L4Diffs], window.clone()),
            100,
        );

        let again = plan(&store, &[Dataset::L4Diffs], window);
        let (pending, done) = (again.pending().len(), again.stored().len());
        let stored = pull(&transport, &store, again, 100);

        assert_eq!((pending, done), (0, 1));
        assert!(stored.is_empty());
        assert_eq!(transport.urls().len(), 1);
    }

    #[rstest]
    fn test_file_without_manifest_entry_is_pulled_again(dir: TempDir) {
        let store = store(&dir);
        let orphan = store.data_root.join(DIFFS_15);
        fs::create_dir_all(orphan.parent().unwrap()).unwrap();
        fs::write(&orphan, b"interrupted before the manifest was saved").unwrap();
        let transport = FakeTransport::default().respond(200, &page(&[], None));
        let plan = plan(&store, &[Dataset::L4Diffs], HOUR_15_MS..HOUR_15_MS + 1);

        let stored = pull(&transport, &store, plan, 100);

        assert_eq!(fs::metadata(&orphan).unwrap().len(), stored[0].bytes);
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
        let entry = &stored[0];
        assert_eq!((entry.rows, entry.pages, entry.credits), (4, 1, 1));
        assert_eq!(entry.request.limit, 1);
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
        let first = page(&[diff("2026-11-10T15:00:00.020Z", 100)], Some("cursor-2"));
        let transport = FakeTransport::default().respond(200, &first);
        let plan = plan(&store, &[Dataset::L4Diffs], HOUR_15_MS..HOUR_15_MS + 1);
        let budget = Budget::new(2);

        let result = try_pull(&transport, &store, plan, &budget, 1);

        assert!(matches!(
            result,
            Err(Error::CreditCapReached { cap: 2, spent: 1 })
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
        let plan = plan(&store, &[Dataset::L4Diffs], HOUR_15_MS..HOUR_15_MS + 1);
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
        let plan = plan(
            &store,
            &[Dataset::L4Diffs],
            HOUR_15_MS..HOUR_15_MS + 3 * HOUR_MS,
        );

        let result = try_pull(&transport, &store, plan, &Budget::new(100), 1);

        assert!(matches!(result, Err(Error::Api { status: 400, .. })));
        assert_eq!(transport.urls().len(), 2);
        assert_eq!(files(&store.data_root), [DIFFS_15]);
        let again = self::plan(
            &store,
            &[Dataset::L4Diffs],
            HOUR_15_MS..HOUR_15_MS + 3 * HOUR_MS,
        );
        assert_eq!((again.stored().len(), again.pending().len()), (1, 2));
    }

    #[rstest]
    #[case(page(&[diff("2026-11-10T16:00:00.000Z", 100)], None), "record outside the requested window")]
    #[case(page(&[], Some("cursor-2")), "empty page with has_more set")]
    fn test_page_that_breaks_the_contract_fails_the_partition(
        dir: TempDir,
        #[case] body: String,
        #[case] expected: &str,
    ) {
        let store = store(&dir);
        let transport = FakeTransport::default().respond(200, &body);
        let plan = plan(&store, &[Dataset::L4Diffs], HOUR_15_MS..HOUR_15_MS + 1);

        let result = try_pull(&transport, &store, plan, &Budget::new(100), 1);

        assert!(matches!(result, Err(Error::Protocol { reason, .. }) if reason == expected));
        assert!(files(&store.data_root).is_empty());
    }

    #[rstest]
    fn test_repeated_cursor_fails_instead_of_looping(dir: TempDir) {
        let store = store(&dir);
        let body = page(&[diff("2026-11-10T15:00:00.020Z", 100)], Some("cursor-2"));
        let transport = FakeTransport::default()
            .respond(200, &body)
            .respond(200, &body);
        let plan = plan(&store, &[Dataset::L4Diffs], HOUR_15_MS..HOUR_15_MS + 1);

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
            &[Dataset::L4Diffs],
            HOUR_15_MS..HOUR_15_MS + 8 * HOUR_MS,
        );
        let budget = Budget::new(100);

        let mut stored = try_pull(&transport, &store, plan, &budget, 3).unwrap();

        stored.sort_by(|a, b| a.path.cmp(&b.path));
        let hours: Vec<&str> = stored
            .iter()
            .map(|entry| &entry.path[DIFFS_15.len() - 10..])
            .collect();
        assert_eq!(
            hours,
            [
                "15.parquet",
                "16.parquet",
                "17.parquet",
                "18.parquet",
                "19.parquet",
                "20.parquet",
                "21.parquet",
                "22.parquet"
            ]
        );
        assert_eq!(budget.spent(), 8);
        let manifest_path = "0xarchive/hyperliquid/perp/BTC-USD/l4_book/diffs/2026-11.jsonl";
        let manifest = Manifest::load(&store.manifest_root.join(manifest_path)).unwrap();
        assert_eq!(manifest.entries().cloned().collect::<Vec<_>>(), stored);
    }
}
