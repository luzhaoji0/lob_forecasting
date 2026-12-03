//! Checks stored data against its manifests and replays the L4 book between checkpoints.

use std::{
    collections::{BTreeMap, HashMap},
    fs::File,
    io,
    ops::Range,
    path::Path,
};

use arrow_array::{
    Array, ArrowPrimitiveType, PrimitiveArray, RecordBatch, StringArray,
    cast::AsArray,
    types::{Float64Type, UInt32Type, UInt64Type},
};
use lob_forecasting_core::l4_book::{L4Book, Order, Side};
use parquet::{
    arrow::{
        ProjectionMask,
        arrow_reader::{ParquetRecordBatchReader, ParquetRecordBatchReaderBuilder},
    },
    errors::ParquetError,
};

use crate::{
    error::Error,
    layout::{Dataset, Instrument, Partition},
    manifest::{Entry, Manifest},
    pull::Store,
    writer,
};

const BATCH_ROWS: usize = 65_536;

/// How a data file compares with its manifest entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileStatus {
    /// Size, SHA-256 and row count match the entry.
    Intact,
    /// The file does not exist.
    Missing,
    /// The file size differs from the entry.
    SizeDiffers,
    /// The SHA-256 differs from the entry.
    DigestDiffers,
    /// The number of Parquet rows differs from the entry.
    RowCountDiffers,
}

/// Returns each partition of `datasets` that overlaps `window`, a half-open range of Unix
/// milliseconds, with its manifest entry when one is recorded.
///
/// # Errors
///
/// Returns an error if a manifest cannot be read.
pub fn recorded(
    store: &Store,
    instrument: &Instrument,
    datasets: &[Dataset],
    window: &Range<i64>,
) -> Result<Vec<(Partition, Option<Entry>)>, Error> {
    let mut manifests = BTreeMap::new();
    let mut partitions = Vec::new();
    for dataset in Dataset::ALL
        .into_iter()
        .filter(|dataset| datasets.contains(dataset))
    {
        for partition in Partition::covering(dataset, window)? {
            let manifest_path = partition.manifest_path(instrument);
            if !manifests.contains_key(&manifest_path) {
                let manifest = Manifest::load(&store.manifest_root.join(&manifest_path))?;
                manifests.insert(manifest_path.clone(), manifest);
            }
            let entry = manifests[&manifest_path].get(&partition.data_path(instrument));
            partitions.push((partition, entry.cloned()));
        }
    }
    Ok(partitions)
}

/// Compares the data file of `entry` under `data_root` with what the entry records.
///
/// # Errors
///
/// Returns an error if the file exists but cannot be read.
pub fn check_file(data_root: &Path, entry: &Entry) -> Result<FileStatus, Error> {
    let path = data_root.join(&entry.path);
    let mut file = match File::open(&path) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(FileStatus::Missing),
        Err(e) => return Err(Error::io(&path)(e)),
    };
    if file.metadata().map_err(Error::io(&path))?.len() != entry.bytes {
        return Ok(FileStatus::SizeDiffers);
    }
    if writer::sha256(&mut file).map_err(Error::io(&path))? != entry.sha256 {
        return Ok(FileStatus::DigestDiffers);
    }
    let reader = ParquetRecordBatchReaderBuilder::try_new(file).map_err(Error::parquet(&path))?;
    let rows = reader.metadata().file_metadata().num_rows();
    if u64::try_from(rows).ok() != Some(entry.rows) {
        return Ok(FileStatus::RowCountDiffers);
    }
    Ok(FileStatus::Intact)
}

/// How the stored checkpoint of an hour compares with the book replayed up to its block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckpointStatus {
    /// No checkpoint is stored for the hour.
    Absent,
    /// No replayed book preceded the checkpoint; the replay starts from it.
    Anchor,
    /// The replayed book holds the same orders with the same sizes in the same queue order.
    Reproduced,
    /// The replayed book differs from the checkpoint.
    Diverged(BookDifference),
}

/// Number of orders by which a replayed book differs from a checkpoint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BookDifference {
    /// Orders in the checkpoint that the replayed book lacks.
    pub missing: u64,
    /// Orders in the replayed book that the checkpoint lacks.
    pub unexpected: u64,
    /// Orders in both with another side, price or size.
    pub changed: u64,
    /// Positions holding another order, counted when both books hold the same orders.
    pub requeued: u64,
}

/// Result of replaying one stored hour of L4 diffs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HourReplay {
    /// The hour, as a partition of [`Dataset::L4Diffs`].
    pub partition: Partition,
    /// Diffs read.
    pub diffs: u64,
    /// Diffs whose `(block_number, seq)` does not exceed that of the diff before.
    pub out_of_order: u64,
    /// Diffs the replayed book refused, such as an update of an order it does not hold.
    pub rejected: u64,
    /// Outcome for the checkpoint of the hour.
    pub checkpoint: CheckpointStatus,
}

/// Replays the stored L4 diffs of `window`, a half-open range of Unix milliseconds, hour by hour
/// and compares the book with each stored checkpoint.
///
/// The replay starts at the first checkpoint. Diffs up to the block of the next checkpoint are
/// applied in file order, the book is compared with that checkpoint, and the replay continues
/// from the checkpoint. An hour whose diff file is absent is skipped and ends the running book,
/// so the checkpoint after it is an anchor again. `on_hour` is called after each replayed hour.
///
/// # Errors
///
/// Returns an error if a stored file cannot be read or lacks the columns of its dataset.
pub fn replay(
    data_root: &Path,
    instrument: &Instrument,
    window: &Range<i64>,
    on_hour: &mut dyn FnMut(&HourReplay),
) -> Result<(), Error> {
    let mut book: Option<L4Book> = None;
    let mut last_key = None;
    for partition in Partition::covering(Dataset::L4Diffs, window)? {
        let diffs_path = data_root.join(partition.data_path(instrument));
        let Some(batches) = open(&diffs_path, DiffColumns::NAMES)? else {
            book = None;
            last_key = None;
            continue;
        };
        let checkpoints = Partition::containing(Dataset::L4Checkpoints, partition.start_ms())?;
        let mut checkpoint = Checkpoint::read(&data_root.join(checkpoints.data_path(instrument)))?;
        let mut hour = HourReplay {
            partition,
            diffs: 0,
            out_of_order: 0,
            rejected: 0,
            checkpoint: CheckpointStatus::Absent,
        };

        for batch in batches {
            let batch = batch.map_err(|e| Error::parquet(&diffs_path)(e.into()))?;
            let columns = DiffColumns::new(&batch, &diffs_path)?;
            for row in 0..batch.num_rows() {
                let key = (columns.block_number.value(row), columns.seq.value(row));
                if last_key.is_some_and(|last| key <= last) {
                    hour.out_of_order += 1;
                }
                last_key = Some(key);
                if let Some(pending) = checkpoint.take_if(|pending| key.0 > pending.last_block) {
                    hour.checkpoint = pending.settle(&mut book, &checkpoints, instrument)?;
                }
                if let Some(book) = &mut book
                    && !columns.apply(row, book)
                {
                    hour.rejected += 1;
                }
                hour.diffs += 1;
            }
        }
        if let Some(pending) = checkpoint {
            hour.checkpoint = pending.settle(&mut book, &checkpoints, instrument)?;
        }
        on_hour(&hour);
    }
    Ok(())
}

fn open(path: &Path, columns: &[&str]) -> Result<Option<ParquetRecordBatchReader>, Error> {
    let file = match File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(Error::io(path)(e)),
    };
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).map_err(Error::parquet(path))?;
    let projection = ProjectionMask::columns(builder.parquet_schema(), columns.iter().copied());
    let reader = builder
        .with_projection(projection)
        .with_batch_size(BATCH_ROWS)
        .build();
    reader.map(Some).map_err(Error::parquet(path))
}

fn invalid(path: &Path, reason: String) -> Error {
    Error::parquet(path)(ParquetError::General(reason))
}

fn primitive<'a, T: ArrowPrimitiveType>(
    batch: &'a RecordBatch,
    name: &str,
    path: &Path,
) -> Result<&'a PrimitiveArray<T>, Error> {
    batch
        .column_by_name(name)
        .and_then(|column| column.as_primitive_opt::<T>())
        .ok_or_else(|| invalid(path, format!("column {name} is absent or has another type")))
}

fn strings<'a>(batch: &'a RecordBatch, name: &str, path: &Path) -> Result<&'a StringArray, Error> {
    batch
        .column_by_name(name)
        .and_then(|column| column.as_string_opt::<i32>())
        .ok_or_else(|| invalid(path, format!("column {name} is absent or has another type")))
}

fn side(code: &str) -> Option<Side> {
    match code {
        "B" => Some(Side::Bid),
        "A" => Some(Side::Ask),
        _ => None,
    }
}

struct DiffColumns<'a> {
    block_number: &'a PrimitiveArray<UInt64Type>,
    seq: &'a PrimitiveArray<UInt32Type>,
    oid: &'a PrimitiveArray<UInt64Type>,
    side: &'a StringArray,
    price: &'a PrimitiveArray<Float64Type>,
    diff_type: &'a StringArray,
    new_size: &'a PrimitiveArray<Float64Type>,
    insert_before: &'a PrimitiveArray<UInt64Type>,
}

impl<'a> DiffColumns<'a> {
    const NAMES: &'static [&'static str] = &[
        "block_number",
        "seq",
        "oid",
        "side",
        "price",
        "diff_type",
        "new_size",
        "insert_before",
    ];

    fn new(batch: &'a RecordBatch, path: &Path) -> Result<Self, Error> {
        Ok(Self {
            block_number: primitive(batch, "block_number", path)?,
            seq: primitive(batch, "seq", path)?,
            oid: primitive(batch, "oid", path)?,
            side: strings(batch, "side", path)?,
            price: primitive(batch, "price", path)?,
            diff_type: strings(batch, "diff_type", path)?,
            new_size: primitive(batch, "new_size", path)?,
            insert_before: primitive(batch, "insert_before", path)?,
        })
    }

    /// Applies the diff at `row` and returns whether the book accepted it.
    fn apply(&self, row: usize, book: &mut L4Book) -> bool {
        let oid = self.oid.value(row);
        let new_size = self
            .new_size
            .is_valid(row)
            .then(|| self.new_size.value(row));
        let applied = match (self.diff_type.value(row), new_size) {
            ("new", Some(size)) => side(self.side.value(row)).map(|side| {
                let order = Order {
                    oid,
                    side,
                    price: self.price.value(row),
                    size,
                };
                let before = self
                    .insert_before
                    .is_valid(row)
                    .then(|| self.insert_before.value(row));
                book.insert(order, before)
            }),
            ("update", Some(size)) => Some(book.set_size(oid, size)),
            ("remove", _) => Some(book.remove(oid).map(drop)),
            _ => None,
        };
        matches!(applied, Some(Ok(())))
    }
}

struct Checkpoint {
    last_block: u64,
    bids: Vec<Order>,
    asks: Vec<Order>,
}

impl Checkpoint {
    const NAMES: &'static [&'static str] = &["last_block_number", "oid", "side", "price", "size"];

    /// Reads the checkpoint stored at `path`; `None` when the file is absent or has no rows.
    fn read(path: &Path) -> Result<Option<Self>, Error> {
        let Some(batches) = open(path, Self::NAMES)? else {
            return Ok(None);
        };
        let mut checkpoint: Option<Self> = None;
        for batch in batches {
            let batch = batch.map_err(|e| Error::parquet(path)(e.into()))?;
            let last_block = primitive::<UInt64Type>(&batch, "last_block_number", path)?;
            let oid = primitive::<UInt64Type>(&batch, "oid", path)?;
            let sides = strings(&batch, "side", path)?;
            let price = primitive::<Float64Type>(&batch, "price", path)?;
            let size = primitive::<Float64Type>(&batch, "size", path)?;
            for row in 0..batch.num_rows() {
                let checkpoint = checkpoint.get_or_insert_with(|| Self {
                    last_block: last_block.value(row),
                    bids: Vec::new(),
                    asks: Vec::new(),
                });
                if last_block.value(row) != checkpoint.last_block {
                    return Err(invalid(
                        path,
                        "more than one checkpoint in the file".to_owned(),
                    ));
                }
                let side = side(sides.value(row))
                    .ok_or_else(|| invalid(path, format!("unknown side {:?}", sides.value(row))))?;
                let order = Order {
                    oid: oid.value(row),
                    side,
                    price: price.value(row),
                    size: size.value(row),
                };
                match side {
                    Side::Bid => checkpoint.bids.push(order),
                    Side::Ask => checkpoint.asks.push(order),
                }
            }
        }
        Ok(checkpoint)
    }

    /// Compares the checkpoint with the replayed book, if there is one, then restarts the book
    /// from the checkpoint.
    fn settle(
        self,
        book: &mut Option<L4Book>,
        partition: &Partition,
        instrument: &Instrument,
    ) -> Result<CheckpointStatus, Error> {
        let status = book
            .as_ref()
            .map_or(CheckpointStatus::Anchor, |book| self.compare(book));
        let mut anchored = L4Book::new();
        for order in self.bids.iter().chain(&self.asks) {
            anchored
                .insert(*order, None)
                .map_err(|e| invalid(Path::new(&partition.data_path(instrument)), e.to_string()))?;
        }
        *book = Some(anchored);
        Ok(status)
    }

    fn compare(&self, book: &L4Book) -> CheckpointStatus {
        if book.orders(Side::Bid).eq(&self.bids) && book.orders(Side::Ask).eq(&self.asks) {
            return CheckpointStatus::Reproduced;
        }
        let expected: HashMap<u64, &Order> = self
            .bids
            .iter()
            .chain(&self.asks)
            .map(|order| (order.oid, order))
            .collect();
        let replayed = || book.orders(Side::Bid).chain(book.orders(Side::Ask));
        let mut difference = BookDifference {
            missing: expected
                .keys()
                .filter(|oid| book.get(**oid).is_none())
                .count() as u64,
            ..BookDifference::default()
        };
        for order in replayed() {
            match expected.get(&order.oid) {
                None => difference.unexpected += 1,
                Some(expected) if *expected != order => difference.changed += 1,
                Some(_) => {}
            }
        }
        if difference.missing == 0 && difference.unexpected == 0 {
            let stored = self.bids.iter().chain(&self.asks);
            difference.requeued = stored
                .zip(replayed())
                .filter(|(a, b)| a.oid != b.oid)
                .count() as u64;
        }
        CheckpointStatus::Diverged(difference)
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use rstest::{fixture, rstest};
    use tempfile::TempDir;

    use super::*;
    use crate::{
        layout::HOUR_MS,
        manifest::SourceRequest,
        models::{self, DiffType, L4Checkpoint, L4Diff, L4Order},
        writer::TableWriter,
    };

    // 2026-11-10T15:00:00Z
    const HOUR_15_MS: i64 = 1_794_322_800_000;
    const USER: &str = "0x023a3d058020fb76cca98f01b3c48c8938a22355";

    #[fixture]
    fn dir() -> TempDir {
        tempfile::tempdir().unwrap()
    }

    fn instrument() -> Instrument {
        Instrument::new("BTC").unwrap()
    }

    fn diff(block_number: u64, seq: u32, oid: u64, change: (DiffType, Option<f64>)) -> L4Diff {
        L4Diff {
            ts_ms: HOUR_15_MS,
            block_number,
            seq,
            oid,
            user_address: USER.to_owned(),
            coin: "BTC".to_owned(),
            side: if oid < 50 {
                models::Side::Bid
            } else {
                models::Side::Ask
            },
            price: if oid < 50 { 100.0 } else { 101.0 },
            diff_type: change.0,
            new_size: change.1,
            insert_before: None,
        }
    }

    fn new(block_number: u64, seq: u32, oid: u64, size: f64) -> L4Diff {
        diff(block_number, seq, oid, (DiffType::New, Some(size)))
    }

    fn order(oid: u64, size: f64) -> L4Order {
        L4Order {
            oid,
            user_address: USER.to_owned(),
            side: if oid < 50 {
                models::Side::Bid
            } else {
                models::Side::Ask
            },
            price: if oid < 50 { 100.0 } else { 101.0 },
            size,
            queued_ts_ms: HOUR_15_MS,
        }
    }

    fn checkpoint(last_block_number: u64, bids: Vec<L4Order>, asks: Vec<L4Order>) -> L4Checkpoint {
        L4Checkpoint {
            coin: "BTC".to_owned(),
            ts_ms: HOUR_15_MS,
            checkpoint_ts_ms: HOUR_15_MS,
            diffs_applied: 0,
            last_block_number,
            bid_count: bids.len() as u64,
            ask_count: asks.len() as u64,
            total_bid_size: 0.0,
            total_ask_size: 0.0,
            bids,
            asks,
        }
    }

    fn store_diffs(dir: &TempDir, hour: i64, diffs: &[L4Diff]) {
        let partition =
            Partition::containing(Dataset::L4Diffs, HOUR_15_MS + hour * HOUR_MS).unwrap();
        let path = dir.path().join(partition.data_path(&instrument()));
        let mut writer = TableWriter::create(&path).unwrap();
        writer.write(diffs).unwrap();
        writer.finish().unwrap();
    }

    fn store_checkpoint(dir: &TempDir, hour: i64, checkpoint: &[L4Checkpoint]) {
        let partition =
            Partition::containing(Dataset::L4Checkpoints, HOUR_15_MS + hour * HOUR_MS).unwrap();
        let path = dir.path().join(partition.data_path(&instrument()));
        let mut writer = TableWriter::create(&path).unwrap();
        writer.write(checkpoint).unwrap();
        writer.finish().unwrap();
    }

    fn replay_hours(dir: &TempDir, hours: i64) -> Vec<HourReplay> {
        let mut replayed = Vec::new();
        let window = HOUR_15_MS..HOUR_15_MS + hours * HOUR_MS;
        replay(dir.path(), &instrument(), &window, &mut |hour| {
            replayed.push(*hour);
        })
        .unwrap();
        replayed
    }

    /// Stores two hours: a checkpoint at block 10, diffs through block 21, and the hour 16
    /// checkpoint at block 20 holding `bids` and `asks`.
    fn store_two_hours(dir: &TempDir, bids: Vec<L4Order>, asks: Vec<L4Order>) {
        store_checkpoint(
            dir,
            0,
            &[checkpoint(
                10,
                vec![order(1, 1.0), order(2, 2.0)],
                vec![order(51, 5.0)],
            )],
        );
        let mut ahead = new(12, 0, 4, 4.0);
        ahead.insert_before = Some(2);
        store_diffs(
            dir,
            0,
            &[
                // Already in the checkpoint: applying it again would be refused
                new(10, 3, 2, 2.0),
                new(11, 0, 3, 3.0),
                diff(11, 1, 1, (DiffType::Update, Some(0.5))),
                ahead,
                diff(12, 1, 51, (DiffType::Remove, None)),
            ],
        );
        store_diffs(dir, 1, &[new(20, 0, 52, 6.0), new(21, 0, 53, 7.0)]);
        store_checkpoint(dir, 1, &[checkpoint(20, bids, asks)]);
    }

    #[rstest]
    fn test_replay_reproduces_the_next_checkpoint(dir: TempDir) {
        let bids = vec![order(1, 0.5), order(4, 4.0), order(2, 2.0), order(3, 3.0)];
        store_two_hours(&dir, bids, vec![order(52, 6.0)]);

        let replayed = replay_hours(&dir, 2);

        let hours: Vec<(u64, u64, u64, CheckpointStatus)> = replayed
            .iter()
            .map(|hour| {
                (
                    hour.diffs,
                    hour.out_of_order,
                    hour.rejected,
                    hour.checkpoint,
                )
            })
            .collect();
        assert_eq!(
            hours,
            [
                (5, 0, 0, CheckpointStatus::Anchor),
                (2, 0, 0, CheckpointStatus::Reproduced),
            ]
        );
        assert_eq!(replayed[1].partition.start_ms(), HOUR_15_MS + HOUR_MS);
    }

    #[rstest]
    #[case(
        vec![order(1, 0.5), order(4, 4.0), order(2, 2.0)],
        vec![order(52, 6.0), order(54, 1.0)],
        BookDifference { missing: 1, unexpected: 1, changed: 0, requeued: 0 }
    )]
    #[case(
        vec![order(1, 0.75), order(4, 4.0), order(2, 2.0), order(3, 3.0)],
        vec![order(52, 6.0)],
        BookDifference { missing: 0, unexpected: 0, changed: 1, requeued: 0 }
    )]
    #[case(
        vec![order(1, 0.5), order(2, 2.0), order(4, 4.0), order(3, 3.0)],
        vec![order(52, 6.0)],
        BookDifference { missing: 0, unexpected: 0, changed: 0, requeued: 2 }
    )]
    fn test_replay_counts_how_a_checkpoint_differs(
        dir: TempDir,
        #[case] bids: Vec<L4Order>,
        #[case] asks: Vec<L4Order>,
        #[case] expected: BookDifference,
    ) {
        store_two_hours(&dir, bids, asks);

        let replayed = replay_hours(&dir, 2);

        assert_eq!(replayed[1].checkpoint, CheckpointStatus::Diverged(expected));
    }

    #[rstest]
    fn test_replay_counts_refused_and_out_of_order_diffs(dir: TempDir) {
        store_checkpoint(&dir, 0, &[checkpoint(10, vec![order(1, 1.0)], vec![])]);
        store_diffs(
            &dir,
            0,
            &[
                new(11, 1, 2, 2.0),
                new(11, 0, 3, 3.0),
                new(12, 0, 3, 3.0),
                diff(12, 1, 9, (DiffType::Update, Some(1.0))),
                diff(12, 2, 9, (DiffType::Remove, None)),
                diff(12, 3, 4, (DiffType::New, None)),
            ],
        );

        let replayed = replay_hours(&dir, 1);

        assert_eq!(
            (
                replayed[0].diffs,
                replayed[0].out_of_order,
                replayed[0].rejected
            ),
            (6, 1, 4)
        );
    }

    #[rstest]
    fn test_hour_without_diffs_restarts_the_replay(dir: TempDir) {
        store_checkpoint(&dir, 0, &[checkpoint(10, vec![order(1, 1.0)], vec![])]);
        store_diffs(&dir, 0, &[new(11, 0, 2, 2.0)]);
        store_checkpoint(&dir, 2, &[checkpoint(30, vec![order(7, 1.0)], vec![])]);
        store_diffs(&dir, 2, &[new(31, 0, 8, 2.0)]);
        store_checkpoint(&dir, 3, &[]);
        store_diffs(&dir, 3, &[]);

        let replayed = replay_hours(&dir, 4);

        let hours: Vec<(i64, CheckpointStatus)> = replayed
            .iter()
            .map(|hour| {
                (
                    (hour.partition.start_ms() - HOUR_15_MS) / HOUR_MS,
                    hour.checkpoint,
                )
            })
            .collect();
        assert_eq!(
            hours,
            [
                (0, CheckpointStatus::Anchor),
                (2, CheckpointStatus::Anchor),
                (3, CheckpointStatus::Absent),
            ]
        );
    }

    #[rstest]
    fn test_checkpoint_after_the_last_diff_of_its_hour_is_compared(dir: TempDir) {
        store_checkpoint(&dir, 0, &[checkpoint(10, vec![order(1, 1.0)], vec![])]);
        store_diffs(&dir, 0, &[new(11, 0, 2, 2.0)]);
        store_diffs(&dir, 1, &[new(12, 0, 3, 3.0)]);
        let bids = vec![order(1, 1.0), order(2, 2.0), order(3, 3.0)];
        store_checkpoint(&dir, 1, &[checkpoint(12, bids, vec![])]);

        let replayed = replay_hours(&dir, 2);

        assert_eq!(replayed[1].checkpoint, CheckpointStatus::Reproduced);
    }

    fn stored_entry(dir: &TempDir) -> Entry {
        let partition = Partition::containing(Dataset::L4Diffs, HOUR_15_MS).unwrap();
        let data_path = partition.data_path(&instrument());
        let mut writer = TableWriter::create(&dir.path().join(&data_path)).unwrap();
        writer.write(&[new(11, 0, 2, 2.0)]).unwrap();
        let request = SourceRequest {
            route: "/v1/hyperliquid/orderbook/{symbol}/l4/diffs".to_owned(),
            symbol: "BTC".to_owned(),
            start_ms: HOUR_15_MS,
            end_ms: HOUR_15_MS + HOUR_MS - 1,
            limit: 10_000,
            api_version: "2026-10-01".to_owned(),
        };
        Entry::new(data_path, writer.finish().unwrap(), request, 1, 1)
    }

    #[rstest]
    fn test_untouched_file_is_intact(dir: TempDir) {
        let entry = stored_entry(&dir);

        assert_eq!(check_file(dir.path(), &entry).unwrap(), FileStatus::Intact);
    }

    #[rstest]
    fn test_damaged_files_are_told_apart(dir: TempDir) {
        let entry = stored_entry(&dir);
        let path = dir.path().join(&entry.path);
        let original = fs::read(&path).unwrap();
        let miscounted = Entry {
            rows: 2,
            ..entry.clone()
        };

        let row_count = check_file(dir.path(), &miscounted).unwrap();
        let mut flipped = original.clone();
        flipped[10] ^= 0xff;
        fs::write(&path, &flipped).unwrap();
        let digest = check_file(dir.path(), &entry).unwrap();
        fs::write(&path, &original[..original.len() - 1]).unwrap();
        let size = check_file(dir.path(), &entry).unwrap();
        fs::remove_file(&path).unwrap();
        let missing = check_file(dir.path(), &entry).unwrap();

        assert_eq!(
            [row_count, digest, size, missing],
            [
                FileStatus::RowCountDiffers,
                FileStatus::DigestDiffers,
                FileStatus::SizeDiffers,
                FileStatus::Missing,
            ]
        );
    }

    #[rstest]
    fn test_recorded_pairs_partitions_with_manifest_entries(dir: TempDir) {
        let store = Store {
            data_root: dir.path().join("data"),
            manifest_root: dir.path().join("data_manifests"),
        };
        let entry = stored_entry(&dir);
        let partition = Partition::containing(Dataset::L4Diffs, HOUR_15_MS).unwrap();
        let manifest_path = store
            .manifest_root
            .join(partition.manifest_path(&instrument()));
        let mut manifest = Manifest::load(&manifest_path).unwrap();
        manifest.insert(entry.clone());
        manifest.save().unwrap();
        let window = HOUR_15_MS..HOUR_15_MS + 2 * HOUR_MS;

        let found = recorded(&store, &instrument(), &[Dataset::L4Diffs], &window).unwrap();

        let next = Partition::containing(Dataset::L4Diffs, HOUR_15_MS + HOUR_MS).unwrap();
        assert_eq!(found, [(partition, Some(entry)), (next, None)]);
    }
}
