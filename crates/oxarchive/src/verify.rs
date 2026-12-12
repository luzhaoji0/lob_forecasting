//! Checks stored data against its manifests and replays the L4 book between checkpoints.

use std::{
    collections::{BTreeMap, HashMap},
    fs::File,
    io,
    ops::Range,
    path::Path,
};

use arrow_array::Array;
use lob_forecasting_core::l4_book::{L4Book, Order, Side};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use crate::{
    content::ContentHasher,
    error::Error,
    layout::{Dataset, Instrument, Partition},
    manifest::{Entry, Manifest},
    pull::Store,
    reader::{Checkpoint, DiffReader},
    table,
};

/// How a data file compares with its manifest entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileStatus {
    /// Row count and content digest match the entry.
    Intact,
    /// The file does not exist.
    Missing,
    /// The number of Parquet rows differs from the entry.
    RowCountDiffers,
    /// The rows differ from the entry's content digest.
    ContentDiffers,
    /// The file cannot be decoded as Parquet holding the columns of its dataset, as when it is
    /// truncated or its bytes are corrupted.
    Unreadable,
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

/// Compares the data file of `entry`, a file of `dataset` under `data_root`, with what the entry
/// records.
///
/// The content digest covers the columns of `dataset` only; other columns in the file are
/// ignored.
///
/// # Errors
///
/// Returns an error if the file exists but cannot be opened.
pub fn check_file(data_root: &Path, dataset: Dataset, entry: &Entry) -> Result<FileStatus, Error> {
    let path = data_root.join(&entry.path);
    let file = match File::open(&path) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(FileStatus::Missing),
        Err(e) => return Err(Error::io(&path)(e)),
    };
    let Ok(builder) = ParquetRecordBatchReaderBuilder::try_new(file) else {
        return Ok(FileStatus::Unreadable);
    };
    let rows = builder.metadata().file_metadata().num_rows();
    if u64::try_from(rows).ok() != Some(entry.rows) {
        return Ok(FileStatus::RowCountDiffers);
    }
    Ok(match content_digest(builder, dataset) {
        None => FileStatus::Unreadable,
        Some(digest) if digest != entry.content_sha256 => FileStatus::ContentDiffers,
        Some(_) => FileStatus::Intact,
    })
}

/// Returns the content digest of the columns of `dataset`; `None` if a batch cannot be decoded
/// or lacks one of the columns.
fn content_digest(
    builder: ParquetRecordBatchReaderBuilder<File>,
    dataset: Dataset,
) -> Option<String> {
    let names = table::column_names(dataset);
    let mut content = ContentHasher::default();
    for batch in builder.build().ok()? {
        let batch = batch.ok()?;
        let columns = names
            .iter()
            .map(|name| batch.column_by_name(name).map(AsRef::as_ref))
            .collect::<Option<Vec<&dyn Array>>>()?;
        content.update(&columns).ok()?;
    }
    Some(content.finish())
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
    /// Diffs whose block number is below that of the diff before.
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
        let Some(diffs) = DiffReader::open(&data_root.join(partition.data_path(instrument)))?
        else {
            book = None;
            last_key = None;
            continue;
        };
        let checkpoints = Partition::containing(Dataset::L4Checkpoints, partition.start_ms())?;
        let checkpoint_path = data_root.join(checkpoints.data_path(instrument));
        let mut checkpoint = Checkpoint::read(&checkpoint_path)?;
        let mut hour = HourReplay {
            partition,
            diffs: 0,
            out_of_order: 0,
            rejected: 0,
            checkpoint: CheckpointStatus::Absent,
        };

        for diff in diffs {
            let diff = diff?;
            let key = diff.block_number;
            if last_key.is_some_and(|last| key < last) {
                hour.out_of_order += 1;
            }
            last_key = Some(key);
            if let Some(pending) = checkpoint.take_if(|pending| key > pending.last_block_number) {
                hour.checkpoint = settle(&pending, &mut book, &checkpoint_path)?;
            }
            if let Some(book) = &mut book
                && diff.apply(book).is_err()
            {
                hour.rejected += 1;
            }
            hour.diffs += 1;
        }
        if let Some(pending) = checkpoint {
            hour.checkpoint = settle(&pending, &mut book, &checkpoint_path)?;
        }
        on_hour(&hour);
    }
    Ok(())
}

/// Compares `checkpoint` with the replayed book, if there is one, then restarts the book from
/// the checkpoint stored at `path`.
fn settle(
    checkpoint: &Checkpoint,
    book: &mut Option<L4Book>,
    path: &Path,
) -> Result<CheckpointStatus, Error> {
    let status = book
        .as_ref()
        .map_or(CheckpointStatus::Anchor, |book| compare(checkpoint, book));
    let anchored = checkpoint.book();
    *book = Some(anchored.map_err(|e| Error::invalid(path, e.to_string()))?);
    Ok(status)
}

fn compare(checkpoint: &Checkpoint, book: &L4Book) -> CheckpointStatus {
    let (bids, asks) = (&checkpoint.bids, &checkpoint.asks);
    if book.orders(Side::Bid).eq(bids) && book.orders(Side::Ask).eq(asks) {
        return CheckpointStatus::Reproduced;
    }
    let expected: HashMap<u64, &Order> = bids
        .iter()
        .chain(asks)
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
        let stored = bids.iter().chain(asks);
        difference.requeued = stored
            .zip(replayed())
            .filter(|(a, b)| a.oid != b.oid)
            .count() as u64;
    }
    CheckpointStatus::Diverged(difference)
}

#[cfg(test)]
mod tests {
    use std::{fs, sync::Arc};

    use arrow_array::{ArrayRef, RecordBatch, UInt64Array};
    use parquet::arrow::ArrowWriter;
    use rstest::{fixture, rstest};
    use tempfile::TempDir;

    use super::*;
    use crate::{
        layout::HOUR_MS,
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

    fn diff(block_number: u64, oid: u64, change: (DiffType, Option<f64>)) -> L4Diff {
        L4Diff {
            ts_ms: HOUR_15_MS,
            block_number,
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

    fn new(block_number: u64, oid: u64, size: f64) -> L4Diff {
        diff(block_number, oid, (DiffType::New, Some(size)))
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
        let mut ahead = new(12, 4, 4.0);
        ahead.insert_before = Some(2);
        store_diffs(
            dir,
            0,
            &[
                // Already in the checkpoint: applying it again would be refused
                new(10, 2, 2.0),
                new(11, 3, 3.0),
                diff(11, 1, (DiffType::Update, Some(0.5))),
                ahead,
                diff(12, 51, (DiffType::Remove, None)),
            ],
        );
        store_diffs(dir, 1, &[new(20, 52, 6.0), new(21, 53, 7.0)]);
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
                new(12, 2, 2.0),
                new(11, 3, 3.0),
                new(12, 3, 3.0),
                diff(12, 9, (DiffType::Update, Some(1.0))),
                diff(12, 9, (DiffType::Remove, None)),
                diff(12, 4, (DiffType::New, None)),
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
        store_diffs(&dir, 0, &[new(11, 2, 2.0)]);
        store_checkpoint(&dir, 2, &[checkpoint(30, vec![order(7, 1.0)], vec![])]);
        store_diffs(&dir, 2, &[new(31, 8, 2.0)]);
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
        store_diffs(&dir, 0, &[new(11, 2, 2.0)]);
        store_diffs(&dir, 1, &[new(12, 3, 3.0)]);
        let bids = vec![order(1, 1.0), order(2, 2.0), order(3, 3.0)];
        store_checkpoint(&dir, 1, &[checkpoint(12, bids, vec![])]);

        let replayed = replay_hours(&dir, 2);

        assert_eq!(replayed[1].checkpoint, CheckpointStatus::Reproduced);
    }

    fn stored_entry(dir: &TempDir) -> Entry {
        let partition = Partition::containing(Dataset::L4Diffs, HOUR_15_MS).unwrap();
        let path = dir.path().join(partition.data_path(&instrument()));
        let mut writer = TableWriter::create(&path).unwrap();
        writer.write(&[new(11, 2, 2.0), new(12, 3, 3.0)]).unwrap();
        Entry::new(partition, &instrument(), writer.finish().unwrap())
    }

    fn rewrite(dir: &TempDir, entry: &Entry, diffs: &[L4Diff]) {
        let mut writer = TableWriter::create(&dir.path().join(&entry.path)).unwrap();
        writer.write(diffs).unwrap();
        writer.finish().unwrap();
    }

    #[rstest]
    fn test_untouched_file_is_intact(dir: TempDir) {
        let entry = stored_entry(&dir);

        let status = check_file(dir.path(), Dataset::L4Diffs, &entry).unwrap();

        assert_eq!(status, FileStatus::Intact);
    }

    #[rstest]
    fn test_extra_column_and_other_encoding_keep_a_file_intact(dir: TempDir) {
        let entry = stored_entry(&dir);
        let path = dir.path().join(&entry.path);
        let file = File::open(&path).unwrap();
        let mut reader = ParquetRecordBatchReaderBuilder::try_new(file)
            .unwrap()
            .build()
            .unwrap();
        let batch = reader.next().unwrap().unwrap();
        let seq: ArrayRef = Arc::new(UInt64Array::from(vec![7, 8]));
        let schema = batch.schema();
        let mut columns = vec![("seq", seq)];
        columns.extend(
            schema
                .fields()
                .iter()
                .zip(batch.columns())
                .map(|(field, column)| (field.name().as_str(), Arc::clone(column))),
        );
        let widened = RecordBatch::try_from_iter(columns).unwrap();
        let mut writer =
            ArrowWriter::try_new(File::create(&path).unwrap(), widened.schema(), None).unwrap();
        writer.write(&widened).unwrap();
        writer.close().unwrap();

        let status = check_file(dir.path(), Dataset::L4Diffs, &entry).unwrap();

        assert_eq!(status, FileStatus::Intact);
    }

    #[rstest]
    fn test_damaged_files_are_told_apart(dir: TempDir) {
        let entry = stored_entry(&dir);
        let check = || check_file(dir.path(), Dataset::L4Diffs, &entry).unwrap();

        rewrite(&dir, &entry, &[new(11, 2, 2.0)]);
        let row_count = check();
        rewrite(&dir, &entry, &[new(11, 2, 2.0), new(12, 3, 3.5)]);
        let changed = check();
        rewrite(&dir, &entry, &[new(12, 3, 3.0), new(11, 2, 2.0)]);
        let reordered = check();
        let path = dir.path().join(&entry.path);
        let bytes = fs::read(&path).unwrap();
        fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
        let truncated = check();
        fs::remove_file(&path).unwrap();
        let missing = check();

        assert_eq!(
            [row_count, changed, reordered, truncated, missing],
            [
                FileStatus::RowCountDiffers,
                FileStatus::ContentDiffers,
                FileStatus::ContentDiffers,
                FileStatus::Unreadable,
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
