//! Reads stored L4 diffs, checkpoints and trades back from their Parquet files.

use std::{
    fmt,
    fs::File,
    io,
    ops::Range,
    path::{Path, PathBuf},
};

use arrow_array::{
    Array, ArrowPrimitiveType, BooleanArray, PrimitiveArray, RecordBatch, StringArray,
    cast::AsArray,
    types::{Float64Type, Int64Type, UInt32Type, UInt64Type},
};
use lob_forecasting_core::l4_book::{BookError, L4Book, Order, Side};
use parquet::arrow::{
    ProjectionMask,
    arrow_reader::{ParquetRecordBatchReader, ParquetRecordBatchReaderBuilder},
};

use crate::{error::Error, models::DiffType};

const BATCH_ROWS: usize = 65_536;

/// One stored L4 diff, without the owner and coin of its order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Diff {
    /// Block time in Unix milliseconds.
    pub ts_ms: i64,
    /// Hyperliquid block that produced the change.
    pub block_number: u64,
    /// Position of the change within its block.
    pub seq: u32,
    /// Order identifier.
    pub oid: u64,
    /// Side of the book the order rests on.
    pub side: Side,
    /// Limit price of the order.
    pub price: f64,
    /// Kind of change.
    pub diff_type: DiffType,
    /// Resting size after the change; `None` on a removal.
    pub new_size: Option<f64>,
    /// Order this new order is queued ahead of at its price; `None` when appended at the tail.
    pub insert_before: Option<u64>,
}

/// Why a diff could not be applied to a book.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ApplyError {
    /// A new or updated order carries no size.
    #[error("diff of order {0} has no size")]
    MissingSize(u64),

    /// The book refused the change.
    #[error(transparent)]
    Book(#[from] BookError),
}

impl Diff {
    /// Applies the diff to `book`.
    ///
    /// # Errors
    ///
    /// Returns an error if a new or updated order has no size, or if the book refuses the change;
    /// the book is left as it was.
    pub fn apply(&self, book: &mut L4Book) -> Result<(), ApplyError> {
        match (self.diff_type, self.new_size) {
            (DiffType::New, Some(size)) => {
                let order = Order {
                    oid: self.oid,
                    side: self.side,
                    price: self.price,
                    size,
                };
                book.insert(order, self.insert_before)?;
            }
            (DiffType::Update, Some(size)) => book.set_size(self.oid, size)?,
            (DiffType::Remove, _) => drop(book.remove(self.oid)?),
            (DiffType::New | DiffType::Update, None) => {
                return Err(ApplyError::MissingSize(self.oid));
            }
        }
        Ok(())
    }
}

/// Iterator over the diffs of one stored file, in stored order.
pub struct DiffReader {
    path: PathBuf,
    batches: ParquetRecordBatchReader,
    columns: Option<DiffColumns>,
    row: usize,
}

impl DiffReader {
    /// Opens the diff file at `path`; `None` when the file does not exist.
    ///
    /// # Errors
    ///
    /// Returns an error if the file exists but cannot be opened as Parquet.
    pub fn open(path: &Path) -> Result<Option<Self>, Error> {
        Ok(open(path, DiffColumns::NAMES)?.map(|batches| Self {
            path: path.to_owned(),
            batches,
            columns: None,
            row: 0,
        }))
    }
}

impl Iterator for DiffReader {
    type Item = Result<Diff, Error>;

    /// Returns the next diff, or an error if the file cannot be read, lacks a column of the
    /// dataset, or holds an unknown side or kind of change.
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(columns) = &self.columns
                && self.row < columns.oid.len()
            {
                let diff = columns.diff(self.row, &self.path);
                self.row += 1;
                return Some(diff);
            }
            let columns = match self.batches.next()? {
                Ok(batch) => DiffColumns::new(&batch, &self.path),
                Err(e) => Err(Error::parquet(&self.path)(e.into())),
            };
            match columns {
                Ok(columns) => {
                    self.columns = Some(columns);
                    self.row = 0;
                }
                Err(e) => return Some(Err(e)),
            }
        }
    }
}

impl fmt::Debug for DiffReader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DiffReader")
            .field("path", &self.path)
            .field("row", &self.row)
            .finish_non_exhaustive()
    }
}

struct DiffColumns {
    ts_ms: PrimitiveArray<Int64Type>,
    block_number: PrimitiveArray<UInt64Type>,
    seq: PrimitiveArray<UInt32Type>,
    oid: PrimitiveArray<UInt64Type>,
    side: StringArray,
    price: PrimitiveArray<Float64Type>,
    diff_type: StringArray,
    new_size: PrimitiveArray<Float64Type>,
    insert_before: PrimitiveArray<UInt64Type>,
}

impl DiffColumns {
    const NAMES: &'static [&'static str] = &[
        "ts_ms",
        "block_number",
        "seq",
        "oid",
        "side",
        "price",
        "diff_type",
        "new_size",
        "insert_before",
    ];

    fn new(batch: &RecordBatch, path: &Path) -> Result<Self, Error> {
        Ok(Self {
            ts_ms: primitive(batch, "ts_ms", path)?.clone(),
            block_number: primitive(batch, "block_number", path)?.clone(),
            seq: primitive(batch, "seq", path)?.clone(),
            oid: primitive(batch, "oid", path)?.clone(),
            side: strings(batch, "side", path)?.clone(),
            price: primitive(batch, "price", path)?.clone(),
            diff_type: strings(batch, "diff_type", path)?.clone(),
            new_size: primitive(batch, "new_size", path)?.clone(),
            insert_before: primitive(batch, "insert_before", path)?.clone(),
        })
    }

    fn diff(&self, row: usize, path: &Path) -> Result<Diff, Error> {
        let kind = self.diff_type.value(row);
        let diff_type = match kind {
            "new" => DiffType::New,
            "update" => DiffType::Update,
            "remove" => DiffType::Remove,
            _ => return Err(Error::invalid(path, format!("unknown diff type {kind:?}"))),
        };
        Ok(Diff {
            ts_ms: self.ts_ms.value(row),
            block_number: self.block_number.value(row),
            seq: self.seq.value(row),
            oid: self.oid.value(row),
            side: side(self.side.value(row), path)?,
            price: self.price.value(row),
            diff_type,
            new_size: optional(&self.new_size, row),
            insert_before: optional(&self.insert_before, row),
        })
    }
}

/// A stored L4 checkpoint: a full book and the last block it includes.
///
/// Diffs with a larger block number continue the book. Each side lists its orders best price
/// first, and within a price in queue order.
#[derive(Clone, Debug, PartialEq)]
pub struct Checkpoint {
    /// Last block included in the book.
    pub last_block_number: u64,
    /// Resting buy orders.
    pub bids: Vec<Order>,
    /// Resting sell orders.
    pub asks: Vec<Order>,
}

impl Checkpoint {
    /// Reads the checkpoint stored at `path`; `None` when the file is absent or has no rows.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read, lacks a column of the dataset, holds an
    /// unknown side, or holds more than one checkpoint.
    pub fn read(path: &Path) -> Result<Option<Self>, Error> {
        let Some(batches) = open(path, &["last_block_number", "oid", "side", "price", "size"])?
        else {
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
                    last_block_number: last_block.value(row),
                    bids: Vec::new(),
                    asks: Vec::new(),
                });
                if last_block.value(row) != checkpoint.last_block_number {
                    let reason = "more than one checkpoint in the file".to_owned();
                    return Err(Error::invalid(path, reason));
                }
                let order = Order {
                    oid: oid.value(row),
                    side: side(sides.value(row), path)?,
                    price: price.value(row),
                    size: size.value(row),
                };
                match order.side {
                    Side::Bid => checkpoint.bids.push(order),
                    Side::Ask => checkpoint.asks.push(order),
                }
            }
        }
        Ok(checkpoint)
    }

    /// Returns the book the checkpoint describes.
    ///
    /// # Errors
    ///
    /// Returns an error if the checkpoint lists an order twice.
    pub fn book(&self) -> Result<L4Book, BookError> {
        let mut book = L4Book::new();
        for order in self.bids.iter().chain(&self.asks) {
            book.insert(*order, None)?;
        }
        Ok(book)
    }
}

/// The resting order's side of a stored trade.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fill {
    /// Block time of the trade in Unix milliseconds.
    pub ts_ms: i64,
    /// Identifier of the resting order.
    pub oid: u64,
    /// Size traded.
    pub size: f64,
}

impl Fill {
    /// Reads the fills of resting orders with a block time in `window` from the trades file at
    /// `path`, in stored order; `None` when the file does not exist.
    ///
    /// A trade is stored as two rows, one per participant. The row of the resting order is the
    /// one whose `crossed` is false; a row without `crossed` or `order_id` is left out.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read or lacks a column of the dataset.
    pub fn read(path: &Path, window: &Range<i64>) -> Result<Option<Vec<Self>>, Error> {
        let Some(batches) = open(path, &["ts_ms", "order_id", "crossed", "size"])? else {
            return Ok(None);
        };
        let mut fills = Vec::new();
        for batch in batches {
            let batch = batch.map_err(|e| Error::parquet(path)(e.into()))?;
            let ts_ms = primitive::<Int64Type>(&batch, "ts_ms", path)?;
            let oid = primitive::<UInt64Type>(&batch, "order_id", path)?;
            let crossed = booleans(&batch, "crossed", path)?;
            let size = primitive::<Float64Type>(&batch, "size", path)?;
            for row in 0..batch.num_rows() {
                let resting = crossed.is_valid(row) && !crossed.value(row);
                if resting && oid.is_valid(row) && window.contains(&ts_ms.value(row)) {
                    fills.push(Self {
                        ts_ms: ts_ms.value(row),
                        oid: oid.value(row),
                        size: size.value(row),
                    });
                }
            }
        }
        Ok(Some(fills))
    }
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

fn primitive<'a, T: ArrowPrimitiveType>(
    batch: &'a RecordBatch,
    name: &str,
    path: &Path,
) -> Result<&'a PrimitiveArray<T>, Error> {
    batch
        .column_by_name(name)
        .and_then(|column| column.as_primitive_opt::<T>())
        .ok_or_else(|| Error::invalid(path, format!("column {name} is absent or has another type")))
}

fn strings<'a>(batch: &'a RecordBatch, name: &str, path: &Path) -> Result<&'a StringArray, Error> {
    batch
        .column_by_name(name)
        .and_then(|column| column.as_string_opt::<i32>())
        .ok_or_else(|| Error::invalid(path, format!("column {name} is absent or has another type")))
}

fn booleans<'a>(
    batch: &'a RecordBatch,
    name: &str,
    path: &Path,
) -> Result<&'a BooleanArray, Error> {
    batch
        .column_by_name(name)
        .and_then(|column| column.as_boolean_opt())
        .ok_or_else(|| Error::invalid(path, format!("column {name} is absent or has another type")))
}

fn optional<T: ArrowPrimitiveType>(column: &PrimitiveArray<T>, row: usize) -> Option<T::Native> {
    column.is_valid(row).then(|| column.value(row))
}

fn side(code: &str, path: &Path) -> Result<Side, Error> {
    match code {
        "B" => Ok(Side::Bid),
        "A" => Ok(Side::Ask),
        _ => Err(Error::invalid(path, format!("unknown side {code:?}"))),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{ArrayRef, Float64Array, Int64Array, UInt32Array, UInt64Array};
    use parquet::arrow::ArrowWriter;
    use rstest::{fixture, rstest};
    use tempfile::TempDir;

    use super::*;
    use crate::{
        models::{self, L4Checkpoint, L4Diff, L4Order, Trade},
        table::Table,
        writer::TableWriter,
    };

    // 2026-11-10T15:00:00Z
    const HOUR_15_MS: i64 = 1_794_322_800_000;
    const USER: &str = "0x023a3d058020fb76cca98f01b3c48c8938a22355";

    #[fixture]
    fn dir() -> TempDir {
        tempfile::tempdir().unwrap()
    }

    fn stored_diff(seq: u32, oid: u64, diff_type: DiffType, new_size: Option<f64>) -> L4Diff {
        L4Diff {
            ts_ms: HOUR_15_MS + i64::from(seq),
            block_number: 11,
            seq,
            oid,
            user_address: USER.to_owned(),
            coin: "BTC".to_owned(),
            side: models::Side::Ask,
            price: 101.0,
            diff_type,
            new_size,
            insert_before: None,
        }
    }

    fn stored_order(oid: u64, side: models::Side, price: f64, size: f64) -> L4Order {
        L4Order {
            oid,
            user_address: USER.to_owned(),
            side,
            price,
            size,
            queued_ts_ms: HOUR_15_MS,
        }
    }

    fn stored_checkpoint(
        last_block_number: u64,
        bids: Vec<L4Order>,
        asks: Vec<L4Order>,
    ) -> L4Checkpoint {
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

    /// One row of a trade, `ms` milliseconds into the hour.
    fn stored_trade(ms: i64, order_id: Option<u64>, crossed: Option<bool>, size: f64) -> Trade {
        Trade {
            coin: "BTC".to_owned(),
            symbol: "BTC".to_owned(),
            side: models::Side::Ask,
            price: 101.0,
            size,
            ts_ms: HOUR_15_MS + ms,
            tx_hash: None,
            trade_id: Some(7),
            order_id,
            crossed,
            fee: None,
            fee_token: None,
            closed_pnl: None,
            direction: None,
            start_position: None,
            user_address: None,
            maker_address: None,
            taker_address: None,
            builder_address: None,
            builder_fee: None,
            deployer_fee: None,
            priority_gas: None,
            cloid: None,
            twap_id: None,
            is_liquidation: None,
            liquidated_user: None,
            liquidation_mark_price: None,
        }
    }

    fn store<R: Table>(dir: &TempDir, records: &[R]) -> PathBuf {
        let path = dir.path().join("stored.parquet");
        let mut writer = TableWriter::create(&path).unwrap();
        writer.write(records).unwrap();
        writer.finish().unwrap();
        path
    }

    /// Writes a one-row diff file with the given side and diff type codes, leaving out the
    /// column named `without`.
    fn store_raw_diff(dir: &TempDir, side: &str, diff_type: &str, without: &str) -> PathBuf {
        let columns: Vec<(&str, ArrayRef)> = vec![
            ("ts_ms", Arc::new(Int64Array::from(vec![HOUR_15_MS]))),
            ("block_number", Arc::new(UInt64Array::from(vec![11_u64]))),
            ("seq", Arc::new(UInt32Array::from(vec![0_u32]))),
            ("oid", Arc::new(UInt64Array::from(vec![1_u64]))),
            ("side", Arc::new(StringArray::from(vec![side]))),
            ("price", Arc::new(Float64Array::from(vec![101.0]))),
            ("diff_type", Arc::new(StringArray::from(vec![diff_type]))),
            ("new_size", Arc::new(Float64Array::from(vec![Some(1.0)]))),
            (
                "insert_before",
                Arc::new(UInt64Array::from(vec![None::<u64>])),
            ),
        ];
        let kept = columns.into_iter().filter(|(name, _)| *name != without);
        let batch = RecordBatch::try_from_iter(kept).unwrap();
        let path = dir.path().join("raw.parquet");
        let file = File::create(&path).unwrap();
        let mut writer = ArrowWriter::try_new(file, batch.schema(), None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        path
    }

    fn ask(oid: u64, size: f64) -> Order {
        Order {
            oid,
            side: Side::Ask,
            price: 101.0,
            size,
        }
    }

    fn diff(oid: u64, diff_type: DiffType, new_size: Option<f64>) -> Diff {
        Diff {
            ts_ms: HOUR_15_MS,
            block_number: 11,
            seq: 0,
            oid,
            side: Side::Ask,
            price: 101.0,
            diff_type,
            new_size,
            insert_before: None,
        }
    }

    #[rstest]
    fn test_diffs_are_read_in_stored_order_with_every_field(dir: TempDir) {
        let mut ahead = stored_diff(1, 52, DiffType::New, Some(2.5));
        ahead.insert_before = Some(51);
        let mut bid = stored_diff(3, 7, DiffType::Remove, None);
        bid.side = models::Side::Bid;
        bid.price = 100.0;
        let path = store(
            &dir,
            &[
                stored_diff(0, 51, DiffType::New, Some(1.0)),
                ahead,
                stored_diff(2, 51, DiffType::Update, Some(0.25)),
                bid,
            ],
        );

        let diffs: Vec<Diff> = DiffReader::open(&path)
            .unwrap()
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();

        let expected = |seq: u32, oid, diff_type, new_size| Diff {
            ts_ms: HOUR_15_MS + i64::from(seq),
            seq,
            ..diff(oid, diff_type, new_size)
        };
        assert_eq!(
            diffs,
            [
                expected(0, 51, DiffType::New, Some(1.0)),
                Diff {
                    insert_before: Some(51),
                    ..expected(1, 52, DiffType::New, Some(2.5))
                },
                expected(2, 51, DiffType::Update, Some(0.25)),
                Diff {
                    side: Side::Bid,
                    price: 100.0,
                    ..expected(3, 7, DiffType::Remove, None)
                },
            ]
        );
    }

    #[rstest]
    fn test_diffs_continue_across_record_batches(dir: TempDir) {
        let rows = BATCH_ROWS as u32 + 3;
        let stored: Vec<L4Diff> = (0..rows)
            .map(|seq| stored_diff(seq, u64::from(seq), DiffType::New, Some(1.0)))
            .collect();
        let path = store(&dir, &stored);

        let seqs: Vec<u32> = DiffReader::open(&path)
            .unwrap()
            .unwrap()
            .map(|diff| diff.unwrap().seq)
            .collect();

        assert_eq!(seqs, (0..rows).collect::<Vec<_>>());
    }

    #[rstest]
    fn test_absent_diff_file_opens_as_none(dir: TempDir) {
        let reader = DiffReader::open(&dir.path().join("absent.parquet")).unwrap();

        assert!(reader.is_none());
    }

    #[rstest]
    #[case("X", "new", "", "unknown side \"X\"")]
    #[case("A", "amend", "", "unknown diff type \"amend\"")]
    #[case("A", "new", "price", "column price is absent or has another type")]
    fn test_diff_file_with_unexpected_content_is_an_error(
        dir: TempDir,
        #[case] side: &str,
        #[case] diff_type: &str,
        #[case] without: &str,
        #[case] reason: &str,
    ) {
        let path = store_raw_diff(&dir, side, diff_type, without);

        let error = DiffReader::open(&path)
            .unwrap()
            .unwrap()
            .next()
            .unwrap()
            .unwrap_err();

        assert!(matches!(error, Error::Parquet { .. }));
        assert!(error.to_string().ends_with(reason), "{error}");
    }

    #[rstest]
    fn test_applied_diffs_change_the_book() {
        let mut book = L4Book::new();
        let mut ahead = diff(52, DiffType::New, Some(2.0));
        ahead.insert_before = Some(51);

        diff(51, DiffType::New, Some(1.0)).apply(&mut book).unwrap();
        ahead.apply(&mut book).unwrap();
        diff(53, DiffType::New, Some(3.0)).apply(&mut book).unwrap();
        diff(51, DiffType::Update, Some(0.5))
            .apply(&mut book)
            .unwrap();
        diff(53, DiffType::Remove, None).apply(&mut book).unwrap();

        let asks: Vec<Order> = book.orders(Side::Ask).copied().collect();
        assert_eq!(asks, [ask(52, 2.0), ask(51, 0.5)]);
    }

    #[rstest]
    #[case(
        diff(51, DiffType::New, Some(1.0)),
        ApplyError::Book(BookError::DuplicateOrder(51))
    )]
    #[case(
        diff(9, DiffType::Update, Some(1.0)),
        ApplyError::Book(BookError::UnknownOrder(9))
    )]
    #[case(
        diff(9, DiffType::Remove, None),
        ApplyError::Book(BookError::UnknownOrder(9))
    )]
    #[case(diff(52, DiffType::New, None), ApplyError::MissingSize(52))]
    #[case(diff(51, DiffType::Update, None), ApplyError::MissingSize(51))]
    fn test_refused_diff_leaves_the_book_as_it_was(
        #[case] refused: Diff,
        #[case] error: ApplyError,
    ) {
        let mut book = L4Book::new();
        diff(51, DiffType::New, Some(1.0)).apply(&mut book).unwrap();

        let result = refused.apply(&mut book);

        assert_eq!(result, Err(error));
        let asks: Vec<Order> = book.orders(Side::Ask).copied().collect();
        assert_eq!(asks, [ask(51, 1.0)]);
    }

    #[rstest]
    fn test_checkpoint_is_read_with_each_side_in_stored_order(dir: TempDir) {
        let bids = vec![
            stored_order(2, models::Side::Bid, 100.0, 2.0),
            stored_order(1, models::Side::Bid, 100.0, 1.0),
            stored_order(3, models::Side::Bid, 99.0, 3.0),
        ];
        let asks = vec![stored_order(51, models::Side::Ask, 101.0, 5.0)];
        let path = store(&dir, &[stored_checkpoint(10, bids, asks)]);

        let checkpoint = Checkpoint::read(&path).unwrap().unwrap();

        let bid = |oid, price, size| Order {
            oid,
            side: Side::Bid,
            price,
            size,
        };
        assert_eq!(
            checkpoint,
            Checkpoint {
                last_block_number: 10,
                bids: vec![bid(2, 100.0, 2.0), bid(1, 100.0, 1.0), bid(3, 99.0, 3.0)],
                asks: vec![ask(51, 5.0)],
            }
        );
    }

    #[rstest]
    fn test_checkpoint_book_keeps_the_queue_order(dir: TempDir) {
        let bids = vec![
            stored_order(2, models::Side::Bid, 100.0, 2.0),
            stored_order(1, models::Side::Bid, 100.0, 1.0),
        ];
        let asks = vec![stored_order(51, models::Side::Ask, 101.0, 5.0)];
        let path = store(&dir, &[stored_checkpoint(10, bids, asks)]);
        let checkpoint = Checkpoint::read(&path).unwrap().unwrap();

        let book = checkpoint.book().unwrap();

        assert!(book.orders(Side::Bid).eq(&checkpoint.bids));
        assert!(book.orders(Side::Ask).eq(&checkpoint.asks));
    }

    #[rstest]
    fn test_checkpoint_listing_an_order_twice_has_no_book() {
        let checkpoint = Checkpoint {
            last_block_number: 10,
            bids: Vec::new(),
            asks: vec![ask(51, 5.0), ask(51, 5.0)],
        };

        assert_eq!(
            checkpoint.book().unwrap_err(),
            BookError::DuplicateOrder(51)
        );
    }

    #[rstest]
    fn test_absent_or_empty_checkpoint_file_reads_as_none(dir: TempDir) {
        let absent = Checkpoint::read(&dir.path().join("absent.parquet")).unwrap();
        let empty = Checkpoint::read(&store::<L4Checkpoint>(&dir, &[])).unwrap();

        assert_eq!((absent, empty), (None, None));
    }

    #[rstest]
    fn test_file_with_two_checkpoints_is_an_error(dir: TempDir) {
        let order = || vec![stored_order(51, models::Side::Ask, 101.0, 5.0)];
        let path = store(
            &dir,
            &[
                stored_checkpoint(10, Vec::new(), order()),
                stored_checkpoint(20, Vec::new(), order()),
            ],
        );

        let error = Checkpoint::read(&path).unwrap_err();

        assert!(
            error
                .to_string()
                .ends_with("more than one checkpoint in the file"),
            "{error}"
        );
    }

    #[rstest]
    fn test_fills_are_the_rows_of_resting_orders_within_the_window(dir: TempDir) {
        let path = store(
            &dir,
            &[
                stored_trade(-1, Some(51), Some(false), 0.5),
                stored_trade(0, Some(51), Some(false), 0.25),
                stored_trade(0, Some(90), Some(true), 0.25),
                stored_trade(5, Some(52), Some(false), 2.0),
                stored_trade(5, Some(52), Some(false), 1.0),
                stored_trade(6, None, Some(false), 3.0),
                stored_trade(7, Some(53), None, 4.0),
                stored_trade(10, Some(54), Some(false), 5.0),
            ],
        );

        let fills = Fill::read(&path, &(HOUR_15_MS..HOUR_15_MS + 10)).unwrap();

        let fill = |ms, oid, size| Fill {
            ts_ms: HOUR_15_MS + ms,
            oid,
            size,
        };
        assert_eq!(
            fills,
            Some(vec![fill(0, 51, 0.25), fill(5, 52, 2.0), fill(5, 52, 1.0)])
        );
    }

    #[rstest]
    fn test_absent_trades_file_reads_as_none_and_an_empty_one_as_no_fills(dir: TempDir) {
        let window = HOUR_15_MS..HOUR_15_MS + 10;

        let absent = Fill::read(&dir.path().join("absent.parquet"), &window).unwrap();
        let empty = Fill::read(&store::<Trade>(&dir, &[]), &window).unwrap();

        assert_eq!((absent, empty), (None, Some(Vec::new())));
    }

    #[rstest]
    fn test_trades_file_without_a_column_is_an_error(dir: TempDir) {
        let path = store(&dir, &[stored_diff(0, 51, DiffType::New, Some(1.0))]);

        let error = Fill::read(&path, &(0..i64::MAX)).unwrap_err();

        assert!(
            error
                .to_string()
                .ends_with("column order_id is absent or has another type"),
            "{error}"
        );
    }
}
