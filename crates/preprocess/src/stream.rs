//! Replays the stored L4 diffs around one hour into book events.

use std::{
    collections::VecDeque,
    path::{Path, PathBuf},
};

use lob_forecasting_core::l4_book::{L4Book, Side};
use lob_forecasting_oxarchive::{
    Dataset, Instrument, Partition,
    layout::HOUR_MS,
    models::DiffType,
    reader::{Checkpoint, DiffReader},
};

use crate::error::Error;

/// Part of a replay a step belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Phase {
    /// The hour before, replayed to have a book and running state when the hour starts.
    Warmup,
    /// The hour itself.
    Hour,
}

/// What a diff did to its order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// The order joined the book: a `new` diff.
    Submit,
    /// An order with remaining size left the book: a `remove` diff.
    Cancel,
    /// The size of the order changed: an `update` diff, as a fill produces.
    Execute,
    /// An order filled down to size zero left the book: the `remove` diff that follows its
    /// last fill later in the same block.
    Clear,
}

/// Best prices of a book; a side without an open order has none.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Quote {
    pub(crate) bid: Option<f64>,
    pub(crate) ask: Option<f64>,
}

impl Quote {
    fn of(book: &L4Book) -> Self {
        Self {
            bid: book.best_price(Side::Bid),
            ask: book.best_price(Side::Ask),
        }
    }

    pub(crate) const fn best(self, side: Side) -> Option<f64> {
        match side {
            Side::Bid => self.bid,
            Side::Ask => self.ask,
        }
    }

    /// Returns the mean of the best bid and ask; `None` unless both sides have an open order.
    pub(crate) fn mid(self) -> Option<f64> {
        Some(f64::midpoint(self.bid?, self.ask?))
    }
}

/// One diff applied to the book.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Step {
    pub(crate) phase: Phase,
    /// Row of the diff in its file, from 0.
    pub(crate) row: u32,
    /// Block time in Unix milliseconds.
    pub(crate) ts_ms: i64,
    pub(crate) kind: Kind,
    pub(crate) side: Side,
    pub(crate) price: f64,
    /// Size submitted, canceled or filled; 0 for [`Kind::Clear`].
    pub(crate) size: f64,
    pub(crate) before: Quote,
    pub(crate) after: Quote,
}

impl Step {
    /// Returns how far the price of the order is behind the best price its side had before the
    /// change, in price units: negative when the order improves on it, `None` when the side
    /// had no open order.
    pub(crate) fn depth(&self) -> Option<f64> {
        let best = self.before.best(self.side)?;
        Some(match self.side {
            Side::Bid => best - self.price,
            Side::Ask => self.price - best,
        })
    }
}

/// Diffs of a replay that produced no step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Skipped {
    /// Diffs of the hour that come before the first checkpoint, when there is no book yet.
    pub(crate) unanchored: u64,
    /// Diffs the book refused, such as an update of an order it does not hold.
    pub(crate) rejected: u64,
}

struct Segment {
    phase: Phase,
    start_ms: i64,
}

struct OpenSegment {
    phase: Phase,
    diffs: DiffReader,
    checkpoint: Option<(Checkpoint, PathBuf)>,
    row: u32,
}

/// The steps of one hour, preceded by those of the hour before it.
///
/// The book starts from the first checkpoint found, in the hour before or else in the hour
/// itself, and every later diff is applied in file order. Diffs before that checkpoint produce
/// no step.
pub(crate) struct HourStream {
    data_root: PathBuf,
    instrument: Instrument,
    pending: VecDeque<Segment>,
    open: Option<OpenSegment>,
    book: Option<L4Book>,
    quote: Quote,
    skipped: Skipped,
}

impl HourStream {
    /// Opens the replay of the hour that starts at `hour_start_ms`; `None` when the diff file
    /// of the hour does not exist.
    pub(crate) fn open(
        data_root: &Path,
        instrument: &Instrument,
        hour_start_ms: i64,
    ) -> Result<Option<Self>, Error> {
        let hour = Partition::containing(Dataset::L4Diffs, hour_start_ms)?;
        if !data_root.join(hour.data_path(instrument)).is_file() {
            return Ok(None);
        }
        let segments = [
            (Phase::Warmup, hour.start_ms() - HOUR_MS),
            (Phase::Hour, hour.start_ms()),
        ];
        Ok(Some(Self {
            data_root: data_root.to_owned(),
            instrument: instrument.clone(),
            pending: segments
                .into_iter()
                .map(|(phase, start_ms)| Segment { phase, start_ms })
                .collect(),
            open: None,
            book: None,
            quote: Quote::default(),
            skipped: Skipped::default(),
        }))
    }

    /// Returns the diffs read so far that produced no step.
    pub(crate) const fn skipped(&self) -> Skipped {
        self.skipped
    }

    /// Applies diffs until one changes the book and returns it as a step; `None` after the last
    /// diff of the hour.
    pub(crate) fn next_step(&mut self) -> Result<Option<Step>, Error> {
        loop {
            let Some(open) = &mut self.open else {
                let Some(segment) = self.pending.pop_front() else {
                    return Ok(None);
                };
                self.open = self.open_segment(&segment)?;
                continue;
            };
            let Some(diff) = open.diffs.next() else {
                // A checkpoint taken after the last diff of its hour
                if let Some((checkpoint, path)) = open.checkpoint.take() {
                    self.anchor(&checkpoint, &path)?;
                }
                self.open = None;
                continue;
            };
            let diff = diff?;
            let (phase, row) = (open.phase, open.row);
            open.row += 1;
            let reached = open
                .checkpoint
                .take_if(|(checkpoint, _)| diff.block_number > checkpoint.last_block_number);
            if let Some((checkpoint, path)) = reached {
                self.anchor(&checkpoint, &path)?;
            }
            let Some(book) = &mut self.book else {
                if phase == Phase::Hour {
                    self.skipped.unanchored += 1;
                }
                continue;
            };

            let resting = book.get(diff.oid).map(|order| order.size);
            let change = match (diff.diff_type, diff.new_size, resting) {
                (DiffType::New, Some(size), None) => Some((Kind::Submit, size)),
                (DiffType::Update, Some(size), Some(resting)) => {
                    Some((Kind::Execute, resting - size))
                }
                (DiffType::Remove, _, Some(resting)) if resting > 0.0 => {
                    Some((Kind::Cancel, resting))
                }
                (DiffType::Remove, _, Some(_)) => Some((Kind::Clear, 0.0)),
                _ => None,
            };
            let Some((kind, size)) = change.filter(|_| diff.apply(book).is_ok()) else {
                self.skipped.rejected += 1;
                continue;
            };
            let before = self.quote;
            self.quote = Quote::of(book);
            return Ok(Some(Step {
                phase,
                row,
                ts_ms: diff.ts_ms,
                kind,
                side: diff.side,
                price: diff.price,
                size,
                before,
                after: self.quote,
            }));
        }
    }

    /// Opens the diff file of `segment`, and its checkpoint while there is no book; `None` when
    /// the diff file does not exist.
    fn open_segment(&self, segment: &Segment) -> Result<Option<OpenSegment>, Error> {
        let path = |dataset| -> Result<PathBuf, Error> {
            let partition = Partition::containing(dataset, segment.start_ms)?;
            Ok(self.data_root.join(partition.data_path(&self.instrument)))
        };
        let Some(diffs) = DiffReader::open(&path(Dataset::L4Diffs)?)? else {
            return Ok(None);
        };
        let mut checkpoint = None;
        if self.book.is_none() {
            let path = path(Dataset::L4Checkpoints)?;
            checkpoint = Checkpoint::read(&path)?.map(|checkpoint| (checkpoint, path));
        }
        Ok(Some(OpenSegment {
            phase: segment.phase,
            diffs,
            checkpoint,
            row: 0,
        }))
    }

    fn anchor(&mut self, checkpoint: &Checkpoint, path: &Path) -> Result<(), Error> {
        let book = checkpoint.book().map_err(|source| Error::Checkpoint {
            path: path.to_owned(),
            source,
        })?;
        self.quote = Quote::of(&book);
        self.book = Some(book);
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod testing {
    use lob_forecasting_oxarchive::{
        TableWriter,
        models::{self, L4Checkpoint, L4Diff, L4Order},
    };

    use super::*;

    /// 2026-11-10T15:00:00Z
    pub(crate) const HOUR_MS_15: i64 = 1_794_322_800_000;
    const USER: &str = "0x023a3d058020fb76cca98f01b3c48c8938a22355";

    pub(crate) fn instrument() -> Instrument {
        Instrument::new("BTC").unwrap()
    }

    const fn side(bid: bool) -> models::Side {
        if bid {
            models::Side::Bid
        } else {
            models::Side::Ask
        }
    }

    /// A diff of block `block`, whose time is `block` milliseconds into the hour that starts
    /// `hour` hours after [`HOUR_MS_15`]. A positive `price` is a bid, a negative one an ask.
    pub(crate) fn diff(
        hour: i64,
        block: u32,
        oid: u64,
        price: f64,
        change: (DiffType, Option<f64>),
    ) -> L4Diff {
        L4Diff {
            ts_ms: HOUR_MS_15 + hour * HOUR_MS + i64::from(block),
            block_number: u64::from(block),
            seq: 0,
            oid,
            user_address: USER.to_owned(),
            coin: "BTC".to_owned(),
            side: side(price > 0.0),
            price: price.abs(),
            diff_type: change.0,
            new_size: change.1,
            insert_before: None,
        }
    }

    pub(crate) fn order(oid: u64, price: f64, size: f64) -> L4Order {
        L4Order {
            oid,
            user_address: USER.to_owned(),
            side: side(price > 0.0),
            price: price.abs(),
            size,
            queued_ts_ms: HOUR_MS_15,
        }
    }

    pub(crate) fn store_diffs(root: &Path, hour: i64, diffs: &[L4Diff]) {
        let partition =
            Partition::containing(Dataset::L4Diffs, HOUR_MS_15 + hour * HOUR_MS).unwrap();
        let mut writer =
            TableWriter::create(&root.join(partition.data_path(&instrument()))).unwrap();
        writer.write(diffs).unwrap();
        writer.finish().unwrap();
    }

    pub(crate) fn store_checkpoint(root: &Path, hour: i64, last_block: u64, orders: &[L4Order]) {
        let (bids, asks): (Vec<_>, Vec<_>) = orders
            .iter()
            .cloned()
            .partition(|order| order.side == models::Side::Bid);
        let checkpoint = L4Checkpoint {
            coin: "BTC".to_owned(),
            ts_ms: HOUR_MS_15,
            checkpoint_ts_ms: HOUR_MS_15,
            diffs_applied: 0,
            last_block_number: last_block,
            bid_count: bids.len() as u64,
            ask_count: asks.len() as u64,
            total_bid_size: 0.0,
            total_ask_size: 0.0,
            bids,
            asks,
        };
        let partition =
            Partition::containing(Dataset::L4Checkpoints, HOUR_MS_15 + hour * HOUR_MS).unwrap();
        let mut writer =
            TableWriter::create(&root.join(partition.data_path(&instrument()))).unwrap();
        writer.write(&[checkpoint]).unwrap();
        writer.finish().unwrap();
    }

    pub(crate) const NEW: fn(f64) -> (DiffType, Option<f64>) = |size| (DiffType::New, Some(size));
    pub(crate) const UPDATE: fn(f64) -> (DiffType, Option<f64>) =
        |size| (DiffType::Update, Some(size));
    pub(crate) const REMOVE: (DiffType, Option<f64>) = (DiffType::Remove, None);

    /// Stores hour -1 with a checkpoint at block 10 (bids 1 @ 100 and 2 @ 99, ask 51 @ 102)
    /// and three diffs, and hour 0 with seven diffs.
    pub(crate) fn store_two_hours(root: &Path) {
        store_checkpoint(
            root,
            -1,
            10,
            &[
                order(1, 100.0, 1.0),
                order(2, 99.0, 2.0),
                order(51, -102.0, 5.0),
            ],
        );
        store_diffs(
            root,
            -1,
            &[
                // In the checkpoint already
                diff(-1, 10, 2, 99.0, NEW(2.0)),
                diff(-1, 11, 3, 100.0, NEW(3.0)),
                diff(-1, 12, 52, -101.0, NEW(4.0)),
            ],
        );
        store_diffs(
            root,
            0,
            &[
                diff(0, 20, 1, 100.0, UPDATE(0.0)),
                diff(0, 20, 3, 100.0, UPDATE(0.0)),
                diff(0, 20, 1, 100.0, REMOVE),
                diff(0, 20, 3, 100.0, REMOVE),
                // Unknown order
                diff(0, 21, 9, 100.0, UPDATE(1.0)),
                diff(0, 21, 4, 60.0, NEW(7.0)),
                diff(0, 25, 52, -101.0, REMOVE),
            ],
        );
    }
}

#[cfg(test)]
mod tests {
    use rstest::{fixture, rstest};
    use tempfile::TempDir;

    use super::{testing::*, *};

    #[fixture]
    fn dir() -> TempDir {
        tempfile::tempdir().unwrap()
    }

    fn steps(dir: &TempDir) -> (Vec<Step>, Skipped) {
        let mut stream = HourStream::open(dir.path(), &instrument(), HOUR_MS_15)
            .unwrap()
            .unwrap();
        let mut steps = Vec::new();
        while let Some(step) = stream.next_step().unwrap() {
            steps.push(step);
        }
        (steps, stream.skipped())
    }

    const fn quote(bid: f64, ask: f64) -> Quote {
        Quote {
            bid: Some(bid),
            ask: Some(ask),
        }
    }

    #[rstest]
    fn test_hour_is_replayed_after_the_hour_before(dir: TempDir) {
        store_two_hours(dir.path());

        let (steps, skipped) = steps(&dir);

        let step = |phase, row, block: i64, kind, side, price, size, before, after| Step {
            phase,
            row,
            ts_ms: HOUR_MS_15 + block + if phase == Phase::Hour { 0 } else { -HOUR_MS },
            kind,
            side,
            price,
            size,
            before,
            after,
        };
        let (warmup, hour) = (Phase::Warmup, Phase::Hour);
        let (bid, ask) = (Side::Bid, Side::Ask);
        let (wide, tight, lower) = (quote(100.0, 102.0), quote(100.0, 101.0), quote(99.0, 101.0));
        assert_eq!(
            steps,
            [
                step(warmup, 1, 11, Kind::Submit, bid, 100.0, 3.0, wide, wide),
                step(warmup, 2, 12, Kind::Submit, ask, 101.0, 4.0, wide, tight),
                step(hour, 0, 20, Kind::Execute, bid, 100.0, 1.0, tight, tight),
                step(hour, 1, 20, Kind::Execute, bid, 100.0, 3.0, tight, lower),
                step(hour, 2, 20, Kind::Clear, bid, 100.0, 0.0, lower, lower),
                step(hour, 3, 20, Kind::Clear, bid, 100.0, 0.0, lower, lower),
                step(hour, 5, 21, Kind::Submit, bid, 60.0, 7.0, lower, lower),
                step(
                    hour,
                    6,
                    25,
                    Kind::Cancel,
                    ask,
                    101.0,
                    4.0,
                    lower,
                    quote(99.0, 102.0)
                ),
            ]
        );
        assert_eq!(
            skipped,
            Skipped {
                unanchored: 0,
                rejected: 1
            }
        );
    }

    #[rstest]
    fn test_depth_is_measured_from_the_best_price_before_the_step(dir: TempDir) {
        store_two_hours(dir.path());

        let (steps, _) = steps(&dir);

        let depths: Vec<_> = steps.iter().map(Step::depth).collect();
        let expected = [0.0, -1.0, 0.0, 0.0, -1.0, -1.0, 39.0, 0.0];
        assert_eq!(depths, expected.map(Some));
    }

    #[rstest]
    fn test_hour_without_the_hour_before_starts_at_its_own_checkpoint(dir: TempDir) {
        store_checkpoint(dir.path(), 0, 21, &[order(1, 100.0, 1.0)]);
        store_diffs(
            dir.path(),
            0,
            &[
                diff(0, 20, 1, 100.0, NEW(1.0)),
                diff(0, 21, 5, 98.0, NEW(1.0)),
                diff(0, 22, 51, -103.0, NEW(2.0)),
                diff(0, 23, 1, 100.0, REMOVE),
            ],
        );

        let (steps, skipped) = steps(&dir);

        let rows: Vec<_> = steps.iter().map(|step| (step.row, step.kind)).collect();
        assert_eq!(rows, [(2, Kind::Submit), (3, Kind::Cancel)]);
        assert_eq!(
            steps[0].before,
            Quote {
                bid: Some(100.0),
                ask: None
            }
        );
        assert_eq!(steps[0].depth(), None);
        assert_eq!(
            steps[1].after,
            Quote {
                bid: None,
                ask: Some(103.0)
            }
        );
        assert_eq!(steps[1].after.mid(), None);
        assert_eq!(
            skipped,
            Skipped {
                unanchored: 2,
                rejected: 0
            }
        );
    }

    #[rstest]
    fn test_checkpoint_after_the_last_diff_of_the_hour_before_starts_the_book(dir: TempDir) {
        store_checkpoint(
            dir.path(),
            -1,
            15,
            &[order(1, 100.0, 1.0), order(51, -101.0, 1.0)],
        );
        store_diffs(dir.path(), -1, &[diff(-1, 12, 1, 100.0, NEW(1.0))]);
        store_diffs(dir.path(), 0, &[diff(0, 20, 1, 100.0, UPDATE(0.25))]);

        let (steps, skipped) = steps(&dir);

        assert_eq!(steps.len(), 1);
        assert_eq!(
            (steps[0].phase, steps[0].kind, steps[0].size),
            (Phase::Hour, Kind::Execute, 0.75)
        );
        assert_eq!(steps[0].after.mid(), Some(100.5));
        assert_eq!(skipped, Skipped::default());
    }

    #[rstest]
    fn test_hour_without_any_checkpoint_has_no_step(dir: TempDir) {
        store_diffs(dir.path(), 0, &[diff(0, 20, 1, 100.0, NEW(1.0))]);

        let (steps, skipped) = steps(&dir);

        assert_eq!(steps, []);
        assert_eq!(
            skipped,
            Skipped {
                unanchored: 1,
                rejected: 0
            }
        );
    }

    #[rstest]
    fn test_hour_without_a_diff_file_is_not_opened(dir: TempDir) {
        store_two_hours(dir.path());

        let next = HourStream::open(dir.path(), &instrument(), HOUR_MS_15 + HOUR_MS).unwrap();

        assert!(next.is_none());
    }
}
