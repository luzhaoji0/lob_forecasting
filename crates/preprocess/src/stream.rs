//! Replays the stored L4 diffs around one hour into book events.

use std::{
    collections::{HashMap, VecDeque},
    iter::Peekable,
    path::{Path, PathBuf},
};

use lob_forecasting_core::l4_book::{L4Book, Level, Side};
use lob_forecasting_oxarchive::{
    Dataset, Instrument, Partition,
    layout::HOUR_MS,
    models::DiffType,
    reader::{Checkpoint, Diff, DiffReader, Fill},
};

use crate::error::Error;

/// Largest difference, as a fraction of the size of the order, between the size an `update`
/// diff takes from its order and the size of the trade that caused it. Sizes are decimal and
/// the size taken is a difference of two of them, so the two are not always equal as `f64`.
const SIZE_TOLERANCE: f64 = 1e-9;

/// Part of a replay a step belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Phase {
    /// The hour before, replayed to have a book and running state when the hour starts.
    Warmup,
    /// The hour itself.
    Hour,
    /// The hour after, replayed for the future that targets need.
    Ahead,
}

/// What a diff did to the size of its order. The discriminant is the code of the event type in
/// the `event_type` column of an events array.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum EventType {
    /// The order joined the book: a `new` diff. An owner who changes the size or price of an
    /// order cancels it and submits another.
    Submit = 0,
    /// Size left the book without a trade: a `remove` diff of an order with remaining size, or
    /// an `update` diff without a trade. The venue lowers a reduce-only order by such an
    /// `update` when the orders of its owner on that side exceed the owner's position, and
    /// removes an order a matching reaches when its owner lacks the margin for the fill.
    Cancel = 1,
    /// The order was filled in part or in full: an `update` diff that lowers the size of its
    /// order by the size of a stored trade of that order in the same block.
    Fill = 2,
}

impl EventType {
    /// Every event type, in the order of its code.
    pub(crate) const ALL: [Self; 3] = [Self::Submit, Self::Cancel, Self::Fill];

    /// Returns the name of the event type in `config.json`.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Submit => "submit",
            Self::Cancel => "cancel",
            Self::Fill => "fill",
        }
    }

    /// Returns the code of the event type in an events array.
    pub(crate) const fn code(self) -> u8 {
        self as u8
    }
}

/// Best price levels of a book; a side without an open order has none.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Quote {
    pub(crate) bid: Option<Level>,
    pub(crate) ask: Option<Level>,
}

impl Quote {
    fn of(book: &L4Book) -> Self {
        Self {
            bid: book.levels(Side::Bid).next(),
            ask: book.levels(Side::Ask).next(),
        }
    }

    /// Returns the best price of `side`.
    pub(crate) fn best(self, side: Side) -> Option<f64> {
        let level = match side {
            Side::Bid => self.bid,
            Side::Ask => self.ask,
        };
        level.map(|level| level.price)
    }

    /// Returns the mean of the best bid and ask; `None` unless both sides have an open order.
    pub(crate) fn mid(self) -> Option<f64> {
        Some(f64::midpoint(self.bid?.price, self.ask?.price))
    }
}

/// One diff that changed the size of its order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Step {
    pub(crate) phase: Phase,
    /// Block time in Unix milliseconds.
    pub(crate) ts_ms: i64,
    pub(crate) event_type: EventType,
    pub(crate) side: Side,
    pub(crate) price: f64,
    /// Size that joined the book, left it without a trade or was filled.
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

/// Diffs of a replay that were not applied to a book.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Skipped {
    /// Diffs of the hour that come before the first checkpoint, when there is no book yet.
    pub(crate) unanchored: u64,
    /// Diffs the replay refused: one the book cannot apply, such as an update of an order it
    /// does not hold, or an `update` that raises the size of its order.
    pub(crate) rejected: u64,
}

struct Segment {
    phase: Phase,
    start_ms: i64,
}

/// The stored fills of an hour that no `update` diff has been matched to: their sizes by order
/// and block time.
struct Fills(HashMap<(u64, i64), Vec<f64>>);

impl Fills {
    fn new(fills: &[Fill]) -> Self {
        let mut sizes: HashMap<_, Vec<_>> = HashMap::new();
        for fill in fills {
            sizes
                .entry((fill.oid, fill.ts_ms))
                .or_default()
                .push(fill.size);
        }
        Self(sizes)
    }

    /// Returns whether a fill of `size` of the order `oid` in the block at `ts_ms`, within
    /// `tolerance`, is left.
    fn holds(&self, oid: u64, ts_ms: i64, size: f64, tolerance: f64) -> bool {
        let sizes = self.0.get(&(oid, ts_ms));
        sizes.is_some_and(|sizes| sizes.iter().any(|fill| (fill - size).abs() <= tolerance))
    }

    /// Takes a fill of `size` of the order `oid` in the block at `ts_ms`, within `tolerance`,
    /// if one is left.
    fn take(&mut self, oid: u64, ts_ms: i64, size: f64, tolerance: f64) {
        let Some(sizes) = self.0.get_mut(&(oid, ts_ms)) else {
            return;
        };
        let found = sizes
            .iter()
            .position(|fill| (fill - size).abs() <= tolerance);
        if let Some(at) = found {
            sizes.swap_remove(at);
        }
    }
}

struct OpenSegment {
    phase: Phase,
    diffs: Peekable<DiffReader>,
    /// Diffs of the block being replayed that are not applied yet, in the order they are
    /// applied.
    block: VecDeque<Diff>,
    fills: Fills,
    checkpoint: Option<(Checkpoint, PathBuf)>,
}

impl OpenSegment {
    /// Returns the next diff to apply, after reading the rest of its block; `None` after the
    /// last diff of the file.
    fn next_diff(&mut self) -> Option<Result<Diff, Error>> {
        if self.block.is_empty() {
            let first = match self.diffs.next()? {
                Ok(first) => first,
                Err(e) => return Some(Err(e.into())),
            };
            self.block.push_back(first);
            let in_block = |next: &Result<Diff, _>| {
                next.as_ref()
                    .is_ok_and(|next| next.block_number == first.block_number)
            };
            while let Some(Ok(diff)) = self.diffs.next_if(in_block) {
                self.block.push_back(diff);
            }
        }
        self.block.pop_front().map(Ok)
    }

    /// Puts ahead of `fill`, a fill that is about to be applied to `book`, the `remove` of
    /// every order its matching canceled before reaching the order of `fill`, and returns
    /// whether there was one. `fill` is then applied after them.
    ///
    /// A matching fills or cancels each order it reaches in price-time priority, and the
    /// `remove` diffs of the orders it took out follow its `update` diffs. An open order ahead
    /// of a filled one was therefore canceled before that fill when its next diff is a
    /// `remove` in the same block.
    fn advance_passed(&mut self, book: &L4Book, fill: Diff) -> bool {
        let ahead = book
            .orders(fill.side)
            .take_while(|order| order.oid != fill.oid)
            .filter(|order| order.size > 0.0);
        let mut passed = Vec::new();
        for order in ahead {
            let next = self.block.iter().position(|diff| diff.oid == order.oid);
            if let Some(at) = next
                && self.block[at].diff_type == DiffType::Remove
                && let Some(remove) = self.block.remove(at)
            {
                passed.push(remove);
            }
        }
        if passed.is_empty() {
            return false;
        }
        self.block.push_front(fill);
        for remove in passed.into_iter().rev() {
            self.block.push_front(remove);
        }
        true
    }

    /// Returns whether `update`, which takes the size `taken` of a stored fill from its order,
    /// is a cut by the venue that comes before that fill: an open order of `book` that the
    /// block does not remove next is ahead of its order, which a fill does not leave behind,
    /// and a later `update` of the block takes the same size from the order again.
    fn precedes_its_fill(&self, book: &L4Book, update: &Diff, taken: f64, tolerance: f64) -> bool {
        let stays = |oid| {
            let next = self.block.iter().find(|diff| diff.oid == oid);
            next.is_none_or(|diff| diff.diff_type != DiffType::Remove)
        };
        let mut ahead = book
            .orders(update.side)
            .take_while(|order| order.oid != update.oid);
        if !ahead.any(|order| order.size > 0.0 && stays(order.oid)) {
            return false;
        }
        let later = self
            .block
            .iter()
            .filter(|diff| diff.oid == update.oid && diff.diff_type == DiffType::Update);
        let mut left = update.new_size;
        for diff in later {
            if let Some((before, after)) = left.zip(diff.new_size)
                && (before - after - taken).abs() <= tolerance
            {
                return true;
            }
            left = diff.new_size;
        }
        false
    }
}

/// The steps of one hour, preceded by those of the hour before it and, on request, followed by
/// those of the hour after it.
///
/// The book starts from the first checkpoint found in these hours, and every later diff is
/// applied in file order, except the `remove` of an order that a matching canceled: it is
/// applied before the first fill of an order behind it. Diffs before that checkpoint produce
/// no step. The stored trades of each hour tell which `update` diffs are fills. The hour before
/// or after is left out when its diff file or its trades file does not exist.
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
    /// Returns whether the diff file and the trades file of the hour that starts at
    /// `hour_start_ms` exist.
    pub(crate) fn has_source(
        data_root: &Path,
        instrument: &Instrument,
        hour_start_ms: i64,
    ) -> Result<bool, Error> {
        for dataset in [Dataset::L4Diffs, Dataset::Trades] {
            let partition = Partition::containing(dataset, hour_start_ms)?;
            if !data_root.join(partition.data_path(instrument)).is_file() {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Opens the replay of the hour that starts at `hour_start_ms`, continued into the hour
    /// after it when `ahead` is set; `None` when the diff file or the trades file of the hour
    /// does not exist.
    pub(crate) fn open(
        data_root: &Path,
        instrument: &Instrument,
        hour_start_ms: i64,
        ahead: bool,
    ) -> Result<Option<Self>, Error> {
        if !Self::has_source(data_root, instrument, hour_start_ms)? {
            return Ok(None);
        }
        let hour = Partition::containing(Dataset::L4Diffs, hour_start_ms)?;
        let mut pending = VecDeque::from([
            Segment {
                phase: Phase::Warmup,
                start_ms: hour.start_ms() - HOUR_MS,
            },
            Segment {
                phase: Phase::Hour,
                start_ms: hour.start_ms(),
            },
        ]);
        if ahead {
            pending.push_back(Segment {
                phase: Phase::Ahead,
                start_ms: hour.end_ms(),
            });
        }
        Ok(Some(Self {
            data_root: data_root.to_owned(),
            instrument: instrument.clone(),
            pending,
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

    /// Returns the book as the last step left it; `None` before the first step.
    pub(crate) const fn book(&self) -> Option<&L4Book> {
        self.book.as_ref()
    }

    /// Applies diffs until one changes the size of its order and returns it as a step; `None`
    /// after the last diff of the last hour.
    pub(crate) fn next_step(&mut self) -> Result<Option<Step>, Error> {
        loop {
            let Some(open) = &mut self.open else {
                let Some(segment) = self.pending.pop_front() else {
                    return Ok(None);
                };
                self.open = self.open_segment(&segment)?;
                continue;
            };
            let Some(diff) = open.next_diff() else {
                // A checkpoint taken after the last diff of its hour
                if let Some((checkpoint, path)) = open.checkpoint.take() {
                    let book = anchor(&checkpoint, &path)?;
                    self.quote = Quote::of(&book);
                    self.book = Some(book);
                }
                self.open = None;
                continue;
            };
            let diff = diff?;
            let phase = open.phase;
            let reached = open
                .checkpoint
                .take_if(|(checkpoint, _)| diff.block_number > checkpoint.last_block_number);
            if let Some((checkpoint, path)) = reached {
                let book = anchor(&checkpoint, &path)?;
                self.quote = Quote::of(&book);
                self.book = Some(book);
            }
            let Some(book) = &mut self.book else {
                if phase == Phase::Hour {
                    self.skipped.unanchored += 1;
                }
                continue;
            };

            let resting = book.get(diff.oid).map(|order| order.size);
            let (event_type, size) = match (diff.diff_type, diff.new_size, resting) {
                (DiffType::New, Some(size), None) => (EventType::Submit, size),
                (DiffType::Update, Some(size), Some(resting)) if size <= resting => {
                    let (taken, tolerance) = (resting - size, SIZE_TOLERANCE * resting);
                    if !open.fills.holds(diff.oid, diff.ts_ms, taken, tolerance)
                        || open.precedes_its_fill(book, &diff, taken, tolerance)
                    {
                        (EventType::Cancel, taken)
                    } else if open.advance_passed(book, diff) {
                        continue;
                    } else {
                        open.fills.take(diff.oid, diff.ts_ms, taken, tolerance);
                        (EventType::Fill, taken)
                    }
                }
                (DiffType::Remove, _, Some(resting)) => (EventType::Cancel, resting),
                _ => {
                    self.skipped.rejected += 1;
                    continue;
                }
            };
            if diff.apply(book).is_err() {
                self.skipped.rejected += 1;
                continue;
            }

            // A diff that changes no size is no event. The `remove` that follows the last fill
            // of an order takes out an order of size zero, which is not open, so no level
            // changes either.
            if size <= 0.0 {
                continue;
            }
            let before = self.quote;
            self.quote = Quote::of(book);
            return Ok(Some(Step {
                phase,
                ts_ms: diff.ts_ms,
                event_type,
                side: diff.side,
                price: diff.price,
                size,
                before,
                after: self.quote,
            }));
        }
    }

    /// Opens the diff file of `segment` with the fills of its hour, and its checkpoint while
    /// there is no book; `None` when the diff file or the trades file does not exist.
    fn open_segment(&self, segment: &Segment) -> Result<Option<OpenSegment>, Error> {
        let path = |dataset| -> Result<PathBuf, Error> {
            let partition = Partition::containing(dataset, segment.start_ms)?;
            Ok(self.data_root.join(partition.data_path(&self.instrument)))
        };
        let Some(diffs) = DiffReader::open(&path(Dataset::L4Diffs)?)? else {
            return Ok(None);
        };
        let trades = path(Dataset::Trades)?;
        let hour = segment.start_ms..segment.start_ms + HOUR_MS;
        let Some(fills) = Fill::read(&trades, &hour)? else {
            return Ok(None);
        };
        let mut checkpoint = None;
        if self.book.is_none() {
            let path = path(Dataset::L4Checkpoints)?;
            checkpoint = Checkpoint::read(&path)?.map(|checkpoint| (checkpoint, path));
        }
        Ok(Some(OpenSegment {
            phase: segment.phase,
            diffs: diffs.peekable(),
            block: VecDeque::new(),
            fills: Fills::new(&fills),
            checkpoint,
        }))
    }
}

/// Returns the book of the checkpoint stored at `path`.
fn anchor(checkpoint: &Checkpoint, path: &Path) -> Result<L4Book, Error> {
    checkpoint.book().map_err(|source| Error::Checkpoint {
        path: path.to_owned(),
        source,
    })
}

#[cfg(test)]
pub(crate) mod testing {
    use lob_forecasting_oxarchive::{
        TableWriter,
        models::{self, L4Checkpoint, L4Diff, L4Order, Trade},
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

    /// The resting order's row of a trade of `size` of the order `oid`, in block `block` of the
    /// hour that starts `hour` hours after [`HOUR_MS_15`].
    pub(crate) fn fill(hour: i64, block: u32, oid: u64, size: f64) -> Trade {
        Trade {
            coin: "BTC".to_owned(),
            symbol: "BTC".to_owned(),
            side: models::Side::Bid,
            price: 100.0,
            size,
            ts_ms: HOUR_MS_15 + hour * HOUR_MS + i64::from(block),
            tx_hash: None,
            trade_id: None,
            order_id: Some(oid),
            crossed: Some(false),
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

    /// Stores `trades` as the trades file of the day of [`HOUR_MS_15`], replacing it.
    pub(crate) fn store_trades(root: &Path, trades: &[Trade]) {
        let partition = Partition::containing(Dataset::Trades, HOUR_MS_15).unwrap();
        let mut writer =
            TableWriter::create(&root.join(partition.data_path(&instrument()))).unwrap();
        writer.write(trades).unwrap();
        writer.finish().unwrap();
    }

    /// The fills of [`store_two_hours`].
    pub(crate) fn two_hours_fills() -> Vec<Trade> {
        vec![fill(0, 20, 1, 1.0), fill(0, 20, 3, 3.0)]
    }

    /// A quote from the `(price, size)` of the best bid and of the best ask.
    pub(crate) const fn quote(bid: (f64, f64), ask: (f64, f64)) -> Quote {
        Quote {
            bid: Some(Level {
                price: bid.0,
                size: bid.1,
            }),
            ask: Some(Level {
                price: ask.0,
                size: ask.1,
            }),
        }
    }

    pub(crate) const NEW: fn(f64) -> (DiffType, Option<f64>) = |size| (DiffType::New, Some(size));
    pub(crate) const UPDATE: fn(f64) -> (DiffType, Option<f64>) =
        |size| (DiffType::Update, Some(size));
    pub(crate) const REMOVE: (DiffType, Option<f64>) = (DiffType::Remove, None);

    /// Stores hour -1 with a checkpoint at block 10 (bids 1 @ 100 and 2 @ 99, ask 51 @ 102)
    /// and three diffs, hour 0 with seven diffs, and the trades of its two fills.
    pub(crate) fn store_two_hours(root: &Path) {
        store_trades(root, &two_hours_fills());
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

    fn steps(dir: &TempDir, ahead: bool) -> (Vec<Step>, Skipped) {
        let mut stream = HourStream::open(dir.path(), &instrument(), HOUR_MS_15, ahead)
            .unwrap()
            .unwrap();
        let mut steps = Vec::new();
        while let Some(step) = stream.next_step().unwrap() {
            steps.push(step);
        }
        (steps, stream.skipped())
    }

    fn step(
        (phase, block): (Phase, i64),
        (event_type, side, price, size): (EventType, Side, f64, f64),
        (before, after): (Quote, Quote),
    ) -> Step {
        let hour = match phase {
            Phase::Warmup => -1,
            Phase::Hour => 0,
            Phase::Ahead => 1,
        };
        Step {
            phase,
            ts_ms: HOUR_MS_15 + hour * HOUR_MS + block,
            event_type,
            side,
            price,
            size,
            before,
            after,
        }
    }

    #[rstest]
    fn test_kinds_have_the_codes_and_names_of_an_events_array() {
        let event_types =
            EventType::ALL.map(|event_type| (event_type, event_type.code(), event_type.name()));

        let expected = [
            (EventType::Submit, 0, "submit"),
            (EventType::Cancel, 1, "cancel"),
            (EventType::Fill, 2, "fill"),
        ];
        assert_eq!(event_types, expected);
    }

    #[rstest]
    fn test_hour_is_replayed_after_the_hour_before(dir: TempDir) {
        store_two_hours(dir.path());

        let (steps, skipped) = steps(&dir, false);

        let (warmup, hour) = (Phase::Warmup, Phase::Hour);
        let (bid, ask) = (Side::Bid, Side::Ask);
        let start = quote((100.0, 1.0), (102.0, 5.0));
        let joined = quote((100.0, 4.0), (102.0, 5.0));
        let tight = quote((100.0, 4.0), (101.0, 4.0));
        let hit = quote((100.0, 3.0), (101.0, 4.0));
        let lower = quote((99.0, 2.0), (101.0, 4.0));
        let wide = quote((99.0, 2.0), (102.0, 5.0));
        assert_eq!(
            steps,
            [
                step(
                    (warmup, 11),
                    (EventType::Submit, bid, 100.0, 3.0),
                    (start, joined)
                ),
                step(
                    (warmup, 12),
                    (EventType::Submit, ask, 101.0, 4.0),
                    (joined, tight)
                ),
                step((hour, 20), (EventType::Fill, bid, 100.0, 1.0), (tight, hit)),
                step((hour, 20), (EventType::Fill, bid, 100.0, 3.0), (hit, lower)),
                step(
                    (hour, 21),
                    (EventType::Submit, bid, 60.0, 7.0),
                    (lower, lower)
                ),
                step(
                    (hour, 25),
                    (EventType::Cancel, ask, 101.0, 4.0),
                    (lower, wide)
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
    fn test_hour_after_is_replayed_on_request(dir: TempDir) {
        store_two_hours(dir.path());
        store_diffs(dir.path(), 1, &[diff(1, 30, 5, 99.0, NEW(1.0))]);

        let (without, _) = steps(&dir, false);
        let (with, _) = steps(&dir, true);

        let wide = quote((99.0, 2.0), (102.0, 5.0));
        let joined = quote((99.0, 3.0), (102.0, 5.0));
        let ahead = step(
            (Phase::Ahead, 30),
            (EventType::Submit, Side::Bid, 99.0, 1.0),
            (wide, joined),
        );
        assert_eq!(without.len(), 6);
        assert_eq!(with[..6], without);
        assert_eq!(with[6..], [ahead]);
    }

    #[rstest]
    fn test_book_is_the_book_after_the_last_step(dir: TempDir) {
        store_two_hours(dir.path());
        let mut stream = HourStream::open(dir.path(), &instrument(), HOUR_MS_15, false)
            .unwrap()
            .unwrap();
        let before_any = stream.book().is_none();

        let first = stream.next_step().unwrap().unwrap();

        let levels: Vec<_> = stream.book().unwrap().levels(Side::Bid).collect();
        assert!(before_any);
        assert_eq!(first.ts_ms, HOUR_MS_15 - HOUR_MS + 11);
        assert_eq!(
            levels,
            [
                Level {
                    price: 100.0,
                    size: 4.0
                },
                Level {
                    price: 99.0,
                    size: 2.0
                }
            ]
        );
    }

    #[rstest]
    fn test_depth_is_measured_from_the_best_price_before_the_step(dir: TempDir) {
        store_two_hours(dir.path());

        let (steps, _) = steps(&dir, false);

        let depths: Vec<_> = steps.iter().map(Step::depth).collect();
        let expected = [0.0, -1.0, 0.0, 0.0, 39.0, 0.0];
        assert_eq!(depths, expected.map(Some));
    }

    #[rstest]
    fn test_hour_without_the_hour_before_starts_at_its_own_checkpoint(dir: TempDir) {
        store_trades(dir.path(), &[]);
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

        let (steps, skipped) = steps(&dir, false);

        let blocks: Vec<_> = steps
            .iter()
            .map(|step| (step.ts_ms - HOUR_MS_15, step.event_type))
            .collect();
        assert_eq!(blocks, [(22, EventType::Submit), (23, EventType::Cancel)]);
        assert_eq!(steps[0].before.best(Side::Bid), Some(100.0));
        assert_eq!(steps[0].before.ask, None);
        assert_eq!(steps[0].depth(), None);
        assert_eq!(steps[1].after.bid, None);
        assert_eq!(steps[1].after.best(Side::Ask), Some(103.0));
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
        store_trades(dir.path(), &[fill(0, 20, 1, 0.75)]);

        let (steps, skipped) = steps(&dir, false);

        assert_eq!(steps.len(), 1);
        assert_eq!(
            (steps[0].phase, steps[0].event_type, steps[0].size),
            (Phase::Hour, EventType::Fill, 0.75)
        );
        assert_eq!(steps[0].after.mid(), Some(100.5));
        assert_eq!(skipped, Skipped::default());
    }

    #[rstest]
    fn test_update_is_a_fill_only_with_a_trade_of_its_order_block_and_size(dir: TempDir) {
        store_checkpoint(
            dir.path(),
            0,
            10,
            &[
                order(1, 100.0, 0.3),
                order(2, 100.0, 1.0),
                order(51, -101.0, 1.0),
            ],
        );
        store_diffs(
            dir.path(),
            0,
            &[
                // Lowered without a trade, then filled twice, in one block
                diff(0, 20, 1, 100.0, UPDATE(0.2)),
                diff(0, 20, 1, 100.0, UPDATE(0.15)),
                diff(0, 20, 1, 100.0, UPDATE(0.0)),
                diff(0, 20, 1, 100.0, REMOVE),
                // The trade of this order is in another block
                diff(0, 21, 2, 100.0, UPDATE(0.75)),
                diff(0, 22, 2, 100.0, UPDATE(0.5)),
                // The trade of this size is of another order
                diff(0, 23, 2, 100.0, UPDATE(0.1)),
            ],
        );
        store_trades(
            dir.path(),
            &[
                fill(0, 20, 1, 0.15),
                fill(0, 20, 1, 0.05),
                fill(0, 22, 2, 0.25),
                fill(0, 23, 1, 0.4),
            ],
        );

        let (steps, skipped) = steps(&dir, false);

        let changes: Vec<_> = steps
            .iter()
            .map(|step| (step.event_type, step.size))
            .collect();
        let lowered = 0.3 - 0.2;
        let filled = 0.2 - 0.15;
        assert_eq!(
            changes,
            [
                (EventType::Cancel, lowered),
                (EventType::Fill, filled),
                (EventType::Fill, 0.15),
                (EventType::Cancel, 0.25),
                (EventType::Fill, 0.25),
                (EventType::Cancel, 0.4),
            ]
        );
        assert_eq!(skipped, Skipped::default());
    }

    #[rstest]
    fn test_update_that_raises_the_size_of_its_order_is_refused(dir: TempDir) {
        store_trades(dir.path(), &[]);
        store_checkpoint(dir.path(), 0, 10, &[order(1, 100.0, 0.5)]);
        store_diffs(
            dir.path(),
            0,
            &[
                diff(0, 20, 1, 100.0, UPDATE(2.0)),
                diff(0, 21, 1, 100.0, REMOVE),
            ],
        );

        let (steps, skipped) = steps(&dir, false);

        let changes: Vec<_> = steps
            .iter()
            .map(|step| (step.event_type, step.size))
            .collect();
        assert_eq!(changes, [(EventType::Cancel, 0.5)]);
        assert_eq!(
            skipped,
            Skipped {
                unanchored: 0,
                rejected: 1
            }
        );
    }

    #[rstest]
    fn test_remove_of_an_order_filled_to_zero_is_no_step(dir: TempDir) {
        store_checkpoint(
            dir.path(),
            0,
            10,
            &[order(1, 100.0, 0.5), order(51, -101.0, 1.0)],
        );
        store_diffs(
            dir.path(),
            0,
            &[
                diff(0, 20, 1, 100.0, UPDATE(0.0)),
                diff(0, 20, 1, 100.0, REMOVE),
                diff(0, 21, 2, 100.0, NEW(1.0)),
            ],
        );
        store_trades(dir.path(), &[fill(0, 20, 1, 0.5)]);
        let mut stream = HourStream::open(dir.path(), &instrument(), HOUR_MS_15, false)
            .unwrap()
            .unwrap();

        let filled = stream.next_step().unwrap().unwrap();
        let orders_after_fill = stream.book().unwrap().len();
        let joined = stream.next_step().unwrap().unwrap();

        // The order of size zero is in the book until its `remove` is applied
        assert_eq!((filled.event_type, filled.size), (EventType::Fill, 0.5));
        assert_eq!(orders_after_fill, 2);
        assert_eq!((joined.event_type, joined.size), (EventType::Submit, 1.0));
        assert_eq!(stream.book().unwrap().len(), 2);
        assert_eq!(stream.next_step().unwrap(), None);
        assert_eq!(stream.skipped(), Skipped::default());
    }

    #[rstest]
    fn test_remove_of_an_order_a_matching_passed_comes_before_the_fill_behind_it(dir: TempDir) {
        store_checkpoint(
            dir.path(),
            0,
            10,
            &[
                order(1, 100.0, 1.0),
                order(2, 100.0, 0.5),
                order(4, 99.0, 0.25),
                order(3, 99.0, 2.0),
                order(51, -101.0, 1.0),
            ],
        );
        store_diffs(
            dir.path(),
            0,
            &[
                diff(0, 20, 1, 100.0, UPDATE(0.0)),
                // Passes order 2, at a better price, and order 4, ahead in its queue
                diff(0, 20, 3, 99.0, UPDATE(1.5)),
                diff(0, 20, 1, 100.0, REMOVE),
                diff(0, 20, 2, 100.0, REMOVE),
                diff(0, 20, 4, 99.0, REMOVE),
            ],
        );
        store_trades(dir.path(), &[fill(0, 20, 1, 1.0), fill(0, 20, 3, 0.5)]);

        let (steps, skipped) = steps(&dir, false);

        let (hour, bid) = ((Phase::Hour, 20), Side::Bid);
        let quotes = [
            (100.0, 1.5),
            (100.0, 0.5),
            (99.0, 2.25),
            (99.0, 2.0),
            (99.0, 1.5),
        ]
        .map(|bid| quote(bid, (101.0, 1.0)));
        assert_eq!(
            steps,
            [
                step(
                    hour,
                    (EventType::Fill, bid, 100.0, 1.0),
                    (quotes[0], quotes[1])
                ),
                step(
                    hour,
                    (EventType::Cancel, bid, 100.0, 0.5),
                    (quotes[1], quotes[2])
                ),
                step(
                    hour,
                    (EventType::Cancel, bid, 99.0, 0.25),
                    (quotes[2], quotes[3])
                ),
                step(
                    hour,
                    (EventType::Fill, bid, 99.0, 0.5),
                    (quotes[3], quotes[4])
                ),
            ]
        );
        assert_eq!(skipped, Skipped::default());
    }

    #[rstest]
    fn test_cut_of_the_size_of_a_later_fill_of_its_order_is_no_fill(dir: TempDir) {
        store_checkpoint(
            dir.path(),
            0,
            10,
            &[
                order(1, 100.0, 1.0),
                order(51, -101.0, 1.0),
                order(52, -102.0, 0.5),
            ],
        );
        store_diffs(
            dir.path(),
            0,
            &[
                // Lowered while order 51 is ahead of it, then filled by as much after order 51
                diff(0, 20, 52, -102.0, UPDATE(0.25)),
                diff(0, 20, 51, -101.0, UPDATE(0.0)),
                diff(0, 20, 52, -102.0, UPDATE(0.0)),
                diff(0, 20, 51, -101.0, REMOVE),
                diff(0, 20, 52, -102.0, REMOVE),
            ],
        );
        store_trades(dir.path(), &[fill(0, 20, 51, 1.0), fill(0, 20, 52, 0.25)]);

        let (steps, skipped) = steps(&dir, false);

        let changes: Vec<_> = steps
            .iter()
            .map(|step| (step.event_type, step.price, step.size, step.depth()))
            .collect();
        assert_eq!(
            changes,
            [
                (EventType::Cancel, 102.0, 0.25, Some(1.0)),
                (EventType::Fill, 101.0, 1.0, Some(0.0)),
                (EventType::Fill, 102.0, 0.25, Some(0.0)),
            ]
        );
        assert_eq!(skipped, Skipped::default());
    }

    #[rstest]
    fn test_cancel_of_an_order_ahead_of_a_cut_stays_after_the_cut(dir: TempDir) {
        store_checkpoint(
            dir.path(),
            0,
            10,
            &[
                order(1, 100.0, 1.0),
                order(51, -101.0, 1.0),
                order(53, -101.5, 2.0),
                order(52, -102.0, 0.5),
            ],
        );
        store_diffs(
            dir.path(),
            0,
            &[
                // Lowered while orders 51 and 53 are ahead of it; order 53 is canceled after
                diff(0, 20, 52, -102.0, UPDATE(0.25)),
                diff(0, 20, 53, -101.5, REMOVE),
                diff(0, 20, 51, -101.0, UPDATE(0.0)),
                diff(0, 20, 52, -102.0, UPDATE(0.0)),
                diff(0, 20, 51, -101.0, REMOVE),
                diff(0, 20, 52, -102.0, REMOVE),
            ],
        );
        store_trades(dir.path(), &[fill(0, 20, 51, 1.0), fill(0, 20, 52, 0.25)]);

        let (steps, skipped) = steps(&dir, false);

        let changes: Vec<_> = steps
            .iter()
            .map(|step| (step.event_type, step.price, step.size, step.depth()))
            .collect();
        assert_eq!(
            changes,
            [
                (EventType::Cancel, 102.0, 0.25, Some(1.0)),
                (EventType::Cancel, 101.5, 2.0, Some(0.5)),
                (EventType::Fill, 101.0, 1.0, Some(0.0)),
                (EventType::Fill, 102.0, 0.25, Some(0.0)),
            ]
        );
        assert_eq!(skipped, Skipped::default());
    }

    #[rstest]
    fn test_order_ahead_of_a_fill_stays_unless_its_next_diff_removes_it_in_the_block(dir: TempDir) {
        store_checkpoint(
            dir.path(),
            0,
            10,
            &[
                order(1, 100.0, 1.0),
                order(2, 100.0, 0.25),
                order(3, 99.0, 2.0),
                order(51, -101.0, 1.0),
            ],
        );
        store_diffs(
            dir.path(),
            0,
            &[
                diff(0, 20, 3, 99.0, UPDATE(1.5)),
                // Order 1 is filled after order 3; order 2 is removed in a later block
                diff(0, 20, 1, 100.0, UPDATE(0.5)),
                diff(0, 20, 1, 100.0, REMOVE),
                diff(0, 21, 2, 100.0, REMOVE),
            ],
        );
        store_trades(dir.path(), &[fill(0, 20, 3, 0.5), fill(0, 20, 1, 0.5)]);

        let (steps, skipped) = steps(&dir, false);

        let changes: Vec<_> = steps
            .iter()
            .map(|step| {
                (
                    step.ts_ms - HOUR_MS_15,
                    step.event_type,
                    step.size,
                    step.depth(),
                )
            })
            .collect();
        assert_eq!(
            changes,
            [
                (20, EventType::Fill, 0.5, Some(1.0)),
                (20, EventType::Fill, 0.5, Some(0.0)),
                (20, EventType::Cancel, 0.5, Some(0.0)),
                (21, EventType::Cancel, 0.25, Some(0.0)),
            ]
        );
        assert_eq!(skipped, Skipped::default());
    }

    #[rstest]
    fn test_hour_without_a_trades_file_is_not_opened(dir: TempDir) {
        store_checkpoint(dir.path(), 0, 10, &[order(1, 100.0, 1.0)]);
        store_diffs(dir.path(), 0, &[diff(0, 20, 1, 100.0, UPDATE(0.5))]);

        let has_source = HourStream::has_source(dir.path(), &instrument(), HOUR_MS_15).unwrap();
        let stream = HourStream::open(dir.path(), &instrument(), HOUR_MS_15, false).unwrap();

        assert!(!has_source);
        assert!(stream.is_none());
    }

    #[rstest]
    fn test_hour_after_without_a_trades_file_is_left_out(dir: TempDir) {
        // Hour 8 is the last hour of the day of the trades file, hour 9 the first of the next
        const LAST_OF_DAY: i64 = 8;
        store_trades(dir.path(), &[]);
        store_checkpoint(dir.path(), LAST_OF_DAY, 10, &[order(1, 100.0, 1.0)]);
        store_diffs(
            dir.path(),
            LAST_OF_DAY,
            &[diff(LAST_OF_DAY, 20, 2, 99.0, NEW(1.0))],
        );
        store_diffs(
            dir.path(),
            LAST_OF_DAY + 1,
            &[diff(LAST_OF_DAY + 1, 30, 3, 98.0, NEW(1.0))],
        );
        let start_ms = HOUR_MS_15 + LAST_OF_DAY * HOUR_MS;
        let mut stream = HourStream::open(dir.path(), &instrument(), start_ms, true)
            .unwrap()
            .unwrap();

        let mut steps = Vec::new();
        while let Some(step) = stream.next_step().unwrap() {
            steps.push((step.phase, step.price));
        }

        assert_eq!(steps, [(Phase::Hour, 99.0)]);
    }

    #[rstest]
    fn test_hour_without_any_checkpoint_has_no_step(dir: TempDir) {
        store_trades(dir.path(), &[]);
        store_diffs(dir.path(), 0, &[diff(0, 20, 1, 100.0, NEW(1.0))]);

        let (steps, skipped) = steps(&dir, false);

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
        let next = HOUR_MS_15 + HOUR_MS;

        let stream = HourStream::open(dir.path(), &instrument(), next, true).unwrap();

        assert!(stream.is_none());
        assert!(!HourStream::has_source(dir.path(), &instrument(), next).unwrap());
        assert!(HourStream::has_source(dir.path(), &instrument(), HOUR_MS_15).unwrap());
    }
}
