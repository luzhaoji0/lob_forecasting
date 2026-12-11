//! Features: the columns of a features array, one row per grid point.

use std::collections::VecDeque;

use lob_forecasting_core::l4_book::{L4Book, Level, Side};

use crate::{
    config::Definition,
    npy::{Dtype, Row},
    stream::{EventType, Step},
};

/// One `f32` column computed at each grid point.
pub(crate) trait Feature {
    fn definition(&self) -> Definition;

    /// Takes in one recorded event. Called for every recorded event in replay order, starting
    /// in the hour before the one being built.
    fn observe(&mut self, step: &Step);

    /// Writes the value as of the last event observed, which left the book as
    /// `book`.
    fn write(&self, book: &L4Book, row: &mut Row<'_>);
}

/// Returns the features of a features array in column order.
pub(crate) fn features() -> Vec<Box<dyn Feature>> {
    vec![
        Box::new(Spread),
        Box::new(Imbalance::new(1)),
        Box::new(Imbalance::new(5)),
        Box::new(FlowImbalance::new(500)),
        Box::new(TradeImbalance::new(500)),
        Box::new(MidChange::new(500)),
        Box::new(RealizedVolatility::new(500)),
        Box::new(ElapsedMs::new(500)),
    ]
}

/// Returns the definition of the feature `name` with the parameter `param` set to `value`. The
/// last word of `param` is the unit of the value. The column is the name, the value and its
/// unit, as in `imbalance_5_levels`, with any other word of `param` but `window` before the
/// value, as in `realized_volatility_half_life_500_fills`.
fn definition(name: &'static str, param: &'static str, value: usize) -> Definition {
    let (count, unit) = param.rsplit_once('_').unwrap_or(("window", param));
    let unit = if value == 1 {
        unit.strip_suffix('s').unwrap_or(unit)
    } else {
        unit
    };
    let column = match count {
        "window" => format!("{name}_{value}_{unit}"),
        count => format!("{name}_{count}_{value}_{unit}"),
    };
    Definition::new(name, Dtype::F32)
        .param(param, value)
        .column_name(column)
}

fn write(value: Option<f64>, row: &mut Row<'_>) {
    row.f32(value.map_or(f32::NAN, |value| value as f32));
}

/// Sum of the last `window` values pushed.
struct Rolling {
    values: VecDeque<f64>,
    window: usize,
    nonzero: usize,
    sum: f64,
}

impl Rolling {
    fn new(window: usize) -> Self {
        Self {
            values: VecDeque::with_capacity(window),
            window,
            nonzero: 0,
            sum: 0.0,
        }
    }

    fn push(&mut self, value: f64) {
        if self.values.len() == self.window
            && let Some(oldest) = self.values.pop_front()
            && oldest != 0.0
        {
            self.nonzero -= 1;
            self.sum -= oldest;
        }
        if value != 0.0 {
            self.nonzero += 1;
            self.sum += value;
        }

        // Restarting from zero keeps rounding from outliving the values that caused it
        if self.nonzero == 0 {
            self.sum = 0.0;
        }
        self.values.push_back(value);
    }

    /// Returns the sum; `None` until `window` values have been pushed.
    fn sum(&self) -> Option<f64> {
        (self.values.len() == self.window).then_some(self.sum)
    }
}

/// The last value pushed and the value `distance` pushes before it.
struct Lag<T> {
    values: VecDeque<T>,
    distance: usize,
}

impl<T: Copy> Lag<T> {
    fn new(distance: usize) -> Self {
        Self {
            values: VecDeque::with_capacity(distance + 1),
            distance,
        }
    }

    fn push(&mut self, value: T) {
        if self.values.len() > self.distance {
            self.values.pop_front();
        }
        self.values.push_back(value);
    }

    /// Returns the earlier and the last value; `None` until `distance + 1` values have been
    /// pushed.
    fn ends(&self) -> Option<(T, T)> {
        let ends = self
            .values
            .front()
            .copied()
            .zip(self.values.back().copied());
        ends.filter(|_| self.values.len() > self.distance)
    }
}

/// Best ask price minus best bid price; NaN while a side has no open order.
struct Spread;

impl Feature for Spread {
    fn definition(&self) -> Definition {
        Definition::new("spread", Dtype::F32)
    }

    fn observe(&mut self, _step: &Step) {}

    fn write(&self, book: &L4Book, row: &mut Row<'_>) {
        let prices = book.best_price(Side::Ask).zip(book.best_price(Side::Bid));
        write(prices.map(|(ask, bid)| ask - bid), row);
    }
}

/// Size imbalance of the best `levels` price levels of each side that hold an open order:
/// (bid size - ask size) / (bid size + ask size); NaN while both sides are empty.
struct Imbalance {
    levels: usize,
}

impl Imbalance {
    const fn new(levels: usize) -> Self {
        Self { levels }
    }
}

impl Feature for Imbalance {
    fn definition(&self) -> Definition {
        definition("imbalance", "levels", self.levels)
    }

    fn observe(&mut self, _step: &Step) {}

    fn write(&self, book: &L4Book, row: &mut Row<'_>) {
        let size = |side| -> f64 {
            let levels = book.levels(side).take(self.levels);
            levels.map(|level| level.size).sum()
        };
        let (bid, ask) = (size(Side::Bid), size(Side::Ask));
        write((bid + ask > 0.0).then(|| (bid - ask) / (bid + ask)), row);
    }
}

/// Order flow imbalance over the last `window` recorded events: size gained at the best bid
/// minus size gained at the best ask. A best price that improves gains the size of its level,
/// one that retreats loses the size of the level it left; NaN before `window` events.
struct FlowImbalance {
    flow: Rolling,
}

impl FlowImbalance {
    fn new(window: usize) -> Self {
        Self {
            flow: Rolling::new(window),
        }
    }

    /// Returns the size the best level of one side gained over an event: the change in size
    /// while the price holds, the size of the new level when the price improves, and minus the
    /// size of the old level when it retreats.
    fn gained(before: Option<Level>, after: Option<Level>, improves: fn(f64, f64) -> bool) -> f64 {
        match (before, after) {
            (Some(before), Some(after)) if after.price == before.price => after.size - before.size,
            (Some(before), Some(after)) if improves(after.price, before.price) => after.size,
            (Some(before), _) => -before.size,
            (None, Some(after)) => after.size,
            (None, None) => 0.0,
        }
    }
}

impl Feature for FlowImbalance {
    fn definition(&self) -> Definition {
        definition("flow_imbalance", "window_events", self.flow.window)
    }

    fn observe(&mut self, step: &Step) {
        let bid = Self::gained(step.before.bid, step.after.bid, |after, before| {
            after > before
        });
        let ask = Self::gained(step.before.ask, step.after.ask, |after, before| {
            after < before
        });
        self.flow.push(bid - ask);
    }

    fn write(&self, _book: &L4Book, row: &mut Row<'_>) {
        write(self.flow.sum(), row);
    }
}

/// Imbalance of the size filled over the last `window` recorded events: (filled on asks -
/// filled on bids) / filled, so +1 when every fill was a buyer taking; 0 without a fill; NaN
/// before `window` events.
struct TradeImbalance {
    signed: Rolling,
    total: Rolling,
}

impl TradeImbalance {
    fn new(window: usize) -> Self {
        Self {
            signed: Rolling::new(window),
            total: Rolling::new(window),
        }
    }
}

impl Feature for TradeImbalance {
    fn definition(&self) -> Definition {
        definition("trade_imbalance", "window_events", self.total.window)
    }

    fn observe(&mut self, step: &Step) {
        let filled = if step.event_type == EventType::Fill {
            step.size
        } else {
            0.0
        };
        self.total.push(filled);
        self.signed.push(match step.side {
            Side::Ask => filled,
            Side::Bid => -filled,
        });
    }

    fn write(&self, _book: &L4Book, row: &mut Row<'_>) {
        let sums = self.signed.sum().zip(self.total.sum());
        let imbalance = |(signed, total): (f64, f64)| {
            if total > 0.0 { signed / total } else { 0.0 }
        };
        write(sums.map(imbalance), row);
    }
}

/// Mid price now minus mid price `window` recorded events earlier; NaN before `window` events
/// or while a side has no open order at either end.
struct MidChange {
    mids: Lag<f64>,
}

impl MidChange {
    fn new(window: usize) -> Self {
        Self {
            mids: Lag::new(window),
        }
    }
}

impl Feature for MidChange {
    fn definition(&self) -> Definition {
        definition("mid_change", "window_events", self.mids.distance)
    }

    fn observe(&mut self, step: &Step) {
        self.mids.push(step.after.mid().unwrap_or(f64::NAN));
    }

    fn write(&self, _book: &L4Book, row: &mut Row<'_>) {
        write(self.mids.ends().map(|(earlier, now)| now - earlier), row);
    }
}

/// Square root of the sum of the squared mid price changes of the recorded events, each weighted
/// by one half for every `half_life` fills recorded since; a change while a side has no open
/// order counts as 0.
struct RealizedVolatility {
    half_life: usize,
    /// Weight kept by the sum at each fill: one half to the power of `1 / half_life`
    decay: f64,
    sum: f64,
}

impl RealizedVolatility {
    fn new(half_life: usize) -> Self {
        Self {
            half_life,
            decay: 0.5_f64.powf(1.0 / half_life as f64),
            sum: 0.0,
        }
    }
}

impl Feature for RealizedVolatility {
    fn definition(&self) -> Definition {
        definition("realized_volatility", "half_life_fills", self.half_life)
    }

    fn observe(&mut self, step: &Step) {
        if step.event_type == EventType::Fill {
            self.sum *= self.decay;
        }
        let mids = step.before.mid().zip(step.after.mid());
        let change = mids.map_or(0.0, |(before, after)| after - before);
        self.sum += change * change;
    }

    fn write(&self, _book: &L4Book, row: &mut Row<'_>) {
        write(Some(self.sum.sqrt()), row);
    }
}

/// Milliseconds of block time the last `window` recorded events took: time of the last event
/// minus time of the event `window` before it; NaN before `window` events.
struct ElapsedMs {
    times: Lag<i64>,
}

impl ElapsedMs {
    fn new(window: usize) -> Self {
        Self {
            times: Lag::new(window),
        }
    }
}

impl Feature for ElapsedMs {
    fn definition(&self) -> Definition {
        definition("elapsed_ms", "window_events", self.times.distance)
    }

    fn observe(&mut self, step: &Step) {
        self.times.push(step.ts_ms);
    }

    fn write(&self, _book: &L4Book, row: &mut Row<'_>) {
        write(
            self.times
                .ends()
                .map(|(earlier, now)| (now - earlier) as f64),
            row,
        );
    }
}

#[cfg(test)]
mod tests {
    use lob_forecasting_core::l4_book::Order;
    use rstest::rstest;

    use super::*;
    use crate::{
        npy::Records,
        stream::{Phase, Quote, testing::quote},
    };

    /// The value `feature` writes for `book`.
    fn value(feature: &dyn Feature, book: &L4Book) -> f32 {
        let mut records = Records::new(&[feature.definition().column]).unwrap();
        records.push(|row| feature.write(book, row));
        let mut file = Vec::new();
        records.write_to(&mut file).unwrap();
        f32::from_le_bytes(file[file.len() - 4..].try_into().unwrap())
    }

    /// A feature's values after each of `steps`.
    fn values(feature: &mut dyn Feature, steps: &[Step]) -> Vec<f32> {
        let book = L4Book::new();
        let mut after_each = |step| {
            feature.observe(step);
            value(feature, &book)
        };
        steps.iter().map(&mut after_each).collect()
    }

    fn step(
        ts_ms: i64,
        event_type: EventType,
        side: Side,
        size: f64,
        before: Quote,
        after: Quote,
    ) -> Step {
        Step {
            phase: Phase::Hour,
            ts_ms,
            event_type,
            side,
            price: 100.0,
            size,
            before,
            after,
        }
    }

    /// A book with bids 3 @ 100, 1 @ 99, 4 @ 97 and asks 2 @ 101.5, 2 @ 102.
    fn book() -> L4Book {
        let mut book = L4Book::new();
        let orders = [
            (1, Side::Bid, 100.0, 1.0),
            (2, Side::Bid, 100.0, 2.0),
            (3, Side::Bid, 99.0, 1.0),
            (4, Side::Bid, 97.0, 4.0),
            (5, Side::Ask, 101.5, 2.0),
            (6, Side::Ask, 102.0, 2.0),
        ];
        for (oid, side, price, size) in orders {
            let order = Order {
                oid,
                side,
                price,
                size,
            };
            book.insert(order, None).unwrap();
        }
        book
    }

    fn nan_or_eq(values: &[f32], expected: &[f32]) -> bool {
        let same = |(a, b): (&f32, &f32)| a == b || (a.is_nan() && b.is_nan());
        values.len() == expected.len() && values.iter().zip(expected).all(same)
    }

    #[rstest]
    fn test_columns_are_named_after_their_parameters() {
        let features: [Box<dyn Feature>; 7] = [
            Box::new(Spread),
            Box::new(Imbalance::new(5)),
            Box::new(FlowImbalance::new(500)),
            Box::new(TradeImbalance::new(50)),
            Box::new(MidChange::new(20)),
            Box::new(RealizedVolatility::new(300)),
            Box::new(ElapsedMs::new(1)),
        ];

        let columns: Vec<(String, Dtype)> = features
            .iter()
            .map(|feature| feature.definition().column)
            .map(|column| (column.name, column.dtype))
            .collect();

        let names = [
            "spread",
            "imbalance_5_levels",
            "flow_imbalance_500_events",
            "trade_imbalance_50_events",
            "mid_change_20_events",
            "realized_volatility_half_life_300_fills",
            "elapsed_ms_1_event",
        ];
        let expected: Vec<_> = names.map(|name| (name.to_owned(), Dtype::F32)).into();
        assert_eq!(columns, expected);
    }

    #[rstest]
    fn test_rolling_sums_the_last_window_of_values() {
        let mut rolling = Rolling::new(3);

        let sums: Vec<_> = [1.0, 2.0, 4.0, 8.0, 0.0, 0.0]
            .into_iter()
            .map(|value| {
                rolling.push(value);
                rolling.sum()
            })
            .collect();

        assert_eq!(
            sums,
            [None, None, Some(7.0), Some(14.0), Some(12.0), Some(8.0)]
        );
    }

    #[rstest]
    fn test_rolling_sum_restarts_once_every_value_is_zero() {
        let mut rolling = Rolling::new(2);
        rolling.push(0.1);
        rolling.push(0.2);

        rolling.push(0.0);
        let rounded = rolling.sum();
        rolling.push(0.0);

        // 0.1 + 0.2 - 0.1 in f64
        assert_eq!(rounded, Some(0.200_000_000_000_000_04));
        assert_eq!(rolling.sum(), Some(0.0));
    }

    #[rstest]
    fn test_lag_pairs_the_last_value_with_the_one_a_distance_before() {
        let mut lag = Lag::new(2);

        let ends: Vec<_> = [10, 11, 13, 16, 20]
            .into_iter()
            .map(|value| {
                lag.push(value);
                lag.ends()
            })
            .collect();

        assert_eq!(
            ends,
            [None, None, Some((10, 13)), Some((11, 16)), Some((13, 20))]
        );
    }

    #[rstest]
    fn test_spread_and_imbalance_read_the_book() {
        let imbalance = Imbalance::new;
        let mut book = book();

        let full = [
            value(&Spread, &book),
            value(&imbalance(1), &book),
            value(&imbalance(2), &book),
            value(&imbalance(9), &book),
        ];
        for oid in [1, 2] {
            book.set_size(oid, 0.0).unwrap();
        }
        let filled = [value(&Spread, &book), value(&imbalance(1), &book)];
        for oid in [5, 6] {
            book.remove(oid).unwrap();
        }
        let one_sided = [value(&Spread, &book), value(&imbalance(1), &book)];

        // (3 - 2) / 5, (4 - 4) / 8, (8 - 4) / 12
        assert_eq!(full, [1.5, 0.2, 0.0, 4.0 / 12.0]);
        // The orders at 100 are no longer open: (1 - 2) / 3
        assert_eq!(filled, [2.5, -1.0 / 3.0]);
        assert!(one_sided[0].is_nan());
        assert_eq!(one_sided[1], 1.0);
        assert!(value(&imbalance(1), &L4Book::new()).is_nan());
    }

    #[rstest]
    #[case(Some((100.0, 4.0)), Some((100.0, 3.0)), -1.0, 1.0)]
    #[case(Some((100.0, 4.0)), Some((101.0, 2.0)), 2.0, 4.0)]
    #[case(Some((100.0, 3.0)), Some((99.0, 2.0)), -3.0, -2.0)]
    #[case(Some((100.0, 3.0)), None, -3.0, 3.0)]
    #[case(None, Some((100.0, 2.0)), 2.0, -2.0)]
    #[case(None, None, 0.0, 0.0)]
    fn test_flow_imbalance_of_one_event(
        #[case] before: Option<(f64, f64)>,
        #[case] after: Option<(f64, f64)>,
        #[case] as_bid: f32,
        #[case] as_ask: f32,
    ) {
        let level = |level: Option<(f64, f64)>| level.map(|(price, size)| Level { price, size });
        let still = Some(Level {
            price: 50.0,
            size: 1.0,
        });
        let quotes = |bid, ask| Quote { bid, ask };
        let bid_moves = step(
            0,
            EventType::Submit,
            Side::Bid,
            1.0,
            quotes(level(before), still),
            quotes(level(after), still),
        );
        let ask_moves = Step {
            before: quotes(still, level(before)),
            after: quotes(still, level(after)),
            ..bid_moves
        };

        let flows = [
            values(&mut FlowImbalance::new(1), &[bid_moves]),
            values(&mut FlowImbalance::new(1), &[ask_moves]),
        ];

        assert_eq!(flows, [[as_bid], [as_ask]]);
    }

    #[rstest]
    fn test_windowed_features_of_a_sequence_of_events() {
        let (wide, tight) = (
            quote((100.0, 4.0), (102.0, 5.0)),
            quote((100.0, 4.0), (101.0, 2.0)),
        );
        let hit = quote((100.0, 1.0), (101.0, 2.0));
        let lower = quote((99.0, 6.0), (101.0, 2.0));
        let steps = [
            // An ask inside the spread, then two fills of the best bid, the second in full
            step(1_000, EventType::Submit, Side::Ask, 2.0, wide, tight),
            step(1_070, EventType::Fill, Side::Bid, 3.0, tight, hit),
            step(1_070, EventType::Fill, Side::Bid, 1.0, hit, lower),
            // A buyer takes half of the best ask
            step(
                1_300,
                EventType::Fill,
                Side::Ask,
                1.0,
                lower,
                quote((99.0, 6.0), (101.0, 1.0)),
            ),
            step(1_310, EventType::Cancel, Side::Bid, 2.0, lower, lower),
            step(1_500, EventType::Submit, Side::Bid, 2.0, lower, lower),
        ];

        let mut features: [Box<dyn Feature>; 5] = [
            Box::new(FlowImbalance::new(3)),
            Box::new(TradeImbalance::new(3)),
            Box::new(MidChange::new(3)),
            Box::new(RealizedVolatility::new(1)),
            Box::new(ElapsedMs::new(3)),
        ];

        let nan = f32::NAN;
        let expected = [
            // Per event: -2, -3, -1, +1, 0, 0
            [nan, nan, -6.0, -3.0, 0.0, 1.0],
            // Filled on bids 3, 1 and on asks 1
            [nan, nan, -1.0, -0.6, 0.0, 1.0],
            // Mid after each event: 100.5, 100.5, 100, 100, 100, 100
            [nan, nan, nan, -0.5, -0.5, 0.0],
            // Squared changes 0.25, 0, 0.25, 0, 0, 0, halved at each of the three fills
            [0.25, 0.125, 0.3125, 0.15625, 0.15625, 0.15625].map(|sum: f64| sum.sqrt() as f32),
            [nan, nan, nan, 300.0, 240.0, 430.0],
        ];
        for (feature, expected) in features.iter_mut().zip(expected) {
            let name = feature.definition().column.name;
            let values = values(feature.as_mut(), &steps);
            assert!(nan_or_eq(&values, &expected), "{name}: {values:?}");
        }
    }

    #[rstest]
    fn test_trade_imbalance_without_a_fill_is_zero() {
        let quote = quote((100.0, 1.0), (101.0, 1.0));
        let steps = [
            step(0, EventType::Submit, Side::Bid, 2.0, quote, quote),
            step(1, EventType::Cancel, Side::Ask, 5.0, quote, quote),
        ];

        let imbalance = values(&mut TradeImbalance::new(2), &steps);

        assert_eq!(imbalance[1], 0.0);
    }

    #[rstest]
    fn test_mid_change_is_undefined_while_a_side_is_empty() {
        let full = quote((100.0, 1.0), (101.0, 1.0));
        let no_bid = Quote { bid: None, ..full };
        let steps = [
            step(0, EventType::Cancel, Side::Bid, 1.0, full, no_bid),
            step(1, EventType::Submit, Side::Bid, 1.0, no_bid, full),
            step(2, EventType::Submit, Side::Bid, 1.0, full, full),
        ];

        let change = values(&mut MidChange::new(1), &steps);
        let volatility = values(&mut RealizedVolatility::new(2), &steps);

        assert!(nan_or_eq(&change, &[f32::NAN, f32::NAN, 0.0]));
        assert_eq!(volatility, [0.0, 0.0, 0.0]);
    }
}
