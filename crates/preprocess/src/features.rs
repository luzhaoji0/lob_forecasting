//! Features: the columns of a features array, one row per grid point.

use std::{collections::VecDeque, num::NonZeroUsize};

use lob_forecasting_core::l4_book::{L4Book, Level, Side};
use serde::Deserialize;

use crate::{
    error::Error,
    npy::{Column, Dtype, Row},
    spec::{Definition, NoParams},
    stream::{Kind, Step},
};

/// One or more `f32` columns computed at each grid point.
pub(crate) trait Feature {
    fn columns(&self) -> Vec<Column>;

    /// Takes in one recorded event. Called for every recorded event in replay order, starting
    /// in the hour before the one being built.
    fn observe(&mut self, step: &Step);

    /// Writes one value per column as of the last event observed, which left the book as
    /// `book`.
    fn write(&self, book: &L4Book, row: &mut Row<'_>);
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Levels {
    levels: NonZeroUsize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Window {
    window: NonZeroUsize,
}

/// Returns the feature `definition` names.
pub(crate) fn feature(definition: &Definition) -> Result<Box<dyn Feature>, Error> {
    let kind = "feature";
    let window = || -> Result<usize, Error> {
        let Window { window } = definition.params_as(kind)?;
        Ok(window.get())
    };
    Ok(match definition.name.as_str() {
        "spread" => {
            let NoParams {} = definition.params_as(kind)?;
            Box::new(Spread)
        }
        "imbalance" => {
            let Levels { levels } = definition.params_as(kind)?;
            Box::new(Imbalance {
                levels: levels.get(),
            })
        }
        "flow_imbalance" => Box::new(FlowImbalance {
            flow: Rolling::new(window()?),
        }),
        "trade_imbalance" => Box::new(TradeImbalance {
            signed: Rolling::new(window()?),
            total: Rolling::new(window()?),
        }),
        "mid_change" => Box::new(MidChange {
            mids: Lag::new(window()?),
        }),
        "volatility" => Box::new(Volatility {
            moves: Rolling::new(window()?),
        }),
        "elapsed_ms" => Box::new(ElapsedMs {
            times: Lag::new(window()?),
        }),
        name => return Err(Error::InvalidSpec(format!("unknown feature {name}"))),
    })
}

fn column(name: String, description: String) -> Vec<Column> {
    vec![Column {
        name,
        dtype: Dtype::F32,
        description,
    }]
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

struct Spread;

impl Feature for Spread {
    fn columns(&self) -> Vec<Column> {
        let description = "Best ask price minus best bid price; NaN while a side has no open \
                           order";
        column("spread".to_owned(), description.to_owned())
    }

    fn observe(&mut self, _step: &Step) {}

    fn write(&self, book: &L4Book, row: &mut Row<'_>) {
        let prices = book.best_price(Side::Ask).zip(book.best_price(Side::Bid));
        write(prices.map(|(ask, bid)| ask - bid), row);
    }
}

struct Imbalance {
    levels: usize,
}

impl Feature for Imbalance {
    fn columns(&self) -> Vec<Column> {
        let levels = self.levels;
        let description = format!(
            "Size imbalance of the best {levels} price levels of each side that hold an open \
             order: (bid size - ask size) / (bid size + ask size); NaN while both sides are \
             empty"
        );
        column(format!("imbalance_{levels}"), description)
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

struct FlowImbalance {
    flow: Rolling,
}

impl FlowImbalance {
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
    fn columns(&self) -> Vec<Column> {
        let window = self.flow.window;
        let description = format!(
            "Order flow imbalance over the last {window} recorded events: size gained at the \
             best bid minus size gained at the best ask. A best price that improves gains the \
             size of its level, one that retreats loses the size of the level it left; NaN \
             before {window} events"
        );
        column(format!("flow_imbalance_{window}"), description)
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

struct TradeImbalance {
    signed: Rolling,
    total: Rolling,
}

impl Feature for TradeImbalance {
    fn columns(&self) -> Vec<Column> {
        let window = self.total.window;
        let description = format!(
            "Imbalance of the size filled over the last {window} recorded events: (filled on \
             asks - filled on bids) / filled, so +1 when every fill was a buyer taking; 0 \
             without a fill; NaN before {window} events"
        );
        column(format!("trade_imbalance_{window}"), description)
    }

    fn observe(&mut self, step: &Step) {
        let filled = if step.kind == Kind::Execute {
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

struct MidChange {
    mids: Lag<f64>,
}

impl Feature for MidChange {
    fn columns(&self) -> Vec<Column> {
        let window = self.mids.distance;
        let description = format!(
            "Mid price now minus mid price {window} recorded events earlier; NaN before \
             {window} events or while a side has no open order at either end"
        );
        column(format!("mid_change_{window}"), description)
    }

    fn observe(&mut self, step: &Step) {
        self.mids.push(step.after.mid().unwrap_or(f64::NAN));
    }

    fn write(&self, _book: &L4Book, row: &mut Row<'_>) {
        write(self.mids.ends().map(|(earlier, now)| now - earlier), row);
    }
}

struct Volatility {
    moves: Rolling,
}

impl Feature for Volatility {
    fn columns(&self) -> Vec<Column> {
        let window = self.moves.window;
        let description = format!(
            "Sum of the absolute mid price changes of the last {window} recorded events; NaN \
             before {window} events"
        );
        column(format!("volatility_{window}"), description)
    }

    fn observe(&mut self, step: &Step) {
        let mids = step.before.mid().zip(step.after.mid());
        self.moves
            .push(mids.map_or(0.0, |(before, after)| (after - before).abs()));
    }

    fn write(&self, _book: &L4Book, row: &mut Row<'_>) {
        write(self.moves.sum(), row);
    }
}

struct ElapsedMs {
    times: Lag<i64>,
}

impl Feature for ElapsedMs {
    fn columns(&self) -> Vec<Column> {
        let window = self.times.distance;
        let description = format!(
            "Milliseconds of block time the last {window} recorded events took: time of the \
             last event minus time of the event {window} before it; NaN before {window} events"
        );
        column(format!("elapsed_ms_{window}"), description)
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
    use serde_json::{Value, json};

    use super::*;
    use crate::{
        npy::Records,
        stream::{Phase, Quote, testing::quote},
    };

    fn build(definition: Value) -> Result<Box<dyn Feature>, Error> {
        feature(&serde_json::from_value(definition).unwrap())
    }

    fn windowed(name: &str, window: usize) -> Box<dyn Feature> {
        build(json!({ "name": name, "params": { "window": window } })).unwrap()
    }

    /// The value `feature` writes for `book`.
    fn value(feature: &dyn Feature, book: &L4Book) -> f32 {
        let mut records = Records::new(&feature.columns()).unwrap();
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

    fn step(ts_ms: i64, kind: Kind, side: Side, size: f64, before: Quote, after: Quote) -> Step {
        Step {
            phase: Phase::Hour,
            row: 0,
            ts_ms,
            kind,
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
    fn test_features_are_named_after_their_parameters() {
        let definitions = [
            json!("spread"),
            json!({ "name": "imbalance", "params": { "levels": 5 } }),
            json!({ "name": "flow_imbalance", "params": { "window": 500 } }),
            json!({ "name": "trade_imbalance", "params": { "window": 50 } }),
            json!({ "name": "mid_change", "params": { "window": 20 } }),
            json!({ "name": "volatility", "params": { "window": 7 } }),
            json!({ "name": "elapsed_ms", "params": { "window": 1 } }),
        ];

        let columns: Vec<(String, Dtype)> = definitions
            .into_iter()
            .flat_map(|definition| build(definition).unwrap().columns())
            .map(|column| (column.name, column.dtype))
            .collect();

        let names = [
            "spread",
            "imbalance_5",
            "flow_imbalance_500",
            "trade_imbalance_50",
            "mid_change_20",
            "volatility_7",
            "elapsed_ms_1",
        ];
        let expected: Vec<_> = names.map(|name| (name.to_owned(), Dtype::F32)).into();
        assert_eq!(columns, expected);
    }

    #[rstest]
    #[case(json!("microprice"), "unknown feature microprice")]
    #[case(json!("imbalance"), "feature imbalance: missing field `levels`")]
    #[case(
        json!({ "name": "spread", "params": { "levels": 1 } }),
        "feature spread: unknown field `levels`, there are no fields"
    )]
    #[case(
        json!({ "name": "volatility", "params": { "window": 5, "decay": 0.5 } }),
        "feature volatility: unknown field `decay`, expected `window`"
    )]
    #[case(
        json!({ "name": "volatility", "params": { "window": 0 } }),
        "feature volatility: invalid value: integer `0`, expected a nonzero usize"
    )]
    fn test_unknown_feature_or_parameter_is_refused(
        #[case] definition: Value,
        #[case] reason: &str,
    ) {
        let error = build(definition).err().unwrap();

        assert_eq!(error.to_string(), format!("invalid spec: {reason}"));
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
        let imbalance =
            |levels| build(json!({ "name": "imbalance", "params": { "levels": levels } })).unwrap();
        let mut book = book();

        let full = [
            value(&Spread, &book),
            value(imbalance(1).as_ref(), &book),
            value(imbalance(2).as_ref(), &book),
            value(imbalance(9).as_ref(), &book),
        ];
        for oid in [1, 2] {
            book.set_size(oid, 0.0).unwrap();
        }
        let filled = [value(&Spread, &book), value(imbalance(1).as_ref(), &book)];
        for oid in [5, 6] {
            book.remove(oid).unwrap();
        }
        let one_sided = [value(&Spread, &book), value(imbalance(1).as_ref(), &book)];

        // (3 - 2) / 5, (4 - 4) / 8, (8 - 4) / 12
        assert_eq!(full, [1.5, 0.2, 0.0, 4.0 / 12.0]);
        // The orders at 100 are no longer open: (1 - 2) / 3
        assert_eq!(filled, [2.5, -1.0 / 3.0]);
        assert!(one_sided[0].is_nan());
        assert_eq!(one_sided[1], 1.0);
        assert!(value(imbalance(1).as_ref(), &L4Book::new()).is_nan());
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
            Kind::Submit,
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
            values(windowed("flow_imbalance", 1).as_mut(), &[bid_moves]),
            values(windowed("flow_imbalance", 1).as_mut(), &[ask_moves]),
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
            step(1_000, Kind::Submit, Side::Ask, 2.0, wide, tight),
            step(1_070, Kind::Execute, Side::Bid, 3.0, tight, hit),
            step(1_070, Kind::Execute, Side::Bid, 1.0, hit, lower),
            step(1_070, Kind::Clear, Side::Bid, 0.0, lower, lower),
            // A buyer takes half of the best ask
            step(
                1_300,
                Kind::Execute,
                Side::Ask,
                1.0,
                lower,
                quote((99.0, 6.0), (101.0, 1.0)),
            ),
            step(1_310, Kind::Cancel, Side::Bid, 2.0, lower, lower),
            step(1_500, Kind::Submit, Side::Bid, 2.0, lower, lower),
        ];

        let by_name = |name| values(windowed(name, 3).as_mut(), &steps);

        let nan = f32::NAN;
        let expected = [
            // Per event: -2, -3, -1, 0, +1, 0, 0
            ("flow_imbalance", [nan, nan, -6.0, -4.0, 0.0, 1.0, 1.0]),
            // Filled on bids 3, 1 and on asks 1
            ("trade_imbalance", [nan, nan, -1.0, -1.0, 0.0, 1.0, 1.0]),
            // Mid after each event: 100.5, 100.5, 100, 100, 100, 100, 100
            ("mid_change", [nan, nan, nan, -0.5, -0.5, 0.0, 0.0]),
            ("volatility", [nan, nan, 1.0, 0.5, 0.5, 0.0, 0.0]),
            ("elapsed_ms", [nan, nan, nan, 70.0, 230.0, 240.0, 430.0]),
        ];
        for (name, expected) in expected {
            let values = by_name(name);
            assert!(nan_or_eq(&values, &expected), "{name}: {values:?}");
        }
    }

    #[rstest]
    fn test_trade_imbalance_without_a_fill_is_zero() {
        let quote = quote((100.0, 1.0), (101.0, 1.0));
        let steps = [
            step(0, Kind::Submit, Side::Bid, 2.0, quote, quote),
            step(1, Kind::Cancel, Side::Ask, 5.0, quote, quote),
        ];

        let imbalance = values(windowed("trade_imbalance", 2).as_mut(), &steps);

        assert_eq!(imbalance[1], 0.0);
    }

    #[rstest]
    fn test_mid_change_is_undefined_while_a_side_is_empty() {
        let full = quote((100.0, 1.0), (101.0, 1.0));
        let no_bid = Quote { bid: None, ..full };
        let steps = [
            step(0, Kind::Cancel, Side::Bid, 1.0, full, no_bid),
            step(1, Kind::Submit, Side::Bid, 1.0, no_bid, full),
            step(2, Kind::Submit, Side::Bid, 1.0, full, full),
        ];

        let change = values(windowed("mid_change", 1).as_mut(), &steps);
        let volatility = values(windowed("volatility", 2).as_mut(), &steps);

        assert!(nan_or_eq(&change, &[f32::NAN, f32::NAN, 0.0]));
        assert!(nan_or_eq(&volatility, &[f32::NAN, 0.0, 0.0]));
    }
}
