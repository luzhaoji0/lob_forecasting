//! Event fields: the columns of an events array, one value per recorded event.

use lob_forecasting_core::l4_book::Side;

use crate::{
    config::Definition,
    npy::{Dtype, Row},
    stream::{EventType, Step},
};

/// One column computed from each recorded event.
pub(crate) trait Field {
    fn definition(&self) -> Definition;

    /// Writes the value of `step`. Called once for every recorded event in replay
    /// order, starting in the hour before the one being built.
    fn write(&mut self, step: &Step, row: &mut Row<'_>);
}

/// Returns the fields of an events array in column order, for an instrument whose smallest
/// price increment is `tick`.
pub(crate) fn fields(tick: f64) -> Vec<Box<dyn Field>> {
    vec![
        Box::new(EventTypeCode),
        Box::new(SideSign),
        Box::new(LogDepth { tick }),
        Box::new(LogSize),
        Box::new(LogGap { previous_ms: None }),
        Box::new(MidChange),
        Box::new(AtBest),
    ]
}

/// What the event did to its order: `submit` when the order joined the book, `cancel` when
/// size left the book without a trade, canceled by the owner or lowered or canceled by the
/// venue, and `fill` when a trade took the size from the order.
struct EventTypeCode;

impl Field for EventTypeCode {
    fn definition(&self) -> Definition {
        let values =
            EventType::ALL.map(|event_type| (event_type.name(), i64::from(event_type.code())));
        Definition::new("event_type", Dtype::U8)
            .categorical()
            .values(values)
    }

    fn write(&mut self, step: &Step, row: &mut Row<'_>) {
        row.u8(step.event_type.code());
    }
}

/// Side the order rests on.
struct SideSign;

impl SideSign {
    /// Returns the code of `side` in an events array: its sign in a signed size.
    const fn code(side: Side) -> i8 {
        match side {
            Side::Bid => 1,
            Side::Ask => -1,
        }
    }
}

impl Field for SideSign {
    fn definition(&self) -> Definition {
        let values = [("bid", Side::Bid), ("ask", Side::Ask)];
        Definition::new("side", Dtype::I8)
            .categorical()
            .values(values.map(|(name, side)| (name, i64::from(Self::code(side)))))
    }

    fn write(&mut self, step: &Step, row: &mut Row<'_>) {
        row.i8(Self::code(step.side));
    }
}

/// Natural log of one plus the ticks from the best price of the order's side before the event
/// to the order's price; 0 at the best price or better, or when the side had no open order.
struct LogDepth {
    tick: f64,
}

impl Field for LogDepth {
    fn definition(&self) -> Definition {
        Definition::new("log_depth", Dtype::F32)
    }

    fn write(&mut self, step: &Step, row: &mut Row<'_>) {
        let depth = step.depth().unwrap_or(0.0).max(0.0);
        row.f32((depth / self.tick).ln_1p() as f32);
    }
}

/// Natural log of one plus the size submitted, canceled or filled, in units of the instrument.
struct LogSize;

impl Field for LogSize {
    fn definition(&self) -> Definition {
        Definition::new("log_size", Dtype::F32)
    }

    fn write(&mut self, step: &Step, row: &mut Row<'_>) {
        row.f32(step.size.ln_1p() as f32);
    }
}

/// Natural log of one plus the milliseconds of block time since the recorded event before; 0
/// within a block, NaN without an event before.
struct LogGap {
    previous_ms: Option<i64>,
}

impl Field for LogGap {
    fn definition(&self) -> Definition {
        Definition::new("log_gap_ms", Dtype::F32)
    }

    fn write(&mut self, step: &Step, row: &mut Row<'_>) {
        let gap = self.previous_ms.map(|previous| step.ts_ms - previous);
        self.previous_ms = Some(step.ts_ms);
        row.f32(gap.map_or(f32::NAN, |gap| (gap as f64).ln_1p() as f32));
    }
}

/// Mid price after the event minus mid price before it; NaN while a side has no open order.
struct MidChange;

impl Field for MidChange {
    fn definition(&self) -> Definition {
        Definition::new("mid_change", Dtype::F32)
    }

    fn write(&mut self, step: &Step, row: &mut Row<'_>) {
        let change = step.before.mid().zip(step.after.mid());
        row.f32(change.map_or(f32::NAN, |(before, after)| (after - before) as f32));
    }
}

/// 1 when the order's price is the best price its side had before the event, or better, or
/// its side had no open order; else 0.
struct AtBest;

impl Field for AtBest {
    fn definition(&self) -> Definition {
        Definition::new("at_best", Dtype::U8).categorical()
    }

    fn write(&mut self, step: &Step, row: &mut Row<'_>) {
        row.u8(u8::from(step.depth().is_none_or(|depth| depth <= 0.0)));
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;
    use crate::{
        config::{Category, Config, testing::grid},
        npy::{Column, Records},
        stream::{self, Phase, Quote},
    };

    const SUBMIT: u8 = EventType::Submit.code();
    const CANCEL: u8 = EventType::Cancel.code();
    const FILL: u8 = EventType::Fill.code();
    const BID: i8 = SideSign::code(Side::Bid);
    const ASK: i8 = SideSign::code(Side::Ask);

    fn columns(fields: &[Box<dyn Field>]) -> Vec<Column> {
        let definitions = fields.iter().map(|field| field.definition());
        definitions.map(|definition| definition.column).collect()
    }

    /// A quote with one unit of size at each best price.
    const fn quote(bid: f64, ask: f64) -> Quote {
        stream::testing::quote((bid, 1.0), (ask, 1.0))
    }

    /// The bytes of the rows the fields write for `steps`, with a tick of 0.5.
    fn rows(steps: &[Step]) -> Vec<u8> {
        let mut fields = fields(0.5);
        let mut records = Records::new(&columns(&fields)).unwrap();
        for step in steps {
            records.push(|row| fields.iter_mut().for_each(|field| field.write(step, row)));
        }
        let mut file = Vec::new();
        records.write_to(&mut file).unwrap();
        file.split_off(file.len() - steps.len() * 19)
    }

    fn row(values: (u8, i8, f32, f32, f32, f32, u8)) -> Vec<u8> {
        let mut bytes = vec![values.0];
        bytes.extend_from_slice(&values.1.to_le_bytes());
        for value in [values.2, values.3, values.4, values.5] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes.push(values.6);
        bytes
    }

    #[rstest]
    fn test_fields_write_one_named_column_each() {
        let columns: Vec<(String, Dtype)> = columns(&fields(1.0))
            .into_iter()
            .map(|column| (column.name, column.dtype))
            .collect();

        let expected = [
            ("event_type", Dtype::U8),
            ("side", Dtype::I8),
            ("log_depth", Dtype::F32),
            ("log_size", Dtype::F32),
            ("log_gap_ms", Dtype::F32),
            ("mid_change", Dtype::F32),
            ("at_best", Dtype::U8),
        ]
        .map(|(name, dtype)| (name.to_owned(), dtype));
        assert_eq!(columns, expected);
    }

    #[rstest]
    fn test_coded_fields_name_their_codes() {
        let text = |name| {
            let fields = fields(1.0);
            let coded = fields.iter().map(|field| field.definition());
            let field: Vec<_> = coded.filter(|field| field.column.name == name).collect();
            Config::new(Category::Events, "source", 1.0, grid(20, 5), &field)
                .text()
                .to_owned()
        };

        assert!(
            text("event_type").contains(r#""values": { "submit": 0, "cancel": 1, "fill": 2 }"#)
        );
        assert!(text("side").contains(r#""values": { "bid": 1, "ask": -1 }"#));
        assert!(!text("log_depth").contains("values"));
    }

    #[rstest]
    fn test_fields_of_a_sequence_of_events() {
        let step = |ts_ms, event_type, side, price, size, before, after| Step {
            phase: Phase::Hour,
            ts_ms,
            event_type,
            side,
            price,
            size,
            before,
            after,
        };
        let (wide, tight) = (quote(100.0, 102.0), quote(100.0, 101.0));
        let no_bid = Quote { bid: None, ..tight };
        let steps = [
            // An ask inside the spread
            step(
                1_000,
                EventType::Submit,
                Side::Ask,
                101.0,
                0.25,
                wide,
                tight,
            ),
            // A fill of the whole best bid, in the same block
            step(1_000, EventType::Fill, Side::Bid, 100.0, 1.5, tight, no_bid),
            // A bid three ticks behind the best, 70 ms later
            step(1_070, EventType::Submit, Side::Bid, 98.5, 2.0, tight, tight),
            step(
                1_075,
                EventType::Cancel,
                Side::Ask,
                101.0,
                0.25,
                tight,
                wide,
            ),
        ];

        let written = rows(&steps);

        let log = |value: f64| value.ln_1p() as f32;
        let expected = [
            (SUBMIT, ASK, 0.0, log(0.25), f32::NAN, -0.5, 1),
            (FILL, BID, 0.0, log(1.5), 0.0, f32::NAN, 1),
            (SUBMIT, BID, log(3.0), log(2.0), log(70.0), 0.0, 0),
            (CANCEL, ASK, 0.0, log(0.25), log(5.0), 0.5, 1),
        ];
        assert_eq!(written, expected.map(row).concat());
    }
}
