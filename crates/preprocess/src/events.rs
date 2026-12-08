//! Event fields: the columns of an events array, one value per recorded event.

use lob_forecasting_core::l4_book::Side;

use crate::{
    config::Definition,
    npy::{Dtype, Row},
    stream::{Kind, Step},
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
        Box::new(RowNumber),
        Box::new(KindCode),
        Box::new(SideSign),
        Box::new(Depth { tick }),
        Box::new(Size),
        Box::new(Gap { previous_ms: None }),
        Box::new(MidChange),
        Box::new(AtBest),
    ]
}

/// Row of the event in the L4 diff file of its hour, from 0.
struct RowNumber;

impl Field for RowNumber {
    fn definition(&self) -> Definition {
        Definition::new("row", Dtype::U32)
    }

    fn write(&mut self, step: &Step, row: &mut Row<'_>) {
        row.u32(step.row);
    }
}

/// What the event did to its order: submitted it, canceled it, filled it in part or in full,
/// or removed it after its last fill.
struct KindCode;

impl KindCode {
    /// Returns the code of `kind` in an events array.
    const fn code(kind: Kind) -> u8 {
        match kind {
            Kind::Submit => 0,
            Kind::Cancel => 1,
            Kind::Execute => 2,
            Kind::Clear => 3,
        }
    }
}

impl Field for KindCode {
    fn definition(&self) -> Definition {
        let values = [
            ("submit", Kind::Submit),
            ("cancel", Kind::Cancel),
            ("execute", Kind::Execute),
            ("clear", Kind::Clear),
        ];
        Definition::new("kind", Dtype::U8)
            .values(values.map(|(name, kind)| (name, i64::from(Self::code(kind)))))
    }

    fn write(&mut self, step: &Step, row: &mut Row<'_>) {
        row.u8(Self::code(step.kind));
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
            .values(values.map(|(name, side)| (name, i64::from(Self::code(side)))))
    }

    fn write(&mut self, step: &Step, row: &mut Row<'_>) {
        row.i8(Self::code(step.side));
    }
}

/// Ticks from the best price of the order's side before the event to the order's price; 0 at
/// the best price or better.
struct Depth {
    tick: f64,
}

impl Field for Depth {
    fn definition(&self) -> Definition {
        Definition::new("depth", Dtype::F32)
    }

    fn write(&mut self, step: &Step, row: &mut Row<'_>) {
        let depth = step.depth().unwrap_or(0.0).max(0.0);
        row.f32((depth / self.tick) as f32);
    }
}

/// Size submitted, canceled or filled, in units of the instrument; 0 for an order removed
/// after its last fill.
struct Size;

impl Field for Size {
    fn definition(&self) -> Definition {
        Definition::new("size", Dtype::F32)
    }

    fn write(&mut self, step: &Step, row: &mut Row<'_>) {
        row.f32(step.size as f32);
    }
}

/// Milliseconds of block time since the recorded event before; 0 within a block, NaN without
/// an event before.
struct Gap {
    previous_ms: Option<i64>,
}

impl Field for Gap {
    fn definition(&self) -> Definition {
        Definition::new("gap_ms", Dtype::F32)
    }

    fn write(&mut self, step: &Step, row: &mut Row<'_>) {
        let gap = self.previous_ms.map(|previous| step.ts_ms - previous);
        self.previous_ms = Some(step.ts_ms);
        row.f32(gap.map_or(f32::NAN, |gap| gap as f32));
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

/// 1 when the order's price is the best price its side had before the event, or better; else
/// 0.
struct AtBest;

impl Field for AtBest {
    fn definition(&self) -> Definition {
        Definition::new("at_best", Dtype::U8)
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
        file.split_off(file.len() - steps.len() * 23)
    }

    fn row(values: (u32, u8, i8, f32, f32, f32, f32, u8)) -> Vec<u8> {
        let mut bytes = values.0.to_le_bytes().to_vec();
        bytes.push(values.1);
        bytes.extend_from_slice(&values.2.to_le_bytes());
        for value in [values.3, values.4, values.5, values.6] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes.push(values.7);
        bytes
    }

    #[rstest]
    fn test_fields_write_one_named_column_each() {
        let columns: Vec<(String, Dtype)> = columns(&fields(1.0))
            .into_iter()
            .map(|column| (column.name, column.dtype))
            .collect();

        let expected = [
            ("row", Dtype::U32),
            ("kind", Dtype::U8),
            ("side", Dtype::I8),
            ("depth", Dtype::F32),
            ("size", Dtype::F32),
            ("gap_ms", Dtype::F32),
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

        let kinds = r#""values": { "submit": 0, "cancel": 1, "execute": 2, "clear": 3 }"#;
        assert!(text("kind").contains(kinds));
        assert!(text("side").contains(r#""values": { "bid": 1, "ask": -1 }"#));
        assert!(!text("depth").contains("values"));
    }

    #[rstest]
    fn test_fields_of_a_sequence_of_events() {
        let step = |row, ts_ms, kind, side, price, size, before, after| Step {
            phase: Phase::Hour,
            row,
            ts_ms,
            kind,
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
            step(7, 1_000, Kind::Submit, Side::Ask, 101.0, 0.25, wide, tight),
            // A fill of the whole best bid, in the same block
            step(
                8,
                1_000,
                Kind::Execute,
                Side::Bid,
                100.0,
                1.5,
                tight,
                no_bid,
            ),
            step(9, 1_000, Kind::Clear, Side::Bid, 100.0, 0.0, no_bid, no_bid),
            // A bid three ticks behind the best, 70 ms later
            step(12, 1_070, Kind::Submit, Side::Bid, 98.5, 2.0, tight, tight),
            step(13, 1_075, Kind::Cancel, Side::Ask, 101.0, 0.25, tight, wide),
        ];

        let written = rows(&steps);

        let expected = [
            (7, 0, -1, 0.0, 0.25, f32::NAN, -0.5, 1),
            (8, 2, 1, 0.0, 1.5, 0.0, f32::NAN, 1),
            (9, 3, 1, 0.0, 0.0, 0.0, f32::NAN, 1),
            (12, 0, 1, 3.0, 2.0, 70.0, 0.0, 0),
            (13, 1, -1, 0.0, 0.25, 5.0, 0.5, 1),
        ];
        assert_eq!(written, expected.map(row).concat());
    }
}
