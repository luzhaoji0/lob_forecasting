//! Event fields: the columns of an events array, one value per recorded event.

use lob_forecasting_core::l4_book::Side;

use crate::{
    error::Error,
    npy::{Column, Dtype, Row},
    spec::Definition,
    stream::{Kind, Step},
};

/// One or more columns computed from each recorded event.
pub(crate) trait Field {
    fn columns(&self) -> Vec<Column>;

    /// Writes one value per column for `step`. Called once for every recorded event in replay
    /// order, starting in the hour before the one being built.
    fn write(&mut self, step: &Step, row: &mut Row<'_>);
}

/// Returns the field `definition` names.
pub(crate) fn field(definition: &Definition, tick: f64) -> Result<Box<dyn Field>, Error> {
    let name = definition.name.as_str();
    if let Some(param) = definition.params.keys().next() {
        let reason = format!("event field {name} takes no parameter {param}");
        return Err(Error::InvalidSpec(reason));
    }
    Ok(match name {
        "row" => Box::new(RowNumber),
        "kind" => Box::new(KindCode),
        "side" => Box::new(SideSign),
        "depth" => Box::new(Depth { tick }),
        "size" => Box::new(Size),
        "gap_ms" => Box::new(Gap { previous_ms: None }),
        "mid_change" => Box::new(MidChange),
        "at_best" => Box::new(AtBest),
        _ => return Err(Error::InvalidSpec(format!("unknown event field {name}"))),
    })
}

struct RowNumber;

impl Field for RowNumber {
    fn columns(&self) -> Vec<Column> {
        let description = "Row of the event in the L4 diff file of its hour, from 0";
        vec![Column::new("row", Dtype::U32, description)]
    }

    fn write(&mut self, step: &Step, row: &mut Row<'_>) {
        row.u32(step.row);
    }
}

struct KindCode;

impl Field for KindCode {
    fn columns(&self) -> Vec<Column> {
        let description = "0 order submitted, 1 order canceled, 2 order filled in part or in \
                           full, 3 order removed after its last fill";
        vec![Column::new("kind", Dtype::U8, description)]
    }

    fn write(&mut self, step: &Step, row: &mut Row<'_>) {
        row.u8(match step.kind {
            Kind::Submit => 0,
            Kind::Cancel => 1,
            Kind::Execute => 2,
            Kind::Clear => 3,
        });
    }
}

struct SideSign;

impl Field for SideSign {
    fn columns(&self) -> Vec<Column> {
        let description = "Side the order rests on: +1 bid, -1 ask";
        vec![Column::new("side", Dtype::I8, description)]
    }

    fn write(&mut self, step: &Step, row: &mut Row<'_>) {
        row.i8(match step.side {
            Side::Bid => 1,
            Side::Ask => -1,
        });
    }
}

struct Depth {
    tick: f64,
}

impl Field for Depth {
    fn columns(&self) -> Vec<Column> {
        let description = "Ticks from the best price of the order's side before the event to \
                           the order's price; 0 at the best price or better";
        vec![Column::new("depth", Dtype::F32, description)]
    }

    fn write(&mut self, step: &Step, row: &mut Row<'_>) {
        let depth = step.depth().unwrap_or(0.0).max(0.0);
        row.f32((depth / self.tick) as f32);
    }
}

struct Size;

impl Field for Size {
    fn columns(&self) -> Vec<Column> {
        let description = "Size submitted, canceled or filled, in units of the instrument; 0 \
                           for kind 3";
        vec![Column::new("size", Dtype::F32, description)]
    }

    fn write(&mut self, step: &Step, row: &mut Row<'_>) {
        row.f32(step.size as f32);
    }
}

struct Gap {
    previous_ms: Option<i64>,
}

impl Field for Gap {
    fn columns(&self) -> Vec<Column> {
        let description = "Milliseconds of block time since the recorded event before; 0 \
                           within a block, NaN without an event before";
        vec![Column::new("gap_ms", Dtype::F32, description)]
    }

    fn write(&mut self, step: &Step, row: &mut Row<'_>) {
        let gap = self.previous_ms.map(|previous| step.ts_ms - previous);
        self.previous_ms = Some(step.ts_ms);
        row.f32(gap.map_or(f32::NAN, |gap| gap as f32));
    }
}

struct MidChange;

impl Field for MidChange {
    fn columns(&self) -> Vec<Column> {
        let description = "Mid price after the event minus mid price before it; NaN while a \
                           side has no open order";
        vec![Column::new("mid_change", Dtype::F32, description)]
    }

    fn write(&mut self, step: &Step, row: &mut Row<'_>) {
        let change = step.before.mid().zip(step.after.mid());
        row.f32(change.map_or(f32::NAN, |(before, after)| (after - before) as f32));
    }
}

struct AtBest;

impl Field for AtBest {
    fn columns(&self) -> Vec<Column> {
        let description = "1 when the order's price is the best price its side had before the \
                           event, or better; else 0";
        vec![Column::new("at_best", Dtype::U8, description)]
    }

    fn write(&mut self, step: &Step, row: &mut Row<'_>) {
        row.u8(u8::from(step.depth().is_none_or(|depth| depth <= 0.0)));
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;
    use crate::{
        npy::Records,
        stream::{Phase, Quote},
    };

    const NAMES: [&str; 8] = [
        "row",
        "kind",
        "side",
        "depth",
        "size",
        "gap_ms",
        "mid_change",
        "at_best",
    ];

    fn definition(name: &str) -> Definition {
        serde_json::from_value(json!(name)).unwrap()
    }

    fn fields() -> Vec<Box<dyn Field>> {
        let fields = NAMES.map(|name| field(&definition(name), 0.5).unwrap());
        fields.into_iter().collect()
    }

    const fn quote(bid: f64, ask: f64) -> Quote {
        Quote {
            bid: Some(bid),
            ask: Some(ask),
        }
    }

    /// The bytes of the rows `fields` write for `steps`.
    fn rows(steps: &[Step]) -> Vec<u8> {
        let mut fields = fields();
        let columns: Vec<Column> = fields.iter().flat_map(|field| field.columns()).collect();
        let mut records = Records::new(&columns).unwrap();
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
        let columns: Vec<(String, Dtype)> = fields()
            .iter()
            .flat_map(|field| field.columns())
            .map(|column| (column.name, column.dtype))
            .collect();

        let dtypes = [
            Dtype::U32,
            Dtype::U8,
            Dtype::I8,
            Dtype::F32,
            Dtype::F32,
            Dtype::F32,
            Dtype::F32,
            Dtype::U8,
        ];
        let expected: Vec<_> = NAMES.map(str::to_owned).into_iter().zip(dtypes).collect();
        assert_eq!(columns, expected);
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
        let no_bid = Quote {
            bid: None,
            ask: Some(101.0),
        };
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

    #[rstest]
    #[case(json!("queue"), "invalid spec: unknown event field queue")]
    #[case(
        json!({ "name": "depth", "params": { "cap": 500 } }),
        "invalid spec: event field depth takes no parameter cap"
    )]
    fn test_unknown_field_or_parameter_is_refused(
        #[case] definition: serde_json::Value,
        #[case] message: &str,
    ) {
        let definition: Definition = serde_json::from_value(definition).unwrap();

        let error = field(&definition, 1.0).err().unwrap();

        assert_eq!(error.to_string(), message);
    }
}
