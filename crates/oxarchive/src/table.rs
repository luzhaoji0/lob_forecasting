//! Parquet column layout of each record type.
//!
//! Columns follow the field order of the record and keep its names, units and row order.
//! Identifiers are unsigned integers, times are `int64` Unix milliseconds, prices and sizes are
//! `float64`, and sides and enumerations are the vendor's strings.

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, Int64Array, StringArray, UInt64Array,
};
use arrow_schema::{Field, Schema};

use crate::{
    layout::Dataset,
    models::{FundingRate, L4Checkpoint, L4Diff, L4Order, OpenInterest, Trade},
};

/// A record type stored as a Parquet table.
pub trait Table: Sized {
    /// Returns the columns of `records` in file order, all of one length.
    ///
    /// Rows keep the order of `records`. An empty slice yields empty columns of the stored types.
    fn columns(records: &[Self]) -> Vec<Column>;

    /// Returns the time of the record in Unix milliseconds.
    fn ts_ms(&self) -> i64;

    /// Returns the block the record belongs to, for datasets that carry one.
    fn block_number(&self) -> Option<u64> {
        None
    }
}

/// One named column of a stored table.
#[derive(Clone, Debug)]
pub struct Column {
    pub(crate) name: &'static str,
    pub(crate) values: ArrayRef,
    pub(crate) nullable: bool,
    pub(crate) delta: bool,
}

impl Column {
    fn required(name: &'static str, values: impl Array + 'static) -> Self {
        Self {
            name,
            values: Arc::new(values),
            nullable: false,
            delta: false,
        }
    }

    fn optional(name: &'static str, values: impl Array + 'static) -> Self {
        Self {
            nullable: true,
            ..Self::required(name, values)
        }
    }

    /// Marks an integer column whose consecutive values are close, which delta encoding stores
    /// in fewer bytes than a dictionary.
    const fn delta(mut self) -> Self {
        self.delta = true;
        self
    }

    fn i64<T>(name: &'static str, rows: &[T], get: impl Fn(&T) -> i64) -> Self {
        Self::required(name, Int64Array::from_iter_values(rows.iter().map(get)))
    }

    fn u64<T>(name: &'static str, rows: &[T], get: impl Fn(&T) -> u64) -> Self {
        Self::required(name, UInt64Array::from_iter_values(rows.iter().map(get)))
    }

    fn f64<T>(name: &'static str, rows: &[T], get: impl Fn(&T) -> f64) -> Self {
        Self::required(name, Float64Array::from_iter_values(rows.iter().map(get)))
    }

    fn str<'a, T>(name: &'static str, rows: &'a [T], get: impl Fn(&'a T) -> &'a str) -> Self {
        Self::required(name, StringArray::from_iter_values(rows.iter().map(get)))
    }

    fn opt_u64<T>(name: &'static str, rows: &[T], get: impl Fn(&T) -> Option<u64>) -> Self {
        Self::optional(name, UInt64Array::from_iter(rows.iter().map(get)))
    }

    fn opt_f64<T>(name: &'static str, rows: &[T], get: impl Fn(&T) -> Option<f64>) -> Self {
        Self::optional(name, Float64Array::from_iter(rows.iter().map(get)))
    }

    fn opt_bool<T>(name: &'static str, rows: &[T], get: impl Fn(&T) -> Option<bool>) -> Self {
        Self::optional(name, BooleanArray::from_iter(rows.iter().map(get)))
    }

    fn opt_str<'a, T>(
        name: &'static str,
        rows: &'a [T],
        get: impl Fn(&'a T) -> Option<&'a str>,
    ) -> Self {
        Self::optional(name, StringArray::from_iter(rows.iter().map(get)))
    }
}

/// Returns the names of the stored columns of `dataset`, in file order.
#[must_use]
pub fn column_names(dataset: Dataset) -> Vec<&'static str> {
    let columns = match dataset {
        Dataset::L4Diffs => L4Diff::columns(&[]),
        Dataset::L4Checkpoints => L4Checkpoint::columns(&[]),
        Dataset::Trades => Trade::columns(&[]),
        Dataset::Funding => FundingRate::columns(&[]),
        Dataset::OpenInterest => OpenInterest::columns(&[]),
    };
    columns.iter().map(|column| column.name).collect()
}

pub(crate) fn schema(columns: &[Column]) -> Schema {
    let fields: Vec<Field> = columns
        .iter()
        .map(|column| {
            Field::new(
                column.name,
                column.values.data_type().clone(),
                column.nullable,
            )
        })
        .collect();
    Schema::new(fields)
}

impl Table for L4Diff {
    fn columns(records: &[Self]) -> Vec<Column> {
        vec![
            Column::i64("ts_ms", records, |r| r.ts_ms).delta(),
            Column::u64("block_number", records, |r| r.block_number).delta(),
            Column::u64("oid", records, |r| r.oid).delta(),
            Column::str("user_address", records, |r| &r.user_address),
            Column::str("coin", records, |r| &r.coin),
            Column::str("side", records, |r| r.side.as_str()),
            Column::f64("price", records, |r| r.price),
            Column::str("diff_type", records, |r| r.diff_type.as_str()),
            Column::opt_f64("new_size", records, |r| r.new_size),
            Column::opt_u64("insert_before", records, |r| r.insert_before),
        ]
    }

    fn ts_ms(&self) -> i64 {
        self.ts_ms
    }

    fn block_number(&self) -> Option<u64> {
        Some(self.block_number)
    }
}

/// Stored as one row per resting order, bids before asks in served order, with the fields of the
/// checkpoint repeated on every row. A checkpoint without orders has no rows.
impl Table for L4Checkpoint {
    fn columns(records: &[Self]) -> Vec<Column> {
        let orders: Vec<(&Self, &L4Order)> = records
            .iter()
            .flat_map(|book| {
                book.bids
                    .iter()
                    .chain(&book.asks)
                    .map(move |order| (book, order))
            })
            .collect();
        vec![
            Column::str("coin", &orders, |(book, _)| &book.coin),
            Column::i64("ts_ms", &orders, |(book, _)| book.ts_ms),
            Column::i64("checkpoint_ts_ms", &orders, |(book, _)| {
                book.checkpoint_ts_ms
            }),
            Column::u64("diffs_applied", &orders, |(book, _)| book.diffs_applied),
            Column::u64("last_block_number", &orders, |(book, _)| {
                book.last_block_number
            }),
            Column::u64("bid_count", &orders, |(book, _)| book.bid_count),
            Column::u64("ask_count", &orders, |(book, _)| book.ask_count),
            Column::f64("total_bid_size", &orders, |(book, _)| book.total_bid_size),
            Column::f64("total_ask_size", &orders, |(book, _)| book.total_ask_size),
            Column::u64("oid", &orders, |(_, order)| order.oid).delta(),
            Column::str("user_address", &orders, |(_, order)| &order.user_address),
            Column::str("side", &orders, |(_, order)| order.side.as_str()),
            Column::f64("price", &orders, |(_, order)| order.price),
            Column::f64("size", &orders, |(_, order)| order.size),
            Column::i64("queued_ts_ms", &orders, |(_, order)| order.queued_ts_ms).delta(),
        ]
    }

    fn ts_ms(&self) -> i64 {
        self.ts_ms
    }

    fn block_number(&self) -> Option<u64> {
        Some(self.last_block_number)
    }
}

impl Table for Trade {
    fn columns(records: &[Self]) -> Vec<Column> {
        vec![
            Column::str("coin", records, |r| &r.coin),
            Column::str("symbol", records, |r| &r.symbol),
            Column::str("side", records, |r| r.side.as_str()),
            Column::f64("price", records, |r| r.price),
            Column::f64("size", records, |r| r.size),
            Column::i64("ts_ms", records, |r| r.ts_ms).delta(),
            Column::opt_str("tx_hash", records, |r| r.tx_hash.as_deref()),
            Column::opt_u64("trade_id", records, |r| r.trade_id),
            Column::opt_u64("order_id", records, |r| r.order_id),
            Column::opt_bool("crossed", records, |r| r.crossed),
            Column::opt_f64("fee", records, |r| r.fee),
            Column::opt_str("fee_token", records, |r| r.fee_token.as_deref()),
            Column::opt_f64("closed_pnl", records, |r| r.closed_pnl),
            Column::opt_str("direction", records, |r| r.direction.as_deref()),
            Column::opt_f64("start_position", records, |r| r.start_position),
            Column::opt_str("user_address", records, |r| r.user_address.as_deref()),
            Column::opt_str("maker_address", records, |r| r.maker_address.as_deref()),
            Column::opt_str("taker_address", records, |r| r.taker_address.as_deref()),
            Column::opt_str("builder_address", records, |r| r.builder_address.as_deref()),
            Column::opt_f64("builder_fee", records, |r| r.builder_fee),
            Column::opt_f64("deployer_fee", records, |r| r.deployer_fee),
            Column::opt_f64("priority_gas", records, |r| r.priority_gas),
            Column::opt_str("cloid", records, |r| r.cloid.as_deref()),
            Column::opt_u64("twap_id", records, |r| r.twap_id),
            Column::opt_bool("is_liquidation", records, |r| r.is_liquidation),
            Column::opt_str("liquidated_user", records, |r| r.liquidated_user.as_deref()),
            Column::opt_f64("liquidation_mark_price", records, |r| {
                r.liquidation_mark_price
            }),
        ]
    }

    fn ts_ms(&self) -> i64 {
        self.ts_ms
    }
}

impl Table for FundingRate {
    fn columns(records: &[Self]) -> Vec<Column> {
        vec![
            Column::str("coin", records, |r| &r.coin),
            Column::str("symbol", records, |r| &r.symbol),
            Column::i64("ts_ms", records, |r| r.ts_ms).delta(),
            Column::f64("funding_rate", records, |r| r.funding_rate),
            Column::opt_f64("premium", records, |r| r.premium),
        ]
    }

    fn ts_ms(&self) -> i64 {
        self.ts_ms
    }
}

impl Table for OpenInterest {
    fn columns(records: &[Self]) -> Vec<Column> {
        vec![
            Column::str("coin", records, |r| &r.coin),
            Column::str("symbol", records, |r| &r.symbol),
            Column::i64("ts_ms", records, |r| r.ts_ms).delta(),
            Column::f64("open_interest", records, |r| r.open_interest),
            Column::opt_f64("mark_price", records, |r| r.mark_price),
            Column::opt_f64("oracle_price", records, |r| r.oracle_price),
            Column::opt_f64("day_ntl_volume", records, |r| r.day_ntl_volume),
            Column::opt_f64("prev_day_price", records, |r| r.prev_day_price),
            Column::opt_f64("mid_price", records, |r| r.mid_price),
            Column::opt_f64("impact_bid_price", records, |r| r.impact_bid_price),
            Column::opt_f64("impact_ask_price", records, |r| r.impact_ask_price),
            Column::opt_f64("open_interest_one_side_usd", records, |r| {
                r.open_interest_one_side_usd
            }),
        ]
    }

    fn ts_ms(&self) -> i64 {
        self.ts_ms
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::cast::AsArray;
    use arrow_array::types::{Float64Type, Int64Type, UInt64Type};
    use arrow_schema::DataType;
    use rstest::rstest;

    use super::*;
    use crate::models::testing::rows;

    fn column<'a>(columns: &'a [Column], name: &str) -> &'a Column {
        columns.iter().find(|column| column.name == name).unwrap()
    }

    fn strings(column: &Column) -> Vec<Option<&str>> {
        column.values.as_string::<i32>().iter().collect()
    }

    #[rstest]
    fn test_l4_diff_columns_keep_values_and_nulls() {
        let diffs: Vec<L4Diff> = rows(include_str!("../test_data/l4_diffs_batch.json"));

        let columns = L4Diff::columns(&diffs);

        let names: Vec<&str> = columns.iter().map(|column| column.name).collect();
        assert_eq!(
            names,
            [
                "ts_ms",
                "block_number",
                "oid",
                "user_address",
                "coin",
                "side",
                "price",
                "diff_type",
                "new_size",
                "insert_before"
            ]
        );
        let ts_ms = column(&columns, "ts_ms").values.as_primitive::<Int64Type>();
        assert_eq!(ts_ms.values()[0], 1_794_322_800_020);
        let new_size = column(&columns, "new_size")
            .values
            .as_primitive::<Float64Type>();
        assert_eq!(new_size.iter().next().unwrap(), Some(0.09224));
        assert!(new_size.is_null(2));
        let insert_before = column(&columns, "insert_before")
            .values
            .as_primitive::<UInt64Type>();
        let insert_before: Vec<Option<u64>> = insert_before.iter().collect();
        assert_eq!(insert_before, [None, None, None, Some(600_206_125_562)]);
        let diff_types = strings(column(&columns, "diff_type"));
        assert_eq!(diff_types[0], Some("new"));
        assert_eq!(diff_types[2], Some("remove"));
    }

    #[rstest]
    fn test_l4_checkpoint_is_one_row_per_order_bids_first() {
        let books: Vec<L4Checkpoint> = rows(include_str!("../test_data/l4_checkpoint_page.json"));
        let book = &books[0];

        let columns = L4Checkpoint::columns(&books);

        assert_eq!(
            strings(column(&columns, "side")),
            [Some("B"), Some("B"), Some("A"), Some("A")]
        );
        let oid = column(&columns, "oid").values.as_primitive::<UInt64Type>();
        assert_eq!(
            oid.values(),
            &[
                book.bids[0].oid,
                book.bids[1].oid,
                book.asks[0].oid,
                book.asks[1].oid
            ]
        );
        let block = column(&columns, "last_block_number")
            .values
            .as_primitive::<UInt64Type>();
        assert_eq!(block.values(), &[1_216_268_997; 4]);
        let queued = column(&columns, "queued_ts_ms")
            .values
            .as_primitive::<Int64Type>();
        assert_eq!(queued.values()[2], book.asks[0].queued_ts_ms);
    }

    #[rstest]
    fn test_trade_optional_fields_become_nulls() {
        let trades: Vec<Trade> = rows(include_str!("../test_data/trades_page.json"));

        let columns = Trade::columns(&trades);

        assert_eq!(columns.len(), 27);
        let liquidated: Vec<bool> = strings(column(&columns, "liquidated_user"))
            .iter()
            .map(Option::is_some)
            .collect();
        assert_eq!(liquidated, [false, false, true]);
        let price = column(&columns, "price")
            .values
            .as_primitive::<Float64Type>();
        assert_eq!(price.values()[0], trades[0].price);
    }

    #[rstest]
    fn test_schema_types_nullability_and_empty_input() {
        let columns = OpenInterest::columns(&[]);

        let schema = schema(&columns);

        assert!(columns.iter().all(|column| column.values.is_empty()));
        let ts_ms = schema.field_with_name("ts_ms").unwrap();
        assert_eq!(
            (ts_ms.data_type(), ts_ms.is_nullable()),
            (&DataType::Int64, false)
        );
        let mark = schema.field_with_name("mark_price").unwrap();
        assert_eq!(
            (mark.data_type(), mark.is_nullable()),
            (&DataType::Float64, true)
        );
        let coin = schema.field_with_name("coin").unwrap();
        assert_eq!(
            (coin.data_type(), coin.is_nullable()),
            (&DataType::Utf8, false)
        );
    }

    #[rstest]
    fn test_funding_block_number_is_absent() {
        let rates: Vec<FundingRate> = rows(include_str!("../test_data/funding_page.json"));

        assert_eq!(rates[0].block_number(), None);
        assert_eq!(Table::ts_ms(&rates[0]), rates[0].ts_ms);
    }
}
