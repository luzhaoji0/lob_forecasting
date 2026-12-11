//! Records served by the Hyperliquid perpetual routes.
//!
//! Every record rejects fields it does not declare, so a field the vendor adds fails the request
//! instead of being dropped. Timestamps are decoded to Unix milliseconds and decimal strings to
//! `f64`.

use std::fmt;

use chrono::DateTime;
use serde::{
    Deserialize, Deserializer,
    de::{self, DeserializeOwned, IgnoredAny, Visitor},
};

/// A record type served by a cursor-paged route.
pub trait PagedRow: DeserializeOwned {
    /// Route template, with `{symbol}` in place of the venue symbol.
    const ROUTE: &'static str;

    /// Largest page size the route accepts.
    const MAX_LIMIT: u32;

    /// Records covered by one credit.
    const ROWS_PER_CREDIT: u64;
}

/// Side of the book.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize)]
pub enum Side {
    /// Buy side, `B` on the wire.
    #[serde(rename = "B")]
    Bid,
    /// Sell side, `A` on the wire.
    #[serde(rename = "A")]
    Ask,
}

impl Side {
    /// Returns the venue's one-letter code.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bid => "B",
            Self::Ask => "A",
        }
    }
}

/// Kind of change an L4 diff applies to one order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DiffType {
    /// The order starts resting in the book.
    New,
    /// The resting size is lowered: by a fill, or by the venue on a reduce-only order.
    Update,
    /// The order leaves the book: after its last fill, or canceled with size remaining.
    Remove,
}

impl DiffType {
    /// Returns the vendor's name for the change.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::New => "new",
            Self::Update => "update",
            Self::Remove => "remove",
        }
    }
}

/// One change to one resting order.
///
/// Diffs are ordered by block number and, within a block, by the vendor's order of delivery;
/// many share a timestamp. Decoded from an `l4_batch` message of the WebSocket replay.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(from = "ReplayL4Diff")]
pub struct L4Diff {
    /// Block time in Unix milliseconds.
    pub ts_ms: i64,
    /// Hyperliquid block that produced the change.
    pub block_number: u64,
    /// Order identifier.
    pub oid: u64,
    /// Address that owns the order.
    pub user_address: String,
    /// Venue symbol.
    pub coin: String,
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

// See https://docs.0xarchive.io/websocket/l4-orderbook.md
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReplayL4Diff {
    ts: i64,
    bn: u64,
    oid: u64,
    user: String,
    coin: String,
    side: Side,
    px: f64,
    dt: DiffType,
    #[serde(default)]
    sz: Option<f64>,
    #[serde(default, rename = "insertBefore")]
    insert_before: Option<u64>,
    #[serde(default, rename = "exchange")]
    _exchange: IgnoredAny,
}

impl From<ReplayL4Diff> for L4Diff {
    fn from(wire: ReplayL4Diff) -> Self {
        Self {
            ts_ms: wire.ts,
            block_number: wire.bn,
            oid: wire.oid,
            user_address: wire.user,
            coin: wire.coin,
            side: wire.side,
            price: wire.px,
            diff_type: wire.dt,
            new_size: wire.sz,
            insert_before: wire.insert_before,
        }
    }
}

/// One resting order in an L4 checkpoint.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(from = "WireL4Order")]
pub struct L4Order {
    /// Order identifier.
    pub oid: u64,
    /// Address that owns the order.
    pub user_address: String,
    /// Side of the book the order rests on.
    pub side: Side,
    /// Limit price of the order.
    pub price: f64,
    /// Remaining size.
    pub size: f64,
    /// Time the order joined the queue at its price, in Unix milliseconds; 0 when unknown.
    pub queued_ts_ms: i64,
}

// The versioned API sends the queue-join time twice: `timestamp` as RFC 3339 and `timestamp_ms`
// as an integer. Only the integer is kept.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireL4Order {
    oid: u64,
    user_address: String,
    side: Side,
    price: f64,
    size: f64,
    #[serde(rename = "timestamp")]
    _timestamp: IgnoredAny,
    timestamp_ms: i64,
}

impl From<WireL4Order> for L4Order {
    fn from(wire: WireL4Order) -> Self {
        Self {
            oid: wire.oid,
            user_address: wire.user_address,
            side: wire.side,
            price: wire.price,
            size: wire.size,
            queued_ts_ms: wire.timestamp_ms,
        }
    }
}

/// A full L4 book stored by the vendor.
///
/// Diffs with `block_number > last_block_number` continue the book. Orders are listed best price
/// first, and within a price in queue order.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct L4Checkpoint {
    /// Venue symbol.
    pub coin: String,
    /// Time of the book in Unix milliseconds.
    #[serde(rename = "timestamp", deserialize_with = "rfc3339_ms")]
    pub ts_ms: i64,
    /// Time of the stored checkpoint the book was built from, in Unix milliseconds.
    #[serde(rename = "checkpoint_timestamp", deserialize_with = "rfc3339_ms")]
    pub checkpoint_ts_ms: i64,
    /// Number of diffs applied after the stored checkpoint; 0 for a stored checkpoint.
    pub diffs_applied: u64,
    /// Last block included in the book.
    pub last_block_number: u64,
    /// Resting buy orders.
    pub bids: Vec<L4Order>,
    /// Resting sell orders.
    pub asks: Vec<L4Order>,
    /// Number of buy orders, as reported by the vendor.
    pub bid_count: u64,
    /// Number of sell orders, as reported by the vendor.
    pub ask_count: u64,
    /// Sum of buy order sizes, as reported by the vendor.
    pub total_bid_size: f64,
    /// Sum of sell order sizes, as reported by the vendor.
    pub total_ask_size: f64,
}

impl PagedRow for L4Checkpoint {
    const ROUTE: &'static str = "/v1/hyperliquid/orderbook/{symbol}/l4/history";
    const MAX_LIMIT: u32 = 10;
    const ROWS_PER_CREDIT: u64 = 5_000;
}

/// One side of a fill.
///
/// Each trade is served as two records, one per participant, that share `trade_id` and differ in
/// `side`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Trade {
    /// Venue symbol, under its deprecated field name.
    pub coin: String,
    /// Venue symbol.
    pub symbol: String,
    /// Side this participant traded.
    pub side: Side,
    /// Execution price.
    #[serde(deserialize_with = "decimal")]
    pub price: f64,
    /// Executed size.
    #[serde(deserialize_with = "decimal")]
    pub size: f64,
    /// Execution time in Unix milliseconds.
    #[serde(rename = "timestamp", deserialize_with = "rfc3339_ms")]
    pub ts_ms: i64,
    /// Hash of the transaction that contained the fill.
    #[serde(default)]
    pub tx_hash: Option<String>,
    /// Trade identifier shared by both sides.
    #[serde(default)]
    pub trade_id: Option<u64>,
    /// Identifier of this participant's order.
    #[serde(default)]
    pub order_id: Option<u64>,
    /// Whether this participant was the taker.
    #[serde(default)]
    pub crossed: Option<bool>,
    /// Fee charged to this participant; negative for a rebate.
    #[serde(default, deserialize_with = "opt_decimal")]
    pub fee: Option<f64>,
    /// Token the fee is denominated in.
    #[serde(default)]
    pub fee_token: Option<String>,
    /// Profit realized by this fill.
    #[serde(default, deserialize_with = "opt_decimal")]
    pub closed_pnl: Option<f64>,
    /// Position change, such as `Open Long` or `Close Short`.
    #[serde(default)]
    pub direction: Option<String>,
    /// Signed position before the fill.
    #[serde(default, deserialize_with = "opt_decimal")]
    pub start_position: Option<f64>,
    /// Address of this participant.
    #[serde(default)]
    pub user_address: Option<String>,
    /// Address of the resting side.
    #[serde(default)]
    pub maker_address: Option<String>,
    /// Address of the aggressing side.
    #[serde(default)]
    pub taker_address: Option<String>,
    /// Builder that routed the order.
    #[serde(default)]
    pub builder_address: Option<String>,
    /// Fee paid to the builder.
    #[serde(default, deserialize_with = "opt_decimal")]
    pub builder_fee: Option<f64>,
    /// Fee share of the market deployer.
    #[serde(default, deserialize_with = "opt_decimal")]
    pub deployer_fee: Option<f64>,
    /// Priority fee burned, in HYPE.
    #[serde(default)]
    pub priority_gas: Option<f64>,
    /// Client order identifier.
    #[serde(default)]
    pub cloid: Option<String>,
    /// Identifier of the TWAP order that produced the fill.
    #[serde(default)]
    pub twap_id: Option<u64>,
    /// Whether the fill was part of a liquidation.
    #[serde(default)]
    pub is_liquidation: Option<bool>,
    /// Address that was liquidated.
    #[serde(default)]
    pub liquidated_user: Option<String>,
    /// Mark price at which the liquidation was triggered.
    #[serde(default, deserialize_with = "opt_decimal")]
    pub liquidation_mark_price: Option<f64>,
}

impl PagedRow for Trade {
    const ROUTE: &'static str = "/v1/hyperliquid/trades/{symbol}";
    const MAX_LIMIT: u32 = 50_000;
    const ROWS_PER_CREDIT: u64 = 1_000;
}

/// One funding observation.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FundingRate {
    /// Venue symbol, under its deprecated field name.
    pub coin: String,
    /// Venue symbol.
    pub symbol: String,
    /// Observation time in Unix milliseconds.
    #[serde(rename = "timestamp", deserialize_with = "rfc3339_ms")]
    pub ts_ms: i64,
    /// Funding rate as a non-annualized fraction.
    #[serde(deserialize_with = "decimal")]
    pub funding_rate: f64,
    /// Premium component of the funding rate.
    #[serde(default, deserialize_with = "opt_decimal")]
    pub premium: Option<f64>,
}

impl PagedRow for FundingRate {
    const ROUTE: &'static str = "/v1/hyperliquid/funding/{symbol}";
    const MAX_LIMIT: u32 = 1_000;
    const ROWS_PER_CREDIT: u64 = 1_000;
}

/// One open interest observation with its market context.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenInterest {
    /// Venue symbol, under its deprecated field name.
    pub coin: String,
    /// Venue symbol.
    pub symbol: String,
    /// Observation time in Unix milliseconds.
    #[serde(rename = "timestamp", deserialize_with = "rfc3339_ms")]
    pub ts_ms: i64,
    /// Open interest in contracts.
    #[serde(deserialize_with = "decimal")]
    pub open_interest: f64,
    /// Mark price.
    #[serde(default, deserialize_with = "opt_decimal")]
    pub mark_price: Option<f64>,
    /// Oracle price.
    #[serde(default, deserialize_with = "opt_decimal")]
    pub oracle_price: Option<f64>,
    /// Notional volume of the trailing 24 hours.
    #[serde(default, deserialize_with = "opt_decimal")]
    pub day_ntl_volume: Option<f64>,
    /// Price 24 hours earlier.
    #[serde(default, deserialize_with = "opt_decimal")]
    pub prev_day_price: Option<f64>,
    /// Mid price.
    #[serde(default, deserialize_with = "opt_decimal")]
    pub mid_price: Option<f64>,
    /// Impact bid price.
    #[serde(default, deserialize_with = "opt_decimal")]
    pub impact_bid_price: Option<f64>,
    /// Impact ask price.
    #[serde(default, deserialize_with = "opt_decimal")]
    pub impact_ask_price: Option<f64>,
    /// Open interest of one side in USD.
    #[serde(default, deserialize_with = "opt_decimal")]
    pub open_interest_one_side_usd: Option<f64>,
}

impl PagedRow for OpenInterest {
    const ROUTE: &'static str = "/v1/hyperliquid/openinterest/{symbol}";
    const MAX_LIMIT: u32 = 1_000;
    const ROWS_PER_CREDIT: u64 = 1_000;
}

/// Credit and request totals of the account for the current period.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Usage {
    /// Billing period as `YYYY-MM`.
    pub period_month: String,
    /// Credits used in the period.
    pub credits_used: u64,
    /// Credit allowance of the period.
    pub credits_limit: u64,
    /// Credits left in the period.
    pub credits_remaining: u64,
    /// Requests made in the period.
    pub total_requests: u64,
    /// Requests per second the plan allows.
    pub rps_limit: u32,
}

struct Rfc3339Ms;

impl Visitor<'_> for Rfc3339Ms {
    type Value = i64;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an RFC 3339 timestamp")
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<i64, E> {
        DateTime::parse_from_rfc3339(value)
            .map(|parsed| parsed.timestamp_millis())
            .map_err(|e| E::custom(format_args!("invalid timestamp {value:?}: {e}")))
    }
}

fn rfc3339_ms<'de, D: Deserializer<'de>>(deserializer: D) -> Result<i64, D::Error> {
    deserializer.deserialize_str(Rfc3339Ms)
}

struct Decimal;

impl Visitor<'_> for Decimal {
    type Value = f64;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a finite decimal string")
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<f64, E> {
        match value.parse::<f64>() {
            Ok(parsed) if parsed.is_finite() => Ok(parsed),
            _ => Err(E::custom(format_args!("invalid decimal {value:?}"))),
        }
    }
}

fn decimal<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
    deserializer.deserialize_str(Decimal)
}

fn opt_decimal<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<f64>, D::Error> {
    #[derive(Deserialize)]
    #[serde(transparent)]
    struct Wrapped(#[serde(deserialize_with = "decimal")] f64);

    Ok(Option::<Wrapped>::deserialize(deserializer)?.map(|wrapped| wrapped.0))
}

#[cfg(test)]
pub(crate) mod testing {
    use serde::de::DeserializeOwned;
    use serde_json::Value;

    pub(crate) fn rows<R: DeserializeOwned>(fixture: &str) -> Vec<R> {
        let body: Value = serde_json::from_str(fixture).unwrap();
        serde_json::from_value(body["data"].clone()).unwrap()
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::{Value, json};

    use super::{testing::rows, *};

    #[rstest]
    fn test_l4_diff_decodes_new_and_remove() {
        let diffs: Vec<L4Diff> = rows(include_str!("../test_data/l4_diffs_batch.json"));

        assert_eq!(diffs.len(), 4);
        assert_eq!(
            diffs[0],
            L4Diff {
                ts_ms: 1_794_322_800_020,
                block_number: 1_216_267_659,
                oid: 600_702_617_752,
                user_address: "0x023a3d058020fb76cca98f01b3c48c8938a22355".to_owned(),
                coin: "BTC".to_owned(),
                side: Side::Bid,
                price: 74387.0,
                diff_type: DiffType::New,
                new_size: Some(0.09224),
                insert_before: None,
            }
        );
        assert_eq!(diffs[2].diff_type, DiffType::Remove);
        assert_eq!(diffs[2].new_size, None);
        assert_eq!(diffs[3].insert_before, Some(600_206_125_562));
    }

    #[rstest]
    fn test_l4_checkpoint_decodes_orders_in_served_order() {
        let checkpoints: Vec<L4Checkpoint> =
            rows(include_str!("../test_data/l4_checkpoint_page.json"));

        let checkpoint = &checkpoints[0];
        assert_eq!(checkpoint.ts_ms, 1_794_322_895_730);
        assert_eq!(checkpoint.checkpoint_ts_ms, 1_794_322_895_730);
        assert_eq!(checkpoint.last_block_number, 1_216_268_997);
        assert_eq!(checkpoint.diffs_applied, 0);
        assert_eq!((checkpoint.bid_count, checkpoint.ask_count), (2, 2));
        assert_eq!(
            checkpoint.bids[0],
            L4Order {
                oid: 600_705_100_862,
                user_address: "0x08701b66f082cac3ca656217921a60f9d8f87158".to_owned(),
                side: Side::Bid,
                price: 74611.0,
                size: 0.00729,
                queued_ts_ms: 1_794_322_895_536,
            }
        );
        assert_eq!(
            checkpoint
                .asks
                .iter()
                .map(|order| order.oid)
                .collect::<Vec<_>>(),
            [600_705_101_426, 600_705_099_524]
        );
    }

    #[rstest]
    fn test_trade_decodes_required_and_optional_fields() {
        let trades: Vec<Trade> = rows(include_str!("../test_data/trades_page.json"));

        assert_eq!(trades.len(), 3);
        let maker = &trades[0];
        assert_eq!(maker.ts_ms, 1_794_322_800_340);
        assert_eq!(maker.side, Side::Ask);
        assert_eq!(maker.price, 74388.0);
        assert_eq!(maker.size, 0.01011);
        assert_eq!(maker.trade_id, Some(1_066_238_955_158_055));
        assert_eq!(maker.order_id, Some(600_680_215_364));
        assert_eq!(maker.crossed, Some(false));
        assert_eq!(maker.fee, Some(0.108297));
        assert_eq!(maker.start_position, Some(-0.02108));
        assert_eq!(maker.cloid, None);
        assert_eq!(maker.is_liquidation, None);
        let liquidation = &trades[2];
        assert_eq!(liquidation.is_liquidation, Some(true));
        assert_eq!(liquidation.liquidation_mark_price, Some(74626.0));
        assert_eq!(liquidation.priority_gas, Some(2.393e-5));
        assert_eq!(liquidation.twap_id, Some(2_526_083));
        assert_eq!(liquidation.builder_fee, Some(0.007462));
    }

    #[rstest]
    fn test_funding_rate_decodes() {
        let funding: Vec<FundingRate> = rows(include_str!("../test_data/funding_page.json"));

        assert_eq!(
            funding[0],
            FundingRate {
                coin: "BTC".to_owned(),
                symbol: "BTC".to_owned(),
                ts_ms: 1_794_322_806_374,
                funding_rate: 0.0000125,
                premium: Some(-0.000095434),
            }
        );
    }

    #[rstest]
    fn test_open_interest_decodes() {
        let open_interest: Vec<OpenInterest> =
            rows(include_str!("../test_data/open_interest_page.json"));

        let first = &open_interest[0];
        assert_eq!(first.ts_ms, 1_794_322_806_374);
        assert_eq!(first.open_interest, 42866.98028);
        assert_eq!(first.mark_price, Some(74384.0));
        assert_eq!(first.impact_ask_price, Some(74389.9));
        assert_eq!(first.open_interest_one_side_usd, Some(1_594_308_730.573_76));
    }

    #[rstest]
    fn test_unknown_field_is_rejected() {
        let row = json!({
            "coin": "BTC",
            "symbol": "BTC",
            "timestamp": "2026-11-10T15:00:06.374Z",
            "funding_rate": "0.0000125",
            "predicted_rate": "0.00001",
        });

        let error = serde_json::from_value::<FundingRate>(row).unwrap_err();

        assert!(error.to_string().contains("unknown field `predicted_rate`"));
    }

    #[rstest]
    #[case(json!("2026-11-10T15:00:00.020Z"), 1_794_322_800_020)]
    #[case(json!("2026-11-10T16:00:00+01:00"), 1_794_322_800_000)]
    #[case(json!("1970-01-01T00:00:00Z"), 0)]
    fn test_rfc3339_timestamp_converts_to_unix_ms(#[case] input: Value, #[case] expected: i64) {
        assert_eq!(rfc3339_ms(input).unwrap(), expected);
    }

    #[rstest]
    #[case(json!("NaN"))]
    #[case(json!("inf"))]
    #[case(json!(""))]
    #[case(json!("1,5"))]
    fn test_invalid_decimal_is_rejected(#[case] input: Value) {
        assert!(decimal(input).is_err());
    }

    #[rstest]
    #[case(Side::Bid, "B")]
    #[case(Side::Ask, "A")]
    fn test_side_code_matches_wire_value(#[case] side: Side, #[case] code: &str) {
        assert_eq!(side.as_str(), code);
        assert_eq!(serde_json::from_value::<Side>(json!(code)).unwrap(), side);
    }

    #[rstest]
    #[case(DiffType::New, "new")]
    #[case(DiffType::Update, "update")]
    #[case(DiffType::Remove, "remove")]
    fn test_diff_type_name_matches_wire_value(#[case] diff_type: DiffType, #[case] name: &str) {
        assert_eq!(diff_type.as_str(), name);
        assert_eq!(
            serde_json::from_value::<DiffType>(json!(name)).unwrap(),
            diff_type
        );
    }
}
