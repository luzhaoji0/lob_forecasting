# Data manifests

One JSON Lines file per dataset and month, mirroring the data tree under `$HOME/data`, with one
line per Parquet data file, sorted by `path`.

| Field | Meaning |
| --- | --- |
| `path` | Data file relative to the data root |
| `rows` | Number of rows |
| `ts_ms_range` | Earliest and latest `ts_ms`, Unix milliseconds; `null` for an empty file |
| `block_range` | Lowest and highest block number; present for `l4_book/diffs` and `l4_book/checkpoints` |
| `content_sha256` | SHA-256 of the rows, encoded as below, in lowercase hexadecimal |
| `source.dataset` | Dataset directory: `l4_book/diffs`, `l4_book/checkpoints`, `trades`, `funding`, `open_interest` |
| `source.symbol` | Hyperliquid symbol |
| `source.start_ms`, `source.end_ms` | The file's UTC hour (`l4_book/*`) or UTC day (others), inclusive, Unix milliseconds |
| `source.api_version` | 0xArchive API version the data was served under |

## Content digest

`content_sha256` depends only on the row values and their order, not on the Parquet encoding,
compression or row groups. Columns of the file outside the dataset's list are not covered.

Rows are hashed in file order. Each row contributes its columns in the order listed below; each
column value is one presence byte, `0` for null and `1` otherwise, followed for a non-null value
by:

| Type | Bytes |
| --- | --- |
| `i64`, `u64` | 8, little-endian |
| `f64` | 8, the IEEE 754 bit pattern as a little-endian `u64` |
| `bool` | 1, `0` or `1` |
| `str` | the UTF-8 byte length as a little-endian `u64`, then the UTF-8 bytes |

Columns marked `?` may be null.

- `l4_book/diffs`: `ts_ms` i64, `block_number` u64, `oid` u64, `user_address` str, `coin` str,
  `side` str, `price` f64, `diff_type` str, `new_size` f64?, `insert_before` u64?
- `l4_book/checkpoints`, one row per resting order: `coin` str, `ts_ms` i64, `checkpoint_ts_ms`
  i64, `diffs_applied` u64, `last_block_number` u64, `bid_count` u64, `ask_count` u64,
  `total_bid_size` f64, `total_ask_size` f64, `oid` u64, `user_address` str, `side` str, `price`
  f64, `size` f64, `queued_ts_ms` i64
- `trades`: `coin` str, `symbol` str, `side` str, `price` f64, `size` f64, `ts_ms` i64,
  `tx_hash` str?, `trade_id` u64?, `order_id` u64?, `crossed` bool?, `fee` f64?, `fee_token`
  str?, `closed_pnl` f64?, `direction` str?, `start_position` f64?, `user_address` str?,
  `maker_address` str?, `taker_address` str?, `builder_address` str?, `builder_fee` f64?,
  `deployer_fee` f64?, `priority_gas` f64?, `cloid` str?, `twap_id` u64?, `is_liquidation`
  bool?, `liquidated_user` str?, `liquidation_mark_price` f64?
- `funding`: `coin` str, `symbol` str, `ts_ms` i64, `funding_rate` f64, `premium` f64?
- `open_interest`: `coin` str, `symbol` str, `ts_ms` i64, `open_interest` f64, `mark_price`
  f64?, `oracle_price` f64?, `day_ntl_volume` f64?, `prev_day_price` f64?, `mid_price` f64?,
  `impact_bid_price` f64?, `impact_ask_price` f64?, `open_interest_one_side_usd` f64?

`lob oxarchive verify` recomputes the digest of every recorded file.
