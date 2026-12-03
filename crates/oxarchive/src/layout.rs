//! Datasets, time partitions and their paths under the data root.

use std::ops::Range;

use chrono::{DateTime, Utc};

use crate::{client::TimeWindow, error::Error};

/// Milliseconds in one hour.
pub const HOUR_MS: i64 = 3_600_000;

/// Milliseconds in one day.
pub const DAY_MS: i64 = 24 * HOUR_MS;

const VENUE_DIR: &str = "0xarchive/hyperliquid/perp";

/// A stored dataset of one instrument.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Dataset {
    /// Order-level book changes.
    L4Diffs,
    /// Full order-level books.
    L4Checkpoints,
    /// Fills, one record per participant.
    Trades,
    /// Funding observations.
    Funding,
    /// Open interest observations.
    OpenInterest,
}

impl Dataset {
    /// Every dataset.
    pub const ALL: [Self; 5] = [
        Self::L4Diffs,
        Self::L4Checkpoints,
        Self::Trades,
        Self::Funding,
        Self::OpenInterest,
    ];

    /// Returns the directory of the dataset, relative to the instrument directory.
    #[must_use]
    pub const fn dir(self) -> &'static str {
        match self {
            Self::L4Diffs => "l4_book/diffs",
            Self::L4Checkpoints => "l4_book/checkpoints",
            Self::Trades => "trades",
            Self::Funding => "funding",
            Self::OpenInterest => "open_interest",
        }
    }

    /// Returns the time covered by one data file, in milliseconds.
    #[must_use]
    pub const fn span_ms(self) -> i64 {
        match self {
            Self::L4Diffs | Self::L4Checkpoints => HOUR_MS,
            Self::Trades | Self::Funding | Self::OpenInterest => DAY_MS,
        }
    }
}

/// A Hyperliquid perpetual, identified by its venue symbol.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Instrument {
    symbol: String,
}

impl Instrument {
    /// Creates an instrument from a venue symbol such as `BTC`.
    ///
    /// # Errors
    ///
    /// Returns an error if `symbol` is empty or has a character other than an ASCII letter or
    /// digit.
    pub fn new(symbol: &str) -> Result<Self, Error> {
        if symbol.is_empty() || !symbol.bytes().all(|byte| byte.is_ascii_alphanumeric()) {
            return Err(Error::InvalidSymbol(symbol.to_owned()));
        }
        Ok(Self {
            symbol: symbol.to_owned(),
        })
    }

    /// Returns the venue symbol.
    #[must_use]
    pub fn symbol(&self) -> &str {
        &self.symbol
    }

    /// Returns the instrument directory relative to the data root, such as
    /// `0xarchive/hyperliquid/perp/BTC-USD`.
    #[must_use]
    pub fn dir(&self) -> String {
        format!("{VENUE_DIR}/{}-USD", self.symbol)
    }
}

/// The part of a dataset stored in one data file: one UTC hour or one UTC day.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Partition {
    dataset: Dataset,
    start: DateTime<Utc>,
}

impl Partition {
    /// Returns the partition of `dataset` that contains the Unix millisecond `ts_ms`.
    ///
    /// # Errors
    ///
    /// Returns an error if `ts_ms` is outside the range of representable dates.
    pub fn containing(dataset: Dataset, ts_ms: i64) -> Result<Self, Error> {
        let start_ms = ts_ms - ts_ms.rem_euclid(dataset.span_ms());
        let start = DateTime::from_timestamp_millis(start_ms).ok_or(Error::InvalidTime(ts_ms))?;
        Ok(Self { dataset, start })
    }

    /// Returns the partitions of `dataset` that overlap `window`, a half-open range of Unix
    /// milliseconds, in time order.
    ///
    /// # Errors
    ///
    /// Returns an error if a bound of `window` is outside the range of representable dates.
    pub fn covering(dataset: Dataset, window: &Range<i64>) -> Result<Vec<Self>, Error> {
        let mut partitions = Vec::new();
        if window.is_empty() {
            return Ok(partitions);
        }
        let mut partition = Self::containing(dataset, window.start)?;
        while partition.start_ms() < window.end {
            partitions.push(partition);
            partition = Self::containing(dataset, partition.end_ms())?;
        }
        Ok(partitions)
    }

    /// Returns the dataset the partition belongs to.
    #[must_use]
    pub const fn dataset(&self) -> Dataset {
        self.dataset
    }

    /// Returns the first millisecond of the partition.
    #[must_use]
    pub const fn start_ms(&self) -> i64 {
        self.start.timestamp_millis()
    }

    /// Returns the first millisecond after the partition.
    #[must_use]
    pub const fn end_ms(&self) -> i64 {
        self.start_ms() + self.dataset.span_ms()
    }

    /// Returns the request window that covers the partition and no neighbor.
    #[must_use]
    pub const fn window(&self) -> TimeWindow {
        TimeWindow {
            start_ms: self.start_ms(),
            end_ms: self.end_ms() - 1,
        }
    }

    /// Returns the data file path relative to the data root.
    ///
    /// Hourly datasets use `<dataset>/<YYYY-MM-DD>/<HH>.parquet`, daily ones
    /// `<dataset>/<YYYY-MM-DD>.parquet`.
    #[must_use]
    pub fn data_path(&self, instrument: &Instrument) -> String {
        let name = if self.dataset.span_ms() == HOUR_MS {
            self.start.format("%Y-%m-%d/%H")
        } else {
            self.start.format("%Y-%m-%d")
        };
        format!("{}/{}/{name}.parquet", instrument.dir(), self.dataset.dir())
    }

    /// Returns the path of the manifest that lists the data file, relative to the manifest root.
    ///
    /// One manifest covers one dataset for one UTC month: `<dataset>/<YYYY-MM>.jsonl`.
    #[must_use]
    pub fn manifest_path(&self, instrument: &Instrument) -> String {
        let month = self.start.format("%Y-%m");
        format!("{}/{}/{month}.jsonl", instrument.dir(), self.dataset.dir())
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    // 2026-11-10T15:00:00Z
    const HOUR_START_MS: i64 = 1_794_322_800_000;

    // 2026-11-10T00:00:00Z
    const DAY_START_MS: i64 = 1_794_268_800_000;

    #[rstest]
    #[case(Dataset::L4Diffs, "l4_book/diffs/2026-11-10/15.parquet")]
    #[case(Dataset::L4Checkpoints, "l4_book/checkpoints/2026-11-10/15.parquet")]
    #[case(Dataset::Trades, "trades/2026-11-10.parquet")]
    #[case(Dataset::Funding, "funding/2026-11-10.parquet")]
    #[case(Dataset::OpenInterest, "open_interest/2026-11-10.parquet")]
    fn test_data_path_follows_dataset_granularity(#[case] dataset: Dataset, #[case] tail: &str) {
        let instrument = Instrument::new("BTC").unwrap();
        let partition = Partition::containing(dataset, HOUR_START_MS + 1_234_567).unwrap();

        let path = partition.data_path(&instrument);

        assert_eq!(path, format!("0xarchive/hyperliquid/perp/BTC-USD/{tail}"));
    }

    #[rstest]
    #[case(Dataset::L4Diffs, "l4_book/diffs/2026-11.jsonl")]
    #[case(Dataset::OpenInterest, "open_interest/2026-11.jsonl")]
    fn test_manifest_path_is_monthly(#[case] dataset: Dataset, #[case] tail: &str) {
        let instrument = Instrument::new("BTC").unwrap();
        let partition = Partition::containing(dataset, HOUR_START_MS).unwrap();

        let path = partition.manifest_path(&instrument);

        assert_eq!(path, format!("0xarchive/hyperliquid/perp/BTC-USD/{tail}"));
    }

    #[rstest]
    #[case(Dataset::L4Diffs, HOUR_START_MS, HOUR_START_MS + HOUR_MS)]
    #[case(Dataset::Trades, DAY_START_MS, DAY_START_MS + DAY_MS)]
    fn test_window_is_inclusive_and_excludes_the_next_partition(
        #[case] dataset: Dataset,
        #[case] start_ms: i64,
        #[case] end_ms: i64,
    ) {
        let partition = Partition::containing(dataset, end_ms - 1).unwrap();
        let next = Partition::containing(dataset, partition.end_ms()).unwrap();

        assert_eq!(partition.start_ms(), start_ms);
        assert_eq!(partition.end_ms(), end_ms);
        assert_eq!(
            partition.window(),
            TimeWindow {
                start_ms,
                end_ms: end_ms - 1
            }
        );
        assert_eq!(next.start_ms(), end_ms);
    }

    #[rstest]
    #[case(HOUR_START_MS + 1..HOUR_START_MS + 2, 1)]
    #[case(HOUR_START_MS..HOUR_START_MS + 2 * HOUR_MS, 2)]
    #[case(HOUR_START_MS + HOUR_MS - 1..HOUR_START_MS + 2 * HOUR_MS + 1, 3)]
    #[case(HOUR_START_MS..HOUR_START_MS, 0)]
    fn test_covering_lists_each_overlapping_partition(
        #[case] window: Range<i64>,
        #[case] count: usize,
    ) {
        let partitions = Partition::covering(Dataset::L4Diffs, &window).unwrap();

        let starts: Vec<i64> = partitions.iter().map(Partition::start_ms).collect();
        let expected: Vec<i64> = (0..count as i64)
            .map(|hour| HOUR_START_MS + hour * HOUR_MS)
            .collect();
        assert_eq!(starts, expected);
    }

    #[rstest]
    fn test_times_before_the_epoch_floor_downwards() {
        let partition = Partition::containing(Dataset::L4Diffs, -1).unwrap();

        assert_eq!(partition.start_ms(), -HOUR_MS);
    }

    #[rstest]
    fn test_unrepresentable_time_is_rejected() {
        let result = Partition::containing(Dataset::Trades, i64::MAX);

        assert!(matches!(result, Err(Error::InvalidTime(i64::MAX))));
    }

    #[rstest]
    #[case("")]
    #[case("BTC/USD")]
    #[case("../BTC")]
    #[case("xyz:XYZ100")]
    fn test_symbol_unsafe_as_a_directory_is_rejected(#[case] symbol: &str) {
        let result = Instrument::new(symbol);

        assert!(matches!(result, Err(Error::InvalidSymbol(rejected)) if rejected == symbol));
    }
}
