//! Error type shared by the crate.

use std::{
    io,
    path::{Path, PathBuf},
};

use parquet::errors::ParquetError;

/// Failure of the underlying HTTP transport before any response was read.
pub type TransportError = Box<dyn std::error::Error + Send + Sync>;

/// Errors returned by the 0xArchive client.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The API key environment variable is unset or empty.
    #[error("environment variable {0} is not set or is empty")]
    MissingCredential(&'static str),

    /// No HTTP response was received.
    #[error("transport failure: {0}")]
    Transport(#[source] TransportError),

    /// The API answered with an error status.
    #[error("{status} {code}: {message} (request {request_id})")]
    Api {
        /// HTTP status code.
        status: u16,
        /// Machine-readable `error_code` from the response body.
        code: String,
        /// Human-readable message from the response body.
        message: String,
        /// Request identifier to quote to vendor support.
        request_id: String,
    },

    /// The WebSocket server answered a replay with an error message.
    #[error("replay refused: {code}: {message}")]
    Replay {
        /// Machine-readable `error_code` of the message.
        code: String,
        /// Human-readable message.
        message: String,
    },

    /// The account has no credits left in the current period.
    #[error("monthly credits exhausted: {used} of {limit} used (request {request_id})")]
    InsufficientCredits {
        /// Credits used in the current period.
        used: u64,
        /// Credit allowance of the current period.
        limit: u64,
        /// Request identifier to quote to vendor support.
        request_id: String,
    },

    /// A retryable failure persisted through every attempt.
    #[error("gave up after {attempts} attempts: {last}")]
    RetriesExhausted {
        /// Number of attempts made.
        attempts: u32,
        /// Failure of the final attempt.
        #[source]
        last: Box<Self>,
    },

    /// A response body did not have the expected shape.
    #[error("cannot decode response from {path}: {source}")]
    Decode {
        /// Request path without the query string.
        path: String,
        /// Underlying JSON error, including line and column.
        #[source]
        source: serde_json::Error,
    },

    /// A well-formed response broke the paging contract.
    #[error("invalid response from {path}: {reason} (request {request_id})")]
    Protocol {
        /// Request path without the query string.
        path: String,
        /// Which rule the response broke.
        reason: &'static str,
        /// Request identifier to quote to vendor support.
        request_id: String,
    },

    /// A venue symbol cannot name a directory.
    #[error("symbol {0:?} is empty or has a character other than an ASCII letter or digit")]
    InvalidSymbol(String),

    /// A Unix millisecond timestamp is outside the range of representable dates.
    #[error("timestamp {0} ms is outside the supported range")]
    InvalidTime(i64),

    /// A file could not be read, written or moved.
    #[error("{}: {source}", .path.display())]
    Io {
        /// File or directory the operation failed on.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: io::Error,
    },

    /// A Parquet file could not be written, or does not hold what its dataset requires.
    #[error("Parquet file {}: {source}", .path.display())]
    Parquet {
        /// File being written or read.
        path: PathBuf,
        /// Underlying Parquet error.
        #[source]
        source: ParquetError,
    },

    /// A manifest line is not a valid entry.
    #[error("{}:{line}: invalid manifest entry: {source}", .path.display())]
    Manifest {
        /// Manifest file.
        path: PathBuf,
        /// One-based line number.
        line: usize,
        /// Underlying JSON error.
        #[source]
        source: serde_json::Error,
    },

    /// A pull window is empty or reaches past the present.
    #[error("invalid window {start_ms}..{end_ms} ms: {reason}")]
    InvalidWindow {
        /// First millisecond of the window.
        start_ms: i64,
        /// First millisecond after the window.
        end_ms: i64,
        /// Which rule the window broke.
        reason: &'static str,
    },

    /// The credit budget of a pull cannot cover the next page.
    #[error("credit cap of {cap} reached with {spent} spent")]
    CreditCapReached {
        /// Credits the run may spend.
        cap: u64,
        /// Credits billed or set aside when the page was refused.
        spent: u64,
    },
}

impl Error {
    pub(crate) fn io(path: &Path) -> impl FnOnce(io::Error) -> Self {
        move |source| Self::Io {
            path: path.to_owned(),
            source,
        }
    }

    pub(crate) fn parquet(path: &Path) -> impl FnOnce(ParquetError) -> Self {
        move |source| Self::Parquet {
            path: path.to_owned(),
            source,
        }
    }

    /// A Parquet file that can be read but does not hold what its dataset requires.
    pub(crate) fn invalid(path: &Path, reason: String) -> Self {
        Self::parquet(path)(ParquetError::General(reason))
    }
}
