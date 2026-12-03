//! Error type shared by the crate.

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
}
