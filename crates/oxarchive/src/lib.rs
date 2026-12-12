//! 0xArchive REST and WebSocket replay clients and Parquet store for Hyperliquid perpetual market data.

#![deny(unsafe_code)]
#![deny(missing_debug_implementations)]

pub mod client;
pub mod content;
pub mod credential;
pub mod error;
pub mod layout;
pub mod manifest;
pub mod models;
pub mod pull;
pub mod reader;
pub mod replay;
pub mod table;
pub mod verify;
pub mod writer;

pub use crate::{
    client::{Client, CreditStatus, Page, PageQuery, RetryPolicy, TimeWindow},
    credential::Credential,
    error::Error,
    layout::{Dataset, Instrument, Partition},
    manifest::{Entry, Manifest, Source},
    pull::{Budget, Plan, Replays, Store, Transfer},
    replay::Replayer,
    table::Table,
    writer::{FileSummary, TableWriter},
};
