//! 0xArchive REST client for Hyperliquid perpetual market data.

#![deny(unsafe_code)]
#![deny(missing_debug_implementations)]

pub mod client;
pub mod credential;
pub mod error;
pub mod models;

pub use crate::{
    client::{Client, CreditStatus, Page, PageQuery, RetryPolicy, TimeWindow},
    credential::Credential,
    error::Error,
};
