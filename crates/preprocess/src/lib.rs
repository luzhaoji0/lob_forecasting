//! Builds model inputs and targets from stored market data.

#![deny(unsafe_code)]
#![deny(missing_debug_implementations)]

pub mod build;
pub mod config;
pub mod error;
mod events;
mod features;
pub mod npy;
pub mod store;
mod stream;
mod targets;

pub use crate::{
    build::{BuildReport, HourReport, Outcome, Request, Summary, run},
    config::{Category, Grid},
    error::Error,
    npy::{Column, Dtype, Records},
    store::{BuildStore, StoredBuild},
};
