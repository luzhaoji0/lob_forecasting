//! Builds model inputs and targets from stored market data.

#![deny(unsafe_code)]
#![deny(missing_debug_implementations)]

pub mod build;
pub mod error;
mod events;
pub mod npy;
pub mod spec;
pub mod store;
mod stream;

pub use crate::{
    build::{HourReport, Outcome, Request, Summary, run},
    error::Error,
    npy::{Column, Dtype, Records},
    spec::{Build, Category, Definition, Grid, Spec},
    store::{BuildStore, Config, StoredBuild},
};
