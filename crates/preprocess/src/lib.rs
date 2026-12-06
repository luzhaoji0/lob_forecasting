//! Builds model inputs and targets from stored market data.

#![deny(unsafe_code)]
#![deny(missing_debug_implementations)]

pub mod error;
pub mod npy;
pub mod spec;
pub mod store;

pub use crate::{
    error::Error,
    npy::{Column, Dtype, Records},
    spec::{Build, Category, Definition, Grid, Spec},
    store::{BuildStore, Config, StoredBuild},
};
