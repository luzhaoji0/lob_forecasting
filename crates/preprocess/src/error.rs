//! Errors of the preprocessing library.

use std::{
    io,
    path::{Path, PathBuf},
};

/// Errors returned while reading stored data and writing builds.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A file or directory could not be read, written, moved or removed.
    #[error("{}: {source}", .path.display())]
    Io {
        /// File or directory.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: io::Error,
    },

    /// Stored vendor data could not be read.
    #[error(transparent)]
    Source(#[from] lob_forecasting_oxarchive::Error),

    /// A stored checkpoint does not describe a book.
    #[error("{}: {source}", .path.display())]
    Checkpoint {
        /// Checkpoint file.
        path: PathBuf,
        /// Why the book refused an order of the checkpoint.
        #[source]
        source: lob_forecasting_core::l4_book::BookError,
    },

    /// The tick of a build is not a positive finite number.
    #[error("tick must be a positive number, not {0}")]
    InvalidTick(f64),

    /// The columns of an array cannot form a record layout.
    #[error("invalid columns: {0}")]
    InvalidColumns(String),

    /// The `config.json` of a build directory is not the one its build writes.
    #[error("{} holds another config.json than its build", .path.display())]
    BuildMismatch {
        /// Build directory.
        path: PathBuf,
    },
}

impl Error {
    pub(crate) fn io(path: &Path) -> impl FnOnce(io::Error) -> Self {
        move |source| Self::Io {
            path: path.to_owned(),
            source,
        }
    }
}
