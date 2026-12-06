//! Errors of the preprocessing library.

use std::{
    io,
    path::{Path, PathBuf},
};

/// Errors returned while reading specs and writing builds.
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

    /// A spec or build configuration file is not JSON of the expected shape.
    #[error("{}: {source}", .path.display())]
    Json {
        /// Spec or configuration file.
        path: PathBuf,
        /// Underlying JSON error.
        #[source]
        source: serde_json::Error,
    },

    /// A spec holds a value outside its allowed range.
    #[error("invalid spec: {0}")]
    InvalidSpec(String),

    /// The columns of an array cannot form a record layout.
    #[error("invalid columns: {0}")]
    InvalidColumns(String),

    /// A build directory holds the configuration of another build.
    #[error("{} holds the configuration of another build", .path.display())]
    BuildMismatch {
        /// Build directory.
        path: PathBuf,
    },

    /// A build directory was written with other column names or types than the build has now.
    #[error("{} was built with other columns", .path.display())]
    ColumnsChanged {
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

    pub(crate) fn json(path: &Path) -> impl FnOnce(serde_json::Error) -> Self {
        move |source| Self::Json {
            path: path.to_owned(),
            source,
        }
    }
}
