//! Python bindings for the LOB forecasting Rust crates, built by maturin into
//! `lob_forecasting._lib`.

#![deny(unsafe_code)]

use pyo3::prelude::*;

/// Returns the version of the Rust workspace the extension was built from.
#[pyfunction]
fn rust_version() -> &'static str {
    lob_forecasting_core::VERSION
}

// The function name must match the last segment of `module-name` in
// `python/pyproject.toml`.
#[pymodule]
fn _lib(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rust_version, m)?)?;
    Ok(())
}
