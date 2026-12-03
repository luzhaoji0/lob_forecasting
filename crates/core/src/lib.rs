//! Shared Rust library for LOB forecasting.

#![deny(unsafe_code)]
#![deny(missing_debug_implementations)]

pub mod l4_book;

/// Version of the Rust workspace, as declared in the root `Cargo.toml`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[rstest]
    fn test_version_is_semver_triple() {
        assert_eq!(VERSION.split('.').count(), 3);
    }
}
