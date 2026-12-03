//! API key handling.

use std::fmt;

use crate::error::Error;

/// Environment variable that holds the 0xArchive API key.
pub const API_KEY_ENV: &str = "OXARCHIVE_API_KEY";

/// A 0xArchive API key that never appears in `Debug` output.
#[derive(Clone)]
pub struct Credential {
    api_key: Box<str>,
}

impl Credential {
    /// Creates a credential from an API key, ignoring surrounding whitespace.
    ///
    /// # Errors
    ///
    /// Returns an error if `api_key` is empty.
    pub fn new(api_key: &str) -> Result<Self, Error> {
        let api_key = api_key.trim();
        if api_key.is_empty() {
            return Err(Error::MissingCredential(API_KEY_ENV));
        }
        Ok(Self {
            api_key: api_key.into(),
        })
    }

    /// Reads the API key from the [`API_KEY_ENV`] environment variable.
    ///
    /// # Errors
    ///
    /// Returns an error if the variable is unset, empty or not valid Unicode.
    pub fn from_env() -> Result<Self, Error> {
        let api_key =
            std::env::var(API_KEY_ENV).map_err(|_| Error::MissingCredential(API_KEY_ENV))?;
        Self::new(&api_key)
    }

    pub(crate) fn expose(&self) -> &str {
        &self.api_key
    }
}

impl fmt::Debug for Credential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Credential(<redacted>)")
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[rstest]
    fn test_debug_output_is_redacted() {
        let credential = Credential::new("0xa_test_key").unwrap();

        assert_eq!(format!("{credential:?}"), "Credential(<redacted>)");
    }

    #[rstest]
    fn test_surrounding_whitespace_is_ignored() {
        let credential = Credential::new(" 0xa_test_key\n").unwrap();

        assert_eq!(credential.expose(), "0xa_test_key");
    }

    #[rstest]
    #[case("")]
    #[case("  \n")]
    fn test_empty_key_is_rejected(#[case] api_key: &str) {
        let result = Credential::new(api_key);

        assert!(matches!(result, Err(Error::MissingCredential(API_KEY_ENV))));
    }
}
