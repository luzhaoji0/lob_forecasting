//! Content digest of a data file: the SHA-256 of its rows, independent of how the file encodes
//! them.
//!
//! Rows are hashed in stored order. Each row contributes its fields in the order of the columns
//! of its dataset. A field is one presence byte, `0` for a missing value and `1` otherwise,
//! followed for a present value by:
//!
//! - `int64` and `uint64`: 8 bytes, little-endian;
//! - `float64`: the 8 bytes of its IEEE 754 bit pattern, little-endian;
//! - `bool`: 1 byte, `0` or `1`;
//! - string: the length of its UTF-8 bytes as 8 bytes, little-endian, then those bytes.

use arrow_array::{
    Array, BooleanArray, Float64Array, Int64Array, StringArray, UInt64Array,
    cast::AsArray,
    types::{Float64Type, Int64Type, UInt64Type},
};
use arrow_schema::DataType;
use parquet::errors::ParquetError;
use sha2::{Digest, Sha256};

/// Bytes of encoded rows gathered before they are handed to the hash.
const FLUSH_BYTES: usize = 1 << 20;

/// Running digest of the rows of one data file.
#[derive(Debug, Default)]
pub(crate) struct ContentHasher {
    hasher: Sha256,
    buffer: Vec<u8>,
}

enum Values<'a> {
    I64(&'a Int64Array),
    U64(&'a UInt64Array),
    F64(&'a Float64Array),
    Bool(&'a BooleanArray),
    Str(&'a StringArray),
}

impl<'a> Values<'a> {
    fn of(column: &'a dyn Array) -> Result<Self, ParquetError> {
        Ok(match column.data_type() {
            DataType::Int64 => Self::I64(column.as_primitive::<Int64Type>()),
            DataType::UInt64 => Self::U64(column.as_primitive::<UInt64Type>()),
            DataType::Float64 => Self::F64(column.as_primitive::<Float64Type>()),
            DataType::Boolean => Self::Bool(column.as_boolean()),
            DataType::Utf8 => Self::Str(column.as_string::<i32>()),
            other => {
                return Err(ParquetError::General(format!(
                    "a column of type {other} has no content encoding"
                )));
            }
        })
    }
}

impl ContentHasher {
    /// Adds the rows of `columns`, given in the column order of the dataset and all of one
    /// length.
    pub(crate) fn update(&mut self, columns: &[&dyn Array]) -> Result<(), ParquetError> {
        let values = columns
            .iter()
            .map(|column| Values::of(*column))
            .collect::<Result<Vec<_>, _>>()?;
        let rows = columns.first().map_or(0, |column| column.len());
        for row in 0..rows {
            for (column, values) in columns.iter().zip(&values) {
                if column.is_null(row) {
                    self.buffer.push(0);
                    continue;
                }
                self.buffer.push(1);
                match values {
                    Values::I64(array) => self.buffer.extend(array.value(row).to_le_bytes()),
                    Values::U64(array) => self.buffer.extend(array.value(row).to_le_bytes()),
                    Values::F64(array) => {
                        self.buffer.extend(array.value(row).to_bits().to_le_bytes());
                    }
                    Values::Bool(array) => self.buffer.push(u8::from(array.value(row))),
                    Values::Str(array) => {
                        let bytes = array.value(row).as_bytes();
                        self.buffer.extend((bytes.len() as u64).to_le_bytes());
                        self.buffer.extend(bytes);
                    }
                }
            }
            if self.buffer.len() >= FLUSH_BYTES {
                self.hasher.update(&self.buffer);
                self.buffer.clear();
            }
        }
        Ok(())
    }

    /// Returns the digest of every row added, as lowercase hexadecimal.
    pub(crate) fn finish(mut self) -> String {
        self.hasher.update(&self.buffer);
        self.hasher
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::ArrayRef;
    use rstest::rstest;

    use super::*;

    fn digest(batches: &[Vec<ArrayRef>]) -> String {
        let mut hasher = ContentHasher::default();
        for columns in batches {
            let columns: Vec<&dyn Array> = columns.iter().map(AsRef::as_ref).collect();
            hasher.update(&columns).unwrap();
        }
        hasher.finish()
    }

    fn columns(ids: &[u64], prices: &[Option<f64>], sides: &[&str]) -> Vec<ArrayRef> {
        vec![
            Arc::new(UInt64Array::from(ids.to_vec())),
            Arc::new(Float64Array::from(prices.to_vec())),
            Arc::new(StringArray::from(sides.to_vec())),
        ]
    }

    #[rstest]
    fn test_digest_follows_the_documented_encoding() {
        let batch = columns(&[7], &[None], &["B"]);

        let mut expected = Sha256::new();
        expected.update([1, 7, 0, 0, 0, 0, 0, 0, 0]);
        expected.update([0]);
        expected.update([1, 1, 0, 0, 0, 0, 0, 0, 0, b'B']);
        let expected: String = expected
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        assert_eq!(digest(&[batch]), expected);
    }

    #[rstest]
    fn test_digest_does_not_depend_on_how_rows_are_batched() {
        let whole = columns(&[1, 2, 3], &[Some(1.5), None, Some(-0.0)], &["A", "B", "A"]);
        let first = columns(&[1], &[Some(1.5)], &["A"]);
        let rest = columns(&[2, 3], &[None, Some(-0.0)], &["B", "A"]);

        assert_eq!(digest(&[whole]), digest(&[first, rest]));
    }

    #[rstest]
    #[case(columns(&[1, 2], &[Some(1.5), None], &["A", "C"]))]
    #[case(columns(&[1, 2], &[Some(1.5), Some(0.0)], &["A", "B"]))]
    #[case(columns(&[2, 1], &[None, Some(1.5)], &["B", "A"]))]
    #[case(columns(&[1], &[Some(1.5)], &["A"]))]
    fn test_any_changed_value_or_row_changes_the_digest(#[case] changed: Vec<ArrayRef>) {
        let original = columns(&[1, 2], &[Some(1.5), None], &["A", "B"]);

        assert_ne!(digest(&[original]), digest(&[changed]));
    }

    #[rstest]
    fn test_unsupported_column_type_is_an_error() {
        let column: ArrayRef = Arc::new(arrow_array::UInt32Array::from(vec![1]));

        let result = ContentHasher::default().update(&[column.as_ref()]);

        assert!(result.is_err());
    }
}
