//! Arrays of fixed-size records, written as NumPy `.npy` files with a structured dtype.
//!
//! Format: <https://numpy.org/doc/stable/reference/generated/numpy.lib.format.html>

use std::{
    collections::HashSet,
    io::{self, Write},
};

use serde::{Deserialize, Serialize};

use crate::error::Error;

const MAGIC: &[u8] = b"\x93NUMPY\x01\x00";

/// The header of format version 1.0 stores its length in two bytes.
const MAX_HEADER_BYTES: usize = u16::MAX as usize;

/// Characters the header needs besides the field list: the dictionary keys, a row count of up
/// to 20 digits, and padding to a multiple of 64 bytes.
const HEADER_OVERHEAD_BYTES: usize = 160;

/// Element type of a column.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Dtype {
    /// Unsigned 8-bit integer.
    U8,
    /// Signed 8-bit integer.
    I8,
    /// Unsigned 32-bit integer.
    U32,
    /// 32-bit float.
    F32,
}

impl Dtype {
    /// Returns the NumPy type string, little-endian where byte order applies.
    const fn descr(self) -> &'static str {
        match self {
            Self::U8 => "|u1",
            Self::I8 => "|i1",
            Self::U32 => "<u4",
            Self::F32 => "<f4",
        }
    }
}

/// One named column of an array.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Column {
    /// Field name in the array: lowercase ASCII letters, digits and underscores.
    pub name: String,
    /// Element type.
    pub dtype: Dtype,
    /// Meaning and unit of the values.
    pub description: String,
}

impl Column {
    /// Creates a column.
    #[must_use]
    pub fn new(name: &str, dtype: Dtype, description: &str) -> Self {
        Self {
            name: name.to_owned(),
            dtype,
            description: description.to_owned(),
        }
    }
}

/// Rows of packed little-endian records, one value per column.
#[derive(Clone, Debug)]
pub struct Records {
    dtypes: Vec<Dtype>,
    fields: String,
    bytes: Vec<u8>,
    rows: usize,
}

impl Records {
    /// Creates an empty array with `columns`.
    ///
    /// # Errors
    ///
    /// Returns an error if there is no column, a name is empty, repeated or holds a character
    /// other than a lowercase ASCII letter, digit or underscore, or the columns do not fit the
    /// file header.
    pub fn new(columns: &[Column]) -> Result<Self, Error> {
        if columns.is_empty() {
            return Err(Error::InvalidColumns("an array needs a column".to_owned()));
        }
        let mut names = HashSet::new();
        let mut fields = Vec::new();
        for column in columns {
            let name = column.name.as_str();
            let plain = |c: char| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_';
            if name.is_empty() || !name.chars().all(plain) {
                let reason = format!("column name {name:?} is not lowercase letters, digits or _");
                return Err(Error::InvalidColumns(reason));
            }
            if !names.insert(name) {
                return Err(Error::InvalidColumns(format!("column {name} is repeated")));
            }
            fields.push(format!("('{name}', '{}')", column.dtype.descr()));
        }
        let fields = fields.join(", ");
        if fields.len() + HEADER_OVERHEAD_BYTES > MAX_HEADER_BYTES {
            let reason = format!("{} columns do not fit the file header", columns.len());
            return Err(Error::InvalidColumns(reason));
        }
        Ok(Self {
            dtypes: columns.iter().map(|column| column.dtype).collect(),
            fields,
            bytes: Vec::new(),
            rows: 0,
        })
    }

    /// Returns the number of rows.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Removes every row.
    pub fn clear(&mut self) {
        self.bytes.clear();
        self.rows = 0;
    }

    /// Appends one row; `fill` writes its values in column order.
    ///
    /// # Panics
    ///
    /// Panics if `fill` does not write exactly one value of the declared type per column.
    pub fn push(&mut self, fill: impl FnOnce(&mut Row<'_>)) {
        let mut row = Row {
            records: self,
            column: 0,
        };
        fill(&mut row);
        let written = row.column;
        assert!(
            written == self.dtypes.len(),
            "row has {written} values for {} columns",
            self.dtypes.len()
        );
        self.rows += 1;
    }

    /// Writes the array as a `.npy` file.
    ///
    /// # Errors
    ///
    /// Returns an error if `writer` fails.
    pub fn write_to(&self, mut writer: impl Write) -> io::Result<()> {
        let mut header = format!(
            "{{'descr': [{}], 'fortran_order': False, 'shape': ({},), }}",
            self.fields, self.rows
        );

        // The data starts at a multiple of 64 bytes, after a header that ends in a newline
        let unpadded = MAGIC.len() + 2 + header.len() + 1;
        header.push_str(&" ".repeat(unpadded.next_multiple_of(64) - unpadded));
        header.push('\n');
        let length = u16::try_from(header.len()).map_err(io::Error::other)?;

        writer.write_all(MAGIC)?;
        writer.write_all(&length.to_le_bytes())?;
        writer.write_all(header.as_bytes())?;
        writer.write_all(&self.bytes)
    }
}

/// The row being appended to a [`Records`].
#[derive(Debug)]
pub struct Row<'a> {
    records: &'a mut Records,
    column: usize,
}

impl Row<'_> {
    /// Writes the next value, of a `u8` column.
    ///
    /// # Panics
    ///
    /// Panics if the next column is not `u8`, or the row is already full.
    pub fn u8(&mut self, value: u8) {
        self.put(Dtype::U8, &[value]);
    }

    /// Writes the next value, of an `i8` column.
    ///
    /// # Panics
    ///
    /// Panics if the next column is not `i8`, or the row is already full.
    pub fn i8(&mut self, value: i8) {
        self.put(Dtype::I8, &value.to_le_bytes());
    }

    /// Writes the next value, of a `u32` column.
    ///
    /// # Panics
    ///
    /// Panics if the next column is not `u32`, or the row is already full.
    pub fn u32(&mut self, value: u32) {
        self.put(Dtype::U32, &value.to_le_bytes());
    }

    /// Writes the next value, of an `f32` column.
    ///
    /// # Panics
    ///
    /// Panics if the next column is not `f32`, or the row is already full.
    pub fn f32(&mut self, value: f32) {
        self.put(Dtype::F32, &value.to_le_bytes());
    }

    fn put(&mut self, dtype: Dtype, bytes: &[u8]) {
        let declared = self.records.dtypes.get(self.column).copied();
        assert!(
            declared == Some(dtype),
            "column {} is {declared:?}, not {dtype:?}",
            self.column
        );
        self.records.bytes.extend_from_slice(bytes);
        self.column += 1;
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    fn mixed() -> Records {
        Records::new(&[
            Column::new("row", Dtype::U32, "row number"),
            Column::new("kind", Dtype::U8, "event kind"),
            Column::new("side", Dtype::I8, "+1 bid, -1 ask"),
            Column::new("size", Dtype::F32, "size in BTC"),
        ])
        .unwrap()
    }

    fn file(records: &Records) -> Vec<u8> {
        let mut file = Vec::new();
        records.write_to(&mut file).unwrap();
        file
    }

    #[rstest]
    fn test_file_holds_header_then_packed_little_endian_rows() {
        let mut records = mixed();
        records.push(|row| {
            row.u32(258);
            row.u8(2);
            row.i8(-1);
            row.f32(0.5);
        });
        records.push(|row| {
            row.u32(u32::MAX);
            row.u8(0);
            row.i8(1);
            row.f32(-2.0);
        });

        let file = file(&records);

        let dictionary = "{'descr': [('row', '<u4'), ('kind', '|u1'), ('side', '|i1'), \
                          ('size', '<f4')], 'fortran_order': False, 'shape': (2,), }";
        let mut expected = b"\x93NUMPY\x01\x00\xb6\x00".to_vec();
        expected.extend_from_slice(dictionary.as_bytes());
        expected.extend_from_slice(" ".repeat(182 - 1 - dictionary.len()).as_bytes());
        expected.push(b'\n');
        expected.extend_from_slice(&[0x02, 0x01, 0x00, 0x00, 0x02, 0xff, 0x00, 0x00, 0x00, 0x3f]);
        expected.extend_from_slice(&[0xff, 0xff, 0xff, 0xff, 0x00, 0x01, 0x00, 0x00, 0x00, 0xc0]);
        assert_eq!(file, expected);
        assert_eq!(records.rows(), 2);
    }

    #[rstest]
    fn test_cleared_array_is_written_without_rows() {
        let mut records = mixed();
        let empty = file(&records);
        records.push(|row| {
            row.u32(1);
            row.u8(1);
            row.i8(1);
            row.f32(1.0);
        });

        records.clear();

        assert_eq!(records.rows(), 0);
        assert_eq!(file(&records), empty);
    }

    #[rstest]
    #[case(1)]
    #[case(3)]
    #[case(40)]
    fn test_data_starts_at_a_multiple_of_64_bytes(#[case] columns: usize) {
        let columns: Vec<Column> = (0..columns)
            .map(|index| Column::new(&format!("feature_{index}"), Dtype::F32, ""))
            .collect();
        let records = Records::new(&columns).unwrap();

        let file = file(&records);

        assert_eq!(file.len() % 64, 0);
        assert_eq!(file.last(), Some(&b'\n'));
        let length = usize::from(u16::from_le_bytes([file[8], file[9]]));
        assert_eq!(file.len(), 10 + length);
    }

    #[rstest]
    #[case(&[], "an array needs a column")]
    #[case(&["Size"], "column name \"Size\" is not lowercase letters, digits or _")]
    #[case(&[""], "column name \"\" is not lowercase letters, digits or _")]
    #[case(&["a'b"], "column name \"a'b\" is not lowercase letters, digits or _")]
    #[case(&["size", "kind", "size"], "column size is repeated")]
    fn test_columns_that_cannot_form_a_record_are_refused(
        #[case] names: &[&str],
        #[case] reason: &str,
    ) {
        let columns: Vec<Column> = names
            .iter()
            .map(|name| Column::new(name, Dtype::F32, ""))
            .collect();

        let error = Records::new(&columns).unwrap_err();

        assert_eq!(error.to_string(), format!("invalid columns: {reason}"));
    }

    #[rstest]
    fn test_columns_that_overflow_the_header_are_refused() {
        let columns: Vec<Column> = (0..3_000)
            .map(|index| Column::new(&format!("feature_{index}"), Dtype::F32, ""))
            .collect();

        let error = Records::new(&columns).unwrap_err();

        assert_eq!(
            error.to_string(),
            "invalid columns: 3000 columns do not fit the file header"
        );
    }

    #[rstest]
    #[should_panic(expected = "column 1 is Some(U8), not F32")]
    fn test_value_of_another_type_panics() {
        mixed().push(|row| {
            row.u32(1);
            row.f32(1.0);
        });
    }

    #[rstest]
    #[should_panic(expected = "row has 2 values for 4 columns")]
    fn test_short_row_panics() {
        mixed().push(|row| {
            row.u32(1);
            row.u8(1);
        });
    }

    #[rstest]
    #[should_panic(expected = "column 4 is None, not U8")]
    fn test_value_past_the_last_column_panics() {
        mixed().push(|row| {
            row.u32(1);
            row.u8(1);
            row.i8(1);
            row.f32(1.0);
            row.u8(1);
        });
    }

    #[rstest]
    fn test_dtypes_are_named_in_lowercase() {
        let names: Vec<String> = [Dtype::U8, Dtype::I8, Dtype::U32, Dtype::F32]
            .iter()
            .map(|dtype| serde_json::to_string(dtype).unwrap())
            .collect();

        assert_eq!(names, ["\"u8\"", "\"i8\"", "\"u32\"", "\"f32\""]);
    }
}
