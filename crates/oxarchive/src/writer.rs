//! Parquet data files, written whole or not at all.

use std::{
    ffi::OsString,
    fs::{self, File},
    io::{self, Read, Write},
    marker::PhantomData,
    path::{Path, PathBuf},
    sync::Arc,
};

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use parquet::{
    arrow::ArrowWriter,
    basic::{Compression, Encoding, ZstdLevel},
    errors::ParquetError,
    file::properties::WriterProperties,
    schema::types::ColumnPath,
};
use sha2::{Digest, Sha256};

use crate::{
    error::Error,
    table::{self, Column, Table},
};

/// Zstandard level of every data file.
pub const ZSTD_LEVEL: i32 = 9;

/// Bytes of a file read at a time while it is hashed.
const HASH_BUFFER_BYTES: usize = 1 << 20;

/// Size, digest and coverage of a finished data file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileSummary {
    /// SHA-256 of the file as lowercase hexadecimal.
    pub sha256: String,
    /// File size in bytes.
    pub bytes: u64,
    /// Number of Parquet rows.
    pub rows: u64,
    /// Earliest and latest record time in Unix milliseconds; `None` for an empty file.
    pub ts_ms_range: Option<(i64, i64)>,
    /// Lowest and highest block number; `None` for an empty file or a dataset without blocks.
    pub block_range: Option<(u64, u64)>,
}

/// Writes records of one type to one Parquet file.
///
/// Data goes to `<path>.tmp` and is moved to `path` by [`TableWriter::finish`], so a file at
/// `path` is always complete. A writer dropped before `finish` leaves only the temporary file.
#[derive(Debug)]
pub struct TableWriter<R> {
    writer: ArrowWriter<HashingWriter>,
    schema: SchemaRef,
    path: PathBuf,
    tmp_path: PathBuf,
    rows: u64,
    ts_ms_range: Option<(i64, i64)>,
    block_range: Option<(u64, u64)>,
    record: PhantomData<fn(R)>,
}

impl<R: Table> TableWriter<R> {
    /// Starts a data file that will appear at `path`, creating its parent directories.
    ///
    /// # Errors
    ///
    /// Returns an error if a directory or the temporary file cannot be created.
    pub fn create(path: &Path) -> Result<Self, Error> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(Error::io(parent))?;
        }
        let tmp_path = tmp_path(path);
        let file = File::create(&tmp_path).map_err(Error::io(&tmp_path))?;
        let layout = R::columns(&[]);
        let schema = Arc::new(table::schema(&layout));
        let writer = properties(&layout)
            .and_then(|properties| {
                ArrowWriter::try_new(HashingWriter::new(file), schema.clone(), Some(properties))
            })
            .map_err(Error::parquet(path))?;
        Ok(Self {
            writer,
            schema,
            path: path.to_owned(),
            tmp_path,
            rows: 0,
            ts_ms_range: None,
            block_range: None,
            record: PhantomData,
        })
    }

    /// Appends `records` in order.
    ///
    /// # Errors
    ///
    /// Returns an error if the records cannot be encoded or written.
    pub fn write(&mut self, records: &[R]) -> Result<(), Error> {
        let columns = R::columns(records)
            .into_iter()
            .map(|column| column.values)
            .collect();
        let batch = RecordBatch::try_new(self.schema.clone(), columns)
            .map_err(ParquetError::from)
            .map_err(Error::parquet(&self.path))?;
        self.writer
            .write(&batch)
            .map_err(Error::parquet(&self.path))?;
        self.rows += batch.num_rows() as u64;
        for record in records {
            widen(&mut self.ts_ms_range, record.ts_ms());
            if let Some(block_number) = record.block_number() {
                widen(&mut self.block_range, block_number);
            }
        }
        Ok(())
    }

    /// Completes the file, syncs it to disk and moves it to its final path, replacing any file
    /// already there.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be completed, synced or moved.
    pub fn finish(self) -> Result<FileSummary, Error> {
        let output = self
            .writer
            .into_inner()
            .map_err(Error::parquet(&self.path))?;
        output.file.sync_all().map_err(Error::io(&self.tmp_path))?;
        drop(output.file);
        fs::rename(&self.tmp_path, &self.path).map_err(Error::io(&self.path))?;
        Ok(FileSummary {
            sha256: hex(&output.hasher.finalize()),
            bytes: output.bytes,
            rows: self.rows,
            ts_ms_range: self.ts_ms_range,
            block_range: self.block_range,
        })
    }
}

pub(crate) fn tmp_path(path: &Path) -> PathBuf {
    let mut name = OsString::from(path);
    name.push(".tmp");
    PathBuf::from(name)
}

fn properties(layout: &[Column]) -> Result<WriterProperties, ParquetError> {
    let mut builder = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::try_new(ZSTD_LEVEL)?));
    for column in layout.iter().filter(|column| column.delta) {
        let path = ColumnPath::from(column.name);
        builder = builder
            .set_column_dictionary_enabled(path.clone(), false)
            .set_column_encoding(path, Encoding::DELTA_BINARY_PACKED);
    }
    Ok(builder.build())
}

fn widen<T: Copy + Ord>(range: &mut Option<(T, T)>, value: T) {
    *range = Some(match *range {
        Some((low, high)) => (low.min(value), high.max(value)),
        None => (value, value),
    });
}

pub(crate) fn sha256(file: &mut File) -> io::Result<String> {
    let mut hasher = Sha256::new();
    let mut buffer = vec![0; HASH_BUFFER_BYTES];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            return Ok(hex(&hasher.finalize()));
        }
        hasher.update(&buffer[..read]);
    }
}

fn hex(digest: &[u8]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[derive(Debug)]
struct HashingWriter {
    file: File,
    hasher: Sha256,
    bytes: u64,
}

impl HashingWriter {
    fn new(file: File) -> Self {
        Self {
            file,
            hasher: Sha256::new(),
            bytes: 0,
        }
    }
}

impl Write for HashingWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let written = self.file.write(buf)?;
        self.hasher.update(&buf[..written]);
        self.bytes += written as u64;
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::{
        Array,
        cast::AsArray,
        types::{Float64Type, Int64Type, UInt64Type},
    };
    use parquet::{
        arrow::arrow_reader::ParquetRecordBatchReaderBuilder, file::metadata::ParquetMetaData,
    };
    use rstest::{fixture, rstest};
    use tempfile::TempDir;

    use super::*;
    use crate::models::{FundingRate, L4Checkpoint, L4Diff, Trade, testing::rows};

    #[fixture]
    fn dir() -> TempDir {
        tempfile::tempdir().unwrap()
    }

    fn diffs() -> Vec<L4Diff> {
        rows(include_str!("../test_data/l4_diffs_page.json"))
    }

    fn read(path: &Path) -> (RecordBatch, ParquetMetaData) {
        let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(path).unwrap()).unwrap();
        let metadata = builder.metadata().as_ref().clone();
        let schema = builder.schema().clone();
        let batches: Vec<RecordBatch> = builder.build().unwrap().map(Result::unwrap).collect();
        let batch = match batches.as_slice() {
            [] => RecordBatch::new_empty(schema),
            [batch] => batch.clone(),
            _ => panic!("fixtures fit in one batch"),
        };
        (batch, metadata)
    }

    #[rstest]
    fn test_written_rows_read_back_in_order(dir: TempDir) {
        let path = dir.path().join("2026-11-10/15.parquet");
        let diffs = diffs();

        let mut writer = TableWriter::create(&path).unwrap();
        writer.write(&diffs[..1]).unwrap();
        writer.write(&diffs[1..]).unwrap();
        let summary = writer.finish().unwrap();

        let (batch, _) = read(&path);
        assert_eq!(summary.rows, 4);
        assert_eq!(batch.num_rows(), 4);
        let oid = batch
            .column_by_name("oid")
            .unwrap()
            .as_primitive::<UInt64Type>();
        let expected: Vec<u64> = diffs.iter().map(|diff| diff.oid).collect();
        assert_eq!(oid.values(), &expected[..]);
        let price = batch
            .column_by_name("price")
            .unwrap()
            .as_primitive::<Float64Type>();
        assert_eq!(price.values()[0], 74387.0);
        let new_size = batch
            .column_by_name("new_size")
            .unwrap()
            .as_primitive::<Float64Type>();
        assert!(new_size.is_null(2));
        let diff_type = batch
            .column_by_name("diff_type")
            .unwrap()
            .as_string::<i32>();
        assert_eq!(diff_type.value(2), "remove");
    }

    #[rstest]
    fn test_summary_matches_the_file_on_disk(dir: TempDir) {
        let path = dir.path().join("15.parquet");
        let diffs = diffs();

        let mut writer = TableWriter::create(&path).unwrap();
        writer.write(&diffs).unwrap();
        let summary = writer.finish().unwrap();

        let content = fs::read(&path).unwrap();
        assert_eq!(summary.sha256, hex(&Sha256::digest(&content)));
        assert_eq!(summary.sha256.len(), 64);
        assert_eq!(summary.bytes, content.len() as u64);
        assert_eq!(
            summary.ts_ms_range,
            Some((1_794_283_202_456, 1_794_322_800_020))
        );
        assert_eq!(summary.block_range, Some((1_215_719_114, 1_216_267_659)));
    }

    #[rstest]
    fn test_file_appears_only_on_finish(dir: TempDir) {
        let path = dir.path().join("15.parquet");
        let tmp = dir.path().join("15.parquet.tmp");

        let mut writer = TableWriter::create(&path).unwrap();
        writer.write(&diffs()).unwrap();
        let before = (path.exists(), tmp.exists());
        writer.finish().unwrap();

        assert_eq!(before, (false, true));
        assert_eq!((path.exists(), tmp.exists()), (true, false));
    }

    #[rstest]
    fn test_finish_replaces_an_existing_file(dir: TempDir) {
        let path = dir.path().join("15.parquet");
        fs::write(&path, b"stale").unwrap();

        let mut writer = TableWriter::create(&path).unwrap();
        writer.write(&diffs()).unwrap();
        let summary = writer.finish().unwrap();

        assert_eq!(fs::metadata(&path).unwrap().len(), summary.bytes);
        assert_eq!(read(&path).0.num_rows(), 4);
    }

    #[rstest]
    fn test_empty_file_keeps_the_schema(dir: TempDir) {
        let path = dir.path().join("2026-11-10.parquet");

        let summary = TableWriter::<Trade>::create(&path)
            .unwrap()
            .finish()
            .unwrap();

        let (batch, _) = read(&path);
        assert_eq!(
            (summary.rows, summary.ts_ms_range, summary.block_range),
            (0, None, None)
        );
        assert_eq!(batch.num_rows(), 0);
        assert_eq!(batch.num_columns(), 27);
    }

    #[rstest]
    fn test_columns_are_zstd_with_delta_encoded_keys(dir: TempDir) {
        let path = dir.path().join("15.parquet");

        let mut writer = TableWriter::create(&path).unwrap();
        writer.write(&diffs()).unwrap();
        writer.finish().unwrap();

        let (_, metadata) = read(&path);
        let row_group = metadata.row_group(0);
        let column = |name: &str| {
            row_group
                .columns()
                .iter()
                .find(|column| column.column_path().string() == name)
                .unwrap()
        };
        assert!(
            row_group
                .columns()
                .iter()
                .all(|column| matches!(column.compression(), Compression::ZSTD(_)))
        );
        for name in ["ts_ms", "block_number", "seq", "oid"] {
            let encodings: Vec<Encoding> = column(name).encodings().collect();
            assert!(encodings.contains(&Encoding::DELTA_BINARY_PACKED), "{name}");
            assert!(!encodings.contains(&Encoding::RLE_DICTIONARY), "{name}");
        }
        assert!(
            column("side")
                .encodings()
                .any(|encoding| encoding == Encoding::RLE_DICTIONARY)
        );
    }

    #[rstest]
    fn test_checkpoint_file_has_one_row_per_order(dir: TempDir) {
        let path = dir.path().join("15.parquet");
        let books: Vec<L4Checkpoint> = rows(include_str!("../test_data/l4_checkpoint_page.json"));

        let mut writer = TableWriter::create(&path).unwrap();
        writer.write(&books).unwrap();
        let summary = writer.finish().unwrap();

        let (batch, _) = read(&path);
        assert_eq!(summary.rows, 4);
        assert_eq!(
            summary.ts_ms_range,
            Some((1_794_322_895_730, 1_794_322_895_730))
        );
        assert_eq!(summary.block_range, Some((1_216_268_997, 1_216_268_997)));
        let queued = batch
            .column_by_name("queued_ts_ms")
            .unwrap()
            .as_primitive::<Int64Type>();
        assert_eq!(queued.values()[0], books[0].bids[0].queued_ts_ms);
    }

    #[rstest]
    fn test_dataset_without_blocks_has_no_block_range(dir: TempDir) {
        let path = dir.path().join("2026-11-10.parquet");
        let rates: Vec<FundingRate> = rows(include_str!("../test_data/funding_page.json"));

        let mut writer = TableWriter::create(&path).unwrap();
        writer.write(&rates).unwrap();
        let summary = writer.finish().unwrap();

        assert_eq!(summary.block_range, None);
        assert_eq!(summary.ts_ms_range, Some((rates[0].ts_ms, rates[1].ts_ms)));
    }

    #[rstest]
    fn test_unwritable_location_reports_the_path(dir: TempDir) {
        let blocker = dir.path().join("blocker");
        fs::write(&blocker, b"").unwrap();

        let result = TableWriter::<L4Diff>::create(&blocker.join("15.parquet"));

        assert!(matches!(result, Err(Error::Io { path, .. }) if path == blocker));
    }
}
