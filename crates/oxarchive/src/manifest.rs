//! Manifests of downloaded data files.
//!
//! A manifest is a JSON Lines file with one [`Entry`] per data file, sorted by path. An entry
//! records only what any correct download of the same vendor data reproduces: the rows, their
//! coverage and their content digest, never how the file was encoded or fetched.

use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{self, Write},
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

use crate::{
    client::API_VERSION,
    error::Error,
    layout::{Instrument, Partition},
    writer::{FileSummary, tmp_path},
};

/// The vendor data a file holds: one dataset of one symbol over one partition window.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Source {
    /// Dataset directory under the instrument, such as `l4_book/diffs`.
    pub dataset: String,
    /// Venue symbol.
    pub symbol: String,
    /// First millisecond of the partition.
    pub start_ms: i64,
    /// Last millisecond of the partition, inclusive.
    pub end_ms: i64,
    /// Value of the `0xArchive-Version` header the data was served under.
    pub api_version: String,
}

impl Source {
    /// Returns the source of the data file of `partition`.
    #[must_use]
    pub fn new(partition: Partition, instrument: &Instrument) -> Self {
        let window = partition.window();
        Self {
            dataset: partition.dataset().dir().to_owned(),
            symbol: instrument.symbol().to_owned(),
            start_ms: window.start_ms,
            end_ms: window.end_ms,
            api_version: API_VERSION.to_owned(),
        }
    }
}

/// One data file: what it holds and how to verify it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    /// Path of the data file relative to the data root, with `/` separators.
    pub path: String,
    /// Number of Parquet rows.
    pub rows: u64,
    /// Earliest and latest record time in Unix milliseconds; `None` for an empty file.
    pub ts_ms_range: Option<(i64, i64)>,
    /// Lowest and highest block number, for datasets that carry one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_range: Option<(u64, u64)>,
    /// SHA-256 of the rows as [`crate::content`] encodes them, as lowercase hexadecimal.
    pub content_sha256: String,
    /// Vendor data the file holds.
    pub source: Source,
}

impl Entry {
    /// Creates the entry of the finished data file of `partition`.
    #[must_use]
    pub fn new(partition: Partition, instrument: &Instrument, file: FileSummary) -> Self {
        Self {
            path: partition.data_path(instrument),
            rows: file.rows,
            ts_ms_range: file.ts_ms_range,
            block_range: file.block_range,
            content_sha256: file.content_sha256,
            source: Source::new(partition, instrument),
        }
    }
}

/// The entries of one manifest file, keyed by data file path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Manifest {
    path: PathBuf,
    entries: BTreeMap<String, Entry>,
}

impl Manifest {
    /// Reads the manifest at `path`; a missing file is an empty manifest.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read or a line is not a valid entry.
    pub fn load(path: &Path) -> Result<Self, Error> {
        let content = match fs::read_to_string(path) {
            Ok(content) => content,
            Err(e) if e.kind() == io::ErrorKind::NotFound => String::new(),
            Err(e) => return Err(Error::io(path)(e)),
        };
        let mut entries = BTreeMap::new();
        for (index, line) in content.lines().enumerate() {
            let entry: Entry = serde_json::from_str(line).map_err(|source| Error::Manifest {
                path: path.to_owned(),
                line: index + 1,
                source,
            })?;
            entries.insert(entry.path.clone(), entry);
        }
        Ok(Self {
            path: path.to_owned(),
            entries,
        })
    }

    /// Returns the entry of the data file at `data_path`, relative to the data root.
    #[must_use]
    pub fn get(&self, data_path: &str) -> Option<&Entry> {
        self.entries.get(data_path)
    }

    /// Returns the entries in path order.
    pub fn entries(&self) -> impl Iterator<Item = &Entry> {
        self.entries.values()
    }

    /// Adds `entry`, replacing the entry of the same data file.
    pub fn insert(&mut self, entry: Entry) {
        self.entries.insert(entry.path.clone(), entry);
    }

    /// Writes the manifest back to its file, creating parent directories.
    ///
    /// The content goes to a temporary file that then replaces the manifest, so an interrupted
    /// save leaves the previous manifest intact.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be written or moved.
    pub fn save(&self) -> Result<(), Error> {
        let mut content = String::new();
        for (index, entry) in self.entries.values().enumerate() {
            let line = serde_json::to_string(entry).map_err(|source| Error::Manifest {
                path: self.path.clone(),
                line: index + 1,
                source,
            })?;
            content.push_str(&line);
            content.push('\n');
        }
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent).map_err(Error::io(parent))?;
        }
        let tmp_path = tmp_path(&self.path);
        let mut file = File::create(&tmp_path).map_err(Error::io(&tmp_path))?;
        file.write_all(content.as_bytes())
            .and_then(|()| file.sync_all())
            .map_err(Error::io(&tmp_path))?;
        drop(file);
        fs::rename(&tmp_path, &self.path).map_err(Error::io(&self.path))
    }
}

#[cfg(test)]
mod tests {
    use rstest::{fixture, rstest};
    use tempfile::TempDir;

    use super::*;
    use crate::layout::Dataset;

    const DIFFS_LINE: &str = concat!(
        r#"{"path":"0xarchive/hyperliquid/perp/BTC-USD/l4_book/diffs/2026-11-10/15.parquet","#,
        r#""rows":4,"ts_ms_range":[1794322800020,1794322800999],"#,
        r#""block_range":[1216267659,1216267700],"content_sha256":"ab12","#,
        r#""source":{"dataset":"l4_book/diffs","symbol":"BTC","#,
        r#""start_ms":1794322800000,"end_ms":1794326399999,"api_version":"2026-10-01"}}"#,
    );

    #[fixture]
    fn dir() -> TempDir {
        tempfile::tempdir().unwrap()
    }

    fn entry(hour: u32) -> Entry {
        let start_ms = 1_794_268_800_000 + i64::from(hour) * 3_600_000;
        let partition = Partition::containing(Dataset::L4Diffs, start_ms).unwrap();
        Entry::new(
            partition,
            &Instrument::new("BTC").unwrap(),
            FileSummary {
                content_sha256: "ab12".to_owned(),
                rows: 4,
                ts_ms_range: Some((start_ms + 20, start_ms + 999)),
                block_range: Some((1_216_267_659, 1_216_267_700)),
            },
        )
    }

    #[rstest]
    fn test_entry_serializes_to_one_stable_line(dir: TempDir) {
        let path = dir.path().join("l4_book/diffs/2026-11.jsonl");
        let mut manifest = Manifest::load(&path).unwrap();
        manifest.insert(entry(15));

        manifest.save().unwrap();

        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            format!("{DIFFS_LINE}\n")
        );
    }

    #[rstest]
    fn test_saved_manifest_loads_back_equal(dir: TempDir) {
        let path = dir.path().join("2026-11.jsonl");
        let mut manifest = Manifest::load(&path).unwrap();
        manifest.insert(entry(15));
        manifest.insert(entry(3));
        manifest.save().unwrap();

        let loaded = Manifest::load(&path).unwrap();

        assert_eq!(loaded, manifest);
        assert_eq!(loaded.get(&entry(3).path), Some(&entry(3)));
        assert_eq!(loaded.get("missing.parquet"), None);
    }

    #[rstest]
    fn test_entries_are_sorted_by_path_whatever_the_insert_order(dir: TempDir) {
        let path = dir.path().join("2026-11.jsonl");
        let mut manifest = Manifest::load(&path).unwrap();
        for hour in [15, 3, 9] {
            manifest.insert(entry(hour));
        }

        manifest.save().unwrap();

        let hours: Vec<i64> = Manifest::load(&path)
            .unwrap()
            .entries()
            .map(|entry| (entry.source.start_ms - 1_794_268_800_000) / 3_600_000)
            .collect();
        assert_eq!(hours, [3, 9, 15]);
    }

    #[rstest]
    fn test_insert_replaces_the_entry_of_the_same_file(dir: TempDir) {
        let mut manifest = Manifest::load(&dir.path().join("2026-11.jsonl")).unwrap();
        manifest.insert(entry(15));
        let replacement = Entry {
            rows: 9,
            ..entry(15)
        };

        manifest.insert(replacement.clone());

        assert_eq!(manifest.entries().collect::<Vec<_>>(), [&replacement]);
    }

    #[rstest]
    fn test_empty_file_and_blockless_dataset_omit_ranges() {
        let trades = Entry {
            ts_ms_range: None,
            block_range: None,
            ..entry(0)
        };

        let line = serde_json::to_string(&trades).unwrap();

        assert!(line.contains(r#""ts_ms_range":null"#));
        assert!(!line.contains("block_range"));
        assert_eq!(serde_json::from_str::<Entry>(&line).unwrap(), trades);
    }

    #[rstest]
    fn test_save_leaves_no_temporary_file(dir: TempDir) {
        let path = dir.path().join("2026-11.jsonl");
        let mut manifest = Manifest::load(&path).unwrap();
        manifest.insert(entry(15));

        manifest.save().unwrap();

        let names: Vec<String> = fs::read_dir(dir.path())
            .unwrap()
            .map(|file| file.unwrap().file_name().into_string().unwrap())
            .collect();
        assert_eq!(names, ["2026-11.jsonl"]);
    }

    #[rstest]
    #[case("{\"path\":\"a.parquet\"}\n", 1)]
    #[case("not json\n", 1)]
    fn test_invalid_line_reports_file_and_line(
        dir: TempDir,
        #[case] tail: &str,
        #[case] offset: usize,
    ) {
        let path = dir.path().join("2026-11.jsonl");
        fs::write(&path, format!("{DIFFS_LINE}\n{tail}")).unwrap();

        let result = Manifest::load(&path);

        assert!(matches!(
            result,
            Err(Error::Manifest { path: reported, line, .. })
                if reported == path && line == 1 + offset
        ));
    }

    #[rstest]
    fn test_unknown_field_is_rejected(dir: TempDir) {
        let path = dir.path().join("2026-11.jsonl");
        let line = DIFFS_LINE.replacen('{', r#"{"note":"edited","#, 1);
        fs::write(&path, format!("{line}\n")).unwrap();

        let result = Manifest::load(&path);

        assert!(matches!(result, Err(Error::Manifest { line: 1, .. })));
    }
}
