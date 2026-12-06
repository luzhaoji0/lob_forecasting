//! Build directories: `<root>/<category>/<hash>/` with a `config.json` and one array per hour.

use std::{
    ffi::OsString,
    fs::{self, File},
    io::{self, BufWriter, Write},
    path::{Path, PathBuf},
};

use chrono::{DateTime, SecondsFormat, Timelike, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    error::Error,
    npy::{Column, Records},
    spec::{Build, Category, HASH_CHARS},
};

const CONFIG_FILE: &str = "config.json";

/// Content of the `config.json` of a build directory.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// What defines the arrays; its hash names the directory.
    pub build: Value,
    /// Columns of every array in the directory.
    pub columns: Vec<Column>,
    /// Revision of the code that created the directory, when known.
    pub code_revision: Option<String>,
    /// Creation time of the directory, RFC 3339 in UTC.
    pub created_utc: String,
}

/// A build directory found on disk.
#[derive(Clone, Debug, PartialEq)]
pub struct StoredBuild {
    /// Name of the directory.
    pub hash: String,
    /// Its configuration.
    pub config: Config,
    created: DateTime<Utc>,
}

/// The directory tree that holds every build.
#[derive(Clone, Debug)]
pub struct BuildStore {
    root: PathBuf,
}

impl BuildStore {
    /// Creates a store rooted at `root`.
    #[must_use]
    pub fn new(root: &Path) -> Self {
        Self {
            root: root.to_owned(),
        }
    }

    /// Returns the directory of `build`, whether or not it exists.
    #[must_use]
    pub fn dir(&self, build: &Build) -> PathBuf {
        self.category_dir(build.category()).join(build.hash())
    }

    /// Returns the directory of `build`, created with its configuration if it does not exist.
    ///
    /// An existing directory keeps its configuration, including its creation time.
    ///
    /// # Errors
    ///
    /// Returns an error if the directory holds the configuration of another build, was built
    /// with other column names or types than `columns`, or cannot be read or written.
    pub fn open(
        &self,
        build: &Build,
        columns: &[Column],
        code_revision: Option<&str>,
        now: DateTime<Utc>,
    ) -> Result<PathBuf, Error> {
        let dir = self.dir(build);
        let config_path = dir.join(CONFIG_FILE);
        if let Some(stored) = read_config(&config_path)? {
            if stored.build != *build.content() {
                return Err(Error::BuildMismatch { path: dir });
            }
            let layout = |columns: &[Column]| -> Vec<_> {
                let layout = columns.iter().map(|c| (c.name.clone(), c.dtype));
                layout.collect()
            };
            if layout(&stored.columns) != layout(columns) {
                return Err(Error::ColumnsChanged { path: dir });
            }
            return Ok(dir);
        }
        let config = Config {
            build: build.content().clone(),
            columns: columns.to_vec(),
            code_revision: code_revision.map(str::to_owned),
            created_utc: now.to_rfc3339_opts(SecondsFormat::Millis, true),
        };
        let mut text = serde_json::to_string_pretty(&config).map_err(Error::json(&config_path))?;
        text.push('\n');
        write_atomically(&config_path, |file| file.write_all(text.as_bytes()))?;
        Ok(dir)
    }

    /// Returns the builds of `category`, oldest first.
    ///
    /// A build is a directory named by 8 hexadecimal characters that holds a readable
    /// `config.json`; anything else in the category directory is left out.
    ///
    /// # Errors
    ///
    /// Returns an error if the category directory cannot be listed.
    pub fn list(&self, category: Category) -> Result<Vec<StoredBuild>, Error> {
        let dir = self.category_dir(category);
        let entries = match fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(Error::io(&dir)(e)),
        };
        let mut builds = Vec::new();
        for entry in entries {
            let entry = entry.map_err(Error::io(&dir))?;
            let Ok(hash) = entry.file_name().into_string() else {
                continue;
            };
            let named_by_hash = hash.len() == HASH_CHARS
                && hash
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));

            // `DirEntry::file_type` does not follow symbolic links
            let is_dir = entry.file_type().is_ok_and(|kind| kind.is_dir());
            if !(named_by_hash && is_dir) {
                continue;
            }
            let Ok(Some(config)) = read_config(&entry.path().join(CONFIG_FILE)) else {
                continue;
            };
            let Ok(created) = DateTime::parse_from_rfc3339(&config.created_utc) else {
                continue;
            };
            builds.push(StoredBuild {
                hash,
                config,
                created: created.to_utc(),
            });
        }
        builds.sort_by(|a, b| (a.created, &a.hash).cmp(&(b.created, &b.hash)));
        Ok(builds)
    }

    /// Removes the oldest builds of the category of `current` until at most `keep` remain, and
    /// returns the names of the removed directories. `current` itself is never removed.
    ///
    /// # Errors
    ///
    /// Returns an error if the category directory cannot be listed or a build cannot be
    /// removed.
    pub fn evict(&self, current: &Build, keep: usize) -> Result<Vec<String>, Error> {
        let category_dir = self.category_dir(current.category());
        let builds = self.list(current.category())?;
        let excess = builds.len().saturating_sub(keep);
        let current = current.hash();
        let mut removed = Vec::new();
        for build in builds
            .into_iter()
            .filter(|build| build.hash != current)
            .take(excess)
        {
            let dir = category_dir.join(&build.hash);
            fs::remove_dir_all(&dir).map_err(Error::io(&dir))?;
            removed.push(build.hash);
        }
        Ok(removed)
    }

    /// Removes the directory of `build` with everything in it, if it exists.
    ///
    /// # Errors
    ///
    /// Returns an error if the directory exists and cannot be removed.
    pub fn remove(&self, build: &Build) -> Result<(), Error> {
        let dir = self.dir(build);
        match fs::remove_dir_all(&dir) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => Err(Error::io(&dir)(e)),
            _ => Ok(()),
        }
    }

    fn category_dir(&self, category: Category) -> PathBuf {
        self.root.join(category.as_str())
    }
}

/// Returns the path of the array of the hour that contains `time` in the build directory
/// `dir`: `<YYYY-MM-DD>/<HH>.npy`, in UTC.
#[must_use]
pub fn hour_path(dir: &Path, time: DateTime<Utc>) -> PathBuf {
    dir.join(time.format("%Y-%m-%d").to_string())
        .join(format!("{:02}.npy", time.hour()))
}

/// Writes `records` as the `.npy` file at `path`, creating its directory.
///
/// The content goes to a temporary file that then takes the place of `path`, so a file at
/// `path` is always complete.
///
/// # Errors
///
/// Returns an error if the file cannot be written or moved.
pub fn save(records: &Records, path: &Path) -> Result<(), Error> {
    write_atomically(path, |file| {
        let mut writer = BufWriter::new(file);
        records.write_to(&mut writer)?;
        writer.flush()
    })
}

fn write_atomically(
    path: &Path,
    write: impl FnOnce(&mut File) -> io::Result<()>,
) -> Result<(), Error> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(Error::io(parent))?;
    }
    let mut tmp_name = OsString::from(path);
    tmp_name.push(".tmp");
    let tmp_path = PathBuf::from(tmp_name);
    let mut file = File::create(&tmp_path).map_err(Error::io(&tmp_path))?;
    write(&mut file)
        .and_then(|()| file.sync_all())
        .map_err(Error::io(&tmp_path))?;
    drop(file);
    fs::rename(&tmp_path, path).map_err(Error::io(path))
}

/// Reads the configuration file at `path`; `None` when the file does not exist.
fn read_config(path: &Path) -> Result<Option<Config>, Error> {
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(Error::io(path)(e)),
    };
    serde_json::from_str(&text)
        .map(Some)
        .map_err(Error::json(path))
}

#[cfg(test)]
mod tests {
    use chrono::TimeZone;
    use rstest::{fixture, rstest};
    use tempfile::TempDir;

    use super::*;
    use crate::{
        npy::Dtype,
        spec::testing::{SPEC, spec},
    };

    #[fixture]
    fn dir() -> TempDir {
        tempfile::tempdir().unwrap()
    }

    fn store(dir: &TempDir) -> BuildStore {
        BuildStore::new(&dir.path().join("processed"))
    }

    fn columns() -> Vec<Column> {
        vec![
            Column::new("spread", Dtype::F32, "best ask minus best bid"),
            Column::new("imbalance_5", Dtype::F32, "size imbalance over 5 levels"),
        ]
    }

    /// The features build of the test spec with its stride set to `stride`.
    fn features(stride: u32) -> Build {
        let text = SPEC.replace(r#""stride": 5"#, &format!(r#""stride": {stride}"#));
        spec(&text).unwrap().build(Category::Features)
    }

    fn at(hour: u32) -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 12, 5, hour, 30, 15).unwrap()
    }

    fn hashes(builds: &[StoredBuild]) -> Vec<&str> {
        builds.iter().map(|build| build.hash.as_str()).collect()
    }

    #[rstest]
    fn test_open_creates_the_directory_with_its_configuration(dir: TempDir) {
        let store = store(&dir);

        let opened = store
            .open(&features(5), &columns(), Some("d98ec5f"), at(8))
            .unwrap();

        assert_eq!(opened, dir.path().join("processed/features/f04e7ee5"));
        let config = fs::read_to_string(opened.join("config.json")).unwrap();
        let expected = r#"{
  "build": {
    "features": [
      {
        "name": "spread",
        "params": {}
      },
      {
        "name": "imbalance",
        "params": {
          "levels": 5
        }
      }
    ],
    "grid": {
      "max_depth_ticks": 20,
      "stride": 5
    },
    "source": "0xarchive/hyperliquid/perp/BTC-USD",
    "tick": 1.0
  },
  "columns": [
    {
      "name": "spread",
      "dtype": "f32",
      "description": "best ask minus best bid"
    },
    {
      "name": "imbalance_5",
      "dtype": "f32",
      "description": "size imbalance over 5 levels"
    }
  ],
  "code_revision": "d98ec5f",
  "created_utc": "2026-12-05T08:30:15.000Z"
}
"#;
        assert_eq!(config, expected);
        assert!(!opened.join("config.json.tmp").exists());
    }

    #[rstest]
    fn test_reopening_keeps_the_stored_configuration(dir: TempDir) {
        let store = store(&dir);
        let first = store.open(&features(5), &columns(), None, at(8)).unwrap();
        let mut reworded = columns();
        reworded[0].description = "spread in ticks".to_owned();

        let second = store
            .open(&features(5), &reworded, Some("420c081"), at(9))
            .unwrap();

        assert_eq!(second, first);
        let stored = &store.list(Category::Features).unwrap()[0].config;
        assert_eq!(stored.columns, columns());
        assert_eq!(stored.code_revision, None);
        assert_eq!(stored.created_utc, "2026-12-05T08:30:15.000Z");
    }

    #[rstest]
    #[case(Column::new("spread_ticks", Dtype::F32, ""))]
    #[case(Column::new("spread", Dtype::U32, ""))]
    fn test_directory_built_with_other_columns_is_refused(dir: TempDir, #[case] first: Column) {
        let store = store(&dir);
        let opened = store.open(&features(5), &columns(), None, at(8)).unwrap();
        let changed = vec![first, columns().remove(1)];

        let error = store.open(&features(5), &changed, None, at(9)).unwrap_err();

        assert!(matches!(error, Error::ColumnsChanged { path } if path == opened));
    }

    #[rstest]
    fn test_directory_holding_another_build_is_refused(dir: TempDir) {
        let store = store(&dir);
        let opened = store.open(&features(5), &columns(), None, at(8)).unwrap();
        let config_path = opened.join("config.json");
        let edited = fs::read_to_string(&config_path)
            .unwrap()
            .replace(r#""stride": 5"#, r#""stride": 6"#);
        fs::write(&config_path, edited).unwrap();

        let error = store
            .open(&features(5), &columns(), None, at(9))
            .unwrap_err();

        assert!(matches!(error, Error::BuildMismatch { path } if path == opened));
    }

    #[rstest]
    fn test_list_returns_builds_oldest_first_and_nothing_else(dir: TempDir) {
        let store = store(&dir);
        let category_dir = dir.path().join("processed/features");
        for (stride, hour) in [(1, 10), (2, 8), (3, 9)] {
            store
                .open(&features(stride), &columns(), None, at(hour))
                .unwrap();
        }
        fs::create_dir(category_dir.join("notes")).unwrap();
        fs::create_dir(category_dir.join("0123abcd")).unwrap();
        fs::create_dir(category_dir.join("ABCDEF01")).unwrap();
        fs::write(category_dir.join("89abcdef"), "not a directory").unwrap();
        fs::create_dir(category_dir.join("deadbeef")).unwrap();
        fs::write(category_dir.join("deadbeef/config.json"), "{}").unwrap();

        let builds = store.list(Category::Features).unwrap();

        let by_hour = |stride| features(stride).hash();
        assert_eq!(hashes(&builds), [by_hour(2), by_hour(3), by_hour(1)]);
        assert_eq!(store.list(Category::Events).unwrap(), []);
    }

    #[rstest]
    fn test_evict_removes_the_oldest_builds_beyond_the_limit(dir: TempDir) {
        let store = store(&dir);
        let category_dir = dir.path().join("processed/features");
        for stride in 1..=5 {
            store
                .open(&features(stride), &columns(), None, at(stride))
                .unwrap();
        }
        fs::create_dir(category_dir.join("notes")).unwrap();
        fs::create_dir(category_dir.join("0123abcd")).unwrap();

        let removed = store.evict(&features(5), 3).unwrap();

        assert_eq!(removed, [features(1).hash(), features(2).hash()]);
        let left = store.list(Category::Features).unwrap();
        assert_eq!(
            hashes(&left),
            [features(3).hash(), features(4).hash(), features(5).hash()]
        );
        assert!(category_dir.join("notes").is_dir());
        assert!(category_dir.join("0123abcd").is_dir());
    }

    #[rstest]
    fn test_evict_never_removes_the_current_build(dir: TempDir) {
        let store = store(&dir);
        for stride in 1..=4 {
            store
                .open(&features(stride), &columns(), None, at(stride))
                .unwrap();
        }

        let removed = store.evict(&features(1), 3).unwrap();
        let none = store.evict(&features(1), 3).unwrap();

        assert_eq!(removed, [features(2).hash()]);
        assert!(none.is_empty());
        let left = store.list(Category::Features).unwrap();
        assert_eq!(
            hashes(&left),
            [features(1).hash(), features(3).hash(), features(4).hash()]
        );
    }

    #[rstest]
    fn test_remove_deletes_the_build_and_tolerates_its_absence(dir: TempDir) {
        let store = store(&dir);
        let opened = store.open(&features(5), &columns(), None, at(8)).unwrap();
        fs::create_dir(opened.join("2026-11-05")).unwrap();
        fs::write(opened.join("2026-11-05/00.npy"), "rows").unwrap();
        store.open(&features(4), &columns(), None, at(9)).unwrap();

        store.remove(&features(5)).unwrap();
        store.remove(&features(5)).unwrap();

        assert!(!opened.exists());
        let left = store.list(Category::Features).unwrap();
        assert_eq!(hashes(&left), [features(4).hash()]);
    }

    #[rstest]
    fn test_hour_path_is_date_then_hour_in_utc(dir: TempDir) {
        let midnight = Utc.with_ymd_and_hms(2026, 11, 5, 0, 0, 0).unwrap();
        let late = Utc.with_ymd_and_hms(2026, 11, 5, 23, 59, 59).unwrap();

        let paths = [hour_path(dir.path(), midnight), hour_path(dir.path(), late)];

        assert_eq!(
            paths,
            [
                dir.path().join("2026-11-05/00.npy"),
                dir.path().join("2026-11-05/23.npy"),
            ]
        );
    }

    #[rstest]
    fn test_save_writes_the_array_and_leaves_no_temporary_file(dir: TempDir) {
        let mut records = Records::new(&columns()).unwrap();
        records.push(|row| {
            row.f32(1.0);
            row.f32(-0.25);
        });
        let path = hour_path(dir.path(), at(8));

        save(&records, &path).unwrap();
        records.push(|row| {
            row.f32(2.0);
            row.f32(0.5);
        });
        save(&records, &path).unwrap();

        let mut expected = Vec::new();
        records.write_to(&mut expected).unwrap();
        assert_eq!(fs::read(&path).unwrap(), expected);
        let names: Vec<_> = fs::read_dir(path.parent().unwrap())
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert_eq!(names, ["08.npy"]);
    }
}
