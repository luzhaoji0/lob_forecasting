//! Build directories: `<root>/<category>/<hash>/` with a `config.json` and one array per hour.

use std::{
    ffi::OsString,
    fs::{self, File},
    io::{self, BufWriter, Write},
    path::{Path, PathBuf},
    time::SystemTime,
};

use chrono::{DateTime, Timelike, Utc};

use crate::{
    config::{self, Category, Config},
    error::Error,
    npy::Records,
};

const CONFIG_FILE: &str = "config.json";

/// A build directory found on disk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoredBuild {
    /// Name of the directory.
    pub hash: String,
    modified: SystemTime,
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

    /// Returns the directory of the build of `config`, whether or not it exists.
    pub(crate) fn dir(&self, config: &Config) -> PathBuf {
        self.category_dir(config.category()).join(config.hash())
    }

    /// Returns the directory of the build of `config`, created with its `config.json` if it
    /// does not exist.
    ///
    /// # Errors
    ///
    /// Returns an error if the directory holds another `config.json` than `config`, or cannot
    /// be read or written.
    pub(crate) fn open(&self, config: &Config) -> Result<PathBuf, Error> {
        let dir = self.dir(config);
        let path = dir.join(CONFIG_FILE);
        match fs::read(&path) {
            Ok(stored) if stored == config.text().as_bytes() => Ok(dir),
            Ok(_) => Err(Error::BuildMismatch { path: dir }),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                write_atomically(&path, |file| file.write_all(config.text().as_bytes()))?;
                Ok(dir)
            }
            Err(e) => Err(Error::io(&path)(e)),
        }
    }

    /// Returns the builds of `category`, oldest first by the modification time of their
    /// `config.json`.
    ///
    /// A build is a directory named by the hash of the `config.json` it holds; anything else
    /// in the category directory is left out.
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

            // `DirEntry::file_type` does not follow symbolic links
            if !entry.file_type().is_ok_and(|kind| kind.is_dir()) {
                continue;
            }
            let path = entry.path().join(CONFIG_FILE);
            let Ok(config) = fs::read_to_string(&path) else {
                continue;
            };
            let hash = config::hash(config.as_bytes());
            if entry.file_name().to_str() != Some(hash.as_str()) {
                continue;
            }
            let Ok(modified) = fs::metadata(&path).and_then(|file| file.modified()) else {
                continue;
            };
            builds.push(StoredBuild { hash, modified });
        }
        builds.sort_by(|a, b| (a.modified, &a.hash).cmp(&(b.modified, &b.hash)));
        Ok(builds)
    }

    /// Removes the oldest builds of the category of `current` until at most `keep` remain, and
    /// returns the names of the removed directories. The build of `current` is never removed.
    ///
    /// # Errors
    ///
    /// Returns an error if the category directory cannot be listed or a build cannot be
    /// removed.
    pub(crate) fn evict(&self, current: &Config, keep: usize) -> Result<Vec<String>, Error> {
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

    /// Removes the directory of the build of `config` with everything in it, if it exists.
    ///
    /// # Errors
    ///
    /// Returns an error if the directory exists and cannot be removed.
    pub(crate) fn remove(&self, config: &Config) -> Result<(), Error> {
        let dir = self.dir(config);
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

#[cfg(test)]
mod tests {
    use chrono::TimeZone;
    use rstest::{fixture, rstest};
    use tempfile::TempDir;

    use super::*;
    use crate::{
        config::testing::{self, SOURCE, grid},
        npy::{Column, Dtype},
    };

    #[fixture]
    fn dir() -> TempDir {
        tempfile::tempdir().unwrap()
    }

    fn store(dir: &TempDir) -> BuildStore {
        BuildStore::new(&dir.path().join("preprocessed"))
    }

    /// The configuration of a features build with `stride`.
    fn features(stride: u32) -> Config {
        let grid = grid(20, stride);
        Config::new(Category::Features, SOURCE, 1.0, grid, &testing::features())
    }

    fn at(hour: u32) -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 12, 5, hour, 30, 15).unwrap()
    }

    /// Opens the build of `config` and sets the modification time of its `config.json`.
    fn open_at(store: &BuildStore, config: &Config, hour: u32) -> PathBuf {
        let dir = store.open(config).unwrap();
        let file = File::options()
            .write(true)
            .open(dir.join("config.json"))
            .unwrap();
        file.set_modified(at(hour).into()).unwrap();
        dir
    }

    fn hashes(builds: &[StoredBuild]) -> Vec<&str> {
        builds.iter().map(|build| build.hash.as_str()).collect()
    }

    #[rstest]
    fn test_directory_is_named_by_the_hash_of_the_config_file_it_holds(dir: TempDir) {
        let store = store(&dir);
        let config = features(5);

        let opened = store.open(&config).unwrap();

        let named = dir.path().join("preprocessed/features").join(config.hash());
        assert_eq!(opened, named);
        assert_eq!(store.dir(&config), named);
        let file = fs::read_to_string(opened.join("config.json")).unwrap();
        assert_eq!(file, config.text());
        assert!(!opened.join("config.json.tmp").exists());
    }

    #[rstest]
    fn test_reopening_leaves_the_directory_as_it_is(dir: TempDir) {
        let store = store(&dir);
        let first = open_at(&store, &features(5), 8);

        let second = store.open(&features(5)).unwrap();

        assert_eq!(second, first);
        let modified = fs::metadata(first.join("config.json"))
            .unwrap()
            .modified()
            .unwrap();
        assert_eq!(modified, SystemTime::from(at(8)));
    }

    #[rstest]
    fn test_directory_holding_another_config_file_is_refused(dir: TempDir) {
        let store = store(&dir);
        let opened = store.open(&features(5)).unwrap();
        let config_path = opened.join("config.json");
        fs::write(&config_path, features(6).text()).unwrap();

        let error = store.open(&features(5)).unwrap_err();

        assert!(matches!(error, Error::BuildMismatch { path } if path == opened));
        assert_eq!(store.list(Category::Features).unwrap(), []);
    }

    #[rstest]
    fn test_list_returns_builds_oldest_first_and_nothing_else(dir: TempDir) {
        let store = store(&dir);
        let category_dir = dir.path().join("preprocessed/features");
        for (stride, hour) in [(1, 10), (2, 8), (3, 9)] {
            open_at(&store, &features(stride), hour);
        }
        fs::create_dir(category_dir.join("notes")).unwrap();
        fs::create_dir(category_dir.join("0123abcd")).unwrap();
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
        let category_dir = dir.path().join("preprocessed/features");
        for stride in 1..=5 {
            open_at(&store, &features(stride), stride);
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
            open_at(&store, &features(stride), stride);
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
        let opened = store.open(&features(5)).unwrap();
        fs::create_dir(opened.join("2026-11-05")).unwrap();
        fs::write(opened.join("2026-11-05/00.npy"), "rows").unwrap();
        store.open(&features(4)).unwrap();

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
        let columns = [
            Column::new("spread", Dtype::F32),
            Column::new("imbalance_5", Dtype::F32),
        ];
        let mut records = Records::new(&columns).unwrap();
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
