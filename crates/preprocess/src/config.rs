//! The `config.json` of a build: everything that defines its arrays.

use std::{fmt::Write as _, num::NonZeroU32};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::npy::{Column, Dtype};

/// Leading bytes of the SHA-256 of a `config.json` that name its build directory, as two
/// hexadecimal characters each.
const HASH_BYTES: usize = 4;

/// The three kinds of array.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Category {
    /// One row per recorded event.
    Events,
    /// One row of handcrafted features per grid point.
    Features,
    /// One row of targets per grid point.
    Targets,
}

impl Category {
    /// Every category.
    pub const ALL: [Self; 3] = [Self::Events, Self::Features, Self::Targets];

    /// Returns the name of the category, also its directory under the build root.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Events => "events",
            Self::Features => "features",
            Self::Targets => "targets",
        }
    }

    /// Returns the key of `config.json` that holds the definitions of the category.
    const fn definitions_key(self) -> &'static str {
        match self {
            Self::Events => "fields",
            Self::Features => "features",
            Self::Targets => "target",
        }
    }
}

/// Which events are recorded, and how often features and targets are computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    /// Largest distance behind the best price its side had before the event, in ticks, at
    /// which an event is still recorded; half a tick more is allowed for rounding. An event
    /// whose side had no open order is recorded.
    pub max_depth_ticks: u32,
    /// Recorded events per row of features: row `i` follows recorded event
    /// `feature_stride * i` of the hour.
    pub feature_stride: NonZeroU32,
    /// Recorded events per row of targets: row `i` follows recorded event `target_stride * i`
    /// of the hour.
    pub target_stride: NonZeroU32,
}

/// What the values of a column measure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DataType {
    /// A quantity.
    RealValued,
    /// A code: a category, a sign or a flag.
    Categorical,
}

impl DataType {
    /// Returns the name `config.json` gives the data type.
    const fn as_str(self) -> &'static str {
        match self {
            Self::RealValued => "real_valued",
            Self::Categorical => "categorical",
        }
    }
}

/// A field, feature or target as `config.json` lists it, with the column it writes.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Definition {
    name: &'static str,
    params: Vec<(&'static str, Value)>,
    data_type: DataType,
    values: Vec<(&'static str, i64)>,
    pub(crate) column: Column,
}

impl Definition {
    /// Creates a real-valued definition without parameters whose column has its name.
    pub(crate) fn new(name: &'static str, dtype: Dtype) -> Self {
        Self {
            name,
            params: Vec::new(),
            data_type: DataType::RealValued,
            values: Vec::new(),
            column: Column::new(name, dtype),
        }
    }

    /// Marks the column categorical.
    pub(crate) const fn categorical(mut self) -> Self {
        self.data_type = DataType::Categorical;
        self
    }

    /// Adds a parameter. Parameters are listed in the order they are added.
    pub(crate) fn param(mut self, name: &'static str, value: impl Into<Value>) -> Self {
        self.params.push((name, value.into()));
        self
    }

    /// Names the codes the column holds: each name with its code, listed in the order given.
    pub(crate) fn values(mut self, values: impl IntoIterator<Item = (&'static str, i64)>) -> Self {
        self.values.extend(values);
        self
    }

    /// Names the column `name`.
    pub(crate) fn column_name(mut self, name: String) -> Self {
        self.column.name = name;
        self
    }
}

/// The `config.json` of a build.
///
/// The file holds the source, the tick, the grid, and each definition of the category on one
/// line: its name, its parameters, the name of its column where that differs from its own, the
/// type of the column, its data type, and the names of the codes it holds. The start of the SHA-256 of the
/// file names the build directory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Config {
    category: Category,
    text: String,
}

impl Config {
    /// Creates the configuration of the build of `category` from the stored data under
    /// `source`, a directory relative to the data root. Features and targets record their own
    /// stride of `grid`; events depend on neither. A targets build has one definition.
    pub(crate) fn new(
        category: Category,
        source: &str,
        tick: f64,
        grid: Grid,
        definitions: &[Definition],
    ) -> Self {
        let depth = format!("\"max_depth_ticks\": {}", grid.max_depth_ticks);
        let grid = match category {
            Category::Events => format!("{{ {depth} }}"),
            Category::Features => format!("{{ {depth}, \"stride\": {} }}", grid.feature_stride),
            Category::Targets => format!("{{ {depth}, \"stride\": {} }}", grid.target_stride),
        };
        let entries: Vec<String> = definitions.iter().map(entry).collect();
        let definitions = match category {
            Category::Events | Category::Features => {
                format!("[\n    {}\n  ]", entries.join(",\n    "))
            }
            Category::Targets => entries.join(", "),
        };
        let text = format!(
            "{{\n  \"source\": {},\n  \"tick\": {},\n  \"grid\": {grid},\n  \"{}\": \
             {definitions}\n}}\n",
            json!(source),
            json!(tick),
            category.definitions_key()
        );
        Self { category, text }
    }

    /// Returns the category of the build.
    pub(crate) const fn category(&self) -> Category {
        self.category
    }

    /// Returns the content of the file.
    pub(crate) fn text(&self) -> &str {
        &self.text
    }

    /// Returns the name of the build directory.
    pub(crate) fn hash(&self) -> String {
        hash(self.text.as_bytes())
    }
}

/// Returns the first [`HASH_BYTES`] bytes of the SHA-256 of `file` in hexadecimal.
pub(crate) fn hash(file: &[u8]) -> String {
    let digest = Sha256::digest(file);
    let mut hash = String::new();
    for byte in digest.iter().take(HASH_BYTES) {
        // Writing to a String cannot fail
        let _ = write!(hash, "{byte:02x}");
    }
    hash
}

/// Returns `definition` as one JSON object on one line.
fn entry(definition: &Definition) -> String {
    let column = &definition.column;
    let mut members = vec![format!("\"name\": {}", json!(definition.name))];
    if !definition.params.is_empty() {
        let params: Vec<String> = definition
            .params
            .iter()
            .map(|(name, value)| format!("{}: {value}", json!(name)))
            .collect();
        members.push(format!("\"params\": {{ {} }}", params.join(", ")));
    }
    if column.name != definition.name {
        members.push(format!("\"column\": {}", json!(column.name)));
    }
    members.push(format!("\"dtype\": {}", json!(column.dtype)));
    members.push(format!(
        "\"data_type\": {}",
        json!(definition.data_type.as_str())
    ));
    if !definition.values.is_empty() {
        let values: Vec<String> = definition
            .values
            .iter()
            .map(|(name, code)| format!("{}: {code}", json!(name)))
            .collect();
        members.push(format!("\"values\": {{ {} }}", values.join(", ")));
    }
    format!("{{ {} }}", members.join(", "))
}

#[cfg(test)]
pub(crate) mod testing {
    use super::*;

    pub(crate) const SOURCE: &str = "0xarchive/hyperliquid/perp/BTC-USD";

    /// A grid with features and targets at the same stride.
    pub(crate) const fn grid(max_depth_ticks: u32, stride: u32) -> Grid {
        strides(max_depth_ticks, stride, stride)
    }

    pub(crate) const fn strides(max_depth_ticks: u32, features: u32, targets: u32) -> Grid {
        Grid {
            max_depth_ticks,
            feature_stride: NonZeroU32::new(features).unwrap(),
            target_stride: NonZeroU32::new(targets).unwrap(),
        }
    }

    /// Two field definitions: one with named codes, one plain.
    pub(crate) fn fields() -> Vec<Definition> {
        vec![
            Definition::new("event_type", Dtype::U8)
                .categorical()
                .values([("submit", 0), ("fill", 2)]),
            Definition::new("depth", Dtype::F32),
        ]
    }

    /// Two feature definitions: one plain, one with a parameter and a column of another name.
    pub(crate) fn features() -> Vec<Definition> {
        vec![
            Definition::new("spread", Dtype::F32),
            Definition::new("imbalance", Dtype::F32)
                .param("levels", 5)
                .column_name("imbalance_5".to_owned()),
        ]
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::{
        testing::{SOURCE, features, fields, grid},
        *,
    };

    fn config(category: Category, grid: Grid, definitions: &[Definition]) -> Config {
        Config::new(category, SOURCE, 1.0, grid, definitions)
    }

    #[rstest]
    fn test_fields_are_listed_one_per_line_without_the_stride() {
        let config = config(Category::Events, grid(20, 5), &fields());

        let expected = r#"{
  "source": "0xarchive/hyperliquid/perp/BTC-USD",
  "tick": 1.0,
  "grid": { "max_depth_ticks": 20 },
  "fields": [
    { "name": "event_type", "dtype": "u8", "data_type": "categorical", "values": { "submit": 0, "fill": 2 } },
    { "name": "depth", "dtype": "f32", "data_type": "real_valued" }
  ]
}
"#;
        assert_eq!(config.text(), expected);
        assert_eq!(config.category(), Category::Events);
    }

    #[rstest]
    fn test_features_are_listed_one_per_line_with_their_columns() {
        let config = config(Category::Features, grid(20, 5), &features());

        let expected = r#"{
  "source": "0xarchive/hyperliquid/perp/BTC-USD",
  "tick": 1.0,
  "grid": { "max_depth_ticks": 20, "stride": 5 },
  "features": [
    { "name": "spread", "dtype": "f32", "data_type": "real_valued" },
    { "name": "imbalance", "params": { "levels": 5 }, "column": "imbalance_5", "dtype": "f32", "data_type": "real_valued" }
  ]
}
"#;
        assert_eq!(config.text(), expected);
        assert_eq!(config.category(), Category::Features);
    }

    #[rstest]
    fn test_target_is_one_object() {
        let target = [Definition::new("mid_change", Dtype::F32)
            .param("clock", "trades")
            .param("horizon", 10)];

        let config = config(Category::Targets, grid(20, 5), &target);

        let expected = r#"{
  "source": "0xarchive/hyperliquid/perp/BTC-USD",
  "tick": 1.0,
  "grid": { "max_depth_ticks": 20, "stride": 5 },
  "target": { "name": "mid_change", "params": { "clock": "trades", "horizon": 10 }, "dtype": "f32", "data_type": "real_valued" }
}
"#;
        assert_eq!(config.text(), expected);
    }

    #[rstest]
    fn test_hash_is_the_start_of_the_sha256_of_the_file() {
        let config = config(Category::Features, grid(20, 5), &features());

        // `sha256sum` of the file of the features test above
        assert_eq!(config.hash(), "aeba5389");
        assert_eq!(hash(config.text().as_bytes()), "aeba5389");
    }

    #[rstest]
    fn test_events_hash_does_not_follow_the_stride() {
        let hash = |category, stride| config(category, grid(20, stride), &features()).hash();

        assert_eq!(hash(Category::Events, 4), hash(Category::Events, 5));
        assert_ne!(hash(Category::Features, 4), hash(Category::Features, 5));
        assert_ne!(hash(Category::Targets, 4), hash(Category::Targets, 5));
    }

    #[rstest]
    fn test_hash_follows_source_tick_depth_and_every_part_of_a_definition() {
        let fields = fields();
        let events = |source, tick, ticks, fields| {
            Config::new(Category::Events, source, tick, grid(ticks, 5), fields)
        };
        let base = events(SOURCE, 1.0, 20, &fields);
        let recoded = [
            Definition::new("event_type", Dtype::U8)
                .categorical()
                .values([("submit", 0), ("fill", 1)]),
            fields[1].clone(),
        ];
        let retyped = [fields[0].clone(), Definition::new("depth", Dtype::U8)];
        let renamed = [
            fields[0].clone(),
            fields[1].clone().column_name("depth_ticks".to_owned()),
        ];
        let reordered = [fields[1].clone(), fields[0].clone()];
        let other_name = [
            Definition::new("type", Dtype::U8)
                .categorical()
                .values([("submit", 0), ("fill", 2)]),
            fields[1].clone(),
        ];
        let other_code_name = [
            Definition::new("event_type", Dtype::U8)
                .categorical()
                .values([("submit", 0), ("trade", 2)]),
            fields[1].clone(),
        ];
        let other_param = [fields[0].clone(), fields[1].clone().param("levels", 5)];
        let other_data_type = [fields[0].clone(), fields[1].clone().categorical()];

        let changed = [
            events("other", 1.0, 20, &fields),
            events(SOURCE, 0.5, 20, &fields),
            events(SOURCE, 1.0, 10, &fields),
            events(SOURCE, 1.0, 20, &recoded),
            events(SOURCE, 1.0, 20, &retyped),
            events(SOURCE, 1.0, 20, &renamed),
            events(SOURCE, 1.0, 20, &reordered),
            events(SOURCE, 1.0, 20, &other_name),
            events(SOURCE, 1.0, 20, &other_code_name),
            events(SOURCE, 1.0, 20, &other_param),
            events(SOURCE, 1.0, 20, &other_data_type),
        ];

        for config in changed {
            assert_ne!(config.hash(), base.hash(), "{}", config.text());
        }
    }
}
