//! Build specs: what to compute, and the identity of each build that follows from it.

use std::{fmt::Write as _, fs, path::Path};

use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::error::Error;

/// Number of hexadecimal characters of a build hash.
pub(crate) const HASH_CHARS: usize = 8;

/// The three kinds of array built from a spec.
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
}

/// Which events are recorded, and how often features and targets are computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Grid {
    /// Largest distance from the best price of its side, in ticks, at which an event is still
    /// recorded; `None` records every event.
    #[serde(default)]
    pub max_depth_ticks: Option<u32>,
    /// Recorded events per grid point: row `i` of features and targets follows recorded event
    /// `stride * (i + 1) - 1` of the hour.
    pub stride: u32,
}

/// A field, feature or target requested by name, with every parameter it takes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(from = "DefinitionInput")]
pub struct Definition {
    /// Name the definition is registered under.
    pub name: String,
    /// Parameters by name.
    pub params: Map<String, Value>,
}

impl Definition {
    /// Returns the parameters as `T`, a struct with one field per parameter that a `kind`
    /// (such as "feature") of this name takes.
    pub(crate) fn params_as<T: DeserializeOwned>(&self, kind: &str) -> Result<T, Error> {
        serde_json::from_value(Value::Object(self.params.clone()))
            .map_err(|e| Error::InvalidSpec(format!("{kind} {}: {e}", self.name)))
    }
}

/// The parameters of a definition that takes none.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct NoParams {}

#[derive(Deserialize)]
#[serde(
    untagged,
    expecting = "a name, or an object with `name` and optional `params`"
)]
enum DefinitionInput {
    Name(String),
    Full(FullDefinition),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FullDefinition {
    name: String,
    #[serde(default)]
    params: Map<String, Value>,
}

impl From<DefinitionInput> for Definition {
    fn from(input: DefinitionInput) -> Self {
        match input {
            DefinitionInput::Name(name) => Self {
                name,
                params: Map::new(),
            },
            DefinitionInput::Full(FullDefinition { name, params }) => Self { name, params },
        }
    }
}

/// The per-event fields to record.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EventFields {
    /// Fields in column order.
    pub fields: Vec<Definition>,
}

/// Everything one experiment builds: events, features and a target on a shared grid.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Spec {
    /// Directory of the instrument under the vendor data root.
    pub source: String,
    /// Smallest price increment of the instrument.
    pub tick: f64,
    /// Recorded events and grid points.
    pub grid: Grid,
    /// Per-event fields.
    pub events: EventFields,
    /// Features in column order.
    pub features: Vec<Definition>,
    /// The target.
    pub target: Definition,
}

impl Spec {
    /// Parses a spec from JSON text.
    ///
    /// A definition is either a name or an object with `name` and `params`. Unknown keys are
    /// refused.
    ///
    /// # Errors
    ///
    /// Returns an error if `text` is not a spec, the stride is zero, or the tick is not a
    /// positive finite number.
    pub fn parse(text: &str, path: &Path) -> Result<Self, Error> {
        let spec: Self = serde_json::from_str(text).map_err(Error::json(path))?;
        if spec.grid.stride == 0 {
            return Err(Error::InvalidSpec(
                "grid.stride must be at least 1".to_owned(),
            ));
        }
        if !(spec.tick.is_finite() && spec.tick > 0.0) {
            let reason = format!("tick must be a positive number, not {}", spec.tick);
            return Err(Error::InvalidSpec(reason));
        }
        Ok(spec)
    }

    /// Reads the spec file at `path`.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read or [`Spec::parse`] refuses its content.
    pub fn read(path: &Path) -> Result<Self, Error> {
        let text = fs::read_to_string(path).map_err(Error::io(path))?;
        Self::parse(&text, path)
    }

    /// Returns the build of `category`: the source, tick and grid, and the section of the spec
    /// that defines the category.
    #[must_use]
    pub fn build(&self, category: Category) -> Build {
        let (key, section) = match category {
            Category::Events => ("fields", json!(self.events.fields)),
            Category::Features => ("features", json!(self.features)),
            Category::Targets => ("target", json!(self.target)),
        };
        let mut content = json!({
            "source": self.source,
            "tick": self.tick,
            "grid": self.grid,
        });
        content[key] = section;
        Build { category, content }
    }
}

/// What one build directory holds: a category and everything that defines its arrays.
#[derive(Clone, Debug, PartialEq)]
pub struct Build {
    category: Category,
    content: Value,
}

impl Build {
    /// Returns the category of the build.
    #[must_use]
    pub const fn category(&self) -> Category {
        self.category
    }

    /// Returns the defining content, as stored under `build` in the configuration file.
    #[must_use]
    pub const fn content(&self) -> &Value {
        &self.content
    }

    /// Returns the name of the build directory: the first 8 hexadecimal characters of the
    /// SHA-256 of the content, written as JSON with sorted keys and no whitespace.
    #[must_use]
    pub fn hash(&self) -> String {
        let mut text = String::new();
        canonical(&self.content, &mut text);
        let digest = Sha256::digest(text.as_bytes());
        let mut hash = String::new();
        for byte in digest.iter().take(HASH_CHARS / 2) {
            // Writing to a String cannot fail
            let _ = write!(hash, "{byte:02x}");
        }
        hash
    }
}

/// Appends `value` as JSON with object keys in sorted order and no whitespace.
///
/// Key order is fixed here because `serde_json` orders the keys of a `Map` differently when
/// its `preserve_order` feature is enabled anywhere in the build.
fn canonical(value: &Value, out: &mut String) {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort_unstable();
            out.push('{');
            for (index, key) in keys.into_iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                out.push_str(&Value::String(key.clone()).to_string());
                out.push(':');
                canonical(&map[key], out);
            }
            out.push('}');
        }
        Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                canonical(item, out);
            }
            out.push(']');
        }
        scalar => out.push_str(&scalar.to_string()),
    }
}

#[cfg(test)]
pub(crate) mod testing {
    use super::*;

    pub(crate) const SPEC: &str = r#"{
        "source": "0xarchive/hyperliquid/perp/BTC-USD",
        "tick": 1.0,
        "grid": { "max_depth_ticks": 20, "stride": 5 },
        "events": { "fields": ["row", "kind"] },
        "features": [
            { "name": "spread" },
            { "name": "imbalance", "params": { "levels": 5 } }
        ],
        "target": { "name": "mid_change", "params": { "clock": "trades", "horizon": 10 } }
    }"#;

    pub(crate) fn spec(text: &str) -> Result<Spec, Error> {
        Spec::parse(text, Path::new("spec.json"))
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::{
        testing::{SPEC, spec},
        *,
    };

    fn definition(name: &str, params: Value) -> Definition {
        let Value::Object(params) = params else {
            panic!("params must be an object");
        };
        Definition {
            name: name.to_owned(),
            params,
        }
    }

    #[rstest]
    fn test_spec_is_parsed_with_names_and_full_definitions() {
        let spec = spec(SPEC).unwrap();

        assert_eq!(
            spec,
            Spec {
                source: "0xarchive/hyperliquid/perp/BTC-USD".to_owned(),
                tick: 1.0,
                grid: Grid {
                    max_depth_ticks: Some(20),
                    stride: 5,
                },
                events: EventFields {
                    fields: vec![definition("row", json!({})), definition("kind", json!({}))],
                },
                features: vec![
                    definition("spread", json!({})),
                    definition("imbalance", json!({ "levels": 5 })),
                ],
                target: definition("mid_change", json!({ "clock": "trades", "horizon": 10 })),
            }
        );
    }

    #[rstest]
    fn test_grid_without_a_depth_limit_records_every_event() {
        let text = SPEC.replace(r#""max_depth_ticks": 20, "#, "");

        assert_eq!(spec(&text).unwrap().grid.max_depth_ticks, None);
    }

    #[rstest]
    #[case(
        r#""stride": 5"#,
        r#""stride": 0"#,
        "invalid spec: grid.stride must be at least 1"
    )]
    #[case(
        r#""tick": 1.0"#,
        r#""tick": 0.0"#,
        "invalid spec: tick must be a positive number, not 0"
    )]
    #[case(
        r#""tick": 1.0"#,
        r#""tick": -0.5"#,
        "invalid spec: tick must be a positive number, not -0.5"
    )]
    fn test_value_out_of_range_is_refused(
        #[case] from: &str,
        #[case] to: &str,
        #[case] message: &str,
    ) {
        let error = spec(&SPEC.replace(from, to)).unwrap_err();

        assert_eq!(error.to_string(), message);
    }

    #[rstest]
    #[case(
        r#""stride": 5"#,
        r#""stride": 5, "offset": 1"#,
        "unknown field `offset`"
    )]
    #[case(
        r#""tick": 1.0"#,
        r#""tick": 1.0, "ticks": 2"#,
        "unknown field `ticks`"
    )]
    #[case(
        r#"{ "name": "spread" }"#,
        r#"{ "name": "spread", "window": 5 }"#,
        "a name, or an object"
    )]
    #[case(r#""tick": 1.0,"#, "", "missing field `tick`")]
    fn test_unknown_or_missing_key_is_refused(
        #[case] from: &str,
        #[case] to: &str,
        #[case] message: &str,
    ) {
        let error = spec(&SPEC.replace(from, to)).unwrap_err();

        assert!(matches!(error, Error::Json { .. }));
        assert!(error.to_string().contains(message), "{error}");
    }

    #[rstest]
    fn test_build_holds_source_tick_grid_and_its_own_section() {
        let spec = spec(SPEC).unwrap();
        let shared = |key: &str, section: Value| {
            let mut content = json!({
                "source": "0xarchive/hyperliquid/perp/BTC-USD",
                "tick": 1.0,
                "grid": { "max_depth_ticks": 20, "stride": 5 },
            });
            content[key] = section;
            content
        };

        let contents = Category::ALL.map(|category| spec.build(category).content().clone());

        assert_eq!(
            contents,
            [
                shared(
                    "fields",
                    json!([{ "name": "row", "params": {} }, { "name": "kind", "params": {} }])
                ),
                shared(
                    "features",
                    json!([
                        { "name": "spread", "params": {} },
                        { "name": "imbalance", "params": { "levels": 5 } }
                    ])
                ),
                shared(
                    "target",
                    json!({ "name": "mid_change", "params": { "clock": "trades", "horizon": 10 } })
                ),
            ]
        );
    }

    #[rstest]
    fn test_hash_is_the_start_of_the_sha256_of_the_sorted_compact_json() {
        let spec = spec(SPEC).unwrap();

        let hashes = Category::ALL.map(|category| spec.build(category).hash());

        // sha256 of, for events:
        // {"fields":[{"name":"row","params":{}},{"name":"kind","params":{}}],"grid":
        // {"max_depth_ticks":20,"stride":5},"source":"0xarchive/hyperliquid/perp/BTC-USD",
        // "tick":1.0}
        assert_eq!(hashes, ["b60fe583", "f04e7ee5", "fe5c9572"]);
    }

    #[rstest]
    fn test_hash_ignores_key_order_spacing_and_the_other_sections() {
        let reordered = r#"{
            "target": {"params": {"horizon": 10, "clock": "trades"}, "name": "mid_change"},
            "features": ["volatility"],
            "events": {"fields": [{"params": {}, "name": "row"}, "kind"]},
            "grid": {"stride": 5, "max_depth_ticks": 20},
            "tick": 1,
            "source": "0xarchive/hyperliquid/perp/BTC-USD"
        }"#;
        let (original, reordered) = (spec(SPEC).unwrap(), spec(reordered).unwrap());
        let hash = |spec: &Spec, category| spec.build(category).hash();

        assert_eq!(
            hash(&reordered, Category::Events),
            hash(&original, Category::Events)
        );
        assert_eq!(
            hash(&reordered, Category::Targets),
            hash(&original, Category::Targets)
        );
        assert_ne!(
            hash(&reordered, Category::Features),
            hash(&original, Category::Features)
        );
    }

    #[rstest]
    #[case(r#""stride": 5"#, r#""stride": 4"#)]
    #[case(r#""max_depth_ticks": 20, "#, "")]
    #[case(r#""tick": 1.0"#, r#""tick": 0.5"#)]
    #[case("BTC-USD", "ETH-USD")]
    fn test_hash_of_every_category_follows_source_tick_and_grid(
        #[case] from: &str,
        #[case] to: &str,
    ) {
        let (original, changed) = (spec(SPEC).unwrap(), spec(&SPEC.replace(from, to)).unwrap());

        for category in Category::ALL {
            assert_ne!(
                changed.build(category).hash(),
                original.build(category).hash()
            );
        }
    }

    #[rstest]
    fn test_field_order_changes_the_hash() {
        let swapped = SPEC.replace(r#"["row", "kind"]"#, r#"["kind", "row"]"#);
        let (original, swapped) = (spec(SPEC).unwrap(), spec(&swapped).unwrap());

        assert_ne!(
            swapped.build(Category::Events).hash(),
            original.build(Category::Events).hash()
        );
    }
}
