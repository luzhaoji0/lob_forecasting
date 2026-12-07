//! Targets: the column of a targets array, one row per grid point.

use std::num::NonZeroU32;

use serde::Deserialize;

use crate::{
    error::Error,
    npy::{Column, Dtype},
    spec::Definition,
    stream::{Kind, Step},
};

/// What happened from the start of an hour on: one point per recorded event and per fill, in
/// replay order, continued into the hour after.
#[derive(Debug, Default)]
pub(crate) struct Path {
    /// Mid price after each point; NaN while a side has no open order.
    mid: Vec<f64>,
    /// Fills up to and including each point.
    fills: Vec<u32>,
}

impl Path {
    /// Appends the point of `step` and returns its position.
    pub(crate) fn push(&mut self, step: &Step) -> usize {
        let fills = self.fills.last().copied().unwrap_or(0);
        self.fills
            .push(fills + u32::from(step.kind == Kind::Execute));
        self.mid.push(step.after.mid().unwrap_or(f64::NAN));
        self.mid.len() - 1
    }
}

/// One `f32` column computed at each grid point from what follows it.
pub(crate) trait Target {
    fn column(&self) -> Column;

    /// Returns the target of the grid point at position `at` of `path`; `None` when the path
    /// ends before the future the target needs.
    fn compute(&self, path: &Path, at: usize) -> Option<f32>;
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum Clock {
    Trades,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MidChangeParams {
    clock: Clock,
    horizon: NonZeroU32,
}

/// Returns the target `definition` names.
pub(crate) fn target(definition: &Definition) -> Result<Box<dyn Target>, Error> {
    Ok(match definition.name.as_str() {
        "mid_change" => {
            let MidChangeParams { clock, horizon } = definition.params_as("target")?;
            match clock {
                Clock::Trades => Box::new(MidChangeOverFills {
                    horizon: horizon.get(),
                }),
            }
        }
        name => return Err(Error::InvalidSpec(format!("unknown target {name}"))),
    })
}

struct MidChangeOverFills {
    horizon: u32,
}

impl Target for MidChangeOverFills {
    fn column(&self) -> Column {
        let horizon = self.horizon;
        let description = format!(
            "Mid price after fill number {horizon} that follows the grid point, minus mid price \
             at the grid point. Every fill of a resting order counts, at any depth; NaN when \
             fewer fills follow in the stored data up to the end of the next hour, or while a \
             side has no open order at either end"
        );
        Column {
            name: "mid_change".to_owned(),
            dtype: Dtype::F32,
            description,
        }
    }

    fn compute(&self, path: &Path, at: usize) -> Option<f32> {
        let reached = path.fills[at] + self.horizon;
        let later = at + 1 + path.fills[at + 1..].partition_point(|fills| *fills < reached);
        Some((path.mid.get(later)? - path.mid[at]) as f32)
    }
}

#[cfg(test)]
mod tests {
    use lob_forecasting_core::l4_book::Side;
    use rstest::rstest;
    use serde_json::{Value, json};

    use super::*;
    use crate::stream::{Phase, Quote, testing::quote};

    fn build(definition: Value) -> Result<Box<dyn Target>, Error> {
        target(&serde_json::from_value(definition).unwrap())
    }

    fn over_fills(horizon: u32) -> Box<dyn Target> {
        let params = json!({ "clock": "trades", "horizon": horizon });
        build(json!({ "name": "mid_change", "params": params })).unwrap()
    }

    /// A path with one point per `(kind, mid after the point)`; no mid leaves the bid side
    /// empty.
    fn path(points: &[(Kind, Option<f64>)]) -> Path {
        let mut path = Path::default();
        for (index, (kind, mid)) in points.iter().enumerate() {
            let after = mid.map_or(
                Quote {
                    bid: None,
                    ask: quote((0.0, 1.0), (101.0, 1.0)).ask,
                },
                |mid| quote((mid - 0.5, 1.0), (mid + 0.5, 1.0)),
            );
            let step = Step {
                phase: Phase::Hour,
                row: 0,
                ts_ms: 0,
                kind: *kind,
                side: Side::Bid,
                price: 100.0,
                size: 1.0,
                before: after,
                after,
            };
            assert_eq!(path.push(&step), index);
        }
        path
    }

    #[rstest]
    #[case(1, [Some(0.5), Some(0.5), Some(0.5), Some(-2.0), None])]
    #[case(2, [Some(1.0), Some(-1.5), Some(-1.5), None, None])]
    #[case(3, [Some(-1.0), None, None, None, None])]
    #[case(4, [None; 5])]
    fn test_mid_change_runs_to_the_fill_a_horizon_ahead(
        #[case] horizon: u32,
        #[case] expected: [Option<f32>; 5],
    ) {
        let path = path(&[
            (Kind::Submit, Some(100.0)),
            (Kind::Execute, Some(100.5)),
            (Kind::Cancel, Some(100.5)),
            (Kind::Execute, Some(101.0)),
            (Kind::Execute, Some(99.0)),
        ]);
        let target = over_fills(horizon);

        let targets = [0, 1, 2, 3, 4].map(|at| target.compute(&path, at));

        assert_eq!(targets, expected);
    }

    #[rstest]
    fn test_mid_change_is_nan_while_a_side_is_empty_at_either_end() {
        let path = path(&[
            (Kind::Submit, None),
            (Kind::Execute, Some(100.0)),
            (Kind::Execute, None),
        ]);
        let target = over_fills(1);

        let targets = [0, 1].map(|at| target.compute(&path, at));

        assert!(targets.iter().all(|target| target.is_some_and(f32::is_nan)));
    }

    #[rstest]
    fn test_column_states_the_horizon() {
        let column = over_fills(10).column();

        assert_eq!(
            (column.name.as_str(), column.dtype),
            ("mid_change", Dtype::F32)
        );
        assert!(
            column
                .description
                .starts_with("Mid price after fill number 10 that follows")
        );
    }

    #[rstest]
    #[case(json!("return"), "unknown target return")]
    #[case(json!("mid_change"), "target mid_change: missing field `clock`")]
    #[case(
        json!({ "name": "mid_change", "params": { "clock": "events", "horizon": 20 } }),
        "target mid_change: unknown variant `events`, expected `trades`"
    )]
    #[case(
        json!({ "name": "mid_change", "params": { "clock": "trades", "horizon": 0 } }),
        "target mid_change: invalid value: integer `0`, expected a nonzero u32"
    )]
    #[case(
        json!({ "name": "mid_change", "params": { "clock": "trades", "horizon": 10, "unit": 1 } }),
        "target mid_change: unknown field `unit`, expected `clock` or `horizon`"
    )]
    fn test_unknown_target_or_parameter_is_refused(
        #[case] definition: Value,
        #[case] reason: &str,
    ) {
        let error = build(definition).err().unwrap();

        assert_eq!(error.to_string(), format!("invalid spec: {reason}"));
    }
}
