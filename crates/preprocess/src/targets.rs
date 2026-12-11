//! Targets: the column of a targets array, one row per grid point.

use crate::{
    config::Definition,
    npy::Dtype,
    stream::{EventType, Step},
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
            .push(fills + u32::from(step.event_type == EventType::Fill));
        self.mid.push(step.after.mid().unwrap_or(f64::NAN));
        self.mid.len() - 1
    }
}

/// One `f32` column computed at each grid point from what follows it.
pub(crate) trait Target {
    fn definition(&self) -> Definition;

    /// Returns the target of the grid point at position `at` of `path`; `None` when the path
    /// ends before the future the target needs.
    fn compute(&self, path: &Path, at: usize) -> Option<f32>;
}

/// Returns the target of a targets array.
pub(crate) fn target() -> Box<dyn Target> {
    Box::new(MidChangeOverFills::new(10))
}

/// Mid price after fill number `horizon` that follows the grid point, minus mid price at the
/// grid point. Every fill of a resting order counts, at any depth; NaN when fewer fills follow
/// in the stored data up to the end of the next hour, or while a side has no open order at
/// either end.
struct MidChangeOverFills {
    horizon: u32,
}

impl MidChangeOverFills {
    const fn new(horizon: u32) -> Self {
        Self { horizon }
    }
}

impl Target for MidChangeOverFills {
    fn definition(&self) -> Definition {
        Definition::new("mid_change", Dtype::F32)
            .param("clock", "trades")
            .param("horizon_fills", self.horizon)
            .column_name(format!("mid_change_{}_fills", self.horizon))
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

    use super::*;
    use crate::config::{Category, Config, testing::grid};
    use crate::stream::{Phase, Quote, testing::quote};

    /// A path with one point per `(event type, mid after the point)`; no mid leaves the bid
    /// side empty.
    fn path(points: &[(EventType, Option<f64>)]) -> Path {
        let mut path = Path::default();
        for (index, (event_type, mid)) in points.iter().enumerate() {
            let after = mid.map_or(
                Quote {
                    bid: None,
                    ask: quote((0.0, 1.0), (101.0, 1.0)).ask,
                },
                |mid| quote((mid - 0.5, 1.0), (mid + 0.5, 1.0)),
            );
            let step = Step {
                phase: Phase::Hour,
                ts_ms: 0,
                event_type: *event_type,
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
            (EventType::Submit, Some(100.0)),
            (EventType::Fill, Some(100.5)),
            (EventType::Cancel, Some(100.5)),
            (EventType::Fill, Some(101.0)),
            (EventType::Fill, Some(99.0)),
        ]);
        let target = MidChangeOverFills::new(horizon);

        let targets = [0, 1, 2, 3, 4].map(|at| target.compute(&path, at));

        assert_eq!(targets, expected);
    }

    #[rstest]
    fn test_mid_change_is_nan_while_a_side_is_empty_at_either_end() {
        let path = path(&[
            (EventType::Submit, None),
            (EventType::Fill, Some(100.0)),
            (EventType::Fill, None),
        ]);
        let target = MidChangeOverFills::new(1);

        let targets = [0, 1].map(|at| target.compute(&path, at));

        assert!(targets.iter().all(|target| target.is_some_and(f32::is_nan)));
    }

    #[rstest]
    fn test_definition_states_the_horizon() {
        let definition = MidChangeOverFills::new(10).definition();

        assert_eq!(
            (definition.column.name.as_str(), definition.column.dtype),
            ("mid_change_10_fills", Dtype::F32)
        );
        let config = Config::new(Category::Targets, "source", 1.0, grid(20, 5), &[definition]);
        let params = r#""params": { "clock": "trades", "horizon_fills": 10 }"#;
        assert!(config.text().contains(params), "{}", config.text());
    }
}
