use std::collections::{BTreeMap, HashSet};

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::Value;

use crate::{
    files::digest,
    params::{Generation, Recipe, RestorationArgs, Sampling},
};

type Axes = BTreeMap<String, Vec<Value>>;
const MAX_EXPANDED_BYTES: usize = 128 * 1024 * 1024;

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Grid {
    sampling: Axes,
    restoration: Axes,
}

#[derive(Clone, Copy, clap::ValueEnum)]
pub(super) enum Preset {
    /// 50 comparisons: ten strengths and five Butterworth filters.
    Gentle,
    /// Nine comparisons: one, three or five active steps and three filters.
    Quick,
}

pub(super) struct Plan {
    pub generations: Vec<Generation>,
    pub recipes: Vec<(String, Recipe)>,
    pub requested: usize,
    caption_limit: Option<usize>,
}

// Iterate a mixed-radix counter. Do not materialize generation × restoration:
// millions of output rows can share a handful of expensive sampling jobs.
fn expand<T: serde::de::DeserializeOwned>(
    axes: Axes,
    mut add: impl FnMut(T) -> Result<()>,
) -> Result<usize> {
    let mut count = 1usize;
    for (name, values) in &axes {
        ensure!(!values.is_empty(), "empty parameter axis {name}");
        count = count
            .checked_mul(values.len())
            .context("grid size overflow")?;
        ensure!(
            count <= 100_000,
            "more than 100,000 combinations in one grid section"
        );
    }
    let mut item = serde_json::Map::new();
    for i in 0..count {
        let mut index = i;
        for (name, values) in axes.iter().rev() {
            item.insert(name.clone(), values[index % values.len()].clone());
            index /= values.len();
        }
        let config = serde_json::from_value(Value::Object(std::mem::take(&mut item)))
            .with_context(|| format!("invalid grid combination {}", i + 1))?;
        add(config).with_context(|| format!("invalid grid combination {}", i + 1))?;
    }
    Ok(count)
}

impl Plan {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let grid: Grid = serde_json::from_slice(bytes)
            .context("expected sampling and restoration objects with array-valued axes")?;
        Self::expand(grid)
    }

    pub fn preset(preset: Preset, resolution: Option<u32>, prompt: Option<String>) -> Result<Self> {
        let (strengths, sigmas): (&[f64], &[f64]) = match preset {
            Preset::Gentle => (
                &[
                    0.1875, 0.375, 0.5625, 0.71875, 0.8125, 0.84375, 0.875, 0.90625, 0.9375,
                    0.96875,
                ],
                &[2.4, 4.0, 8.0, 16.0, 32.0],
            ),
            Preset::Quick => (&[0.84375, 0.90625, 0.96875], &[2.4, 8.0, 32.0]),
        };
        let mut grid = Grid::default();
        grid.sampling.insert(
            "denoise".into(),
            strengths.iter().copied().map(Value::from).collect(),
        );
        grid.restoration.insert(
            "restore_sigma".into(),
            sigmas.iter().copied().map(Value::from).collect(),
        );
        if let Some(size) = resolution {
            grid.sampling.insert("resolution".into(), vec![size.into()]);
        }
        if let Some(prompt) = prompt {
            grid.sampling.insert("prompt".into(), vec![prompt.into()]);
        }
        Self::expand(grid)
    }

    fn expand(grid: Grid) -> Result<Self> {
        let mut generations = Vec::new();
        let mut recipes = Vec::new();
        let mut seen = HashSet::new();
        let mut bytes_used = 0;
        let has_prompt = grid.sampling.contains_key("prompt");
        let n = expand(grid.sampling, |s: Sampling| {
            let g = s.resolve()?;
            if seen.insert(digest(&g)?) {
                bytes_used += g.prompt.len()
                    + g.negative.as_ref().map_or(0, String::len)
                    + g.sigmas.len() * 4;
                ensure!(
                    bytes_used <= MAX_EXPANDED_BYTES,
                    "expanded prompts and schedules exceed 128 MiB"
                );
                generations.push(g);
            }
            Ok(())
        })?;
        seen.clear();
        let m = expand(grid.restoration, |r: RestorationArgs| {
            let recipe = r.resolve()?;
            let key = digest(&recipe)?;
            if seen.insert(key.clone()) {
                recipes.push((key, recipe));
            }
            Ok(())
        })?;
        generations.sort_by(|a, b| {
            a.resolution
                .cmp(&b.resolution)
                .then_with(|| a.prompt.cmp(&b.prompt))
                .then_with(|| (a.text_mode as u8).cmp(&(b.text_mode as u8)))
                .then_with(|| a.lightning.total_cmp(&b.lightning))
                .then_with(|| a.negative.cmp(&b.negative))
                .then_with(|| a.seed.cmp(&b.seed))
        });
        recipes.sort_by_key(|(_, r)| r.filter.map(|f| (f.mode as u8, f.sigma.to_bits(), f.order)));
        Ok(Self {
            caption_limit: (!has_prompt)
                .then(|| (MAX_EXPANDED_BYTES - bytes_used) / generations.len()),
            generations,
            recipes,
            requested: n * m,
        })
    }

    pub fn check_caption(&self) -> Result<usize> {
        self.caption_limit
            .context("choose either a sampling.prompt grid axis or a caption, not both")
    }

    // One common caption leaves the generation order and deduplication intact.
    // Apply it before assigning persistent job IDs, never inside the worker loop.
    pub fn apply_caption(&mut self, text: &str) -> Result<()> {
        ensure!(
            text.len() <= self.check_caption()?,
            "expanded prompts and schedules exceed 128 MiB"
        );
        for g in &mut self.generations {
            text.clone_into(&mut g.prompt);
        }
        Ok(())
    }

    pub fn adapter(&self, merge: bool) -> Result<(bool, Option<f32>)> {
        let first = self.generations[0].lightning;
        ensure!(
            !merge || (first > 0.0 && self.generations.iter().all(|g| g.lightning == first)),
            "--merge-lightning requires a single nonzero strength across the sweep"
        );
        Ok((
            self.generations.iter().any(|g| g.lightning > 0.0),
            merge.then_some(first),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quick_is_the_low_change_subset_of_gentle() -> Result<()> {
        let gentle = Plan::preset(Preset::Gentle, None, None)?;
        let quick = Plan::preset(Preset::Quick, None, None)?;
        let active = quick
            .generations
            .iter()
            .map(|g| g.steps - g.start)
            .collect::<Vec<_>>();
        assert_eq!(active, [5, 3, 1]);
        assert_eq!(quick.recipes.len(), 3);
        assert_eq!(gentle.generations.len() * gentle.recipes.len(), 50);
        let full = gentle
            .generations
            .iter()
            .map(digest)
            .collect::<Result<HashSet<_>>>()?;
        for generation in &quick.generations {
            assert!(full.contains(&digest(generation)?));
        }
        assert!(quick.recipes.iter().all(|r| gentle.recipes.contains(r)));
        Ok(())
    }

    #[test]
    fn captions_match_explicit_prompts_without_erasing_grid_axes() -> Result<()> {
        let mut plan = Plan::preset(Preset::Quick, None, None)?;
        plan.apply_caption("a lake")?;
        let explicit = Plan::preset(Preset::Quick, None, Some("a lake".into()))?;
        assert_eq!(digest(&plan.generations)?, digest(&explicit.generations)?);
        let mut grid = Plan::parse(br#"{"sampling":{"prompt":["","a lake"]}}"#)?;
        assert!(grid.apply_caption("a forest").is_err());
        assert_eq!(grid.generations[0].prompt, "");
        assert_eq!(grid.generations[1].prompt, "a lake");
        Ok(())
    }

    #[test]
    fn shares_effective_starts_filters_and_inactive_caches() -> Result<()> {
        let plan = Plan::parse(br#"{
            "sampling":{"steps":[4],"denoise":[0.05,0.2,0.5],"step_cache_ratio":[0.3,0.5],"seed":[1,2]},
            "restoration":{"restore_mode":["edge","butterworth"],"restore_order":[2,6],"unsharp":[0,1]}
        }"#)?;
        assert_eq!(plan.requested, 96);
        assert_eq!((plan.generations.len(), plan.recipes.len()), (4, 6));
        Ok(())
    }

    #[test]
    fn rejects_invalid_and_ambiguous_axes_before_loading() {
        for doc in [
            r#"{"sampling":{"steps":[]}}"#,
            r#"{"sampling":{"seed":[-1]}}"#,
            r#"{"sampling":{"scheduler":["lightning"],"steps":[8]}}"#,
            r#"{"sampling":{"step_cache_ratio":[0.1],"cache_stride":[2]}}"#,
            r#"{"restoration":{"restore_ordr":[1]}}"#,
            r#"{"restoration":{"restore_sigma":[0]}}"#,
        ] {
            assert!(Plan::parse(doc.as_bytes()).is_err(), "{doc}");
        }
    }

    #[test]
    fn lightning_profile_is_distinct_from_disabling_the_adapter() -> Result<()> {
        let plan = Plan::parse(
            br#"{"sampling":{"scheduler":["lightning"],"lightning_weight":[0,0.5,1]}}"#,
        )?;
        assert_eq!(plan.generations.len(), 3);
        assert_eq!(plan.adapter(false)?, (true, None));
        assert!(plan.adapter(true).is_err());
        Ok(())
    }
}
