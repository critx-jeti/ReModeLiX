// Adapted from OminiX-MLX qwen_image21.rs and MFLUX's Config, schedulers and StepCache.
use anyhow::{Result, ensure};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
#[value(rename_all = "snake_case")]
pub(crate) enum Scheduler {
    Linear,
    FlowMatchEulerDiscrete,
    Seedvr2Euler,
    Lightning,
    Turbo,
    Custom,
}

// lightx2v/Qwen-Image-2.1-Lightning supplies raw nodes; Qwen/Qwen-Image-2.1-Turbo's
// model_index.json supplies final sample_sigmas with dynamic shifting disabled.
const LIGHTNING: [f32; 4] = [1.0, 0.75, 0.5, 0.25];
const TURBO: [f32; 8] = [
    1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568,
];

fn qwen_mu(tokens: f64) -> f64 {
    let slope = (0.9 - 0.5) / (8192.0 - 256.0);
    slope * tokens + (0.5 - slope * 256.0)
}

// Qwen requires sigma shifting, so MFLUX Config calls set_image_seq_len,
// replacing FlowMatchEulerDiscrete's constructor schedule entirely.
fn empirical_mu(tokens: f64, steps: usize) -> f64 {
    let mu_200 = 0.00016927 * tokens + 0.45666666;
    if tokens > 4300.0 {
        return mu_200;
    }
    let mu_10 = 8.73809524e-5 * tokens + 1.89833333;
    let slope = (mu_200 - mu_10) / 190.0;
    slope * steps as f64 + (mu_200 - 200.0 * slope)
}

fn shift(sigma: f32, exp_mu: f32) -> f32 {
    exp_mu / (exp_mu + (1.0 / sigma - 1.0))
}

/// One sigma per model evaluation, followed by the clean endpoint. Custom nodes
/// are already shifted, and may include the endpoint explicitly.
pub(crate) fn sigmas(
    scheduler: Scheduler,
    steps: usize,
    image_tokens: usize,
    custom: &[f32],
) -> Result<Vec<f32>> {
    ensure!(
        (1..=1 << f32::MANTISSA_DIGITS).contains(&steps),
        "step count must be positive and exactly indexable in float32"
    );
    ensure!(image_tokens > 0, "image token count must be positive");
    ensure!(
        scheduler == Scheduler::Custom || custom.is_empty(),
        "custom sigmas require the custom scheduler"
    );
    let tokens = image_tokens as f64;
    let mut nodes = Vec::with_capacity(steps + 1);
    match scheduler {
        // A single node has no interval to stretch (the terminal scale would be zero).
        Scheduler::Linear | Scheduler::FlowMatchEulerDiscrete if steps == 1 => nodes.push(1.0),
        Scheduler::Linear | Scheduler::FlowMatchEulerDiscrete => {
            let mu = if scheduler == Scheduler::Linear {
                qwen_mu(tokens)
            } else {
                empirical_mu(tokens, steps)
            };
            let exp_mu = (mu as f32).exp();
            // mx.linspace interpolates both endpoints in float32.
            let end = 1.0 / steps as f32;
            nodes.extend((0..steps).map(|i| {
                let t = i as f32 / (steps - 1) as f32;
                shift((1.0 - t) + t * end, exp_mu)
            }));
            if scheduler == Scheduler::Linear {
                let scale = (1.0 - nodes[steps - 1]) / (1.0 - 0.02);
                for sigma in &mut nodes {
                    *sigma = 1.0 - (1.0 - *sigma) / scale;
                }
            }
        }
        Scheduler::Seedvr2Euler => {
            // SeedVR2 rounds the training timestep before normalizing it.
            let stride = 1000.0 / steps as f64;
            nodes.extend((0..steps).map(|i| (1000.0 - i as f64 * stride) as f32 / 1000.0));
        }
        Scheduler::Lightning => {
            ensure!(steps == LIGHTNING.len(), "Lightning requires 4 steps");
            let exp_mu = qwen_mu(tokens).exp() as f32;
            nodes.extend(LIGHTNING.map(|sigma| shift(sigma, exp_mu)));
        }
        Scheduler::Turbo => {
            ensure!(steps == TURBO.len(), "Turbo requires 8 steps");
            nodes.extend_from_slice(&TURBO);
        }
        Scheduler::Custom => {
            let positive = custom.strip_suffix(&[0.0]).unwrap_or(custom);
            ensure!(
                positive.len() == steps,
                "expected {steps} custom sigmas plus an optional terminal zero"
            );
            nodes.extend_from_slice(positive);
        }
    }
    nodes.push(0.0);
    ensure!(
        nodes[0] <= 1.0 && nodes.windows(2).all(|pair| pair[0] > pair[1]),
        "{scheduler:?} sigmas must decrease strictly from at most 1 to 0; check nodes, steps and resolution"
    );
    Ok(nodes)
}

/// MFLUX image_strength selects the starting index, not the fraction of steps to run.
pub(crate) fn start(steps: usize, strength: f64) -> usize {
    if strength > 0.0 {
        ((steps as f64 * strength.min(1.0)) as usize)
            .max(1)
            .min(steps)
    } else {
        0
    }
}

/// Return a reuse mask indexed relative to the first active step, excluding the terminal zero.
pub(crate) fn skip_steps<const D: usize>(signals: &[[f32; D]], ratio: f64) -> Result<Vec<bool>> {
    ensure!(
        ratio > 0.0 && ratio < 1.0,
        "step cache ratio must be in (0, 1)"
    );
    let total = signals.len();
    let mut skip = vec![false; total];
    if total < 10 {
        return Ok(skip);
    }
    ensure!(
        D > 0 && signals.iter().flatten().all(|x| x.is_finite()),
        "step cache signals must be finite and nonempty"
    );
    let protected = total / 10;
    let eligible = protected..total - protected;
    let count = (ratio * total as f64).round_ties_even() as usize;
    if count >= eligible.len() {
        skip[eligible].fill(true);
    } else if count > 0 {
        let mut scores = Vec::with_capacity(eligible.len());
        for i in eligible {
            let distance = signals[i]
                .iter()
                .zip(&signals[i - 1])
                .map(|(x, y)| (x - y).powi(2))
                .sum::<f32>()
                .sqrt();
            ensure!(
                distance.is_finite(),
                "step cache distance overflow at active step {i}"
            );
            scores.push((distance, i));
        }
        // Python's stable sort favors the earliest index when distances tie.
        scores.select_nth_unstable_by(count, |a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for &(_, i) in &scores[..count] {
            skip[i] = true;
        }
    }
    Ok(skip)
}

#[cfg(test)]
mod tests {
    use super::{Scheduler::*, *};

    fn close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (&a, &b) in actual.iter().zip(expected) {
            assert!((a - b).abs() < 5e-7, "{a} != {b}");
        }
    }

    #[test]
    fn same_raw_nodes_but_only_linear_stretches_to_point_zero_two() -> Result<()> {
        close(
            &sigmas(Linear, 4, 4096, &[])?,
            &[1.0, 0.76670945, 0.4556138, 0.02, 0.0],
        );
        close(
            &sigmas(Lightning, 4, 4096, &[])?,
            &[1.0, 0.857192, 0.6667558, 0.4000963, 0.0],
        );
        close(&sigmas(Linear, 32, 6400, &[])?[5..6], &[0.91998047]);
        Ok(())
    }

    #[test]
    fn empirical_shift_switches_after_4300_tokens() -> Result<()> {
        close(
            &sigmas(FlowMatchEulerDiscrete, 4, 4300, &[])?,
            &[1.0, 0.96792537, 0.9095768, 0.7702752, 0.0],
        );
        close(
            &sigmas(FlowMatchEulerDiscrete, 4, 4301, &[])?,
            &[1.0, 0.90748525, 0.7657913, 0.52150786, 0.0],
        );
        Ok(())
    }

    #[test]
    fn node_counts_and_endpoints() -> Result<()> {
        for scheduler in [Linear, FlowMatchEulerDiscrete, Seedvr2Euler] {
            assert!(sigmas(scheduler, 0, 4096, &[]).is_err());
            assert_eq!(sigmas(scheduler, 1, 4096, &[])?, [1.0, 0.0]);
        }
        assert_eq!(
            sigmas(Seedvr2Euler, 4, 6400, &[])?,
            [1.0, 0.75, 0.5, 0.25, 0.0]
        );
        assert!(sigmas(Lightning, 8, 4096, &[]).is_err());
        assert!(sigmas(Turbo, 4, 4096, &[]).is_err());
        assert_eq!(sigmas(Turbo, 8, 256, &[])?[6..], [0.704534, 0.414568, 0.0]);
        Ok(())
    }

    #[test]
    fn custom_nodes_are_final_and_strictly_decreasing() -> Result<()> {
        let nodes = [0.7, 0.1, 0.0];
        assert_eq!(sigmas(Custom, 2, 256, &nodes)?, nodes);
        assert_eq!(sigmas(Custom, 2, 6400, &nodes[..2])?, nodes);
        for invalid in [
            [1.0, 0.0],
            [1.1, 0.2],
            [0.5, 0.5],
            [0.1, 0.2],
            [1.0, f32::NAN],
        ] {
            assert!(sigmas(Custom, 2, 6400, &invalid).is_err());
        }
        assert!(sigmas(Linear, 2, 6400, &nodes).is_err());
        Ok(())
    }

    #[test]
    fn positive_strength_skips_at_least_one_step() {
        assert_eq!(start(32, 0.0), 0);
        assert_eq!(start(32, 0.001), 1);
        assert_eq!(start(32, 0.15624), 4);
        assert_eq!(start(32, 0.15625), 5);
        assert_eq!(start(32, 1.0), 32);
        assert_eq!(start(1, 0.5), 1);
    }

    #[test]
    fn cache_uses_euclidean_distance_and_rounds_half_to_even() -> Result<()> {
        let signals = [
            [0.0, 0.0],
            [1.0, 8.0],
            [3.0, 10.0],
            [6.0, 10.0],
            [6.0, 16.0],
            [6.0, 22.0],
            [8.0, 23.0],
            [15.0, 30.0],
            [22.0, 37.0],
            [22.0, 37.0],
        ];
        // The identical final signal is protected; steps 2 and 6 beat step 3.
        assert_eq!(
            skip_steps(&signals, 0.25)?,
            [
                false, false, true, false, false, false, true, false, false, false
            ]
        );
        assert_eq!(skip_steps(&signals[1..], 0.9)?, [false; 9]);
        Ok(())
    }

    #[test]
    fn cache_ties_and_protection_are_relative_to_the_active_window() -> Result<()> {
        let signals = [[2.0]; 20];
        let mut expected = [false; 20];
        expected[2..5].fill(true);
        assert_eq!(skip_steps(&signals, 0.15)?, expected);
        expected[2..18].fill(true);
        assert_eq!(skip_steps(&signals, 0.99)?, expected);
        for ratio in [0.0, 1.0, f64::NAN] {
            assert!(skip_steps::<1>(&[], ratio).is_err());
        }
        Ok(())
    }
}
