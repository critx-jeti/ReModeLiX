use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use clap::{Args, ValueEnum};
use serde::{Deserialize, Serialize};

use crate::{
    restore::Mode,
    schedule::{self, Scheduler},
    text::MAX_PROMPT_BYTES,
    weights::{Component, Precision},
};

#[derive(Args, Debug)]
pub(crate) struct ModelArgs {
    /// Local Qwen-Image-2.1 directory. Defaults to ~/.cache/huggingface/Qwen-Image-2.1-mflux-q4.
    #[arg(long)]
    model: Option<PathBuf>,
    /// Override the Lightning adapter in the model directory (used at nonzero strength only).
    #[arg(long)]
    lightning_lora: Option<PathBuf>,
    /// Merge one fixed Lightning strength into dense attention weights at load time.
    #[arg(long)]
    pub merge_lightning: bool,
    /// Execution format for the text encoder and transformer. Prefer stored for prequantized models.
    #[arg(long, default_value = "stored")]
    pub precision: Precision,
}

pub(crate) const LIGHTNING_FILE: &str = "pytorch_lora_weights.safetensors";

pub(crate) fn model_root(model: Option<&Path>) -> Result<PathBuf> {
    match model {
        Some(dir) => Ok(dir.to_owned()),
        None => Ok(std::env::home_dir()
            .context("cannot locate home directory; pass --model")?
            .join(".cache/huggingface/Qwen-Image-2.1-mflux-q4")),
    }
}

/// Resolve one set of local files for preflight, fingerprinting and inference.
pub(crate) struct Model {
    pub root: PathBuf,
    pub text_encoder: Component,
    pub transformer: Component,
    pub vae: Component,
    pub adapter: Option<PathBuf>,
    pub precision: Precision,
}

impl ModelArgs {
    fn adapter_path(&self, root: &Path) -> Result<PathBuf> {
        let path = if let Some(path) = &self.lightning_lora {
            path.clone()
        } else {
            let installed = root.join(LIGHTNING_FILE);
            if !installed.try_exists()? && Path::new(LIGHTNING_FILE).is_file() {
                PathBuf::from(LIGHTNING_FILE)
            } else {
                installed
            }
        };
        ensure!(
            path.is_file(),
            "Lightning adapter not found: {}. Run `ReModeLiX setup --lightning` or pass --lightning-lora FILE.",
            path.display()
        );
        Ok(path)
    }

    pub(crate) fn resolve(&self, runs: &[Generation]) -> Result<Model> {
        let root = model_root(self.model.as_deref())?;
        ensure!(
            root.is_dir(),
            "model directory not found: {}. Run `ReModeLiX setup` or pass --model DIR.",
            root.display()
        );
        // Turbo and the base model have compatible tensor shapes. Accepting
        // eight nodes alone would silently benchmark the wrong checkpoint.
        let index = root.join("model_index.json");
        #[derive(Deserialize)]
        struct ModelIndex {
            sample_sigmas: Option<Vec<f32>>,
        }
        let nodes = if index.try_exists()? {
            let config: ModelIndex = serde_json::from_slice(&std::fs::read(&index)?)
                .with_context(|| format!("reading {}", index.display()))?;
            config.sample_sigmas
        } else {
            None
        };
        for run in runs {
            if run.scheduler == Scheduler::Turbo {
                ensure!(
                    nodes.as_deref() == Some(&run.sigmas[..run.steps]),
                    "turbo needs a Turbo checkpoint with the eight matching sample_sigmas in {}",
                    index.display()
                );
            } else {
                ensure!(
                    nodes.is_none(),
                    "checkpoint declares fixed sample_sigmas; use --scheduler turbo"
                );
            }
        }
        let tokenizer = root.join("processor/tokenizer.json");
        ensure!(
            tokenizer.is_file(),
            "missing {}. Run `ReModeLiX setup` or pass --model DIR for a complete checkpoint.",
            tokenizer.display()
        );
        let adapter = runs
            .iter()
            .any(|g| g.lightning != 0.0)
            .then(|| self.adapter_path(&root))
            .transpose()?;
        Ok(Model {
            text_encoder: Component::resolve(&root, "text_encoder")?,
            transformer: Component::resolve(&root, "transformer")?,
            vae: Component::resolve(&root, "vae")?,
            root,
            adapter,
            precision: self.precision,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum TextMode {
    Mflux,
    PreNorm,
}

/// The same flags are accepted as axes in a sweep. Resolve profile-dependent
/// defaults before grouping runs, not inside the sampling loop.
#[derive(Args, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct Sampling {
    /// Square sampling size, 64..2048 in multiples of 16 [default: 1280].
    #[arg(long)]
    resolution: Option<u32>,
    /// Full schedule length before image-strength truncation [default: 32, Lightning: 4, Turbo: 8].
    #[arg(long)]
    steps: Option<usize>,
    /// Higher values change less. At 32 steps, 0.84375 runs five; 1 skips sampling.
    #[arg(long)]
    denoise: Option<f64>,
    #[arg(long)]
    seed: Option<u64>,
    /// Optional description of the image. Defaults to empty.
    #[arg(long)]
    prompt: Option<String>,
    #[arg(long)]
    negative_prompt: Option<String>,
    /// True CFG requires both a nonempty negative prompt and guidance > 1.
    #[arg(long)]
    guidance: Option<f32>,
    /// Use turbo only with a Turbo checkpoint. Lightning selects the four-step LightX2V schedule.
    #[arg(long)]
    scheduler: Option<Scheduler>,
    /// Comma-separated decreasing, already-shifted noise levels for --scheduler custom.
    #[arg(long, value_delimiter = ',')]
    sigmas: Vec<f32>,
    /// Fraction of model evaluations to skip by timestep similarity (at least 10 active steps).
    #[arg(
        long,
        visible_alias = "teacache-ratio",
        conflicts_with = "cache_stride"
    )]
    #[serde(alias = "teacache_ratio")]
    step_cache_ratio: Option<f64>,
    /// OminiX fixed stride for the middle steps (at least 16 active steps).
    #[arg(long)]
    cache_stride: Option<usize>,
    /// Default 1 for the Lightning profile and 0 otherwise.
    #[arg(long)]
    lightning_weight: Option<f32>,
    /// Prompt representation. MFLUX uses final RMSNorm; pre-norm follows OminiX.
    #[arg(long)]
    text_mode: Option<TextMode>,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct Generation {
    pub resolution: u32,
    pub scheduler: Scheduler,
    pub steps: usize,
    pub start: usize,
    pub sigmas: Vec<f32>,
    pub seed: u64,
    pub prompt: String,
    pub negative: Option<String>,
    pub guidance: f32,
    pub text_mode: TextMode,
    pub ratio: Option<f64>,
    pub stride: usize,
    pub lightning: f32,
}

impl Sampling {
    pub(crate) fn resolve(self) -> Result<Generation> {
        let resolution = self.resolution.unwrap_or(1280);
        ensure!(
            (64..=2048).contains(&resolution) && resolution.is_multiple_of(16),
            "resolution must be a multiple of 16 from 64 through 2048"
        );
        let scheduler = self.scheduler.unwrap_or(Scheduler::Linear);
        let distilled = matches!(scheduler, Scheduler::Lightning | Scheduler::Turbo);
        let steps = self.steps.unwrap_or_else(|| match scheduler {
            Scheduler::Lightning => 4,
            Scheduler::Turbo => 8,
            Scheduler::Custom => self
                .sigmas
                .strip_suffix(&[0.0])
                .unwrap_or(&self.sigmas)
                .len(),
            _ => 32,
        });
        ensure!((1..=512).contains(&steps), "steps must be in 1..=512");
        let strength = self.denoise.unwrap_or(0.15625);
        ensure!((0.0..=1.0).contains(&strength), "denoise must be in [0, 1]");
        let start = schedule::start(steps, strength);
        let sigmas = schedule::sigmas(
            scheduler,
            steps,
            (resolution as usize / 16).pow(2),
            &self.sigmas,
        )?;
        let guidance = self.guidance.unwrap_or(1.0);
        ensure!(
            (0.0..=100.0).contains(&guidance),
            "guidance must be in [0, 100]"
        );
        ensure!(
            !distilled || guidance == 1.0,
            "Lightning and Turbo profiles require guidance 1"
        );
        let negative = self
            .negative_prompt
            .filter(|p| !p.is_empty() && guidance > 1.0);
        let guidance = if negative.is_some() { guidance } else { 1.0 };
        let lightning = self
            .lightning_weight
            .unwrap_or(if scheduler == Scheduler::Lightning {
                1.0
            } else {
                0.0
            });
        ensure!(
            (0.0..=10.0).contains(&lightning),
            "lightning_weight must be in [0, 10]"
        );
        ensure!(
            scheduler != Scheduler::Turbo || lightning == 0.0,
            "the Lightning adapter targets the base checkpoint, not Turbo"
        );
        let text_mode = self.text_mode.unwrap_or(if distilled {
            TextMode::PreNorm
        } else {
            TextMode::Mflux
        });
        let prompt = self.prompt.unwrap_or_default();
        ensure!(
            prompt.len() <= MAX_PROMPT_BYTES
                && negative
                    .as_ref()
                    .is_none_or(|p| p.len() <= MAX_PROMPT_BYTES),
            "prompts must fit in 64 KiB"
        );
        let stride = self.cache_stride.unwrap_or(1);
        ensure!(stride > 0, "cache_stride must be positive");
        if let Some(ratio) = self.step_cache_ratio {
            ensure!(
                ratio > 0.0 && ratio < 1.0,
                "step_cache_ratio must be in (0, 1)"
            );
            ensure!(
                self.cache_stride.is_none(),
                "choose either step_cache_ratio or cache_stride"
            );
        }
        Ok(Generation {
            resolution,
            scheduler,
            steps,
            start,
            sigmas,
            prompt,
            negative,
            guidance,
            text_mode,
            seed: self.seed.unwrap_or(42),
            lightning,
            ratio: self.step_cache_ratio.filter(|_| steps - start >= 10),
            stride: if steps - start >= 16 { stride } else { 1 },
        })
    }
}

#[derive(Args, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct RestorationArgs {
    #[arg(long)]
    restore_mode: Option<Mode>,
    /// Gaussian or Butterworth cutoff parameter, in pixels.
    #[arg(long)]
    restore_sigma: Option<f64>,
    #[arg(long)]
    restore_order: Option<u32>,
    #[arg(long)]
    unsharp: Option<f64>,
    #[arg(long)]
    no_restore: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub(crate) struct Filter {
    pub mode: Mode,
    pub sigma: f64,
    pub order: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub(crate) struct Recipe {
    pub filter: Option<Filter>,
    pub unsharp: f64,
}

impl RestorationArgs {
    pub(crate) fn resolve(self) -> Result<Recipe> {
        let mode = self.restore_mode.unwrap_or(Mode::Butterworth);
        let sigma = self.restore_sigma.unwrap_or_else(|| mode.default_sigma());
        let order = self.restore_order.unwrap_or(12);
        let unsharp = self.unsharp.unwrap_or(0.0);
        ensure!(
            sigma > 0.0 && sigma <= 64.0,
            "restore_sigma must be in (0, 64]"
        );
        ensure!((1..=64).contains(&order), "restore_order must be in 1..=64");
        ensure!(
            (0.0..=10.0).contains(&unsharp),
            "unsharp must be in [0, 10]"
        );
        Ok(Recipe {
            filter: (!self.no_restore).then_some(Filter {
                mode,
                sigma,
                order: if mode == Mode::Butterworth { order } else { 12 },
            }),
            unsharp: if self.no_restore { 0.0 } else { unsharp },
        })
    }
}
