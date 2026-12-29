//! Single-GPU image-to-image inference. Only completed RGB buffers cross into
//! CPU workers; MLX graphs and their thread-local stream stay with the engine.
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{Context, Result, ensure};
use image::RgbImage;
use mlx_rs::{Array, Device, Dtype, memory, random};
use serde::Serialize;

use crate::{
    dit::{Conditioning, Modulation, Transformer},
    features::Features,
    files,
    params::{Generation, Model, TextMode},
    progress::Progress,
    schedule::Scheduler,
    text::TextEncoder,
    vae::Vae,
    weights::{Precision, Weights},
};

const BF16: Dtype = Dtype::Bfloat16;
const F32: Dtype = Dtype::Float32;

#[derive(Default, Debug, Serialize)]
pub(crate) struct Timings {
    pub init_ms: f64,
    pub encode_ms: f64,
    pub text_ms: f64,
    pub denoise_ms: f64,
    pub decode_ms: f64,
    pub peak_mlx_bytes: usize,
    pub evaluations: usize,
    pub reused_steps: usize,
}

pub(crate) fn elapsed(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1_000.0
}

pub(crate) struct Engine<'a> {
    model: &'a Model,
    merged: Option<f32>,
    transformer: Transformer,
    vae: Vae,
    text: Option<TextEncoder>,
    features: Features,
    positive: Option<(String, Conditioning)>,
    negative: Option<(String, Conditioning)>,
    modulations: HashMap<u32, Modulation>,
    noise: Option<((u32, u64), Array)>,
    init_ms: f64,
}

impl<'a> Engine<'a> {
    pub(crate) fn load(
        model: &'a Model,
        merged: Option<f32>,
        cache: Option<PathBuf>,
    ) -> Result<Self> {
        let t = Instant::now();
        ensure!(
            Device::try_default()? == Device::gpu(),
            "this build requires MLX on the Metal GPU"
        );
        let mut weights = Weights::load(&model.transformer, model.precision)?;
        if let Some(adapter) = &model.adapter {
            weights.attach_lightning(adapter, merged)?;
        }
        let transformer =
            Transformer::new(&mut weights).context("loading Qwen-Image-2.1 transformer")?;
        weights.check_applied()?;
        drop(weights);
        let vae = Vae::new(&mut Weights::load(&model.vae, Precision::Stored)?)
            .context("loading Qwen-Image-2.1 VAE")?;
        Ok(Self {
            model,
            merged,
            transformer,
            vae,
            text: None,
            features: Features::new(cache),
            positive: None,
            negative: None,
            modulations: HashMap::new(),
            noise: None,
            init_ms: elapsed(t),
        })
    }

    fn embed(&mut self, prompt: &str, mode: TextMode) -> Result<Array> {
        let key = files::digest(&("prompt", mode, prompt))?;
        self.features.get(key, || {
            let encoder = match &self.text {
                Some(encoder) => encoder,
                None => {
                    let mut weights =
                        Weights::load(&self.model.text_encoder, self.model.precision)?;
                    self.text
                        .insert(TextEncoder::new(&mut weights, &self.model.root)?)
                }
            };
            encoder.encode(prompt, mode == TextMode::PreNorm)
        })
    }

    fn noise(&mut self, resolution: u32, seed: u64) -> Result<Array> {
        let id = (resolution, seed);
        if let Some((key, value)) = &self.noise
            && *key == id
        {
            return Ok(value.clone());
        }
        let tokens = (resolution as i32 / 16).pow(2);
        let value = random::normal::<f32>(&[1, tokens, 64], None, None, &random::key(seed)?)?
            .reshape(&[tokens, 64])?;
        self.noise = Some((id, value.clone()));
        Ok(value)
    }

    pub(crate) fn generate(
        &mut self,
        original: &RgbImage,
        input_id: &str,
        g: &Generation,
        trace: Option<&Path>,
        progress: &Progress,
    ) -> Result<(RgbImage, Timings)> {
        ensure!(
            g.lightning == 0.0 || self.model.adapter.is_some(),
            "nonzero strength requires the Lightning adapter"
        );
        ensure!(
            self.merged.is_none_or(|value| value == g.lightning),
            "cannot vary merged Lightning strength"
        );
        memory::reset_peak_memory()?;
        let mut times = Timings {
            init_ms: std::mem::take(&mut self.init_ms),
            ..Timings::default()
        };
        let start = Instant::now();
        let side = g.resolution as i32 / 16;
        let active = &g.sigmas[g.start..];
        let sigma = active[0];
        let dtype = if g.scheduler == Scheduler::Lightning {
            F32
        } else {
            BF16
        };
        let mut latents = if sigma == 1.0 {
            progress.stage("Preparing noise");
            self.noise(g.resolution, g.seed)?.as_dtype(dtype)?
        } else {
            progress.stage("Encoding image");
            let key = files::digest(&("latent", input_id, g.resolution))?;
            let encoded = self.features.get(key, || {
                if original.dimensions() == (g.resolution, g.resolution) {
                    self.vae.encode(original)
                } else {
                    let scaled = crate::resample::resize(original, g.resolution, g.resolution);
                    self.vae.encode(&scaled)
                }
            })?;
            ensure!(
                encoded.shape() == [side * side, 64] && encoded.dtype() == F32,
                "invalid cached input latent"
            );
            record(trace, "encoded", &encoded)?;
            let clean = encoded.as_dtype(dtype)?;
            if sigma == 0.0 {
                clean
            } else {
                let noise = self.noise(g.resolution, g.seed)?.as_dtype(dtype)?;
                record(trace, "noise", &noise)?;
                clean
                    .multiply(Array::from_f32(1.0 - sigma))?
                    .add(noise.multiply(Array::from_f32(sigma))?)?
                    .as_dtype(dtype)?
            }
        };
        latents.eval()?;
        record(trace, "initial", &latents)?;
        times.encode_ms = elapsed(start);

        if active.len() > 1 {
            progress.stage("Encoding prompt");
            let start = Instant::now();
            let prompt = self.embed(&g.prompt, g.text_mode)?;
            record(trace, "prompt", &prompt)?;
            let negative = g
                .negative
                .as_ref()
                .map(|p| self.embed(p, g.text_mode))
                .transpose()?;
            times.text_ms = elapsed(start);

            let start = Instant::now();
            progress.stage("Preparing attention");
            // Text encoder output is independent of LoRA. Transformer prefix K/V is not.
            let positive = condition(&mut self.positive, &self.transformer, g, &g.prompt, &prompt)?;
            let negative = match (g.negative.as_deref(), negative) {
                (Some(text), Some(array)) => Some(condition(
                    &mut self.negative,
                    &self.transformer,
                    g,
                    text,
                    &array,
                )?),
                _ => None,
            };
            let skip = if let Some(ratio) = g.ratio {
                self.transformer
                    .reuse_mask(&active[..active.len() - 1], ratio)?
            } else {
                stride_mask(active.len() - 1, g.stride)
            };
            let mut prediction = None;
            if self.modulations.len() + active.len() > 1024 {
                self.modulations.clear();
            }
            let mut steps = progress.steps(&skip);
            for (i, pair) in active.windows(2).enumerate() {
                if skip[i] {
                    times.reused_steps += 1;
                } else {
                    let modulation = match self.modulations.entry(pair[0].to_bits()) {
                        std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                        std::collections::hash_map::Entry::Vacant(e) => {
                            e.insert(self.transformer.modulation(pair[0])?)
                        }
                    };
                    let mut v = self.transformer.predict(&latents, modulation, positive)?;
                    times.evaluations += 1;
                    if let Some(negative) = negative {
                        let neg = self.transformer.predict(&latents, modulation, negative)?;
                        v = neg.add(
                            v.subtract(&neg)?
                                .multiply(Array::from_f32(g.guidance).as_dtype(BF16)?)?,
                        )?;
                        times.evaluations += 1;
                    }
                    prediction = Some(v);
                }
                let v = prediction
                    .as_ref()
                    .context("first active prediction cannot be skipped")?;
                latents = advance(g.scheduler, &latents, v, pair[0], pair[1])?;
                latents
                    .eval()
                    .with_context(|| format!("evaluating step {}", g.start + i))?;
                if let Some(dir) = trace {
                    record(Some(dir), &format!("prediction-{i:03}"), v)?;
                    record(Some(dir), &format!("latent-{i:03}"), &latents)?;
                }
                steps.advance(skip[i]);
            }
            times.denoise_ms = elapsed(start);
        }
        progress.stage("Decoding image");
        let start = Instant::now();
        let clean = self.vae.decode(&latents, side, side)?;
        times.decode_ms = elapsed(start);
        times.peak_mlx_bytes = memory::peak_memory()?;
        Ok((clean, times))
    }
}

fn condition<'a>(
    slot: &'a mut Option<(String, Conditioning)>,
    model: &Transformer,
    g: &Generation,
    prompt: &str,
    features: &Array,
) -> Result<&'a Conditioning> {
    let key = files::digest(&(prompt, g.text_mode, g.resolution, g.lightning))?;
    if slot.as_ref().is_none_or(|(id, _)| id != &key) {
        let side = g.resolution as i32 / 16;
        *slot = Some((key, model.prepare(features, side, side, g.lightning)?));
    }
    Ok(&slot.as_ref().context("missing conditioning")?.1)
}

fn stride_mask(steps: usize, stride: usize) -> Vec<bool> {
    (0..steps)
        .map(|i| {
            steps >= 16
                && stride > 1
                && (4..steps - 4).contains(&i)
                && !(i - 4).is_multiple_of(stride)
        })
        .collect()
}

#[test]
fn stride_preserves_both_ends_of_the_active_window() {
    assert!(!stride_mask(15, 3).contains(&true));
    let skipped = stride_mask(16, 3)
        .into_iter()
        .enumerate()
        .filter_map(|(i, skip)| skip.then_some(i))
        .collect::<Vec<_>>();
    assert_eq!(skipped, [5, 6, 8, 9, 11]);
}

fn advance(scheduler: Scheduler, x: &Array, v: &Array, t: f32, next: f32) -> Result<Array> {
    // These are algebraically equivalent Euler updates, but the rounding points
    // differ. Keep the LightX2V latent stream in FP32, not the transformer itself.
    let scalar = Array::from_f32;
    Ok(match scheduler {
        Scheduler::Seedvr2Euler => {
            let clean = x.subtract(v.multiply(scalar(t))?)?;
            if next == 0.0 {
                return Ok(clean);
            }
            let noise = x.add(v.multiply(scalar(1.0 - t))?)?;
            clean
                .multiply(scalar(1.0 - next))?
                .add(noise.multiply(scalar(next))?)?
        }
        Scheduler::Lightning => x.add(v.as_dtype(F32)?.multiply(scalar(next - t))?)?,
        Scheduler::Turbo => x
            .as_dtype(F32)?
            .add(v.as_dtype(F32)?.multiply(scalar(next - t))?)?
            .as_dtype(BF16)?,
        _ => x.add(
            v.as_dtype(x.dtype())?
                .multiply(scalar(next - t).as_dtype(x.dtype())?)?,
        )?,
    })
}

fn record(dir: Option<&Path>, name: &str, value: &Array) -> Result<()> {
    if let Some(dir) = dir {
        files::atomic(&dir.join(format!("{name}.safetensors")), |file| {
            Array::save_safetensors([(name, value)], None, file.path())?;
            Ok(())
        })?;
    }
    Ok(())
}
