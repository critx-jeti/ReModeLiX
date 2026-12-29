//! Single-frame Qwen-Image-2.1 VAE, NHWC throughout. Decoder structure adapted
//! from OminiX-MLX qwen-image21-mlx/src/vae.rs (MIT). Encoder and FP32 math
//! follow MFLUX's Qwen21VAE text path (AutoencoderKLQwenImage21 architecture,
//! Qwen and Hugging Face teams, Apache-2.0).

mod parameters;

use anyhow::{Context, Result, ensure};
use image::RgbImage;
use mlx_rs::{
    Array, nn,
    ops::{self, indexing::TryIndexOp},
};

pub(crate) struct Vae {
    mean: Array,
    std: Array,
    enc_in: Conv,
    down: Vec<Stage>,
    enc_mid: MidBlock,
    enc_out: NormConv,
    quant: Conv,
    post_quant: Conv,
    dec_in: Conv,
    dec_mid: MidBlock,
    up: Vec<Stage>,
    dec_out: NormConv,
}

struct Conv {
    weight: Array,
    bias: Array,
}

impl Conv {
    fn forward(&self, x: &Array) -> Result<Array> {
        let pad = self.weight.shape()[1] / 2;
        Ok(ops::conv2d(x, &self.weight, None, (pad, pad), None, None)?.add(&self.bias)?)
    }

    fn downsample(&self, x: &Array) -> Result<Array> {
        let x = ops::pad(x, &[(0, 0), (0, 1), (0, 1), (0, 0)], None, None)?;
        Ok(ops::conv2d(x, &self.weight, (2, 2), None, None, None)?.add(&self.bias)?)
    }
}

struct Norm {
    gamma: Array,
    scale: Array,
}

impl Norm {
    fn forward(&self, x: &Array) -> Result<Array> {
        // Unlike standard RMSNorm, the epsilon is a floor on the L2 norm.
        let norm = x.square()?.sum_axis(-1, true)?.sqrt()?;
        let unit = x.divide(ops::maximum(norm, Array::from_f32(1e-12))?)?;
        Ok(unit.multiply(&self.scale)?.multiply(&self.gamma)?)
    }
}

struct NormConv {
    norm: Norm,
    conv: Conv,
}

impl NormConv {
    fn forward(&self, x: &Array) -> Result<Array> {
        self.conv.forward(&nn::silu(self.norm.forward(x)?)?)
    }
}

struct Residual {
    first: NormConv,
    second: NormConv,
    skip: Option<Conv>,
}

impl Residual {
    fn forward(&self, x: Array) -> Result<Array> {
        let y = self.second.forward(&self.first.forward(&x)?)?;
        let skip = match &self.skip {
            Some(conv) => conv.forward(&x)?,
            None => x,
        };
        Ok(y.add(skip)?)
    }
}

struct MidBlock {
    first: Residual,
    norm: Norm,
    qkv: Conv,
    proj: Conv,
    second: Residual,
}

impl MidBlock {
    fn forward(&self, x: Array) -> Result<Array> {
        let x = self.first.forward(x)?;
        let qkv = self.qkv.forward(&self.norm.forward(&x)?)?;
        let y = self.proj.forward(&attention(&qkv)?)?;
        self.second.forward(y.add(x)?)
    }
}

fn attention(qkv: &Array) -> Result<Array> {
    let (h, w, c) = (qkv.shape()[1], qkv.shape()[2], qkv.shape()[3] / 3);
    let n = h * w;
    let qkv = qkv.reshape(&[1, n, 3, c])?;
    let q = qkv.try_index((.., .., 0, ..))?;
    let kt = qkv.try_index((.., .., 1, ..))?.transpose_axes(&[0, 2, 1])?;
    let v = qkv.try_index((.., .., 2, ..))?;
    let scale = Array::from_f32((c as f32).sqrt().recip());
    // Bound a score matrix to 64 MiB. Only split queries; every softmax
    // must still include all image positions, even at strip boundaries.
    let y = strips(&q, ((1 << 24) / n).max(1), 0, (1, 1), |query| {
        let scores = query.matmul(&kt)?.multiply(&scale)?;
        Ok(ops::softmax_axis(scores, -1, false)?.matmul(&v)?)
    })?;
    Ok(y.reshape(&[1, h, w, c])?)
}

enum Sampling {
    Down { conv: Conv, temporal: bool },
    Up { conv: Conv, temporal: bool },
    IdentitySkip,
    Plain,
}

struct Stage {
    layers: Vec<Residual>,
    sampling: Sampling,
}

impl Stage {
    fn forward(&self, x: Array) -> Result<Array> {
        let mut y = x.clone();
        for layer in &self.layers {
            y = layer.forward(y)?;
        }
        match &self.sampling {
            Sampling::Down { conv, temporal } => {
                Ok(conv.downsample(&y)?.add(avg_down(&x, *temporal)?)?)
            }
            Sampling::Up { conv, temporal } => {
                add_dup_up(&x, &conv.forward(&nearest(&y)?)?, *temporal)
            }
            Sampling::IdentitySkip => Ok(y.add(x)?),
            Sampling::Plain => Ok(y),
        }
    }
}

fn avg_down(x: &Array, temporal: bool) -> Result<Array> {
    let (h, w, c) = (x.shape()[1] / 2, x.shape()[2] / 2, x.shape()[3]);
    let mean = x.reshape(&[1, h, 2, w, 2, c])?.mean_axes(&[2, 4], false)?;
    if !temporal {
        return Ok(mean);
    }
    // The causal zero frame and the image are separate groups of four
    // spatial samples per input channel: [0, mean(c0), 0, mean(c1), ...].
    let grouped = mean.reshape(&[h, w, c, 1])?;
    Ok(
        ops::pad(grouped, &[(0, 0), (0, 0), (0, 0), (1, 0)], None, None)?.reshape(&[
            1,
            h,
            w,
            2 * c,
        ])?,
    )
}

fn nearest(x: &Array) -> Result<Array> {
    let (h, w, c) = (x.shape()[1], x.shape()[2], x.shape()[3]);
    let expanded = x.reshape(&[1, h, 1, w, 1, c])?;
    Ok(ops::broadcast_to(expanded, &[1, h, 2, w, 2, c])?.reshape(&[1, 2 * h, 2 * w, c])?)
}

fn add_dup_up(x: &Array, y: &Array, temporal: bool) -> Result<Array> {
    let (h, w, c) = (x.shape()[1], x.shape()[2], y.shape()[3]);
    // Broadcast into the two subpixel axes instead of allocating the repeated
    // image. At a channel halving, a pair is either two temporal slots (keep
    // the last one) or the upper and lower rows of the 2x2 output cell.
    let skip = if x.shape()[3] == c {
        x.reshape(&[1, h, 1, w, 1, c])?
    } else {
        let pairs = x.reshape(&[1, h, w, c, 2])?;
        if temporal {
            pairs
                .try_index((.., .., .., .., 1))?
                .reshape(&[1, h, 1, w, 1, c])?
        } else {
            pairs
                .transpose_axes(&[0, 1, 4, 2, 3])?
                .reshape(&[1, h, 2, w, 1, c])?
        }
    };
    Ok(y.reshape(&[1, h, 2, w, 2, c])?
        .add(skip)?
        .reshape(y.shape())?)
}

// `ratio` is output rows per input rows. Inputs, core boundaries and halos
// align to the denominator so a strided convolution never shifts phase.
fn strips(
    x: &Array,
    rows: i32,
    halo: i32,
    ratio: (i32, i32),
    apply: impl Fn(&Array) -> Result<Array>,
) -> Result<Array> {
    let height = x.shape()[1];
    if height <= rows + 2 * halo {
        return apply(x);
    }
    x.eval()?;
    let mut parts = Vec::new();
    for top in (0..height).step_by(rows as usize) {
        let bottom = (top + rows).min(height);
        let start = (top - halo).max(0);
        let end = (bottom + halo).min(height);
        let y = apply(&x.try_index((.., start..end))?)?;
        let part = if halo == 0 {
            y
        } else {
            // Gather only the core so the halo allocations can be released.
            let offset = |row| (row - start) / ratio.1 * ratio.0;
            y.take_axis(
                Array::arange::<i32, i32>(offset(top), offset(bottom), 1)?,
                1,
            )?
        };
        part.eval()?;
        parts.push(part);
    }
    Ok(ops::concatenate(&parts, 1)?)
}

fn stages(mut x: Array, blocks: &[Stage]) -> Result<Array> {
    for block in blocks {
        x = block.forward(x)?;
        x.eval()?;
    }
    Ok(x)
}

fn check_grid(h: i32, w: i32) -> Result<()> {
    ensure!(
        h > 0 && w > 0,
        "VAE needs a positive latent grid, got {h}x{w}"
    );
    ensure!(
        i64::from(h) * i64::from(w) <= i64::from(i32::MAX) / (16 * 16 * 4),
        "VAE image too large for MLX indexing: {h}x{w} latent grid"
    );
    Ok(())
}

fn check_finite(x: &Array, name: &str) -> Result<()> {
    ensure!(
        x.is_finite()?.all(false)?.try_item_exact::<bool>()?,
        "non-finite {name}"
    );
    Ok(())
}

fn input_rgba(image: &RgbImage) -> Result<Array> {
    let h = i32::try_from(image.height())?;
    let w = i32::try_from(image.width())?;
    ensure!(
        h % 16 == 0 && w % 16 == 0,
        "VAE image dimensions must be multiples of 16, got {w}x{h}"
    );
    check_grid(h / 16, w / 16)?;
    let input = Array::from_slice(&image.as_raw()[..(h * w * 3) as usize], &[1, h, w, 3]);
    let rgb = input
        .as_type::<f32>()?
        .divide(Array::from_f32(127.5))?
        .subtract(Array::from_f32(1.0))?;
    Ok(ops::pad(
        rgb,
        &[(0, 0), (0, 0), (0, 0), (0, 1)],
        Array::from_f32(1.0),
        None,
    )?)
}

fn output_rgb(rgba: &Array) -> Result<RgbImage> {
    let mut bytes = Vec::with_capacity(rgba.size() / 4 * 3);
    for pixel in rgba.try_as_slice::<f32>()?.as_chunks::<4>().0 {
        ensure!(
            pixel.iter().all(|v| v.is_finite()),
            "non-finite VAE decoder output"
        );
        for &value in &pixel[..3] {
            let unit = (value * 0.5 + 0.5).clamp(0.0, 1.0);
            bytes.push((unit * 255.0).round_ties_even() as u8);
        }
    }
    RgbImage::from_raw(rgba.shape()[2] as u32, rgba.shape()[1] as u32, bytes)
        .context("unexpected VAE decoder output shape")
}

impl Vae {
    pub(crate) fn encode(&self, image: &RgbImage) -> Result<Array> {
        let rgba = input_rgba(image)?;
        // The input convolution and two residuals reach five rows, then the
        // right/bottom-padded stride-2 kernel requires one more aligned row.
        let rows = (262_144 / rgba.shape()[2]).max(16) & !1;
        let x = strips(&rgba, rows, 6, (1, 2), |part| {
            self.down[0].forward(self.enc_in.forward(part)?)
        })?;
        let x = stages(x, &self.down[1..])?;
        let moments = self.enc_out.forward(&self.enc_mid.forward(x)?)?;
        let moments = self.quant.forward(&moments)?.reshape(&[-1, 128])?;
        // Deterministic posterior mode, not a random draw from log variance.
        let latents = moments
            .try_index((.., ..64))?
            .subtract(&self.mean)?
            .divide(&self.std)?;
        check_finite(&latents, "VAE encoder output")?;
        Ok(latents)
    }

    pub(crate) fn decode(&self, latents: &Array, h: i32, w: i32) -> Result<RgbImage> {
        check_grid(h, w)?;
        ensure!(
            latents.shape() == [h * w, 64] && latents.dtype().is_float(),
            "expected floating VAE latents [{}, 64], got {:?} {:?}",
            h * w,
            latents.dtype(),
            latents.shape()
        );
        check_finite(latents, "VAE decoder input")?;
        let z = latents
            .as_type::<f32>()?
            .multiply(&self.std)?
            .add(&self.mean)?
            .reshape(&[1, h, w, 64])?;
        let x = self.dec_in.forward(&self.post_quant.forward(&z)?)?;
        let mid = self.dec_mid.forward(x)?;
        // Attention is global. Everything after it is local: two 4x passes,
        // with six 3x3 convs per stage, a 3x3 after each nearest doubling and
        // one final 3x3. Working backwards gives halos of 12 and 16 rows.
        let low = strips(&mid, (6400 / w).max(16), 12, (4, 1), |part| {
            stages(part.clone(), &self.up[..2])
        })?;
        let rgba = strips(&low, (16_384 / (4 * w)).max(16), 16, (4, 1), |part| {
            self.dec_out.forward(&stages(part.clone(), &self.up[2..])?)
        })?;
        output_rgb(&rgba.contiguous()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn channel_norm_floors_the_length_not_the_variance() -> Result<()> {
        let norm = Norm {
            gamma: Array::from_slice(&[1_f32, 2.], &[2]),
            scale: Array::from_f32(2_f32.sqrt()),
        };
        let x = Array::from_slice(&[3_f32, 4., 0., 0., 1e-14, 0.], &[1, 1, 3, 2]);
        let y = norm.forward(&x)?;
        let expected = [0.6, 1.6, 0., 0., 0.01, 0.];
        for (&value, factor) in y.try_as_slice::<f32>()?.iter().zip(expected) {
            assert!((value - factor * 2_f32.sqrt()).abs() < 1e-6);
        }
        Ok(())
    }

    #[test]
    fn temporal_shortcuts_keep_the_causal_frame() -> Result<()> {
        let x = Array::from_slice(&[1_f32, 10., 2., 20., 3., 30., 4., 40.], &[1, 2, 2, 2]);
        let down = avg_down(&x, true)?;
        assert_eq!(down.try_as_slice::<f32>()?, &[0., 2.5, 0., 25.]);
        let y = Array::ones::<f32>(&[1, 2, 2, 2])?;
        let up = add_dup_up(&down, &y, true)?;
        assert_eq!(
            up.try_as_slice::<f32>()?,
            &[3.5, 26., 3.5, 26., 3.5, 26., 3.5, 26.]
        );
        Ok(())
    }

    #[test]
    fn spatial_shortcut_maps_channel_pairs_to_rows() -> Result<()> {
        let x = Array::from_slice(&[1_f32, 2., 3., 4.], &[1, 1, 2, 2]);
        let y = Array::zeros::<f32>(&[1, 2, 4, 1])?;
        let up = add_dup_up(&x, &y, false)?;
        assert_eq!(up.try_as_slice::<f32>()?, &[1., 1., 3., 3., 2., 2., 4., 4.]);
        Ok(())
    }

    #[test]
    fn attention_softmax_spans_the_spatial_axis() -> Result<()> {
        let qkv = Array::from_slice(&[0_f32, 0., 3., 1., 2_f32.ln(), 9.], &[1, 1, 2, 3]);
        let result = attention(&qkv)?;
        let values = result.try_as_slice::<f32>()?;
        assert!((values[0] - 6.).abs() < 1e-5 && (values[1] - 7.).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn strips_preserve_stride_phase_and_bottom_padding() -> Result<()> {
        let x = Array::arange::<i32, f32>(0, 28, 1)?.reshape(&[1, 14, 2, 1])?;
        let conv = Conv {
            weight: Array::ones::<f32>(&[1, 3, 3, 1])?,
            bias: Array::zeros::<f32>(&[1])?,
        };
        let result = strips(&x, 4, 2, (1, 2), |part| conv.downsample(part))?;
        assert_eq!(
            result.try_as_slice::<f32>()?,
            &[15., 39., 63., 87., 111., 135., 102.]
        );
        Ok(())
    }

    #[test]
    fn pixel_limits_round_to_even_and_reject_nonfinite() -> Result<()> {
        let tie = 2_f32 * (128.5 / 255.) - 1.;
        let rgba = Array::from_slice(&[-2_f32, 0., 2., -1., -0.5, 0.5, tie, 0.], &[1, 1, 2, 4]);
        assert_eq!(output_rgb(&rgba)?.into_raw(), [0, 128, 255, 64, 191, 128]);
        let bad = Array::from_slice(&[f32::INFINITY, 0., 0., 1.], &[1, 1, 1, 4]);
        assert!(output_rgb(&bad).is_err());
        assert!(input_rgba(&RgbImage::new(16, 15)).is_err());
        assert!(check_grid(i32::MAX, i32::MAX).is_err());
        Ok(())
    }
}
