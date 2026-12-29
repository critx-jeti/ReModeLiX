//! Single-device adaptation of OminiX-MLX qwen-image21-mlx/src/dit.rs.
//! As in MFLUX Qwen21, the causal text prefix runs separately at t=0.
use anyhow::{Result, ensure};
use mlx_rs::{
    Array, Dtype,
    fast::{self, ScaledDotProductAttentionMask},
    nn,
    ops::{self, broadcast_to, concatenate, indexing::TryIndexOp},
    transforms::{async_eval, compile::compile},
};

use crate::weights::{Linear, Qkv, Weights};

const LAYERS: usize = 32;
const HEADS: i32 = 32;
const HEAD_DIM: i32 = 128;
const DIM: i32 = HEADS * HEAD_DIM;
const INTER: i32 = 3 * DIM;
const CHANNELS: i32 = 64;
const EPS: f32 = 1e-6;
const BF16: Dtype = Dtype::Bfloat16;

struct Block {
    norm_q: Array,
    norm_k: Array,
    qkv: Qkv,
    attn_out: Linear,
    gate_proj: Linear,
    mlp_out: Linear,
}

impl Block {
    fn new(weights: &mut Weights, index: usize) -> Result<Self> {
        let p = format!("transformer_blocks.{index}");
        Ok(Self {
            norm_q: weights
                .vector(&format!("{p}.attn.norm_q.weight"), HEAD_DIM)?
                .as_dtype(BF16)?,
            norm_k: weights
                .vector(&format!("{p}.attn.norm_k.weight"), HEAD_DIM)?
                .as_dtype(BF16)?,
            qkv: weights.qkv(
                [
                    &format!("{p}.attn.to_q"),
                    &format!("{p}.attn.to_k"),
                    &format!("{p}.attn.to_v"),
                ],
                DIM,
                DIM,
            )?,
            attn_out: weights.linear(&format!("{p}.attn.to_out.0"), DIM, DIM)?,
            gate_proj: weights.fused(
                &[
                    (&format!("{p}.img_mlp.gate_layer"), INTER),
                    (&format!("{p}.img_mlp.proj"), INTER),
                ],
                DIM,
            )?,
            mlp_out: weights.linear(&format!("{p}.img_mlp.out"), INTER, DIM)?,
        })
    }
}

pub(crate) struct Transformer {
    text_norm: Array,
    text_in: Linear,
    text_out: Linear,
    image_in: Linear,
    rotary: Option<[Array; 3]>,
    frequencies: Array,
    time_in: Linear,
    time_out: Linear,
    modulation: Linear,
    blocks: Vec<Block>,
    norm_out: Linear,
    proj_out: Linear,
}

pub(crate) struct Modulation {
    attn_scale: Array,
    attn_gate: Array,
    mlp_scale: Array,
    mlp_gate: Array,
    out_scale: Array,
}

struct Kv {
    key: Array,
    value: Array,
}

pub(crate) struct Conditioning {
    prefix: Vec<Kv>,
    image_phase: Phase,
    lightning: f32,
}

enum Pass<'a> {
    Text(&'a mut Vec<Kv>),
    Image(&'a [Kv]),
}

impl Pass<'_> {
    fn attend(&mut self, layer: usize, q: Array, k: Array, v: Array) -> Result<Array> {
        let scale = (HEAD_DIM as f32).sqrt().recip();
        match self {
            Self::Text(prefix) => {
                // Compact the strided views so V doesn't retain the fused QKV projection.
                let key = k.contiguous()?;
                let value = v.contiguous()?;
                let out = fast::scaled_dot_product_attention(
                    q,
                    &key,
                    &value,
                    scale,
                    ScaledDotProductAttentionMask::Causal,
                    None,
                )?;
                prefix.push(Kv { key, value });
                Ok(out)
            }
            Self::Image(prefix) => {
                let key = concatenate(&[&prefix[layer].key, &k], 2)?;
                let value = concatenate(&[&prefix[layer].value, &v], 2)?;
                Ok(fast::scaled_dot_product_attention(
                    q,
                    key,
                    value,
                    scale,
                    None::<ScaledDotProductAttentionMask>,
                    None,
                )?)
            }
        }
    }
}

// Older MFLUX packs include the original FP32 rotary tables. Use them when
// available: a one-ULP sine difference can cross a BF16 rounding boundary.
struct Phase {
    cos: Array,
    sin: Array,
}

impl Phase {
    fn new(interleaved: Array) -> Result<Self> {
        let pairs = interleaved.reshape(&[-1, 1, HEAD_DIM / 2, 2])?;
        Ok(Self {
            cos: pairs.try_index((.., .., .., 0))?.contiguous()?,
            sin: pairs.try_index((.., .., .., 1))?.contiguous()?,
        })
    }
}

fn rotary_tables(weights: &mut Weights) -> Result<Option<[Array; 3]>> {
    let Some(cos) = weights.optional("pos_embed.cos_tables.0") else {
        return Ok(None);
    };
    let axis = |weights: &mut Weights, i: usize, cos: Array, width: i32| -> Result<Array> {
        let sin = weights.take(&format!("pos_embed.sin_tables.{i}"))?;
        ensure!(
            cos.shape() == [9216, width]
                && sin.shape() == cos.shape()
                && cos.dtype() == Dtype::Float32
                && sin.dtype() == cos.dtype(),
            "invalid Qwen rotary table on axis {i}"
        );
        Ok(ops::stack(&[cos, sin], -1)?.reshape(&[9216, 2 * width])?)
    };
    let rows = weights.take("pos_embed.cos_tables.1")?;
    let cols = weights.take("pos_embed.cos_tables.2")?;
    Ok(Some([
        axis(weights, 0, cos, 8)?,
        axis(weights, 1, rows, 28)?,
        axis(weights, 2, cols, 28)?,
    ]))
}

fn axis_phase<const PAIRS: usize>(table: Option<&Array>, start: i32, count: i32) -> Result<Array> {
    if let Some(table) = table {
        let rows = Array::from_iter((start..start + count).map(|p| p.rem_euclid(9216)), &[count]);
        return Ok(table.take_axis(rows, 0)?);
    }
    let omega: [f32; PAIRS] =
        std::array::from_fn(|i| 10_000.0_f32.powf(i as f32 / PAIRS as f32).recip());
    let mut table = Vec::with_capacity(count as usize * PAIRS * 2);
    for pos in start..start + count {
        for &freq in &omega {
            let (sin, cos) = (pos as f32 * freq).sin_cos();
            table.extend([cos, sin]);
        }
    }
    Ok(Array::from_slice(&table, &[count, 2 * PAIRS as i32]))
}

fn phases(tables: Option<&[Array; 3]>, length: i32, h: i32, w: i32) -> Result<(Phase, Phase)> {
    // MFLUX indexes positions 0..8192 and -1024..0, with odd grids biased negative.
    ensure!((1..8192).contains(&length), "invalid text length {length}");
    ensure!(
        (1..=2048).contains(&h) && (1..=2048).contains(&w),
        "invalid latent grid {h}x{w}"
    );
    let axis = |i: usize| tables.map(|t| &t[i]);
    let frame = axis_phase::<8>(axis(0), 0, length)?;
    let spatial = axis_phase::<28>(axis(1), 0, length)?;
    let text = Phase::new(concatenate(&[&frame, &spatial, &spatial], -1)?)?;

    let frame = broadcast_to(axis_phase::<8>(axis(0), length, 1)?, &[h, w, 16])?;
    let rows = axis_phase::<28>(axis(1), h / 2 - h, h)?.reshape(&[h, 1, 56])?;
    let rows = broadcast_to(rows, &[h, w, 56])?;
    let cols = broadcast_to(axis_phase::<28>(axis(2), w / 2 - w, w)?, &[h, w, 56])?;
    let image = Phase::new(concatenate(&[frame, rows, cols], -1)?)?;
    Ok((text, image))
}

fn rotate(x: &Array, phase: &Phase) -> Result<Array> {
    // Do the four real products in FP32 before adding or subtracting. Complex
    // Metal multiplication contracts those operations and changes later blocks.
    let pairs = x
        .as_dtype(Dtype::Float32)?
        .reshape(&[1, x.dim(1), x.dim(2), HEAD_DIM / 2, 2])?;
    let a = pairs.try_index((.., .., .., .., 0))?;
    let b = pairs.try_index((.., .., .., .., 1))?;
    let real = a.multiply(&phase.cos)?.subtract(b.multiply(&phase.sin)?)?;
    let imag = a.multiply(&phase.sin)?.add(b.multiply(&phase.cos)?)?;
    Ok(ops::stack(&[real, imag], -1)?
        .reshape(&[1, -1, x.dim(2), HEAD_DIM])?
        .as_dtype(BF16)?)
}

fn frequencies() -> Array {
    Array::from_iter(
        (0..128).map(|k| (-10_000.0_f64.ln() * k as f64 / 128.0).exp() as f32),
        &[128],
    )
}

fn timestep(sigmas: &[f32], frequencies: &Array) -> Result<Array> {
    ensure!(
        sigmas.iter().all(|s| (0.0..=1.0).contains(s)),
        "sigma must be in [0, 1]"
    );
    let times = Array::from_slice(sigmas, &[i32::try_from(sigmas.len())?, 1]);
    let angles = times
        .multiply(Array::from_f32(1000.0))?
        .multiply(frequencies)?;
    Ok(concatenate(&[angles.cos()?, angles.sin()?], -1)?.as_dtype(BF16)?)
}

impl Transformer {
    pub(crate) fn new(weights: &mut Weights) -> Result<Self> {
        let text_norm = weights
            .vector("txt_in.text_norm.weight", DIM)?
            .as_dtype(Dtype::Float32)?
            .add(Array::from_f32(1.0))?;
        Ok(Self {
            text_norm,
            text_in: weights.linear("txt_in.in_layer", DIM, DIM)?,
            text_out: weights.linear("txt_in.out_layer", DIM, DIM)?,
            image_in: weights.linear("img_in", CHANNELS, DIM)?,
            rotary: rotary_tables(weights)?,
            frequencies: frequencies(),
            time_in: weights.linear("time_text_embed.timestep_embedder.linear_1", 256, DIM)?,
            time_out: weights.linear("time_text_embed.timestep_embedder.linear_2", DIM, DIM)?,
            modulation: weights.linear("modulation.1", DIM, 4 * DIM)?,
            blocks: (0..LAYERS)
                .map(|i| Block::new(weights, i))
                .collect::<Result<_>>()?,
            norm_out: weights.linear("norm_out.linear", DIM, DIM)?,
            proj_out: weights.linear("proj_out", DIM, CHANNELS)?,
        })
    }

    fn time_embedding(&self, sigmas: &[f32]) -> Result<Array> {
        let features = timestep(sigmas, &self.frequencies)?;
        self.time_out
            .forward(&nn::silu(self.time_in.forward(&features)?)?)
    }

    pub(crate) fn reuse_mask(&self, sigmas: &[f32], ratio: f64) -> Result<Vec<bool>> {
        // TeaCache scores the second linear's output, before modulation SiLU.
        let signals = self.time_embedding(sigmas)?.as_dtype(Dtype::Float32)?;
        let (rows, _) = signals
            .try_as_slice::<f32>()?
            .as_chunks::<{ DIM as usize }>();
        crate::schedule::skip_steps(rows, ratio)
    }

    pub(crate) fn modulation(&self, sigma: f32) -> Result<Modulation> {
        // Match the joint [image, text] conditioning pass even with prefix
        // caching. A single row dispatches a differently rounded Q4 GEMV.
        let activation = nn::silu(self.time_embedding(&[sigma, 0.0])?)?;
        let parts = self
            .modulation
            .forward(&activation)?
            .try_index(0)?
            .split_equal(4, 0)?;
        let one = Array::from_f32(1.0).as_dtype(BF16)?;
        Ok(Modulation {
            attn_scale: parts[0].add(&one)?,
            attn_gate: ops::tanh(&parts[1])?,
            mlp_scale: parts[2].add(&one)?,
            mlp_gate: ops::tanh(&parts[3])?,
            out_scale: self
                .norm_out
                .forward(&activation)?
                .try_index(0)?
                .add(&one)?,
        })
    }

    pub(crate) fn prepare(
        &self,
        embeddings: &Array,
        h: i32,
        w: i32,
        lightning: f32,
    ) -> Result<Conditioning> {
        ensure!(
            embeddings.ndim() == 2 && embeddings.dim(1) == DIM && embeddings.dtype() == BF16,
            "expected BF16 text embeddings [length, {DIM}], got {:?} {:?}",
            embeddings.dtype(),
            embeddings.shape()
        );
        ensure!(
            lightning.is_finite() && lightning >= 0.0,
            "invalid Lightning scale {lightning}"
        );
        let (text_phase, image_phase) = phases(self.rotary.as_ref(), embeddings.dim(0), h, w)?;
        let x = embeddings.as_dtype(Dtype::Float32)?;
        let inv_rms = x
            .multiply(&x)?
            .mean_axis(-1, true)?
            .add(Array::from_f32(EPS))?
            .rsqrt()?;
        let x = x
            .multiply(inv_rms)?
            .multiply(&self.text_norm)?
            .as_dtype(BF16)?;
        let x = self
            .text_out
            .forward(&nn::gelu_approximate(self.text_in.forward(&x)?)?)?;
        let mut prefix = Vec::with_capacity(LAYERS);
        self.run_blocks(
            x,
            &self.modulation(0.0)?,
            &text_phase,
            lightning,
            Pass::Text(&mut prefix),
        )?;
        // Schedule only the retained results: the last text block's residual
        // and MLP are not dependencies of its K/V and need not be evaluated.
        async_eval(
            prefix
                .iter()
                .flat_map(|kv| [&kv.key, &kv.value])
                .chain([&image_phase.cos, &image_phase.sin]),
        )?;
        Ok(Conditioning {
            prefix,
            image_phase,
            lightning,
        })
    }

    pub(crate) fn predict(
        &self,
        latents: &Array,
        step: &Modulation,
        condition: &Conditioning,
    ) -> Result<Array> {
        let tokens = condition.image_phase.cos.dim(0);
        ensure!(
            latents.shape() == [tokens, CHANNELS] && latents.dtype().is_float(),
            "expected packed latents [{tokens}, {CHANNELS}], got {:?} {:?}",
            latents.dtype(),
            latents.shape()
        );
        let x = self.image_in.forward(&latents.as_dtype(BF16)?)?;
        let x = self.run_blocks(
            x,
            step,
            &condition.image_phase,
            condition.lightning,
            Pass::Image(&condition.prefix),
        )?;
        self.proj_out
            .forward(&fast::layer_norm(x, &step.out_scale, None, EPS)?)
    }

    fn run_blocks(
        &self,
        mut x: Array,
        m: &Modulation,
        phase: &Phase,
        lightning: f32,
        mut pass: Pass<'_>,
    ) -> Result<Array> {
        let shape = [1, x.dim(0), HEADS, HEAD_DIM];
        let qk = |flat: &Array, norm: &Array| -> Result<Array> {
            let normalized = fast::rms_norm(flat.reshape(&shape)?, Some(norm), EPS)?;
            Ok(rotate(&normalized, phase)?.swap_axes(1, 2)?)
        };
        // Fuse the pointwise work without capturing any projections or adapter state.
        let mut swiglu = compile(
            |(gate, proj): (&Array, &Array)| gate.multiply(nn::sigmoid(gate)?)?.multiply(proj),
            true,
        );
        let mut residual = compile(
            |(x, gate, y): (&Array, &Array, &Array)| x.add(gate.multiply(y)?),
            true,
        );
        for (i, block) in self.blocks.iter().enumerate() {
            let input = fast::layer_norm(&x, &m.attn_scale, None, EPS)?;
            let qkv = block.qkv.project(&input, lightning)?;
            let q = qk(&qkv[0], &block.norm_q)?;
            let k = qk(&qkv[1], &block.norm_k)?;
            let v = qkv[2].reshape(&shape)?.swap_axes(1, 2)?;
            let attended = pass
                .attend(i, q, k, v)?
                .swap_axes(1, 2)?
                .reshape(&[shape[1], DIM])?;
            let out = block.attn_out.forward_with_scale(&attended, lightning)?;
            x = residual((&x, &m.attn_gate, &out))?;

            let input = fast::layer_norm(&x, &m.mlp_scale, None, EPS)?;
            let parts = block.gate_proj.forward(&input)?.split_equal(2, -1)?;
            let out = block.mlp_out.forward(&swiglu((&parts[0], &parts[1]))?)?;
            x = residual((&x, &m.mlp_gate, &out))?;
        }
        Ok(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn odd_rectangular_grid_rotates_adjacent_pairs_on_the_right_axes() -> Result<()> {
        let (text, image) = phases(None, 2, 3, 2)?;
        let pair = Array::from_slice(&[0.0_f32, 1.0], &[2]);
        let x = broadcast_to(pair, &[1, 1, 1, HEAD_DIM / 2, 2])?.reshape(&[1, 1, 1, HEAD_DIM])?;
        let text = rotate(&x, &text)?.as_dtype(Dtype::Float32)?;
        let image = rotate(&x, &image)?.as_dtype(Dtype::Float32)?;
        let text = text.try_as_slice::<f32>()?;
        let image = image.try_as_slice::<f32>()?;
        let check = |data: &[f32], offset: usize, angle: f32| {
            assert!((data[offset] + angle.sin()).abs() < 0.003);
            assert!((data[offset + 1] - angle.cos()).abs() < 0.003);
        };
        for axis in [0, 16, 72] {
            check(text, 128 + axis, 1.0);
        }
        check(image, 0, 2.0);
        check(image, 4, 0.2);
        check(image, 16, -2.0);
        check(image, 72, -1.0);
        check(image, 128 + 72, 0.0);
        check(image, 5 * 128 + 16, 0.0);
        Ok(())
    }

    #[test]
    fn causal_text_and_unmasked_image_share_the_same_prefix() -> Result<()> {
        // Zero Q/K make each result the mean over just its visible values.
        let rows = |values: [f32; 2]| -> Result<Array> {
            let x = Array::from_slice(&values, &[1, 1, 2, 1]);
            Ok(broadcast_to(x, &[1, 1, 2, HEAD_DIM])?.as_dtype(BF16)?)
        };
        let mut prefix = Vec::new();
        let text =
            Pass::Text(&mut prefix).attend(0, rows([0.; 2])?, rows([0.; 2])?, rows([2., 6.])?)?;
        let image =
            Pass::Image(&prefix).attend(0, rows([0.; 2])?, rows([0.; 2])?, rows([10., 14.])?)?;
        let text = text.as_dtype(Dtype::Float32)?;
        let image = image.as_dtype(Dtype::Float32)?;
        let text = text.try_as_slice::<f32>()?;
        assert_eq!((text[0], text[128]), (2., 4.));
        assert!(image.try_as_slice::<f32>()?.iter().all(|&x| x == 8.));
        Ok(())
    }

    #[test]
    fn timestep_uses_unrounded_sigma_and_cosine_first() -> Result<()> {
        let t = timestep(&[0.0, 0.999], &frequencies())?;
        assert_eq!(t.dtype(), BF16);
        let t = t.as_dtype(Dtype::Float32)?;
        let data = t.try_as_slice::<f32>()?;
        assert_eq!((data[0], data[128]), (1.0, 0.0));
        assert!((data[256] - 999.0_f32.cos()).abs() < 0.003);
        assert!((data[384 + 64] - 9.99_f32.sin()).abs() < 0.003);
        Ok(())
    }
}
