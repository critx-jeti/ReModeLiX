//! Text-only Qwen3-VL-8B, adapted from OminiX-MLX qwen-image21-mlx's
//! text_encoder.rs and MFLUX's Qwen21PromptEncoder / Qwen3VLLanguageModel (MIT).
use std::path::Path;

use anyhow::{Context, Result, anyhow, ensure};
use mlx_rs::{
    Array, Dtype,
    fast::{self, ScaledDotProductAttentionMask},
    nn,
    ops::{concatenate, indexing::TryIndexOp},
};
use tokenizers::Tokenizer;

use crate::weights::{Linear, Qkv, Weights};

const LAYERS: usize = 36;
const VOCAB: i32 = 151_936;
const HEAD: i32 = 128;
const WIDTH: i32 = 32 * HEAD;
const KV: i32 = 8 * HEAD;
const FFN: i32 = 12_288;
const THETA: f32 = 5_000_000.0;
const EPS: f32 = 1e-6;
const SYSTEM: &str = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";
pub(crate) const MAX_PROMPT_BYTES: usize = 64 * 1024;
const MAX_TOKENS: usize = 2048; // MFLUX's Qwen21 tokenizer limit, including the template.

fn format_prompt(prompt: &str, pre_norm: bool) -> Result<String> {
    ensure!(
        prompt.len() <= MAX_PROMPT_BYTES,
        "prompt exceeds {MAX_PROMPT_BYTES} bytes"
    );
    let text = if prompt.is_empty() || (!pre_norm && prompt.trim().is_empty()) {
        " "
    } else {
        prompt
    };
    Ok(format!(
        "{SYSTEM}<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
    ))
}

fn validate_ids(ids: &[u32], drop_idx: usize) -> Result<()> {
    ensure!(
        ids.len() > drop_idx,
        "no tokens after the Qwen system prefix"
    );
    ensure!(
        ids.len() <= MAX_TOKENS,
        "templated prompt has {} tokens; maximum is {MAX_TOKENS}",
        ids.len()
    );
    ensure!(
        ids.iter().all(|&id| id < VOCAB as u32),
        "token ID outside the Qwen3-VL vocabulary"
    );
    Ok(())
}

pub(crate) struct TextEncoder {
    tokenizer: Tokenizer,
    drop_idx: usize,
    embed_tokens: Linear,
    layers: Vec<Layer>,
    norm: Array,
    inv_freq: Array,
}

impl TextEncoder {
    pub(crate) fn new(weights: &mut Weights, root: &Path) -> Result<Self> {
        let path = root.join("processor/tokenizer.json");
        let meta = path
            .metadata()
            .with_context(|| format!("reading {}", path.display()))?;
        ensure!(
            meta.is_file() && meta.len() <= 64 * 1024 * 1024,
            "expected a tokenizer file up to 64 MiB: {}",
            path.display()
        );
        let mut tokenizer =
            Tokenizer::from_file(&path).map_err(|e| anyhow!("loading {}: {e}", path.display()))?;
        // A single unpadded sequence; reject oversized input instead of losing the suffix.
        tokenizer
            .with_truncation(None)
            .map_err(|e| anyhow!("disabling truncation: {e}"))?;
        tokenizer.with_padding(None);
        ensure!(
            tokenizer.token_to_id("<|im_start|>") == Some(151_644)
                && tokenizer.token_to_id("<|im_end|>") == Some(151_645),
            "expected Qwen3-VL chat delimiters"
        );
        let drop_idx = tokenizer
            .encode_fast(SYSTEM, false)
            .map_err(|e| anyhow!("encoding Qwen system prefix: {e}"))?
            .len();
        ensure!(
            (1..MAX_TOKENS).contains(&drop_idx),
            "invalid system prefix length {drop_idx}"
        );

        let inv_freq = if let Some(freq) = weights.optional("rotary_emb.inv_freq") {
            ensure!(
                freq.shape() == [HEAD / 2] && freq.dtype().is_float(),
                "expected 64 floating-point rotary_emb.inv_freq entries"
            );
            freq.as_dtype(Dtype::Float32)?
        } else {
            // Diffusers checkpoints don't serialize the derived frequency buffer.
            let freqs: [f32; (HEAD / 2) as usize] =
                std::array::from_fn(|i| 1.0 / THETA.powf((2 * i) as f32 / HEAD as f32));
            Array::from_slice(&freqs, &[HEAD / 2])
        };
        Ok(Self {
            tokenizer,
            drop_idx,
            inv_freq,
            embed_tokens: weights.linear("embed_tokens", WIDTH, VOCAB)?,
            norm: weights.vector("norm.weight", WIDTH)?,
            layers: (0..LAYERS)
                .map(|i| Layer::new(weights, i))
                .collect::<Result<_>>()?,
        })
    }

    pub(crate) fn encode(&self, prompt: &str, pre_norm: bool) -> Result<Array> {
        let formatted = format_prompt(prompt, pre_norm)?;
        let tokens = self
            .tokenizer
            .encode_fast(formatted.as_str(), false)
            .map_err(|e| anyhow!("encoding Qwen prompt: {e}"))?;
        let ids = tokens.get_ids();
        validate_ids(ids, self.drop_idx)?;
        let len = ids.len() as i32;
        let mode = if pre_norm {
            Mode::PreNorm
        } else {
            Mode::mflux(len, &self.inv_freq)?
        };
        let mut hidden = self
            .embed_tokens
            .embedding(&Array::from_slice(ids, &[len]))?;
        for layer in &self.layers {
            hidden = layer.forward(&hidden, &mode)?;
        }
        // Keep the system context through all 36 layers. The final norm is token-local.
        let mut output = hidden.try_index((self.drop_idx as i32.., ..))?;
        if !pre_norm {
            output = mode.norm(&output, &self.norm)?;
        }
        output.eval()?;
        Ok(output)
    }
}

// The two reference pipelines also differ in where they round to BF16.
enum Mode {
    PreNorm,
    Mflux { cos: Array, sin: Array, eps: Array },
}

impl Mode {
    fn mflux(len: i32, inv_freq: &Array) -> Result<Self> {
        // Text uses the same position on all three mRoPE axes. Interleaving
        // identical ladders is a no-op, so one [sequence, head/2] table suffices.
        let positions = Array::arange::<_, f32>(None, len, None)?.reshape(&[len, 1])?;
        let angles = positions.multiply(inv_freq)?;
        Ok(Self::Mflux {
            cos: angles.cos()?.as_dtype(Dtype::Bfloat16)?,
            sin: angles.sin()?.as_dtype(Dtype::Bfloat16)?,
            eps: Array::from_f32(EPS),
        })
    }

    fn norm(&self, x: &Array, weight: &Array) -> Result<Array> {
        match self {
            Self::PreNorm => Ok(fast::rms_norm(
                x,
                Some(&weight.as_dtype(Dtype::Bfloat16)?),
                EPS,
            )?),
            Self::Mflux { eps, .. } => {
                // MLX's BF16 fast kernel rounds before the learned weight; MFLUX
                // multiplies it in FP32 and only then rounds the normalized result.
                let x = x.as_dtype(Dtype::Float32)?;
                let scale = x.square()?.mean_axis(-1, true)?.add(eps)?.rsqrt()?;
                Ok(x.multiply(scale)?
                    .multiply(weight)?
                    .as_dtype(Dtype::Bfloat16)?)
            }
        }
    }

    fn rotate(&self, x: &Array) -> Result<Array> {
        match self {
            Self::PreNorm => Ok(fast::rope(x, HEAD, false, THETA, 1.0, 0, None)?),
            Self::Mflux { cos, sin, .. } => {
                let a = x.try_index((.., .., .., ..HEAD / 2))?;
                let b = x.try_index((.., .., .., HEAD / 2..))?;
                let real = a.multiply(cos)?.subtract(b.multiply(sin)?)?;
                let imag = b.multiply(cos)?.add(a.multiply(sin)?)?;
                Ok(concatenate(&[real, imag], -1)?)
            }
        }
    }
}

struct Layer {
    input_norm: Array,
    post_norm: Array,
    q_norm: Array,
    k_norm: Array,
    qkv: Qkv,
    out: Linear,
    gate_up: Linear,
    down: Linear,
}

impl Layer {
    fn new(weights: &mut Weights, i: usize) -> Result<Self> {
        let layer = format!("layers.{i}");
        let attn = format!("{layer}.self_attn");
        let mlp = format!("{layer}.mlp");
        Ok(Self {
            input_norm: weights.vector(&format!("{layer}.input_layernorm.weight"), WIDTH)?,
            post_norm: weights
                .vector(&format!("{layer}.post_attention_layernorm.weight"), WIDTH)?,
            q_norm: weights.vector(&format!("{attn}.q_norm.weight"), HEAD)?,
            k_norm: weights.vector(&format!("{attn}.k_norm.weight"), HEAD)?,
            qkv: weights.qkv(
                [
                    &format!("{attn}.q_proj"),
                    &format!("{attn}.k_proj"),
                    &format!("{attn}.v_proj"),
                ],
                WIDTH,
                KV,
            )?,
            out: weights.linear(&format!("{attn}.o_proj"), WIDTH, WIDTH)?,
            gate_up: weights.fused(
                &[
                    (&format!("{mlp}.gate_proj"), FFN),
                    (&format!("{mlp}.up_proj"), FFN),
                ],
                WIDTH,
            )?,
            down: weights.linear(&format!("{mlp}.down_proj"), FFN, WIDTH)?,
        })
    }

    fn forward(&self, hidden: &Array, mode: &Mode) -> Result<Array> {
        let len = hidden.dim(0);
        let [q, k, v] = self
            .qkv
            .project(&mode.norm(hidden, &self.input_norm)?, 0.0)?;
        let heads = |projection: &Array, norm: Option<&Array>| -> Result<Array> {
            let mut x = projection.reshape(&[1, len, -1, HEAD])?;
            if let Some(weight) = norm {
                x = mode.norm(&x, weight)?;
            }
            x = x.transpose_axes(&[0, 2, 1, 3])?;
            if norm.is_some() {
                x = mode.rotate(&x)?;
            }
            if matches!(mode, Mode::Mflux { .. }) {
                x = x.as_dtype(Dtype::Float32)?;
            }
            Ok(x)
        };
        // MLX directly groups four query heads per KV head; no repetition or padding.
        let attention = fast::scaled_dot_product_attention(
            heads(&q, Some(&self.q_norm))?,
            heads(&k, Some(&self.k_norm))?,
            heads(&v, None)?,
            (HEAD as f32).sqrt().recip(),
            ScaledDotProductAttentionMask::Causal,
            None,
        )?
        .as_dtype(Dtype::Bfloat16)?
        .transpose_axes(&[0, 2, 1, 3])?
        .reshape(&[len, WIDTH])?;
        let residual = hidden.add(self.out.forward(&attention)?)?;
        let gu = self
            .gate_up
            .forward(&mode.norm(&residual, &self.post_norm)?)?;
        let act = nn::silu(gu.try_index((.., ..FFN))?)?.multiply(gu.try_index((.., FFN..))?)?;
        Ok(residual.add(self.down.forward(&act)?)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blank_prompt_retains_user_and_assistant_context() -> Result<()> {
        let empty = format!("{SYSTEM}<|im_start|>user\n <|im_end|>\n<|im_start|>assistant\n");
        assert_eq!(format_prompt("", true)?, empty);
        assert_eq!(format_prompt("\n\t", false)?, empty);
        assert!(format_prompt("\n\t", true)?.contains("user\n\n\t<|im_end|>"));
        assert!(format_prompt("  photo ", false)?.contains("user\n  photo <|im_end|>"));
        Ok(())
    }

    #[test]
    fn refuses_oversized_or_invalid_embedding_lookups() -> Result<()> {
        assert!(format_prompt(&" ".repeat(MAX_PROMPT_BYTES + 1), false).is_err());
        let ids = [VOCAB as u32 - 1; MAX_TOKENS + 1];
        validate_ids(&ids[..MAX_TOKENS], 12)?;
        assert!(validate_ids(&ids, 12).is_err());
        assert!(validate_ids(&ids[..12], 12).is_err());
        assert!(validate_ids(&[1, VOCAB as u32], 1).is_err());
        Ok(())
    }

    #[test]
    fn text_rope_pairs_half_heads_and_starts_at_zero() -> Result<()> {
        let mode = Mode::mflux(2, &Array::from_slice(&[1.0_f32; 64], &[64]))?;
        let mut heads = [0.0_f32; 256];
        heads[0] = 1.0;
        heads[128] = 1.0;
        heads[193] = 1.0;
        let x = Array::from_slice(&heads, &[1, 1, 2, HEAD]).as_dtype(Dtype::Bfloat16)?;
        let rotated = mode.rotate(&x)?.as_dtype(Dtype::Float32)?;
        let values = rotated.try_as_slice::<f32>()?;
        assert_eq!(&values[..128], &heads[..128]);
        assert!((values[128] - 1.0_f32.cos()).abs() < 0.003);
        assert!((values[129] + 1.0_f32.sin()).abs() < 0.003);
        assert!((values[192] - 1.0_f32.sin()).abs() < 0.003);
        assert!((values[193] - 1.0_f32.cos()).abs() < 0.003);
        Ok(())
    }
}
