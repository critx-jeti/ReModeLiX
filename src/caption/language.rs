//! Qwen3-VL-2B-Instruct, single-image prefill followed by greedy text decoding.
use anyhow::{Context, Result, anyhow, ensure};
use mlx_rs::{
    Array, Dtype,
    fast::{self, ScaledDotProductAttentionMask},
    nn,
    ops::{
        self, concatenate,
        indexing::{TryIndexMutOp, TryIndexOp, argmax},
    },
};
use tokenizers::Tokenizer;

use super::Visual;
use crate::weights::{Linear, Qkv, Weights};

const LAYERS: usize = 28;
const HEAD: i32 = 128;
const WIDTH: i32 = 16 * HEAD;
const KV_HEADS: i32 = 8;
const FFN: i32 = 6144;
const VOCAB: i32 = 151_936;
const EPS: f32 = 1e-6;
const THETA: f32 = 5_000_000.0;
const MAX_NEW: usize = 64;
const END_OF_TEXT: u32 = 151_643;
const IM_END: u32 = 151_645;
const PREFIX: [u32; 4] = [151_644, 872, 198, 151_652]; // im_start, user, newline, vision_start
const IMAGE_START: i32 = PREFIX.len() as i32;

fn validate_prompt(ids: &[u32]) -> Result<()> {
    let instruction = ids
        .strip_prefix(&PREFIX)
        .and_then(|ids| ids.strip_prefix(&[151_655, 151_653]))
        .and_then(|ids| ids.strip_suffix(&[IM_END, 198, 151_644, 77_091, 198]))
        .context("expected the Qwen3-VL image and assistant chat delimiters")?;
    ensure!(
        !instruction.is_empty() && instruction.iter().all(|&id| id < END_OF_TEXT),
        "expected a caption instruction containing only Qwen text tokens"
    );
    Ok(())
}

// Physical KV slots advance by rows * cols; text rotary positions advance by
// max(rows, cols). The first slot after the grid belongs to vision_end.
fn positions(slot: i32, rows: i32, cols: i32) -> [f32; (HEAD / 2) as usize] {
    let index = slot - IMAGE_START;
    if index < 0 {
        return [slot as f32; (HEAD / 2) as usize];
    }
    if index >= rows * cols {
        let position = slot - rows * cols + rows.max(cols);
        return [position as f32; (HEAD / 2) as usize];
    }
    // Interleaved [24, 20, 20]: twenty T,H,W triples, then four T lanes.
    let mut lanes = [IMAGE_START as f32; (HEAD / 2) as usize];
    for triple in lanes[..60].as_chunks_mut::<3>().0 {
        triple[1] = (IMAGE_START + index / cols) as f32;
        triple[2] = (IMAGE_START + index % cols) as f32;
    }
    lanes
}

fn rotary_tables(capacity: i32, rows: i32, cols: i32) -> Result<(Array, Array)> {
    let freq: [f32; (HEAD / 2) as usize] =
        std::array::from_fn(|i| THETA.powf(-(2.0 * i as f32) / HEAD as f32));
    let positions = Array::from_iter(
        (0..capacity).flat_map(|slot| positions(slot, rows, cols)),
        &[capacity, HEAD / 2],
    );
    let angles = positions.multiply(Array::from_slice(&freq, &[HEAD / 2]))?;
    Ok((
        angles.cos()?.as_dtype(Dtype::Bfloat16)?,
        angles.sin()?.as_dtype(Dtype::Bfloat16)?,
    ))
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
    keys: Array,
    values: Array,
}

impl Layer {
    fn new(weights: &mut Weights, index: usize, capacity: i32) -> Result<Self> {
        let layer = format!("language_model.model.layers.{index}");
        let attn = format!("{layer}.self_attn");
        let mlp = format!("{layer}.mlp");
        let cache = || ops::zeros_dtype(&[1, KV_HEADS, capacity, HEAD], Dtype::Bfloat16);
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
                KV_HEADS * HEAD,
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
            keys: cache()?,
            values: cache()?,
        })
    }

    fn forward(&mut self, hidden: &Array, offset: i32, cos: &Array, sin: &Array) -> Result<Array> {
        let len = hidden.dim(0);
        let end = offset + len;
        let [q, k, v] = self
            .qkv
            .project(&fast::rms_norm(hidden, Some(&self.input_norm), EPS)?, 0.0)?;
        let rotate = |x: &Array, norm: &Array| -> Result<Array> {
            let heads = x.reshape(&[1, len, -1, HEAD])?;
            let x = fast::rms_norm(&heads, Some(norm), EPS)?.transpose_axes(&[0, 2, 1, 3])?;
            let a = x.try_index((.., .., .., ..HEAD / 2))?;
            let b = x.try_index((.., .., .., HEAD / 2..))?;
            let real = a.multiply(cos)?.subtract(b.multiply(sin)?)?;
            let imag = b.multiply(cos)?.add(a.multiply(sin)?)?;
            Ok(concatenate(&[real, imag], -1)?)
        };
        let q = rotate(&q, &self.q_norm)?;
        let k = rotate(&k, &self.k_norm)?;
        let v = v
            .reshape(&[1, len, KV_HEADS, HEAD])?
            .transpose_axes(&[0, 2, 1, 3])?;
        self.keys.try_index_mut((.., .., offset..end, ..), k)?;
        self.values.try_index_mut((.., .., offset..end, ..), v)?;
        // Single-token queries can attend to the entire populated cache.
        let attention = fast::scaled_dot_product_attention(
            q,
            self.keys.try_index((.., .., ..end, ..))?,
            self.values.try_index((.., .., ..end, ..))?,
            (HEAD as f32).sqrt().recip(),
            (offset == 0).then_some(ScaledDotProductAttentionMask::Causal),
            None,
        )?
        .transpose_axes(&[0, 2, 1, 3])?
        .reshape(&[len, WIDTH])?;
        let residual = hidden.add(self.out.forward(&attention)?)?;
        let gu = self
            .gate_up
            .forward(&fast::rms_norm(&residual, Some(&self.post_norm), EPS)?)?;
        let act = nn::silu(gu.try_index((.., ..FFN))?)?.multiply(gu.try_index((.., FFN..))?)?;
        Ok(residual.add(self.down.forward(&act)?)?)
    }
}

pub(super) fn generate(
    weights: &mut Weights,
    tokenizer: &Tokenizer,
    visual: Visual,
    instruction: &str,
) -> Result<String> {
    ensure!(
        tokenizer.get_padding().is_none()
            && tokenizer.get_truncation().is_none()
            && tokenizer.token_to_id("<|endoftext|>") == Some(END_OF_TEXT),
        "expected an unpadded Qwen3-VL tokenizer without truncation"
    );
    let template = format!(
        "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{instruction}<|im_end|>\n<|im_start|>assistant\n"
    );
    let tokens = tokenizer
        .encode_fast(template.as_str(), false)
        .map_err(|e| anyhow!("encoding caption instruction: {e}"))?;
    let ids = tokens.get_ids();
    validate_prompt(ids)?;
    let Visual {
        features,
        deepstack,
        rows,
        cols,
    } = visual;
    let count = rows.checked_mul(cols).context("caption grid overflow")?;
    ensure!(
        rows > 0
            && cols > 0
            && std::iter::once(&features)
                .chain(&deepstack)
                .all(|a| a.shape() == [count, WIDTH] && a.dtype() == Dtype::Bfloat16),
        "invalid caption features for a {rows} by {cols} grid"
    );
    // One placeholder expands to the grid. The last prediction is not fed back.
    let capacity = ids.len() - 1 + count as usize + MAX_NEW - 1;
    ensure!(
        capacity <= 262_144,
        "caption input exceeds the Qwen3-VL context"
    );
    let capacity = capacity as i32;
    let embedding = weights.linear("language_model.model.embed_tokens", WIDTH, VOCAB)?;
    let norm = weights.vector("language_model.model.norm.weight", WIDTH)?;
    let mut layers = (0..LAYERS)
        .map(|i| Layer::new(weights, i, capacity))
        .collect::<Result<Vec<_>>>()?;
    let embed = |ids: &[u32]| embedding.embedding(&Array::from_slice(ids, &[ids.len() as i32]));
    let mut hidden = concatenate(
        &[
            embed(&ids[..PREFIX.len()])?,
            features,
            embed(&ids[PREFIX.len() + 1..])?,
        ],
        0,
    )?;
    let (cos, sin) = rotary_tables(capacity, rows, cols)?;
    let mut deepstack = deepstack.into_iter();
    let mut offset = 0;
    let mut generated = Vec::with_capacity(MAX_NEW);
    let invalid = Array::from_slice(&[VOCAB as u32], &[]);
    while generated.len() < MAX_NEW {
        if let Some(id) = generated.last() {
            hidden = embed(std::slice::from_ref(id))?;
        }
        let end = offset + hidden.dim(0);
        let cos = cos.try_index((offset..end, ..))?;
        let sin = sin.try_index((offset..end, ..))?;
        for layer in &mut layers {
            hidden = layer.forward(&hidden, offset, &cos, &sin)?;
            // Consumed once, after prefill blocks 0, 1 and 2, at image slots only.
            if let Some(extra) = deepstack.next() {
                let image = IMAGE_START..IMAGE_START + count;
                let sum = hidden.try_index((image.clone(), ..))?.add(extra)?;
                hidden.try_index_mut((image, ..), sum)?;
            }
        }
        offset = end;
        let last = hidden.try_index((hidden.dim(0) - 1.., ..))?;
        let logits = embedding.forward(&fast::rms_norm(&last, Some(&norm), EPS)?)?;
        // Check all logits and read a single scalar back from the device.
        let id = ops::select(
            logits.is_finite()?.all(false)?,
            argmax(&logits, false)?,
            &invalid,
        )?
        .try_item_exact::<u32>()?;
        ensure!(id != VOCAB as u32, "non-finite caption logits");
        if matches!(id, IM_END | END_OF_TEXT) {
            break;
        }
        ensure!(
            id < END_OF_TEXT && tokenizer.id_to_token(id).is_some(),
            "invalid caption token {id}"
        );
        generated.push(id);
    }
    let caption = tokenizer
        .decode(&generated, true)
        .map_err(|e| anyhow!("decoding caption: {e}"))?;
    let caption = caption.trim();
    ensure!(!caption.is_empty(), "Qwen3-VL produced an empty caption");
    Ok(caption.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_grid_interleaves_spatial_lanes_and_keeps_temporal_tail() {
        assert_eq!(positions(3, 2, 3), [3.0; 64]); // vision_start
        assert_eq!(positions(4, 2, 3), [4.0; 64]);
        assert_eq!(&positions(7, 2, 3)[..3], &[4.0, 5.0, 4.0]); // row wrap
        let last = positions(9, 2, 3);
        assert_eq!(&last[..6], &[4.0, 5.0, 6.0, 4.0, 5.0, 6.0]);
        assert_eq!(&last[57..], &[4.0, 5.0, 6.0, 4.0, 4.0, 4.0, 4.0]);
        assert_eq!(positions(10, 2, 3), [7.0; 64]); // vision_end
    }

    #[test]
    fn tall_grid_compresses_suffix_and_decoded_tokens_by_the_same_offset() {
        assert_eq!(&positions(11, 4, 2)[..3], &[4.0, 7.0, 5.0]);
        assert_eq!(positions(12, 4, 2), [8.0; 64]);
        // vision_end, one instruction token, im_end, LF, im_start, assistant, LF
        assert_eq!(positions(19, 4, 2), [15.0; 64]);
        assert_eq!(positions(20, 4, 2), [16.0; 64]);
        assert_eq!(positions(5, 1, 1), [5.0; 64]);
    }

    #[test]
    fn rejects_extra_image_slots_and_truncated_assistant_turns() {
        let mut ids = [
            151_644, 872, 198, 151_652, 151_655, 151_653, 42, 151_645, 198, 151_644, 77_091, 198,
        ];
        assert!(validate_prompt(&ids).is_ok());
        assert!(validate_prompt(&ids[..11]).is_err());
        ids[6] = 151_655;
        assert!(validate_prompt(&ids).is_err());
        ids[6] = VOCAB as u32;
        assert!(validate_prompt(&ids).is_err());
    }
}
