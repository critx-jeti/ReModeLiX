//! Single-frame Qwen3-VL-2B vision tower. Grid, position and merger semantics
//! follow Qwen3-VL and the Hugging Face Transformers 4.57.1 processor/model.
use std::borrow::Cow;

use anyhow::{Result, ensure};
use image::{RgbImage, imageops};
use mlx_rs::{
    Array, Dtype,
    fast::{self, ScaledDotProductAttentionMask},
    nn,
    ops::{self, concatenate, indexing::TryIndexOp},
};

use super::Visual;
use crate::weights::Weights;

const PATCH: i32 = 16;
const TILE: i32 = 2 * PATCH;
const MIN_TOKENS: i32 = 64;
const MAX_TOKENS: i32 = 256;
const SIDE: i32 = 48;
const WIDTH: i32 = 1024;
const HEADS: i32 = 16;
const HEAD: i32 = WIDTH / HEADS;
const MERGED: i32 = 4 * WIDTH;
const BF16: Dtype = Dtype::Bfloat16;

#[derive(Clone, Copy)]
struct Grid {
    rows: i32,
    cols: i32,
}

impl Grid {
    fn new(width: u32, height: u32) -> Result<Self> {
        ensure!(width > 0 && height > 0, "cannot caption an empty image");
        let short = f64::from(width.min(height)) / f64::from(TILE);
        let long = f64::from(width.max(height)) / f64::from(TILE);
        let ratio = long / short;
        let (mut a, mut b) = (short.round_ties_even(), long.round_ties_even());
        if a * b > f64::from(MAX_TOKENS) {
            let scale = (f64::from(MAX_TOKENS) / (short * long)).sqrt();
            a = (short * scale).floor().max(1.0);
            b = (long * scale).floor();
        } else if a * b < f64::from(MIN_TOKENS) {
            let scale = (f64::from(MIN_TOKENS) / (short * long)).sqrt();
            a = (short * scale).ceil();
            b = (long * scale).ceil();
        }
        // On thin images, rounding the short side can move the ideal long
        // side by many tiles. Refit it rather than stretching the panorama.
        if (b - a * ratio).abs() > 1.0 {
            b = (a * ratio).round();
        }
        let a = a as i32;
        let b = (b as i32).clamp((MIN_TOKENS + a - 1) / a, MAX_TOKENS / a);
        let (rows, cols) = if width >= height { (a, b) } else { (b, a) };
        Ok(Self { rows, cols })
    }

    fn resized(self, image: &RgbImage) -> Cow<'_, RgbImage> {
        let (mut w, mut h) = ((self.cols * TILE) as u32, (self.rows * TILE) as u32);
        let aspect = f64::from(image.width()) / f64::from(image.height());
        // Above 256:1 even a one-tile strip cannot represent the aspect.
        // Preserve the entire frame; center it on neutral padding below.
        if aspect > f64::from(MAX_TOKENS) {
            h = (f64::from(w) / aspect).round().max(1.0) as u32;
        } else if aspect.recip() > f64::from(MAX_TOKENS) {
            w = (f64::from(h) * aspect).round().max(1.0) as u32;
        }
        if image.dimensions() == (w, h) {
            return Cow::Borrowed(image);
        }
        // Catmull-Rom uses a source-width by target-height float scratch
        // image. Box-reduce large inputs first to bound it even on strips.
        let reduced;
        let source = if image.width() > 4 * w || image.height() > 4 * h {
            reduced =
                imageops::thumbnail(image, image.width().min(4 * w), image.height().min(4 * h));
            &reduced
        } else {
            image
        };
        Cow::Owned(imageops::resize(
            source,
            w,
            h,
            imageops::FilterType::CatmullRom,
        ))
    }

    fn patches(self, image: &RgbImage) -> Result<Array> {
        let image = self.resized(image);
        let (h, w) = (image.height() as i32, image.width() as i32);
        let bytes = &image.as_raw()[..(h * w * 3) as usize];
        let mut pixels = Array::from_slice(bytes, &[h, w, 3])
            .as_type::<f32>()?
            .divide(Array::from_f32(127.5))?
            .subtract(Array::from_f32(1.0))?
            .as_dtype(BF16)?;
        let dh = self.rows * TILE - h;
        let dw = self.cols * TILE - w;
        if dh != 0 || dw != 0 {
            pixels = ops::pad(
                pixels,
                &[(dh / 2, dh - dh / 2), (dw / 2, dw - dw / 2), (0, 0)],
                Array::from_f32(0.0).as_dtype(BF16)?,
                None,
            )?;
        }
        // Group the four patches of each tile before attention. The MLX
        // Conv3d checkpoint stores each kernel as [time, y, x, RGB].
        let frame = pixels
            .reshape(&[self.rows, 2, PATCH, self.cols, 2, PATCH, 3])?
            .transpose_axes(&[0, 3, 1, 4, 2, 5, 6])?
            .reshape(&[-1, PATCH * PATCH * 3])?;
        Ok(concatenate(&[&frame, &frame], -1)?)
    }

    fn positions(self, table: &Array) -> Result<(Array, Rotary)> {
        let count = self.rows * self.cols * 4;
        let mut indices = Vec::with_capacity(count as usize * 4);
        let mut weights = Vec::with_capacity(count as usize * 4);
        let mut angles = Vec::with_capacity((count * HEAD / 2) as usize);
        let frequencies: [f32; (HEAD / 4) as usize] =
            std::array::from_fn(|i| 10_000.0_f32.powf(i as f32 / (HEAD / 4) as f32).recip());
        // Learned positions use an endpoint-aligned grid. Rotary positions
        // instead use unscaled patch coordinates, row before column.
        let axis = |p: i32, tiles: i32| {
            let value = (p * (SIDE - 1)) as f32 / (tiles * 2 - 1) as f32;
            let lo = value as i32;
            (lo, (lo + 1).min(SIDE - 1), value.fract())
        };
        for tile in 0..self.rows * self.cols {
            for offset in 0..4 {
                let row = 2 * (tile / self.cols) + offset / 2;
                let col = 2 * (tile % self.cols) + offset % 2;
                let (y, yy, dy) = axis(row, self.rows);
                let (x, xx, dx) = axis(col, self.cols);
                indices.extend([y * SIDE + x, y * SIDE + xx, yy * SIDE + x, yy * SIDE + xx]);
                weights.extend([
                    (1.0 - dy) * (1.0 - dx),
                    (1.0 - dy) * dx,
                    dy * (1.0 - dx),
                    dy * dx,
                ]);
                for pos in [row, col] {
                    angles.extend(frequencies.map(|f| f * pos as f32));
                }
            }
        }
        let corners = table.take_axis(Array::from_slice(&indices, &[count, 4]), 0)?;
        let weights = Array::from_slice(&weights, &[count, 4, 1]).as_dtype(BF16)?;
        let weighted = corners.multiply(weights)?;
        let mut learned = weighted.try_index((.., 0, ..))?;
        for i in 1..4 {
            learned = learned.add(weighted.try_index((.., i, ..))?)?;
        }
        let angles = Array::from_slice(&angles, &[count, HEAD / 2]);
        Ok((
            learned,
            Rotary {
                cos: angles.cos()?,
                sin: angles.sin()?,
            },
        ))
    }
}

struct Rotary {
    cos: Array,
    sin: Array,
}

impl Rotary {
    fn rotate(&self, x: &Array) -> Result<Array> {
        let x = x.as_type::<f32>()?;
        let a = x.try_index((.., .., .., ..HEAD / 2))?;
        let b = x.try_index((.., .., .., HEAD / 2..))?;
        let real = a.multiply(&self.cos)?.subtract(b.multiply(&self.sin)?)?;
        let imag = b.multiply(&self.cos)?.add(a.multiply(&self.sin)?)?;
        Ok(concatenate(&[real, imag], -1)?.as_dtype(BF16)?)
    }
}

fn norm(weights: &mut Weights, stem: &str, x: &Array) -> Result<Array> {
    let scale = weights.vector(&format!("{stem}.weight"), x.dim(1))?;
    let bias = weights.vector(&format!("{stem}.bias"), x.dim(1))?;
    Ok(fast::layer_norm(x, &scale, &bias, 1e-6)?)
}

fn project(weights: &mut Weights, stem: &str, x: &Array, output: i32) -> Result<Array> {
    let linear = weights.linear(stem, x.dim(1), output)?;
    let bias = weights.vector(&format!("{stem}.bias"), output)?;
    Ok(linear.forward(x)?.add(bias)?)
}

fn block(weights: &mut Weights, layer: usize, x: &Array, rotary: &Rotary) -> Result<Array> {
    let stem = format!("vision_tower.blocks.{layer}");
    let input = norm(weights, &format!("{stem}.norm1"), x)?;
    let qkv = project(weights, &format!("{stem}.attn.qkv"), &input, 3 * WIDTH)?
        .reshape(&[1, x.dim(0), 3 * HEADS, HEAD])?
        .swap_axes(1, 2)?
        .split_equal(3, 1)?;
    let attended = fast::scaled_dot_product_attention(
        rotary.rotate(&qkv[0])?,
        rotary.rotate(&qkv[1])?,
        &qkv[2],
        (HEAD as f32).sqrt().recip(),
        None::<ScaledDotProductAttentionMask>,
        None,
    )?
    .swap_axes(1, 2)?
    .reshape(&[-1, WIDTH])?;
    let x = x.add(project(
        weights,
        &format!("{stem}.attn.proj"),
        &attended,
        WIDTH,
    )?)?;
    let input = norm(weights, &format!("{stem}.norm2"), &x)?;
    let up = project(weights, &format!("{stem}.mlp.linear_fc1"), &input, 4096)?;
    let hidden = nn::gelu_approximate(up)?;
    Ok(x.add(project(
        weights,
        &format!("{stem}.mlp.linear_fc2"),
        &hidden,
        WIDTH,
    )?)?)
}

fn merge(weights: &mut Weights, x: &Array, deepstack: Option<usize>) -> Result<Array> {
    // DeepStack normalizes a whole tile, the final merger each patch.
    let (stem, input) = match deepstack {
        Some(i) => (
            format!("vision_tower.deepstack_merger_list.{i}"),
            x.reshape(&[-1, MERGED])?,
        ),
        None => (String::from("vision_tower.merger"), x.clone()),
    };
    let input = norm(weights, &format!("{stem}.norm"), &input)?.reshape(&[-1, MERGED])?;
    let up = project(weights, &format!("{stem}.linear_fc1"), &input, MERGED)?;
    project(weights, &format!("{stem}.linear_fc2"), &nn::gelu(up)?, 2048)
}

pub(super) fn encode(weights: &mut Weights, image: &RgbImage) -> Result<Visual> {
    let grid = Grid::new(image.width(), image.height())?;
    let kernel = weights.take("vision_tower.patch_embed.proj.weight")?;
    let bias = weights.vector("vision_tower.patch_embed.proj.bias", WIDTH)?;
    let table = weights.take("vision_tower.pos_embed.weight")?;
    ensure!(
        kernel.shape() == [WIDTH, 2, PATCH, PATCH, 3] && kernel.dtype() == BF16,
        "invalid Qwen3-VL patch projection"
    );
    ensure!(
        table.shape() == [SIDE * SIDE, WIDTH] && table.dtype() == BF16,
        "invalid Qwen3-VL position table"
    );
    let (positions, rotary) = grid.positions(&table)?;
    let mut x = grid
        .patches(image)?
        .matmul(kernel.reshape(&[WIDTH, -1])?.transpose()?)?
        .add(bias)?
        .add(positions)?;
    // Materialize each tap after its sixth block (5, 11, 17, 23), releasing
    // the consumed vision weights before building the next graph.
    let mut stage = |i: usize| -> Result<Array> {
        for layer in 6 * i..6 * (i + 1) {
            x = block(weights, layer, &x, &rotary)?;
        }
        let output = merge(weights, &x, (i < 3).then_some(i))?;
        output.eval()?;
        Ok(output)
    };
    let deepstack = [stage(0)?, stage(1)?, stage(2)?];
    Ok(Visual {
        features: stage(3)?,
        deepstack,
        rows: grid.rows,
        cols: grid.cols,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn smart_resize_bounds_tiny_odd_and_extreme_grids() -> Result<()> {
        assert!(Grid::new(0, 1).is_err());
        for (width, height, rows, cols) in [
            (1, 1, 8, 8),
            (513, 257, 8, 16),
            (3840, 2160, 12, 21),
            (3000, 15, 1, 200),
            (u32::MAX, 1, 1, 256),
        ] {
            let grid = Grid::new(width, height)?;
            assert_eq!((grid.rows, grid.cols), (rows, cols));
            let portrait = Grid::new(height, width)?;
            assert_eq!((portrait.rows, portrait.cols), (cols, rows));
        }
        Ok(())
    }

    #[test]
    fn panorama_keeps_both_ends_and_centers_the_content() -> Result<()> {
        let image = RgbImage::from_fn(8192, 8, |x, _| Rgb([if x < 4096 { 0 } else { 255 }; 3]));
        let grid = Grid::new(image.width(), image.height())?;
        let patches = grid.patches(&image)?.as_type::<f32>()?;
        let data = patches.try_as_slice::<f32>()?;
        assert_eq!(data[0], 0.0);
        assert_eq!(data[12 * 16 * 3], -1.0);
        assert_eq!(data[data.len() - 13 * 16 * 3], 1.0);
        assert_eq!(data[data.len() - 1], 0.0);
        Ok(())
    }

    #[test]
    fn patches_follow_tile_order_and_repeat_rgb_frames() -> Result<()> {
        let image = RgbImage::from_fn(64, 32, |x, y| {
            Rgb([
                if x >= 32 { 255 } else { 0 },
                if y >= 16 { 255 } else { 0 },
                if x % 32 >= 16 { 255 } else { 0 },
            ])
        });
        let patches = Grid { rows: 1, cols: 2 }
            .patches(&image)?
            .as_type::<f32>()?;
        let data = patches.try_as_slice::<f32>()?;
        let (patches, remainder) = data.as_chunks::<{ 2 * 16 * 16 * 3 }>();
        assert!(remainder.is_empty());
        assert_eq!(patches.len(), 8);
        for (i, patch) in patches.iter().enumerate() {
            let expected = [4, 2, 1].map(|bit| if i & bit == 0 { -1.0 } else { 1.0 });
            assert!(
                patch
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .all(|pixel| *pixel == expected)
            );
        }
        Ok(())
    }

    #[test]
    fn learned_and_rotary_positions_share_the_patch_permutation() -> Result<()> {
        // Horizontal ramp plus a vertical step. The two middle patch columns
        // interpolate at 1/3 and 2/3, while RoPE uses columns 1 and 2.
        let table = Array::from_iter(
            (0..48 * 48).map(|i| (i % 48 + (i / 48) * 2) as f32),
            &[48 * 48, 1],
        )
        .as_dtype(BF16)?;
        let (learned, rotary) = Grid { rows: 1, cols: 2 }.positions(&table)?;
        let learned = learned.as_type::<f32>()?;
        for (&value, expected) in learned.try_as_slice::<f32>()?.iter().zip([
            0.,
            47. / 3.,
            94.,
            94. + 47. / 3.,
            94. / 3.,
            47.,
            94. + 94. / 3.,
            141.,
        ]) {
            assert!((value - expected).abs() < 0.6);
        }
        let sin = rotary.sin.try_as_slice::<f32>()?;
        for (index, row, col) in [(1, 0.0_f32, 1.0_f32), (2, 1.0, 0.0), (6, 1.0, 2.0)] {
            assert!((sin[index * 32] - row.sin()).abs() < 1e-5);
            assert!((sin[index * 32 + 16] - col.sin()).abs() < 1e-5);
        }
        Ok(())
    }
}
