use rayon::prelude::*;

use super::reflect;

fn kernel(sigma: f64) -> Vec<f32> {
    // OpenCV chooses an odd width with a four-sigma radius for CV_32F.
    let size = (8.0 * sigma + 1.0).round_ties_even() as usize | 1;
    let radius = size / 2;
    let factor = -0.5 / (sigma * sigma);
    let side: Vec<_> = (1..=radius)
        .rev()
        .map(|d| (factor * (d * d) as f64).exp())
        .collect();
    let normalizer = (2.0 * side.iter().sum::<f64>() + 1.0).recip();
    side.iter()
        .copied()
        .chain([1.0])
        .chain(side.iter().rev().copied())
        .map(|w| (w * normalizer) as f32)
        .collect()
}

fn horizontal(padded: &[f32], dst: &mut [f32], channels: usize, k: &[f32]) {
    let r = k.len() / 2;
    if r <= 2 {
        // The small (3- and 5-tap) filters use symmetric row sums.
        for (i, out) in dst.iter_mut().enumerate() {
            let x = i + r * channels;
            let pair = padded[x - channels] + padded[x + channels];
            *out = padded[x].mul_add(k[r], pair * k[r + 1]);
            if r == 2 {
                *out = (padded[i] + padded[i + 4 * channels]).mul_add(k[0], *out);
            }
        }
        return;
    }
    for (j, &weight) in k.iter().enumerate() {
        for (v, &input) in dst.iter_mut().zip(&padded[j * channels..]) {
            *v = input.mul_add(weight, *v);
        }
    }
}

// Expand uint8 while filling the row buffer so Gaussian restoration doesn't
// need full-sized float copies of the input pair. Metrics already use f32.
pub(super) fn gaussian<T: Copy + Into<f32> + Sync>(
    pixels: &[T],
    width: usize,
    height: usize,
    channels: usize,
    sigma: f64,
) -> Vec<f32> {
    let k = kernel(sigma);
    let r = k.len() / 2;
    if r == 0 || (width == 1 && height == 1) {
        return pixels.iter().map(|&v| v.into()).collect();
    }
    let stride = channels * width;
    let mut intermediate = vec![0.0; pixels.len()];
    let left: Vec<_> = (1..=r)
        .rev()
        .map(|d| reflect(-(d as isize), width) * channels)
        .collect();
    let right: Vec<_> = (width..width + r)
        .map(|x| reflect(x as isize, width) * channels)
        .collect();
    intermediate
        .par_chunks_exact_mut(stride)
        .zip(pixels.par_chunks_exact(stride))
        .with_min_len(8)
        .for_each_init(
            || vec![0.0f32; stride + 2 * r * channels],
            |padded, (row, src)| {
                if width == 1 {
                    for (dst, &v) in row.iter_mut().zip(src) {
                        *dst = v.into();
                    }
                    return;
                }
                let (prefix, rest) = padded.split_at_mut(r * channels);
                let (center, suffix) = rest.split_at_mut(stride);
                for (dst, &v) in center.iter_mut().zip(src) {
                    *dst = v.into();
                }
                for (edge, indices) in [(prefix, &left), (suffix, &right)] {
                    for (pixel, &start) in edge.chunks_exact_mut(channels).zip(indices) {
                        pixel.copy_from_slice(&center[start..start + channels]);
                    }
                }
                horizontal(padded, row, channels, &k);
            },
        );
    if height == 1 {
        return intermediate;
    }
    let mut output = vec![0.0; pixels.len()];
    output
        .par_chunks_exact_mut(stride)
        .enumerate()
        .for_each(|(y, row)| {
            let center = &intermediate[y * stride..];
            for (v, &value) in row.iter_mut().zip(center) {
                *v = k[r] * value;
            }
            for d in 1..=r {
                let above = reflect(y as isize - d as isize, height) * stride;
                let below = reflect((y + d) as isize, height) * stride;
                let weight = k[r + d];
                for ((v, &a), &b) in row
                    .iter_mut()
                    .zip(&intermediate[above..])
                    .zip(&intermediate[below..])
                {
                    *v = (a + b).mul_add(weight, *v);
                }
            }
        });
    output
}

pub(crate) fn blur(
    pixels: &[f32],
    width: usize,
    height: usize,
    channels: usize,
    sigma: f64,
) -> Vec<f32> {
    gaussian(pixels, width, height, channels, sigma)
}
