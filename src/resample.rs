//! Lanczos-3 for VAE input, distinct from OpenCV's Lanczos-4 for restoration.
//! Pillow widens the kernel for downsampling and rounds to bytes between axes.
use std::f64::consts::PI;

use image::RgbImage;
use rayon::prelude::*;

const SHIFT: u32 = 22;
const HALF: i64 = 1 << (SHIFT - 1);

struct Kernel {
    first: usize,
    taps: Vec<i32>,
}

fn coefficients(input: u32, output: u32) -> Vec<Kernel> {
    let ratio = f64::from(input) / f64::from(output);
    let scale = ratio.max(1.0);
    let radius = 3.0 * scale;
    (0..output)
        .map(|i| {
            let center = (f64::from(i) + 0.5) * ratio;
            let first = (center - radius + 0.5) as usize;
            let end = ((center + radius + 0.5) as usize).min(input as usize);
            let weights: Vec<f64> = (first..end)
                .map(|j| {
                    let x = (j as f64 + 0.5 - center) / scale;
                    if x == 0.0 {
                        return 1.0;
                    }
                    if x.abs() >= 3.0 {
                        return 0.0;
                    }
                    let t = PI * x;
                    (t.sin() / t) * ((t / 3.0).sin() / (t / 3.0))
                })
                .collect();
            let total: f64 = weights.iter().sum();
            let taps = weights
                .into_iter()
                .map(|w| (w / total * ((1 << SHIFT) as f64)).round() as i32)
                .collect();
            Kernel { first, taps }
        })
        .collect()
}

fn byte(value: i64) -> u8 {
    (value >> SHIFT).clamp(0, 255) as u8
}

pub(crate) fn resize(original: &RgbImage, width: u32, height: u32) -> RgbImage {
    let stride = 3 * width as usize;
    let mut intermediate;
    let source = if width != original.width() {
        let horizontal = coefficients(original.width(), width);
        intermediate = RgbImage::new(width, original.height());
        intermediate
            .par_chunks_mut(stride)
            .zip(original.as_raw().par_chunks(3 * original.width() as usize))
            .for_each(|(row, source)| {
                let pixels = source.as_chunks::<3>().0;
                for (out, kernel) in row.as_chunks_mut::<3>().0.iter_mut().zip(&horizontal) {
                    let mut acc = [HALF; 3];
                    for (pixel, &weight) in pixels[kernel.first..].iter().zip(&kernel.taps) {
                        for c in 0..3 {
                            acc[c] += i64::from(pixel[c]) * i64::from(weight);
                        }
                    }
                    *out = acc.map(byte);
                }
            });
        if original.height() == height {
            return intermediate;
        }
        &intermediate
    } else {
        original
    };
    let vertical = coefficients(original.height(), height);
    let mut result = RgbImage::new(width, height);
    result.par_chunks_mut(stride).zip(&vertical).for_each_init(
        || vec![HALF; stride],
        |acc, (row, kernel)| {
            acc.fill(HALF);
            for (src, &weight) in source.as_raw()[kernel.first * stride..]
                .chunks_exact(stride)
                .zip(&kernel.taps)
            {
                for (sum, &sample) in acc.iter_mut().zip(src) {
                    *sum += i64::from(weight) * i64::from(sample);
                }
            }
            for (out, &sum) in row.iter_mut().zip(acc.iter()) {
                *out = byte(sum);
            }
        },
    );
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn antialiases_reductions_and_clips_between_axes_like_pillow() {
        let fixture =
            |w, h| RgbImage::from_fn(w, h, |x, y| image::Rgb([((y * w + x) * 73) as u8; 3]));
        let reduced = resize(&fixture(9, 7), 4, 3);
        assert_eq!(
            reduced.pixels().map(|p| p[0]).collect::<Vec<_>>(),
            [104, 144, 149, 152, 146, 143, 137, 146, 134, 144, 144, 122]
        );
        let enlarged = resize(&fixture(4, 3), 7, 5);
        assert_eq!(
            enlarged.pixels().map(|p| p[0]).collect::<Vec<_>>(),
            [
                0, 14, 63, 108, 150, 193, 214, 6, 26, 74, 114, 163, 229, 255, 30, 53, 102, 146,
                189, 238, 255, 57, 78, 128, 198, 205, 145, 95, 69, 87, 137, 225, 209, 77, 0
            ]
        );
    }
}
