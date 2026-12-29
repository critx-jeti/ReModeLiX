use std::f64::consts::FRAC_PI_4;

use image::RgbImage;
use rayon::prelude::*;

const BITS: u32 = 11;
type Taps = [(usize, i32); 8];

// INTER_LANCZOS4 samples at pixel centers, replicates the edge and
// quantizes each normalized coefficient independently for uint8 inputs.
fn taps(dst: usize, scale: f64, length: usize) -> Taps {
    let position = ((dst as f64 + 0.5) * scale - 0.5) as f32;
    let base = position.floor();
    let offset = position - base + 3.0;
    let mut weights = [0.0f32; 8];
    for (i, weight) in weights.iter_mut().enumerate() {
        let d = offset - i as f32;
        if d.abs() < 1e-6 {
            weights.fill(0.0);
            weights[i] = 1.0;
            break;
        }
        // In sinc(d) * sinc(d/4), sin(pi*d) has the same magnitude
        // at all eight taps, with alternating sign. It cancels in the sum.
        let angle = -f64::from(d) * FRAC_PI_4;
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        *weight = (sign * angle.sin() / (angle * angle)) as f32;
    }
    let normalize = weights.iter().sum::<f32>().recip();
    std::array::from_fn(|i| {
        let src = (base as isize + i as isize - 3).clamp(0, length as isize - 1);
        let coeff = weights[i] * normalize * (1 << BITS) as f32;
        (src as usize, coeff.round_ties_even() as i32)
    })
}

pub(crate) fn resize(image: &RgbImage, width: u32, height: u32) -> RgbImage {
    if image.dimensions() == (width, height) {
        return image.clone();
    }
    let mut result = RgbImage::new(width, height);
    if width == 0 || height == 0 {
        return result;
    }
    let sw = image.width() as usize;
    let sh = image.height() as usize;
    let scale_x = (f64::from(width) / sw as f64).recip();
    let scale_y = (f64::from(height) / sh as f64).recip();
    let horizontal: Vec<_> = (0..width as usize).map(|x| taps(x, scale_x, sw)).collect();
    let stride = width as usize * 3;
    let buffer: &mut [u8] = result.as_mut();
    // Eight consecutive source rows suffice even when the aspect ratios
    // differ drastically. Cache by source row, not by destination row.
    buffer
        .par_chunks_exact_mut(stride)
        .enumerate()
        .with_min_len(32)
        .for_each_init(
            || ([usize::MAX; 8], vec![0i32; 8 * stride], vec![0i64; stride]),
            |(indices, rows, sums), (y, dst)| {
                sums.fill(0);
                for (sy, wy) in taps(y, scale_y, sh) {
                    if wy == 0 {
                        continue;
                    }
                    let slot = sy % 8;
                    let row = &mut rows[slot * stride..(slot + 1) * stride];
                    if indices[slot] != sy {
                        let src = &image.as_raw()[sy * sw * 3..(sy + 1) * sw * 3];
                        for (rgb, taps) in row.as_chunks_mut::<3>().0.iter_mut().zip(&horizontal) {
                            let mut pixel = [0i32; 3];
                            for &(sx, wx) in taps {
                                for c in 0..3 {
                                    pixel[c] += i32::from(src[sx * 3 + c]) * wx;
                                }
                            }
                            rgb.copy_from_slice(&pixel);
                        }
                        indices[slot] = sy;
                    }
                    for (sum, &sample) in sums.iter_mut().zip(row.iter()) {
                        *sum += i64::from(sample) * i64::from(wy);
                    }
                }
                for (sample, &sum) in dst.iter_mut().zip(sums.iter()) {
                    let rounded = (sum + (1 << (2 * BITS - 1))) >> (2 * BITS);
                    *sample = rounded.clamp(0, 255) as u8;
                }
            },
        );
    result
}
