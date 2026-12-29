use std::f64::consts::{LN_2, PI};
use std::sync::Arc;

use anyhow::Result;
use rayon::prelude::*;
use realfft::{ComplexToReal, RealFftPlanner};
use rustfft::{Fft, FftPlanner, num_complex::Complex64};

use super::reflect;

const PAD: usize = 64;

// The padded rfft2 of clean - original is independent of sigma and order.
// Keep it in [channel, horizontal frequency, vertical frequency] order so
// the complex transforms and the gain multiplication use contiguous columns.
pub(super) struct Spectrum {
    data: Vec<Complex64>,
    gain: Vec<f64>,
    work: Vec<Complex64>,
    inverse_y: Arc<dyn Fft<f64>>,
    inverse_x: Arc<dyn ComplexToReal<f64>>,
}

impl Spectrum {
    pub(super) fn new(original: &[u8], clean: &[u8], width: usize, height: usize) -> Result<Self> {
        let w = width + 2 * PAD;
        let h = height + 2 * PAD;
        let mut rows = RealFftPlanner::<f64>::new();
        let mut cols = FftPlanner::<f64>::new();
        let forward_x = rows.plan_fft_forward(w);
        let forward_y = cols.plan_fft_forward(h);
        let bins = forward_x.complex_len();
        let mut work = vec![Complex64::default(); bins * h];
        let mut data = vec![Complex64::default(); 3 * bins * h];
        let x_offsets: Vec<_> = (0..w)
            .map(|x| 3 * reflect(x as isize - PAD as isize, width))
            .collect();
        let y_offsets: Vec<_> = (0..h)
            .map(|y| bins * reflect(y as isize - PAD as isize, height))
            .collect();

        for (c, plane) in data.chunks_exact_mut(bins * h).enumerate() {
            // Reflect rows after their horizontal FFT, not before, so each
            // distinct source row only needs transforming once.
            work[..bins * height]
                .par_chunks_exact_mut(bins)
                .enumerate()
                .with_min_len(8)
                .try_for_each_init(
                    || (forward_x.make_input_vec(), forward_x.make_scratch_vec()),
                    |(line, scratch), (y, out)| {
                        let base = y * width * 3 + c;
                        for (v, &dx) in line.iter_mut().zip(&x_offsets) {
                            *v = f64::from(clean[base + dx]) - f64::from(original[base + dx]);
                        }
                        forward_x.process_with_scratch(line, out, scratch)
                    },
                )?;
            plane
                .par_chunks_exact_mut(h)
                .enumerate()
                .with_min_len(8)
                .for_each_init(
                    || vec![Complex64::default(); forward_y.get_inplace_scratch_len()],
                    |scratch, (x, column)| {
                        for (v, &dy) in column.iter_mut().zip(&y_offsets) {
                            *v = work[dy + x];
                        }
                        forward_y.process_with_scratch(column, scratch);
                    },
                );
        }
        Ok(Self {
            data,
            gain: vec![0.0; bins * h],
            work,
            inverse_y: cols.plan_fft_inverse(h),
            inverse_x: rows.plan_fft_inverse(w),
        })
    }

    pub(super) fn filter(&mut self, original: &[u8], sigma: f64, order: u32) -> Result<Vec<f32>> {
        let w = self.inverse_x.len();
        let h = self.inverse_y.len();
        let stride = 3 * (w - 2 * PAD);
        let norm = 1.0 / (w * h) as f64;
        // (f/fc)^(2n) = ((fx^2 + fy^2) / fc^2)^n. Use the reciprocal
        // cutoff so subnormal positive sigmas also give a valid passband.
        let cutoff_inv_sq = (PI * sigma).powi(2) / (LN_2 * 0.5);
        self.gain
            .par_chunks_exact_mut(h)
            .enumerate()
            .for_each(|(x, column)| {
                let fx_sq = (x as f64 / w as f64).powi(2);
                for (y, g) in column.iter_mut().enumerate() {
                    let fy = y.min(h - y) as f64 / h as f64;
                    let ratio_sq = (fx_sq + fy * fy) * cutoff_inv_sq;
                    *g = 1.0 / (1.0 + ratio_sq.powi(order as i32));
                }
            });

        let mut output = vec![0.0; original.len()];
        let inverse_y = &self.inverse_y;
        let inverse_x = &self.inverse_x;
        let work = &mut self.work;
        for (c, plane) in self.data.chunks_exact(work.len()).enumerate() {
            work.par_chunks_exact_mut(h)
                .zip(plane.par_chunks_exact(h))
                .zip(self.gain.par_chunks_exact(h))
                .with_min_len(8)
                .for_each_init(
                    || vec![Complex64::default(); inverse_y.get_inplace_scratch_len()],
                    |scratch, ((column, src), gain)| {
                        for ((v, &sample), &g) in column.iter_mut().zip(src).zip(gain) {
                            *v = sample * g;
                        }
                        inverse_y.process_with_scratch(column, scratch);
                    },
                );
            output
                .par_chunks_exact_mut(stride)
                .zip(original.par_chunks_exact(stride))
                .enumerate()
                .with_min_len(8)
                .try_for_each_init(
                    || {
                        (
                            inverse_x.make_input_vec(),
                            inverse_x.make_output_vec(),
                            inverse_x.make_scratch_vec(),
                        )
                    },
                    |(spectrum, line, scratch), (y, (dst, src))| {
                        for (v, col) in spectrum.iter_mut().zip(work.chunks_exact(h)) {
                            *v = col[y + PAD];
                        }
                        // DC and (only at even lengths) Nyquist must be real.
                        // Remove the roundoff left by the complex inverse.
                        spectrum[0].im = 0.0;
                        if w.is_multiple_of(2) {
                            spectrum[w / 2].im = 0.0;
                        }
                        inverse_x.process_with_scratch(spectrum, line, scratch)?;
                        for (x, &low) in line[PAD..w - PAD].iter().enumerate() {
                            let i = x * 3 + c;
                            dst[i] = (f64::from(src[i]) + low * norm).clamp(0.0, 255.0) as f32;
                        }
                        Ok::<_, realfft::FftError>(())
                    },
                )?;
        }
        Ok(output)
    }
}
