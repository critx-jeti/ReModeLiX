//! Detail restoration on interleaved RGB rows. Clip before blending and
//! truncate to bytes only after sharpening.
mod butterworth;
mod gaussian;
mod lanczos;
#[cfg(test)]
mod tests;

use std::borrow::Cow;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use image::RgbImage;
use rayon::prelude::*;

use butterworth::Spectrum;
pub(crate) use gaussian::blur;
use gaussian::gaussian;
pub(crate) use lanczos::resize;

#[derive(
    Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Mode {
    Gaussian,
    Edge,
    Butterworth,
}

impl Mode {
    pub(crate) fn default_sigma(self) -> f64 {
        match self {
            Self::Gaussian | Self::Edge => 0.8,
            Self::Butterworth => 2.4,
        }
    }
}

// Both BORDER_REFLECT_101 and np.pad(mode="reflect") exclude the edge
// sample. Padding may span several periods, including on tiny inputs.
fn reflect(index: isize, length: usize) -> usize {
    if length == 1 {
        return 0;
    }
    let period = 2 * (length - 1);
    let i = index.unsigned_abs() % period;
    i.min(period - i)
}

fn sobel_magnitude(original: &[u8], width: usize, height: usize) -> Vec<f32> {
    // COLOR_RGB2GRAY rounds to uint8 *before* conversion to float32.
    let gray: Vec<_> = original
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| {
            let y = 9798 * u32::from(p[0]) + 19235 * u32::from(p[1]) + 3735 * u32::from(p[2]);
            ((y + (1 << 14)) >> 15) as f32
        })
        .collect();
    let mut magnitude = vec![0.0; gray.len()];
    magnitude
        .par_chunks_exact_mut(width)
        .enumerate()
        .for_each(|(y, row)| {
            let top = &gray[reflect(y as isize - 1, height) * width..];
            let mid = &gray[y * width..];
            let bottom = &gray[reflect(y as isize + 1, height) * width..];
            for (x, v) in row.iter_mut().enumerate() {
                let l = if x == 0 { 1.min(width - 1) } else { x - 1 };
                let r = if x + 1 == width {
                    x.saturating_sub(1)
                } else {
                    x + 1
                };
                let gx = top[r] - top[l] + 2.0 * (mid[r] - mid[l]) + bottom[r] - bottom[l];
                let gy = bottom[l] - top[l] + 2.0 * (bottom[x] - top[x]) + bottom[r] - top[r];
                *v = (gx * gx + gy * gy).sqrt();
            }
        });
    magnitude
}

fn percentile_99(values: &mut [f32]) -> f64 {
    let position = (values.len() - 1) as f64 * 0.99;
    let (_, lo, tail) = values.select_nth_unstable_by(position as usize, f32::total_cmp);
    let hi = tail.iter().copied().fold(f32::INFINITY, f32::min);
    if tail.is_empty() {
        f64::from(*lo)
    } else {
        f64::from(*lo) + position.fract() * f64::from(hi - *lo)
    }
}

fn edge_mask(original: &[u8], width: usize, height: usize) -> Vec<f32> {
    let mut magnitude = sobel_magnitude(original, width, height);
    let mut mask = blur(&magnitude, width, height, 1, 2.0);
    magnitude.copy_from_slice(&mask);
    let scale = (percentile_99(&mut magnitude) + 1e-6) as f32;
    for m in &mut mask {
        *m = (*m / scale).clamp(0.0, 1.0);
    }
    mask
}

pub(crate) struct Restoration<'a> {
    width: usize,
    height: usize,
    original: &'a [u8],
    clean: Cow<'a, [u8]>,
    // Keep only the current Gaussian radius and the fixed edge detail.
    // Sweep length must not determine memory consumption.
    last: Option<(f64, Arc<Vec<f32>>)>,
    sharp: Option<Arc<Vec<f32>>>,
    mask: Option<Vec<f32>>,
    spectrum: Option<Spectrum>,
}

impl<'a> Restoration<'a> {
    pub(crate) fn new(original: &'a RgbImage, clean: &'a RgbImage) -> Result<Self> {
        for image in [original, clean] {
            let (w, h) = image.dimensions();
            ensure!(w > 0 && h > 0, "restoration requires non-empty RGB images");
            ensure!(
                w <= 16384 && h <= 16384 && w * h <= 32 * 1024 * 1024,
                "restoration input too large: {w}x{h}"
            );
        }
        let (w, h) = original.dimensions();
        let len = (w * h * 3) as usize;
        let clean = if clean.dimensions() == (w, h) {
            Cow::Borrowed(&clean.as_raw()[..len])
        } else {
            Cow::Owned(resize(clean, w, h).into_raw())
        };
        Ok(Self {
            width: w as usize,
            height: h as usize,
            original: &original.as_raw()[..len],
            clean,
            last: None,
            sharp: None,
            mask: None,
            spectrum: None,
        })
    }

    fn split_and_combine(&self, sigma: f64) -> Arc<Vec<f32>> {
        let mut clean = gaussian(&self.clean, self.width, self.height, 3, sigma);
        let low = gaussian(self.original, self.width, self.height, 3, sigma);
        for ((v, &input), smooth) in clean.iter_mut().zip(self.original).zip(low) {
            *v = (*v + (f32::from(input) - smooth)).clamp(0.0, 255.0);
        }
        Arc::new(clean)
    }

    fn gaussian(&mut self, sigma: f64) -> Arc<Vec<f32>> {
        if sigma == 1.0 {
            if let Some(sharp) = &self.sharp {
                return Arc::clone(sharp);
            }
            let sharp = self.split_and_combine(sigma);
            self.sharp = Some(Arc::clone(&sharp));
            return sharp;
        }
        if let Some((previous, values)) = &self.last
            && *previous == sigma
        {
            return Arc::clone(values);
        }
        let values = self.split_and_combine(sigma);
        self.last = Some((sigma, Arc::clone(&values)));
        values
    }

    pub(crate) fn filter(&mut self, mode: Mode, sigma: f64, order: u32) -> Result<Filtered> {
        ensure!(sigma > 0.0 && sigma <= 64.0, "sigma must be in (0, 64]");
        ensure!((1..=64).contains(&order), "order must be in 1..=64");
        let values = match mode {
            Mode::Gaussian => self.gaussian(sigma),
            Mode::Edge => {
                let safe = self.gaussian(sigma);
                let sharp = self.gaussian(1.0);
                let mask = self
                    .mask
                    .get_or_insert_with(|| edge_mask(self.original, self.width, self.height));
                let mut blended = vec![0.0; safe.len()];
                blended
                    .par_chunks_exact_mut(3)
                    .enumerate()
                    .for_each(|(i, pixel)| {
                        let m = mask[i];
                        for (c, v) in pixel.iter_mut().enumerate() {
                            let j = 3 * i + c;
                            *v = (m * sharp[j] + (1.0 - m) * safe[j]).clamp(0.0, 255.0);
                        }
                    });
                Arc::new(blended)
            }
            Mode::Butterworth => {
                let spectrum = match &mut self.spectrum {
                    Some(spectrum) => spectrum,
                    empty @ None => empty.insert(Spectrum::new(
                        self.original,
                        &self.clean,
                        self.width,
                        self.height,
                    )?),
                };
                Arc::new(spectrum.filter(self.original, sigma, order)?)
            }
        };
        Ok(Filtered {
            width: self.width,
            height: self.height,
            values,
            blurred: None,
        })
    }
}

pub(crate) struct Filtered {
    width: usize,
    height: usize,
    values: Arc<Vec<f32>>,
    blurred: Option<Vec<f32>>,
}

impl Filtered {
    pub(crate) fn image(&mut self, unsharp: f64) -> Result<RgbImage> {
        ensure!(
            (0.0..=10.0).contains(&unsharp),
            "unsharp must be in [0, 10]"
        );
        // Rust float-to-u8 casts saturate and truncate, as for np.clip
        // followed by astype('uint8'). Keep the base values unmodified.
        let pixels = if unsharp == 0.0 {
            self.values.iter().map(|&v| v as u8).collect()
        } else {
            let blurred = self
                .blurred
                .get_or_insert_with(|| blur(&self.values, self.width, self.height, 3, 1.0));
            self.values
                .iter()
                .zip(blurred.iter())
                .map(|(&v, &low)| (v + unsharp as f32 * (v - low)) as u8)
                .collect()
        };
        RgbImage::from_raw(self.width as u32, self.height as u32, pixels)
            .context("unexpected restoration output shape")
    }
}
