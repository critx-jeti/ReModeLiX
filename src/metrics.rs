//! RGB comparison and side-by-side previews at the reference aspect ratio.

use std::{borrow::Cow, fmt, sync::OnceLock};

use anyhow::{Result, ensure};
use font8x8::{BASIC_FONTS, UnicodeFonts};
use image::{Rgb, RgbImage};
use rayon::prelude::*;
use serde::{Serialize, Serializer};

use crate::restore::{blur, resize};

const WINDOW: usize = 7;

#[derive(Debug, Clone, Copy, Serialize)]
pub(crate) struct Metrics {
    pub(crate) shape: [u32; 3],
    pub(crate) mse: f64,
    pub(crate) mae: f64,
    #[serde(serialize_with = "serialize_psnr")]
    pub(crate) psnr_db: f64,
    pub(crate) ssim: f64,
    pub(crate) ssim_low_pass: f64,
    pub(crate) ssim_high_pass: f64,
    pub(crate) hist_corr_rgb: [f64; 3],
    pub(crate) mean_hist_corr: f64,
}

// JSON has no infinite number. Keep perfect matches distinct from missing data.
fn serialize_psnr<S: Serializer>(value: &f64, serializer: S) -> Result<S::Ok, S::Error> {
    if *value == f64::INFINITY {
        serializer.serialize_str("Infinity")
    } else {
        serializer.serialize_f64(*value)
    }
}

impl fmt::Display for Metrics {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [h, w, _] = self.shape;
        let [r, g, b] = self.hist_corr_rgb;
        writeln!(f, "Comparison    {w} × {h}  ·  RGB")?;
        writeln!(
            f,
            "  SSIM        {:.4}  ·  low-pass {:.4}  ·  high-pass {:.4}",
            self.ssim, self.ssim_low_pass, self.ssim_high_pass
        )?;
        writeln!(
            f,
            "  PSNR        {:.2} dB  ·  MAE {:.3}  ·  MSE {:.3}",
            self.psnr_db, self.mae, self.mse
        )?;
        write!(
            f,
            "  Histogram   R {r:.4}  ·  G {g:.4}  ·  B {b:.4}  ·  mean {:.4}",
            self.mean_hist_corr
        )
    }
}

pub(crate) struct Reference<'a> {
    image: &'a RgbImage,
    features: OnceLock<Features>,
}

impl<'a> Reference<'a> {
    pub(crate) fn new(image: &'a RgbImage) -> Result<Self> {
        let (w, h) = image.dimensions();
        ensure!(
            w.min(h) >= WINDOW as u32,
            "SSIM needs at least a {WINDOW}x{WINDOW} reference, got {w}x{h}"
        );
        Ok(Self {
            image,
            features: OnceLock::new(),
        })
    }

    pub(crate) fn compare(&self, other: &RgbImage) -> Result<Metrics> {
        ensure!(
            other.width() > 0 && other.height() > 0,
            "empty comparison image"
        );
        let other = aligned(self.image, other);
        let (w, h) = self.image.dimensions();
        let shape = [h, w, 3];
        let a = samples(self.image);
        let b = samples(&other);
        if a == b {
            return Ok(Metrics {
                shape,
                mse: 0.0,
                mae: 0.0,
                psnr_db: f64::INFINITY,
                ssim: 1.0,
                ssim_low_pass: 1.0,
                ssim_high_pass: 1.0,
                hist_corr_rgb: [1.0; 3],
                mean_hist_corr: 1.0,
            });
        }

        let mut absolute = 0_u64;
        let mut squared = 0_u64;
        for (&x, &y) in a.iter().zip(b) {
            let d = u64::from(x.abs_diff(y));
            absolute += d;
            squared += d * d;
        }
        let mse = squared as f64 / a.len() as f64;
        // Finish the reference blur before allocating the candidate's float buffers.
        let left = self.features.get_or_init(|| Features::new(self.image));
        let right = Features::new(&other);
        let hist_corr_rgb = std::array::from_fn(|c| correlation(&left.hist[c], &right.hist[c]));
        let pairs: [(&[u8], &[u8]); 3] =
            [(a, b), (&left.low, &right.low), (&left.high, &right.high)];
        let mut scores = [[0.0; 3]; 3];
        scores.par_iter_mut().zip(pairs).for_each(|(band, (x, y))| {
            band.par_iter_mut().enumerate().for_each(|(c, score)| {
                *score = ssim_channel(x, y, w as usize, c);
            });
        });
        // Fixed summation order, independent of the Rayon worker count.
        let [ssim, ssim_low_pass, ssim_high_pass] = scores.map(|rgb| rgb.iter().sum::<f64>() / 3.0);
        Ok(Metrics {
            shape,
            mse,
            mae: absolute as f64 / a.len() as f64,
            psnr_db: 10.0 * (255.0 * 255.0 / mse).log10(),
            ssim,
            ssim_low_pass,
            ssim_high_pass,
            hist_corr_rgb,
            mean_hist_corr: hist_corr_rgb.iter().sum::<f64>() / 3.0,
        })
    }
}

fn aligned<'a>(reference: &RgbImage, other: &'a RgbImage) -> Cow<'a, RgbImage> {
    if reference.dimensions() == other.dimensions() {
        Cow::Borrowed(other)
    } else {
        Cow::Owned(resize(other, reference.width(), reference.height()))
    }
}

fn samples(image: &RgbImage) -> &[u8] {
    // ImageBuffer::from_raw also accepts containers larger than the image.
    &image.as_raw()[..image.width() as usize * image.height() as usize * 3]
}

struct Features {
    low: Vec<u8>,
    high: Vec<u8>,
    hist: [[usize; 256]; 3],
}

impl Features {
    fn new(image: &RgbImage) -> Self {
        let raw = samples(image);
        let pixels: Vec<_> = raw.iter().copied().map(f32::from).collect();
        let smooth = blur(
            &pixels,
            image.width() as usize,
            image.height() as usize,
            3,
            1.95,
        );
        drop(pixels);
        let mut low = Vec::with_capacity(raw.len());
        let mut high = Vec::with_capacity(raw.len());
        let mut hist = [[0; 256]; 3];
        for (i, (&x, blurred)) in raw.iter().zip(smooth).enumerate() {
            hist[i % 3][x as usize] += 1;
            // Float-to-u8 casts saturate and truncate like clip(...).astype(uint8).
            // Subtract the unquantized blur, not the low-pass byte.
            low.push(blurred as u8);
            high.push((f32::from(x) - blurred + 128.0) as u8);
        }
        Self { low, high, hist }
    }
}

fn correlation(a: &[usize; 256], b: &[usize; 256]) -> f64 {
    let (mut x, mut y, mut xx, mut yy, mut xy) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (&a, &b) in a.iter().zip(b) {
        // calcHist returns float32 counts; compareHist accumulates in float64.
        let a = f64::from(a as f32);
        let b = f64::from(b as f32);
        x += a;
        y += b;
        xx += a * a;
        yy += b * b;
        xy += a * b;
    }
    let denom2 = (xx - x * x / 256.0) * (yy - y * y / 256.0);
    if denom2.abs() > f64::EPSILON {
        (xy - x * y / 256.0) / denom2.sqrt()
    } else {
        1.0 // OpenCV HISTCMP_CORREL for a uniform histogram
    }
}

// Sufficient statistics for one window: sum(x), sum(y), sum(x²+y²), sum(xy).
// Even the products of sums for 49 byte samples fit in i32.
type Moments = [i32; 4];

fn update_row(columns: &mut [Moments], a: &[u8], b: &[u8], c: usize, sign: i32) {
    for ((col, x), y) in columns
        .iter_mut()
        .zip(a.as_chunks::<3>().0)
        .zip(b.as_chunks::<3>().0)
    {
        let x = i32::from(x[c]);
        let y = i32::from(y[c]);
        col[0] += sign * x;
        col[1] += sign * y;
        col[2] += sign * (x * x + y * y);
        col[3] += sign * x * y;
    }
}

fn window_ssim([x, y, squares, xy]: Moments) -> f64 {
    // skimage's default uniform window and sample covariance. Clear the
    // denominators N² (means) and N(N-1) (covariances) before division.
    const N: i32 = (WINDOW * WINDOW) as i32;
    const C1: f64 = (0.01 * 255.0) * (0.01 * 255.0) * (N * N) as f64;
    const C2: f64 = (0.03 * 255.0) * (0.03 * 255.0) * (N * (N - 1)) as f64;
    let sums_squared = x * x + y * y;
    let numerator = (f64::from(2 * x * y) + C1) * (f64::from(2 * (N * xy - x * y)) + C2);
    let denominator = (f64::from(sums_squared) + C1) * (f64::from(N * squares - sums_squared) + C2);
    numerator / denominator
}

fn ssim_channel(a: &[u8], b: &[u8], width: usize, c: usize) -> f64 {
    // skimage crops the filter radius off every edge: only complete windows
    // contribute. Roll both axes to avoid allocating five full moment images.
    let stride = width * 3;
    let mut columns = vec![[0; 4]; width];
    let mut total = 0.0;
    for (row, (x, y)) in a
        .chunks_exact(stride)
        .zip(b.chunks_exact(stride))
        .enumerate()
    {
        if row >= WINDOW {
            let start = (row - WINDOW) * stride;
            update_row(&mut columns, &a[start..], &b[start..], c, -1);
        }
        update_row(&mut columns, x, y, c, 1);
        if row + 1 < WINDOW {
            continue;
        }
        let mut sums = [0; 4];
        for col in &columns[..WINDOW - 1] {
            for i in 0..4 {
                sums[i] += col[i];
            }
        }
        for span in columns.windows(WINDOW) {
            for i in 0..4 {
                sums[i] += span[WINDOW - 1][i];
            }
            total += window_ssim(sums);
            for i in 0..4 {
                sums[i] -= span[0][i];
            }
        }
    }
    total / ((width + 1 - WINDOW) * (a.len() / stride + 1 - WINDOW)) as f64
}

fn label(canvas: &mut RgbImage, x: u32, y: u32, text: &str, color: Rgb<u8>) {
    for (i, ch) in text.chars().enumerate() {
        if let Some(glyph) = BASIC_FONTS.get(ch) {
            for (row, bits) in glyph.into_iter().enumerate() {
                for bit in 0..8 {
                    if bits & (1 << bit) != 0 {
                        let x = x + i as u32 * 16 + bit * 2;
                        let y = y + row as u32 * 2;
                        for dy in 0..2 {
                            for dx in 0..2 {
                                canvas.put_pixel(x + dx, y + dy, color);
                            }
                        }
                    }
                }
            }
        }
    }
}

// Fractional source-pixel coverage for INTER_AREA, in units of 1/output.
fn coverage(i: u32, input: u32, output: u32) -> impl Iterator<Item = (u32, u64)> {
    let scale = u64::from(output);
    let start = u64::from(i) * u64::from(input);
    let end = start + u64::from(input);
    (start / scale..end.div_ceil(scale)).map(move |j| {
        let overlap = end.min((j + 1) * scale) - start.max(j * scale);
        (j as u32, overlap)
    })
}

fn panel(canvas: &mut RgbImage, image: &RgbImage, left: u32, top: u32, w: u32, h: u32) {
    if image.dimensions() == (w, h) {
        image::imageops::replace(canvas, image, i64::from(left), i64::from(top));
        return;
    }
    let area = u64::from(image.width()) * u64::from(image.height());
    for y in 0..h {
        for x in 0..w {
            let mut rgb = [0; 3];
            for (sy, wy) in coverage(y, image.height(), h) {
                for (sx, wx) in coverage(x, image.width(), w) {
                    let pixel = image.get_pixel(sx, sy);
                    for c in 0..3 {
                        rgb[c] += u64::from(pixel[c]) * wx * wy;
                    }
                }
            }
            let color = Rgb(rgb.map(|v| ((v + area / 2) / area) as u8));
            canvas.put_pixel(left + x, top + y, color);
        }
    }
}

/// Render a pair after a successful comparison, using the same alignment.
pub(crate) fn visual(a: &RgbImage, b: &RgbImage, m: &Metrics) -> RgbImage {
    const PAD: u32 = 24;
    const GAP: u32 = 16;
    const TOP: u32 = PAD + 36;
    let b = aligned(a, b);
    let line1 = format!(
        "PSNR {:.2} dB   SSIM {:.4}   MAE {:.2}",
        m.psnr_db, m.ssim, m.mae
    );
    let line2 = format!(
        "SSIM low {:.4}   SSIM high {:.4}   hist corr {:.4}",
        m.ssim_low_pass, m.ssim_high_pass, m.mean_hist_corr
    );
    // Keep a 720px target height without unbounded canvases for panoramas;
    // reserve enough space for both labels and scores even on tall portraits.
    const MAX_WIDTH: u64 = ((16_384 - GAP) / 2 - PAD) as u64;
    let h = (MAX_WIDTH * u64::from(a.height()) / u64::from(a.width())).clamp(1, 720);
    let w = (h * u64::from(a.width()) / u64::from(a.height())).clamp(1, MAX_WIDTH) as u32;
    let h = h as u32;
    let col = w.max((line1.len().max(line2.len()) as u32 * 16 - GAP) / 2);
    let width = 2 * (PAD + col) + GAP;
    let mut canvas = RgbImage::from_pixel(width, TOP + h + 84 + PAD, Rgb([24; 3]));
    for (image, name, x) in [(a, "reference", PAD), (&*b, "output", PAD + col + GAP)] {
        label(&mut canvas, x, PAD + 8, name, Rgb([220; 3]));
        panel(&mut canvas, image, x + (col - w) / 2, TOP, w, h);
    }
    label(&mut canvas, PAD, TOP + h + 12, &line1, Rgb([255; 3]));
    label(&mut canvas, PAD, TOP + h + 40, &line2, Rgb([220, 200, 180]));
    canvas
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minimum_window_resize_and_perfect_match() -> Result<()> {
        assert!(Reference::new(&RgbImage::new(6, 8)).is_err());
        assert!(Reference::new(&RgbImage::new(8, 6)).is_err());
        let image = RgbImage::new(7, 9);
        let reference = Reference::new(&image)?;
        assert!(reference.compare(&RgbImage::new(0, 7)).is_err());
        let m = reference.compare(&RgbImage::new(4, 5))?;
        assert_eq!(m.shape, [9, 7, 3]);
        assert_eq!((m.mae, m.mse, m.psnr_db), (0.0, 0.0, f64::INFINITY));
        assert_eq!([m.ssim, m.ssim_low_pass, m.ssim_high_pass], [1.0; 3]);
        assert_eq!(serde_json::to_value(m)?["psnr_db"], "Infinity");
        Ok(())
    }

    #[test]
    fn corner_impulse_affects_only_one_of_four_windows_and_one_channel() -> Result<()> {
        let black = RgbImage::new(8, 8);
        let mut impulse = black.clone();
        impulse.put_pixel(0, 0, Rgb([0, 0, 255]));
        let m = Reference::new(&black)?.compare(&impulse)?;
        let c1 = 2.55_f64.powi(2);
        let c2 = 7.65_f64.powi(2);
        let single = c1 / (c1 + (255.0_f64 / 49.0).powi(2)) * c2 / (c2 + 65025.0 / 49.0);
        assert!((m.ssim - (11.0 + single) / 12.0).abs() < 1e-12);
        assert_eq!(m.mae, 255.0 / 192.0);
        assert_eq!(m.mse, 65025.0 / 192.0);
        assert!((m.psnr_db - 10.0 * 192.0_f64.log10()).abs() < 1e-12);
        assert_eq!(&m.hist_corr_rgb[..2], &[1.0, 1.0]);
        assert!(m.hist_corr_rgb[2] < 1.0);
        Ok(())
    }

    #[test]
    fn inverted_ramp_has_negative_sample_covariance_but_identical_histograms() -> Result<()> {
        let a = RgbImage::from_fn(7, 7, |x, y| Rgb([(7 * y + x) as u8; 3]));
        let b = RgbImage::from_fn(7, 7, |x, y| Rgb([(48 - 7 * y - x) as u8; 3]));
        let m = Reference::new(&a)?.compare(&b)?;
        let variance = 49.0 * 50.0 / 12.0;
        let c2 = 7.65_f64.powi(2);
        assert!((m.ssim - (c2 - 2.0 * variance) / (c2 + 2.0 * variance)).abs() < 1e-12);
        assert_eq!(m.mean_hist_corr, 1.0);
        assert_eq!(correlation(&[1; 256], &[0; 256]), 1.0);
        Ok(())
    }

    #[test]
    fn bands_truncate_the_float_residual_and_clip_both_extremes() {
        let mut image = RgbImage::from_pixel(17, 17, Rgb([0, 255, 0]));
        image.put_pixel(8, 8, Rgb([255, 0, 0]));
        let bands = Features::new(&image);
        let center = 3 * (8 * 17 + 8);
        assert_eq!(&bands.low[center..center + 3], &[10, 244, 0]);
        assert_eq!(&bands.high[center..center + 3], &[255, 0, 128]);
        assert_eq!(bands.high[center + 3], 118);
    }

    #[test]
    fn extreme_aspect_ratios_keep_both_panels_inside_preview_bounds() -> Result<()> {
        let color = Rgb([120, 10, 90]);
        for (w, h) in [(7, 16_384), (16_384, 7)] {
            let image = RgbImage::from_pixel(w, h, color);
            let metrics = Reference::new(&image)?.compare(&image)?;
            let preview = visual(&image, &image, &metrics);
            assert!(preview.width() <= 16_384 && preview.height() <= 888);
            let split = preview.width() / 2;
            for start in [0, split] {
                assert!((start..start + split).any(|x| *preview.get_pixel(x, 60) == color));
            }
        }
        Ok(())
    }

    #[test]
    fn preview_weights_partial_pixels_without_swapping_channels() {
        let mut source = RgbImage::new(3, 1);
        source.put_pixel(1, 0, Rgb([255, 0, 90]));
        let mut canvas = RgbImage::new(4, 3);
        panel(&mut canvas, &source, 1, 1, 2, 1);
        assert_eq!(canvas.get_pixel(1, 1), &Rgb([85, 0, 30]));
        assert_eq!(canvas.get_pixel(2, 1), &Rgb([85, 0, 30]));
    }
}
