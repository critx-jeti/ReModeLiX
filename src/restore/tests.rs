use image::Rgb;

use super::*;

#[test]
fn lanczos_uses_half_pixel_centers_and_replicated_edges() {
    let input = RgbImage::from_fn(2, 1, |x, _| {
        if x == 0 {
            Rgb([0, 255, 42])
        } else {
            Rgb([255, 0, 42])
        }
    });
    let resized = resize(&input, 4, 3);
    for y in 0..3 {
        let row: Vec<_> = (0..4).map(|x| resized.get_pixel(x, y).0).collect();
        assert_eq!(
            row,
            [[0, 255, 42], [56, 199, 42], [199, 56, 42], [255, 0, 42]]
        );
    }
}

#[test]
fn gaussian_reflects_repeatedly_across_a_two_pixel_axis() {
    // Odd distances hit the opposite pixel; even distances return home.
    let odd = 2.0 * ((-0.5f64).exp() + (-4.5f64).exp());
    let even = 1.0 + 2.0 * ((-2.0f64).exp() + (-8.0f64).exp());
    let fraction = (odd / (odd + even)) as f32;
    for (width, height) in [(2, 1), (1, 2)] {
        let result = blur(&[0.0, 10.0, 100.0, 10.0], width, height, 2, 1.0);
        let expected = [100.0 * fraction, 10.0, 100.0 * (1.0 - fraction), 10.0];
        for (got, want) in result.iter().zip(expected) {
            assert!((*got - want).abs() < 0.00002, "{got} != {want}");
        }
    }
}

#[test]
fn edge_mask_uses_rounded_luma_and_interpolated_percentile() {
    let rgb = [0, 0, 0, 0, 0, 0, 255, 0, 0];
    assert_eq!(sobel_magnitude(&rgb, 3, 1), [0.0, 304.0, 0.0]);
    assert_eq!(sobel_magnitude(&rgb, 1, 3), [0.0, 304.0, 0.0]);
    assert!((percentile_99(&mut [200.0, 0.0, 100.0]) - 198.0).abs() < 1e-10);
    assert_eq!(edge_mask(&[83, 91, 123], 1, 1), [0.0]);
}

#[test]
fn edge_blends_sharp_only_at_the_detected_boundary() -> Result<()> {
    let original = RgbImage::from_fn(31, 1, |x, _| Rgb([if x < 15 { 80 } else { 160 }; 3]));
    let clean = RgbImage::from_fn(31, 1, |x, _| Rgb([if x % 2 == 0 { 180 } else { 50 }; 3]));
    let mut pair = Restoration::new(&original, &clean)?;
    let safe = pair.filter(Mode::Gaussian, 0.01, 1)?.image(0.0)?;
    let sharp = pair.filter(Mode::Gaussian, 1.0, 1)?.image(0.0)?;
    let edge = pair.filter(Mode::Edge, 0.01, 1)?.image(0.0)?;
    assert_eq!(edge.get_pixel(0, 0), safe.get_pixel(0, 0));
    assert_ne!(edge.get_pixel(0, 0), sharp.get_pixel(0, 0));
    assert_eq!(edge.get_pixel(15, 0), sharp.get_pixel(15, 0));
    assert_ne!(edge.get_pixel(15, 0), safe.get_pixel(15, 0));
    Ok(())
}

#[test]
fn butterworth_preserves_dc_and_attenuates_each_radial_frequency() -> Result<()> {
    // Reflecting alternating samples keeps them at Nyquist, so each
    // channel here has a closed-form result with no spectral leakage.
    let original = RgbImage::from_pixel(4, 2, Rgb([17, 81, 49]));
    let clean = RgbImage::from_fn(4, 2, |x, y| {
        Rgb([
            200 * (x % 2) as u8,
            200 * y as u8,
            200 * ((x + y) % 2) as u8,
        ])
    });
    let mut pair = Restoration::new(&original, &clean)?;
    let sigma = (2.0 * std::f64::consts::LN_2).sqrt() / std::f64::consts::PI;
    let first = pair.filter(Mode::Butterworth, sigma, 2)?.image(0.0)?;
    assert_eq!(first.get_pixel(0, 0).0, [50, 50, 80]);
    assert_eq!(first.get_pixel(1, 0).0, [150, 50, 120]);
    assert_eq!(first.get_pixel(1, 1).0, [150, 150, 80]);
    let wider = pair.filter(Mode::Butterworth, 2.0 * sigma, 1)?.image(0.0)?;
    assert_eq!(wider.get_pixel(0, 1).0, [80, 120, 111]);
    assert_eq!(pair.filter(Mode::Butterworth, sigma, 2)?.image(0.0)?, first);
    Ok(())
}

#[test]
fn odd_fft_width_keeps_the_last_complex_bin() -> Result<()> {
    let original = RgbImage::from_pixel(5, 1, Rgb([30; 3]));
    let clean = RgbImage::from_fn(5, 1, |x, _| Rgb([((x * 53 + 7) % 231) as u8, 101, 209]));
    let mut pair = Restoration::new(&original, &clean)?;
    assert_eq!(pair.filter(Mode::Butterworth, 0.1, 12)?.image(0.0)?, clean);
    Ok(())
}

#[test]
fn unsharp_saturates_truncates_and_does_not_accumulate() -> Result<()> {
    let original = RgbImage::from_pixel(2, 1, Rgb([10; 3]));
    let clean = RgbImage::from_fn(2, 1, |x, _| Rgb([20 + 100 * x as u8; 3]));
    let mut filtered = Restoration::new(&original, &clean)?.filter(Mode::Gaussian, 0.01, 1)?;
    assert_eq!(filtered.image(0.25)?.into_raw(), [7, 7, 7, 132, 132, 132]);
    assert_eq!(filtered.image(10.0)?.into_raw(), [0, 0, 0, 255, 255, 255]);
    assert_eq!(filtered.image(0.0)?, clean);
    assert_eq!(filtered.image(0.5)?.into_raw(), [0, 0, 0, 144, 144, 144]);
    Ok(())
}

#[test]
fn rejects_empty_images_and_out_of_range_filters() -> Result<()> {
    let image = RgbImage::new(1, 1);
    assert!(Restoration::new(&RgbImage::new(0, 1), &image).is_err());
    let mut pair = Restoration::new(&image, &image)?;
    for sigma in [0.0, -0.5, 64.01, f64::NAN, f64::INFINITY] {
        assert!(pair.filter(Mode::Gaussian, sigma, 1).is_err());
    }
    for order in [0, 65] {
        assert!(pair.filter(Mode::Butterworth, 1.0, order).is_err());
    }
    let mut filtered = pair.filter(Mode::Gaussian, 64.0, 64)?;
    for strength in [-0.1, 10.01, f64::NAN] {
        assert!(filtered.image(strength).is_err());
    }
    Ok(())
}
