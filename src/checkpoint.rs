//! Opt-in numerical regression on the locally supplied Q4 model. No downloads.
use super::*;
use mlx_rs::Array;

// Independent MFLUX 0.25.0 / MLX 0.32.2 traces on M3 Max with an empty prompt,
// the checkpoint's Q4 text encoder and the unbaked LightX2V attention LoRA.
// Entries sample the flattened final latent starting at index 23, stride 341.
const BASE: [f32; 12] = [
    -1.3984375, 0.91015625, -0.8671875, 1.0078125, 1.1953125, -1.359375, 0.9296875, -1.34375,
    0.828125, -1.1484375, 1.3046875, -1.3671875,
];
const ADAPTED: [f32; 12] = [
    -1.359375, 0.796875, -1.078125, 1.0703125, 1.1640625, -1.3828125, 0.99609375, -0.8671875,
    0.96484375, -1.1640625, 1.3359375, -1.3125,
];

#[test]
#[ignore = "requires the Qwen-Image-2.1-mflux-q4 export and LightX2V adapter on Metal"]
fn checkpoint_reuses_inputs_not_adapted_prefixes() -> Result<()> {
    let input = RgbImage::from_fn(128, 128, |x, y| {
        let blue = (x as f64 / 6.0).sin() * 40.0 + (y as f64 / 16.0).cos() * 60.0 + 135.0;
        image::Rgb([(x * 2 + y * 3) as u8, (x * x + y * 5) as u8, blue as u8])
    });
    let input_id = files::image_id(&input);
    let dir = tempfile::tempdir()?;
    let features = Some(dir.path().join("features"));
    let cli = Cli::try_parse_from([
        env!("CARGO_BIN_NAME"),
        "restore",
        "input.png",
        "--resolution",
        "128",
        "--steps",
        "4",
        "--denoise",
        "0.5",
        "--seed",
        "42",
        "--scheduler",
        "linear",
    ])?;
    let Command::Restore(args) = cli.command else {
        unreachable!()
    };
    let mut generation = args.sampling.resolve()?;
    generation.lightning = 0.8;
    let model = args.model.resolve(std::slice::from_ref(&generation))?;
    let mut engine = Engine::load(&model, None, features.clone())?;
    let progress = progress::Progress::default();
    let mut first = None;
    for (strength, expected, rgb) in [
        (0.0, BASE, [120.126, 126.040, 152.966]),
        (0.8, ADAPTED, [121.957, 125.883, 147.833]),
    ] {
        generation.lightning = strength;
        let (image, timing) =
            engine.generate(&input, &input_id, &generation, Some(dir.path()), &progress)?;
        assert_eq!(timing.evaluations, 2);
        let mut trace = Array::load_safetensors(dir.path().join("latent-001.safetensors"))?;
        let latent = trace
            .remove("latent-001")
            .context("missing final latent")?
            .as_type::<f32>()?;
        for (i, &v) in expected.iter().enumerate() {
            let actual = latent.try_as_slice::<f32>()?[23 + i * 341];
            assert!(
                (actual - v).abs() < 0.004,
                "strength {strength}, sample {i}: {actual} vs {v}"
            );
        }
        for (c, target) in rgb.iter().enumerate() {
            let mean = image.pixels().map(|p| f64::from(p[c])).sum::<f64>() / 16384.0;
            assert!(
                (mean - target).abs() < 0.02,
                "channel {c} mean {mean} vs {target}"
            );
        }
        first.get_or_insert(image);
    }
    let base = first.context("missing baseline")?;
    generation.lightning = 0.0;
    let (returned, _) = engine.generate(&input, &input_id, &generation, None, &progress)?;
    assert_eq!(files::image_id(&returned), files::image_id(&base));
    drop(engine);
    let model = args.model.resolve(std::slice::from_ref(&generation))?;
    let mut restarted = Engine::load(&model, None, features)?;
    let (resumed, _) = restarted.generate(&input, &input_id, &generation, None, &progress)?;
    assert_eq!(files::image_id(&resumed), files::image_id(&base));
    Ok(())
}
