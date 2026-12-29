mod bench;
mod caption;
#[cfg(test)]
mod checkpoint;
mod dit;
mod engine;
mod features;
mod files;
mod metrics;
mod params;
mod progress;
mod report;
mod resample;
mod restore;
mod schedule;
mod setup;
mod text;
mod vae;
mod weights;

use std::{
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{Context, Result, ensure};
use clap::{Args, Parser, Subcommand};
use image::RgbImage;

use engine::{Engine, elapsed};
use params::{ModelArgs, Recipe, RestorationArgs, Sampling};
use progress::Output;
use restore::Restoration;

#[derive(Parser)]
#[command(
    name = env!("CARGO_BIN_NAME"),
    version,
    about = "Qwen-Image-2.1 restoration and reproducible parameter sweeps on Apple silicon",
    after_help = "First run:\n  ReModeLiX setup --plan\n  ReModeLiX setup\n  ReModeLiX sweep photo.jpg --preset quick\n\nOnly setup downloads weights. Filter, compare and sweep --plan need no model."
)]
struct Cli {
    /// Number of CPU threads used for image processing, independent of the Metal worker.
    #[arg(long, global = true, default_value_t = 6)]
    workers: usize,
    #[command(flatten)]
    output: Output,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Download or verify the restoration weights, Lightning adapter or caption model.
    Setup(setup::Args),
    /// Describe an image locally. Print the caption and optionally save it for reuse.
    #[command(
        after_help = "Install once: ReModeLiX setup --caption\nSave: ReModeLiX caption photo.jpg -o out/photo.caption.txt\nReuse: ReModeLiX restore photo.jpg --caption-file out/photo.caption.txt"
    )]
    Caption(caption::Args),
    /// Sample a clean image and restore detail from the original.
    #[command(
        after_help = "For a small change, try:\n  ReModeLiX restore photo.jpg --resolution 768 --steps 32 --denoise 0.84375"
    )]
    Restore(Box<Restore>),
    /// Apply restoration to an existing clean image without loading the model.
    Filter {
        input: PathBuf,
        clean: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[command(flatten)]
        restoration: RestorationArgs,
    },
    /// Compare a candidate with a reference image at the reference resolution.
    Compare {
        reference: PathBuf,
        candidate: PathBuf,
        #[arg(long)]
        visual: Option<PathBuf>,
    },
    /// Compare restorations with a built-in sweep or a custom JSON grid.
    #[command(visible_alias = "sweep")]
    Bench(bench::Args),
}

#[derive(Args)]
struct Restore {
    input: PathBuf,
    /// Final image path [default: out/<stem>_restore.png].
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Keep a lossless <stem>_clean.png next to the restored image.
    #[arg(long)]
    keep_intermediate: bool,
    /// Save intermediate MLX tensors for numerical comparisons, using a fresh directory.
    #[arg(long)]
    trace: Option<PathBuf>,
    #[command(flatten)]
    model: ModelArgs,
    #[command(flatten)]
    sampling: Sampling,
    #[command(flatten)]
    restoration: RestorationArgs,
    #[command(flatten)]
    caption: caption::Options,
}

fn save_output(original: &RgbImage, clean: &RgbImage, recipe: Recipe, path: &Path) -> Result<()> {
    if let Some(filter) = recipe.filter {
        let output = Restoration::new(original, clean)?
            .filter(filter.mode, filter.sigma, filter.order)?
            .image(recipe.unsharp)?;
        files::save(&output, path)
    } else {
        files::save(clean, path)
    }
}

fn restore(args: Restore, ui: Output) -> Result<()> {
    let started = Instant::now();
    let mut g = args.sampling.resolve()?;
    let recipe = args.restoration.resolve()?;
    let output = args.output.unwrap_or_else(|| {
        let mut name = args.input.file_stem().unwrap_or_default().to_owned();
        name.push("_restore.png");
        Path::new("out").join(name)
    });
    let progress = ui.progress("Reading input image")?;
    let original = files::load(&args.input)?;
    let model = args.model.resolve(std::slice::from_ref(&g))?;
    let adapter = g.lightning != 0.0;
    ensure!(
        !args.model.merge_lightning || adapter,
        "--merge-lightning needs a nonzero Lightning strength"
    );
    let input_id = files::image_id(&original);
    let caption = args.caption.resolve(&original, &input_id, &progress)?;
    if let Some(caption) = &caption {
        g.prompt.clone_from(&caption.text);
    }
    if let Some(dir) = &args.trace {
        std::fs::create_dir(dir)
            .with_context(|| format!("--trace needs a new directory: {}", dir.display()))?;
    }
    progress.stage("Loading model");
    let mut engine = Engine::load(
        &model,
        args.model.merge_lightning.then_some(g.lightning),
        None,
    )?;
    let (clean, times) =
        engine.generate(&original, &input_id, &g, args.trace.as_deref(), &progress)?;
    let start = Instant::now();
    let intermediate = (args.keep_intermediate && recipe.filter.is_some())
        .then(|| files::sibling(&output, "_clean.png"));
    if let Some(path) = &intermediate {
        progress.stage("Saving clean image");
        files::save(&clean, path)?;
    }
    progress.stage(if recipe.filter.is_some() {
        "Restoring detail and saving"
    } else {
        "Saving image"
    });
    save_output(&original, &clean, recipe, &output)?;
    let output_ms = elapsed(start);
    let total_ms = elapsed(started);
    drop(progress);
    if ui.json {
        let mut summary = serde_json::json!({"output": output, "generation": g, "restoration": recipe,
            "mlx": times, "postprocess_and_save_ms": output_ms});
        if let Some(caption) = &caption {
            summary["caption"] = serde_json::to_value(caption)?;
        }
        println!("{summary}");
    } else {
        println!("Saved         {}", output.display());
        if let Some(caption) = &caption {
            caption.report();
        }
        if let Some(path) = intermediate {
            println!("  Clean       {}", path.display());
        }
        if let Some(path) = args.trace {
            println!("  Trace       {}", path.display());
        }
        report::sampling(&g, args.model.merge_lightning, &times);
        println!("  Filter      {recipe}");
        report::timings(&times, output_ms, total_ms);
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    ensure!((1..=64).contains(&cli.workers), "workers must be in 1..=64");
    rayon::ThreadPoolBuilder::new()
        .num_threads(cli.workers)
        .build_global()?;
    let ui = cli.output;
    match cli.command {
        Command::Setup(args) => setup::run(args, ui),
        Command::Caption(args) => caption::run(args, ui),
        Command::Restore(args) => restore(*args, ui),
        Command::Filter {
            input,
            clean,
            output,
            restoration,
        } => {
            let recipe = restoration.resolve()?;
            let start = Instant::now();
            let progress = ui.progress("Filtering and saving")?;
            save_output(
                &files::load(&input)?,
                &files::load(&clean)?,
                recipe,
                &output,
            )?;
            let ms = elapsed(start);
            drop(progress);
            if ui.json {
                println!(
                    "{}",
                    serde_json::json!({"output": output, "restoration": recipe, "total_ms": ms})
                );
            } else {
                println!(
                    "Saved         {}\n  Filter      {recipe}\n  Total       {}",
                    output.display(),
                    report::duration(ms)
                );
            }
            Ok(())
        }
        Command::Compare {
            reference,
            candidate,
            visual,
        } => {
            let progress = ui.progress("Comparing images")?;
            let a = files::load(&reference)?;
            let b = files::load(&candidate)?;
            let metrics = metrics::Reference::new(&a)?.compare(&b)?;
            if let Some(output) = &visual {
                progress.stage("Saving comparison");
                files::save(&metrics::visual(&a, &b, &metrics), output)?;
            }
            drop(progress);
            if ui.json {
                println!("{}", serde_json::to_string(&metrics)?);
            } else {
                println!("{metrics}");
                if let Some(output) = visual {
                    println!("  Preview     {}", output.display());
                }
            }
            Ok(())
        }
        Command::Bench(args) => bench::run(args, cli.workers, ui),
    }
}
