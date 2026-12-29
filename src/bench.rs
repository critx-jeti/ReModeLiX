mod plan;
mod store;

use std::{
    collections::BTreeMap,
    fs::{self, File},
    path::{Path, PathBuf},
    sync::mpsc,
    time::Instant,
};

use anyhow::{Context, Result, anyhow, ensure};
use rayon::prelude::*;
use serde_json::json;

use crate::{
    caption,
    engine::{Engine, elapsed},
    files, metrics,
    params::{Model, ModelArgs},
    progress::Output,
    report::{count, duration},
};
use plan::{Plan, Preset};
use store::Completed;

#[derive(clap::Args)]
pub(crate) struct Args {
    /// Original image. All scores are relative to its oriented RGB pixels.
    input: PathBuf,
    /// Built-in sweep. Both presets save all restored images.
    #[arg(long, value_enum, default_value = "gentle")]
    preset: Preset,
    /// Optional prompt for a built-in sweep. Defaults to empty.
    #[arg(long)]
    prompt: Option<String>,
    /// Override the built-in sampling size, in pixels per side.
    #[arg(long)]
    resolution: Option<u32>,
    /// Use a custom JSON grid instead of a built-in sweep.
    #[arg(long, conflicts_with_all = ["preset", "prompt", "resolution"])]
    grid: Option<PathBuf>,
    /// Output directory [default: out/<stem>_sweep for presets, out/bench for custom grids].
    #[arg(long)]
    out: Option<PathBuf>,
    /// Also save the restored images when running a custom grid.
    #[arg(long)]
    keep_images: bool,
    /// Expand, validate and count the grid without loading weights or writing files.
    #[arg(long)]
    plan: bool,
    #[command(flatten)]
    model: ModelArgs,
    #[command(flatten)]
    caption: caption::Options,
}

fn fingerprint(model: &Model) -> Result<BTreeMap<String, String>> {
    let root = &model.root;
    let mut files_used = vec![root.join("processor/tokenizer.json")];
    let index = root.join("model_index.json");
    if index.is_file() {
        files_used.push(index);
    }
    let components = [&model.text_encoder, &model.transformer, &model.vae];
    for component in components {
        for name in [
            "model.safetensors.index.json",
            "diffusion_pytorch_model.safetensors.index.json",
        ] {
            let index = root.join(component.name).join(name);
            if index.is_file() {
                files_used.push(index);
            }
        }
    }
    files_used
        .par_iter()
        .chain(components.into_par_iter().flat_map_iter(|c| &c.paths))
        .map(|file| {
            let name = file
                .strip_prefix(root)?
                .to_str()
                .context("checkpoint paths must be UTF-8")?;
            Ok((name.to_owned(), files::hash_file(file)?))
        })
        .collect()
}

pub(crate) fn run(args: Args, workers: usize, ui: Output) -> Result<()> {
    let t = Instant::now();
    let mut plan = if let Some(grid) = &args.grid {
        ensure!(
            grid.metadata()?.len() <= 4 * 1024 * 1024,
            "grid exceeds 4 MiB"
        );
        Plan::parse(&fs::read(grid)?)?
    } else {
        Plan::preset(args.preset, args.resolution, args.prompt)?
    };
    if args.caption.requested()? {
        plan.check_caption()?;
    }
    let (adapter, merged) = plan.adapter(args.model.merge_lightning)?;
    let original = files::load(&args.input)?;
    metrics::Reference::new(&original)?;
    let (generations, recipes, requested) =
        (plan.generations.len(), plan.recipes.len(), plan.requested);
    let unique = generations * recipes;
    let summary = || {
        json!({"requested": requested, "generations": generations,
        "recipes": recipes, "results": unique})
    };
    let print_grid = || {
        println!(
            "  Grid        {} × {}  ·  {}",
            count(generations, "image"),
            count(recipes, "recipe"),
            count(unique, "unique result")
        );
        println!("  Requested   {}", count(requested, "combination"));
    };
    if args.plan {
        if ui.json {
            println!("{}", summary());
        } else {
            println!("Sweep plan");
            print_grid();
        }
        return Ok(());
    }
    let model = args.model.resolve(&plan.generations)?;
    let progress = ui.progress("Checking model and input")?;
    let input_id = files::image_id(&original);
    let caption = args.caption.resolve(&original, &input_id, &progress)?;
    if let Some(caption) = &caption {
        plan.apply_caption(&caption.text)?;
        progress.stage("Checking model and input");
    }
    let keep = args.grid.is_none() || args.keep_images;
    let out = args.out.unwrap_or_else(|| {
        if args.grid.is_some() {
            return PathBuf::from("out/bench");
        }
        let mut stem = args.input.file_stem().unwrap_or_default().to_owned();
        stem.push("_sweep");
        Path::new("out").join(stem)
    });
    let dir = out.as_path();
    fs::create_dir_all(dir)?;
    let lock = File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(dir.join("writer.lock"))?;
    lock.try_lock()
        .with_context(|| format!("another writer has locked {}", dir.display()))?;
    let adapter_hash = model.adapter.as_deref().map(files::hash_file).transpose()?;
    let base = json!({
        "weights_blake3": fingerprint(&model)?, "precision": model.precision,
        "executable_blake3": files::hash_file(&std::env::current_exe()?)?,
        "cargo_lock_blake3": blake3::hash(include_bytes!("../Cargo.lock")).to_hex().as_str(),
        "arch": std::env::consts::ARCH, "os": std::env::consts::OS,
        "version": env!("CARGO_PKG_VERSION"), "device": "metal",
    });
    let features = dir.join("features").join(files::digest(&base)?);
    let mut db = store::open(dir)?;
    let dataset = |lightning: bool| -> Result<String> {
        let provenance = json!({"base":base, "input_rgb_blake3": input_id,
            "lightning_blake3": adapter_hash.as_ref().filter(|_| lightning), "merged": merged});
        let id = files::digest(&provenance)?;
        db.execute(
            "INSERT OR IGNORE INTO datasets VALUES (?, ?, ?)",
            [
                &id,
                &args.input.display().to_string(),
                &serde_json::to_string(&provenance)?,
            ],
        )?;
        Ok(id)
    };
    // Adding Lightning cases to a prior unadapted grid must not invalidate its baseline.
    let plain = plan
        .generations
        .iter()
        .any(|g| g.lightning == 0.0)
        .then(|| dataset(false))
        .transpose()?;
    let adapted = adapter.then(|| dataset(true)).transpose()?;
    let jobs = store::select(&mut db, &plan, plain.as_deref(), adapted.as_deref())?;
    let setup_ms = elapsed(t);
    let counts = std::thread::scope(|scope| -> Result<_> {
        let (send, receive) = mpsc::sync_channel(1);
        let results = progress.results(unique);
        let writer = scope.spawn(|| store::collect(dir, &plan, &original, keep, receive, results));
        let mut engine = None;
        let produce = (|| -> Result<()> {
            for (i, job) in jobs.iter().enumerate() {
                progress.image(i + 1, jobs.len());
                let (clean, times) = if let Some(clean) = job.cached(&db, dir)? {
                    (clean, None)
                } else {
                    let engine = match &mut engine {
                        Some(engine) => engine,
                        None => {
                            progress.stage("Loading model");
                            engine.insert(Engine::load(&model, merged, Some(features.clone()))?)
                        }
                    };
                    let (clean, times) = engine
                        .generate(&original, &input_id, job.generation, None, &progress)
                        .with_context(|| format!("sampling {}", job.id))?;
                    (clean, Some(times))
                };
                progress.stage("Restoring and scoring");
                send.send(Completed { job, clean, times })
                    .map_err(|_| anyhow!("result writer stopped"))?;
            }
            Ok(())
        })();
        drop(send);
        let counts = writer
            .join()
            .map_err(|_| anyhow!("result writer panicked"))??;
        produce?;
        Ok(counts)
    })?;
    progress.stage("Writing ranking");
    let closest = store::export(&db, dir, &jobs, &plan, keep)?;
    let total_ms = elapsed(t);
    drop(progress);
    let ranking = dir.join("ranking.jsonl");
    if ui.json {
        let mut result = json!({"grid":summary(), "run":counts, "workers": workers,
            "setup_ms":setup_ms, "total_ms":total_ms, "ranking":ranking, "closest":closest});
        if let Some(caption) = &caption {
            result["caption"] = serde_json::to_value(caption)?;
        }
        println!("{result}");
    } else {
        println!("Sweep complete");
        print_grid();
        if let Some(caption) = &caption {
            caption.report();
        }
        println!(
            "  Images      {} generated  ·  {} cached  ·  {}",
            counts.generated,
            counts.reused,
            count(counts.evaluations, "model evaluation")
        );
        println!(
            "  Results     {} scored  ·  {} resumed",
            counts.scored, counts.resumed
        );
        println!(
            "  Time        {} total  ·  {} setup  ·  {}",
            duration(total_ms),
            duration(setup_ms),
            count(workers, "CPU worker")
        );
        println!("  Ranking     {}", ranking.display());
        if let Some(path) = closest {
            println!("  Closest     {} (by SSIM)", path.display());
        }
    }
    Ok(())
}
