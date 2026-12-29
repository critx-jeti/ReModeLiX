//! Explicit provisioning only. Inference never calls the download client.
mod manifest;
mod transfer;

use std::{
    fs::{self, File},
    io::{self, IsTerminal, Write},
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use indicatif::HumanBytes;
use serde::Serialize;

use crate::{params::model_root, progress::Output};
pub(crate) use manifest::CAPTION_SOURCE;
use manifest::{Asset, CAPTION, Q4, assets};

pub(crate) fn caption_root(dir: Option<&Path>) -> Result<PathBuf> {
    match dir {
        Some(dir) => Ok(dir.to_owned()),
        None => Ok(std::env::home_dir()
            .context("cannot locate home directory; specify a caption model directory")?
            .join(".cache/huggingface/Qwen3-VL-2B-Instruct-4bit")),
    }
}

// Caption caches can be used without installing the model. On a miss, verify
// the exact weights and tokenizer before assigning their identity to new text.
pub(crate) fn verify_caption(root: &Path) -> Result<()> {
    for asset in CAPTION {
        let path = root.join(asset.path);
        ensure!(
            path.is_file(),
            "missing {}. Run `ReModeLiX setup --caption` or pass --caption-model DIR.",
            path.display()
        );
        ensure!(
            transfer::matches(&path, asset, &indicatif::ProgressBar::hidden())?,
            "unexpected caption model file: {}. Check with `ReModeLiX setup --caption --check --model DIR`.",
            path.display()
        );
    }
    Ok(())
}

#[derive(clap::Args)]
#[command(
    after_help = "The restoration model uses the Qwen Research License (noncommercial research and evaluation only).\nThe separate caption model uses Apache-2.0. Use --plan to preview the selected download offline."
)]
pub(crate) struct Args {
    /// Destination for the selected model. Captioning uses its own directory.
    #[arg(long, value_name = "DIR")]
    model: Option<PathBuf>,
    /// Install only the optional Qwen3-VL captioner (1.67 GiB), not the restoration model.
    #[arg(long, conflicts_with = "lightning")]
    caption: bool,
    /// Include the optional LightX2V four-step adapter (64 MiB).
    #[arg(long)]
    lightning: bool,
    /// Preview required downloads without writing files or contacting Hugging Face.
    #[arg(long, conflicts_with = "check")]
    plan: bool,
    /// Verify the selected files offline. Exit unsuccessfully if any are missing or invalid.
    #[arg(long)]
    check: bool,
    /// Confirm the download without prompting. Required for unattended downloads.
    #[arg(short, long, conflicts_with_all = ["plan", "check"])]
    yes: bool,
}

#[derive(Serialize)]
struct Inventory {
    model: PathBuf,
    lightning: bool,
    caption: bool,
    license: String,
    total_bytes: u64,
    remaining_bytes: u64,
    verified: usize,
    missing: Vec<&'static str>,
    conflicts: Vec<String>,
}

impl Inventory {
    fn ready(&self) -> bool {
        self.missing.is_empty() && self.conflicts.is_empty()
    }

    fn show(&self, json: bool, downloaded: u64) {
        if json {
            println!(
                "{}",
                serde_json::json!({"ready":self.ready(), "downloaded_bytes":downloaded,
                    "inventory":self})
            );
            return;
        }
        let default = if self.caption {
            caption_root(None)
        } else {
            model_root(None)
        };
        let custom = !default.as_ref().is_ok_and(|dir| dir == &self.model);
        let location = if custom { " --model DIR" } else { "" };
        if self.caption {
            println!("Qwen3-VL-2B-Instruct  ·  MLX 4-bit");
        } else {
            let adapter = if self.lightning { " + Lightning" } else { "" };
            println!("Qwen-Image-2.1  ·  MFLUX Q4{adapter}");
        }
        println!("  Directory   {}", self.model.display());
        println!("  Verified    {} files by SHA-256", self.verified);
        if self.ready() {
            if downloaded > 0 {
                println!("  Downloaded  {}", HumanBytes(downloaded));
            }
            println!("  Ready       Model files verified");
            if self.caption {
                let flag = if custom { " --caption-model DIR" } else { "" };
                println!("  Try         ReModeLiX caption photo.jpg{flag}");
            } else {
                println!("  Try         ReModeLiX sweep photo.jpg --preset quick{location}");
            }
            return;
        }
        println!(
            "  Download    {} remaining of {}",
            HumanBytes(self.remaining_bytes),
            HumanBytes(self.total_bytes)
        );
        for path in &self.missing {
            println!("  Missing     {path}");
        }
        for path in &self.conflicts {
            println!("  Conflict    {path}");
        }
        if self.conflicts.is_empty() {
            let flag = if self.caption {
                " --caption"
            } else if self.lightning {
                " --lightning"
            } else {
                ""
            };
            println!("  Install     ReModeLiX setup{flag}{location}");
        }
        if self.caption {
            println!("  License     Apache-2.0");
        } else {
            println!(
                "  License     Qwen Research License: noncommercial research and evaluation only"
            );
        }
        println!("              {}", self.license);
    }
}

fn inspect(args: &Args, ui: Output) -> Result<Inventory> {
    let (model, license) = if args.caption {
        (
            caption_root(args.model.as_deref())?,
            "https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct".to_owned(),
        )
    } else {
        (model_root(args.model.as_deref())?, format!("{Q4}/LICENSE"))
    };
    let mut state = Inventory {
        model,
        lightning: args.lightning,
        caption: args.caption,
        license,
        total_bytes: 0,
        remaining_bytes: 0,
        verified: 0,
        missing: Vec::new(),
        conflicts: Vec::new(),
    };
    // These can override the pinned shards or select a different scheduler.
    let incompatible: &[&str] = if args.caption {
        &["text_encoder", "transformer", "vae"]
    } else {
        &[
            "model_index.json",
            "model.safetensors",
            "transformer/model.safetensors",
            "text_encoder/model.safetensors",
            "vae/model.safetensors",
        ]
    };
    for &path in incompatible {
        if state.model.join(path).try_exists()? {
            state.conflicts.push(path.into());
        }
    }
    for asset in assets(args.lightning, args.caption) {
        state.total_bytes += asset.size;
        let path = state.model.join(asset.path);
        if path.try_exists()? {
            let bar = ui.transfer(asset.size)?;
            bar.set_message(format!("Verifying {}", asset.path));
            if transfer::matches(&path, asset, &bar)
                .with_context(|| format!("checking {}", path.display()))?
            {
                state.verified += 1;
            } else {
                state.conflicts.push(asset.path.into());
            }
        } else {
            state.remaining_bytes += asset.size - transfer::offset(&path, asset.size)?;
            state.missing.push(asset.path);
        }
    }
    Ok(state)
}

fn confirm() -> Result<()> {
    ensure!(
        io::stdin().is_terminal() && io::stderr().is_terminal(),
        "unattended setup requires --yes; preview the download with --plan"
    );
    eprint!("Download from Hugging Face? [y/N] ");
    io::stderr().flush()?;
    let mut answer = String::new();
    io::stdin().read_line(&mut answer)?;
    ensure!(
        matches!(answer.trim().to_ascii_lowercase().as_str(), "y" | "yes"),
        "download canceled"
    );
    Ok(())
}

fn download(root: &Path, pending: &[&Asset], bytes: u64, ui: Output) -> Result<u64> {
    fs::create_dir_all(root).with_context(|| format!("creating {}", root.display()))?;
    let lock = File::options()
        .create(true)
        .write(true)
        .truncate(false)
        .open(root.join(".remodelix-setup.lock"))?;
    lock.try_lock()
        .context("another setup is using this directory")?;
    let disk = rustix::fs::statvfs(root)?;
    let free = disk.f_bavail.saturating_mul(disk.f_frsize);
    ensure!(
        free >= bytes,
        "not enough disk space: {} free, {} needed",
        HumanBytes(free),
        HumanBytes(bytes)
    );
    let client = transfer::client();
    let mut downloaded = 0;
    for asset in pending {
        let path = root.join(asset.path);
        ensure!(
            !path.try_exists()?,
            "{} appeared during setup; rerun to verify it",
            path.display()
        );
        let bar = ui.transfer(asset.size)?;
        downloaded += transfer::install(&client, asset, &path, &bar)
            .with_context(|| format!("installing {}; rerun setup to resume", asset.path))?;
    }
    Ok(downloaded)
}

pub(crate) fn run(args: Args, ui: Output) -> Result<()> {
    let mut state = inspect(&args, ui)?;
    if args.plan || args.check || state.ready() || !state.conflicts.is_empty() {
        state.show(ui.json, 0);
        ensure!(
            state.conflicts.is_empty(),
            "files conflict with the selected release; move them aside or choose an empty --model DIR. Nothing was replaced."
        );
        ensure!(
            !args.check || state.ready(),
            "missing files; rerun setup without --check to install them"
        );
        return Ok(());
    }
    if !ui.json {
        state.show(false, 0);
    }
    if state.remaining_bytes > 0 {
        let offline = std::env::var("HF_HUB_OFFLINE")
            .is_ok_and(|s| matches!(s.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"));
        ensure!(
            !offline,
            "HF_HUB_OFFLINE is set; unset it to download missing files"
        );
        if !args.yes {
            ensure!(
                !ui.json,
                "use setup --plan --json to preview or supply --yes to download"
            );
            confirm()?;
        }
    }
    let pending = assets(args.lightning, args.caption)
        .filter(|asset| state.missing.contains(&asset.path))
        .collect::<Vec<_>>();
    let downloaded = download(&state.model, &pending, state.remaining_bytes, ui)?;
    state.verified += pending.len();
    state.missing.clear();
    state.remaining_bytes = 0;
    state.show(ui.json, downloaded);
    Ok(())
}
