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
use manifest::{Asset, Q4, assets};

#[derive(clap::Args)]
#[command(
    after_help = "Qwen Research License: noncommercial research and evaluation only.\nUse --plan to inspect the license URL, location and download size offline."
)]
pub(crate) struct Args {
    /// Checkpoint directory, also used by restore and sweep.
    #[arg(long, value_name = "DIR")]
    model: Option<PathBuf>,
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
        let custom = !model_root(None)
            .as_ref()
            .is_ok_and(|dir| dir == &self.model);
        let location = if custom { " --model DIR" } else { "" };
        let adapter = if self.lightning { " + Lightning" } else { "" };
        println!("Qwen-Image-2.1  ·  MFLUX Q4{adapter}");
        println!("  Directory   {}", self.model.display());
        println!("  Verified    {} files by SHA-256", self.verified);
        if self.ready() {
            if downloaded > 0 {
                println!("  Downloaded  {}", HumanBytes(downloaded));
            }
            println!("  Ready       Model files verified");
            println!("  Try         ReModeLiX sweep photo.jpg --preset quick{location}");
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
            let flag = if self.lightning { " --lightning" } else { "" };
            println!("  Install     ReModeLiX setup{flag}{location}");
        }
        println!("  License     Qwen Research License: noncommercial research and evaluation only");
        println!("              {}", self.license);
    }
}

fn inspect(root: PathBuf, lightning: bool, ui: Output) -> Result<Inventory> {
    let mut state = Inventory {
        model: root,
        lightning,
        license: format!("{Q4}/LICENSE"),
        total_bytes: 0,
        remaining_bytes: 0,
        verified: 0,
        missing: Vec::new(),
        conflicts: Vec::new(),
    };
    // These can override the pinned shards or select a different scheduler.
    for path in [
        "model_index.json",
        "transformer/model.safetensors",
        "text_encoder/model.safetensors",
        "vae/model.safetensors",
    ] {
        if state.model.join(path).try_exists()? {
            state.conflicts.push(path.into());
        }
    }
    for asset in assets(lightning) {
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
    let mut state = inspect(model_root(args.model.as_deref())?, args.lightning, ui)?;
    if args.plan || args.check || state.ready() || !state.conflicts.is_empty() {
        state.show(ui.json, 0);
        ensure!(
            state.conflicts.is_empty(),
            "files conflict with the pinned Q4 release; move them aside or choose an empty --model DIR. Nothing was replaced."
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
    let pending = assets(args.lightning)
        .filter(|asset| state.missing.contains(&asset.path))
        .collect::<Vec<_>>();
    let downloaded = download(&state.model, &pending, state.remaining_bytes, ui)?;
    state.verified += pending.len();
    state.missing.clear();
    state.remaining_bytes = 0;
    state.show(ui.json, downloaded);
    Ok(())
}
