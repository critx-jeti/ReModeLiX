use std::fmt;

use crate::{
    engine::Timings,
    params::{Generation, Recipe},
    restore::Mode,
    schedule::Scheduler,
};

pub(crate) fn count(n: usize, unit: &str) -> String {
    let suffix = if n == 1 { "" } else { "s" };
    format!("{} {unit}{suffix}", indicatif::HumanCount(n as u64))
}

pub(crate) fn duration(ms: f64) -> String {
    if ms == 0.0 {
        return "0 ms".into();
    }
    if ms < 1.0 {
        return "<1 ms".into();
    }
    if ms < 1000.0 {
        return format!("{ms:.0} ms");
    }
    if ms < 60_000.0 {
        return format!("{:.2} s", ms / 1000.0);
    }
    let secs = (ms / 1000.0).round() as u64;
    if secs < 3600 {
        format!("{}m {:02}s", secs / 60, secs % 60)
    } else {
        format!("{}h {:02}m {:02}s", secs / 3600, secs / 60 % 60, secs % 60)
    }
}

impl fmt::Display for Recipe {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Some(filter) = self.filter else {
            return f.write_str("Off");
        };
        write!(f, "{:?}  ·  sigma {}", filter.mode, filter.sigma)?;
        if filter.mode == Mode::Butterworth {
            write!(f, "  ·  order {}", filter.order)?;
        }
        if self.unsharp > 0.0 {
            write!(f, "  ·  unsharp {}", self.unsharp)?;
        }
        Ok(())
    }
}

pub(crate) fn sampling(g: &Generation, merged: bool, times: &Timings) {
    let name = match g.scheduler {
        Scheduler::Linear => "Linear",
        Scheduler::FlowMatchEulerDiscrete => "Flow Match Euler",
        Scheduler::Seedvr2Euler => "SeedVR2 Euler",
        Scheduler::Lightning => "Lightning",
        Scheduler::Turbo => "Turbo",
        Scheduler::Custom => "Custom",
    };
    print!(
        "  Sampler     {name}  ·  {0} × {0}  ·  seed {1}",
        g.resolution, g.seed
    );
    if g.negative.is_some() {
        print!("  ·  CFG {}", g.guidance);
    }
    println!();
    if g.lightning != 0.0 {
        let mode = if merged { "merged" } else { "runtime" };
        println!("  LoRA        Lightning {} ({mode})", g.lightning);
    } else if g.scheduler == Scheduler::Lightning {
        println!("  LoRA        Off");
    }
    if g.steps == g.start {
        println!("  Steps       VAE round trip only (no denoising)");
    } else {
        println!(
            "  Steps       {} of {} active  ·  {} reused  ·  {}",
            g.steps - g.start,
            g.steps,
            times.reused_steps,
            count(times.evaluations, "model evaluation")
        );
    }
}

pub(crate) fn timings(times: &Timings, output_ms: f64, total_ms: f64) {
    println!(
        "  Total       {}  ·  {:.2} GiB peak MLX",
        duration(total_ms),
        times.peak_mlx_bytes as f64 / 1_073_741_824.0
    );
    println!(
        "  Stages      Load {}  ·  Encode {}  ·  Prompt {}",
        duration(times.init_ms),
        duration(times.encode_ms),
        duration(times.text_ms)
    );
    println!(
        "              Denoise {}  ·  Decode {}  ·  Output {}",
        duration(times.denoise_ms),
        duration(times.decode_ms),
        duration(output_ms)
    );
}
