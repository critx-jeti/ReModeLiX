//! Live status goes to stderr. Indicatif coordinates the sampling and scoring
//! rows, including when the scoring thread outlives the final GPU submission.
use std::{
    io::IsTerminal,
    time::{Duration, Instant},
};

use anyhow::Result;
use indicatif::{MultiProgress, ProgressBar, ProgressFinish, ProgressStyle};

#[derive(clap::Args, Clone, Copy)]
pub(crate) struct Output {
    /// Print one machine-readable JSON result instead of a summary and live progress.
    #[arg(long, global = true)]
    pub json: bool,
    /// Hide live progress while keeping the final summary.
    #[arg(long, global = true)]
    no_progress: bool,
}

#[derive(Default)]
pub(crate) struct Progress(Option<Live>);

struct Live {
    bars: MultiProgress,
    activity: ProgressBar,
    style: ProgressStyle,
}

impl Output {
    fn live(self) -> bool {
        !self.json && !self.no_progress && std::io::stderr().is_terminal()
    }

    pub(crate) fn transfer(self, size: u64) -> Result<ProgressBar> {
        if !self.live() {
            return Ok(ProgressBar::hidden());
        }
        Ok(ProgressBar::new(size)
            .with_style(ProgressStyle::with_template(
                "{msg}\n{bytes}/{total_bytes}  {wide_bar:.cyan/dim}  {bytes_per_sec}  ETA {eta}",
            )?)
            .with_finish(ProgressFinish::AndClear))
    }

    pub(crate) fn progress(self, message: &'static str) -> Result<Progress> {
        if !self.live() {
            return Ok(Progress::default());
        }
        let bars = MultiProgress::new();
        if bars.is_hidden() {
            return Ok(Progress::default());
        }
        let activity = bars.add(
            ProgressBar::new_spinner()
                .with_style(ProgressStyle::with_template(
                    "{elapsed_precise}  {prefix:.bold}{wide_msg}",
                )?)
                .with_finish(ProgressFinish::AndClear),
        );
        activity.set_message(message);
        activity.enable_steady_tick(Duration::from_millis(250));
        let style = ProgressStyle::with_template(
            "{prefix:<8.bold}  {pos}/{len}  {percent:>3}%  {wide_bar:.cyan/dim}  ETA {msg:>8}",
        )?
        .progress_chars("━━─");
        Ok(Progress(Some(Live {
            bars,
            activity,
            style,
        })))
    }
}

impl Progress {
    pub(crate) fn stage(&self, message: &'static str) {
        if let Some(live) = &self.0 {
            live.activity.set_message(message);
        }
    }

    pub(crate) fn image(&self, number: usize, total: usize) {
        if let Some(live) = &self.0 {
            live.activity
                .clone()
                .with_prefix(format!("Image {number}/{total}  "))
                .set_message("Checking clean image cache");
        }
    }

    pub(crate) fn steps(&self, skip: &[bool]) -> Counter {
        self.stage("Denoising");
        self.counter("Steps", skip.len(), || skip.iter().filter(|&&s| !s).count())
    }

    pub(crate) fn results(&self, total: usize) -> Counter {
        self.counter("Results", total, || total)
    }

    fn counter(&self, label: &'static str, total: usize, work: impl FnOnce() -> usize) -> Counter {
        Counter(self.0.as_ref().map(|live| {
            let bar = live.bars.add(
                ProgressBar::new(total as u64)
                    .with_style(live.style.clone())
                    .with_prefix(label)
                    .with_finish(ProgressFinish::AndClear),
            );
            bar.set_message("--:--");
            let now = Instant::now();
            Meter {
                bar,
                start: now,
                last_draw: now,
                pace: Pace::new(total, work()),
            }
        }))
    }
}

#[derive(Default)]
pub(crate) struct Counter(Option<Meter>);

struct Meter {
    bar: ProgressBar,
    start: Instant,
    last_draw: Instant,
    pace: Pace,
}

struct Pace {
    total: usize,
    work: usize,
    done: usize,
    measured: usize,
    per_image: usize,
    waiting: Duration,
}

impl Pace {
    fn new(total: usize, work: usize) -> Self {
        Self {
            total,
            work,
            done: 0,
            measured: 0,
            per_image: total,
            waiting: Duration::ZERO,
        }
    }

    fn eta(&self, elapsed: Duration) -> String {
        if self.done == self.total {
            return "00:00".into();
        }
        if self.measured == 0 {
            return "--:--".into();
        }
        // Only the time the writer actually waited for the GPU is additional
        // to scoring. Charge it once per image, not once per filter variant.
        let images = self.done.div_ceil(self.per_image);
        let pending = self.total / self.per_image - images;
        let wait = self.waiting.as_secs_f64() * pending as f64 / images as f64;
        let remaining = (self.work - self.measured).min(self.total - self.done);
        let work = (elapsed - self.waiting).as_secs_f64() * remaining as f64 / self.measured as f64;
        clock((wait + work).ceil() as u64)
    }
}

impl Counter {
    pub(crate) fn begin_image(&mut self, recipes: usize, waited: Duration) {
        if let Some(m) = &mut self.0 {
            m.pace.per_image = recipes;
            m.pace.waiting += waited;
        }
    }
    /// Count reused predictions as completed steps, but don't treat a cache
    /// hit as a timing sample for the next transformer pass or newly scored row.
    pub(crate) fn advance(&mut self, reused: bool) {
        let Some(m) = &mut self.0 else { return };
        let p = &mut m.pace;
        p.done += 1;
        p.measured += usize::from(!reused);
        let now = Instant::now();
        if p.done != 1
            && !p.done.is_multiple_of(p.per_image)
            && now - m.last_draw < Duration::from_millis(100)
        {
            return;
        }
        m.last_draw = now;
        // Set the position without drawing a frame with the previous ETA.
        m.bar
            .clone()
            .with_position(p.done as u64)
            .set_message(p.eta(now - m.start));
    }
}

fn clock(seconds: u64) -> String {
    if seconds >= 3600 {
        format!(
            "{}:{:02}:{:02}",
            seconds / 3600,
            seconds / 60 % 60,
            seconds % 60
        )
    } else {
        format!("{:02}:{:02}", seconds / 60, seconds % 60)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimates_only_after_a_measured_pass_and_rounds_up() {
        let mut steps = Pace::new(12, 7);
        assert_eq!(steps.eta(Duration::ZERO), "--:--");
        steps.done = 4;
        steps.measured = 2;
        assert_eq!(steps.eta(Duration::from_millis(1250)), "00:04");
        assert_eq!(clock(3720), "1:02:00");
    }

    #[test]
    fn sweep_wait_is_amortized_over_the_image_and_cached_rows_do_not_set_the_rate() {
        let mut sweep = Pace::new(200, 200);
        sweep.per_image = 100;
        sweep.waiting = Duration::from_secs(30);
        sweep.done = 1;
        sweep.measured = 1;
        // Another 30s image and 199 scores at 100ms, not 199 more images.
        assert_eq!(sweep.eta(Duration::from_millis(30100)), "00:50");
        sweep.done = 100;
        assert_eq!(sweep.eta(Duration::from_millis(30100)), "00:40");
        sweep.done = 200;
        assert_eq!(sweep.eta(Duration::from_secs(61)), "00:00");
    }
}
