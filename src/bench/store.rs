use std::{
    collections::HashMap,
    fmt::Write as _,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use image::RgbImage;
use rusqlite::{Connection, OptionalExtension, params};
use serde::Serialize;

use super::plan::Plan;
use crate::{
    engine::{Timings, elapsed},
    files,
    metrics::Reference,
    params::{Generation, Recipe},
    progress::Counter,
    restore::{Mode, Restoration},
};

pub(super) fn open(dir: &Path) -> Result<Connection> {
    let db = Connection::open(dir.join("results.sqlite3"))?;
    db.execute_batch(
        "
        PRAGMA journal_mode=WAL;
        PRAGMA foreign_keys=ON;
        CREATE TABLE IF NOT EXISTS datasets (
            id TEXT PRIMARY KEY, source TEXT NOT NULL, provenance TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS generations (
            id TEXT PRIMARY KEY, dataset TEXT NOT NULL REFERENCES datasets(id),
            config TEXT NOT NULL, timings TEXT NOT NULL, pixels TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS results (
            generation TEXT NOT NULL REFERENCES generations(id), recipe TEXT NOT NULL,
            settings TEXT NOT NULL, metrics TEXT NOT NULL, filter_ms REAL NOT NULL,
            unsharp_ms REAL NOT NULL, metrics_ms REAL NOT NULL, pixels TEXT,
            PRIMARY KEY(generation, recipe)
        ) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS generation_numbers (
            number INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE
        );
        CREATE TEMP TABLE IF NOT EXISTS selected (id TEXT PRIMARY KEY, position INTEGER NOT NULL);
        CREATE TEMP TABLE IF NOT EXISTS filters (recipe TEXT PRIMARY KEY, position INTEGER NOT NULL);",
    )?;
    Ok(db)
}

/// Reserve stable numbers before publishing PNGs. Positions, unlike numbers,
/// belong to this invocation and only select rows for the current ranking.
pub(super) fn select<'a>(
    db: &mut Connection,
    plan: &'a Plan,
    plain: Option<&'a str>,
    adapted: Option<&'a str>,
) -> Result<Vec<Job<'a>>> {
    let mut jobs = Vec::with_capacity(plan.generations.len());
    let tx = db.transaction()?;
    {
        let mut reserve = tx.prepare("INSERT OR IGNORE INTO generation_numbers(id) VALUES (?)")?;
        let mut lookup = tx.prepare("SELECT number FROM generation_numbers WHERE id=?")?;
        let mut select = tx.prepare("INSERT INTO selected VALUES (?, ?)")?;
        for (position, generation) in plan.generations.iter().enumerate() {
            let dataset = if generation.lightning == 0.0 {
                plain
            } else {
                adapted
            }
            .context("missing benchmark dataset")?;
            let id = files::digest(&(dataset, generation))?;
            reserve.execute([&id])?;
            let number: i64 = lookup.query_row([&id], |r| r.get(0))?;
            select.execute(params![id, position as i64])?;
            let scheduler = generation.scheduler.to_possible_value().unwrap();
            let mut stem = format!(
                "{number:04}_{}_{}px_{}of{}_seed{}",
                scheduler.get_name(),
                generation.resolution,
                generation.steps - generation.start,
                generation.steps,
                generation.seed
            );
            if generation.lightning != 0.0 {
                write!(stem, "_lora{}", generation.lightning)?;
            }
            if generation.guidance != 1.0 {
                write!(stem, "_cfg{}", generation.guidance)?;
            }
            jobs.push(Job {
                id,
                dataset,
                generation,
                stem,
            });
        }
        let mut filter = tx.prepare("INSERT INTO filters VALUES (?, ?)")?;
        for (position, (recipe, _)) in plan.recipes.iter().enumerate() {
            filter.execute(params![recipe, position as i64])?;
        }
    }
    tx.commit()?;
    Ok(jobs)
}

pub(super) struct Job<'a> {
    pub id: String,
    dataset: &'a str,
    pub generation: &'a Generation,
    stem: String,
}

impl Job<'_> {
    fn clean_path(&self) -> String {
        format!("clean/{}.png", self.stem)
    }

    fn image_path(&self, recipe: Recipe) -> String {
        let Some(filter) = recipe.filter else {
            return self.clean_path();
        };
        let mode = filter.mode.to_possible_value().unwrap();
        // Debug's shortest round-tripping float notation keeps even tiny
        // custom sigma and sharpening values distinct and filename-sized.
        let mut path = format!(
            "images/{}_{}_sigma{:?}",
            self.stem,
            mode.get_name(),
            filter.sigma
        );
        if filter.mode == Mode::Butterworth {
            write!(path, "_order{}", filter.order).unwrap();
        }
        if recipe.unsharp.to_bits() != 0 {
            write!(path, "_unsharp{:?}", recipe.unsharp).unwrap();
        }
        path.push_str(".png");
        path
    }
    pub fn cached(&self, db: &Connection, dir: &Path) -> Result<Option<RgbImage>> {
        let expected: Option<String> = db
            .query_row(
                "SELECT pixels FROM generations WHERE id = ?",
                [&self.id],
                |r| r.get(0),
            )
            .optional()?;
        let path = dir.join(self.clean_path());
        if let Some(expected) = expected
            && path.is_file()
        {
            let clean = files::load(&path)?;
            ensure!(
                files::image_id(&clean) == expected,
                "clean cache mismatch; remove {} to recompute",
                path.display()
            );
            return Ok(Some(clean));
        }
        Ok(None)
    }
}

pub(super) struct Completed<'a> {
    pub job: &'a Job<'a>,
    pub clean: RgbImage,
    pub times: Option<Timings>,
}

#[derive(Default, Serialize)]
pub(super) struct Counts {
    pub generated: usize,
    pub reused: usize,
    pub scored: usize,
    pub resumed: usize,
    pub evaluations: usize,
}

struct Scored<'a> {
    id: &'a str,
    recipe: Recipe,
    metrics: crate::metrics::Metrics,
    filter_ms: f64,
    unsharp_ms: f64,
    metrics_ms: f64,
    pixels: Option<String>,
}

fn flush(db: &mut Connection, generation: &str, batch: &mut Vec<Scored<'_>>) -> Result<()> {
    if batch.is_empty() {
        return Ok(());
    }
    let tx = db.transaction()?;
    {
        let mut statement = tx.prepare_cached("INSERT INTO results VALUES (?1,?2,?3,?4,?5,?6,?7,?8)
            ON CONFLICT(generation,recipe) DO UPDATE SET pixels=excluded.pixels, metrics=excluded.metrics,
            filter_ms=excluded.filter_ms, unsharp_ms=excluded.unsharp_ms, metrics_ms=excluded.metrics_ms")?;
        for row in batch.drain(..) {
            statement.execute(params![
                generation,
                row.id,
                serde_json::to_string(&row.recipe)?,
                serde_json::to_string(&row.metrics)?,
                row.filter_ms,
                row.unsharp_ms,
                row.metrics_ms,
                row.pixels
            ])?;
        }
    }
    tx.commit()?;
    Ok(())
}

/// Single writer. One clean image, one spectrum/edge mask and one filtered
/// image at a time; the CPU kernels parallelize over rows using the Rayon pool.
pub(super) fn collect<'a>(
    dir: &Path,
    plan: &Plan,
    original: &RgbImage,
    keep: bool,
    completed: impl IntoIterator<Item = Completed<'a>>,
    mut results: Counter,
) -> Result<Counts> {
    let mut db = open(dir)?;
    let reference = Reference::new(original)?;
    let mut counts = Counts::default();
    let mut waiting = std::time::Instant::now();
    for Completed { job, clean, times } in completed {
        results.begin_image(plan.recipes.len(), waiting.elapsed());
        let id = &job.id;
        if let Some(times) = times {
            let pixels = files::image_id(&clean);
            let previous: Option<String> = db
                .query_row("SELECT pixels FROM generations WHERE id=?", [id], |r| {
                    r.get(0)
                })
                .optional()?;
            ensure!(
                previous.is_none_or(|old| old == pixels),
                "recomputed clean image differs from stored generation {id}; choose a separate --out directory"
            );
            files::save(&clean, &dir.join(job.clean_path()))?;
            db.execute(
                "INSERT OR IGNORE INTO generations VALUES (?1,?2,?3,?4,?5)",
                params![
                    id,
                    job.dataset,
                    serde_json::to_string(job.generation)?,
                    serde_json::to_string(&times)?,
                    pixels
                ],
            )?;
            counts.evaluations += times.evaluations;
            counts.generated += 1;
        } else {
            counts.reused += 1;
        }
        let existing = db
            .prepare_cached("SELECT recipe,pixels FROM results WHERE generation=?")?
            .query_map([id], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, Option<String>>(1)?))
            })?
            .collect::<rusqlite::Result<HashMap<_, _>>>()?;
        let mut batch = Vec::with_capacity(32);
        let mut pair = None;
        for group in plan.recipes.chunk_by(|a, b| a.1.filter == b.1.filter) {
            let mut filtered = None;
            for (key, recipe) in group {
                let output =
                    (keep && recipe.filter.is_some()).then(|| dir.join(job.image_path(*recipe)));
                if let Some(saved) = existing.get(key) {
                    let Some(path) = &output else {
                        counts.resumed += 1;
                        results.advance(true);
                        continue;
                    };
                    if let Some(expected) = saved
                        && path.is_file()
                    {
                        ensure!(
                            files::hash_file(path)? == *expected,
                            "restored image checksum mismatch: {}",
                            path.display()
                        );
                        counts.resumed += 1;
                        results.advance(true);
                        continue;
                    }
                }
                let t = std::time::Instant::now();
                if let Some(filter) = recipe.filter
                    && filtered.is_none()
                {
                    let pair = match &mut pair {
                        Some(pair) => pair,
                        None => pair.insert(Restoration::new(original, &clean)?),
                    };
                    filtered = Some(pair.filter(filter.mode, filter.sigma, filter.order)?);
                }
                let filter_ms = elapsed(t);
                let t = std::time::Instant::now();
                let restored = filtered
                    .as_mut()
                    .map(|f| f.image(recipe.unsharp))
                    .transpose()?;
                let unsharp_ms = elapsed(t);
                let t = std::time::Instant::now();
                let metrics = reference.compare(restored.as_ref().unwrap_or(&clean))?;
                let metrics_ms = elapsed(t);
                let pixels = if let Some((image, path)) = restored.as_ref().zip(output.as_ref()) {
                    files::save(image, path)?;
                    Some(files::hash_file(path)?)
                } else {
                    None
                };
                batch.push(Scored {
                    id: key,
                    recipe: *recipe,
                    metrics,
                    filter_ms,
                    unsharp_ms,
                    metrics_ms,
                    pixels,
                });
                counts.scored += 1;
                results.advance(false);
                if batch.len() == 32 {
                    flush(&mut db, id, &mut batch)?;
                }
            }
        }
        flush(&mut db, id, &mut batch)?;
        waiting = std::time::Instant::now();
    }
    Ok(counts)
}

pub(super) fn export(
    db: &Connection,
    dir: &Path,
    jobs: &[Job<'_>],
    plan: &Plan,
    keep: bool,
) -> Result<Option<PathBuf>> {
    let expected = jobs.len() * plan.recipes.len();
    let mut closest = None;
    // Sort positions and scores, then stream the potentially large result set.
    let mut ranking = db.prepare(
        "
        SELECT s.position,f.position FROM selected AS s
        JOIN results AS r ON s.id=r.generation JOIN filters AS f ON f.recipe=r.recipe
        ORDER BY json_extract(r.metrics,'$.ssim') DESC, r.generation,r.recipe",
    )?;
    let mut detail = db.prepare("
        SELECT json_object('generation',g.id,'dataset',g.dataset,'recipe',r.recipe,
            'clean',?3,'image',?4,
            'sampling',json(g.config),'timings',json(g.timings),'restoration',json(r.settings),
            'metrics',json(r.metrics),'filter_ms',r.filter_ms,'unsharp_ms',r.unsharp_ms,'metrics_ms',r.metrics_ms)
        FROM results AS r JOIN generations AS g ON g.id=r.generation
        WHERE r.generation=?1 AND r.recipe=?2")?;
    files::atomic(&dir.join("ranking.jsonl"), |file| {
        let mut writer = BufWriter::new(file);
        let mut count = 0;
        let mut rows = ranking.query([])?;
        while let Some(row) = rows.next()? {
            let job = &jobs[row.get::<_, u32>(0)? as usize];
            let (key, recipe) = &plan.recipes[row.get::<_, u32>(1)? as usize];
            let image = (keep || recipe.filter.is_none()).then(|| job.image_path(*recipe));
            if count == 0 {
                closest = image.as_ref().map(|path| dir.join(path));
            }
            let mut rows = detail.query(params![job.id, key, job.clean_path(), image])?;
            let result = rows.next()?.context("missing ranked result")?;
            writeln!(writer, "{}", result.get_ref(0)?.as_str()?)?;
            count += 1;
        }
        ensure!(
            count == expected,
            "expected {expected} benchmark rows, got {count}"
        );
        writer.flush().context("saving ranking")?;
        Ok(())
    })?;
    Ok(closest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_names_survive_reordering_and_distinguish_hidden_settings() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let dir = temp.path();
        let initial = Plan::parse(
            br#"{
                "sampling":{"prompt":["private/scene"],"denoise":[0.84375]},
                "restoration":{"restore_sigma":[2.4,2.4000001]}
            }"#,
        )?;
        let jobs = select(&mut open(dir)?, &initial, Some("first"), None)?;
        let name = jobs[0].image_path(initial.recipes[0].1);
        assert!(name.starts_with("images/0001_linear_1280px_5of32_seed42_"));
        assert!(name.ends_with("butterworth_sigma2.4_order12.png"));
        assert!(!name.contains("private"));
        assert_ne!(name, jobs[0].image_path(initial.recipes[1].1));

        // Reopen after reserving a number, before the first image was written.
        let expanded = Plan::parse(
            br#"{"sampling":{"prompt":["landscape","private/scene"],"denoise":[0.84375]}}"#,
        )?;
        let jobs = select(&mut open(dir)?, &expanded, Some("first"), None)?;
        assert_eq!(name, jobs[1].image_path(expanded.recipes[0].1));
        assert_ne!(jobs[0].clean_path(), jobs[1].clean_path());
        let other = select(&mut open(dir)?, &initial, Some("second"), None)?;
        assert_ne!(other[0].clean_path(), jobs[0].clean_path());
        assert_ne!(other[0].clean_path(), jobs[1].clean_path());
        Ok(())
    }

    #[test]
    fn resume_backfills_outputs_and_rejects_modified_clean_pixels() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let dir = temp.path();
        let mut db = open(dir)?;
        db.execute("INSERT INTO datasets VALUES ('d','image.png','{}')", [])?;
        let plan = Plan::parse(
            br#"{"restoration":{"no_restore":[false,true],"restore_mode":["gaussian"]}}"#,
        )?;
        let jobs = select(&mut db, &plan, Some("d"), None)?;
        let job = &jobs[0];
        let original = RgbImage::from_fn(11, 13, |x, y| {
            image::Rgb([if x == y { 255 } else { 40 }; 3])
        });
        let clean = RgbImage::from_pixel(11, 13, image::Rgb([50; 3]));
        let first = collect(
            dir,
            &plan,
            &original,
            false,
            [Completed {
                job,
                clean: clean.clone(),
                times: Some(Timings::default()),
            }],
            Counter::default(),
        )?;
        assert_eq!((first.generated, first.scored), (1, 2));
        assert!(export(&db, dir, &jobs, &plan, false)?.is_none());
        for expected in [(1, 1), (0, 2)] {
            let hit = job.cached(&db, dir)?.context("missing cached generation")?;
            assert_eq!(hit, clean);
            let resumed = collect(
                dir,
                &plan,
                &original,
                true,
                [Completed {
                    job,
                    clean: hit,
                    times: None,
                }],
                Counter::default(),
            )?;
            assert_eq!((resumed.scored, resumed.resumed), expected);
        }
        let closest = export(&db, dir, &jobs, &plan, true)?.context("missing closest image")?;
        let rows = std::fs::read_to_string(dir.join("ranking.jsonl"))?;
        let ranking = rows
            .lines()
            .map(serde_json::from_str::<serde_json::Value>)
            .collect::<Result<Vec<_>, _>>()?;
        assert!(
            ranking[0]["metrics"]["ssim"].as_f64().unwrap()
                > ranking[1]["metrics"]["ssim"].as_f64().unwrap()
        );
        assert_eq!(ranking[0]["restoration"]["filter"]["mode"], "gaussian");
        assert_eq!(dir.join(ranking[0]["image"].as_str().unwrap()), closest);
        assert!(closest.is_file());
        assert_eq!(ranking[1]["image"], ranking[1]["clean"]);
        let clean_path = dir.join(ranking[0]["clean"].as_str().unwrap());
        assert_eq!(files::load(&clean_path)?, clean);
        files::save(&original, &clean_path)?;
        assert!(job.cached(&db, dir).is_err());
        Ok(())
    }
}
