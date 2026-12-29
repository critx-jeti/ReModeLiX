use std::{
    fs,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, Limits, Rgb, RgbImage};
use serde::Serialize;

pub(crate) fn load(path: &Path) -> Result<RgbImage> {
    let mut reader = ImageReader::open(path)
        .with_context(|| format!("opening {}", path.display()))?
        .with_guessed_format()?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(16_384);
    limits.max_image_height = Some(16_384);
    reader.limits(limits);
    let mut decoder = reader
        .into_decoder()
        .with_context(|| format!("reading {}", path.display()))?;
    let (width, height) = decoder.dimensions();
    ensure!(
        (1..=32_000_000).contains(&(u64::from(width) * u64::from(height))),
        "{}: expected 1 to 32 million pixels, got {width}x{height}",
        path.display()
    );
    let orientation = decoder.orientation()?;
    let mut image = DynamicImage::from_decoder(decoder)?;
    image.apply_orientation(orientation);
    if !image.color().has_alpha() {
        return Ok(image.into_rgb8());
    }
    let rgba = image.into_rgba8();
    Ok(RgbImage::from_fn(rgba.width(), rgba.height(), |x, y| {
        let pixel = rgba.get_pixel(x, y);
        let alpha = u32::from(pixel[3]);
        Rgb(std::array::from_fn(|c| {
            ((u32::from(pixel[c]) * alpha + 127) / 255 + 255 - alpha) as u8
        }))
    }))
}

pub(crate) fn sibling(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.file_stem().unwrap_or_default().to_owned();
    name.push(suffix);
    path.with_file_name(name)
}

fn temporary(path: &Path) -> Result<tempfile::NamedTempFile> {
    let dir = path.parent().context("output needs a file name")?;
    fs::create_dir_all(dir)?;
    Ok(tempfile::Builder::new()
        .suffix(
            path.extension()
                .and_then(|e| e.to_str())
                .filter(|&ext| ext == "safetensors")
                .map_or(".tmp", |_| ".safetensors"),
        )
        .tempfile_in(if dir.as_os_str().is_empty() {
            Path::new(".")
        } else {
            dir
        })?)
}

/// Publish only complete artifacts; an interruption may leave an unreferenced
/// temporary file, but cannot turn a partial PNG or tensor into a cache hit.
pub(crate) fn atomic(
    path: &Path,
    write: impl FnOnce(&mut tempfile::NamedTempFile) -> Result<()>,
) -> Result<()> {
    let mut temp = temporary(path)?;
    write(&mut temp).with_context(|| format!("writing {}", path.display()))?;
    temp.persist(path)
        .with_context(|| format!("publishing {}", path.display()))?;
    Ok(())
}

/// Repeated automation may publish the same bytes, but never overwrite an edit.
pub(crate) fn save_once(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut temp = temporary(path)?;
    temp.write_all(bytes)?;
    match temp.persist_noclobber(path) {
        Ok(_) => Ok(()),
        Err(e) if e.error.kind() == std::io::ErrorKind::AlreadyExists => {
            let meta = path.symlink_metadata()?;
            ensure!(
                meta.is_file() && meta.len() == bytes.len() as u64 && fs::read(path)? == bytes,
                "refusing to overwrite {}; choose another path or reuse the saved caption with --caption-file",
                path.display()
            );
            Ok(())
        }
        Err(e) => Err(e.error).with_context(|| format!("saving {}", path.display())),
    }
}

pub(crate) fn save(image: &RgbImage, path: &Path) -> Result<()> {
    let format = ImageFormat::from_path(path)?;
    atomic(path, |temp| {
        let mut writer = BufWriter::new(temp);
        image.write_to(&mut writer, format)?;
        writer.flush()?;
        Ok(())
    })
}

pub(crate) fn digest(value: &impl Serialize) -> Result<String> {
    Ok(blake3::hash(&serde_json::to_vec(value)?)
        .to_hex()
        .to_string())
}

pub(crate) fn hash_file(path: &Path) -> Result<String> {
    let mut hasher = blake3::Hasher::new();
    let file = fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    hasher.update_reader(file)?;
    Ok(hasher.finalize().to_hex().to_string())
}

pub(crate) fn image_id(image: &RgbImage) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&image.width().to_le_bytes());
    hasher.update(&image.height().to_le_bytes());
    hasher.update(image.as_raw());
    hasher.finalize().to_hex().to_string()
}
