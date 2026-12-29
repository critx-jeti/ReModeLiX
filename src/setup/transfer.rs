use std::{
    fs::{self, File},
    io::{Read, Write},
    os::unix::fs::MetadataExt,
    path::{Path, PathBuf},
    time::Duration,
};

use anyhow::{Context, Result, bail, ensure};
use hex::FromHex;
use indicatif::ProgressBar;
use rustix::fs::{Mode, OFlags};
use sha2::{Digest, Sha256};
use ureq::{Agent, http::StatusCode};

use super::manifest::Asset;

pub(super) fn client() -> Agent {
    Agent::config_builder()
        .https_only(true)
        .timeout_resolve(Some(Duration::from_secs(30)))
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_response(Some(Duration::from_secs(60)))
        .timeout_recv_body(Some(Duration::from_secs(4 * 3600)))
        .build()
        .into()
}

fn partial(path: &Path) -> PathBuf {
    path.with_added_extension("remodelix-part")
}

pub(super) fn offset(path: &Path, size: u64) -> Result<u64> {
    let part = partial(path);
    let meta = match part.symlink_metadata() {
        Ok(meta) => meta,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(e.into()),
    };
    ensure!(
        meta.is_file() && meta.nlink() == 1 && meta.len() <= size,
        "invalid partial download {}; move it aside and rerun setup",
        part.display()
    );
    Ok(meta.len())
}

fn stream(
    mut source: impl Read,
    mut output: impl Write,
    hash: &mut Sha256,
    mut remaining: u64,
    progress: &ProgressBar,
) -> Result<()> {
    let mut buffer = [0; 128 * 1024];
    loop {
        let n = source.read(&mut buffer)?;
        if n == 0 {
            ensure!(remaining == 0, "transfer ended {remaining} bytes early");
            return Ok(());
        }
        ensure!(n as u64 <= remaining, "file exceeds the pinned size");
        output.write_all(&buffer[..n])?;
        hash.update(&buffer[..n]);
        remaining -= n as u64;
        progress.inc(n as u64);
    }
}

fn valid_digest(hash: Sha256, asset: &Asset) -> Result<bool> {
    let expected = <[u8; 32]>::from_hex(asset.sha256)?;
    Ok(hash.finalize().as_slice() == expected)
}

pub(super) fn matches(path: &Path, asset: &Asset, progress: &ProgressBar) -> Result<bool> {
    let file = File::open(path)?;
    let meta = file.metadata()?;
    ensure!(meta.is_file(), "not a regular file: {}", path.display());
    if meta.len() != asset.size {
        return Ok(false);
    }
    let mut hash = Sha256::new();
    stream(file, std::io::sink(), &mut hash, asset.size, progress)?;
    valid_digest(hash, asset)
}

pub(super) fn install(
    client: &Agent,
    asset: &Asset,
    path: &Path,
    progress: &ProgressBar,
) -> Result<u64> {
    let url = format!("{}/{}", asset.source, asset.path);
    let part = partial(path);
    let mut start = offset(path, asset.size)?;
    let mut hash = Sha256::new();
    if start > 0 {
        progress.set_message(format!("Checking partial {}", asset.path));
        stream(
            File::open(&part)?,
            std::io::sink(),
            &mut hash,
            start,
            progress,
        )?;
    }
    if start < asset.size {
        progress.set_message(format!("Downloading {}", asset.path));
        let mut request = client.get(&url).header("Accept-Encoding", "identity");
        if start > 0 {
            request = request.header("Range", format!("bytes={start}-"));
        }
        let mut response = request.call()?;
        match response.status() {
            StatusCode::PARTIAL_CONTENT => {
                let expected = format!("bytes {start}-{}/{}", asset.size - 1, asset.size);
                ensure!(
                    response
                        .headers()
                        .get("Content-Range")
                        .is_some_and(|r| r == expected.as_str()),
                    "server returned the wrong byte range; expected {expected}"
                );
            }
            // Some CDNs ignore Range. Never append a full response to a partial file.
            StatusCode::OK if start > 0 => {
                start = 0;
                hash = Sha256::new();
                progress.reset();
            }
            StatusCode::OK => {}
            status => bail!("unexpected HTTP response: {status}"),
        }
        let remaining = asset.size - start;
        if let Some(len) = response.headers().get("Content-Length") {
            ensure!(
                len.to_str()?.parse::<u64>()? == remaining,
                "unexpected response size"
            );
        }
        fs::create_dir_all(path.parent().context("missing download directory")?)?;
        let mut file = File::from(rustix::fs::open(
            &part,
            OFlags::CREATE | OFlags::WRONLY | OFlags::APPEND | OFlags::NOFOLLOW,
            Mode::RUSR | Mode::WUSR,
        )?);
        ensure!(
            file.metadata()?.nlink() == 1,
            "partial file has multiple links"
        );
        if start == 0 {
            file.set_len(0)?;
        }
        stream(
            response.body_mut().as_reader(),
            &mut file,
            &mut hash,
            remaining,
            progress,
        )?;
        file.sync_all()?;
    }
    if !valid_digest(hash, asset)? {
        fs::remove_file(&part)?;
        bail!("SHA-256 mismatch; discarded the incomplete download");
    }
    // Publish without replacing a file another process installed during the transfer.
    fs::hard_link(&part, path).with_context(|| format!("publishing {}", path.display()))?;
    fs::remove_file(part)?;
    Ok(asset.size - start)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: Asset = Asset {
        source: "https://example.invalid",
        path: "sample",
        size: 3,
        sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    };

    #[test]
    fn only_a_verified_partial_can_be_published() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join(SAMPLE.path);
        let part = partial(&path);
        let bar = ProgressBar::hidden();
        let http = client();
        fs::write(&part, b"xyz")?;
        let err = install(&http, &SAMPLE, &path, &bar).unwrap_err();
        assert!(err.to_string().contains("SHA-256 mismatch"));
        assert!(!part.exists() && !path.exists());

        fs::write(&part, b"abc")?;
        assert_eq!(install(&http, &SAMPLE, &path, &bar)?, 0);
        assert!(matches(&path, &SAMPLE, &bar)?);
        assert!(!part.exists());
        fs::write(&path, b"new")?;
        fs::write(&part, b"abc")?;
        assert!(install(&http, &SAMPLE, &path, &bar).is_err());
        assert_eq!(fs::read(path)?, b"new");
        Ok(())
    }

    #[test]
    fn refuses_oversized_and_linked_partials() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join(SAMPLE.path);
        let part = partial(&path);
        fs::write(&part, b"abcd")?;
        assert!(offset(&path, SAMPLE.size).is_err());
        fs::remove_file(&part)?;
        fs::write(&path, b"ab")?;
        std::os::unix::fs::symlink(&path, &part)?;
        assert!(offset(&path, SAMPLE.size).is_err());
        assert_eq!(fs::read(path)?, b"ab");
        Ok(())
    }

    #[test]
    fn truncated_transfers_resume_with_the_original_prefix() -> Result<()> {
        let mut bytes = Vec::new();
        let mut hash = Sha256::new();
        let bar = ProgressBar::hidden();
        assert!(stream(&b"ab"[..], &mut bytes, &mut hash, 3, &bar).is_err());
        assert_eq!(bytes, b"ab");
        assert!(stream(&b"cd"[..], &mut bytes, &mut hash, 1, &bar).is_err());
        assert_eq!(bytes, b"ab");
        stream(&b"c"[..], &mut bytes, &mut hash, 1, &bar)?;
        assert!(valid_digest(hash, &SAMPLE)?);
        Ok(())
    }
}
