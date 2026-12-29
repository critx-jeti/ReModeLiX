//! Cache materialized model inputs, never a lazy graph referencing old weights.
use std::{
    collections::{HashMap, VecDeque},
    path::PathBuf,
};

use anyhow::{Context, Result, ensure};
use mlx_rs::Array;

use crate::files;

pub(crate) struct Features {
    root: Option<PathBuf>,
    recent: VecDeque<(String, Array)>,
}

fn checksum(value: &Array) -> Result<String> {
    let bytes = value.contiguous()?.view::<u8>()?;
    Ok(blake3::hash(bytes.try_as_slice::<u8>()?)
        .to_hex()
        .to_string())
}

impl Features {
    /// A disk root is specific to the program, base checkpoint, and precision.
    /// Lightning modifies neither text embeddings nor VAE encodings.
    pub(crate) fn new(root: Option<PathBuf>) -> Self {
        Self {
            root,
            recent: VecDeque::new(),
        }
    }

    pub(crate) fn get(
        &mut self,
        key: String,
        compute: impl FnOnce() -> Result<Array>,
    ) -> Result<Array> {
        if let Some(i) = self.recent.iter().position(|(id, _)| id == &key) {
            let entry = self.recent.remove(i).context("missing cache entry")?;
            let value = entry.1.clone();
            self.recent.push_front(entry);
            return Ok(value);
        }
        let file = self
            .root
            .as_ref()
            .map(|dir| dir.join(format!("{key}.safetensors")));
        let value = if let Some(path) = file.as_ref().filter(|p| p.is_file()) {
            let (mut arrays, metadata) = Array::load_safetensors_with_metadata(path)
                .with_context(|| format!("reading cached tensor {}", path.display()))?;
            let value = arrays
                .remove(&key)
                .with_context(|| format!("wrong cache key in {}", path.display()))?;
            ensure!(
                metadata.get("blake3") == Some(&checksum(&value)?),
                "cached tensor checksum mismatch; remove {} to recompute",
                path.display()
            );
            value
        } else {
            let value = compute()?;
            value.eval()?;
            if let Some(path) = file {
                let meta = HashMap::from([("blake3".to_owned(), checksum(&value)?)]);
                files::atomic(&path, |temp| {
                    Array::save_safetensors([(&key, &value)], &meta, temp.path())?;
                    Ok(())
                })?;
            }
            value
        };
        if self.recent.len() == 16 {
            self.recent.pop_back();
        }
        self.recent.push_front((key, value.clone()));
        Ok(value)
    }
}
