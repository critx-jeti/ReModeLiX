//! Qwen 2.1 projections, using the QKV and gate/up packing order from OminiX's
//! qwen-image21-mlx. Keep MLX affine weights packed all the way to the matmul.
use std::{
    collections::{BTreeSet, HashMap},
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail, ensure};
use mlx_rs::{
    Array, Dtype,
    ops::{self, DequantizeOptions, QuantizeOptions, QuantizedMatmulOptions, indexing::TryIndexOp},
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Precision {
    #[default]
    Stored,
    Q4,
    Q8,
    Bf16,
}

#[derive(Deserialize)]
struct Index {
    weight_map: HashMap<String, String>,
}

pub(crate) struct Component {
    pub name: &'static str,
    pub paths: Vec<PathBuf>,
    mflux: bool,
}

impl Component {
    pub(crate) fn resolve(root: &Path, name: &'static str) -> Result<Self> {
        let paths = shards(root, name).with_context(|| {
            format!("incomplete {name}; run `ReModeLiX setup` or check --model DIR")
        })?;
        let mflux = root
            .join(name)
            .join("model.safetensors.index.json")
            .is_file();
        Ok(Self { name, paths, mflux })
    }
}

fn shards(root: &Path, component: &str) -> Result<Vec<PathBuf>> {
    let dir = root.join(component);
    for name in ["model.safetensors", "diffusion_pytorch_model.safetensors"] {
        let single = dir.join(name);
        if single.is_file() {
            return Ok(vec![single]);
        }
        let index = dir.join(format!("{name}.index.json"));
        if index.is_file() {
            let index: Index = serde_json::from_slice(&fs::read(&index)?)
                .with_context(|| format!("invalid index {}", index.display()))?;
            let files: BTreeSet<_> = index.weight_map.into_values().collect();
            ensure!(!files.is_empty(), "empty {component} index");
            return files
                .into_iter()
                .map(|name| {
                    let file = Path::new(&name);
                    ensure!(
                        file.file_name() == Some(file.as_os_str())
                            && name.ends_with(".safetensors"),
                        "invalid {component} shard name {name:?}"
                    );
                    let path = dir.join(file);
                    ensure!(path.is_file(), "missing shard {}", path.display());
                    Ok(path)
                })
                .collect();
        }
    }
    bail!("no safetensors checkpoint or index in {}", dir.display())
}

pub(crate) struct Weights {
    tensors: HashMap<String, Array>,
    precision: Precision,
    mflux: bool,
    lightning: HashMap<String, Delta>,
    merge: Option<f32>,
}

impl Weights {
    pub(crate) fn caption(path: &Path) -> Result<Self> {
        Ok(Self {
            tensors: Array::load_safetensors(path)
                .with_context(|| format!("loading caption weights {}", path.display()))?,
            precision: Precision::Stored,
            mflux: false,
            lightning: HashMap::new(),
            merge: None,
        })
    }

    pub(crate) fn load(source: &Component, precision: Precision) -> Result<Self> {
        let mut tensors = HashMap::new();
        let component = source.name;
        for path in &source.paths {
            let arrays = Array::load_safetensors(path)
                .with_context(|| format!("loading {}", path.display()))?;
            for (name, tensor) in arrays {
                let key = match component {
                    "text_encoder" => name
                        .strip_prefix("model.language_model.")
                        .or_else(|| name.strip_prefix("language_model."))
                        .unwrap_or(&name)
                        .to_owned(),
                    "transformer" => name.replacen("modulation.layers.1.", "modulation.1.", 1),
                    _ => name,
                };
                ensure!(
                    !tensors.contains_key(&key),
                    "duplicate {component} key {key}"
                );
                tensors.insert(key, tensor);
            }
        }
        Ok(Self {
            tensors,
            precision,
            mflux: source.mflux,
            lightning: HashMap::new(),
            merge: None,
        })
    }

    pub(crate) fn is_mflux(&self) -> bool {
        self.mflux
    }

    pub(crate) fn optional(&mut self, key: &str) -> Option<Array> {
        self.tensors.remove(key)
    }

    pub(crate) fn take(&mut self, key: &str) -> Result<Array> {
        self.optional(key)
            .with_context(|| format!("missing checkpoint tensor {key}"))
    }

    pub(crate) fn vector(&mut self, key: &str, size: i32) -> Result<Array> {
        let a = self.take(key)?;
        ensure!(
            a.dtype().is_float() && a.size() == size as usize,
            "{key}: expected {size} floating-point values, got {:?} {:?}",
            a.dtype(),
            a.shape()
        );
        Ok(a.reshape(&[size])?)
    }

    // Accept the published LightX2V attention-only adapter, not arbitrary PEFT
    // variants. Never silently run a partially applied or differently scaled LoRA.
    pub(crate) fn attach_lightning(&mut self, path: &Path, merge: Option<f32>) -> Result<()> {
        let (mut tensors, meta) = Array::load_safetensors_with_metadata(path)
            .with_context(|| format!("loading Lightning adapter {}", path.display()))?;
        let config: serde_json::Value = serde_json::from_str(
            meta.get("lora_adapter_metadata")
                .context("missing Lightning adapter metadata")?,
        )?;
        ensure!(
            config["transformer.r"] == 16
                && config["transformer.lora_alpha"].as_f64() == Some(16.0)
                && config["transformer.use_rslora"] == false
                && config["transformer.use_dora"] == false
                && config["transformer.lora_bias"] == false
                && config["transformer.fan_in_fan_out"] == false
                && config["transformer.rank_pattern"]
                    .as_object()
                    .is_some_and(|p| p.is_empty())
                && config["transformer.alpha_pattern"]
                    .as_object()
                    .is_some_and(|p| p.is_empty()),
            "expected Qwen 2.1 Lightning with rank 16 and alpha 16"
        );
        for layer in 0..32 {
            for name in ["to_q", "to_k", "to_v", "to_out.0"] {
                let stem = format!("transformer_blocks.{layer}.attn.{name}");
                let mut get = |direction: &str, dims: [i32; 2]| -> Result<Array> {
                    let key = format!("transformer.{stem}.lora.{direction}.weight");
                    let a = tensors
                        .remove(&key)
                        .with_context(|| format!("missing {key}"))?;
                    ensure!(
                        a.dtype().is_float() && a.shape() == dims,
                        "{key}: expected {dims:?}, got {:?} {:?}",
                        a.dtype(),
                        a.shape()
                    );
                    Ok(a)
                };
                let down = get("down", [16, 4096])?;
                let up = get("up", [4096, 16])?;
                self.lightning.insert(stem, Delta { down, up });
            }
        }
        ensure!(
            tensors.is_empty(),
            "unexpected Lightning tensors: {:?}",
            tensors.keys().next()
        );
        self.merge = merge;
        Ok(())
    }

    pub(crate) fn check_applied(&self) -> Result<()> {
        ensure!(
            self.lightning.is_empty(),
            "unapplied adapter: {:?}",
            self.lightning.keys().next()
        );
        Ok(())
    }

    fn projection(&mut self, stem: &str, input: i32, output: i32) -> Result<Matrix> {
        let weight = self.take(&format!("{stem}.weight"))?;
        let matrix = if weight.dtype() == Dtype::Uint32 {
            let scales = self.take(&format!("{stem}.scales"))?;
            let biases = self.take(&format!("{stem}.biases"))?;
            ensure!(
                weight.ndim() == 2
                    && weight.dim(0) == output
                    && scales.ndim() == 2
                    && scales.dim(0) == output
                    && scales.shape() == biases.shape()
                    && scales.dtype().is_float()
                    && biases.dtype() == scales.dtype(),
                "invalid packed {stem}: {:?}, scales {:?}, biases {:?}",
                weight.shape(),
                scales.shape(),
                biases.shape()
            );
            let bits = [4, 8]
                .into_iter()
                .find(|&b| input * b / 32 == weight.dim(1))
                .with_context(|| format!("{stem}: not a Q4 or Q8 projection of width {input}"))?;
            let group = [32, 64, 128]
                .into_iter()
                .find(|&g| input % g == 0 && input / g == scales.dim(1))
                .with_context(|| format!("{stem}: unsupported affine scale layout"))?;
            Matrix::Affine {
                weight,
                scales: scales.as_dtype(Dtype::Bfloat16)?,
                biases: biases.as_dtype(Dtype::Bfloat16)?,
                bits,
                group,
            }
        } else {
            ensure!(
                weight.dtype().is_float() && weight.shape() == [output, input],
                "{stem}: expected dense [{output}, {input}], got {:?} {:?}",
                weight.dtype(),
                weight.shape()
            );
            Matrix::Dense(weight.as_dtype(Dtype::Bfloat16)?)
        };
        matrix.convert(self.precision)
    }

    pub(crate) fn linear(&mut self, stem: &str, input: i32, output: i32) -> Result<Linear> {
        self.fused(&[(stem, output)], input)
    }

    pub(crate) fn qkv(&mut self, stems: [&str; 3], width: i32, kv: i32) -> Result<Qkv> {
        let [q, k, v] = stems;
        // Changing the output width changes MLX's affine matmul kernel and
        // rounding. Keep checkpoint projections separate for packed weights.
        let packed = match self.precision {
            Precision::Stored => self.tensors.contains_key(&format!("{q}.scales")),
            Precision::Bf16 => false,
            Precision::Q4 | Precision::Q8 => true,
        };
        if packed {
            Ok(Qkv::Separate(Box::new([
                self.linear(q, width, width)?,
                self.linear(k, width, kv)?,
                self.linear(v, width, kv)?,
            ])))
        } else {
            Ok(Qkv::Fused {
                linear: self.fused(&[(q, width), (k, kv), (v, kv)], width)?,
                width,
                kv,
            })
        }
    }

    pub(crate) fn fused(&mut self, parts: &[(&str, i32)], input: i32) -> Result<Linear> {
        let mut matrices = Vec::with_capacity(parts.len());
        let mut deltas = Vec::new();
        for &(stem, output) in parts {
            let mut matrix = self.projection(stem, input, output)?;
            if let Some(delta) = self.lightning.remove(stem) {
                if let Some(strength) = self.merge {
                    // Merge into a dense copy, never into packed integers. Retain the
                    // unmodified checkpoint on disk and avoid a second quantization.
                    let merged = delta.merge(&matrix.dense()?, strength)?;
                    merged.eval()?;
                    matrix = Matrix::Dense(merged);
                } else {
                    // Runtime LoRA follows the BF16 activation stream. Keep FP32
                    // master factors only for the one-time dense merge above.
                    deltas.push(Delta {
                        down: delta.down.as_dtype(Dtype::Bfloat16)?,
                        up: delta.up.as_dtype(Dtype::Bfloat16)?,
                    });
                }
            }
            matrices.push(matrix);
        }
        ensure!(
            deltas.is_empty() || deltas.len() == parts.len(),
            "incomplete fused Lightning projection"
        );
        Ok(Linear {
            base: Matrix::pack(matrices)?,
            deltas,
        })
    }
}

struct Delta {
    down: Array,
    up: Array,
}

impl Delta {
    fn merge(&self, base: &Array, strength: f32) -> Result<Array> {
        let change = self
            .up
            .as_dtype(Dtype::Float32)?
            .matmul(self.down.as_dtype(Dtype::Float32)?)?;
        Ok(base
            .add(change.multiply(Array::from_f32(strength))?)?
            .as_dtype(Dtype::Bfloat16)?)
    }

    fn apply(&self, x: &Array) -> Result<Array> {
        Ok(x.matmul(self.down.transpose()?)?
            .matmul(self.up.transpose()?)?)
    }
}

enum Matrix {
    Dense(Array),
    Affine {
        weight: Array,
        scales: Array,
        biases: Array,
        bits: i32,
        group: i32,
    },
}

impl Matrix {
    fn dense(&self) -> Result<Array> {
        match self {
            Self::Dense(w) => Ok(w.clone()),
            Self::Affine {
                weight,
                scales,
                biases,
                bits,
                group,
            } => Ok(ops::dequantize(
                weight,
                scales,
                biases,
                DequantizeOptions {
                    bits: Some(*bits),
                    group_size: Some(*group),
                    ..Default::default()
                },
            )?),
        }
    }

    fn convert(self, precision: Precision) -> Result<Self> {
        let bits = match precision {
            Precision::Stored => return Ok(self),
            Precision::Bf16 => return Ok(Self::Dense(self.dense()?)),
            Precision::Q4 => 4,
            Precision::Q8 => 8,
        };
        if let Self::Affine { bits: stored, .. } = &self {
            ensure!(
                *stored == bits,
                "cannot requantize Q{stored} as Q{bits}; use a dense source checkpoint"
            );
            return Ok(self);
        }
        let (weight, scales, biases) = ops::quantize(
            self.dense()?,
            QuantizeOptions {
                bits: Some(bits),
                group_size: Some(64),
                ..Default::default()
            },
        )?;
        Ok(Self::Affine {
            weight,
            scales,
            biases: biases.context("missing affine biases")?,
            bits,
            group: 64,
        })
    }

    fn pack(mut matrices: Vec<Self>) -> Result<Self> {
        if matrices.len() == 1 {
            return matrices.pop().context("missing projection");
        }
        if let Some(Self::Affine { bits, group, .. }) = matrices.first()
            && matrices.iter().all(
                |m| matches!(m, Self::Affine { bits: b, group: g, .. } if bits == b && group == g),
            )
        {
            let mut packed = Vec::new();
            let mut scale = Vec::new();
            let mut bias = Vec::new();
            for matrix in &matrices {
                if let Self::Affine {
                    weight,
                    scales,
                    biases,
                    ..
                } = matrix
                {
                    packed.push(weight);
                    scale.push(scales);
                    bias.push(biases);
                }
            }
            return Ok(Self::Affine {
                weight: ops::concatenate(&packed, 0)?,
                scales: ops::concatenate(&scale, 0)?,
                biases: ops::concatenate(&bias, 0)?,
                bits: *bits,
                group: *group,
            });
        }
        let dense = matrices
            .iter()
            .map(Self::dense)
            .collect::<Result<Vec<_>>>()?;
        Ok(Self::Dense(ops::concatenate(&dense, 0)?))
    }
}

pub(crate) enum Qkv {
    Separate(Box<[Linear; 3]>),
    Fused { linear: Linear, width: i32, kv: i32 },
}

impl Qkv {
    pub(crate) fn project(&self, x: &Array, strength: f32) -> Result<[Array; 3]> {
        match self {
            Self::Separate(parts) => Ok([
                parts[0].forward_with_scale(x, strength)?,
                parts[1].forward_with_scale(x, strength)?,
                parts[2].forward_with_scale(x, strength)?,
            ]),
            Self::Fused { linear, width, kv } => {
                let all = linear.forward_with_scale(x, strength)?;
                Ok([
                    all.try_index((.., ..*width))?,
                    all.try_index((.., *width..width + kv))?,
                    all.try_index((.., width + kv..))?,
                ])
            }
        }
    }
}

pub(crate) struct Linear {
    base: Matrix,
    deltas: Vec<Delta>,
}

impl Linear {
    pub(crate) fn forward(&self, x: &Array) -> Result<Array> {
        match &self.base {
            Matrix::Dense(weight) => Ok(x.matmul(weight.transpose()?)?),
            Matrix::Affine {
                weight,
                scales,
                biases,
                bits,
                group,
            } => Ok(ops::quantized_matmul(
                x,
                weight,
                scales,
                biases,
                QuantizedMatmulOptions {
                    bits: Some(*bits),
                    group_size: Some(*group),
                    transpose: true,
                    ..Default::default()
                },
            )?),
        }
    }

    pub(crate) fn forward_with_scale(&self, x: &Array, strength: f32) -> Result<Array> {
        let base = self.forward(x)?;
        if strength == 0.0 || self.deltas.is_empty() {
            return Ok(base);
        }
        let delta = if let [single] = self.deltas.as_slice() {
            single.apply(x)?
        } else {
            let parts = self
                .deltas
                .iter()
                .map(|d| d.apply(x))
                .collect::<Result<Vec<_>>>()?;
            ops::concatenate(&parts, -1)?
        };
        let strength = Array::from_f32(strength).as_dtype(base.dtype())?;
        Ok(base
            .add(delta.multiply(strength)?)?
            .as_dtype(base.dtype())?)
    }

    pub(crate) fn embedding(&self, ids: &Array) -> Result<Array> {
        // Gather first: dequantizing the complete vocabulary costs over a GiB.
        match &self.base {
            Matrix::Dense(weight) => Ok(weight.try_index(ids)?),
            Matrix::Affine {
                weight,
                scales,
                biases,
                bits,
                group,
            } => Ok(ops::dequantize(
                weight.try_index(ids)?,
                scales.try_index(ids)?,
                &biases.try_index(ids)?,
                DequantizeOptions {
                    bits: Some(*bits),
                    group_size: Some(*group),
                    ..Default::default()
                },
            )?),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn affine_projection_and_embedding_preserve_row_order() -> Result<()> {
        let x = Array::from_slice(&[1.0_f32; 64], &[1, 64]).as_dtype(Dtype::Bfloat16)?;
        let ids = Array::from_slice(&[3_u32, 0], &[2]);
        for (precision, max) in [
            (Precision::Q4, 15.0),
            (Precision::Q8, 255.0),
            (Precision::Bf16, 1.0),
        ] {
            // Cover the complete code range with a power-of-two scale per row.
            // Unlike 1/15 and 1/255, those scales are exactly representable in BF16.
            let w = Array::from_iter(
                (0..256).map(|i| ((i % 2) << (i / 64)) as f32 * max),
                &[4, 64],
            )
            .as_dtype(Dtype::Bfloat16)?;
            let base = Matrix::Dense(w).convert(precision)?;
            let layer = Linear {
                base,
                deltas: vec![],
            };
            let output = layer.forward(&x)?.as_type::<f32>()?;
            assert_eq!(
                output.try_as_slice::<f32>()?,
                [32.0, 64.0, 128.0, 256.0].map(|v| v * max)
            );
            let rows = layer.embedding(&ids)?.as_type::<f32>()?;
            let values = rows.try_as_slice::<f32>()?;
            assert_eq!(&values[0..2], &[0.0, 8.0 * max]);
            assert_eq!(&values[64..66], &[0.0, max]);
        }
        Ok(())
    }

    #[test]
    fn runtime_and_merged_deltas_use_the_same_scale_and_projection_order() -> Result<()> {
        let w = Array::from_slice(&[1.0_f32, 0.0, 0.0, 1.0], &[2, 2]).as_dtype(Dtype::Bfloat16)?;
        let x = Array::from_slice(&[2.0_f32, 3.0], &[1, 2]).as_dtype(Dtype::Bfloat16)?;
        let deltas: Vec<Delta> = [1.0_f32, 2.0, 3.0]
            .into_iter()
            .map(|s| Delta {
                down: Array::from_slice(&[s, 0.0], &[1, 2]),
                up: Array::from_slice(&[2.0_f32, -1.0], &[2, 1]),
            })
            .collect();
        let merged = deltas
            .iter()
            .map(|d| d.merge(&w, 0.5).map(Matrix::Dense))
            .collect::<Result<Vec<_>>>()?;
        let merged = Linear {
            base: Matrix::pack(merged)?,
            deltas: vec![],
        };
        let runtime = Linear {
            base: Matrix::pack((0..3).map(|_| Matrix::Dense(w.clone())).collect())?,
            deltas,
        };
        let expected = [4.0, 2.0, 6.0, 1.0, 8.0, 0.0];
        for out in [merged.forward(&x)?, runtime.forward_with_scale(&x, 0.5)?] {
            assert_eq!(out.as_type::<f32>()?.try_as_slice::<f32>()?, expected);
        }
        assert_eq!(
            runtime
                .forward_with_scale(&x, 0.0)?
                .as_type::<f32>()?
                .try_as_slice::<f32>()?,
            &[2.0, 3.0, 2.0, 3.0, 2.0, 3.0]
        );
        Ok(())
    }
}
