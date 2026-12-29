use anyhow::{Context, Result, ensure};
use mlx_rs::Array;

use super::{Conv, MidBlock, Norm, NormConv, Residual, Sampling, Stage, Vae};
use crate::weights::Weights;

// The MFLUX 0.20 text VAE hardcodes these statistics; several entries differ
// from Qwen/Qwen-Image-2.1's vae/config.json (revision 790c926).
#[expect(clippy::approx_constant, reason = "J-FALSE-POSITIVE: -0.5236 is a learned latent mean, not an angle")]
#[rustfmt::skip]
const MEAN: [f32; 64] = [
    0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722,
    1.8873, -1.7177, -0.651, 0.2732, 0.7562, -0.6163, -1.0277, 3.8363,
    2.021, 0.0472, 0.932, 2.0087, 2.4954, -0.1391, -1.4249, 1.8464,
    -0.5236, 1.2826, 3.7046, -1.3035, 2.7286, -1.4518, -1.9036, -1.9955,
    -0.0342, -1.0265, -0.7636, 3.0555, 0.0746, -3.0751, -0.107, 1.7376,
    -1.0914, -1.9435, -0.2784, -1.368, 0.4809, -0.4433, 0.3764, 0.5729,
    -2.0595, 1.096, -1.326, -2.0211, -5.0179, 0.5275, 4.0162, 1.8505,
    0.3026, 1.9373, 1.4937, 0.2632, 0.5547, -1.7121, -0.1566, 0.0304,
];

#[rustfmt::skip]
const STD: [f32; 64] = [
    3.2001, 3.2936, 3.4321, 3.0091, 3.106, 4.0379, 4.0705, 3.791,
    3.0785, 3.65, 3.9308, 3.0904, 2.8778, 3.7675, 3.732, 5.0756,
    3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489,
    3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.283, 3.5694, 4.2467,
    3.9037, 3.2947, 5.077, 3.5075, 3.27, 3.4767, 2.8063, 5.1125,
    3.532, 4.7833, 3.1284, 4.181, 3.8527, 3.8317, 3.5603, 4.3867,
    3.9624, 4.0168, 3.5643, 4.055, 5.5614, 4.2963, 4.44, 3.4957,
    3.8747, 3.7608, 3.5735, 3.149, 3.7662, 3.6746, 3.4563, 3.8161,
];

fn statistics(mflux: bool) -> (Array, Array) {
    let (mut mean, mut std) = (MEAN, STD);
    if !mflux {
        mean[38] = -0.1076;
        mean[62] = -0.1562;
        std[4] = 3.1061;
        std[40..48].copy_from_slice(&[
            3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875,
        ]);
        std[54] = 4.408;
        std[55] = 3.4959;
    }
    (
        Array::from_slice(&mean, &[64]),
        Array::from_slice(&std, &[64]),
    )
}

fn fp32(x: Array, name: &str) -> Result<Array> {
    ensure!(
        x.dtype().is_float(),
        "expected floating VAE tensor {name}, got {:?}",
        x.dtype()
    );
    Ok(x.as_type::<f32>()?)
}

fn kernel(raw: Array, mflux: bool, input: i32, output: i32, k: i32) -> Result<Array> {
    let expected = if mflux {
        [output, k, k, input]
    } else {
        [output, input, k, k]
    };
    ensure!(
        raw.shape() == expected,
        "expected {expected:?}, got {:?}",
        raw.shape()
    );
    if mflux {
        Ok(raw)
    } else {
        Ok(raw.transpose_axes(&[0, 2, 3, 1])?.contiguous()?)
    }
}

// Old exports wrap spatial convolutions, but not attention projections,
// in a `.conv` module. New exports use Diffusers names with OHWI weights.
struct Loader<'a> {
    weights: &'a mut Weights,
    wrapped: bool,
}

impl Loader<'_> {
    fn conv(&mut self, name: &str, input: i32, output: i32, k: i32) -> Result<Conv> {
        let wrapped;
        let name = if self.wrapped && !name.contains(".attentions.") {
            wrapped = format!("{}.conv", name.strip_suffix(".resample.1").unwrap_or(name));
            &wrapped
        } else {
            name
        };
        let weight = self.weights.take(&format!("{name}.weight"))?;
        let bias = self.weights.vector(&format!("{name}.bias"), output)?;
        Ok(Conv {
            weight: kernel(
                fp32(weight, name)?,
                self.weights.is_mflux(),
                input,
                output,
                k,
            )
            .with_context(|| format!("invalid VAE kernel {name}.weight"))?,
            bias: fp32(bias, name)?,
        })
    }

    fn norm(&mut self, name: &str, channels: i32) -> Result<Norm> {
        let suffix = if self.wrapped { "weight" } else { "gamma" };
        let gamma = self.weights.vector(&format!("{name}.{suffix}"), channels)?;
        Ok(Norm {
            gamma: fp32(gamma, name)?,
            scale: Array::from_f32((channels as f32).sqrt()),
        })
    }

    fn residual(&mut self, name: &str, input: i32, output: i32) -> Result<Residual> {
        Ok(Residual {
            first: NormConv {
                norm: self.norm(&format!("{name}.norm1"), input)?,
                conv: self.conv(&format!("{name}.conv1"), input, output, 3)?,
            },
            second: NormConv {
                norm: self.norm(&format!("{name}.norm2"), output)?,
                conv: self.conv(&format!("{name}.conv2"), output, output, 3)?,
            },
            skip: (input != output)
                .then(|| self.conv(&format!("{name}.conv_shortcut"), input, output, 1))
                .transpose()?,
        })
    }

    fn mid(&mut self, side: &str, c: i32) -> Result<MidBlock> {
        let name = format!("{side}.mid_block");
        let attn = format!("{name}.attentions.0");
        Ok(MidBlock {
            first: self.residual(&format!("{name}.resnets.0"), c, c)?,
            norm: self.norm(&format!("{attn}.norm"), c)?,
            qkv: self.conv(&format!("{attn}.to_qkv"), c, 3 * c, 1)?,
            proj: self.conv(&format!("{attn}.proj"), c, c, 1)?,
            second: self.residual(&format!("{name}.resnets.1"), c, c)?,
        })
    }

    fn stages(&mut self, up: bool) -> Result<Vec<Stage>> {
        let (prefix, dims, count, sampler) = if up {
            (
                "decoder.up_blocks",
                [1152, 1152, 1152, 576, 288, 144],
                3,
                "upsampler",
            )
        } else {
            (
                "encoder.down_blocks",
                [96, 96, 192, 384, 768, 768],
                2,
                "downsampler",
            )
        };
        let mut stages = Vec::with_capacity(5);
        for (i, pair) in dims.windows(2).enumerate() {
            let name = format!("{prefix}.{i}");
            let (input, output) = (pair[0], pair[1]);
            let mut layers = Vec::with_capacity(count);
            for j in 0..count {
                layers.push(self.residual(
                    &format!("{name}.resnets.{j}"),
                    if j == 0 { input } else { output },
                    output,
                )?);
            }
            let sampling = if i == 4 {
                if up {
                    Sampling::Plain
                } else {
                    Sampling::IdentitySkip
                }
            } else {
                let conv = self.conv(&format!("{name}.{sampler}.resample.1"), output, output, 3)?;
                if up {
                    Sampling::Up {
                        conv,
                        temporal: i < 3,
                    }
                } else {
                    Sampling::Down {
                        conv,
                        temporal: i > 0,
                    }
                }
            };
            stages.push(Stage { layers, sampling });
        }
        Ok(stages)
    }
}

impl Vae {
    pub(crate) fn new(weights: &mut Weights) -> Result<Self> {
        let (mean, std) = statistics(weights.is_mflux());
        // Select a single naming scheme for the entire VAE, including both
        // tensors of each convolution; never mix half of each checkpoint.
        let legacy = weights.optional("encoder.conv_in.conv.weight");
        let wrapped = legacy.is_some();
        let mut loader = Loader { weights, wrapped };
        let enc_in = if let Some(weight) = legacy {
            ensure!(
                loader.weights.is_mflux(),
                "unexpected nested VAE convolution in Diffusers model"
            );
            let name = "encoder.conv_in.conv";
            let bias = loader.weights.vector("encoder.conv_in.conv.bias", 96)?;
            Conv {
                weight: kernel(fp32(weight, name)?, true, 4, 96, 3)
                    .context("invalid encoder.conv_in.conv.weight")?,
                bias: fp32(bias, name)?,
            }
        } else {
            loader.conv("encoder.conv_in", 4, 96, 3)?
        };
        Ok(Self {
            mean,
            std,
            enc_in,
            down: loader.stages(false)?,
            enc_mid: loader.mid("encoder", 768)?,
            enc_out: NormConv {
                norm: loader.norm("encoder.norm_out", 768)?,
                conv: loader.conv("encoder.conv_out", 768, 128, 3)?,
            },
            quant: loader.conv("quant_conv", 128, 128, 1)?,
            post_quant: loader.conv("post_quant_conv", 64, 64, 1)?,
            dec_in: loader.conv("decoder.conv_in", 64, 1152, 3)?,
            dec_mid: loader.mid("decoder", 1152)?,
            up: loader.stages(true)?,
            dec_out: NormConv {
                norm: loader.norm("decoder.norm_out", 144)?,
                conv: loader.conv("decoder.conv_out", 144, 4, 3)?,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diffusers_kernel_interleaves_channels_not_spatial_axes() -> Result<()> {
        let raw = Array::from_slice(&[1_f32, 2., 3., 4., 5., 6., 7., 8.], &[1, 2, 2, 2]);
        let converted = kernel(raw, false, 2, 1, 2)?;
        assert_eq!(
            converted.try_as_slice::<f32>()?,
            &[1., 5., 2., 6., 3., 7., 4., 8.]
        );
        assert!(kernel(converted, true, 3, 1, 2).is_err());
        Ok(())
    }
}
