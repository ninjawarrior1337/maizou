//! `SRVGGNetCompact`, the architecture used by the `realesr-general-x4v3` and
//! `realesr-animevideov3` weights.
//!
//! Reference: <https://github.com/xinntao/Real-ESRGAN/blob/master/realesrgan/archs/srvgg_arch.rs>

use anyhow::{Context, Result};
use burn::tensor::activation;
use burn::tensor::module::conv2d;
use burn::tensor::ops::{ConvOptions, InterpolateMode, InterpolateOptions};
use burn::tensor::{Device, Tensor};

use crate::archs::StateDict;
use crate::ops::pixel_shuffle;

/// Activation used between the convolutions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActKind {
    Relu,
    PReLU,
    LeakyRelu,
}

#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)] // layer enums are stored once per model
pub enum Activation {
    Relu,
    PReLU(Tensor<1>),
    LeakyRelu(f64),
}

impl Activation {
    fn from_state(
        kind: ActKind,
        prefix: &str,
        state: &mut StateDict,
        dev: &Device,
    ) -> Result<Self> {
        Ok(match kind {
            ActKind::Relu => Self::Relu,
            ActKind::PReLU => Self::PReLU(state.tensor(&format!("{prefix}.weight"), dev)?),
            ActKind::LeakyRelu => Self::LeakyRelu(0.1),
        })
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        match self {
            Self::Relu => activation::relu(x),
            Self::PReLU(alpha) => activation::prelu(x, alpha.clone()),
            Self::LeakyRelu(slope) => activation::leaky_relu(x, *slope),
        }
    }
}

#[derive(Clone, Debug)]
struct Conv2d {
    weight: Tensor<4>,
    bias: Tensor<1>,
}

impl Conv2d {
    fn from_state(state: &mut StateDict, prefix: &str, dev: &Device) -> Result<Self> {
        Ok(Self {
            weight: state
                .tensor(&format!("{prefix}.weight"), dev)
                .with_context(|| format!("missing convolution {prefix}"))?,
            bias: state.tensor(&format!("{prefix}.bias"), dev)?,
        })
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        conv2d(
            x,
            self.weight.clone(),
            Some(self.bias.clone()),
            ConvOptions::new([1, 1], [1, 1], [1, 1], 1),
        )
    }
}

#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)]
enum BodyLayer {
    Conv(Conv2d),
    Act(Activation),
}

#[derive(Clone, Debug)]
pub struct SrvggNetCompact {
    body: Vec<BodyLayer>,
    upscale: usize,
    num_in_ch: usize,
    num_out_ch: usize,
    num_feat: usize,
    num_conv: usize,
    act: ActKind,
    num_parameters: usize,
}

impl SrvggNetCompact {
    /// Build the network from a checkpoint, inferring all dimensions from the
    /// tensor shapes.
    ///
    /// # Errors
    ///
    /// Returns an error if the expected tensors are missing or have
    /// incompatible shapes.
    pub fn from_state_dict(state: &mut StateDict, dev: &Device) -> Result<Self> {
        let first = state
            .shape("body.0.weight")
            .context("missing body.0.weight")?
            .to_vec();
        if first.len() != 4 {
            anyhow::bail!("body.0.weight should be a 4d conv weight, got {first:?}");
        }
        let num_in_ch = first[1];
        let num_feat = first[0];

        let last_idx = state
            .keys()
            .filter_map(|k| {
                k.strip_prefix("body.")?
                    .strip_suffix(".weight")?
                    .parse::<usize>()
                    .ok()
            })
            .max()
            .context("no body.*.weight tensors found")?;
        if last_idx < 2 || (last_idx - 2) % 2 != 0 {
            anyhow::bail!("unexpected body layout, last layer index is {last_idx}");
        }
        let num_conv = (last_idx - 2) / 2;

        let last_out = state
            .shape(&format!("body.{last_idx}.weight"))
            .context("missing last conv weight")?[0];
        let num_out_ch = 3;
        let upscale = ((last_out / num_out_ch) as f64).sqrt().round() as usize;
        if upscale * upscale * num_out_ch != last_out {
            anyhow::bail!("cannot infer upscale from a last conv with {last_out} output channels");
        }

        let act = if state.contains("body.1.weight") {
            ActKind::PReLU
        } else {
            ActKind::Relu
        };

        let num_parameters = state.num_parameters();
        let mut body = Vec::with_capacity(2 * num_conv + 3);
        body.push(BodyLayer::Conv(Conv2d::from_state(state, "body.0", dev)?));
        body.push(BodyLayer::Act(Activation::from_state(
            act, "body.1", state, dev,
        )?));
        for i in 0..num_conv {
            let conv_idx = 2 + 2 * i;
            let act_idx = conv_idx + 1;
            body.push(BodyLayer::Conv(Conv2d::from_state(
                state,
                &format!("body.{conv_idx}"),
                dev,
            )?));
            body.push(BodyLayer::Act(Activation::from_state(
                act,
                &format!("body.{act_idx}"),
                state,
                dev,
            )?));
        }
        body.push(BodyLayer::Conv(Conv2d::from_state(
            state,
            &format!("body.{last_idx}"),
            dev,
        )?));

        Ok(Self {
            body,
            upscale,
            num_in_ch,
            num_out_ch,
            num_feat,
            num_conv,
            act,
            num_parameters,
        })
    }

    #[must_use]
    pub fn upscale(&self) -> usize {
        self.upscale
    }

    #[must_use]
    pub fn num_parameters(&self) -> usize {
        self.num_parameters
    }

    #[must_use]
    pub fn describe(&self) -> String {
        format!(
            "SRVGGNetCompact {{ in: {}, out: {}, feat: {}, conv: {}, upscale: {}, act: {:?}, params: {} }}",
            self.num_in_ch,
            self.num_out_ch,
            self.num_feat,
            self.num_conv,
            self.upscale,
            self.act,
            self.num_parameters
        )
    }

    #[must_use]
    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let [_, _, h, w] = x.dims();
        let mut out = x.clone();
        for layer in &self.body {
            out = match layer {
                BodyLayer::Conv(c) => c.forward(out),
                BodyLayer::Act(a) => a.forward(out),
            };
        }
        let out = pixel_shuffle(out, self.upscale);
        // Global residual connection from the nearest-neighbour upsampled input.
        let base = burn::tensor::module::interpolate(
            x,
            InterpolateOptions::new(InterpolateMode::Nearest)
                .with_output_size([h * self.upscale, w * self.upscale]),
        );
        out + base
    }
}
