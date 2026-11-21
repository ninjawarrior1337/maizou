//! `RRDBNet` (RRDB + ESRGAN), the architecture used by the original
//! `RealESRGAN_x4plus`, `RealESRGAN_x2plus` and `RealESRGAN_x4plus_anime_6B`
//! weights.
//!
//! Reference: <https://github.com/XPixelGroup/BasicSR/blob/master/basicsr/archs/rrdbnet_arch.py>

use anyhow::{Context, Result};
use burn::tensor::activation;
use burn::tensor::module::conv2d;
use burn::tensor::ops::{ConvOptions, InterpolateMode, InterpolateOptions};
use burn::tensor::{Device, Tensor};

use crate::archs::StateDict;
use crate::ops::pixel_unshuffle;

const LRELU_SLOPE: f64 = 0.2;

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
struct ResidualDenseBlock {
    conv1: Conv2d,
    conv2: Conv2d,
    conv3: Conv2d,
    conv4: Conv2d,
    conv5: Conv2d,
}

impl ResidualDenseBlock {
    fn from_state(state: &mut StateDict, prefix: &str, dev: &Device) -> Result<Self> {
        Ok(Self {
            conv1: Conv2d::from_state(state, &format!("{prefix}.conv1"), dev)?,
            conv2: Conv2d::from_state(state, &format!("{prefix}.conv2"), dev)?,
            conv3: Conv2d::from_state(state, &format!("{prefix}.conv3"), dev)?,
            conv4: Conv2d::from_state(state, &format!("{prefix}.conv4"), dev)?,
            conv5: Conv2d::from_state(state, &format!("{prefix}.conv5"), dev)?,
        })
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let x1 = activation::leaky_relu(self.conv1.forward(x.clone()), LRELU_SLOPE);
        let x2 = activation::leaky_relu(
            self.conv2
                .forward(Tensor::cat(vec![x.clone(), x1.clone()], 1)),
            LRELU_SLOPE,
        );
        let x3 = activation::leaky_relu(
            self.conv3
                .forward(Tensor::cat(vec![x.clone(), x1.clone(), x2.clone()], 1)),
            LRELU_SLOPE,
        );
        let x4 = activation::leaky_relu(
            self.conv4.forward(Tensor::cat(
                vec![x.clone(), x1.clone(), x2.clone(), x3.clone()],
                1,
            )),
            LRELU_SLOPE,
        );
        let x5 = self
            .conv5
            .forward(Tensor::cat(vec![x.clone(), x1, x2, x3, x4], 1));
        x5.mul_scalar(0.2) + x
    }
}

#[derive(Clone, Debug)]
struct Rrdb {
    rdb1: ResidualDenseBlock,
    rdb2: ResidualDenseBlock,
    rdb3: ResidualDenseBlock,
}

impl Rrdb {
    fn from_state(state: &mut StateDict, prefix: &str, dev: &Device) -> Result<Self> {
        Ok(Self {
            rdb1: ResidualDenseBlock::from_state(state, &format!("{prefix}.rdb1"), dev)?,
            rdb2: ResidualDenseBlock::from_state(state, &format!("{prefix}.rdb2"), dev)?,
            rdb3: ResidualDenseBlock::from_state(state, &format!("{prefix}.rdb3"), dev)?,
        })
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let out = self.rdb1.forward(x.clone());
        let out = self.rdb2.forward(out);
        let out = self.rdb3.forward(out);
        out.mul_scalar(0.2) + x
    }
}

#[derive(Clone, Debug)]
pub struct RrdbNet {
    conv_first: Conv2d,
    body: Vec<Rrdb>,
    conv_body: Conv2d,
    conv_up1: Conv2d,
    conv_up2: Conv2d,
    conv_hr: Conv2d,
    conv_last: Conv2d,
    scale: usize,
    num_feat: usize,
    num_block: usize,
    num_grow_ch: usize,
    num_parameters: usize,
}

impl RrdbNet {
    /// Build the network from a checkpoint, inferring all dimensions from the
    /// tensor shapes.
    ///
    /// # Errors
    ///
    /// Returns an error if the expected tensors are missing or have
    /// incompatible shapes.
    pub fn from_state_dict(state: &mut StateDict, dev: &Device) -> Result<Self> {
        let first = state
            .shape("conv_first.weight")
            .context("missing conv_first.weight")?
            .to_vec();
        if first.len() != 4 {
            anyhow::bail!("conv_first.weight should be 4d, got {first:?}");
        }
        let num_feat = first[0];
        let num_in_ch = first[1];
        // The network always upsamples x4 internally; x2/x1 models pixel-unshuffle
        // their input first, which is reflected in the first conv's input channels.
        let scale = match num_in_ch {
            3 => 4,
            12 => 2,
            48 => 1,
            n => anyhow::bail!("unexpected conv_first input channels: {n}"),
        };

        let num_block = state
            .keys()
            .filter_map(|k| {
                let rest = k.strip_prefix("body.")?;
                rest.split('.').next()?.parse::<usize>().ok()
            })
            .max()
            .map(|i| i + 1)
            .context("no body.*.rdb tensors found")?;

        let num_grow_ch = state
            .shape("body.0.rdb1.conv1.weight")
            .context("missing body.0.rdb1.conv1.weight")?[0];
        let num_parameters = state.num_parameters();
        let conv_first = Conv2d::from_state(state, "conv_first", dev)?;
        let mut body = Vec::with_capacity(num_block);
        for i in 0..num_block {
            body.push(Rrdb::from_state(state, &format!("body.{i}"), dev)?);
        }
        Ok(Self {
            conv_first,
            body,
            conv_body: Conv2d::from_state(state, "conv_body", dev)?,
            conv_up1: Conv2d::from_state(state, "conv_up1", dev)?,
            conv_up2: Conv2d::from_state(state, "conv_up2", dev)?,
            conv_hr: Conv2d::from_state(state, "conv_hr", dev)?,
            conv_last: Conv2d::from_state(state, "conv_last", dev)?,
            scale,
            num_feat,
            num_block,
            num_grow_ch,
            num_parameters,
        })
    }

    #[must_use]
    pub fn upscale(&self) -> usize {
        self.scale
    }

    #[must_use]
    pub fn num_parameters(&self) -> usize {
        self.num_parameters
    }

    #[must_use]
    pub fn describe(&self) -> String {
        format!(
            "RRDBNet {{ feat: {}, block: {}, grow_ch: {}, upscale: {}, params: {} }}",
            self.num_feat, self.num_block, self.num_grow_ch, self.scale, self.num_parameters
        )
    }

    #[must_use]
    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let feat = if self.scale < 4 {
            pixel_unshuffle(x, 4 / self.scale)
        } else {
            x
        };
        let feat = self.conv_first.forward(feat);
        let mut body_feat = feat.clone();
        for block in &self.body {
            body_feat = block.forward(body_feat);
        }
        let body_feat = self.conv_body.forward(body_feat);
        let mut feat = feat + body_feat;

        // Upsample x2 twice with nearest-neighbour interpolation.
        for up in [&self.conv_up1, &self.conv_up2] {
            let [_, _, h, w] = feat.dims();
            let feat_up = burn::tensor::module::interpolate(
                feat,
                InterpolateOptions::new(InterpolateMode::Nearest).with_output_size([2 * h, 2 * w]),
            );
            feat = activation::leaky_relu(up.forward(feat_up), LRELU_SLOPE);
        }
        self.conv_last.forward(activation::leaky_relu(
            self.conv_hr.forward(feat),
            LRELU_SLOPE,
        ))
    }
}
