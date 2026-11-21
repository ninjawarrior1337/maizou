//! A Rust re-implementation of [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)
//! on top of [Burn](https://github.com/tracel-ai/burn).
//!
//! ```no_run
//! use burn::tensor::Device;
//! use maizou::{Model, Upscaler};
//!
//! # fn main() -> anyhow::Result<()> {
//! let device = Device::default(); // e.g. Device::cuda(0) with the `cuda` feature
//! let model = Model::load("models/realesr-general-x4v3.pth", &device)?;
//! let upscaler = Upscaler::new(model, device).with_tiling(256, 10);
//! let img = image::open("assets/maimai.png")?;
//! let out = upscaler.enhance(&img, None)?;
//! out.save("out.png")?;
//! # Ok(())
//! # }
//! ```

// Inference code converts tensor dimensions and pixel values between the
// integer and float types Burn expects; these casts are intentional and
// bounded by image/tensor sizes.
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

pub mod archs;
pub mod ops;
pub mod upscaler;

pub use archs::{ActKind, Model, RrdbNet, SrvggNetCompact, StateDict};
pub use upscaler::{AUTO_TILE, AlphaUpsampler, SAFE_UNTILED_PIXELS, Upscaler, auto_tile};
