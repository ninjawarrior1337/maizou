//! The inference pipeline, mirroring `realesrgan.RealESRGANer`.
//!
//! Handles pre-padding, tiled inference, alpha channels and the final resizing
//! step. All tensors live on the [`Device`] given to [`Upscaler::new`].

use anyhow::Result;
use burn::tensor::{Device, Tensor};

use crate::archs::Model;
use crate::ops::reflect_pad_bottom_right;

/// How the alpha channel of RGBA images is upsampled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AlphaUpsampler {
    /// Run the network on the alpha channel (like `--alpha_upsampler realesrgan`).
    #[default]
    RealEsrgan,
    /// Plain bilinear interpolation (like `--alpha_upsampler bicubic` upstream,
    /// which also uses `cv2.INTER_LINEAR`).
    Linear,
}

/// Below this many input pixels untiled inference is safe: the x4 upsampling
/// head materializes `num_feat * 16` channels at the input resolution, so a
/// 720p frame already needs one ~3.7 GB buffer for `RRDBNet`.
pub const SAFE_UNTILED_PIXELS: u64 = 512 * 512;

/// Tile size used when a large image would otherwise run untiled.
pub const AUTO_TILE: usize = 256;

/// `requested` tiling (0 = untiled) unless the image is too large, in which
/// case [`AUTO_TILE`] is used.
#[must_use]
pub fn auto_tile(width: u32, height: u32, requested: usize) -> usize {
    if requested != 0 || u64::from(width) * u64::from(height) <= SAFE_UNTILED_PIXELS {
        requested
    } else {
        AUTO_TILE
    }
}

/// Input properties that decide how the output image is rebuilt.
struct Layout {
    width: u32,
    height: u32,
    sixteen_bit: bool,
    has_alpha: bool,
    is_luma: bool,
}

impl Layout {
    fn new(image: &image::DynamicImage) -> Result<Self> {
        use image::GenericImageView;

        let (width, height) = image.dimensions();
        if width == 0 || height == 0 {
            anyhow::bail!("cannot upscale an empty image");
        }
        Ok(Self {
            width,
            height,
            sixteen_bit: is_16_bit(image),
            has_alpha: image.color().has_alpha(),
            is_luma: !image.color().has_color(),
        })
    }
}

/// A Real-ESRGAN upscaler around a loaded [`Model`].
#[derive(Debug)]
pub struct Upscaler {
    model: Model,
    device: Device,
    tile: usize,
    tile_pad: usize,
    pre_pad: usize,
    alpha_upsampler: AlphaUpsampler,
}

impl Upscaler {
    #[must_use]
    pub fn new(model: Model, device: Device) -> Self {
        Self {
            model,
            device,
            tile: 0,
            tile_pad: 10,
            pre_pad: 0,
            alpha_upsampler: AlphaUpsampler::RealEsrgan,
        }
    }

    /// Split the input into tiles of `tile` pixels (0 disables tiling) using
    /// `tile_pad` pixels of overlap to hide the seams.
    #[must_use]
    pub fn with_tiling(mut self, tile: usize, tile_pad: usize) -> Self {
        self.set_tiling(tile, tile_pad);
        self
    }

    /// Change the tiling of an already-loaded upscaler.
    pub fn set_tiling(&mut self, tile: usize, tile_pad: usize) {
        self.tile = tile;
        self.tile_pad = tile_pad;
    }

    /// Release pooled GPU memory that is no longer referenced.
    ///
    /// `CubeCL` keeps freed buffers in size-bucketed pages for reuse; calling this
    /// after a batch of work returns them to the driver.
    pub fn memory_cleanup(&self) {
        self.device.memory_cleanup();
    }

    /// Reflect-pad the right/bottom borders by `pre_pad` pixels before inference.
    #[must_use]
    pub fn with_pre_pad(mut self, pre_pad: usize) -> Self {
        self.pre_pad = pre_pad;
        self
    }

    #[must_use]
    pub fn with_alpha_upsampler(mut self, alpha_upsampler: AlphaUpsampler) -> Self {
        self.alpha_upsampler = alpha_upsampler;
        self
    }

    #[must_use]
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// The native upscaling factor of the network.
    #[must_use]
    pub fn scale(&self) -> usize {
        self.model.upscale()
    }

    /// Upscale an image, optionally resizing to `outscale` afterwards.
    ///
    /// # Memory
    ///
    /// Without tiling the x4 head materializes `num_feat * 16` channels at the
    /// input resolution, which is several gigabytes for a 720p frame. Use
    /// [`auto_tile`] (or [`Upscaler::with_tiling`]) for anything large.
    ///
    /// # Errors
    ///
    /// Returns an error if the image is empty or if inference or tensor
    /// readback fails.
    pub fn enhance(
        &self,
        image: &image::DynamicImage,
        outscale: Option<f64>,
    ) -> Result<image::DynamicImage> {
        let layout = Layout::new(image)?;
        let (rgb, alpha) = self.prepare(image, &layout);

        let output = self.run(rgb);
        let [_, _, h_out, w_out] = output.dims();
        let values = output.into_data().try_to_vec::<f32>()?;
        let alpha_out = self.alpha_sync(alpha.as_ref(), &layout, w_out, h_out)?;
        self.finish(
            &layout,
            &values,
            alpha_out.as_deref(),
            (w_out, h_out),
            outscale,
        )
    }

    /// Async version of [`Upscaler::enhance`] for targets that cannot block on
    /// a GPU readback, such as WebAssembly.
    ///
    /// # Errors
    ///
    /// Returns an error if the image is empty or if inference or tensor
    /// readback fails.
    pub async fn enhance_async(
        &self,
        image: &image::DynamicImage,
        outscale: Option<f64>,
    ) -> Result<image::DynamicImage> {
        let layout = Layout::new(image)?;
        let (rgb, alpha) = self.prepare(image, &layout);

        let output = self.run(rgb);
        let [_, _, h_out, w_out] = output.dims();
        let values = output.into_data_async().await?.try_to_vec::<f32>()?;
        let alpha_out = self
            .alpha_async(alpha.as_ref(), &layout, w_out, h_out)
            .await?;
        self.finish(
            &layout,
            &values,
            alpha_out.as_deref(),
            (w_out, h_out),
            outscale,
        )
    }

    fn prepare(
        &self,
        image: &image::DynamicImage,
        layout: &Layout,
    ) -> (Tensor<4>, Option<Tensor<4>>) {
        let rgb = self.image_to_tensor(image, layout.sixteen_bit);
        let alpha = layout.has_alpha.then(|| {
            let values = if layout.sixteen_bit {
                image
                    .to_rgba16()
                    .pixels()
                    .map(|p| p[3] as f32 / 65535.0)
                    .collect::<Vec<_>>()
            } else {
                image
                    .to_rgba8()
                    .pixels()
                    .map(|p| p[3] as f32 / 255.0)
                    .collect::<Vec<_>>()
            };
            Tensor::from_data(
                burn::tensor::TensorData::new(
                    values,
                    [1, 1, layout.height as usize, layout.width as usize],
                ),
                &self.device,
            )
        });
        (rgb, alpha)
    }

    /// Run the network on a replicated alpha channel and return the first one.
    fn upscale_alpha(&self, alpha: &Tensor<4>) -> Tensor<4> {
        let replicated = Tensor::cat(vec![alpha.clone(), alpha.clone(), alpha.clone()], 1);
        let up = self.run(replicated);
        let [_, _, h, w] = up.dims();
        up.slice([0..1, 0..1, 0..h, 0..w])
    }

    fn alpha_sync(
        &self,
        alpha: Option<&Tensor<4>>,
        layout: &Layout,
        w_out: usize,
        h_out: usize,
    ) -> Result<Option<Vec<f32>>> {
        match (alpha, self.alpha_upsampler) {
            (Some(alpha), AlphaUpsampler::RealEsrgan) => Ok(Some(
                self.upscale_alpha(alpha).into_data().try_to_vec::<f32>()?,
            )),
            (Some(alpha), AlphaUpsampler::Linear) => {
                let src = alpha.clone().into_data().try_to_vec::<f32>()?;
                Ok(Some(resize_bilinear(
                    &src,
                    layout.width as usize,
                    layout.height as usize,
                    w_out,
                    h_out,
                )))
            }
            (None, _) => Ok(None),
        }
    }

    async fn alpha_async(
        &self,
        alpha: Option<&Tensor<4>>,
        layout: &Layout,
        w_out: usize,
        h_out: usize,
    ) -> Result<Option<Vec<f32>>> {
        match (alpha, self.alpha_upsampler) {
            (Some(alpha), AlphaUpsampler::RealEsrgan) => Ok(Some(
                self.upscale_alpha(alpha)
                    .into_data_async()
                    .await?
                    .try_to_vec::<f32>()?,
            )),
            (Some(alpha), AlphaUpsampler::Linear) => {
                let src = alpha.clone().into_data_async().await?.try_to_vec::<f32>()?;
                Ok(Some(resize_bilinear(
                    &src,
                    layout.width as usize,
                    layout.height as usize,
                    w_out,
                    h_out,
                )))
            }
            (None, _) => Ok(None),
        }
    }

    fn finish(
        &self,
        layout: &Layout,
        values: &[f32],
        alpha: Option<&[f32]>,
        (w_out, h_out): (usize, usize),
        outscale: Option<f64>,
    ) -> Result<image::DynamicImage> {
        let rgb_flat = chw_to_hwc(values, h_out, w_out);
        let mut out = build_image(
            &rgb_flat,
            alpha,
            w_out,
            h_out,
            layout.sixteen_bit,
            layout.is_luma,
        )?;

        if let Some(outscale) = outscale
            && (outscale - self.scale() as f64).abs() > f64::EPSILON
            && outscale > 0.0
        {
            let nw = (layout.width as f64 * outscale).round() as u32;
            let nh = (layout.height as f64 * outscale).round() as u32;
            out = out.resize_exact(nw.max(1), nh.max(1), image::imageops::FilterType::Lanczos3);
        }
        Ok(out)
    }

    fn image_to_tensor(&self, image: &image::DynamicImage, sixteen_bit: bool) -> Tensor<4> {
        let (w, h) = (image.width() as usize, image.height() as usize);
        let n = w * h;
        let mut data = vec![0f32; 3 * n];
        if sixteen_bit {
            for (i, pixel) in image.to_rgb16().pixels().enumerate() {
                for c in 0..3 {
                    data[c * n + i] = pixel.0[c] as f32 / 65535.0;
                }
            }
        } else {
            for (i, pixel) in image.to_rgb8().pixels().enumerate() {
                for c in 0..3 {
                    data[c * n + i] = pixel.0[c] as f32 / 255.0;
                }
            }
        }
        Tensor::from_data(
            burn::tensor::TensorData::new(data, [1, 3, h, w]),
            &self.device,
        )
    }

    /// Run the network, applying pre-padding and tiling like `RealESRGANer`.
    fn run(&self, image: Tensor<4>) -> Tensor<4> {
        let scale = self.scale();
        let mut img = image;

        if self.pre_pad != 0 {
            img = reflect_pad_bottom_right(img, self.pre_pad, self.pre_pad);
        }

        // `RealESRGANer` only forces divisibility for x2/x1 networks.
        let mod_scale = match scale {
            1 => Some(4),
            2 => Some(2),
            _ => None,
        };
        let (mut mod_pad_h, mut mod_pad_w) = (0, 0);
        if let Some(mod_scale) = mod_scale {
            let [_, _, h, w] = img.dims();
            if h % mod_scale != 0 {
                mod_pad_h = mod_scale - h % mod_scale;
            }
            if w % mod_scale != 0 {
                mod_pad_w = mod_scale - w % mod_scale;
            }
            img = reflect_pad_bottom_right(img, mod_pad_h, mod_pad_w);
        }

        let mut output = if self.tile > 0 {
            self.tile_process(&img)
        } else {
            self.model.forward(img)
        };

        if mod_scale.is_some() {
            let [b, c, h, w] = output.dims();
            output = output.slice([
                0..b,
                0..c,
                0..h - mod_pad_h * scale,
                0..w - mod_pad_w * scale,
            ]);
        }
        if self.pre_pad != 0 {
            let [b, c, h, w] = output.dims();
            output = output.slice([
                0..b,
                0..c,
                0..h - self.pre_pad * scale,
                0..w - self.pre_pad * scale,
            ]);
        }
        output
    }

    fn tile_process(&self, img: &Tensor<4>) -> Tensor<4> {
        let scale = self.scale();
        let [batch, channels, height, width] = img.dims();
        let tile = self.tile;
        let tiles_x = width.div_ceil(tile);
        let tiles_y = height.div_ceil(tile);
        let device = img.device();
        let mut output = Tensor::zeros([batch, channels, height * scale, width * scale], &device);

        for ty in 0..tiles_y {
            for tx in 0..tiles_x {
                let ofs_x = tx * tile;
                let ofs_y = ty * tile;
                let input_end_x = (ofs_x + tile).min(width);
                let input_end_y = (ofs_y + tile).min(height);
                let pad_start_x = ofs_x.saturating_sub(self.tile_pad);
                let pad_start_y = ofs_y.saturating_sub(self.tile_pad);
                let pad_end_x = (input_end_x + self.tile_pad).min(width);
                let pad_end_y = (input_end_y + self.tile_pad).min(height);

                let tile_w = input_end_x - ofs_x;
                let tile_h = input_end_y - ofs_y;

                let input_tile = img.clone().slice([
                    0..batch,
                    0..channels,
                    pad_start_y..pad_end_y,
                    pad_start_x..pad_end_x,
                ]);
                let output_tile = self.model.forward(input_tile);

                let crop_x = (ofs_x - pad_start_x) * scale;
                let crop_y = (ofs_y - pad_start_y) * scale;
                let cropped = output_tile.slice([
                    0..batch,
                    0..channels,
                    crop_y..crop_y + tile_h * scale,
                    crop_x..crop_x + tile_w * scale,
                ]);

                output = output.slice_assign(
                    [
                        0..batch,
                        0..channels,
                        ofs_y * scale..input_end_y * scale,
                        ofs_x * scale..input_end_x * scale,
                    ],
                    cropped,
                );
            }
        }
        output
    }
}

fn is_16_bit(image: &image::DynamicImage) -> bool {
    matches!(
        image,
        image::DynamicImage::ImageLuma16(_)
            | image::DynamicImage::ImageLumaA16(_)
            | image::DynamicImage::ImageRgb16(_)
            | image::DynamicImage::ImageRgba16(_)
    )
}

/// `[c][h][w]` -> `[h][w][c]`
fn chw_to_hwc(values: &[f32], height: usize, width: usize) -> Vec<f32> {
    let n = height * width;
    let mut out = Vec::with_capacity(n * 3);
    for i in 0..n {
        out.push(values[i]);
        out.push(values[n + i]);
        out.push(values[2 * n + i]);
    }
    out
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_lines)] // one match arm per image variant, sharing the checks above
fn build_image(
    rgb: &[f32],
    alpha: Option<&[f32]>,
    width: usize,
    height: usize,
    sixteen_bit: bool,
    is_luma: bool,
) -> Result<image::DynamicImage> {
    use image::{DynamicImage, GrayImage, ImageBuffer, Luma, LumaA, Rgb, Rgba};

    // The reference clamps every channel before converting to luma.
    let luma = |p: &[f32]| {
        0.299 * p[0].clamp(0.0, 1.0) + 0.587 * p[1].clamp(0.0, 1.0) + 0.114 * p[2].clamp(0.0, 1.0)
    };
    let quantize8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    let quantize16 = |v: f32| (v.clamp(0.0, 1.0) * 65535.0).round() as u16;

    let n = width * height;
    if rgb.len() < n * 3 {
        anyhow::bail!(
            "model output is too small: {} floats for a {width}x{height} RGB image",
            rgb.len()
        );
    }
    if let Some(a) = alpha
        && a.len() != n
    {
        anyhow::bail!(
            "alpha map has the wrong size: {} values for a {width}x{height} image",
            a.len()
        );
    }

    let img = if sixteen_bit {
        if is_luma {
            if let Some(a) = alpha {
                let data: Vec<u16> = (0..n)
                    .flat_map(|i| [quantize16(luma(&rgb[i * 3..i * 3 + 3])), quantize16(a[i])])
                    .collect();
                DynamicImage::ImageLumaA16(
                    ImageBuffer::<LumaA<u16>, _>::from_raw(width as u32, height as u32, data)
                        .expect("buffer size is checked"),
                )
            } else {
                let data: Vec<u16> = (0..n)
                    .map(|i| quantize16(luma(&rgb[i * 3..i * 3 + 3])))
                    .collect();
                DynamicImage::ImageLuma16(
                    ImageBuffer::<Luma<u16>, _>::from_raw(width as u32, height as u32, data)
                        .expect("buffer size is checked"),
                )
            }
        } else if let Some(a) = alpha {
            let data: Vec<u16> = (0..n)
                .flat_map(|i| {
                    [
                        quantize16(rgb[i * 3]),
                        quantize16(rgb[i * 3 + 1]),
                        quantize16(rgb[i * 3 + 2]),
                        quantize16(a[i]),
                    ]
                })
                .collect();
            DynamicImage::ImageRgba16(
                ImageBuffer::<Rgba<u16>, _>::from_raw(width as u32, height as u32, data)
                    .expect("buffer size is checked"),
            )
        } else {
            let data: Vec<u16> = rgb.iter().take(n * 3).map(|v| quantize16(*v)).collect();
            DynamicImage::ImageRgb16(
                ImageBuffer::<Rgb<u16>, _>::from_raw(width as u32, height as u32, data)
                    .expect("buffer size is checked"),
            )
        }
    } else if is_luma {
        if let Some(a) = alpha {
            let data: Vec<u8> = (0..n)
                .flat_map(|i| [quantize8(luma(&rgb[i * 3..i * 3 + 3])), quantize8(a[i])])
                .collect();
            DynamicImage::ImageLumaA8(
                ImageBuffer::<LumaA<u8>, _>::from_raw(width as u32, height as u32, data)
                    .expect("buffer size is checked"),
            )
        } else {
            let data: Vec<u8> = (0..n)
                .map(|i| quantize8(luma(&rgb[i * 3..i * 3 + 3])))
                .collect();
            DynamicImage::ImageLuma8(
                GrayImage::from_raw(width as u32, height as u32, data)
                    .expect("buffer size is checked"),
            )
        }
    } else if let Some(a) = alpha {
        let data: Vec<u8> = (0..n)
            .flat_map(|i| {
                [
                    quantize8(rgb[i * 3]),
                    quantize8(rgb[i * 3 + 1]),
                    quantize8(rgb[i * 3 + 2]),
                    quantize8(a[i]),
                ]
            })
            .collect();
        DynamicImage::ImageRgba8(
            ImageBuffer::<Rgba<u8>, _>::from_raw(width as u32, height as u32, data)
                .expect("buffer size is checked"),
        )
    } else {
        let data: Vec<u8> = rgb.iter().take(n * 3).map(|v| quantize8(*v)).collect();
        DynamicImage::ImageRgb8(
            ImageBuffer::<Rgb<u8>, _>::from_raw(width as u32, height as u32, data)
                .expect("buffer size is checked"),
        )
    };
    Ok(img)
}

/// Bilinear resize of a single-channel image with half-pixel centers
/// (the `align_corners=False` convention used by `PyTorch` and `OpenCV`).
fn resize_bilinear(src: &[f32], w: usize, h: usize, nw: usize, nh: usize) -> Vec<f32> {
    let mut out = vec![0f32; nw * nh];
    if w == 0 || h == 0 || nw == 0 || nh == 0 {
        return out;
    }
    let scale_x = w as f32 / nw as f32;
    let scale_y = h as f32 / nh as f32;
    for y in 0..nh {
        let fy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (h - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(h - 1);
        let wy = fy - y0 as f32;
        for x in 0..nw {
            let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (w - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(w - 1);
            let wx = fx - x0 as f32;
            let top = src[y0 * w + x0] * (1.0 - wx) + src[y0 * w + x1] * wx;
            let bottom = src[y1 * w + x0] * (1.0 - wx) + src[y1 * w + x1] * wx;
            out[y * nw + x] = top * (1.0 - wy) + bottom * wy;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_images_stay_untiled_by_default() {
        assert_eq!(auto_tile(400, 400, 0), 0);
        assert_eq!(auto_tile(512, 512, 0), 0);
    }

    #[test]
    fn large_images_get_tiles() {
        assert_eq!(auto_tile(1280, 720, 0), AUTO_TILE);
        assert_eq!(auto_tile(513, 512, 0), AUTO_TILE);
    }

    #[test]
    fn an_explicit_tile_is_respected() {
        assert_eq!(auto_tile(4000, 4000, 128), 128);
        assert_eq!(auto_tile(400, 400, 320), 320);
    }
}
