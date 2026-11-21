//! Tensor helpers that are not part of Burn's public API.

use burn::tensor::Tensor;
use burn::tensor::ops::PadMode;

/// `PixelShuffle`, matching `torch.nn.PixelShuffle`.
///
/// Rearranges `(b, c * r^2, h, w)` into `(b, c, h * r, w * r)`.
///
/// # Panics
///
/// Panics if `upscale` is zero or the channel count is not divisible by
/// `upscale^2`.
#[must_use]
pub fn pixel_shuffle(x: Tensor<4>, upscale: usize) -> Tensor<4> {
    let [batch, channels, height, width] = x.dims();
    let scale = upscale;
    assert!(
        scale > 0 && channels % (scale * scale) == 0,
        "pixel_shuffle: {channels} channels are not divisible by upscale^2 ({scale}^2)"
    );
    let out_channels = channels / (scale * scale);
    x.reshape([batch, out_channels, scale, scale, height, width])
        .permute([0, 1, 4, 2, 5, 3])
        .reshape([batch, out_channels, height * scale, width * scale])
}

/// Inverse of [`pixel_shuffle`], matching `torch.nn.functional.pixel_unshuffle`.
///
/// # Panics
///
/// Panics if `downscale` is zero or the spatial size is not divisible by it.
#[must_use]
pub fn pixel_unshuffle(x: Tensor<4>, downscale: usize) -> Tensor<4> {
    let [batch, channels, height, width] = x.dims();
    let scale = downscale;
    assert!(
        scale > 0 && height % scale == 0 && width % scale == 0,
        "pixel_unshuffle: spatial size ({height}, {width}) is not divisible by {scale}"
    );
    let (out_height, out_width) = (height / scale, width / scale);
    x.reshape([batch, channels, out_height, scale, out_width, scale])
        .permute([0, 1, 3, 5, 2, 4])
        .reshape([batch, channels * scale * scale, out_height, out_width])
}

/// Reflect-pad the bottom and right edges of an `NCHW` tensor.
///
/// Mirrors `torch.nn.functional.pad(x, (0, pad_w, 0, pad_h), "reflect")`.
///
/// # Panics
///
/// Panics if either padding is greater than or equal to the corresponding
/// spatial dimension.
#[must_use]
pub fn reflect_pad_bottom_right(x: Tensor<4>, pad_h: usize, pad_w: usize) -> Tensor<4> {
    if pad_h == 0 && pad_w == 0 {
        return x;
    }
    let [_, _, h, w] = x.dims();
    assert!(
        pad_h < h && pad_w < w,
        "reflect padding (h: {pad_h}, w: {pad_w}) must be smaller than the input size ({h}, {w})"
    );
    x.pad((0, pad_w, 0, pad_h), PadMode::Reflect)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Device, Tensor, TensorData};

    #[test]
    fn pixel_shuffle_matches_torch_layout() {
        let device = Device::flex();
        let data: Vec<f32> = (0..12).map(|v| v as f32).collect();
        let x = Tensor::<4>::from_data(TensorData::new(data, [1, 12, 1, 1]), &device);
        let out = pixel_shuffle(x, 2);
        assert_eq!(out.dims(), [1, 3, 2, 2]);
        let values = out.into_data().try_to_vec::<f32>().unwrap();
        assert_eq!(
            values,
            vec![0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11.]
        );
    }

    #[test]
    fn pixel_unshuffle_is_inverse_of_pixel_shuffle() {
        let device = Device::flex();
        let x = Tensor::<4>::from_data(
            TensorData::new((0..72).map(|v| v as f32 / 72.0).collect(), [1, 3, 4, 6]),
            &device,
        );
        let roundtrip = pixel_shuffle(pixel_unshuffle(x.clone(), 2), 2);
        let diff: f32 = (roundtrip - x).abs().max().into_scalar();
        assert!(diff < 1e-6);
    }

    #[test]
    fn reflect_pad_matches_torch() {
        let device = Device::flex();
        let x = Tensor::<4>::from_data(
            TensorData::new(vec![0f32, 1., 2., 3., 4., 5.], [1, 1, 2, 3]),
            &device,
        );
        let out = reflect_pad_bottom_right(x, 1, 2);
        assert_eq!(out.dims(), [1, 1, 3, 5]);
        let values = out.into_data().try_to_vec::<f32>().unwrap();
        assert_eq!(
            values,
            vec![0., 1., 2., 1., 0., 3., 4., 5., 4., 3., 0., 1., 2., 1., 0.]
        );
    }
}
