//! Numerical parity tests for the ported network.
//!
//! The golden values were produced by the reference `PyTorch` implementation
//! (see `scripts/reference.py`).
//!
//! The tests are skipped when the checkpoint is not available locally.

#![allow(clippy::cast_precision_loss)] // small fixture values and pixel counts

use burn::tensor::{Device, Tensor, TensorData};
use maizou::{Model, Upscaler};
use std::path::Path;

// Checkpoints live at the workspace root.
const WEIGHTS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../models/realesr-general-x4v3.pth"
);

fn weights_available() -> bool {
    if Path::new(WEIGHTS).exists() {
        true
    } else {
        eprintln!("skipping test: {WEIGHTS} not found");
        false
    }
}

#[test]
fn matches_pytorch_on_a_tiny_input() -> anyhow::Result<()> {
    if !weights_available() {
        return Ok(());
    }
    let device = Device::flex();
    let model = Model::load(WEIGHTS, &device)?;

    let (h, w) = (6usize, 5usize);
    let n = h * w;
    let mut data = vec![0f32; 3 * n];
    for c in 0..3 {
        for y in 0..h {
            for x in 0..w {
                data[c * n + y * w + x] = ((c * 7 + y * 3 + x) % 17) as f32 / 17.0;
            }
        }
    }
    let x = Tensor::<4>::from_data(TensorData::new(data, [1, 3, h, w]), &device);
    let out = model.forward(x);
    assert_eq!(out.dims(), [1, 3, 24, 20]);

    let values = out.into_data().try_to_vec::<f32>()?;
    let index = |c: usize, y: usize, x: usize| c * 24 * 20 + y * 20 + x;

    let expected_c0_y0 = [
        0.052_348_3,
        0.062_428_71,
        0.097_068_7,
        0.099_635_71,
        0.114_339_92,
        0.084_742_53,
        0.085_776_67,
        0.104_150_16,
    ];
    for (x, want) in expected_c0_y0.into_iter().enumerate() {
        let got = values[index(0, 0, x)];
        assert!((got - want).abs() < 1e-5, "c0 row 0 x {x}: {got} vs {want}");
    }
    let expected_c1_y10 = [
        0.871_368,
        0.921_094_66,
        0.919_211_15,
        0.920_246_6,
        0.909_986_14,
        0.836_149,
        0.816_608_2,
        0.825_468_24,
    ];
    for (x, want) in expected_c1_y10.into_iter().enumerate() {
        let got = values[index(1, 10, x)];
        assert!(
            (got - want).abs() < 1e-5,
            "c1 row 10 x {x}: {got} vs {want}"
        );
    }
    Ok(())
}

#[test]
#[allow(clippy::many_single_char_names)] // pixel coordinates
fn tiled_inference_matches_untiled() -> anyhow::Result<()> {
    if !weights_available() {
        return Ok(());
    }
    let device = Device::flex();
    let model = Model::load(WEIGHTS, &device)?;
    let once = Upscaler::new(model.clone(), device.clone());
    let tiled = Upscaler::new(model, device).with_tiling(12, 8);

    let (w, h) = (24u32, 20u32);
    let mut buf = image::RgbImage::new(w, h);
    for (x, y, px) in buf.enumerate_pixels_mut() {
        *px = image::Rgb([
            u8::try_from((x * 7 + y * 3) % 256).expect("modulo 256 fits in u8"),
            u8::try_from((x * 3 + y * 11) % 256).expect("modulo 256 fits in u8"),
            u8::try_from((x * 13 + y * 5) % 256).expect("modulo 256 fits in u8"),
        ]);
    }
    let img = image::DynamicImage::ImageRgb8(buf);

    let a = once.enhance(&img, None)?;
    let b = tiled.enhance(&img, None)?;
    assert_eq!(a.width(), w * 4);
    assert_eq!(a.height(), h * 4);
    assert_eq!((a.width(), a.height()), (b.width(), b.height()));

    let a = a.to_rgb8();
    let b = b.to_rgb8();
    let mut max_diff = 0i32;
    let mut sum = 0i64;
    for (pa, pb) in a.pixels().zip(b.pixels()) {
        for c in 0..3 {
            let d = (i32::from(pa.0[c]) - i32::from(pb.0[c])).abs();
            max_diff = max_diff.max(d);
            sum += i64::from(d);
        }
    }
    let mean = sum as f64 / (a.pixels().len() * 3) as f64;
    eprintln!("tiled vs untiled: max diff {max_diff}, mean {mean:.4}");
    assert!(mean < 0.5, "mean difference too large: {mean}");
    Ok(())
}
