//! Inference benchmarks for the flex and wgpu backends.
//!
//! Run with `cargo bench -p maizou --bench inference` (inside `nix develop`
//! for wgpu). Filter by backend with `cargo bench -p maizou --bench
//! inference -- srvgg/wgpu`.

use std::hint::black_box;
use std::path::Path;
use std::time::Duration;

#[cfg(feature = "wgpu")]
use burn::tensor::DeviceKind;
use burn::tensor::{Device, Tensor, TensorData};
use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use maizou::{Model, Upscaler};

// Models and assets live at the workspace root.
const MODEL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../models/realesr-general-x4v3.pth"
);
const IMAGE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/maimai.png");

#[allow(clippy::vec_init_then_push)] // each backend is behind a cfg
fn devices() -> Vec<(&'static str, Device)> {
    #[allow(unused_mut)]
    let mut devices = Vec::new();
    #[cfg(feature = "flex")]
    devices.push(("flex", Device::flex()));
    #[cfg(feature = "wgpu")]
    devices.push(("wgpu", Device::wgpu(DeviceKind::DefaultDevice)));
    devices
}

fn image_tensor(image: &image::DynamicImage, device: &Device) -> Tensor<4> {
    let (w, h) = (image.width() as usize, image.height() as usize);
    let n = w * h;
    let mut data = vec![0f32; 3 * n];
    for (i, pixel) in image.to_rgb8().pixels().enumerate() {
        for c in 0..3 {
            data[c * n + i] = f32::from(pixel.0[c]) / 255.0;
        }
    }
    Tensor::from_data(TensorData::new(data, [1, 3, h, w]), device)
}

fn inference(c: &mut Criterion) {
    if !Path::new(MODEL).exists() {
        eprintln!("skipping benchmarks: {MODEL} not found");
        return;
    }
    if !Path::new(IMAGE).exists() {
        eprintln!("skipping benchmarks: {IMAGE} not found");
        return;
    }
    let image = image::open(IMAGE).expect("failed to open the benchmark image");
    let elements = u64::from(image.width()) * u64::from(image.height());

    for (device_name, device) in devices() {
        eprintln!("benchmarking the {device_name} backend");

        let model = Model::load(MODEL, &device).expect("failed to load the model");
        let input = image_tensor(&image, &device);

        // Full-precision CPU inference is ~7x slower than wgpu here.
        let (samples, measurement, warmup) = if device_name == "flex" {
            (10, 30.0, 5.0)
        } else {
            (20, 10.0, 3.0)
        };

        let mut group = c.benchmark_group(format!("srvgg/{device_name}"));
        group
            .sample_size(samples)
            .measurement_time(Duration::from_secs_f64(measurement))
            .warm_up_time(Duration::from_secs_f64(warmup))
            .throughput(Throughput::Elements(elements));

        group.bench_function("forward_400x400", |b| {
            b.iter(|| {
                let output = model.forward(input.clone());
                // Force the scheduler to finish so GPU time is included.
                black_box(output.into_data());
            });
        });

        let upscaler = Upscaler::new(model.clone(), device.clone());
        group.bench_function("enhance_400x400", |b| {
            b.iter(|| black_box(upscaler.enhance(&image, None).unwrap()));
        });

        let tiled = Upscaler::new(model.clone(), device.clone()).with_tiling(128, 10);
        group.bench_function("enhance_400x400_tile128", |b| {
            b.iter(|| black_box(tiled.enhance(&image, None).unwrap()));
        });

        group.finish();
    }
}

criterion_group!(benches, inference);
criterion_main!(benches);
