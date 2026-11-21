//! Burn backends, model state and the background inference jobs.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context as _, Result};
use burn::tensor::Device;
#[cfg(feature = "wgpu")]
use burn::tensor::DeviceKind;
use gpui_kit::{Image as GpuiImage, ImageFormat, prelude::*};
use maizou::{Model, Upscaler};

use crate::app::MaizouApp;

/// Overlap between tiles, in pixels.
pub(crate) const TILE_PAD: usize = 10;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum DeviceChoice {
    Wgpu,
    Flex,
}

impl DeviceChoice {
    /// The backends compiled into this binary, in preference order.
    pub(crate) fn all() -> impl Iterator<Item = Self> {
        [
            cfg!(feature = "wgpu").then_some(Self::Wgpu),
            cfg!(feature = "flex").then_some(Self::Flex),
        ]
        .into_iter()
        .flatten()
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Wgpu => "GPU",
            Self::Flex => "CPU",
        }
    }

    pub(crate) fn tooltip(self) -> &'static str {
        match self {
            Self::Wgpu => "wgpu GPU backend",
            Self::Flex => "Portable SIMD CPU backend",
        }
    }

    fn build(self) -> Option<Device> {
        #[allow(unreachable_patterns)]
        match self {
            #[cfg(feature = "wgpu")]
            Self::Wgpu => Some(Device::wgpu(DeviceKind::DefaultDevice)),
            #[cfg(feature = "flex")]
            Self::Flex => Some(Device::flex()),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ScaleChoice {
    Native,
    X2,
    X3,
    X4,
}

impl ScaleChoice {
    pub(crate) const ALL: [Self; 4] = [Self::Native, Self::X2, Self::X3, Self::X4];

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Native => "Auto",
            Self::X2 => "2×",
            Self::X3 => "3×",
            Self::X4 => "4×",
        }
    }

    /// `None` keeps the network's native scale.
    fn outscale(self) -> Option<f64> {
        match self {
            Self::Native => None,
            Self::X2 => Some(2.0),
            Self::X3 => Some(3.0),
            Self::X4 => Some(4.0),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Job {
    LoadModel,
    Upscale,
    DownloadModel,
}

/// A model kept resident between runs.
pub(crate) struct LoadedModel {
    path: PathBuf,
    device: DeviceChoice,
    pub(crate) info: ModelInfo,
    upscaler: Upscaler,
}

impl LoadedModel {
    pub(crate) fn params_label(&self) -> String {
        format_params(self.info.params)
    }

    pub(crate) fn is_resident_for(&self, path: &Path, device: DeviceChoice) -> bool {
        self.path == path && self.device == device
    }

    pub(crate) fn into_upscaler(self) -> Upscaler {
        self.upscaler
    }
}

pub(crate) struct ModelInfo {
    pub(crate) kind: &'static str,
    pub(crate) scale: usize,
    params: usize,
}

impl ModelInfo {
    fn new(upscaler: &Upscaler) -> Self {
        let model = upscaler.model();
        let kind = match model {
            Model::Srvgg(_) => "SRVGGNetCompact",
            Model::Rrdb(_) => "RRDBNet",
        };
        Self {
            kind,
            scale: model.upscale(),
            params: model.num_parameters(),
        }
    }

    fn params_label(&self) -> String {
        format_params(self.params)
    }
}

#[allow(clippy::cast_precision_loss)] // display only
fn format_params(params: usize) -> String {
    if params >= 1_000_000 {
        format!("{:.1}M params", params as f64 / 1_000_000.0)
    } else {
        format!("{:.0}K params", params as f64 / 1_000.0)
    }
}

/// An upscaled image, encoded as PNG so the preview and *Save* share one buffer.
pub(crate) struct UpscaledImage {
    pub(crate) image: Arc<GpuiImage>,
    pub(crate) dims: (u32, u32),
    pub(crate) stem: String,
}

impl MaizouApp {
    pub(crate) fn begin_load_model(&mut self, cx: &mut Context<'_, Self>) {
        if self.busy() {
            return;
        }
        let path: PathBuf = self.model_path().read(cx).value().to_string().into();
        let device = self.settings().device;

        self.begin_job(Job::LoadModel, "Loading checkpoint…", cx);

        let task_path = path.clone();
        let task = cx.background_spawn(async move {
            let upscaler = load_upscaler(&task_path, device)?;
            let info = ModelInfo::new(&upscaler);
            Ok::<_, anyhow::Error>((upscaler, info))
        });

        cx.spawn(async move |this, cx| {
            let outcome = task.await;
            this.update(cx, |this, cx| match outcome {
                Ok((upscaler, info)) => {
                    let status = format!(
                        "Loaded {} · native x{} · {}",
                        info.kind,
                        info.scale,
                        info.params_label()
                    );
                    let model = LoadedModel {
                        path,
                        device,
                        info,
                        upscaler,
                    };
                    this.model_loaded(model, status, cx);
                }
                Err(err) => this.job_failed(format!("Could not load model: {err:#}"), cx),
            })
            .ok();
        })
        .detach();
    }

    pub(crate) fn begin_upscale(&mut self, cx: &mut Context<'_, Self>) {
        if self.busy() {
            return;
        }
        let Some(image_path) = self.source().map(|source| source.path.clone()) else {
            self.set_status("Drop an image first", cx);
            return;
        };

        // Safety net for large frames: the x4 head needs one buffer proportional
        // to the full frame, so run them tiled even if the switch was turned off.
        let (width, height) = self.source().map_or((0, 0), |source| source.dims);
        if !self.settings.tiling
            && u64::from(width) * u64::from(height) > maizou::SAFE_UNTILED_PIXELS
        {
            self.settings.tiling = true;
            cx.notify();
        }

        let settings = self.settings();
        let device = settings.device;
        let model_path: PathBuf = self.model_path().read(cx).value().to_string().into();
        let outscale = settings.scale.outscale();
        let tile = settings.tiling.then(|| self.tile_size(cx));
        let resident = self.take_resident_upscaler(&model_path, device);

        let stem = image_path.file_stem().map_or_else(
            || "image".to_owned(),
            |stem| stem.to_string_lossy().into_owned(),
        );

        self.begin_job(
            Job::Upscale,
            if resident.is_some() {
                "Upscaling…"
            } else {
                "Loading checkpoint and upscaling…"
            },
            cx,
        );

        let task_model_path = model_path.clone();
        let task = cx.background_spawn(async move {
            let started = Instant::now();
            let upscaler = match resident {
                Some(upscaler) => upscaler,
                None => load_upscaler(&task_model_path, device)?,
            };
            let upscaler = upscaler.with_tiling(tile.unwrap_or(0), TILE_PAD);

            let image = image::open(&image_path)
                .with_context(|| format!("failed to open {}", image_path.display()))?;
            let output = upscaler.enhance(&image, outscale)?;
            // Return pooled pages to the driver instead of keeping the peak
            // activation footprint reserved between runs.
            upscaler.memory_cleanup();

            let dims = (output.width(), output.height());
            let mut bytes = Vec::new();
            output
                .write_to(
                    &mut std::io::Cursor::new(&mut bytes),
                    image::ImageFormat::Png,
                )
                .context("failed to encode the result as PNG")?;

            let info = ModelInfo::new(&upscaler);
            Ok::<_, anyhow::Error>((upscaler, info, bytes, dims, started.elapsed()))
        });

        cx.spawn(async move |this, cx| {
            let outcome = task.await;
            this.update(cx, |this, cx| match outcome {
                Ok((upscaler, info, bytes, dims, elapsed)) => {
                    let status = format!(
                        "Upscaled to {}×{} in {:.1}s",
                        dims.0,
                        dims.1,
                        elapsed.as_secs_f64()
                    );
                    let model = LoadedModel {
                        path: model_path,
                        device,
                        info,
                        upscaler,
                    };
                    let result = UpscaledImage {
                        image: Arc::new(GpuiImage::from_bytes(ImageFormat::Png, bytes)),
                        dims,
                        stem,
                    };
                    this.upscale_finished(model, result, status, cx);
                }
                Err(err) => this.job_failed(format!("Upscaling failed: {err:#}"), cx),
            })
            .ok();
        })
        .detach();
    }
}

fn load_upscaler(path: &Path, device: DeviceChoice) -> Result<Upscaler> {
    let device = device
        .build()
        .context("this build has no inference backend compiled in")?;
    let model =
        Model::load(path, &device).with_context(|| format!("failed to load {}", path.display()))?;
    Ok(Upscaler::new(model, device))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_is_the_preferred_default() {
        assert_eq!(
            DeviceChoice::all().next(),
            Some(DeviceChoice::Wgpu),
            "the default device should be the GPU backend when it is compiled in"
        );
    }
}
