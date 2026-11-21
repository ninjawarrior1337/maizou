//! WebAssembly bindings for `maizou`, for the Solid front-end.
//!
//! The module is compiled for `wasm32-unknown-unknown` and talks to the
//! browser's WebGPU API through Burn's wgpu backend. The front-end loads a
//! `.safetensors` checkpoint once and then sends encoded image bytes through
//! [`WebUpscaler::upscale`].

#![cfg(target_arch = "wasm32")]

#[cfg(feature = "webgpu")]
use std::cell::RefCell;

use anyhow::{Context, Result, bail};
use burn::tensor::Device;
#[cfg(feature = "webgpu")]
use burn::tensor::DeviceKind;
#[cfg(feature = "webgpu")]
use burn::tensor::wgpu::WgpuBackend;
use image::ImageFormat;
use maizou::Upscaler;
use wasm_bindgen::prelude::*;

/// Overlap between tiles, in pixels (matches the CLI and desktop UI).
const TILE_PAD: usize = 10;

/// `realesr-general-x4v3` converted to `.safetensors` and embedded in the
/// module, so the browser front-end starts with a working checkpoint.
///
/// Keep this a `static`: turning it into a `const` made the linker emit the
/// 4.9 MB byte array twice in the wasm data section.
static DEFAULT_MODEL: &[u8] = include_bytes!("../assets/realesr-general-x4v3.safetensors");

/// `anyhow::Error` is not a `std::error::Error` on this target, so conversion
/// to a JavaScript exception is explicit.
#[allow(clippy::needless_pass_by_value)] // used directly as a `map_err` function
fn js(error: anyhow::Error) -> JsError {
    JsError::new(&format!("{error:#}"))
}

/// Install a panic hook that reports Rust panics through `console.error`.
#[wasm_bindgen(start)]
pub fn start() {
    console_error_panic_hook::set_once();
}

/// The inference backend selected by the front-end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backend {
    WebGpu,
    Flex,
}

impl Backend {
    fn parse(value: &str) -> Result<Self> {
        match value.to_ascii_lowercase().as_str() {
            "webgpu" | "gpu" => Ok(Self::WebGpu),
            "flex" | "cpu" => Ok(Self::Flex),
            other => bail!("unknown backend `{other}`; expected `webgpu` or `flex`"),
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::WebGpu => "webgpu",
            Self::Flex => "flex",
        }
    }
}

/// A Real-ESRGAN model resident on a browser device (WebGPU or CPU).
#[wasm_bindgen]
#[derive(Debug)]
pub struct WebUpscaler {
    inner: Upscaler,
    backend: Backend,
}

#[wasm_bindgen]
impl WebUpscaler {
    /// Load a `.safetensors` checkpoint on `backend` (`webgpu` or `flex`).
    ///
    /// The WebGPU device is initialized once and reused by later loads,
    /// because the wgpu runtime rejects re-configuring an already initialized
    /// device. The `flex` fallback is a single-threaded CPU backend for
    /// browsers without WebGPU.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend is unknown, the device cannot be
    /// initialized, or the checkpoint cannot be parsed.
    pub async fn load(model: Vec<u8>, backend: String) -> Result<WebUpscaler, JsError> {
        Self::load_bytes(&model, &backend).await
    }

    /// Load the built-in `realesr-general-x4v3` checkpoint on `backend`.
    ///
    /// The weights are compiled into the wasm module, so no file is fetched
    /// and no checkout needs to be selected first.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend is unknown, the device cannot be
    /// initialized, or the embedded checkpoint cannot be parsed.
    #[wasm_bindgen(js_name = loadDefault)]
    pub async fn load_default(backend: String) -> Result<WebUpscaler, JsError> {
        Self::load_bytes(DEFAULT_MODEL, &backend).await
    }

    async fn load_bytes(model: &[u8], backend: &str) -> Result<WebUpscaler, JsError> {
        let backend = Backend::parse(backend).map_err(js)?;
        let device = device_for(backend).await.map_err(js)?;
        let model = maizou::Model::from_bytes(model, &device)
            .context("failed to load the checkpoint")
            .map_err(js)?;
        Ok(Self {
            inner: Upscaler::new(model, device),
            backend,
        })
    }

    /// The backend the checkpoint was loaded on.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn backend(&self) -> String {
        self.backend.label().to_string()
    }

    /// The network's native upscaling factor (2, 4, ...).
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn scale(&self) -> usize {
        self.inner.scale()
    }

    /// `SRVGGNetCompact` or `RRDBNet`.
    #[wasm_bindgen(getter, js_name = archName)]
    #[must_use]
    pub fn arch_name(&self) -> String {
        self.inner.model().arch_name().to_string()
    }

    /// Number of weights in the checkpoint.
    #[wasm_bindgen(getter, js_name = numParameters)]
    #[must_use]
    pub fn num_parameters(&self) -> usize {
        self.inner.model().num_parameters()
    }

    /// Upscale an encoded image (PNG, JPEG, WebP, BMP or TIFF) to PNG.
    ///
    /// `tile` of 0 keeps small frames untiled and tiles large ones
    /// automatically. `outscale` resizes the network output afterwards; pass
    /// `undefined`/`null` to keep the native scale.
    ///
    /// # Errors
    ///
    /// Returns an error if the image cannot be decoded or inference fails.
    pub async fn upscale(
        &mut self,
        image: Vec<u8>,
        tile: usize,
        outscale: Option<f64>,
    ) -> Result<Vec<u8>, JsError> {
        let image = image::load_from_memory(&image)
            .context("failed to decode the image")
            .map_err(js)?;
        let tile = maizou::auto_tile(image.width(), image.height(), tile);
        self.inner.set_tiling(tile, TILE_PAD);

        let output = self
            .inner
            .enhance_async(&image, outscale)
            .await
            .context("inference failed")
            .map_err(js)?;
        // Return pooled GPU pages to the browser instead of keeping the peak
        // activation footprint reserved for the life of the model.
        self.inner.memory_cleanup();

        let mut png = Vec::new();
        output
            .write_to(&mut std::io::Cursor::new(&mut png), ImageFormat::Png)
            .context("failed to encode the result as PNG")
            .map_err(js)?;
        Ok(png)
    }
}

/// Create or reuse the device for a backend.
async fn device_for(backend: Backend) -> Result<Device> {
    match backend {
        Backend::WebGpu => {
            #[cfg(feature = "webgpu")]
            {
                webgpu_device().await
            }
            #[cfg(not(feature = "webgpu"))]
            {
                bail!("this build has no WebGPU backend; rebuild with `--features webgpu`")
            }
        }
        Backend::Flex => {
            #[cfg(feature = "flex")]
            {
                Ok(Device::flex())
            }
            #[cfg(not(feature = "flex"))]
            {
                bail!("this build has no CPU backend; rebuild with `--features flex`")
            }
        }
    }
}

#[cfg(feature = "webgpu")]
thread_local! {
    static DEVICE: RefCell<Option<Device>> = const { RefCell::new(None) };
}

/// The process-wide WebGPU device, initialized on first use.
#[cfg(feature = "webgpu")]
async fn webgpu_device() -> Result<Device> {
    if let Some(device) = DEVICE.with(|slot| slot.borrow().clone()) {
        return Ok(device);
    }
    let device = Device::wgpu_options()
        .device_kind(DeviceKind::DefaultDevice)
        .graphics_api(WgpuBackend::WebGpu)
        .tasks_max(16)
        .init_async()
        .await
        .context("failed to initialize the WebGPU device")?;
    DEVICE.with(|slot| *slot.borrow_mut() = Some(device.clone()));
    Ok(device)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_pad_matches_the_native_front_ends() {
        assert_eq!(TILE_PAD, 10);
    }
}
