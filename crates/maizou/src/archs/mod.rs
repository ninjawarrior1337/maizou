//! Real-ESRGAN network architectures and checkpoint loading.
#![allow(clippy::chunks_exact_to_as_chunks)]

pub mod rrdb;
pub mod srvgg;

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail};
use burn::tensor::{Device, Shape, Tensor, TensorData};
use half::{bf16, f16};
use pytorch_reader::{DType as PthDType, PytorchReader};
use safetensors::Dtype as StDType;

pub use rrdb::RrdbNet;
pub use srvgg::{ActKind, SrvggNetCompact};

/// A single tensor from a checkpoint, kept in host memory.
#[derive(Debug)]
pub struct Weight {
    pub values: Vec<f32>,
    pub shape: Vec<usize>,
}

/// A checkpoint's tensors, independent of any device.
#[derive(Debug, Default)]
pub struct StateDict {
    tensors: HashMap<String, Weight>,
}

impl StateDict {
    /// Load a `PyTorch` `.pth`/`.pt` checkpoint, or a `.safetensors` file.
    ///
    /// `PyTorch` releases wrap the state dict in `{"params_ema": ...}` or
    /// `{"params": ...}`; both are handled.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read, is not a supported
    /// checkpoint, or contains no tensors.
    pub fn load(path: &Path) -> Result<Self> {
        let is_safetensors = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"));
        let state = if is_safetensors {
            Self::from_safetensors(path)?
        } else {
            Self::from_pth(path)?
        };
        if state.tensors.is_empty() {
            bail!("{} does not contain any tensors", path.display());
        }
        Ok(state)
    }

    /// Load a checkpoint held in memory.
    ///
    /// Only `.safetensors` can be read this way: `PyTorch` `.pth` files are ZIP
    /// archives whose tensor data is addressed through a file handle, so they
    /// need [`StateDict::load`] with a real path.
    ///
    /// # Errors
    ///
    /// Returns an error if the bytes are a `PyTorch` archive (which needs a file
    /// path) or if the in-memory safetensors data cannot be parsed.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.starts_with(b"PK\x03\x04") {
            bail!(
                "this is a PyTorch .pth checkpoint, which needs a filesystem; \
                 convert it to .safetensors with `maizou convert` before loading it in the browser"
            );
        }
        Self::from_safetensors_bytes(bytes)
    }

    /// Load a `.safetensors` checkpoint from memory.
    ///
    /// # Errors
    ///
    /// Returns an error if the bytes cannot be parsed as safetensors.
    pub fn from_safetensors_bytes(bytes: &[u8]) -> Result<Self> {
        let file = safetensors::SafeTensors::deserialize(bytes)
            .context("failed to parse the safetensors checkpoint")?;
        Self::from_safetensors_view(&file)
    }

    fn from_pth(path: &Path) -> Result<Self> {
        let reader = PytorchReader::with_top_level_key(path, "params_ema")
            .or_else(|_| PytorchReader::with_top_level_key(path, "params"))
            .or_else(|_| PytorchReader::new(path))
            .with_context(|| format!("failed to read {}", path.display()))?;

        let mut tensors = HashMap::with_capacity(reader.len());
        for (name, tensor) in reader.tensors() {
            let bytes = tensor
                .read()
                .with_context(|| format!("failed to read tensor {name}"))?;
            let values = decode_pth(tensor.dtype(), &bytes)
                .with_context(|| format!("unsupported tensor {name}"))?;
            tensors.insert(
                name.clone(),
                Weight {
                    values,
                    shape: tensor.shape().to_vec(),
                },
            );
        }
        Ok(Self { tensors })
    }

    fn from_safetensors(path: &Path) -> Result<Self> {
        let bytes =
            std::fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
        let file = safetensors::SafeTensors::deserialize(&bytes)
            .with_context(|| format!("failed to parse {}", path.display()))?;
        Self::from_safetensors_view(&file)
    }

    fn from_safetensors_view(file: &safetensors::SafeTensors<'_>) -> Result<Self> {
        let strip = |name: &str| -> String {
            ["params_ema.", "params."]
                .iter()
                .find_map(|p| name.strip_prefix(p))
                .unwrap_or(name)
                .to_string()
        };
        let mut tensors = HashMap::with_capacity(file.len());
        for (name, view) in file.tensors() {
            let values = decode_safetensors(view.dtype(), view.data())
                .with_context(|| format!("unsupported tensor {name}"))?;
            tensors.insert(
                strip(&name),
                Weight {
                    values,
                    shape: view.shape().to_vec(),
                },
            );
        }
        Ok(Self { tensors })
    }

    /// Write the checkpoint as a `.safetensors` file.
    ///
    /// This is what makes a `PyTorch` release usable in the browser, where only
    /// an in-memory `.safetensors` file can be parsed.
    ///
    /// # Errors
    ///
    /// Returns an error if a tensor cannot be described for serialization or
    /// if the output file cannot be written.
    pub fn save_safetensors(&self, path: &Path) -> Result<()> {
        let owned: Vec<(String, Vec<u8>, Vec<usize>)> = self
            .tensors
            .iter()
            .map(|(name, weight)| {
                let bytes = weight
                    .values
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect();
                (name.clone(), bytes, weight.shape.clone())
            })
            .collect();
        let views = owned
            .iter()
            .map(|(name, bytes, shape)| {
                safetensors::tensor::TensorView::new(StDType::F32, shape.clone(), bytes)
                    .map(|view| (name.clone(), view))
                    .with_context(|| format!("failed to convert tensor {name}"))
            })
            .collect::<Result<Vec<_>>>()?;
        let bytes = safetensors::serialize(views, None)
            .context("failed to serialize the safetensors checkpoint")?;
        std::fs::write(path, bytes)
            .with_context(|| format!("failed to write {}", path.display()))?;
        Ok(())
    }

    #[must_use]
    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.tensors.get(name).map(|w| w.shape.as_slice())
    }

    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    #[must_use]
    pub fn num_parameters(&self) -> usize {
        self.tensors.values().map(|w| w.values.len()).sum()
    }

    /// Move a tensor onto `dev` with the given rank.
    ///
    /// # Errors
    ///
    /// Returns an error if the tensor is missing from the checkpoint or does
    /// not have rank `D`.
    pub fn tensor<const D: usize>(&mut self, name: &str, dev: &Device) -> Result<Tensor<D>> {
        let weight = self
            .tensors
            .remove(name)
            .with_context(|| format!("missing tensor {name}"))?;
        if weight.shape.len() != D {
            bail!(
                "tensor {name} has rank {}, expected {D}",
                weight.shape.len()
            );
        }
        let shape = Shape::from(weight.shape);
        Ok(Tensor::from_data(
            TensorData::new(weight.values, shape),
            dev,
        ))
    }
}

/// Supported Real-ESRGAN architectures.
#[derive(Clone, Debug)]
pub enum Model {
    /// `SRVGGNetCompact` (`realesr-general-x4v3`, `realesr-animevideov3`, ...)
    Srvgg(SrvggNetCompact),
    /// `RRDBNet` (`RealESRGAN_x4plus`, `RealESRGAN_x2plus`, `..._anime_6B`, ...)
    Rrdb(Box<RrdbNet>),
}

impl Model {
    /// Load a checkpoint, detecting the architecture and its hyper-parameters
    /// from the tensor shapes.
    ///
    /// # Errors
    ///
    /// Returns an error if the checkpoint cannot be read or its architecture
    /// cannot be recognized.
    pub fn load(path: impl AsRef<Path>, dev: &Device) -> Result<Self> {
        Self::from_state_dict(StateDict::load(path.as_ref())?, dev)
    }

    /// Load a checkpoint held in memory (`.safetensors` only).
    ///
    /// This is the entry point for the wasm front-end, which fetches the file
    /// instead of reading it from a filesystem.
    ///
    /// # Errors
    ///
    /// Returns an error if the bytes cannot be parsed or the architecture
    /// cannot be recognized.
    pub fn from_bytes(bytes: &[u8], dev: &Device) -> Result<Self> {
        Self::from_state_dict(StateDict::from_bytes(bytes)?, dev)
    }

    /// Load several checkpoints and linearly interpolate their weights (the
    /// "deep network interpolation" trick used for `--denoise_strength`).
    ///
    /// # Errors
    ///
    /// Returns an error if a checkpoint cannot be read or the blended weights
    /// do not describe a recognized architecture.
    pub fn load_blended<P: AsRef<Path>>(sources: &[(P, f32)], dev: &Device) -> Result<Self> {
        let states = sources
            .iter()
            .map(|(p, w)| Ok((StateDict::load(p.as_ref())?, *w)))
            .collect::<Result<Vec<_>>>()?;
        Self::from_state_dict(blend(state_merges(states)?)?, dev)
    }

    /// Build a model from an already loaded checkpoint.
    ///
    /// # Errors
    ///
    /// Returns an error if the checkpoint's tensors do not match either
    /// supported architecture.
    pub fn from_state_dict(mut state: StateDict, dev: &Device) -> Result<Self> {
        if state.contains("conv_first.weight") {
            Ok(Self::Rrdb(Box::new(RrdbNet::from_state_dict(
                &mut state, dev,
            )?)))
        } else if state.contains("body.0.weight") {
            Ok(Self::Srvgg(SrvggNetCompact::from_state_dict(
                &mut state, dev,
            )?))
        } else {
            let mut keys: Vec<_> = state.keys().take(8).collect();
            keys.sort_unstable();
            bail!(
                "unrecognized Real-ESRGAN checkpoint, expected `conv_first.weight` (RRDBNet) \
                 or `body.0.weight` (SRVGGNetCompact), found e.g. {keys:?}"
            )
        }
    }

    #[must_use]
    pub fn upscale(&self) -> usize {
        match self {
            Self::Srvgg(m) => m.upscale(),
            Self::Rrdb(m) => m.upscale(),
        }
    }

    #[must_use]
    pub fn num_parameters(&self) -> usize {
        match self {
            Self::Srvgg(m) => m.num_parameters(),
            Self::Rrdb(m) => m.num_parameters(),
        }
    }

    #[must_use]
    pub fn arch_name(&self) -> &'static str {
        match self {
            Self::Srvgg(_) => "SRVGGNetCompact",
            Self::Rrdb(_) => "RRDBNet",
        }
    }

    #[must_use]
    pub fn describe(&self) -> String {
        match self {
            Self::Srvgg(m) => m.describe(),
            Self::Rrdb(m) => m.describe(),
        }
    }

    #[must_use]
    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        match self {
            Self::Srvgg(m) => m.forward(x),
            Self::Rrdb(m) => m.forward(x),
        }
    }
}

fn decode_pth(dtype: PthDType, bytes: &[u8]) -> Result<Vec<f32>> {
    Ok(match dtype {
        PthDType::F32 => bytes
            .chunks_exact(4)
            .map(|b| f32::from_ne_bytes(b.try_into().unwrap()))
            .collect(),
        PthDType::F64 => bytes
            .chunks_exact(8)
            .map(|b| f64::from_ne_bytes(b.try_into().unwrap()) as f32)
            .collect(),
        PthDType::F16 => bytes
            .chunks_exact(2)
            .map(|b| f16::from_ne_bytes(b.try_into().unwrap()).to_f32())
            .collect(),
        PthDType::BF16 => bytes
            .chunks_exact(2)
            .map(|b| bf16::from_ne_bytes(b.try_into().unwrap()).to_f32())
            .collect(),
        other => bail!("unsupported PyTorch dtype {other:?}"),
    })
}

fn decode_safetensors(dtype: StDType, bytes: &[u8]) -> Result<Vec<f32>> {
    Ok(match dtype {
        StDType::F32 => bytes
            .chunks_exact(4)
            .map(|b| f32::from_ne_bytes(b.try_into().unwrap()))
            .collect(),
        StDType::F64 => bytes
            .chunks_exact(8)
            .map(|b| f64::from_ne_bytes(b.try_into().unwrap()) as f32)
            .collect(),
        StDType::F16 => bytes
            .chunks_exact(2)
            .map(|b| f16::from_ne_bytes(b.try_into().unwrap()).to_f32())
            .collect(),
        StDType::BF16 => bytes
            .chunks_exact(2)
            .map(|b| bf16::from_ne_bytes(b.try_into().unwrap()).to_f32())
            .collect(),
        other => bail!("unsupported safetensors dtype {other:?}"),
    })
}

/// Validate that all checkpoints have the same keys and shapes.
fn state_merges(states: Vec<(StateDict, f32)>) -> Result<Vec<(StateDict, f32)>> {
    let (first, _) = states.first().context("no checkpoint given")?;
    let reference: Vec<(&str, &[usize])> = first
        .tensors
        .iter()
        .map(|(k, w)| (k.as_str(), w.shape.as_slice()))
        .collect();
    for (state, _) in &states {
        for (name, shape) in &reference {
            match state.shape(name) {
                Some(other) if other == *shape => {}
                Some(other) => bail!(
                    "cannot blend checkpoints: {name} has shape {other:?}, expected {shape:?}"
                ),
                None => bail!("cannot blend checkpoints: missing tensor {name}"),
            }
        }
        if state.tensors.len() != reference.len() {
            bail!(
                "cannot blend checkpoints with a different number of tensors ({} vs {})",
                reference.len(),
                state.tensors.len()
            );
        }
    }
    Ok(states)
}

fn blend(states: Vec<(StateDict, f32)>) -> Result<StateDict> {
    let mut iter = states.into_iter();
    let (mut acc, first_weight) = iter.next().context("no checkpoint given")?;
    if (first_weight - 1.0).abs() > f32::EPSILON {
        for weight in acc.tensors.values_mut() {
            for v in &mut weight.values {
                *v *= first_weight;
            }
        }
    }
    for (state, factor) in iter {
        for (name, weight) in state.tensors {
            let target = acc
                .tensors
                .get_mut(&name)
                .with_context(|| format!("cannot blend checkpoints, missing tensor {name}"))?;
            for (dst, src) in target.values.iter_mut().zip(weight.values) {
                *dst += src * factor;
            }
        }
    }
    Ok(acc)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiny two-tensor safetensors checkpoint.
    fn sample() -> Vec<u8> {
        let a = [1.0f32, 2.0, 3.0]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let b = [0.5f32]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let views = [
            (
                "body.0.weight".to_string(),
                safetensors::tensor::TensorView::new(StDType::F32, vec![3], &a).unwrap(),
            ),
            (
                "body.0.bias".to_string(),
                safetensors::tensor::TensorView::new(StDType::F32, vec![1], &b).unwrap(),
            ),
        ];
        safetensors::serialize(views, None).unwrap()
    }

    #[test]
    fn safetensors_loads_from_memory() {
        let state = StateDict::from_bytes(&sample()).unwrap();
        assert_eq!(state.shape("body.0.weight"), Some([3].as_slice()));
        assert_eq!(state.shape("body.0.bias"), Some([1].as_slice()));
        assert_eq!(state.num_parameters(), 4);
    }

    #[test]
    fn pth_zip_bytes_get_a_conversion_hint() {
        let error = StateDict::from_bytes(b"PK\x03\x04rest").unwrap_err();
        assert!(error.to_string().contains("maizou convert"));
    }

    #[test]
    fn safetensors_save_roundtrips() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!(
            "maizou-roundtrip-{}.safetensors",
            std::process::id()
        ));
        let state = StateDict::from_bytes(&sample()).unwrap();
        state.save_safetensors(&path).unwrap();

        let reloaded = StateDict::load(&path).unwrap();
        assert_eq!(reloaded.shape("body.0.weight"), Some([3].as_slice()));
        assert_eq!(reloaded.num_parameters(), 4);

        std::fs::remove_file(&path).ok();
    }
}
