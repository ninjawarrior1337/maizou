//! Command line interface for `maizou`.
//!
//! Besides upscaling, `maizou convert` turns a `PyTorch` Real-ESRGAN checkpoint
//! into `.safetensors` for the browser front-end.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use burn::tensor::Device;
#[cfg(feature = "wgpu")]
use burn::tensor::DeviceKind;
use clap::{Parser, Subcommand, ValueEnum};
use maizou::{AlphaUpsampler, Model, StateDict, Upscaler, auto_tile};

const DEFAULT_DEVICE: &str = if cfg!(feature = "wgpu") {
    "wgpu"
} else {
    "flex"
};

#[derive(Parser, Debug)]
#[command(
    name = "maizou",
    version,
    about = "Real-ESRGAN upscaling with the Burn framework",
    args_conflicts_with_subcommands = true,
    subcommand_negates_reqs = true
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,

    #[command(flatten)]
    upscale: UpscaleArgs,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Convert a `PyTorch` checkpoint to `.safetensors`.
    Convert {
        /// `PyTorch` checkpoint (.pth) to read.
        input: PathBuf,

        /// Output path (defaults to the input with a `.safetensors` extension).
        output: Option<PathBuf>,
    },
}

#[derive(clap::Args, Debug)]
struct UpscaleArgs {
    /// Path to a Real-ESRGAN checkpoint (.pth or .safetensors).
    #[arg(short, long, default_value = "models/realesr-general-x4v3.pth")]
    model: PathBuf,

    /// Optional second checkpoint blended with --model (deep network interpolation).
    #[arg(long)]
    wdn_model: Option<PathBuf>,

    /// Weight of --model when blending with --wdn-model.
    #[arg(short = 'w', long, default_value_t = 0.5)]
    dni_weight: f32,

    /// Input image or directory of images.
    #[arg(short, long, required = true)]
    input: Option<PathBuf>,

    /// Output file for a single image, or output directory for an input directory.
    #[arg(short, long, required = true)]
    output: Option<PathBuf>,

    /// Final upscaling factor (defaults to the network's native scale).
    #[arg(short = 's', long)]
    outscale: Option<f64>,

    /// Tile size; 0 keeps small images untiled and tiles large ones automatically.
    #[arg(short = 't', long, default_value_t = 0)]
    tile: usize,

    /// Overlap between tiles, in pixels.
    #[arg(long, default_value_t = 10)]
    tile_pad: usize,

    /// Reflect-pad the right/bottom borders by this many pixels before inference.
    #[arg(long, default_value_t = 0)]
    pre_pad: usize,

    /// How to upscale the alpha channel of RGBA images.
    #[arg(long, value_enum, default_value_t = AlphaArg::RealEsrgan)]
    alpha_upsampler: AlphaArg,

    /// Device: `wgpu` (GPU) or `flex` (`cpu`), depending on features.
    ///
    /// Defaults to `wgpu` when built with it, otherwise `flex`.
    #[arg(long, value_parser = parse_device)]
    device: Option<Device>,

    /// Suffix appended to output file names when --output is a directory (empty for none).
    #[arg(long, default_value = "out")]
    suffix: String,

    /// Force the output format (png, jpg, webp, ...). Defaults to the output or input file extension.
    #[arg(long)]
    ext: Option<String>,

    /// Overwrite output files that already exist.
    #[arg(short = 'f', long)]
    force: bool,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum AlphaArg {
    /// Upscale the alpha channel with the network.
    RealEsrgan,
    /// Upscale the alpha channel with bilinear interpolation.
    Linear,
}

fn parse_device(s: &str) -> Result<Device, String> {
    match s {
        #[cfg(feature = "wgpu")]
        "wgpu" => Ok(Device::wgpu(DeviceKind::DefaultDevice)),
        #[cfg(feature = "flex")]
        "flex" | "cpu" => Ok(Device::flex()),
        _ => Err(format!(
            "unsupported device {s}: build with `--features wgpu` (default) or \
             `--features flex` for the CPU backend"
        )),
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Some(Command::Convert { input, output }) => convert(&input, output),
        None => upscale(&cli.upscale),
    }
}

#[allow(clippy::cast_precision_loss)] // file sizes are only shown to the user
fn convert(input: &Path, output: Option<PathBuf>) -> Result<()> {
    let output = output.unwrap_or_else(|| input.with_extension("safetensors"));

    let state =
        StateDict::load(input).with_context(|| format!("failed to load {}", input.display()))?;
    state
        .save_safetensors(&output)
        .with_context(|| format!("failed to write {}", output.display()))?;

    let size = std::fs::metadata(&output).map_or(0, |meta| meta.len());
    eprintln!(
        "{} -> {} ({:.1} MB)",
        input.display(),
        output.display(),
        size as f64 / 1_000_000.0
    );
    Ok(())
}

fn upscale(args: &UpscaleArgs) -> Result<()> {
    let started = Instant::now();
    let input_root = args
        .input
        .clone()
        .context("--input <INPUT> is required for upscaling")?;
    let output_root = args
        .output
        .clone()
        .context("--output <OUTPUT> is required for upscaling")?;
    let inputs = collect_inputs(&input_root)?;
    if inputs.is_empty() {
        bail!("no input images found in {}", input_root.display());
    }

    let mut upscaler = load_upscaler(args)?;

    let output_is_dir = input_root.is_dir() || output_root.is_dir();
    if output_is_dir {
        std::fs::create_dir_all(&output_root)
            .with_context(|| format!("failed to create {}", output_root.display()))?;
    } else if let Some(parent) = output_root.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }

    for input in &inputs {
        let image_started = Instant::now();
        let image =
            image::open(input).with_context(|| format!("failed to open {}", input.display()))?;
        let (width, height) = (image.width(), image.height());

        let path = output_path(
            input,
            args,
            &output_root,
            output_is_dir,
            image.color().has_alpha(),
            is_16_bit(&image),
        )?;
        if path.exists() && !args.force {
            eprintln!(
                "skipping {}: {} already exists (pass --force to overwrite)",
                input.display(),
                path.display()
            );
            continue;
        }

        // Large frames would allocate one multi-gigabyte buffer in the x4 head
        // when run untiled, which the wgpu device rejects as out of memory.
        let tile = auto_tile(width, height, args.tile);
        if tile != args.tile {
            eprintln!("{width}x{height} is large; using {tile}px tiles (pass --tile to override)");
        }
        upscaler.set_tiling(tile, args.tile_pad);

        let output = upscaler
            .enhance(&image, args.outscale)
            .with_context(|| format!("failed to upscale {}", input.display()))?;
        upscaler.memory_cleanup();

        output
            .save(&path)
            .with_context(|| format!("failed to save {}", path.display()))?;
        eprintln!(
            "{} ({}x{}) -> {} ({}x{}) in {:.2?}",
            input.display(),
            width,
            height,
            path.display(),
            output.width(),
            output.height(),
            image_started.elapsed()
        );
    }
    eprintln!("done in {:.2?}", started.elapsed());
    Ok(())
}

fn load_upscaler(args: &UpscaleArgs) -> Result<Upscaler> {
    let device = match args.device.clone() {
        Some(device) => device,
        None => parse_device(DEFAULT_DEVICE).map_err(anyhow::Error::msg)?,
    };
    let started = Instant::now();
    let model = if let Some(wdn) = &args.wdn_model {
        Model::load_blended(
            &[
                (args.model.clone(), args.dni_weight),
                (wdn.clone(), 1.0 - args.dni_weight),
            ],
            &device,
        )
        .with_context(|| {
            format!(
                "failed to load {} blended with {}",
                args.model.display(),
                wdn.display()
            )
        })?
    } else {
        Model::load(&args.model, &device)
            .with_context(|| format!("failed to load {}", args.model.display()))?
    };
    eprintln!(
        "model: {} on {:?}, loaded in {:.2?}",
        model.describe(),
        device,
        started.elapsed()
    );

    let upscaler = Upscaler::new(model, device)
        .with_tiling(args.tile, args.tile_pad)
        .with_pre_pad(args.pre_pad)
        .with_alpha_upsampler(match args.alpha_upsampler {
            AlphaArg::RealEsrgan => AlphaUpsampler::RealEsrgan,
            AlphaArg::Linear => AlphaUpsampler::Linear,
        });
    eprintln!(
        "upscaler: scale x{}, tile {}, tile_pad {}, pre_pad {}",
        upscaler.scale(),
        if args.tile == 0 {
            "auto".to_string()
        } else {
            args.tile.to_string()
        },
        args.tile_pad,
        args.pre_pad
    );
    Ok(upscaler)
}

fn collect_inputs(input: &Path) -> Result<Vec<PathBuf>> {
    if input.is_file() {
        return Ok(vec![input.to_path_buf()]);
    }
    if !input.is_dir() {
        bail!("{} does not exist", input.display());
    }
    let mut paths = std::fs::read_dir(input)
        .with_context(|| format!("failed to read {}", input.display()))?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|p| is_supported_image(p))
        .collect::<Vec<_>>();
    paths.sort();
    Ok(paths)
}

fn is_supported_image(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .is_some_and(|e| {
            matches!(
                e.as_str(),
                "png" | "jpg" | "jpeg" | "webp" | "bmp" | "tif" | "tiff"
            )
        })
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

fn output_path(
    input: &Path,
    args: &UpscaleArgs,
    output: &Path,
    output_is_dir: bool,
    has_alpha: bool,
    is_16_bit: bool,
) -> Result<PathBuf> {
    // Lossy formats cannot carry an alpha channel / 16-bit samples reliably.
    let force_png = |ext: String| {
        if (has_alpha || is_16_bit) && matches!(ext.as_str(), "jpg" | "jpeg") {
            "png".to_string()
        } else {
            ext
        }
    };
    let input_ext = input
        .extension()
        .and_then(|e| e.to_str())
        .map_or_else(|| "png".to_string(), str::to_ascii_lowercase);

    if output_is_dir {
        let stem = input
            .file_stem()
            .and_then(|s| s.to_str())
            .context("input file has no name")?;
        let ext = force_png(match &args.ext {
            Some(ext) => ext.to_ascii_lowercase(),
            None => input_ext,
        });
        let name = if args.suffix.is_empty() {
            format!("{stem}.{ext}")
        } else {
            format!("{stem}_{}.{ext}", args.suffix)
        };
        return Ok(output.join(name));
    }

    // A single input file: --output is the output file path itself.
    let ext = force_png(match &args.ext {
        Some(ext) => ext.to_ascii_lowercase(),
        None => output
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or(input_ext),
    });
    Ok(output.with_extension(ext))
}
