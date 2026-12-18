# maizou

First things first, I know the name is キラキラネーム but I don't care.

## Why?
Back around 2021-2022, I wrote [tools](https://github.com/ninjawarrior1337/lovelive-hd-ur-rs) to automatically upscale the cards in Love Live School Idol Festival with the intent to use them as wallpapers for my phone. In all implementations of the program I made the descision to embed either waifu2x or RealESRGAN to do the upscaling as a binary. This had complications of poor portability and increased difficulty of embedding in other programs ([hanamaru-go](https://github.com/ninjawarrior1337/hanamaru-go) was going to have an upscale command)

There were some attempts in late 2022 to bring some portability to realesrgan, either through ONNX, attempts to rewrite the network in Rust (at a time where ML libraries for Rust where barely available), but in the end the project sat in the back of my mind for years.

Fast forward to 2026, AI has changed the way we write software. *Forever.* I was going to put my feelings about this into words in a blogpost for no one to read (which I still might do at some point) but I can put a few words here. LLMs have caused writing code itself to really not matter as much due to modern LLMs being able to hill climb and explore the space of possible space of potential programs extremely efficiently. Somehow, through language alone, they are not only the best static analysis tool for software, but also create a new class of tool which can relentlessly search for ways to accomplish the goals set by the user through code in both speed and breadth that is unmatched by humans.

In a matter of days, this repo was written entirely by AI. The MVP (the CLI and the core implementation) took a matter of 15 minutes on Deepseek V4.1 Flash. The scope has been increased to way more than just a port, we now have a cross platform CLI, native UI, and browser build all utilizing the latest web technologies, all made in less than a week. No business would ever turn down efficiency gains like this. When goals are laid out clearly, AI as a tool is the most efficient way to search the vast solution space of a given problem, and we're not going back.

I still have my gripes about AI, as it presents some hard questions about the workforce at large if people become too expensive compared to tokens, the prospect of a small handful of companies receiving what used to be employee pay, what AI means for IP law, and what it means to create as either a means of expression or in the context of developing a skillset.

I don't have the answers to them right now but, I hope we will make it through whatever comes next.

-- Treelar

P.S. This project is named after [麻布麻衣](https://love-live.fandom.com/wiki/Mai_Azabu). Pretty interesting time for Love Live to introduce a character who loves programming huh. Hopefully, the people who find joy in being curious and digging deeper into the systems they interract with continue to stick around in spite of AI.

---
I wrote the above section the night before the Reimann Hypothesis solution was announced. CS and Math will never be the same again.

## Everything below this line is AI Slop

<p align="center">
  <img src="assets/logo.svg" alt="maizou logo" width="128" />
</p>


*舞増 — 舞 (mai, "dance") + 増 (zou, "increase"), a coinage that echoes 埋蔵 (maizou, "buried
treasure"): treasure dug out of an image.*

A Rust re-implementation of [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) on top of
[tracel-ai/burn](https://github.com/tracel-ai/burn).

The original PyTorch checkpoints are loaded directly (no conversion step), the architecture and its
hyper-parameters are inferred from the tensor shapes, and the official inference pipeline is
reproduced: reflect pre-padding, tiled inference, alpha-channel handling, 8/16-bit images and the
final `outscale` resize. Model code is backend-agnostic: Burn's runtime [`Device`] selects the
backend, with **wgpu as the default** (Vulkan on Linux, Metal on macOS, WebGPU in the browser) and a
multi-threaded SIMD CPU backend for machines without a GPU.

| Architecture | Weights |
| --- | --- |
| `SRVGGNetCompact` | `realesr-general-x4v3`, `realesr-general-wdn-x4v3`, `realesr-animevideov3` |
| `RRDBNet` (RRDB) | `RealESRGAN_x4plus`, `RealESRNet_x4plus`, `RealESRGAN_x4plus_anime_6B`, `RealESRGAN_x2plus` |

## Workspace layout

| Crate | Path | Purpose |
| --- | --- | --- |
| `maizou` | `crates/maizou` | library: architectures, checkpoint loading, inference pipeline |
| `maizou-cli` | `crates/maizou-cli` | command line upscaler (`maizou` binary) |
| `maizou-ui` | `crates/maizou-ui` | [GPUI Kit](https://gpui-kit.com) desktop front-end |
| `maizou-web` | `crates/maizou-web` | WebAssembly bindings for the browser (WebGPU) |

The browser app itself lives in `web/`: a [Solid 2.0](https://www.solidjs.com) single-page
front-end that loads `maizou-web` inside a Web Worker, so inference never blocks the UI.

The workspace's `default-members` are the library and the CLI, so `cargo build`, `cargo test` and
`cargo run` do not pull in GPUI's or the browser crate's heavy dependency trees. Use `-p maizou-ui`
for the UI and `-p maizou-web --target wasm32-unknown-unknown` for the wasm module.

## Quick start

```bash
# Defaults: wgpu (GPU) + flex (CPU) built in, wgpu selected at runtime.
cargo build --release
cargo run --release -- -i assets/maimai.png -o output.png

# Same binary, multi-threaded SIMD CPU backend instead of the GPU
cargo run --release -- --device flex -i assets/maimai.png -o output-cpu.png

# Build without the GPU stack entirely (CPU-only, no GPU runtime needed)
cargo build --release --no-default-features --features flex

# GPUI Kit desktop front-end (opt-in because of its system dependencies)
cargo run -p maizou-ui

# Browser front-end (wasm + Solid); needs WebGPU at run time
just web                              # npm install + wasm-pack + vite build
npm --prefix web run dev              # or the dev server on http://localhost:5173
```

The model used by default is `models/realesr-general-x4v3.pth` (5 MB):

```bash
curl -L -o models/realesr-general-x4v3.pth \
  https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth
```

```
Usage: maizou [OPTIONS] --input <INPUT> --output <OUTPUT>

  -m, --model <MODEL>              checkpoint (.pth or .safetensors) [default: models/realesr-general-x4v3.pth]
      --wdn-model <WDN_MODEL>      second checkpoint for weight blending (DNI)
  -w, --dni-weight <F>             weight of --model when blending [default: 0.5]
  -i, --input <INPUT>              image or directory of images
  -o, --output <OUTPUT>            output file for one image, or output directory for an input directory
  -s, --outscale <OUTSCALE>        final scale (defaults to the network scale)
  -t, --tile <TILE>                tile size, 0 = auto (untiled unless the frame is large) [default: 0]
      --tile-pad <N>               overlap between tiles [default: 10]
      --pre-pad <N>                reflect-pad the right/bottom borders [default: 0]
      --alpha-upsampler <MODE>     real-esrgan | linear [default: real-esrgan]
      --device <DEVICE>            wgpu | flex [default: wgpu]
      --suffix <SUFFIX>            output name suffix when --output is a directory [default: out]
      --ext <EXT>                  force output format (defaults to the output or input extension)
  -f, --force                      overwrite output files that already exist
```

Examples:

```bash
# large images: 256px tiles with 16px of context
maizou -i photo.jpg -o out.png --tile 256 --tile-pad 16

# x2 output (the network runs at x4, then Lanczos downscales)
maizou -i photo.jpg -o out.png --outscale 2

# the original RRDB model
maizou -i photo.jpg -o out.png -m models/RealESRGAN_x4plus.pth

# re-run and replace an existing result
maizou -i photo.jpg -o out.png --force

# whole directory: writes photo_out.png etc. into out/
maizou -i photos/ -o out
```

## Nix dev shell (wgpu GPU backend)

`flake.nix` provides a shell with Rust plus the Vulkan loader, headers and `vulkaninfo` that wgpu
uses on Linux, wired for NixOS' out-of-store NVIDIA driver:

```bash
nix develop path:.        # use `nix develop` once the files are tracked by git
vulkaninfo --summary      # NVIDIA GeForce RTX 5060 Ti

cargo build --release
./target/release/maizou --device wgpu -i assets/maimai.png -o output.png
```

The shell exports `LD_LIBRARY_PATH=/run/opengl-driver/lib` and points `VK_ICD_FILENAMES` at the
NVIDIA ICD so that wgpu can find the driver.

The wgpu build needs a Vulkan loader and ICD at run time, so run it from `nix develop` (the GPU run
above prints `GPU0: NVIDIA GeForce RTX 5060 Ti / NVIDIA 615.78.08`). The `--device flex` CPU path
works outside the shell with no GPU libraries.

Note that binaries built inside the shell link against the Nix store (glibc, dynamic loader and
system libraries), so `target/release/maizou` only runs on NixOS with the same store paths.
For other distributions, build with that distribution's toolchain; `--device flex` keeps the CLI
free of GPU runtime dependencies. The `Containerfile` described below does this reproducibly.

## Nix package

The flake's default package builds both front-ends and installs them together with the desktop
entry and app icons:

```bash
nix build                    # ./result/bin/maizou and ./result/bin/maizou-ui
nix profile install .#       # both on PATH; the GUI shows up in the app launcher
```

The wrappers add `/run/opengl-driver/lib` (and the Wayland/font libraries GPUI loads) to
`LD_LIBRARY_PATH`, so the packaged GUI and the wgpu CLI find the out-of-store GPU driver on NixOS.

## Linux binary for non-NixOS distributions (Fedora container)

`Containerfile` builds `maizou` with Fedora 45's own Rust and C toolchain, so the binary links
against the distribution's glibc and dynamic loader instead of the Nix store. Fedora 45 ships
glibc 2.44, which is the compatibility floor: the binary runs on Fedora 45 and newer and on
other distributions with glibc >= 2.44. For older LTS distributions, use a base image whose
toolchain matches the oldest target (for example an older Fedora, Debian or RHEL release).

Extract just the binary into `dist/`:

```bash
just dist              # CONTAINER_ENGINE=docker just dist for Docker
./dist/maizou --help
```

Or run the underlying build directly:

```bash
podman build --target binary -o type=local,dest=dist .
```

The desktop UI can be built the same way; it links the system font and keyboard stack
(fontconfig, FreeType and xkbcommon) and loads Wayland and Vulkan at run time:

```bash
just ui                 # writes dist/maizou-ui
```

Run the extracted UI on a Fedora desktop with `libxcb`, `freetype`, `libxkbcommon`,
`libxkbcommon-x11` and `fontconfig` installed; the default GPU backend also needs `vulkan-loader`
and a Vulkan driver.

The default target is a runnable Fedora image with the Vulkan loader installed:

```bash
just image
podman run --rm -v "$PWD:/work" -w /work maizou --device flex \
  -i assets/maimai.png -o output
```

`--device flex` needs no GPU runtime. `--device wgpu` also needs the host's Vulkan driver and
`/dev/dri` passed through to the container.

## Desktop UI

`crates/maizou-ui` is a [GPUI Kit](https://gpui-kit.com) desktop application around the same
library. It is a drop-target workflow: drop an image to preview it, drop a `.pth` or `.safetensors`
checkpoint to change the model, or use the file pickers (**Open** for an image, the folder button
next to the checkpoint field for weights). Then pick the backend (GPU/CPU), output scale and tiled
inference and press **Upscale**. Large images enable tiling automatically, because the x4 head needs
one buffer proportional to the whole frame and untiled inference would run out of memory.

Inference runs on GPUI's background executor, so the window keeps painting the indeterminate
progress while the device works. Once a result is ready the preview becomes a before/after
comparison: the original image is on the left, the upscaled one on the right, and moving the pointer
over the image slides the divider. The divider returns to the middle when the pointer leaves the
image. **Save** opens the platform save dialog (starting in an `output` folder) and writes the
result there as PNG, JPEG, WebP, BMP or TIFF depending on the chosen name; a name without a usable
extension becomes `.png`. The palette dropdown in the header switches between the bundled themes
(Ayu, Catppuccin, Everforest, Flexoki, Gruvbox, Solarized and Tokyo Night, plus GPUI Kit's
defaults); the theme files live in `crates/maizou-ui/themes/` and keep their author metadata.
The default pair is **Catppuccin Latte** for light and **Catppuccin Mocha** for dark; the app follows
the system appearance at startup and when it changes, while picking a theme from the dropdown
overrides that mode's half of the pair. The model is kept resident until the checkpoint or backend
changes.

The crate depends on `gpui-kit` (one dependency that re-exports GPUI, GPUI Base and GPUI Component)
and mirrors the CLI's feature layout, so it can be built with `wgpu`, `flex`, or both.

```bash
cargo run -p maizou-ui
cargo run -p maizou-ui --no-default-features --features flex
```

To build the UI with Fedora's toolchain instead of Nix, use `just ui`; it writes the binary to
`dist/maizou-ui`.

The app starts on every platform GPUI supports: macOS, Windows and Linux. On Linux GPUI's window
backend speaks Wayland only, so under an X11-only or headless session the window fails to open with
GPUI's own error; there is no X11/XWayland fallback. On macOS the GPU backend resolves to Metal; on
Windows use the CPU build (`cargo run -p maizou-ui --no-default-features --features flex`) unless a
Vulkan or DX12 adapter is available. The packages and runtime library paths GPUI Kit needs on Linux
are set up in `flake.nix`. The crate is excluded from `default-members`, so it is never built unless
requested explicitly.

### Model management

The **Model** panel discovers checkpoints in three places and lists them in the *Discovered*
dropdown with their origin: `./models` in the working directory, `./models` next to the executable,
and the platform's app-data directory — `~/.local/share/maizou/models` on Linux,
`~/Library/Application Support/maizou/models` on macOS and `%APPDATA%\maizou\models` on Windows. The
same file found through several locations is listed once, and the free-text checkpoint field, the
file picker and drag-and-drop stay in sync with the dropdown selection.

The *Download* dropdown fetches the official checkpoints straight into the app-data directory and
shows progress in the status bar. Files are written atomically (`.part` file, then rename), so an
interrupted download never shows up as a model.

| Checkpoint | Size | Architecture | Scale |
| --- | --- | --- | --- |
| `realesr-general-x4v3.pth` | 4.7 MB | SRVGGNetCompact | x4 |
| `realesr-general-wdn-x4v3.pth` | 4.7 MB | SRVGGNetCompact | x4 |
| `realesr-animevideov3.pth` | 2.4 MB | SRVGGNetCompact | x4 |
| `RealESRGAN_x4plus.pth` | 64 MB | RRDBNet | x4 |
| `RealESRGAN_x2plus.pth` | 64 MB | RRDBNet | x2 |
| `RealESRGAN_x4plus_anime_6B.pth` | 17 MB | RRDBNet | x4 |

## Browser front-end

`crates/maizou-web` compiles the same inference pipeline to
`wasm32-unknown-unknown` and exposes it through `wasm-bindgen`; the browser's WebGPU
adapter is used through Burn's wgpu backend. The Solid app in `web/` imports that module
inside a dedicated Web Worker, so the comparison slider, progress state and page scrolling
stay responsive while the GPU works. The `realesr-general-x4v3` checkpoint is compiled into
the wasm module, so the app is ready to upscale as soon as it loads; drop another
`.safetensors` checkpoint to replace it. Drop an image, pick the output scale and tiled
inference, then **Upscale**. Everything is read locally: nothing is uploaded. The before/after
divider compares the original with the result, and **Download PNG** saves it. The interface
uses the desktop app's default theme pair: Catppuccin Mocha in dark mode and Catppuccin
Latte in light mode, following the system appearance.

The built-in weights add about 5 MB to the wasm module. They are not committed: the
`wasm` npm script runs `scripts/fetch-web-model.sh`, which downloads
`realesr-general-x4v3.pth` from the official Real-ESRGAN release (checking its sha256)
and converts it with the workspace's own `maizou convert`, so a fresh checkout builds
without any manual model step. The browser cannot read PyTorch `.pth` zip archives
from memory, so additional checkpoints must be converted to `.safetensors` once:

```bash
cargo run -p maizou-cli -- convert models/RealESRGAN_x4plus.pth
# -> models/RealESRGAN_x4plus.safetensors
```

Build and run the app:

```bash
# needs wasm-pack and the wasm32-unknown-unknown target (both provided by `nix develop`)
rustup target add wasm32-unknown-unknown   # once, without nix
npm --prefix web install                   # installs the Solid toolchain
npm --prefix web run dev                   # fetches the model, builds the wasm module, serves :5173
just web                                   # production build in web/dist
```

If you invoke `wasm-pack` directly instead of going through the npm scripts, run
`scripts/fetch-web-model.sh` first; it caches the `.pth` download in the git-ignored
`models/` directory and skips work when `assets/realesr-general-x4v3.safetensors`
already exists (`FORCE=1` regenerates it).

WebGPU needs a current Chrome, Edge, Firefox or Safari over HTTPS or `localhost`, with
hardware acceleration enabled. When WebGPU is unavailable the app offers a **CPU (flex)**
fallback, and the **Backend** selector in Settings switches between GPU and CPU at any time
(the loaded checkpoint is reloaded on the new backend). The CPU path is Burn's portable flex
backend, compiled single-threaded for wasm with SIMD enabled (`burn/simd` plus
`-C target-feature=+simd128` from `.cargo/config.toml`). It works without any GPU support:
a 400x400 frame takes about 10 seconds instead of about one. Turning SIMD off makes the same
frame take about 35 seconds, so the vectorized kernels are worth roughly 3.3x.

`crates/maizou-web` ships both backends by default. Build only one with
`--no-default-features --features webgpu` or `--no-default-features --features flex` in the
`wasm-pack` command. The wasm module is rebuilt from `crates/maizou-web` on every
`dev`/`build`; generated files land in `web/src/wasm/` and are git-ignored.

## Library

The library lives in `crates/maizou` and is used as `maizou`:

```rust
use burn::tensor::Device;
use maizou::{Model, Upscaler};

let device = Device::wgpu(Default::default()); // or Device::flex()
let model = Model::load("models/realesr-general-x4v3.pth", &device)?;
let upscaler = Upscaler::new(model, device)
    .with_tiling(256, 10)
    .with_alpha_upsampler(maizou::AlphaUpsampler::RealEsrgan);

let image = image::open("assets/maimai.png")?;
let output = upscaler.enhance(&image, None)?;
output.save("out.png")?;
```

Cargo features:

| Feature | Backend |
| --- | --- |
| `wgpu` (default) | wgpu via CubeCL: Vulkan on Linux, Metal on macOS, WebGPU elsewhere |
| `flex` (default) | multi-threaded SIMD CPU backend (rayon + macerator) |
| `webgpu` | WebGPU-only wgpu device, used by `maizou-web` |

The default build contains both `wgpu` and `flex`; `--device wgpu` (the default) or `--device flex`
picks one at runtime. The `flex` backend parallelizes its convolutions and matrix multiplies through
rayon, so it uses all cores; set `RAYON_NUM_THREADS` to cap that.

## Implementation notes

* **Weights** are read straight from PyTorch's zip/pickle checkpoint format with
  [`pytorch-reader`](https://crates.io/crates/pytorch-reader) (used by Burn's own `burn-store`).
  Both `params` and `params_ema` state dicts are accepted; `.safetensors` is supported too.
* **Architecture detection**: `SRVGGNetCompact` infers `num_feat`, `num_conv`, `upscale` and the
  activation from the checkpoint; `RRDBNet` infers `num_feat`, `num_block`, `num_grow_ch` and the
  scale (x4/x2/x1 via the input channel count).
* **Memory**: untiled inference materializes the x4 upsampling head at the input resolution
  (`num_feat * 16` channels), so a 720p frame is a multi-gigabyte buffer. Images above ~0.26 MP are
  tiled automatically (`--tile 0` means "auto"), and both front-ends release pooled GPU memory after
  each image.
* **Pipeline parity** with `realesrgan/utils.py`:
  * `pre_pad` pads only the right/bottom borders (`F.pad(x, (0, p, 0, p), "reflect")`) and crops
    after inference (Burn's `PadMode::Reflect` has the same edge-excluding semantics).
  * tiling uses `tile_pad` pixels of context and writes the un-padded centre of each tile back.
  * divisibility padding (`mod_scale`) is applied for x2/x1 networks only, as upstream does.
  * alpha channels are upsampled with the network itself (`real-esrgan`) or bilinear (`linear`).
  * `PixelShuffle`/`pixel_unshuffle`, nearest-neighbour residuals, per-channel `PReLU` and the
    `RRDB` residual scaling all follow the reference implementations.
* **DNI**: `--wdn-model` + `--dni-weight` interpolates the weights of two checkpoints, reproducing
  upstream's `--denoise_strength` (e.g. `realesr-general-x4v3` blended with
  `realesr-general-wdn-x4v3`).

## Benchmarks

`crates/maizou/benches/inference.rs` uses [criterion](https://github.com/bheisler/criterion.rs)
through `cargo bench`. It runs the real test image (`assets/maimai.png`, 400x400) through the default
model on every compiled backend:

```bash
nix develop path:.                        # wgpu needs the Vulkan loader
cargo bench -p maizou --bench inference             # both backends
cargo bench -p maizou --bench inference -- srvgg/wgpu   # filter one backend
cargo bench -p maizou --bench inference -- srvgg/flex
```

RTX 5060 Ti (NVIDIA 615.78.08 / Vulkan), 20-core CPU:

| Benchmark (400x400 -> 1600x1600) | flex | wgpu |
| --- | --- | --- |
| `forward` (network only) | 1.62 s | 0.59 s |
| `enhance` (full pipeline) | 1.67 s | 0.69 s |
| `enhance` with `--tile 128` | 2.26 s | 0.47 s |

The `forward` benchmark ends with `into_data()` so the measurement includes the GPU work. wgpu's
tiled run is faster than the untiled one: smaller feature maps fit better in the device's memory
pool, which outweighs the extra tile borders. Raw `forward` timings on wgpu vary more between runs
than `enhance` (shader/allocator warm-up).

## Numerical verification

`scripts/reference.py` is a self-contained PyTorch port of the official architecture and inference
pipeline; `scripts/compare.py` diffs two images.

```bash
python scripts/reference.py -i assets/maimai.png -o /tmp/ref.png
cargo run --release -- -i assets/maimai.png -o /tmp/rust
python scripts/compare.py /tmp/rust/maimai_out.png /tmp/ref.png
```

Results for `realesr-general-x4v3` on `assets/maimai.png` (400x400 -> 1600x1600):

| Backend / case | max abs diff | PSNR |
| --- | --- | --- |
| wgpu (Vulkan), default | 1 / 255 | 90.4 dB |
| flex CPU, default | 1 / 255 | 93.5 dB |
| wgpu, `--tile 128` | 1 / 255 | 93.8 dB |
| wgpu, RGBA with network alpha | 1 / 255 | 93.8 dB |
| wgpu, `RealESRGAN_x4plus` RRDB (64x64 crop) | 1 / 255 | 88.1 dB |

Remaining differences are occasional 1-LSB rounding flips where a float lands exactly on `.5`
(wgpu's convolution sums in a different order than the CPU backend, hence the slightly lower PSNR).

Runtime for the 400x400 -> 1600x1600 test image: **~1.1 s** on wgpu/Vulkan (RTX 5060 Ti) and
**~1.7 s** on the flex CPU backend (20 cores).
`cargo test --release -p maizou` includes a golden-output test against PyTorch values and a
tiled-vs-untiled consistency test; both are skipped when the checkpoint is missing.

## Acknowledgements

The architecture and inference pipeline are re-implementations of
[xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) and
[XPixelGroup/BasicSR](https://github.com/XPixelGroup/BasicSR), which are BSD-3-Clause licensed.
The pre-trained weights are downloaded separately and remain under their original licenses.
