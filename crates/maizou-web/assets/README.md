# Bundled checkpoint

`realesr-general-x4v3.safetensors` is generated, not tracked in git. It is the official
[`realesr-general-x4v3.pth`](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0)
checkpoint converted with `maizou convert`, so the browser front-end can parse it
from memory.

`scripts/fetch-web-model.sh` downloads the release (verifying its sha256, cached in
the git-ignored `models/` directory) and converts it. `web/` runs that script from its
`wasm` npm script, so `npm run dev`, `npm run build` and `just web` populate this
directory automatically. Building the crate directly with `wasm-pack` needs it first:

```bash
scripts/fetch-web-model.sh
```

It is compiled into `maizou-web` with `include_bytes!`, which is why the wasm
module ships with a working default model. The weights remain under the upstream
Real-ESRGAN license and are redistributed unchanged apart from the container
format.
