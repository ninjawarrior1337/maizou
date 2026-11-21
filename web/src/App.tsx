import { Show, createSignal, onCleanup, onSettled } from "solid-js";
import { InferenceClient } from "./client";
import type { Backend, ModelInfo } from "./protocol";
import "./app.css";

const LOGO_URL = `${import.meta.env.BASE_URL}logo.svg`;

const SCALES = [
  { label: "Native", value: null },
  { label: "2×", value: 2 },
  { label: "3×", value: 3 },
  { label: "4×", value: 4 },
] as const;

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function stem(name: string): string {
  return name.replace(/\.[^.]+$/, "") || "image";
}

function formatParams(params: number): string {
  return params >= 1_000_000
    ? `${(params / 1_000_000).toFixed(1)}M params`
    : `${(params / 1_000).toFixed(0)}K params`;
}

function formatBytes(bytes: number): string {
  const units = ["B", "KB", "MB", "GB"];
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return unit === 0 ? `${value} B` : `${value.toFixed(1)} ${units[unit]}`;
}

export default function App() {
  const client = new InferenceClient();
  const [hasWebGpu] = createSignal("gpu" in navigator);
  const [backend, setBackend] = createSignal<Backend | undefined>(
    hasWebGpu() ? "webgpu" : undefined,
  );

  const [modelFile, setModelFile] = createSignal<File>();
  const [modelName, setModelName] = createSignal<string>();
  const [modelInfo, setModelInfo] = createSignal<ModelInfo>();
  const [modelLoading, setModelLoading] = createSignal(false);
  const [usingBuiltIn, setUsingBuiltIn] = createSignal(true);

  const [source, setSource] = createSignal<File>();
  const [sourceName, setSourceName] = createSignal<string>();
  const [sourceUrl, setSourceUrl] = createSignal<string>();

  const [scale, setScale] = createSignal<number | null>(null);
  const [tiling, setTiling] = createSignal(true);

  const [resultUrl, setResultUrl] = createSignal<string>();
  const [resultDims, setResultDims] = createSignal<[number, number]>();
  const [resultBytes, setResultBytes] = createSignal(0);
  const [elapsed, setElapsed] = createSignal<number>();

  const [busy, setBusy] = createSignal(false);
  const [status, setStatus] = createSignal("Choose an image to upscale.");
  const [error, setError] = createSignal<string>();
  const [divider, setDivider] = createSignal(50);

  let sourceObjectUrl: string | undefined;
  let resultObjectUrl: string | undefined;

  function releaseSource() {
    if (sourceObjectUrl) URL.revokeObjectURL(sourceObjectUrl);
    sourceObjectUrl = undefined;
  }

  function releaseResult() {
    if (resultObjectUrl) URL.revokeObjectURL(resultObjectUrl);
    resultObjectUrl = undefined;
    setResultUrl(undefined);
    setResultDims(undefined);
    setResultBytes(0);
    setElapsed(undefined);
  }

  function describeModel(info: ModelInfo): string {
    return `${info.arch} · native x${info.scale} · ${formatParams(info.parameters)} · ${
      info.backend === "webgpu" ? "WebGPU" : "CPU (flex)"
    }`;
  }

  async function loadDefault(target: Backend = backend()!) {
    setError(undefined);
    setUsingBuiltIn(true);
    setModelFile(undefined);
    setModelLoading(true);
    setStatus("Loading the built-in realesr-general-x4v3…");
    releaseResult();
    try {
      const info = await client.loadDefault(target);
      setModelName("realesr-general-x4v3 (built-in)");
      setModelInfo(info);
      setStatus(`Loaded realesr-general-x4v3 · ${describeModel(info)}`);
    } catch (err) {
      setModelName(undefined);
      setModelInfo(undefined);
      setStatus("The built-in checkpoint could not be loaded.");
      setError(errorMessage(err));
    } finally {
      setModelLoading(false);
    }
  }

  async function loadModel(file: File, target: Backend | undefined = backend()) {
    setError(undefined);
    if (!file.name.toLowerCase().endsWith(".safetensors")) {
      setError(
        "The browser can only read .safetensors checkpoints. Convert a .pth with `maizou convert`.",
      );
      return;
    }
    if (!target) {
      setError("Choose an inference backend first.");
      return;
    }

    setUsingBuiltIn(false);
    setModelFile(file);
    setModelLoading(true);
    setStatus(`Loading ${file.name}…`);
    releaseResult();
    try {
      const info = await client.load(await file.arrayBuffer(), target);
      setModelName(file.name);
      setModelInfo(info);
      setStatus(`Loaded ${describeModel(info)}`);
    } catch (err) {
      setModelName(undefined);
      setModelInfo(undefined);
      setStatus("The checkpoint could not be loaded.");
      setError(errorMessage(err));
    } finally {
      setModelLoading(false);
    }
  }

  function chooseBackend(next: Backend) {
    if (backend() === next) return;
    setBackend(next);
    setModelInfo(undefined);
    setModelName(undefined);
    setError(undefined);
    releaseResult();
    const file = modelFile();
    if (file) {
      // Signal writes are applied on a microtask in Solid 2, so pass the new
      // backend explicitly instead of relying on `backend()` already reading it.
      void loadModel(file, next);
    } else {
      void loadDefault(next);
    }
  }

  function loadImage(file: File) {
    setError(undefined);
    if (!file.type.startsWith("image/")) {
      setError("Choose an image file (PNG, JPEG, WebP, BMP or TIFF).");
      return;
    }
    releaseSource();
    releaseResult();
    sourceObjectUrl = URL.createObjectURL(file);
    setSource(file);
    setSourceName(file.name);
    setSourceUrl(sourceObjectUrl);
    setStatus(`${file.name} · ${formatBytes(file.size)}`);
  }

  async function upscale() {
    const image = source();
    if (!image) {
      setError("Choose an image first.");
      return;
    }
    if (!modelInfo()) {
      setError("Load a .safetensors checkpoint first.");
      return;
    }

    releaseResult();
    setBusy(true);
    setError(undefined);
    setStatus(
      backend() === "webgpu" ? "Upscaling on the GPU…" : "Upscaling on the CPU (flex)…",
    );
    const started = performance.now();
    try {
      const png = await client.upscale(
        await image.arrayBuffer(),
        tiling() ? 256 : 0,
        scale(),
      );
      const blob = new Blob([png], { type: "image/png" });
      const bitmap = await createImageBitmap(blob);
      setResultDims([bitmap.width, bitmap.height]);
      bitmap.close();

      resultObjectUrl = URL.createObjectURL(blob);
      setResultUrl(resultObjectUrl);
      setResultBytes(blob.size);
      setElapsed((performance.now() - started) / 1000);
      setDivider(50);
      setStatus("Upscale complete.");
    } catch (err) {
      setStatus("Upscaling failed.");
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  }

  function trackSplit(event: PointerEvent & { currentTarget: HTMLElement }) {
    const rect = event.currentTarget.getBoundingClientRect();
    if (rect.width === 0) return;
    const percent = ((event.clientX - rect.left) / rect.width) * 100;
    setDivider(Math.min(100, Math.max(0, percent)));
  }

  function drop(handler: (file: File) => void) {
    return (event: DragEvent) => {
      event.preventDefault();
      const file = event.dataTransfer?.files?.[0];
      if (file) handler(file);
    };
  }

  onSettled(() => {
    const target = backend();
    if (target) void loadDefault(target);
  });

  onCleanup(() => {
    client.dispose();
    if (sourceObjectUrl) URL.revokeObjectURL(sourceObjectUrl);
    if (resultObjectUrl) URL.revokeObjectURL(resultObjectUrl);
  });

  return (
    <main class="shell">
      <header class="hero">
        <div class="brand">
          <img class="mark" src={LOGO_URL} alt="" width="36" height="36" />
          <div>
            <h1>maizou</h1>
            <p>Real-ESRGAN super resolution on Burn, in your browser.</p>
          </div>
        </div>
        <div class="hero-actions">
          <Show when={modelInfo()}>
            <span class="tag success">x{modelInfo()!.scale}</span>
          </Show>
          <span class={["badge", { ok: !!backend(), warn: !backend() }]}>
            {backend() === "webgpu"
              ? "WebGPU"
              : backend() === "flex"
                ? "CPU (flex)"
                : "WebGPU unavailable"}
          </span>
        </div>
      </header>

      <Show when={backend()} fallback={
        <section class="notice">
          <h2>This browser does not expose WebGPU.</h2>
          <p>
            maizou prefers the GPU through WebGPU, but it can run the same network on the
            CPU with Burn's <code>flex</code> backend. The CPU fallback needs no GPU support
            and keeps everything in this tab; it is just slower. You can also enable
            hardware acceleration or use a current Chrome, Edge, Firefox or Safari release
            over HTTPS (or localhost) for the GPU path.
          </p>
          <button class="primary" onClick={() => chooseBackend("flex")}>
            Use CPU (flex) fallback
          </button>
        </section>
      }>
        <section class="workspace">
          <aside class="panel">
            <section class="card">
              <div class="card-head">
                <h2>Checkpoint</h2>
                <Show when={modelInfo()}>
                  <span class="tag">
                    {modelInfo()!.arch} · x{modelInfo()!.scale}
                  </span>
                </Show>
              </div>
              <label
                class={["dropzone", { filled: !!modelName(), busy: modelLoading() }]}
                onDragOver={(event) => event.preventDefault()}
                onDrop={drop(loadModel)}
              >
                <input
                  type="file"
                  accept=".safetensors"
                  onChange={(event) => {
                    const file = event.currentTarget.files?.[0];
                    if (file) void loadModel(file);
                  }}
                />
                <strong>{modelLoading() ? "Loading…" : (modelName() ?? "Drop a .safetensors file")}</strong>
                <span>
                  {modelInfo()
                    ? formatParams(modelInfo()!.parameters)
                    : "The built-in realesr-general-x4v3 loads automatically. Drop another checkpoint to replace it."}
                </span>
              </label>
              <Show when={!usingBuiltIn() && modelInfo()}>
                <button class="link" onClick={() => void loadDefault(backend()!)}>
                  Use the built-in checkpoint
                </button>
              </Show>
            </section>

            <section class="card">
              <div class="card-head">
                <h2>Image</h2>
                <Show when={source()}>
                  <button class="link" onClick={() => {
                    releaseSource();
                    setSource(undefined);
                    setSourceName(undefined);
                    setSourceUrl(undefined);
                    releaseResult();
                    setStatus("Choose an image to upscale.");
                  }}>
                    Clear
                  </button>
                </Show>
              </div>
              <label
                class={["dropzone", { filled: !!sourceName() }]}
                onDragOver={(event) => event.preventDefault()}
                onDrop={drop(loadImage)}
              >
                <input
                  type="file"
                  accept="image/*"
                  onChange={(event) => {
                    const file = event.currentTarget.files?.[0];
                    if (file) loadImage(file);
                  }}
                />
                <strong>{sourceName() ?? "Drop an image"}</strong>
                <span>
                  {source()
                    ? formatBytes(source()!.size)
                    : "PNG, JPEG, WebP, BMP or TIFF. The file never leaves this tab."}
                </span>
              </label>
            </section>

            <section class="card settings">
              <div class="card-head">
                <h2>Settings</h2>
              </div>
              <div class="field">
                <span>Backend</span>
                <div class="segmented two">
                  <button
                    class={{ active: backend() === "webgpu" }}
                    disabled={!hasWebGpu()}
                    onClick={() => chooseBackend("webgpu")}
                  >
                    GPU · WebGPU
                  </button>
                  <button
                    class={{ active: backend() === "flex" }}
                    onClick={() => chooseBackend("flex")}
                  >
                    CPU · flex
                  </button>
                </div>
              </div>
              <div class="field">
                <span>Output scale</span>
                <div class="segmented">
                  {SCALES.map((choice) => (
                    <button
                      class={{ active: scale() === (choice.value as number | null) }}
                      onClick={() => setScale(choice.value as number | null)}
                    >
                      {choice.label}
                    </button>
                  ))}
                </div>
              </div>
              <label class="toggle">
                <input
                  type="checkbox"
                  checked={tiling()}
                  onChange={(event) => setTiling(event.currentTarget.checked)}
                />
                <span>
                  Tiled inference
                  <small>256 px tiles keep large frames inside the device's memory budget.</small>
                </span>
              </label>
              <button class="primary" disabled={busy() || !source() || !modelInfo()} onClick={() => void upscale()}>
                {busy() ? "Upscaling…" : "Upscale"}
              </button>
            </section>
          </aside>

          <section class="stage">
            <Show
              when={sourceUrl()}
              fallback={
                <div class="empty">
                  <span class="empty-mark">増</span>
                  <h2>Drop an image to begin</h2>
                  <p>
                    Drop an image, then upscale. The built-in checkpoint is already loaded,
                    and you can replace it above. The comparison view lets you drag between
                    the original and the result.
                  </p>
                </div>
              }
            >
              <div class="viewer">
                <Show
                  when={resultUrl()}
                  fallback={
                    <div class="single">
                      <img src={sourceUrl()!} alt={sourceName() ?? "original"} />
                      <span class="view-label">Before</span>
                    </div>
                  }
                >
                  <div
                    class="compare"
                    onPointerMove={trackSplit}
                    onPointerDown={trackSplit}
                    onPointerLeave={() => setDivider(50)}
                  >
                    <img class="original" src={sourceUrl()!} alt="original" />
                    <img
                      class="upscaled"
                      src={resultUrl()!}
                      alt="upscaled"
                      style={{ "clip-path": `inset(0 0 0 ${divider()}%)` }}
                    />
                    <span class="view-label left">Before</span>
                    <span class="view-label right">After</span>
                    <div class="divider" style={{ left: `${divider()}%` }} />
                    <Show when={divider() > 2 && divider() < 98}>
                      <div class="divider-handle" style={{ left: `${divider()}%` }}>
                        <svg
                          viewBox="0 0 24 24"
                          width="14"
                          height="14"
                          fill="none"
                          stroke="currentColor"
                          stroke-width="2"
                          stroke-linecap="round"
                          stroke-linejoin="round"
                          aria-hidden="true"
                        >
                          <path d="M9 7l-5 5 5 5" />
                          <path d="M15 7l5 5-5 5" />
                        </svg>
                      </div>
                    </Show>
                  </div>
                  <div class="compare-controls">
                    <p class="compare-hint">Move the pointer over the image to compare.</p>
                    <div class="result-meta">
                      <span>
                        {resultDims() ? `${resultDims()![0]} × ${resultDims()![1]}` : "Result"}
                        {" · "}
                        {formatBytes(resultBytes())}
                        {elapsed() ? ` · ${elapsed()!.toFixed(1)}s` : ""}
                      </span>
                      <a
                        class="primary download"
                        href={resultUrl()}
                        download={`${stem(sourceName() ?? "image")}_maizou.png`}
                      >
                        Download PNG
                      </a>
                    </div>
                  </div>
                </Show>
              </div>
            </Show>
          </section>
        </section>

        <footer class={["status", { error: !!error(), busy: busy() }]}>
          <span class="dot" />
          <span>{error() ?? status()}</span>
          <Show when={error() && backend() === "webgpu" && hasWebGpu()}>
            <button class="link fallback" onClick={() => chooseBackend("flex")}>
              Try the CPU fallback
            </button>
          </Show>
        </footer>
      </Show>
    </main>
  );
}
