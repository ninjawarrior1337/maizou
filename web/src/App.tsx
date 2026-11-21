import {
  Errored,
  Show,
  createMemo,
  createSignal,
  isPending,
  latest,
  onFlush,
  onSettled,
} from "solid-js";
import { InferenceClient } from "./client";
import { createObjectUrl } from "./object-url";
import type { Backend, ModelInfo } from "./protocol";
import "./app.css";

const LOGO_URL = `${import.meta.env.BASE_URL}logo.svg`;
/** A browser capability, not state: it cannot change while the page lives. */
const HAS_WEBGPU = "gpu" in navigator;
const BUILT_IN = "realesr-general-x4v3";
const BUILT_IN_LABEL = `${BUILT_IN} (built-in)`;

const SCALES = [
  { label: "Native", value: null },
  { label: "2×", value: 2 },
  { label: "3×", value: 3 },
  { label: "4×", value: 4 },
] as const;

/** One upscale, snapshotted when the user asks for it. */
type UpscaleRequest = {
  image: File;
  tile: number;
  outscale: number | null;
  startedAt: number;
};

/** The PNG the worker produced, plus how long the round trip took. */
type UpscaledImage = {
  png: ArrayBuffer;
  seconds: number;
};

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

/**
 * The worker always answers with PNG, so the result dimensions come from the
 * IHDR chunk (width and height at bytes 16 and 20) instead of decoding the
 * image a second time.
 */
function pngSize(png: ArrayBuffer): readonly [number, number] | undefined {
  if (png.byteLength < 24) return undefined;
  const view = new DataView(png);
  return view.getUint32(12) === 0x49484452 // "IHDR"
    ? [view.getUint32(16), view.getUint32(20)]
    : undefined;
}

function CheckpointDropzone(props: {
  file: File | undefined;
  label: string;
  hint: string;
  busy: boolean;
  onFile: (file: File) => void;
}) {
  const accept = (event: DragEvent) => {
    event.preventDefault();
    const file = event.dataTransfer?.files?.[0];
    if (file) props.onFile(file);
  };

  return (
    <label
      class={["dropzone", { filled: !!props.file, busy: props.busy }]}
      onDragOver={(event) => event.preventDefault()}
      onDrop={accept}
    >
      <input
        type="file"
        accept=".safetensors"
        onChange={(event) => {
          const file = event.currentTarget.files?.[0];
          if (file) props.onFile(file);
        }}
      />
      <strong>{props.busy ? "Loading…" : props.label}</strong>
      <span>{props.hint}</span>
    </label>
  );
}

export default function App() {
  const client = new InferenceClient();

  const [backend, setBackend] = createSignal<Backend | undefined>(
    HAS_WEBGPU ? "webgpu" : undefined,
  );
  const [checkpoint, setCheckpoint] = createSignal<File>();
  const [image, setImage] = createSignal<File>();
  const [job, setJob] = createSignal<UpscaleRequest>();
  const [scale, setScale] = createSignal<number | null>(null);
  const [tiling, setTiling] = createSignal(true);
  const [divider, setDivider] = createSignal(50);
  /** Validation feedback for a file the app refused to take. */
  const [notice, setNotice] = createSignal<string>();

  async function loadCheckpoint(file: File | undefined, target: Backend) {
    return file
      ? client.load(await file.arrayBuffer(), target)
      : client.loadDefault(target);
  }

  /**
   * The checkpoint in the worker is derived from the backend and the chosen
   * file, so either input changing starts a load. `loadingValue` keeps the
   * first load from suspending the page: the cards show their own placeholder
   * while `model()` is undefined, and later swaps stay visible through
   * `isPending`. A rejected load throws to the `Errored` boundary below.
   */
  const model = createMemo(
    () => {
      const target = backend();
      return target ? loadCheckpoint(checkpoint(), target) : undefined;
    },
    { name: "model", loadingValue: undefined },
  );

  async function runUpscale(request: UpscaleRequest): Promise<UpscaledImage> {
    const png = await client.upscale(
      await request.image.arrayBuffer(),
      request.tile,
      request.outscale,
    );
    return { png, seconds: (performance.now() - request.startedAt) / 1000 };
  }

  /**
   * The last result, kept while the next one is in flight. A new request
   * replaces the previous one, and Solid drops the answer of a superseded run,
   * so a double click can never show the older image. `loadingValue` keeps the
   * first run from suspending the viewer: until it lands the stage keeps
   * showing the source image.
   */
  const output = createMemo(
    () => {
      const request = job();
      return request ? runUpscale(request) : undefined;
    },
    { name: "output", loadingValue: undefined },
  );

  const sourceUrl = createObjectUrl(image);
  const sourceName = () => image()?.name;

  const result = createMemo(
    () => {
      const finished = output();
      if (!finished) return undefined;
      const blob = new Blob([finished.png], { type: "image/png" });
      return {
        blob,
        dims: pngSize(finished.png),
        bytes: blob.size,
        seconds: finished.seconds,
      };
    },
    { name: "result" },
  );
  const resultUrl = createObjectUrl(() => result()?.blob);

  const resultLabel = () => {
    const finished = result();
    if (!finished) return "Result";
    const size = finished.dims
      ? `${finished.dims[0]} × ${finished.dims[1]}`
      : "Result";
    return `${size} · ${formatBytes(finished.bytes)} · ${finished.seconds.toFixed(1)}s`;
  };

  /**
   * These stay plain functions instead of memos: `isPending` reports on the
   * graph as it is now, so caching it in a memo freezes the answer and the
   * wait becomes invisible. Called from JSX, each read lands in that scope.
   */
  const modelBusy = () =>
    isPending(backend) || isPending(checkpoint) || model() === undefined;

  /** True from the click until the request's answer is on screen. */
  const upscaleBusy = () => isPending(job);

  /** The backend the user last picked, even while that switch is loading. */
  const pickedBackend = () => latest(backend);

  const checkpointHint = () => {
    const info = model();
    return info
      ? formatParams(info.parameters)
      : `The built-in ${BUILT_IN} loads automatically. Drop another checkpoint to replace it.`;
  };

  const imageHint = () => {
    const file = image();
    return file
      ? formatBytes(file.size)
      : "PNG, JPEG, WebP, BMP or TIFF. The file never leaves this tab.";
  };

  const status = () => {
    const message = notice();
    if (message) return message;
    if (upscaleBusy()) {
      return backend() === "webgpu"
        ? "Upscaling on the GPU…"
        : "Upscaling on the CPU (flex)…";
    }
    if (modelBusy()) {
      const file = checkpoint();
      return file ? `Loading ${file.name}…` : `Loading the built-in ${BUILT_IN}…`;
    }
    if (job()) return "Upscale complete.";
    const file = image();
    return file
      ? `${file.name} · ${formatBytes(file.size)}`
      : "Choose an image to upscale.";
  };

  function chooseBackend(next: Backend) {
    if (pickedBackend() === next) return;
    setNotice(undefined);
    setJob(undefined);
    setBackend(next);
  }

  function chooseCheckpoint(file: File) {
    if (!file.name.toLowerCase().endsWith(".safetensors")) {
      setNotice(
        "The browser can only read .safetensors checkpoints. Convert a .pth with `maizou convert`.",
      );
      return;
    }
    setNotice(undefined);
    setJob(undefined);
    setCheckpoint(file);
  }

  function useBuiltInCheckpoint() {
    setNotice(undefined);
    setJob(undefined);
    setCheckpoint(undefined);
  }

  function chooseImage(file: File) {
    if (!file.type.startsWith("image/")) {
      setNotice("Choose an image file (PNG, JPEG, WebP, BMP or TIFF).");
      return;
    }
    setNotice(undefined);
    // The previous result belongs to the previous image.
    setJob(undefined);
    setImage(file);
  }

  function clearImage() {
    setNotice(undefined);
    setJob(undefined);
    setImage(undefined);
  }

  function startUpscale() {
    const file = image();
    if (!file) {
      setNotice("Choose an image first.");
      return;
    }
    setNotice(undefined);
    setDivider(50);
    setJob({
      image: file,
      tile: tiling() ? 256 : 0,
      outscale: scale(),
      startedAt: performance.now(),
    });
  }

  function trackSplit(event: PointerEvent & { currentTarget: HTMLElement }) {
    const rect = event.currentTarget.getBoundingClientRect();
    if (rect.width === 0) return;
    const percent = ((event.clientX - rect.left) / rect.width) * 100;
    setDivider(Math.min(100, Math.max(0, percent)));
  }

  // The worker is started in the body above, so its teardown belongs to the
  // component's lifetime.
  onSettled(() => () => client.dispose());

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
          <span class={["badge", { ok: !!pickedBackend(), warn: !pickedBackend() }]}>
            {pickedBackend() === "webgpu"
              ? "WebGPU"
              : pickedBackend() === "flex"
                ? "CPU (flex)"
                : "WebGPU unavailable"}
          </span>
        </div>
      </header>

      <Show
        when={backend()}
        fallback={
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
        }
      >
        <Errored
          fallback={(failure, reset) => (
            <section class="notice">
              <h2>That did not work.</h2>
              <p>{errorMessage(failure())}</p>
              <div class="failure-actions">
                <button class="primary" onClick={reset}>
                  Try again
                </button>
                <Show when={checkpoint()}>
                  <button
                    class="link"
                    onClick={() => {
                      setCheckpoint(undefined);
                      // Land the write first, then retry the failed source.
                      onFlush(reset);
                    }}
                  >
                    Use the built-in checkpoint
                  </button>
                </Show>
                <Show when={backend() === "webgpu" && HAS_WEBGPU}>
                  <button class="link" onClick={() => chooseBackend("flex")}>
                    Try the CPU (flex) fallback
                  </button>
                </Show>
              </div>
              <CheckpointDropzone
                file={checkpoint()}
                label="Drop a different checkpoint"
                hint="A .safetensors file replaces the one that failed."
                busy={false}
                onFile={chooseCheckpoint}
              />
            </section>
          )}
        >
          <section class="workspace">
            <aside class="panel">
              <section class="card">
                <div class="card-head">
                  <h2>Checkpoint</h2>
                  <Show when={model()}>
                    {(info) => (
                      <span class="tag">
                        {info().arch} · x{info().scale}
                      </span>
                    )}
                  </Show>
                </div>
                <CheckpointDropzone
                  file={checkpoint()}
                  label={latest(checkpoint)?.name ?? BUILT_IN_LABEL}
                  hint={checkpointHint()}
                  busy={modelBusy()}
                  onFile={chooseCheckpoint}
                />
                <Show when={checkpoint()}>
                  <button class="link" onClick={useBuiltInCheckpoint}>
                    Use the built-in checkpoint
                  </button>
                </Show>
              </section>

              <section class="card">
                <div class="card-head">
                  <h2>Image</h2>
                  <Show when={image()}>
                    <button class="link" onClick={clearImage}>
                      Clear
                    </button>
                  </Show>
                </div>
                <label
                  class={["dropzone", { filled: !!image() }]}
                  onDragOver={(event) => event.preventDefault()}
                  onDrop={(event) => {
                    event.preventDefault();
                    const file = event.dataTransfer?.files?.[0];
                    if (file) chooseImage(file);
                  }}
                >
                  <input
                    type="file"
                    accept="image/*"
                    onChange={(event) => {
                      const file = event.currentTarget.files?.[0];
                      if (file) chooseImage(file);
                    }}
                  />
                  <strong>{sourceName() ?? "Drop an image"}</strong>
                  <span>{imageHint()}</span>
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
                      class={{ active: pickedBackend() === "webgpu" }}
                      disabled={!HAS_WEBGPU}
                      onClick={() => chooseBackend("webgpu")}
                    >
                      GPU · WebGPU
                    </button>
                    <button
                      class={{ active: pickedBackend() === "flex" }}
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
                        class={{ active: scale() === choice.value }}
                        onClick={() => setScale(choice.value)}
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
                <button
                  class="primary"
                  disabled={upscaleBusy() || modelBusy() || !image()}
                  onClick={startUpscale}
                >
                  {upscaleBusy() ? "Upscaling…" : "Upscale"}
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
                {(source) => (
                  <div class="viewer">
                    <Show
                      when={resultUrl()}
                      fallback={
                        <div class="single">
                          <img src={source()} alt={sourceName() ?? "original"} />
                          <span class="view-label">Before</span>
                        </div>
                      }
                    >
                      {(upscaled) => (
                        <>
                          <div
                            class="compare"
                            onPointerMove={trackSplit}
                            onPointerDown={trackSplit}
                            onPointerLeave={() => setDivider(50)}
                          >
                            <img class="original" src={source()} alt="original" />
                            <img
                              class="upscaled"
                              src={upscaled()}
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
                            <p class="compare-hint">
                              Move the pointer over the image to compare.
                            </p>
                            <div class="result-meta">
                              <span>{resultLabel()}</span>
                              <a
                                class="primary download"
                                href={upscaled()}
                                download={`${stem(sourceName() ?? "image")}_maizou.png`}
                              >
                                Download PNG
                              </a>
                            </div>
                          </div>
                        </>
                      )}
                    </Show>
                  </div>
                )}
              </Show>
            </section>
          </section>

          <footer
            class={["status", { error: !!notice(), busy: modelBusy() || upscaleBusy() }]}
          >
            <span class="dot" />
            <span>{status()}</span>
            <Show when={notice() && backend() === "webgpu" && HAS_WEBGPU}>
              <button class="link fallback" onClick={() => chooseBackend("flex")}>
                Try the CPU fallback
              </button>
            </Show>
          </footer>
        </Errored>
      </Show>
    </main>
  );
}
