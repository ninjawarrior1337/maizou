import type { Backend, ModelInfo, WorkerResponse } from "./protocol";

type Pending = {
  resolve: (value: unknown) => void;
  reject: (error: Error) => void;
};

/**
 * A thin request/response client around the inference worker.
 *
 * The wasm module and the WebGPU device live in the worker, so a long
 * upscale never blocks the Solid render loop.
 */
export class InferenceClient {
  private worker: Worker;
  private pending = new Map<number, Pending>();
  private nextId = 1;

  constructor() {
    this.worker = new Worker(new URL("./worker.ts", import.meta.url), {
      type: "module",
      name: "maizou-inference",
    });
    this.worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
      const response = event.data;
      const pending = this.pending.get(response.id);
      if (!pending) return;
      this.pending.delete(response.id);
      if (!response.ok) {
        pending.reject(new Error(response.error));
      } else if (response.type === "loaded") {
        pending.resolve(response.info);
      } else {
        pending.resolve(response.png);
      }
    };
    this.worker.onerror = (event) => {
      this.failAll(new Error(event.message || "the inference worker crashed"));
    };
  }

  load(model: ArrayBuffer, backend: Backend): Promise<ModelInfo> {
    return this.call({ type: "load", model, backend }, [model]) as Promise<ModelInfo>;
  }

  loadDefault(backend: Backend): Promise<ModelInfo> {
    return this.call({ type: "load-default", backend }, []) as Promise<ModelInfo>;
  }

  upscale(image: ArrayBuffer, tile: number, outscale: number | null): Promise<ArrayBuffer> {
    return this.call({ type: "upscale", image, tile, outscale }, [
      image,
    ]) as Promise<ArrayBuffer>;
  }

  dispose() {
    this.worker.terminate();
    this.failAll(new Error("the inference worker was closed"));
  }

  private call(
    request:
      | { type: "load"; model: ArrayBuffer; backend: Backend }
      | { type: "load-default"; backend: Backend }
      | { type: "upscale"; image: ArrayBuffer; tile: number; outscale: number | null },
    transfer: Transferable[],
  ): Promise<unknown> {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ ...request, id }, transfer);
    });
  }

  private failAll(error: Error) {
    for (const pending of this.pending.values()) pending.reject(error);
    this.pending.clear();
  }
}
