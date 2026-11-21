/// <reference lib="webworker" />

import init, { WebUpscaler } from "./wasm/maizou_web.js";
import type { WorkerRequest, WorkerResponse } from "./protocol";

let initialized: Promise<unknown> | undefined;
let upscaler: WebUpscaler | undefined;

const scope = self as DedicatedWorkerGlobalScope;

function post(message: WorkerResponse, transfer: Transferable[] = []) {
  scope.postMessage(message, transfer);
}

function message(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

scope.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const request = event.data;
  try {
    if (request.type === "load" || request.type === "load-default") {
      initialized ??= init();
      await initialized;

      // Load first, then release the previous model: a failed load leaves the
      // old upscaler usable instead of a freed pointer behind.
      const next =
        request.type === "load"
          ? await WebUpscaler.load(new Uint8Array(request.model), request.backend)
          : await WebUpscaler.loadDefault(request.backend);
      upscaler?.free();
      upscaler = next;
      post({
        id: request.id,
        ok: true,
        type: "loaded",
        info: {
          arch: upscaler.archName,
          scale: upscaler.scale,
          parameters: upscaler.numParameters,
          backend: upscaler.backend as "webgpu" | "flex",
        },
      });
      return;
    }

    if (!upscaler) {
      throw new Error("Load a .safetensors checkpoint before upscaling");
    }
    const png = await upscaler.upscale(
      new Uint8Array(request.image),
      request.tile,
      request.outscale ?? undefined,
    );
    const buffer = png.buffer as ArrayBuffer;
    post({ id: request.id, ok: true, type: "result", png: buffer }, [buffer]);
  } catch (error) {
    post({ id: request.id, ok: false, error: message(error) });
  }
};
