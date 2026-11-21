export type Backend = "webgpu" | "flex";

export interface ModelInfo {
  arch: string;
  scale: number;
  parameters: number;
  backend: Backend;
}

export type WorkerRequest =
  | { id: number; type: "load"; model: ArrayBuffer; backend: Backend }
  | { id: number; type: "load-default"; backend: Backend }
  | { id: number; type: "upscale"; image: ArrayBuffer; tile: number; outscale: number | null };

export type WorkerResponse =
  | { id: number; ok: true; type: "loaded"; info: ModelInfo }
  | { id: number; ok: true; type: "result"; png: ArrayBuffer }
  | { id: number; ok: false; error: string };
