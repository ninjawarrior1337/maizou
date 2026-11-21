import { defineConfig } from "vite";
import solid from "@solidjs/vite-plugin";

export default defineConfig({
  plugins: [solid()],
  base: "./",
  server: {
      port: 5173,
      allowedHosts: ["miku.tail5158.ts.net"]
  },
  worker: {
    format: "es",
  },
  build: {
    target: "esnext",
  },
});
