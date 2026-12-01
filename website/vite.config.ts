import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";
import solid from "@solidjs/vite-plugin";

const root = fileURLToPath(new URL(".", import.meta.url));

export default defineConfig({
  plugins: [solid()],
  server: { host: "127.0.0.1", port: 5275, strictPort: true },
  build: {
    target: "es2022",
    outDir: "dist",
    rollupOptions: { input: { home: resolve(root, "index.html"), docs: resolve(root, "docs/index.html") } },
  },
});
