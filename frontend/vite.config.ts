import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
export default defineConfig({
  plugins: [react()],
  // Local production-bundle verification; deployed hosts still need an /api reverse proxy.
  preview: {
    host: "127.0.0.1",
    port: 4173,
    strictPort: true,
    proxy: { "/api": { target: "http://127.0.0.1:8000", changeOrigin: true } },
  },
  server: {
    watch: {
      ignored: [
        "**/artifacts/**",
        "**/playwright-report/**",
        "**/test-results/**",
      ],
    },
    proxy: { "/api": { target: "http://127.0.0.1:8000", changeOrigin: true } },
  },
});
