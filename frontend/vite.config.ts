import { defineConfig, type ProxyOptions } from "vite";
import react from "@vitejs/plugin-react";

// Local development/preview proxy. No credentials are injected.
const api: ProxyOptions = {
  target: process.env.ONCOSCOPE_API_TARGET || "http://127.0.0.1:8000",
  changeOrigin: true,
};

export default defineConfig({
  plugins: [react()],
  // Local production-bundle verification; deployed hosts still need an /api reverse proxy.
  preview: {
    host: "127.0.0.1",
    port: 4173,
    strictPort: true,
    proxy: { "/api": api },
  },
  server: {
    watch: {
      ignored: [
        "**/artifacts/**",
        "**/playwright-report/**",
        "**/test-results/**",
      ],
    },
    proxy: { "/api": api },
  },
});
