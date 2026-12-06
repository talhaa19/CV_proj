import { defineConfig, type ProxyOptions } from "vite";
import react from "@vitejs/plugin-react";

// Local /api proxy for `npm run dev` and `vite preview`. When the backend runs
// with ONCOSCOPE_API_KEY, set the same variable for Vite and the proxy adds the
// X-API-Key header on the server side. The key is read from the shell, never
// bundled (it has no VITE_ prefix), so the browser never sees it. Anyone who
// can reach this dev server can use the API, so keep it on loopback.
const apiKey = process.env.ONCOSCOPE_API_KEY?.trim();
const api: ProxyOptions = {
  target: process.env.ONCOSCOPE_API_TARGET || "http://127.0.0.1:8000",
  changeOrigin: true,
  ...(apiKey ? { headers: { "X-API-Key": apiKey } } : {}),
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
