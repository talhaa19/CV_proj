# For Codex: the frontend served by FastAPI (offline demo)

December 6, 2026. No frontend source file was changed. This note covers
the second way the frontend is now built and served, and what keeps it
working.

## Two build modes, one source

| | Vercel (unchanged) | Offline demo (new) |
|---|---|---|
| Build | Vercel runs `npm run build` with `VITE_API_BASE=https://<api>/api/v1` | `npm run build` with `VITE_API_BASE` unset |
| API base in the bundle | the public API URL | `/api/v1`, the default in `src/api-transport.ts` |
| Served by | Vercel | FastAPI itself, when `ONCOSCOPE_FRONTEND_DIST` points at `frontend/dist` |
| Backend | port 8000 behind Cloudflare Tunnel, API key | `127.0.0.1:8765`, separate demo database, no key |

Offline build on Windows:

```powershell
cd frontend
Remove-Item Env:VITE_API_BASE -ErrorAction SilentlyContinue
npm run build
```

`scripts/build_portable_demo.py` copies `frontend/dist` into the bundle and
refuses a build whose JavaScript contains an absolute `.../api/v1` URL;
`scripts/demo/democtl.py verify` checks the same on the demo laptop. A
`dist` built for Vercel therefore cannot end up in the offline ZIP by
mistake.

## How FastAPI serves it

`oncoscope/api/frontend.py`, used by the 404 handler in
`oncoscope/api/main.py`:

- API routes always win. A GET or HEAD that matches no route and is not
  under `/api` returns the file at that path in `dist`, or `index.html`
  when the last path segment has no file extension (client-side routes).
- A missing path with an extension (`/assets/old-hash.js`) is a JSON 404,
  not `index.html`.
- `dist/assets/*` is sent with `Cache-Control: public, max-age=31536000,
  immutable`; `index.html` and the rest with `no-cache`.

## What frontend changes must keep

1. Every API call goes through `apiBase` / `apiFetch`, with the `/api/v1`
   default. No other hard-coded API host.
2. No runtime request to another origin (CDN fonts or scripts, analytics,
   remote images, map tiles): the demo laptop has no internet. Fonts come
   from `@fontsource-variable` and are bundled, which is what is needed.
3. Client-side routes must not start with `/api` and their last segment
   must not contain a dot, or FastAPI treats them as API paths or files.
4. The app is served at the root of its origin: keep Vite's default
   `base: "/"`.
5. Everything under `public/` ships in the ZIP; keep large captures out of
   it.

## Checking a change against the served build

Build as above, start the demo backend from the repository
(`.venv\Scripts\python.exe scripts\demo\democtl.py start`, which uses
`demo_data\` and port 8765, never the main database), and open
<http://127.0.0.1:8765/>. Stop it with `scripts\demo\democtl.py stop`.

The Playwright specs have not been run against this server. Because the
frontend and the API share its origin, `ONCOSCOPE_TEST_BASE_URL=http://127.0.0.1:8765`
should work, with live specs writing only to the demo database; a long run
may hit the demo's rate limits (600 requests and 60 writes per minute),
which can be raised by setting `ONCOSCOPE_RATE_LIMIT_PER_MINUTE` and
`ONCOSCOPE_WRITE_RATE_LIMIT_PER_MINUTE` before starting.
