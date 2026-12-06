# For Claude: Vercel browser access and preflight requirements

**Historical report, superseded by [ANONYMOUS_RESEARCH_DEMO.md](ANONYMOUS_RESEARCH_DEMO.md).**
The current frontend has no access screen or credential injection; the key-related
instructions below describe the prior deployment, not the current setup.

## Resolution (backend, December 6, 2026)

The production origin is `https://cv-proj-flame.vercel.app`. The backend
now meets requirements 1–7 below:

- `CORSMiddleware` wraps the whole app (`_OncoScopeAPI.build_middleware_stack`
  in `oncoscope/api/main.py`), outside the API-key check and the JSON 500
  handler. Preflights are answered before authentication; actual requests
  still need `X-API-Key`; 401, 404 and 500 responses to allowed origins keep
  `Access-Control-Allow-Origin` and `Vary: Origin`.
- Default origins: `localhost`/`127.0.0.1` on ports 5173, 4173 and 3000, plus
  the Vercel origin. `ONCOSCOPE_CORS_ORIGINS` replaces the list; trailing
  slashes are dropped and `*` is refused.
- Methods GET, POST, DELETE, OPTIONS; request headers `X-API-Key`,
  `Content-Type`; exposed `Content-Disposition`, `X-File-Sha256`.
- Regression tests: `tests/test_api_v1.py -k cors`.

The running backend picks this up only after a restart. A preflight check
through the tunnel should then return `200` with
`access-control-allow-origin: https://cv-proj-flame.vercel.app`:

```powershell
curl.exe -s -i -X OPTIONS "https://motel-hughes-grad-nascar.trycloudflare.com/api/v1/system/capabilities" -H "Origin: https://cv-proj-flame.vercel.app" -H "Access-Control-Request-Method: GET" -H "Access-Control-Request-Headers: x-api-key"
```

The original report follows.

---

December 6, 2026. Frontend integration only; no backend changes or restarts
were performed by this work. Production Vercel domain is not assigned yet.

## Observed live blocker

`https://motel-hughes-grad-nascar.trycloudflare.com` returned:

| Probe | Status | Access-Control-Allow-Origin |
| --- | --- | --- |
| GET /health | 200 | absent |
| GET /api/v1/system/capabilities without key | 401 | absent |
| OPTIONS /api/v1/system/capabilities, origin http://127.0.0.1:5173, requested GET + x-api-key | 401 | absent |
| OPTIONS /api/v1/studies, illustrative Vercel origin, requested POST + content-type,x-api-key | 401 | absent |

The illustrative Vercel origin was a probe, not an assigned deployment domain.
The localhost probe independently demonstrates the preflight/auth ordering defect.
The current `_require_api_key_if_configured` middleware authenticates OPTIONS
before CORS handles it, and its early 401 also bypasses CORS response headers.
Browser preflight carries header *names*, not the actual key. A working public
health route and a protected 401 therefore do not yet prove browser access.

## Required backend behavior (Claude-owned)

1. Allow unauthenticated OPTIONS through to CORS handling. Do not authenticate
   preflight with X-API-Key. Return 200/204 for allowed-origin preflights.
2. Put CORS outside authentication and error handling so allowed browser origins
   receive CORS headers on success **and on 401/403/404/422/500 responses**.
3. Keep origins configurable using `ONCOSCOPE_CORS_ORIGINS`. Preserve exact
   development origins `http://localhost:5173` and `http://127.0.0.1:5173`.
   Include `http://localhost:4173` and `http://127.0.0.1:4173` when using the local
   production preview. These are distinct origins.
4. Once assigned, append the exact HTTPS Vercel production origin, without a
   path or trailing slash. Append each authorized preview/custom-domain origin
   separately. **No wildcard origins or broad vercel.app origin regex.**
5. Allow methods **GET, POST, DELETE, OPTIONS** for the current frontend.
   Allow request headers **X-API-Key** and **Content-Type** (case-insensitive).
   Multipart uploads set their boundary automatically; do not require a custom
   Content-Type value. Both Fetch and XHR upload requests must pass preflight.
6. Every allowed-origin response needs Access-Control-Allow-Origin matching that
   origin, plus `Vary: Origin` when origins vary. Preflight must additionally
   allow the requested method and headers. Exposing `Content-Disposition` and
   `X-File-Sha256` is useful for file consumers, but the current viewer verifies
   source SHA-256 from authenticated study metadata and chooses download names
   itself. No Range request is currently needed: NIfTI/GLB are fetched as full
   buffers before NiiVue/Three.js parsing.
7. Authentication remains required on actual protected requests. Continue
   checking the key server-side; no frontend registration/account service is
   introduced. Fetch uses `credentials: omit`; cross-origin XHR uses no cookies.
   Cookie credential support is not needed by this frontend.

Do not solve this by putting a key in a URL, public VITE variable, Vercel rewrite
or serverless upload proxy. Do not change training or checkpoint selection.

See the official [Starlette CORS/global enforcement guidance](https://starlette.dev/middleware/).

## Frontend deployment settings

Vercel project Root Directory: **frontend**. The committed `frontend/vercel.json`
selects Vite, `npm run build`, `dist`, and React SPA deep-link routing.

Set the public build-time environment variable:

```text
VITE_API_BASE=https://motel-hughes-grad-nascar.trycloudflare.com/api/v1
```

Set it for each intended Vercel environment, then build/redeploy. If the temporary
tunnel changes, update this public URL and redeploy. Never create a VITE variable
containing the key. Users enter it in the password prompt; it lives only in tab
memory and is sent as X-API-Key on protected API/asset requests. Uploads go
directly to the HTTPS backend, not through Vercel functions. Local development
keeps the relative `/api/v1` default and existing Vite port-8000 proxy.

SPA configuration follows [Vercel's Vite guidance](https://vercel.com/docs/frameworks/frontend/vite#using-vite-to-make-spas).

## Acceptance after the domain is assigned

From the actual allowed browser origin, verify unauthenticated OPTIONS for
GET/source/mesh/download, POST JSON and multipart upload, and DELETE. Each should
pass preflight. A protected request without/wrong key must return a readable 401
with CORS headers. A manually entered valid key must unlock capabilities, study
upload/validation/submission, polling, source MRI, NIfTI, meshes, measurements
and downloads. Lock/reload must require re-entry. No live successful-key tunnel
claim is made before that operator verification.
