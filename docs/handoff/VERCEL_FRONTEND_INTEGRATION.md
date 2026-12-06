# Vercel frontend authentication integration

**Historical report, superseded by [ANONYMOUS_RESEARCH_DEMO.md](ANONYMOUS_RESEARCH_DEMO.md).**
The authentication screen and key-handling code described below have been removed.

December 6, 2026. Backend base: commit `85a0636`; existing model/research unchanged.

- `VITE_API_BASE` accepts the full HTTPS `/api/v1` endpoint, retaining `/api/v1`
  and the existing Vite proxy as the localhost default.
- A minimal password prompt checks capabilities before unlocking. No accounts,
  registration, cookies, localStorage, sessionStorage or VITE key variable.
- The key exists only in memory. Reload, Lock demo, or a 401 clears access.
  Lock/new access cancels/clears cached queries and uploaded-source memory.
- Shared authenticated Fetch handles JSON, POST/DELETE, polling, measurements,
  source MRI, exported NIfTI, all mesh regions and binary/JSON downloads. XHR
  attaches the same X-API-Key for multipart upload without overriding its boundary.
- NiiVue receives authenticated File/ArrayBuffer data. Three.js receives an
  authenticated GLB buffer via parseAsync. Neither renderer must navigate to a
  protected URL without headers. Public landing assets receive no key.
- `frontend/vercel.json` configures Vite build/output and SPA deep links. Set
  Vercel Root Directory to `frontend` and the public API base as documented in
  [Claude's CORS handoff](CLAUDE_VERCEL_CORS.md). There are no upload functions or
  backend rewrites on Vercel.

## Verification boundaries

Concurrent uncommitted hero replacement work was preserved, including staged
deletions. Deployment verification uses an isolated export of tracked HEAD plus
only this integration's files at `D:\Projects\TZ_CV_Deploy_Verify_20261206`.
This avoids staging or relying on unrelated hero edits (whose capture script
currently reports unrelated lint globals in the shared working tree).

Typecheck, isolated lint, 32 unit tests and a production build using the actual
public tunnel API base passed. Unit checks cover JSON requests, job submission,
polling, source/mask/mesh paths, multipart XHR headers, download failures and key
expiration. The deployment credential is never read from disk or written to any
file. Test credentials are explicitly isolated, non-production fixture values.

The browser authentication regression serves genuine saved MRI, segmentation,
measurements and GLB bytes from the verified BraTS-MET-00090-000 result, behind
an isolated header-checking route fixture. It checks wrong-key retry, protected
source retrieval, NiiVue geometry/SHA verification, Three.js mesh loading,
JSON/NIfTI/GLB downloads, empty browser storage, locking and reload re-entry.
It passed against the production bundle: **1 browser scenario passed**, 19.7
seconds, using the public tunnel base in the bundle and intercepting protected
requests before they reach the live service. No new inference was launched.
Screenshot: [authenticated genuine assets](../../frontend/artifacts/deployment-integration/authenticated-genuine-assets.png).

Live tunnel health=200 and protected no-key access=401 were independently
verified. Live browser preflight currently returns 401 with no CORS headers;
that is a backend-owned deployment blocker. No production domain or valid demo
key was supplied, so successful live authenticated tunnel inference/assets or
an actual Vercel deployment are not claimed. Exact backend requirements are
communicated in [CLAUDE_VERCEL_CORS.md](CLAUDE_VERCEL_CORS.md).
