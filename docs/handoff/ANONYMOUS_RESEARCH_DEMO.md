# Anonymous research-demo frontend

December 6, 2026. Supersedes the access-key frontend integration reports.

## Changes

- Removed the password screen, Lock demo button, in-memory key store and
  401-triggered access transitions. All application routes mount directly.
- Removed credential injection from Fetch, multipart XHR and the local Vite
  proxy. The proxy no longer reads an API-key environment variable. Anonymous
  Fetch explicitly omits cookies. Standard HTTP errors/retries remain.
- Replaced authentication modules/tests with a small anonymous API transport
  retaining `VITE_API_BASE`. Removed access-screen CSS and obsolete operator/tool
  instructions. Preserved the hero, source/geometry checks, native meshes,
  refinement integration, measurements, exports and genuine research results.

## Public data boundary and configuration

Only authorized de-identified research MRI may be used. The public build must
connect to a separate research-demo database and storage directory. Never point
it or a public tunnel at an existing private study store. Frontend filters cannot
protect private API records or file endpoints. No private studies were copied
into the public demo or assets by this work. The upload form now explicitly
limits inputs to authorized de-identified research MRI.

The operator confirmed they are preparing an authentication-disabled backend
with isolated research-demo storage/database. No backend code, environment,
storage settings, research process or experiment was changed by this work.

Local default: `VITE_API_BASE=/api/v1`, proxied to `ONCOSCOPE_API_TARGET` or
`http://127.0.0.1:8000`, without added credentials. Vercel Root Directory remains
`frontend`, build `npm run build`, output `dist`, with existing SPA routing.
Set `VITE_API_BASE` to the current isolated public HTTPS demo API including
`/api/v1`, then rebuild/redeploy. There is no hardcoded public API address or
serverless upload proxy. The backend must independently allow anonymous requests,
exact frontend origins, GET/POST/DELETE/OPTIONS, and Content-Type preflights.

## Verification

- Typecheck and ESLint passed.
- **36 unit tests passed**, six files, including anonymous submission, deletion,
  polling, sources, measurements, masks, meshes, multipart XHR and download errors.
- Production build passed with the local default and a configurable external
  HTTPS API base (`https://research-demo.invalid/api/v1`, reserved for isolated
  testing). Existing large medical-codec chunk advisory remains.
- **Two production-bundle browser scenarios passed**: anonymous upload/submission
  route contracts plus genuine MRI/segmentation/mesh/download loading, and a
  regression proving backend 401s never reinstate an access screen.
- Every intercepted request is checked for absence of API-key/Authorization
  headers. The actual file selected is authorized de-identified
  `BraTS-MET-00090-000` MRI; NiiVue verifies its identity/alignment, Three.js renders
  its genuine saved GLB, and JSON/NIfTI/GLB downloads retain genuine saved bytes.
  [Screenshot](../../frontend/artifacts/anonymous-demo/anonymous-genuine-assets.png).

The isolated upload/job responses test frontend transport contracts and do not
claim new inference. At initial verification port 8000 was offline and the old
Cloudflare hostname did not resolve. The operator stated the replacement public
API was unavailable and instructed frontend work to continue. Two active research
evaluation/training processes were detected; no competing CPU inference was
launched and no process was interrupted. Live unauthenticated end-to-end inference
remains to be verified on the replacement isolated API when it is available and
research compute is free. No predictions or experiment results were fabricated.
