# OncoScope 3D frontend

React, TypeScript and Vite workstation connected to the existing FastAPI backend. No login, paid services, external rendering or default mock data.

## Windows startup

```powershell
cd D:\Projects\TZ_CV_Proj\frontend
npm ci
.\start.ps1
```

Open http://127.0.0.1:5173. The script reuses an existing backend or starts the repository's Python 3.12 environment on loopback port 8000. Ctrl+C stops Vite and a backend owned by that script; a pre-existing backend is left running. No second frontend is required.

For separate terminals:

```powershell
cd D:\Projects\TZ_CV_Proj
.venv\Scripts\python.exe -m uvicorn oncoscope.api.main:app --host 127.0.0.1 --port 8000
```

```powershell
cd D:\Projects\TZ_CV_Proj\frontend
npm run dev
```

The default API base `/api/v1` uses Vite's proxy to `127.0.0.1:8000`. If the backend runs with `ONCOSCOPE_API_KEY`, set the same variable in the shell that starts Vite: the proxy then adds `X-API-Key` on the server side, so the key never reaches the browser or the bundle. Anyone who can reach that Vite server can then use the API, so keep it on loopback. `ONCOSCOPE_API_TARGET` points the proxy at a different local backend. Copy `.env.example` to `.env.local` for another API integration. Production can use a direct HTTPS API origin with backend CORS, or a same-origin reverse proxy. Keep the backend protected when publicly exposed.

## Vercel research demo

Set project **Root Directory = frontend**. `vercel.json` selects Vite,
`npm run build`, `dist` and SPA deep-link routing. Set the public build-time
variable `VITE_API_BASE=https://motel-hughes-grad-nascar.trycloudflare.com/api/v1`.
Rebuild when the temporary tunnel changes. MRI uploads and all API/assets go
directly to this HTTPS origin; no Vercel serverless upload proxy is used.

Enter the research team's key in the app's password prompt. It is held only in
tab memory, sent as `X-API-Key`, and cleared on reload/Lock demo/401. Never add a
key to VITE variables, source code, browser storage or a URL. Unprotected local
development keeps working; a protected localhost backend prompts after 401.
The backend must allow the exact localhost and eventual Vercel origins and
unauthenticated OPTIONS preflights. See
[Claude's exact CORS handoff](../docs/handoff/CLAUDE_VERCEL_CORS.md) and
[verification boundaries](../docs/handoff/VERCEL_FRONTEND_INTEGRATION.md).

`VITE_API_BASE` is embedded at build time. The default relative `/api/v1`
works in production only when the hosting server reverse-proxies `/api`
to the backend; Vite's development proxy is not shipped in `dist`.
For an independently hosted API, set its full HTTPS `/api/v1` URL before
building and configure that backend's allowed frontend origin separately.
Never embed `127.0.0.1:8000` as the API base for remote clients.
`npm run build` followed by `npx vite preview` serves the actual production
bundle locally on port 4173 with a local `/api` proxy to the existing backend.
Preview is a local acceptance check, not a public deployment server.

## Product experiences

- `/`: a 3D brain surface reconstructed from a deployed AdaMM case's MRI, shown alone or with that job's predicted edema; same-plane modality selection, aligned source/prediction reveal, editable scientific schematics and a real workstation screenshot. The landing never starts inference.
- `/workspace`: database statistics, compact MRI-led entry, recent studies/activity and direct resume.
- `/workspace/new`: combined 4D or separate 3D MRI, actual NIfTI/channel validation, genuine previews, upload progress and asynchronous inference.
- `/workspace/studies`: persistent paginated library, search/filter of the loaded page and direct workstation links.
- `/workspace/studies/:id`: metadata, analysis history and confirmed deletion.
- `/workspace/viewer/:id`: tumor-focused masks or original MRI anatomy with verified overlay, linked crosshairs, window/level, zoom, real meshes, measurements and binary exports.
- `/workspace/compare/:id`: persisted comparative mask variants and actual differences when a comparative job exists. Availability depends on an imported student checkpoint.
- `/workspace/research`: supplied condition/region/arm charts, patient selection, expandable searchable metrics and browser-generated CSV.
- `/workspace/experiments`: registered artifacts, supplied epoch histories and schema-flexible results.
- `/workspace/system`: readiness, capabilities, models and provenance; expandable hashes, source links and complete technical details.

The sidebar has a live Recent Analysis shortcut. Load Example Study opens the actual BRATS_004 result without fabricating a new job. Historical anatomy requires attaching the original scan. Complete original volumes are not published as example downloads.

## Visual kit and provenance

The supplied renderer/components are adapted under `src/visual-kit/`; SVGs and actual derivatives are under `public/visual-kit/`. Conceptual glass artwork and procedural textures are not presented as patient imagery. SVGs are method schematics, not results.

The landing's medical assets all come from one validation case, BraTS-MET-00090-000 (Pretreat-MetsToBrain-Masks, CC BY 4.0), and deployed AdaMM job `09a55765`:

- `public/visual-kit/adamm/brain/`: the hero's brain surface, reconstructed from the case's T1Gd MRI, and the job's unmodified ED mesh. Method, limitations and measurements are in `BRAIN_SURFACE_MESH.md`.
- `public/visual-kit/adamm/`: the AdaMM prediction overlay and a capture of the real workstation for that job, listed in `hero-assets.json`.
- `public/visual-kit/pretreat/`: four modality slices and the expert annotation overlay, labelled as ground truth.

Each folder's `provenance.json` records source hashes, affine and selection. `public/visual-kit/real/` keeps the earlier MSD BRATS_004 derivatives (CC BY-SA 4.0), which the workstation's identity check and the historical capture fallback still use. No held-out test images or labels were used.

Reproduce the AdaMM landing assets with the backend running and the app served (`npm run dev`):

```powershell
cd D:\Projects\TZ_CV_Proj
.venv\Scripts\python.exe frontend\scripts\export-deployed-adamm-assets.py
cd frontend
node tools/capture-workstation-preview.mjs
```

The exporter reads job `09a55765` from the backend and never runs inference. The capture tool opens that job's workstation on the GPU, waits for verified geometry, the ED mesh and the measurements, presses Focus Tumor and saves `adamm/workstation-preview.png`. The brain surface and its static render are rebuilt with `scripts/generate-brain-surface.py` and `tools/capture-brain-render.mjs`; see `BRAIN_SURFACE_MESH.md`.

The historical `real/` assets come from `tools/prepare_demo.py` and `tools/capture-assets.mjs`, which need the MSD Task01 `BRATS_004` source. None of these tools train, alter checkpoints or change research experiments. Original kit instructions are under `docs/visual-kit/`.

## Scientific and rendering boundaries

- Hero: an isosurface of one patient's T1Gd MRI, smoothed and simplified for display. It is anatomy, not a model output, and runs through the cortical grey matter rather than the pial surface. The ED mesh is the backend's, unmodified, false positives included; NET and ET are empty and not drawn. Drag, arrow keys, Ctrl+wheel, touch, pause, zoom and reset work. Reduced motion starts the brain still. Missing or software WebGL and context loss show a static render of the same surface.
- Segmentation: `[X,Y,Z,3]`, TC=0, WT=1, ET=2. These overlapping binary regions are not a scalar label map and their volumes must not be added.
- Measurements: mm³ / 1000 = mL. Backend centroids/bounds are voxel coordinates; physical dimensions are mm.
- Source anatomy: original files remain in browser memory only. Known hashes must match; unknown historical sources require operator identity confirmation. Dimensions and affine must match independently. Geometry alone does not prove patient identity.
- Local attachment does not transmit the MRI again. Reloading discards the in-memory file. Historical retrieval and authoritative original-file hashes remain backend gaps.
- Meshes: actual tumor-only GLBs retain shared native mesh coordinates. Opacity, wireframe and camera controls do not smooth or deform geometry. No unrelated generic brain model is added; the landing's surface comes from the same case's MRI.
- Missing WebGL2: a genuine CPU-decoded source slice is shown when available; native masks and backend downloads remain available. Context restoration recreates resources.
- Predicted differences do not establish accuracy improvement. Pretrained checkpoint overlap remains unresolved.

`api.ts` centralizes typed abortable requests, runtime checks, polling, uploads and downloads. TanStack Query refreshes capabilities/registry/experiments every 30 seconds and on focus. Imported student availability enables improved/comparative modes automatically. Registered result arms/conditions/metrics and supplied epoch histories are discovered from actual data.

`anatomy.tsx` uses one NiiVue context for three linked planes. `geometry.ts` makes native voxel-to-mm conversion explicit. `mesh.tsx` refines the supplied Three.js adapter with region controls and on-demand rendering. Pixel ratios are capped; obsolete requests, observers, textures, materials and geometries are cleaned up. Heavy imaging/mesh/research modules are lazy-loaded. The landing hero is a lazy 20 kB chunk (8 kB gzip) that shares the Three.js chunk (607 kB, 157 kB gzip) with the mesh viewer. While that downloads, a placeholder with the same frame shows the static render, so the page does not shift.

## Checks and evidence

```powershell
npm run typecheck
npm run lint
npm test
npm run build
npx playwright install chromium
npm run test:e2e
```

Playwright needs the existing backend and frontend running; `ONCOSCOPE_TEST_BASE_URL` points it at another frontend, and every API call in the specs goes through that origin. Live tests create an authorized validation study and run real CPU inference. Tests that attach the legacy MSD `BRATS_004` source skip when that file is not on the machine. `tests/brain-hero.spec.ts` blocks `/api` and needs only Vite. It runs Chromium on the GPU (ANGLE D3D11 on Windows) and skips the rotation-speed check on software renderers. `node tools/verify-hero.mjs` checks hero framing at 1920×1080, 1440×900, 1280×720 and 390×844 and writes screenshots to `artifacts/brain-hero/`. Isolated errors are simulated only inside Playwright interception; no mock backend runs in the app. Installed Chrome/Edge smoke tests, WebGL interaction/fallback, identity checks, exports and responsive layouts are covered.

See `FRONTEND_VERIFICATION.md`, `VISUAL_KIT_INTEGRATION.md`, `FRONTEND_BACKEND_GAPS.md` and `artifacts/enhancement/`. Earlier screenshots are under `artifacts/before/`; current principal screenshots are under `artifacts/`.
