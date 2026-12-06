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

The default API base `/api/v1` uses Vite's proxy to `127.0.0.1:8000`. Copy `.env.example` to `.env.local` for another API integration. Production can use a direct HTTPS API origin with backend CORS, or a same-origin reverse proxy. Keep the backend protected when publicly exposed.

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

- `/`: genuine MRI WebGL slice stack, same-plane modality selection, aligned source/prediction reveal, editable scientific schematics and a real workstation screenshot.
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

Actual seven-layer textures, four modality images and the prediction reveal were exported from authorized BRATS_004 frozen validation data and its genuine completed prediction. The stored upload's SHA-256 was checked against the original before pairing it with that job. `public/visual-kit/real/provenance.json` records hashes, voxel indices, spacing, channels and verified job/source associations. MSD Task01 derivatives retain CC BY-SA 4.0 attribution. No held-out test images or labels were used.

Reproduce assets with the existing backend running:

```powershell
cd D:\Projects\TZ_CV_Proj
.venv\Scripts\python.exe frontend\tools\prepare_demo.py
cd frontend
node tools/capture-assets.mjs
```

Preparation invokes the supplied Python exporter, reads authorized sources and writes frontend assets only. It does not train, alter checkpoints or change research experiments. The capture tool records the actual renderer and improved workstation. Original kit instructions are under `docs/visual-kit/`.

## Scientific and rendering boundaries

- Hero: textured axial planes with illustrative exploded spacing, not volumetric ray casting. Drag, arrows, Ctrl+wheel, separation and reset work. Reduced motion and missing WebGL use genuine static imagery.
- Segmentation: `[X,Y,Z,3]`, TC=0, WT=1, ET=2. These overlapping binary regions are not a scalar label map and their volumes must not be added.
- Measurements: mm³ / 1000 = mL. Backend centroids/bounds are voxel coordinates; physical dimensions are mm.
- Source anatomy: original files remain in browser memory only. Known hashes must match; unknown historical sources require operator identity confirmation. Dimensions and affine must match independently. Geometry alone does not prove patient identity.
- Local attachment does not transmit the MRI again. Reloading discards the in-memory file. Historical retrieval and authoritative original-file hashes remain backend gaps.
- Meshes: actual tumor-only GLBs retain shared native mesh coordinates. Opacity, wireframe and camera controls do not smooth or deform geometry. No unrelated generic brain model is added.
- Missing WebGL2: a genuine CPU-decoded source slice is shown when available; native masks and backend downloads remain available. Context restoration recreates resources.
- Predicted differences do not establish accuracy improvement. Pretrained checkpoint overlap remains unresolved.

`api.ts` centralizes typed abortable requests, runtime checks, polling, uploads and downloads. TanStack Query refreshes capabilities/registry/experiments every 30 seconds and on focus. Imported student availability enables improved/comparative modes automatically. Registered result arms/conditions/metrics and supplied epoch histories are discovered from actual data.

`anatomy.tsx` uses one NiiVue context for three linked planes. `geometry.ts` makes native voxel-to-mm conversion explicit. `mesh.tsx` refines the supplied Three.js adapter with region controls and on-demand rendering. Pixel ratios are capped; obsolete requests, observers, textures, materials and geometries are cleaned up. Heavy imaging/mesh/research modules are lazy-loaded. The native hero renderer is about 7 kB before gzip.

## Checks and evidence

```powershell
npm run typecheck
npm run lint
npm test
npm run build
npx playwright install chromium
npm run test:e2e
```

Playwright needs the existing backend and frontend running. Live tests create an authorized validation study and run real CPU inference. Isolated errors are simulated only inside Playwright interception; no mock backend runs in the app. Installed Chrome/Edge smoke tests, WebGL interaction/fallback, identity checks, exports and responsive layouts are covered.

See `FRONTEND_VERIFICATION.md`, `VISUAL_KIT_INTEGRATION.md`, `FRONTEND_BACKEND_GAPS.md` and `artifacts/enhancement/`. Earlier screenshots are under `artifacts/before/`; current principal screenshots are under `artifacts/`.
