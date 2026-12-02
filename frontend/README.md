# OncoScope 3D frontend

React + TypeScript + Vite research workstation. Connects to the existing FastAPI application without changing Python source. No authentication, external analytics, mock backend or medical-data browser persistence.

## Windows startup

From `D:\Projects\TZ_CV_Proj\frontend`:

```powershell
npm ci
.\start.ps1
```

The script checks for an existing backend, starts the documented Python 3.12 environment only when needed, and runs Vite on loopback. Open http://127.0.0.1:5173. Ctrl+C stops Vite; a backend started by the script is also stopped in its finally block. Existing backend processes are left running.

Separate terminals, if preferred:

```powershell
cd D:\Projects\TZ_CV_Proj
.venv\Scripts\python.exe -m uvicorn oncoscope.api.main:app --host 127.0.0.1 --port 8000
```

```powershell
cd D:\Projects\TZ_CV_Proj\frontend
npm run dev
```

Copy `.env.example` to `.env.local` for a different API base. The default `/api/v1` uses Vite's loopback proxy to port 8000. Production hosting must serve the SPA fallback and reverse-proxy `/api` to a privately reachable backend. Do not expose the unauthenticated backend publicly.

## Pages

- `/`: editorial landing with explicitly reserved PNG spaces.
- `/workspace`: real dashboard counts, recent studies and job activity.
- `/workspace/new`: 4D or four separately assigned 3D MRI files, upload progress, validation and inference submission.
- `/workspace/studies`: paginated persistent library; search/filter apply to the loaded page.
- `/workspace/studies/:id`: source modality metadata, associated analyses and confirmed deletion.
- `/workspace/viewer/:id`: asynchronous jobs, three native mask planes, region measurements, local MRI and real GLB reconstruction.
- `/workspace/compare/:id`: synchronized comparative axial masks, region volume/component differences and supplied execution comparisons.
- `/workspace/research`: measured robustness, metric chart, patient/condition filters, provenance and registered experiments.
- `/workspace/experiments`: paginated experiment history and schema-flexible supplied results.
- `/workspace/system`: readiness, device, capability strings, model registry and dataset provenance.

## PNG handoff

See `public/assets/PNG_ASSET_GUIDE.md`. Add `hero-volume.png` and `workstation-preview.png` to `frontend/public/assets/`. The components automatically load these filenames; no code change is needed. Until then, the spaces remain labeled. No generated clinical image is included. Use a genuine workstation screenshot for the product preview; generated artwork must not imply an executed medical prediction.

## Architecture

- `src/api.ts`: typed contracts, structured errors, abortable queries, active-job polling, XHR upload progress and binary downloads.
- `src/pages.tsx`: landing, persistent shell, dashboard, studies, upload and live system views.
- `src/viewer.tsx`: lazy workstation; NiiVue 0.69 handles NIfTI decoding, four-dimensional frames and geometry-checked local overlays.
- `src/mesh.tsx`: Three.js GLTFLoader, on-demand OrbitControls rendering, ResizeObserver and GPU cleanup.
- `src/research.tsx`, `robustness-chart.tsx`: actual research tables, finite-value means and dynamic experiment artifacts.
- `src/ui.tsx`: shared components and Radix accessible confirmation dialog.
- `src/style.css`: ink, off-white and restrained scientific colors, responsive layout, visible keyboard focus, reduced motion and local variable fonts.

WT / TC / ET are overlapping binary regions. The exported NIfTI is `[X,Y,Z,3]` with **TC=0, WT=1, ET=2**. Volume in mL is mm³ / 1000. Centroids/bounds from the backend are voxel coordinates; physical dimensions are mm. Comparisons are prediction differences, not proof of improved accuracy.

Source files are kept only in a module-level in-memory map after upload. Reloading discards them. Historical studies require explicit original-file reattachment. A four-channel input uses MSD ordering FLAIR, T1w, T1gd, T2w; individual inputs keep explicit modality assignments. Only a spatial shape and affine match permits overlays. Backend mask PNGs are never composited over MRI screenshots.

Model capabilities and registry refresh every 30 seconds and on window focus. A genuine imported student checkpoint enables improved/comparative controls automatically. Registered experiment result dictionaries are rendered recursively, retaining new arms, conditions, training histories, confidence intervals and cohort metadata. The frontend cannot expose files that the backend importer has not registered.

## Validation

```powershell
npm run typecheck
npm run lint
npm test
npm run build
npx playwright install chromium
npm run test:e2e
```

The backend and frontend must be running for Playwright. The live workflow uses the existing authorized BRATS_004 validation MRI and creates a real persisted research study. This is a CPU inference test, not training or independent scientific validation. The isolated error tests mock API responses only inside test interception. No mock code is imported into the application.

See `FRONTEND_VERIFICATION.md`, `FRONTEND_BACKEND_GAPS.md` and `artifacts/` for evidence and limitations. Scientific results retain the unresolved pretrained-checkpoint patient-overlap disclosure. Lazy medical imaging brings a large WebGL/NIfTI dependency chunk; it is not loaded by the landing, dashboard or library routes.
