import { useEffect, useRef, useState } from "react";
import { useParams, Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { Niivue, NVImage } from "@niivue/niivue";
import {
  Maximize,
  Minimize,
  RotateCcw,
  Download,
  Layers,
  Eye,
} from "lucide-react";
import Mesh from "./mesh";
import {
  ApiError,
  base,
  download,
  post,
  sourceFiles,
  useApi,
  type Job,
  type Result,
  type Measurements,
} from "./api";
import { DataView, ErrorBox, State, Status } from "./ui";
const planes = ["axial", "coronal", "sagittal"] as const;
const channel: Record<string, number> = { TC: 0, WT: 1, ET: 2 };
export default function Viewer({ compare = false }: { compare?: boolean }) {
  const { id = "" } = useParams();
  const job = useApi<Job>(`/jobs/${id}`, true, 3000);
  const completed = job.data?.status === "completed";
  const result = useApi<Result>(`/jobs/${id}/result`, completed, false);
  const [region, setRegion] = useState("WT");
  const [variant, setVariant] = useState("improved");
  const [slice, setSlice] = useState<Record<string, number>>({
    axial: 0,
    coronal: 0,
    sagittal: 0,
  });
  const [expanded, setExpanded] = useState("");
  const [reset, setReset] = useState(0);
  const [meshVisible, setMeshVisible] = useState(true);
  const [tab, setTab] = useState("axial");
  const [source, setSource] = useState<File>();
  const [modality, setModality] = useState("FLAIR");
  const [opacity, setOpacity] = useState(0.45);
  const [actionError, setActionError] = useState<unknown>();
  const [started] = useState(Date.now());
  const [elapsed, setElapsed] = useState(0);
  useEffect(() => {
    if (!["queued", "running"].includes(job.data?.status || "")) return;
    const timer = setInterval(
      () => setElapsed(Math.floor((Date.now() - started) / 1000)),
      1000,
    );
    return () => clearInterval(timer);
  }, [job.data?.status, started]);
  const mask = useQuery({
    queryKey: [id, "segmentation-volume"],
    enabled: completed,
    staleTime: Infinity,
    gcTime: 60000,
    queryFn: async ({ signal }) => {
      const response = await fetch(`${base}/jobs/${id}/export/nifti`, {
        signal,
      });
      if (!response.ok)
        throw new ApiError(
          response.status,
          "Segmentation geometry could not be loaded.",
        );
      const buffer = await response.arrayBuffer();
      const image = await NVImage.loadFromUrl({
        url: buffer,
        name: "segmentation.nii.gz",
      });
      return { buffer, dims: image.hdr!.dims.slice(1, 4) };
    },
  });
  useEffect(() => {
    if (mask.data)
      setSlice({
        axial: Math.floor(mask.data.dims[2] / 2),
        coronal: Math.floor(mask.data.dims[1] / 2),
        sagittal: Math.floor(mask.data.dims[0] / 2),
      });
  }, [mask.data]);
  // Recover only the current tab's in-memory upload; never store medical files in localStorage.
  useEffect(() => {
    if (!completed) return;
    const files = sourceFiles.get(id);
    if (files) setSource(files["4D"] || files[modality]);
  }, [completed, id, modality]);
  const measurements = useApi<Measurements>(
    `/jobs/${id}/measurements?variant=${variant}`,
    completed,
    false,
  );
  const baseline = useApi<Measurements>(
    `/jobs/${id}/measurements?variant=baseline`,
    completed && compare && job.data?.mode === "comparative",
    false,
  );
  const save = async (path: string, name: string) => {
    setActionError(undefined);
    try {
      await download(path, name);
    } catch (e) {
      setActionError(e);
    }
  };
  const dimension = (plane: string) =>
    mask.data?.dims[plane === "axial" ? 2 : plane === "coronal" ? 1 : 0];
  const changeSlice = (plane: string, value: number) =>
    setSlice((s) => ({
      ...s,
      [plane]: Math.max(0, Math.min((dimension(plane) || 1) - 1, value)),
    }));
  if (job.error)
    return <ErrorBox error={job.error} retry={() => void job.refetch()} />;
  if (!completed)
    return (
      <section className="job-progress">
        <Layers size={42} />
        <p className="eyebrow">ANALYSIS {id.slice(0, 8)}</p>
        <h1>
          {job.isPending ? "Loading analysis…" : `Analysis ${job.data?.status}`}
        </h1>
        {job.data && <Status value={job.data.status} />}
        <p>Mode: {job.data?.mode || "—"}</p>
        {["queued", "running"].includes(job.data?.status || "") && (
          <>
            <progress value={job.data?.progress ?? 0} max={1} />
            <p>
              {Math.round((job.data?.progress ?? 0) * 100)}% reported by backend
              · {elapsed}s observed in this view
            </p>
            <p className="muted">
              Progress is coarse. You can leave this page and reopen the
              analysis.
            </p>
          </>
        )}
        {job.data?.error_detail && <ErrorBox error={job.data.error_detail} />}{" "}
        {job.data?.status === "queued" && (
          <button
            onClick={() =>
              void post(`/jobs/${id}/cancel`)
                .then(() => job.refetch())
                .catch(setActionError)
            }
          >
            Cancel queued job
          </button>
        )}
        {!!actionError && <ErrorBox error={actionError} />}
        <Link to="/workspace/studies">Return to study library</Link>
      </section>
    );
  return (
    <div className="workstation">
      <div className="viewer-heading">
        <div>
          <p className="eyebrow">
            {compare ? "MODEL COMPARISON" : "IMAGING WORKSTATION"}
          </p>
          <h1>
            Analysis <span className="mono">{id.slice(0, 8)}</span>
          </h1>
        </div>
        <Status value="completed" />
        <span className="muted">
          {result.data?.device?.toUpperCase()} ·{" "}
          {result.data?.latency_seconds?.toFixed(1)}s inference
        </span>
        <Link
          to={compare ? `/workspace/viewer/${id}` : `/workspace/compare/${id}`}
        >
          {compare ? "Standard viewer" : "Compare models"}
        </Link>
      </div>
      <div className="viewer-toolbar">
        <div className="segmented">
          {["WT", "TC", "ET"].map((r) => (
            <button
              key={r}
              onClick={() => setRegion(r)}
              className={region === r ? "selected" : ""}
            >
              <i className={`region-dot ${r}`} />
              {r}
            </button>
          ))}
        </div>
        {job.data?.mode === "comparative" && !compare && (
          <select
            aria-label="Prediction variant"
            value={variant}
            onChange={(e) => setVariant(e.target.value)}
          >
            <option value="improved">Distilled prediction</option>
            <option value="baseline">Baseline prediction</option>
          </select>
        )}
        <span className="toolbar-label">
          Segmentation masks · native voxel grid
        </span>
        <button onClick={() => setReset((n) => n + 1)}>
          <RotateCcw size={16} /> Reset 3D
        </button>
        <button onClick={() => setMeshVisible(!meshVisible)}>
          <Eye size={16} />
          {meshVisible ? "Hide mesh" : "Show mesh"}
        </button>
        <button
          onClick={() =>
            void save(`/jobs/${id}/export/nifti`, `${id}-segmentation.nii.gz`)
          }
        >
          <Download size={16} /> NIfTI
        </button>
        <button
          onClick={() =>
            void save(`/jobs/${id}/export/json`, `${id}-analysis.json`)
          }
        >
          JSON
        </button>
        <button
          onClick={() =>
            void save(
              `/jobs/${id}/mesh/${region}?format=glb&variant=${variant}`,
              `${id}-${region}-${variant}.glb`,
            )
          }
        >
          GLB
        </button>
      </div>
      {!!actionError && <ErrorBox error={actionError} />}
      <div className="viewer-body">
        <div className="imaging-area">
          {compare && job.data?.mode !== "comparative" ? (
            <State title="Comparative masks are not available">
              <p>
                This {job.data?.mode} job has one persisted prediction. Create a
                comparative analysis after a compatible trained checkpoint is
                imported.
              </p>
            </State>
          ) : (
            <>
              <div className="mobile-view-tabs">
                {[...planes, "3d"].map((p) => (
                  <button
                    className={tab === p ? "selected" : ""}
                    onClick={() => setTab(p)}
                    key={p}
                  >
                    {p}
                  </button>
                ))}
              </div>
              <div
                className={`viewport-grid ${expanded ? "has-expanded" : ""} ${compare ? "comparison-grid" : ""}`}
              >
                {(compare ? ["baseline", "improved"] : [""]).flatMap((v) =>
                  planes
                    .filter((p) => !compare || p === "axial")
                    .map((plane) => (
                      <div
                        key={v + plane}
                        className={`viewport ${expanded === v + plane ? "expanded" : ""} ${tab === plane ? "mobile-active" : ""}`}
                      >
                        <div className="viewport-title">
                          <span>
                            {v &&
                              `${v === "improved" ? "Distilled" : "Baseline"} · `}
                            {plane}
                          </span>
                          <span>{region} · MASK ONLY</span>
                          <button
                            aria-label={`Expand ${v} ${plane}`}
                            onClick={() =>
                              setExpanded(
                                expanded === v + plane ? "" : v + plane,
                              )
                            }
                          >
                            {expanded === v + plane ? (
                              <Minimize size={15} />
                            ) : (
                              <Maximize size={15} />
                            )}
                          </button>
                        </div>
                        <Slice
                          id={id}
                          plane={plane}
                          index={slice[plane]}
                          region={region}
                          variant={v || variant}
                          onStep={(delta) =>
                            changeSlice(plane, slice[plane] + delta)
                          }
                        />
                        <div className="slice-control">
                          <span>
                            {slice[plane] + 1} / {dimension(plane) ?? "—"}
                          </span>
                          <input
                            type="range"
                            aria-label={`${v} ${plane} slice`}
                            min={0}
                            max={Math.max(0, (dimension(plane) || 1) - 1)}
                            disabled={!mask.data}
                            value={slice[plane]}
                            onChange={(e) =>
                              changeSlice(plane, +e.target.value)
                            }
                          />
                        </div>
                      </div>
                    )),
                )}
                <div
                  className={`viewport mesh-viewport ${expanded === "3d" ? "expanded" : ""} ${tab === "3d" ? "mobile-active" : ""}`}
                >
                  <div className="viewport-title">
                    <span>3D reconstruction</span>
                    <span>{region} · TUMOR ONLY</span>
                    <button
                      aria-label="Expand 3D"
                      onClick={() => setExpanded(expanded === "3d" ? "" : "3d")}
                    >
                      <Maximize size={15} />
                    </button>
                  </div>
                  <Mesh
                    id={id}
                    region={region}
                    variant={variant}
                    reset={reset}
                    visible={meshVisible}
                  />
                </div>
              </div>
            </>
          )}
          {mask.error && <ErrorBox error={mask.error} />}
          <section className="source-panel">
            <div>
              <strong>Source MRI</strong>
              <p>
                {source
                  ? "Local source attached · browser memory only"
                  : "Historical source retrieval is unavailable. Reattach the original NIfTI to view anatomy."}
              </p>
            </div>
            <label className="button">
              Attach source
              <input
                className="sr-only"
                type="file"
                accept=".nii,.nii.gz"
                aria-label="Attach original NIfTI source"
                onChange={(e) => setSource(e.target.files?.[0])}
              />
            </label>
            {source && (
              <>
                <select
                  aria-label="Source MRI modality"
                  value={modality}
                  onChange={(e) => setModality(e.target.value)}
                >
                  {["FLAIR", "T1w", "T1gd", "T2w"].map((m) => (
                    <option key={m}>{m}</option>
                  ))}
                </select>
                <label>
                  Overlay opacity{" "}
                  <input
                    type="range"
                    aria-label="Overlay opacity"
                    min={0}
                    max={1}
                    step={0.05}
                    value={opacity}
                    onChange={(e) => setOpacity(+e.target.value)}
                  />
                </label>
                <SourceVolume
                  file={source}
                  modality={modality}
                  mask={variant === "baseline" ? undefined : mask.data?.buffer}
                  region={region}
                  opacity={opacity}
                />
              </>
            )}
          </section>
        </div>
        <aside className="inspector">
          <p className="eyebrow">ANALYSIS INSPECTOR</p>
          <h2>Region measurements</h2>
          <p className="muted">
            Overlapping regions · volumes are not additive.
          </p>
          {measurements.error && <ErrorBox error={measurements.error} />}{" "}
          {(["WT", "TC", "ET"] as const).map((r) => (
            <div
              className={`region-measure ${r === region ? "active" : ""}`}
              key={r}
            >
              <button onClick={() => setRegion(r)}>
                <i className={`region-dot ${r}`} />
                <strong>{r}</strong>
                <span>
                  {r === "WT"
                    ? "Whole tumor"
                    : r === "TC"
                      ? "Tumor core"
                      : "Enhancing tumor"}
                </span>
              </button>
              <div>
                <strong>
                  {measurements.data?.[r]
                    ? (measurements.data[r].total_volume_mm3 / 1000).toFixed(2)
                    : "—"}{" "}
                  <small>mL</small>
                </strong>
                <span>
                  {measurements.data?.[r]?.lesion_count ?? "—"} connected
                  regions
                </span>
              </div>
              {compare && baseline.data?.[r] && measurements.data?.[r] && (
                <p>
                  Δ{" "}
                  {(
                    (measurements.data[r].total_volume_mm3 -
                      baseline.data[r].total_volume_mm3) /
                    1000
                  ).toFixed(2)}{" "}
                  mL · Δ{" "}
                  {measurements.data[r].lesion_count -
                    baseline.data[r].lesion_count}{" "}
                  components
                </p>
              )}
            </div>
          ))}
          <details>
            <summary>Lesion geometry · {region}</summary>
            <p className="muted">
              Centroids and bounding boxes: voxel coordinates. Dimensions: mm.
              Volume: mm³.
            </p>
            <DataView
              data={measurements.data?.[region as keyof Measurements]?.lesions}
            />
          </details>
          <details>
            <summary>Model & execution</summary>
            <DataView data={result.data} />
          </details>
          {compare && (
            <p className="notice">
              Differences between predictions do not establish an accuracy
              improvement.
            </p>
          )}
          <p className="inspector-disclaimer">
            Research segmentation.
            <br />
            Not a clinically confirmed diagnosis.
          </p>
        </aside>
      </div>
    </div>
  );
}
function Slice({
  id,
  plane,
  index,
  region,
  variant,
  onStep,
}: {
  id: string;
  plane: string;
  index: number;
  region: string;
  variant: string;
  onStep: (delta: number) => void;
}) {
  const q = useApi<{ png_base64: string; shape: number[] }>(
    `/jobs/${id}/slices/${plane}/${index}?region=${region}&variant=${variant}`,
    true,
    false,
  );
  return (
    <div
      className="slice-image"
      tabIndex={0}
      role="group"
      aria-label={`${plane} segmentation. Use arrow keys to navigate.`}
      onWheel={(e) => onStep(e.deltaY > 0 ? 1 : -1)}
      onKeyDown={(e) => {
        if (
          ["ArrowUp", "ArrowRight", "ArrowDown", "ArrowLeft"].includes(e.key)
        ) {
          e.preventDefault();
          onStep(["ArrowUp", "ArrowRight"].includes(e.key) ? 1 : -1);
        }
      }}
    >
      {q.error ? (
        <ErrorBox error={q.error} />
      ) : q.data ? (
        <img
          alt={`${plane} ${region} segmentation mask, voxel index ${index}`}
          src={`data:image/png;base64,${q.data.png_base64}`}
        />
      ) : (
        <span className="canvas-message">Loading mask…</span>
      )}
    </div>
  );
}
function SourceVolume({
  file,
  mask,
  modality,
  region,
  opacity,
}: {
  file: File;
  mask?: ArrayBuffer;
  modality: string;
  region: string;
  opacity: number;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const nv = useRef<Niivue | undefined>(undefined);
  const settings = useRef({ modality, region, opacity });
  settings.current = { modality, region, opacity };
  const [error, setError] = useState<unknown>();
  const [message, setMessage] = useState("Loading local NIfTI…");
  useEffect(() => {
    if (!canvas.current) return;
    let stopped = false;
    let viewer: Niivue;
    const init = async () => {
      try {
        viewer = new Niivue({
          backColor: [0.025, 0.045, 0.05, 1],
          show3Dcrosshair: true,
          isResizeCanvas: true,
        });
        nv.current = viewer;
        await viewer.attachToCanvas(canvas.current!);
        if (stopped) {
          viewer.cleanup();
          return;
        }
        for (const [name, [r, g, b]] of Object.entries({
          WT: [89, 183, 161],
          TC: [217, 167, 93],
          ET: [179, 129, 188],
        }))
          viewer.addColormap(name.toLowerCase(), {
            R: [0, r],
            G: [0, g],
            B: [0, b],
            A: [0, 255],
            I: [0, 255],
          });
        const source = await NVImage.loadFromFile({ file });
        if (stopped) return;
        const frames = source.hdr?.dims[4] || 1;
        if (frames !== 1 && frames !== 4)
          throw new Error(
            `Expected 3D or four-channel 4D MRI; received ${frames} frames.`,
          );
        viewer.addVolume(source);
        if (mask) {
          const segmentation = await NVImage.loadFromUrl({
            url: mask.slice(0),
            name: "mask.nii.gz",
            colormap: settings.current.region.toLowerCase(),
            opacity: 0.45,
          });
          if (stopped) return;
          const a = source.hdr!,
            b = segmentation.hdr!;
          if (
            !a.dims.slice(1, 4).every((x, i) => x === b.dims[i + 1]) ||
            !a.affine.every((row, i) =>
              row.every((x, j) => Math.abs(x - b.affine[i][j]) < 0.001),
            )
          ) {
            setMessage(
              "Overlay disabled: source and mask geometry do not match. Anatomy only.",
            );
          } else {
            viewer.addVolume(segmentation);
            viewer.setFrame4D(
              segmentation.id,
              channel[settings.current.region],
            );
            viewer.setOpacity(1, settings.current.opacity);
            setMessage(
              "Geometry verified: native dimensions and affine match. TC / WT / ET are separate binary channels.",
            );
          }
        } else
          setMessage(
            "Anatomy only. Variant-aligned segmentation export unavailable.",
          );
        if (!stopped) {
          viewer.setSliceType(3);
          viewer.setFrame4D(
            source.id,
            frames === 4
              ? ["FLAIR", "T1w", "T1gd", "T2w"].indexOf(
                  settings.current.modality,
                )
              : 0,
          );
        }
      } catch (e) {
        if (!stopped) setError(e);
      }
    };
    setError(undefined);
    void init();
    return () => {
      stopped = true;
      nv.current = undefined;
      viewer?.cleanup();
    };
  }, [file, mask]);
  useEffect(() => {
    const viewer = nv.current;
    if (!viewer?.volumes[0]) return;
    viewer.setFrame4D(
      viewer.volumes[0].id,
      (viewer.volumes[0].hdr?.dims[4] || 1) === 4
        ? ["FLAIR", "T1w", "T1gd", "T2w"].indexOf(modality)
        : 0,
    );
    if (viewer.volumes[1]) {
      viewer.setColormap(viewer.volumes[1].id, region.toLowerCase());
      viewer.setFrame4D(viewer.volumes[1].id, channel[region]);
      viewer.setOpacity(1, opacity);
    }
  }, [modality, region, opacity]);
  return (
    <div className="local-volume">
      {!!error && <ErrorBox error={error} />}
      <p className="muted">{message}</p>
      <div className="nifti-canvas">
        <canvas
          ref={canvas}
          aria-label="Local original MRI with geometry-checked segmentation"
        />
      </div>
    </div>
  );
}
