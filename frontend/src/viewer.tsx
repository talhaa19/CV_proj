import { regionsFor, regionNames, modalities } from "./methodology";
import Anatomy from "./anatomy";
import { expectedHash, demo, fileHash } from "./identity";
import { useEffect, useState, useMemo, useCallback, useRef } from "react";
import { useParams, Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { NVImage } from "@niivue/niivue";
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
  apiFetch,
  download,
  post,
  request,
  sourceFiles,
  useApi,
  type Job,
  type Result,
  type Measurements,
  type Study,
} from "./api";
import { DataView, ErrorBox, State, Status } from "./ui";
const planes = ["axial", "coronal", "sagittal"] as const;

export default function Viewer({ compare = false }: { compare?: boolean }) {
  const { id = "" } = useParams();
  const job = useApi<Job>(`/jobs/${id}`, true, 3000);
  const completed = job.data?.status === "completed";
  const knownDemo = (
    demo.verified_jobs as Record<string, { name: string; study_id: string }>
  )[id];
  const library = useApi<{ items: Study[] }>(
    "/studies?limit=100&offset=0",
    completed,
  );
  const [studyName, setStudyName] = useState(
    knownDemo?.name || "Research analysis",
  );
  const [locatedStudy, setLocatedStudy] = useState<Study>();
  useEffect(() => {
    let active = true;
    const abort = new AbortController();
    const locate = async () => {
      if (knownDemo) {
        setStudyName(knownDemo.name);
      }
      for (const study of library.data?.items || []) {
        const detail = await request<Study>(`/studies/${study.id}`, {
          signal: abort.signal,
        });
        if (detail.jobs?.some((j) => j.id === id)) {
          if (active) {
            setStudyName(detail.name);
            setLocatedStudy(detail);
          }
          break;
        }
      }
    };
    if (library.data) void locate().catch(() => {});
    return () => {
      active = false;
      abort.abort();
    };
  }, [id, library.data, knownDemo]);
  const result = useApi<Result>(`/jobs/${id}/result`, completed, false);
  const adamm =
    result.data?.model_variant === "adamm" ||
    (!result.data?.model_variant && job.data?.mode === "adamm");
  const regions = regionsFor(adamm ? "adamm" : "legacy");
  const [selectedRegion, setRegion] = useState("");
  const region = regions.includes(selectedRegion)
    ? selectedRegion
    : (regions.find((r) => (result.data?.voxel_counts[r] ?? 0) > 0) ??
      regions[0]);
  const [selectedVariant, setVariant] = useState("improved");
  const variant = adamm ? "adamm" : selectedVariant;
  // Regions the prediction left empty. Counts describe the primary
  // prediction, so the baseline variant has to ask the mesh endpoint.
  const counts = result.data?.voxel_counts;
  const emptyRegions =
    variant === "baseline" || result.isError
      ? []
      : counts
        ? regions.filter((r) => counts[r] === 0)
        : undefined;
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
  const [autoSource, setAutoSource] = useState(true);
  const [modality, setModality] = useState("FLAIR");
  const sourceMeta = locatedStudy?.jobs?.some((j) => j.id === id)
    ? locatedStudy.files?.find(
        (f) => f.modality === modality || f.modality === "4D",
      )
    : undefined;
  const sourceExpected = sourceMeta?.sha256 || expectedHash(id, modality);
  const retrievedSource = useQuery({
    queryKey: ["original-study-source", locatedStudy?.id, sourceMeta?.id],
    enabled:
      completed &&
      autoSource &&
      !source &&
      !!sourceMeta?.id &&
      !!sourceMeta?.sha256,
    staleTime: Infinity,
    gcTime: 60000,
    retry: false,
    queryFn: async ({ signal }) => {
      const response = await apiFetch(
        `/studies/${locatedStudy!.id}/files/${sourceMeta!.id}/source`,
        { signal },
      );
      if (!response.ok)
        throw new ApiError(
          response.status,
          "Original source MRI could not be retrieved. Attach a verified original or retry retrieval.",
        );
      const file = new File(
        [await response.blob()],
        `${sourceMeta!.modality}.nii.gz`,
      );
      if ((await fileHash(file)) !== sourceMeta!.sha256)
        throw Error(
          "Retrieved MRI identity differs from the backend's recorded SHA-256. Overlay disabled.",
        );
      return file;
    },
  });
  useEffect(() => {
    setSource(undefined);
    setAutoSource(true);
  }, [id, modality]);
  // Reset the prior modality before applying a cached source. Otherwise a
  // return to an already retrieved sequence clears it after the cache effect
  // runs, leaving the viewer in mask-only mode indefinitely.
  useEffect(() => {
    if (autoSource && retrievedSource.data) setSource(retrievedSource.data);
  }, [retrievedSource.data, autoSource]);
  const [opacity, setOpacity] = useState(0.45);
  const [actionError, setActionError] = useState<unknown>();
  const lastDownload = useRef<{ path: string; name: string } | undefined>(
    undefined,
  );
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
      const response = await apiFetch(`/jobs/${id}/export/nifti`, {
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
  // The router keeps this component when only the id changes, so a new
  // analysis starts unfocused.
  useEffect(() => setSlice({ axial: 0, coronal: 0, sagittal: 0 }), [id]);
  useEffect(() => {
    const dims = mask.data?.dims;
    if (!dims) return;
    // Centre the planes unless the largest lesion was focused first;
    // measurements and the mask arrive in either order.
    setSlice((s) =>
      s.axial || s.coronal || s.sagittal
        ? s
        : {
            axial: Math.floor(dims[2] / 2),
            coronal: Math.floor(dims[1] / 2),
            sagittal: Math.floor(dims[0] / 2),
          },
    );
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
    Infinity,
  );
  const baseline = useApi<Measurements>(
    `/jobs/${id}/measurements?variant=baseline`,
    completed && compare && job.data?.mode === "comparative",
    false,
    Infinity,
  );
  const position = useMemo(
    () => [slice.sagittal, slice.coronal, slice.axial],
    [slice.sagittal, slice.coronal, slice.axial],
  );
  const onPosition = useCallback(
    (xyz: number[]) =>
      setSlice((previous) => {
        const next = { sagittal: xyz[0], coronal: xyz[1], axial: xyz[2] };
        return Object.keys(next).every(
          (k) => next[k as keyof typeof next] === previous[k],
        )
          ? previous
          : next;
      }),
    [],
  );
  const focusTumor = () => {
    const lesions = measurements.data?.[region as keyof Measurements]?.lesions;
    if (!lesions?.length) return;
    const largest = lesions.reduce((a, b) =>
      a.volume_mm3 > b.volume_mm3 ? a : b,
    );
    onPosition(largest.centroid.map(Math.round));
  };
  useEffect(() => {
    const lesions = measurements.data?.[region as keyof Measurements]?.lesions;
    if (lesions?.length) {
      const largest = lesions.reduce((a, b) =>
        a.volume_mm3 > b.volume_mm3 ? a : b,
      );
      onPosition(largest.centroid.map(Math.round));
    }
  }, [measurements.data, region, onPosition]);
  const save = async (path: string, name: string) => {
    lastDownload.current = { path, name };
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
        {compare && (
          <div className="comparison-export-note">
            Native prediction masks and GLBs support baseline/student variants.
            NIfTI and JSON export the primary student prediction only; baseline
            anatomy overlays require a variant-specific NIfTI contract.{" "}
            <Link to={`/workspace/viewer/${id}`}>Open primary MRI view</Link>
          </div>
        )}
        <Link to="/workspace/studies">Return to study library</Link>
      </section>
    );
  if (compare && job.data?.mode !== "comparative")
    return (
      <section className="compare-unavailable">
        <p className="eyebrow">MODEL COMPARISON</p>
        <h1>This study has one persisted prediction.</h1>
        <p>
          The completed {job.data?.mode} analysis can be inspected in the
          workstation. Side-by-side comparison requires a genuine comparative
          job with separately persisted baseline and student masks.
        </p>
        <div className="comparison-availability">
          <Status value="completed" />
          <span>Existing result available · no comparison is fabricated</span>
        </div>
        <div className="actions">
          <Link className="button primary" to={`/workspace/viewer/${id}`}>
            Open actual result
          </Link>
          <Link className="button" to="/workspace/new">
            Configure a new analysis
          </Link>
        </div>
        <p className="muted">
          {adamm ? (
            <>
              Teacher-versus-student cohort comparisons are available in the{" "}
              <Link to="/workspace/research">research laboratory</Link>.
              Individual AdaMM jobs retain one student prediction.
            </>
          ) : (
            "Comparative mode requires separately persisted baseline and student masks."
          )}{" "}
          Prediction differences do not establish accuracy improvement.
        </p>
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
            {studyName} <span className="mono">{job.data?.mode}</span>
          </h1>
        </div>
        <Status value="completed" />
        <span className="muted">
          {result.data?.device?.toUpperCase()} ·{" "}
          {result.data?.latency_seconds?.toFixed(1)}s inference
        </span>
        {(compare || job.data?.mode === "comparative") && (
          <Link
            to={
              compare ? `/workspace/viewer/${id}` : `/workspace/compare/${id}`
            }
          >
            {compare ? "Standard viewer" : "Compare models"}
          </Link>
        )}
      </div>
      <div className="viewer-toolbar">
        <div className="segmented">
          {regions.map((r) => (
            <button
              key={r}
              onClick={() => setRegion(r)}
              className={`${region === r ? "selected" : ""} ${emptyRegions?.includes(r) ? "empty" : ""}`}
              title={
                emptyRegions?.includes(r)
                  ? `${regionNames[r]}: no voxels predicted`
                  : regionNames[r]
              }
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
        <button
          onClick={focusTumor}
          disabled={
            !measurements.data?.[region as keyof Measurements]?.lesions.length
          }
        >
          Focus Tumor
        </button>
        <span className="toolbar-label">
          {source
            ? "Aligned anatomy and prediction"
            : "Segmentation masks · native voxel grid"}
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
          title={`Download the ${region} mesh as GLB`}
          disabled={
            !measurements.data?.[region] ||
            !!measurements.error ||
            measurements.data[region].total_volume_mm3 <= 0 ||
            result.data?.voxel_counts[region] === 0
          }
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
      {!!actionError && (
        <ErrorBox
          error={actionError}
          retry={
            lastDownload.current
              ? () =>
                  void save(
                    lastDownload.current!.path,
                    lastDownload.current!.name,
                  )
              : undefined
          }
        />
      )}
      {adamm && (
        <p className="notice">
          AdaMM student prediction. Validation shows low Dice and failed NET
          segmentation.{" "}
          <Link to="/workspace/research">
            Review cohort results and limitations
          </Link>
          .
        </p>
      )}
      {compare && (
        <div className="comparison-export-note">
          Native prediction masks and GLBs support baseline/student variants.
          NIfTI and JSON export the primary student prediction only; baseline
          anatomy overlays require a variant-specific NIfTI contract.{" "}
          <Link to={`/workspace/viewer/${id}`}>Open primary MRI view</Link>
        </div>
      )}
      <div className="viewer-body">
        <div className="imaging-area">
          {compare && job.data?.mode !== "comparative" ? (
            <State title="Comparative masks are not available">
              <p>
                This {job.data?.mode} job has one persisted prediction.
                {adamm
                  ? " Teacher-versus-student cohort comparisons are available in the research laboratory."
                  : " A separately submitted comparative analysis is required for paired masks."}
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
                    {p === "3d" ? "3D" : p}
                  </button>
                ))}
              </div>
              <div
                className={`viewport-grid ${source && !compare ? "anatomy-layout" : ""} ${expanded ? "has-expanded" : ""} ${compare ? "comparison-grid" : ""}`}
              >
                {source && !compare && mask.data && (
                  <div
                    className={`anatomy-viewport ${tab !== "3d" ? "mobile-active" : ""} ${expanded === "anatomy" ? "expanded" : ""}`}
                  >
                    <button
                      className="anatomy-expand"
                      aria-label="Expand anatomical MRI"
                      onClick={() =>
                        setExpanded(expanded === "anatomy" ? "" : "anatomy")
                      }
                    >
                      <Maximize size={15} />
                    </button>
                    <Anatomy
                      file={source}
                      modality={modality}
                      mask={
                        variant === "baseline" ? undefined : mask.data.buffer
                      }
                      region={region}
                      opacity={opacity}
                      expected={sourceExpected}
                      position={position}
                      onPosition={onPosition}
                      plane={tab}
                      reset={reset}
                      regionEmpty={!!emptyRegions?.includes(region)}
                    />
                  </div>
                )}
                {(!source || compare) &&
                  (compare ? ["baseline", "improved"] : [""]).flatMap((v) =>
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
                    emptyRegions={emptyRegions}
                  />
                </div>
              </div>
            </>
          )}
          {mask.error && (
            <ErrorBox error={mask.error} retry={() => void mask.refetch()} />
          )}
          {!compare && (
            <section className="source-panel">
              <div>
                <strong>Source MRI</strong>
                <p>
                  {source
                    ? source === retrievedSource.data
                      ? "Original uploaded MRI retrieved · browser memory only"
                      : "Local source attached · browser memory only"
                    : retrievedSource.isFetching
                      ? "Retrieving the original uploaded MRI and verifying its SHA-256…"
                      : sourceMeta?.id
                        ? "Original study MRI is available from the backend."
                        : "No retrievable source has been identified. Attach the original NIfTI to view anatomy."}
                </p>
                {retrievedSource.error && (
                  <ErrorBox
                    error={retrievedSource.error}
                    retry={() => void retrievedSource.refetch()}
                  />
                )}
              </div>
              <label className="button">
                Attach source
                <input
                  className="sr-only"
                  type="file"
                  accept=".nii,.nii.gz"
                  aria-label="Attach original NIfTI source"
                  onChange={(e) => {
                    setAutoSource(false);
                    setSource(e.target.files?.[0]);
                  }}
                />
              </label>
              {source && (
                <button
                  onClick={() => {
                    setAutoSource(false);
                    setSource(undefined);
                    sourceFiles.delete(id);
                  }}
                >
                  Detach source
                </button>
              )}
              {source && (
                <>
                  <select
                    aria-label="Source MRI modality"
                    value={modality}
                    onChange={(e) => setModality(e.target.value)}
                  >
                    {(adamm ? modalities : ["FLAIR", "T1w", "T1gd", "T2w"]).map(
                      (m) => (
                        <option
                          key={m}
                          disabled={
                            adamm &&
                            !!locatedStudy &&
                            !locatedStudy.files?.some(
                              (f) => f.modality === m || f.modality === "4D",
                            )
                          }
                        >
                          {m}
                        </option>
                      ),
                    )}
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
                  <span className="muted">
                    Source identity:{" "}
                    {sourceExpected
                      ? "original-source SHA-256 check"
                      : "operator confirmation required"}
                  </span>
                </>
              )}
            </section>
          )}
        </div>
        <aside className="inspector">
          <p className="eyebrow">ANALYSIS INSPECTOR</p>
          <h2>Region measurements</h2>
          <p className="muted">
            {adamm
              ? "Disjoint NET / ED / ET classes. Each predicted voxel belongs to at most one class."
              : "Historical overlapping regions. Volumes are not additive."}
          </p>
          {measurements.isPending && (
            <p role="status" className="inspector-status">
              Loading region measurements…
            </p>
          )}
          {measurements.error && (
            <ErrorBox
              error={measurements.error}
              retry={() => void measurements.refetch()}
            />
          )}
          {measurements.isSuccess && (
            <p role="status" className="inspector-status">
              Measurements loaded · selected {region}:{" "}
              {measurements.data[region]?.total_volume_mm3 === 0
                ? "no segmented voxels (valid empty prediction)"
                : "measured from the prediction"}
              .
            </p>
          )}
          {regions.map((r) => (
            <div
              className={`region-measure ${r === region ? "active" : ""}`}
              key={r}
            >
              <button onClick={() => setRegion(r)}>
                <i className={`region-dot ${r}`} />
                <strong>{r}</strong>
                <span>{regionNames[r]}</span>
              </button>
              <div>
                {measurements.data?.[r] ? (
                  <strong>
                    {(measurements.data[r].total_volume_mm3 / 1000).toFixed(2)}{" "}
                    <small>mL</small>
                  </strong>
                ) : (
                  // No unit until there is a number to attach it to.
                  <strong className="pending">
                    {measurements.error ? "Unavailable" : "—"}
                  </strong>
                )}
                <span>
                  {measurements.data?.[r]
                    ? measurements.data[r].total_volume_mm3 === 0
                      ? "No voxels predicted"
                      : `${measurements.data[r].lesion_count} connected regions`
                    : measurements.error
                      ? "Retry measurements to load values"
                      : "Computing measurements…"}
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
            <div className="lesion-navigation">
              {measurements.data?.[region as keyof Measurements]?.lesions.map(
                (lesion) => (
                  <button
                    key={lesion.component_index}
                    onClick={() => onPosition(lesion.centroid.map(Math.round))}
                  >
                    <strong>Component {lesion.component_index}</strong>
                    <span>
                      {(lesion.volume_mm3 / 1000).toFixed(3)} mL · voxel{" "}
                      {lesion.centroid.map((v) => v.toFixed(1)).join(", ")}
                    </span>
                  </button>
                ),
              )}
            </div>
            <DataView
              data={measurements.data?.[region as keyof Measurements]?.lesions}
            />
          </details>
          <details>
            <summary>Plane orientation reference</summary>
            <img
              className="scientific-diagram"
              src="/visual-kit/svg/orthogonal-planes.svg"
              alt="Conceptual axial, coronal and sagittal plane relationship; not patient anatomy"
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
        <ErrorBox error={q.error} retry={() => void q.refetch()} />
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
