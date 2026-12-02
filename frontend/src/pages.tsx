import { useState } from "react";
import {
  Link,
  NavLink,
  Outlet,
  useLocation,
  useNavigate,
  useParams,
} from "react-router-dom";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import {
  Activity,
  Box,
  FlaskConical,
  FolderOpen,
  LayoutDashboard,
  Menu,
  Plus,
  Search,
  Server,
  Upload,
  ChevronLeft,
  ChevronRight,
  Trash2,
  PanelLeftClose,
  Layers,
  Check,
  Monitor,
} from "lucide-react";
import {
  available,
  post,
  request,
  sourceFiles,
  upload,
  useApi,
  type Study,
  type RecordData,
} from "./api";
import {
  AssetSlot,
  Brand,
  Confirm,
  DataView,
  ErrorBox,
  Heading,
  State,
  Status,
} from "./ui";
export function Landing() {
  const caps = useApi<RecordData>("/system/capabilities");
  return (
    <div className="landing">
      <header className="landing-nav">
        <Brand />
        <nav aria-label="Main navigation">
          <a href="#technology">Technology</a>
          <a href="#research">Research</a>
          <Link to="/workspace">Workspace</Link>
        </nav>
        <Link className="button primary" to="/workspace">
          Launch Workspace
        </Link>
      </header>
      <main>
        <section className="hero">
          <div className="hero-copy">
            <p className="eyebrow">
              <span className="line" /> A NEW PERSPECTIVE ON TUMOR RESEARCH
            </p>
            <h1>
              See beyond
              <br />
              the <em>scan.</em>
            </h1>
            <p className="hero-description">
              Multimodal tumor segmentation, spatial reconstruction and
              robustness analysis. One considered research workspace.
            </p>
            <div className="actions">
              <Link to="/workspace" className="button primary">
                Launch Workspace
              </Link>
              <a className="text-link" href="#technology">
                Explore the methodology <span>↗</span>
              </a>
            </div>
            <div className="hero-caption">
              <span>VOLUMETRIC INSIGHT</span>
              <span>BRAIN MRI · RESEARCH USE ONLY</span>
            </div>
          </div>
          <div className="hero-art">
            <AssetSlot
              name="hero-volume"
              label="Multimodal MRI visualization"
            />
            <div className="art-label">
              <span className="tiny-cross">+</span>
              <span>
                From image to understanding.
                <small>A spatial perspective on complex data.</small>
              </span>
              <span className="mono">[ MRI / 3D ]</span>
            </div>
          </div>
        </section>
        <div className="landing-strip">
          <span>FOUR SEQUENCES. A SHARED PERSPECTIVE.</span>
          <div>
            FLAIR <i /> T1-weighted <i /> T1 contrast <i /> T2-weighted
          </div>
          <span>OPEN RESEARCH · GROUP G-18</span>
        </div>
        <section className="product-section" id="technology">
          <div className="section-heading">
            <p className="eyebrow">THE WORKSPACE</p>
            <h2>
              Every dimension.
              <br />
              <em>In context.</em>
            </h2>
            <p>
              Move from multimodal MRI to segmentation, quantitative
              measurements and interactive tumor reconstruction in a single
              environment.
            </p>
          </div>
          <div className="preview-frame">
            <div className="preview-bar">
              <Brand />
              <span>IMAGING WORKSTATION</span>
              <span className="status">Preview area</span>
            </div>
            <AssetSlot
              name="workstation-preview"
              label="Actual workstation screenshot"
            />
            <div className="preview-bottom">
              Axial · Coronal · Sagittal{" "}
              <span>Genuine segmentation. Traceable measurements.</span>
            </div>
          </div>
        </section>
        <section className="pipeline">
          <p className="eyebrow">FROM SCAN TO SPATIAL INSIGHT</p>
          <div className="pipeline-flow">
            {[
              ["Multimodal input", "FLAIR, T1w, T1gd, T2w"],
              ["Preprocessing", "Geometry & intensity"],
              ["Segmentation", "Pretrained SegResNet"],
              ["Reconstruction", "Region-specific 3D mesh"],
              ["Evaluation", "Measured, traceable results"],
            ].map(([a, b]) => (
              <div key={a}>
                <span className="pipeline-node" />
                <h3>{a}</h3>
                <p>{b}</p>
              </div>
            ))}
          </div>
        </section>
        <section className="research-section" id="research">
          <div>
            <p className="eyebrow">BUILT TO ASK BETTER QUESTIONS</p>
            <h2>
              Beyond a prediction.
              <br />
              <em>Evidence.</em>
            </h2>
            <p>
              How does a model respond when a sequence is missing? Our three-arm
              research design separates the pretrained reference, modality
              augmentation and feature distillation.
            </p>
            <Link className="text-link" to="/workspace/research">
              Enter the research laboratory ↗
            </Link>
            <p className="research-note">
              Availability, training and measured improvement are distinct.
              Results are shown only when supplied by the backend.
            </p>
          </div>
          <div className="research-arms">
            {[
              [
                "A",
                "Pretrained reference",
                "SegResNet baseline · acquired checkpoint",
              ],
              [
                "B",
                "Augmentation control",
                "Missing-modality augmentation · controlled research arm",
              ],
              [
                "C",
                "Feature-distilled student",
                available(caps.data?.brain_mri_improved_inference)
                  ? "Checkpoint available · inspect registered evaluation"
                  : "Teacher–student features · awaiting imported checkpoint",
              ],
            ].map(([a, b, c]) => (
              <div key={a}>
                <span>{a}</span>
                <div>
                  <h3>{b}</h3>
                  <p>{c}</p>
                </div>
              </div>
            ))}
            <p>
              WT <i className="region-dot WT" /> Whole tumor &nbsp; TC{" "}
              <i className="region-dot TC" /> Tumor core &nbsp; ET{" "}
              <i className="region-dot ET" /> Enhancing tumor
            </p>
          </div>
        </section>
        <section className="final-cta">
          <p className="eyebrow">A CLEARER VIEW STARTS HERE</p>
          <h2>Make room for discovery.</h2>
          <Link className="button light" to="/workspace">
            Launch Workspace
          </Link>
        </section>
      </main>
      <footer>
        <Brand />
        <p>
          Multimodal imaging. Measured research.
          <br />
          <small>
            Research use only. Not a clinically validated medical device.
          </small>
        </p>
        <div>
          <a href="https://github.com/OHIF/Viewers">OHIF</a> ·{" "}
          <a href="https://monai.io/">MONAI</a> ·{" "}
          <a href="https://niivue.com/">NiiVue</a>
          <small>OncoScope 3D / Group G-18</small>
        </div>
      </footer>
    </div>
  );
}
const navigation = [
  ["", "Overview", LayoutDashboard],
  ["new", "New Analysis", Plus],
  ["studies", "Studies", FolderOpen],
  ["research", "Research Laboratory", FlaskConical],
  ["experiments", "Experiments", Activity],
  ["system", "System", Server],
] as const;
export function Shell() {
  const [collapsed, setCollapsed] = useState(false);
  const [mobile, setMobile] = useState(false);
  const caps = useApi<RecordData>("/system/capabilities");
  const location = useLocation();
  const viewing = /\/(viewer|compare)\//.test(location.pathname);
  const title =
    navigation.find(
      ([path]) => location.pathname === `/workspace${path ? "/" + path : ""}`,
    )?.[1] || "Imaging workspace";
  return (
    <div
      className={`app ${collapsed ? "collapsed" : ""} ${mobile ? "mobile-open" : ""} ${viewing ? "viewer-shell" : ""}`}
    >
      <aside className="sidebar">
        <Brand />
        <button
          className="collapse"
          aria-label="Collapse navigation"
          onClick={() => setCollapsed(!collapsed)}
        >
          <PanelLeftClose size={18} />
        </button>
        <p className="sidebar-label">RESEARCH WORKSPACE</p>
        <nav aria-label="Workspace navigation">
          {navigation.map(([path, name, Icon]) => (
            <NavLink
              end
              to={`/workspace${path ? "/" + path : ""}`}
              onClick={() => setMobile(false)}
              key={name}
              title={name}
            >
              <Icon size={19} />
              <span>{name}</span>
            </NavLink>
          ))}
        </nav>
        <div className="sidebar-foot">
          <div className="research-badge">
            <FlaskConical size={18} />
            <span>
              Research environment<small>Not for clinical diagnosis</small>
            </span>
          </div>
          <Link to="/">Back to OncoScope</Link>
          <small>GROUP G-18 · ONCOSCOPE 3D</small>
        </div>
      </aside>
      {mobile && (
        <button
          className="nav-scrim"
          aria-label="Close navigation"
          onClick={() => setMobile(false)}
        />
      )}
      <div className="app-main">
        <header className="topbar">
          <button
            className="mobile-menu"
            aria-label="Open navigation"
            onClick={() => setMobile(!mobile)}
          >
            <Menu size={20} />
          </button>
          <span className="breadcrumb">
            Workspace <span>/</span> <b>{title}</b>
          </span>
          <div className="topbar-status">
            <span
              className={`connection ${caps.isSuccess ? "online" : "offline"}`}
            />
            <span>
              {caps.isSuccess
                ? "Backend connected"
                : caps.isPending
                  ? "Connecting…"
                  : "Backend offline"}
            </span>
            <span className="model-pill">
              {caps.data
                ? available(caps.data.brain_mri_baseline_inference)
                  ? "Baseline ready"
                  : "Model unavailable"
                : "Checking model"}
            </span>
          </div>
          <Link className="button primary small" to="/workspace/new">
            <Plus size={16} /> New Analysis
          </Link>
        </header>
        <main className="workspace-content">
          {caps.error && (
            <ErrorBox error={caps.error} retry={() => void caps.refetch()} />
          )}
          <Outlet />
        </main>
        <div className="app-foot">
          ONCOSCOPE 3D{" "}
          <span>
            Research use only · Predictions require independent evaluation
          </span>
        </div>
      </div>
    </div>
  );
}
interface DashboardData {
  total_studies: number;
  completed_analyses: number;
  pending_analyses: number;
  failed_analyses: number;
  available_models: number;
  research_experiment_count: number;
  total_lesions_detected: number;
  recent_activity: {
    job_id: string;
    status: string;
    mode: string;
    created_at: string;
  }[];
}
export function Dashboard() {
  const q = useApi<DashboardData>("/dashboard");
  const studies = useApi<{ total: number; items: Study[] }>(
    "/studies?limit=5&offset=0",
  );
  const device = useApi<RecordData>("/system/device");
  return (
    <>
      <Heading eyebrow="RESEARCH OVERVIEW" title="A clearer perspective.">
        Your studies, analyses and research activity in one place.
      </Heading>
      <div className="overview-banner">
        <div>
          <p className="eyebrow">MULTIMODAL BRAIN MRI</p>
          <h2>From a scan to spatial insight.</h2>
          <p>
            Upload an MRI study to explore segmentation, tumor regions and 3D
            reconstruction.
          </p>
          <Link to="/workspace/new" className="button primary">
            <Plus size={17} /> Start a new analysis
          </Link>
        </div>
        <div className="banner-motif" aria-hidden="true">
          <Layers size={96} strokeWidth={0.6} />
          <span>FLAIR / T1w / T1gd / T2w</span>
        </div>
      </div>
      {q.error && <ErrorBox error={q.error} retry={() => void q.refetch()} />}
      <div className="stats">
        {[
          ["Studies", q.data?.total_studies],
          ["Completed analyses", q.data?.completed_analyses],
          ["In progress", q.data?.pending_analyses],
          ["Available models", q.data?.available_models],
        ].map(([label, value]) => (
          <div key={label}>
            <span>{label}</span>
            <strong>{value ?? "—"}</strong>
            <small>
              {value === undefined
                ? "Waiting for backend"
                : "From the research database"}
            </small>
          </div>
        ))}
      </div>
      <div className="overview-columns">
        <section className="panel">
          <div className="panel-heading">
            <h2>Recent studies</h2>
            <Link to="/workspace/studies">View library</Link>
          </div>
          <StudyTable items={studies.data?.items || []} />
          {studies.error && <ErrorBox error={studies.error} />}
        </section>
        <section className="panel">
          <div className="panel-heading">
            <h2>Environment</h2>
            <Monitor size={18} />
          </div>
          <dl className="simple-data">
            <div>
              <dt>Compute device</dt>
              <dd>
                {String(device.data?.device ?? "Unavailable").toUpperCase()}
              </dd>
            </div>
            <div>
              <dt>Registered experiments</dt>
              <dd>{q.data?.research_experiment_count ?? "—"}</dd>
            </div>
            <div>
              <dt>Failed analyses</dt>
              <dd>{q.data?.failed_analyses ?? "—"}</dd>
            </div>
            <div>
              <dt>Persisted region components</dt>
              <dd>{q.data?.total_lesions_detected ?? "—"}</dd>
            </div>
          </dl>
          <p className="muted">
            Region components overlap across WT, TC and ET. They are not a
            unique tumor count.
          </p>
        </section>
      </div>
      <section className="panel activity-panel">
        <div className="panel-heading">
          <h2>Analysis activity</h2>
          <Activity size={18} />
        </div>
        {q.data?.recent_activity.length ? (
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Analysis</th>
                  <th>Mode</th>
                  <th>Created</th>
                  <th>Status</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {q.data.recent_activity.map((j) => (
                  <tr key={j.job_id}>
                    <td className="mono">{j.job_id.slice(0, 8)}</td>
                    <td>{j.mode}</td>
                    <td>{new Date(j.created_at + "Z").toLocaleString()}</td>
                    <td>
                      <Status value={j.status} />
                    </td>
                    <td>
                      <Link to={`/workspace/viewer/${j.job_id}`}>
                        Open analysis
                      </Link>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <State
            title={q.isPending ? "Loading activity…" : "No analyses yet"}
          />
        )}
      </section>
    </>
  );
}
function StudyTable({ items }: { items: Study[] }) {
  return items.length ? (
    <div className="table-scroll">
      <table>
        <thead>
          <tr>
            <th>Research study</th>
            <th>Created</th>
            <th>Status</th>
            <th />
          </tr>
        </thead>
        <tbody>
          {items.map((s) => (
            <tr key={s.id}>
              <td>
                <Link className="study-name" to={`/workspace/studies/${s.id}`}>
                  <FolderOpen size={17} />
                  {s.name}
                </Link>
                <small className="study-id mono">{s.id.slice(0, 8)}</small>
              </td>
              <td>{new Date(s.created_at + "Z").toLocaleDateString()}</td>
              <td>
                <Status value={s.status} />
              </td>
              <td>
                <Link to={`/workspace/studies/${s.id}`}>Open</Link>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  ) : (
    <State title="No studies to display">
      <Link to="/workspace/new">Create your first research study</Link>
    </State>
  );
}
export function Studies() {
  const [offset, setOffset] = useState(0);
  const [search, setSearch] = useState("");
  const [status, setStatus] = useState("all");
  const q = useApi<{ total: number; items: Study[] }>(
    `/studies?limit=20&offset=${offset}`,
  );
  const items =
    q.data?.items.filter(
      (s) =>
        s.name.toLowerCase().includes(search.toLowerCase()) &&
        (status === "all" || s.status === status),
    ) || [];
  return (
    <>
      <Heading
        eyebrow="STUDY LIBRARY"
        title="Your research, organized."
        action={
          <Link className="button primary" to="/workspace/new">
            <Plus size={17} /> New study
          </Link>
        }
      >
        Persistent studies and their associated analyses.
      </Heading>
      <section className="panel">
        <div className="filter-row">
          <label className="search">
            <Search size={18} />
            <input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search this page of studies"
              aria-label="Search studies"
            />
          </label>
          <select
            aria-label="Filter study status"
            value={status}
            onChange={(e) => setStatus(e.target.value)}
          >
            <option value="all">All statuses</option>
            <option>created</option>
            <option>validated</option>
            <option>invalid</option>
          </select>
          <span className="muted">{q.data?.total ?? "—"} studies</span>
        </div>
        {q.error ? (
          <ErrorBox error={q.error} retry={() => void q.refetch()} />
        ) : q.isPending ? (
          <State title="Loading studies…" />
        ) : (
          <StudyTable items={items} />
        )}
        <div className="pagination">
          <span>Page {offset / 20 + 1} · Search filters the loaded page</span>
          <button
            disabled={offset === 0}
            onClick={() => setOffset(Math.max(0, offset - 20))}
            aria-label="Previous page"
          >
            <ChevronLeft size={16} />
          </button>
          <button
            disabled={!q.data || offset + 20 >= q.data.total}
            onClick={() => setOffset(offset + 20)}
            aria-label="Next page"
          >
            <ChevronRight size={16} />
          </button>
        </div>
      </section>
    </>
  );
}
export function StudyDetails() {
  const { id } = useParams();
  const q = useApi<Study>(`/studies/${id}`, true, 5000);
  const nav = useNavigate();
  const client = useQueryClient();
  const deletion = useMutation({
    mutationFn: () => request(`/studies/${id}`, { method: "DELETE" }),
    onSuccess: () => {
      void client.invalidateQueries();
      nav("/workspace/studies");
    },
  });
  return (
    <>
      <Heading
        eyebrow="RESEARCH STUDY"
        title={q.data?.name || "Study details"}
        action={
          <Confirm
            trigger={
              <button
                disabled={
                  deletion.isPending ||
                  !q.data ||
                  q.data.jobs?.some((j) =>
                    ["queued", "running"].includes(j.status),
                  )
                }
              >
                <Trash2 size={16} /> Delete study
              </button>
            }
            title="Delete this research study?"
            onConfirm={() => deletion.mutate()}
          >
            The study, uploaded files and associated analyses will be
            permanently removed.
          </Confirm>
        }
      />
      {q.error && <ErrorBox error={q.error} />}{" "}
      {deletion.error && <ErrorBox error={deletion.error} />}{" "}
      {q.data && (
        <>
          <section className="panel">
            <div className="panel-heading">
              <h2>Study information</h2>
              <Status value={q.data.status} />
            </div>
            <p className="mono">{q.data.id}</p>
            <p>Created {new Date(q.data.created_at + "Z").toLocaleString()}</p>
            <div className="file-pills">
              {q.data.files?.map((f) => (
                <span key={f.modality}>
                  <Check size={15} />
                  {f.modality}
                </span>
              ))}
            </div>
          </section>
          <section className="panel">
            <div className="panel-heading">
              <h2>Associated analyses</h2>
            </div>
            {q.data.jobs?.length ? (
              <div className="job-list">
                {q.data.jobs.map((j) => (
                  <Link key={j.id} to={`/workspace/viewer/${j.id}`}>
                    <Box size={20} />
                    <span>
                      {j.mode}
                      <small className="mono">{j.id}</small>
                    </span>
                    <Status value={j.status} />
                    <ChevronRight size={17} />
                  </Link>
                ))}
              </div>
            ) : (
              <State title="No analyses submitted" />
            )}
          </section>
        </>
      )}
    </>
  );
}
const modalityNames: Record<string, string> = {
  "4D": "Combined 4D MRI",
  FLAIR: "FLAIR · Fluid-attenuated",
  T1w: "T1 · Anatomical",
  T1gd: "T1 contrast · Gadolinium",
  T2w: "T2 · Fluid-sensitive",
};
export function NewAnalysis() {
  const caps = useApi<RecordData>("/system/capabilities");
  const [format, setFormat] = useState("4D");
  const [files, setFiles] = useState<Record<string, File>>({});
  const [name, setName] = useState("");
  const [mode, setMode] = useState("baseline");
  const [studyId, setStudyId] = useState<string>();
  const [progress, setProgress] = useState("");
  const [fileError, setFileError] = useState("");
  const nav = useNavigate();
  const client = useQueryClient();
  const fields = format === "4D" ? ["4D"] : ["FLAIR", "T1w", "T1gd", "T2w"];
  const assign = (modality: string, file?: File) => {
    if (!file) return;
    if (!/\.nii(\.gz)?$/i.test(file.name)) {
      setFileError("Select a NIfTI file (.nii or .nii.gz).");
      return;
    }
    if (file.size > 500 * 1024 * 1024) {
      setFileError("Each file must be 500 MB or smaller.");
      return;
    }
    setFileError("");
    setFiles((f) => ({ ...f, [modality]: file }));
  };
  const run = useMutation({
    mutationFn: async () => {
      let id = studyId;
      if (!id) {
        const created = await post<Study>("/studies", { name: name.trim() });
        id = created.id;
        setStudyId(id);
      }
      for (const key of fields) {
        await upload(id, key, files[key], (n) =>
          setProgress(`${key}: ${n}% uploaded`),
        );
      }
      sourceFiles.set(id, files);
      setProgress("Validating uploaded modalities…");
      const validation = await post<{
        status: string;
        missing_modalities: string[];
      }>(`/studies/${id}/validate`);
      if (validation.status !== "validated")
        throw new Error(
          `Missing required modalities: ${validation.missing_modalities.join(", ")}`,
        );
      setProgress("Submitting analysis…");
      return post<{ job_id: string }>(`/studies/${id}/jobs`, { mode });
    },
    onSuccess: (job) => {
      sourceFiles.set(job.job_id, files);
      void client.invalidateQueries();
      nav(`/workspace/viewer/${job.job_id}`);
    },
  });
  return (
    <>
      <Heading eyebrow="NEW ANALYSIS" title="Start with the scan.">
        Create a research study and submit a genuine segmentation analysis.
      </Heading>
      <div className="analysis-layout">
        <section className="panel upload-panel">
          <div className="panel-heading">
            <h2>Brain MRI study</h2>
            <span className="status">NIfTI</span>
          </div>
          <label className="field">
            Study name
            <input
              placeholder="e.g. Research study 01"
              value={name}
              disabled={run.isPending || !!studyId}
              onChange={(e) => setName(e.target.value)}
            />
          </label>
          <fieldset disabled={run.isPending || !!studyId}>
            <legend>Input format</legend>
            <div className="segmented">
              {[
                ["4D", "One 4D volume"],
                ["separate", "Separate sequences"],
              ].map(([value, label]) => (
                <button
                  type="button"
                  key={value}
                  className={format === value ? "selected" : ""}
                  onClick={() => {
                    setFormat(value);
                    setFiles({});
                  }}
                >
                  {label}
                </button>
              ))}
            </div>
          </fieldset>
          <div className="uploads">
            {fields.map((key) => (
              <label
                key={key}
                className={`dropzone ${files[key] ? "has-file" : ""}`}
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  if (!run.isPending) assign(key, e.dataTransfer.files[0]);
                }}
              >
                <input
                  type="file"
                  accept=".nii,.nii.gz"
                  aria-label={modalityNames[key]}
                  disabled={run.isPending}
                  onChange={(e) => assign(key, e.target.files?.[0])}
                />
                {files[key] ? <Check size={26} /> : <Upload size={26} />}
                <strong>{modalityNames[key]}</strong>
                {files[key] ? (
                  <>
                    <span>{files[key].name}</span>
                    <small>
                      {(files[key].size / 1048576).toFixed(1)} MB · Select to
                      replace
                    </small>
                  </>
                ) : (
                  <>
                    <span>Drop a file here or browse</span>
                    <small>.nii or .nii.gz · Up to 500 MB</small>
                  </>
                )}
              </label>
            ))}
          </div>
          {format === "4D" && (
            <p className="muted">
              Expected input channel order: FLAIR, T1w, T1gd, T2w (MSD
              convention).
            </p>
          )}
          {format === "separate" && (
            <p className="muted">
              Required:{" "}
              {fields.filter((k) => !files[k]).join(", ") ||
                "All four sequences assigned"}
              . The current backend requires all modalities.
            </p>
          )}
          {fileError && <ErrorBox error={fileError} />}{" "}
          {run.error && <ErrorBox error={run.error} />}
          <div role="status" className="upload-status">
            {run.isPending
              ? progress
              : studyId
                ? "Study created. Retry continues with this study."
                : ""}
          </div>
        </section>
        <aside>
          <section className="panel">
            <p className="eyebrow">ANALYSIS CONFIGURATION</p>
            <h2>Select an inference mode</h2>
            {["baseline", "improved", "comparative"].map((m) => {
              const enabled =
                available(
                  caps.data?.[
                    m === "baseline"
                      ? "brain_mri_baseline_inference"
                      : "brain_mri_improved_inference"
                  ],
                ) && available(caps.data?.brain_mri_baseline_inference);
              return (
                <label
                  className={`mode-option ${!enabled ? "unavailable" : ""}`}
                  key={m}
                >
                  <input
                    type="radio"
                    name="mode"
                    checked={mode === m}
                    onChange={() => setMode(m)}
                    disabled={!enabled || run.isPending}
                  />
                  <span>
                    <strong>
                      {m === "improved"
                        ? "Feature-distilled student"
                        : m === "comparative"
                          ? "Comparative analysis"
                          : "Pretrained baseline"}
                    </strong>
                    <small>
                      {enabled
                        ? m === "comparative"
                          ? "Both models, separately persisted masks"
                          : "Checkpoint available"
                        : "Unavailable · awaiting compatible checkpoint"}
                    </small>
                  </span>
                </label>
              );
            })}
            <button
              className="primary wide"
              disabled={
                run.isPending ||
                !name.trim() ||
                fields.some((k) => !files[k]) ||
                !available(caps.data?.brain_mri_baseline_inference) ||
                (mode !== "baseline" &&
                  !available(caps.data?.brain_mri_improved_inference))
              }
              onClick={() => run.mutate()}
            >
              {run.isPending ? "Uploading & submitting…" : "Run analysis"}
            </button>
            <p className="muted">
              Files go to your configured research backend. Source volumes
              remain in browser memory only for the current session.
            </p>
          </section>
          <section className="capability-note">
            <Layers size={22} />
            <h3>Whole-body PET/CT</h3>
            <p>
              {String(
                caps.data?.whole_body_pet_ct_inference ??
                  "Checking backend capability…",
              )}
            </p>
            <Link to="/workspace/system">View capability details</Link>
          </section>
        </aside>
      </div>
    </>
  );
}
export function System() {
  const paths = [
    "ready",
    "device",
    "capabilities",
    "model-registry",
    "dataset-summary",
  ];
  return (
    <>
      <Heading eyebrow="SYSTEM & PROVENANCE" title="Know your environment.">
        Live capabilities, checkpoint availability and dataset provenance.
      </Heading>
      <div className="system-grid">
        {paths.map((path) => (
          <SystemPanel key={path} path={path} />
        ))}
      </div>
    </>
  );
}
function SystemPanel({ path }: { path: string }) {
  const q = useApi<RecordData>(`/system/${path}`);
  return (
    <section className="panel">
      <div className="panel-heading">
        <h2>{path.replaceAll("-", " ")}</h2>
        <Server size={17} />
      </div>
      {q.error ? (
        <ErrorBox error={q.error} retry={() => void q.refetch()} />
      ) : q.isPending ? (
        <State title="Reading system…" />
      ) : (
        <DataView data={q.data} />
      )}
    </section>
  );
}
