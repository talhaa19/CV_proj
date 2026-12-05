import SavedAnalysis from "./saved-analysis";
import { ModelReadiness, MethodologyDiagram } from "./methodology";
import {
  MedicalHero,
  ModalityStory,
  SegmentationStory,
  WorkstationPreview,
} from "./landing-story";
import { useState } from "react";
import {
  Link,
  NavLink,
  Outlet,
  useLocation,
  useNavigate,
  useParams,
} from "react-router-dom";
import { useMutation, useQueryClient, useQueries } from "@tanstack/react-query";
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
  ChevronLeft,
  ChevronRight,
  Trash2,
  PanelLeftClose,
  Check,
  Monitor,
} from "lucide-react";
import { available, request, useApi, type Study, type RecordData } from "./api";
import { Brand, Confirm, ErrorBox, Heading, State, Status } from "./ui";
export function Landing() {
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
            <MedicalHero />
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
            T1 <i /> T1Gd <i /> T2 <i /> FLAIR
          </div>
          <span>OPEN RESEARCH · GROUP G-18</span>
        </div>
        <ModalityStory />
        <SegmentationStory />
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
          <WorkstationPreview />
        </section>
        <section className="pipeline">
          <p className="eyebrow">FROM SCAN TO SPATIAL INSIGHT</p>
          <MethodologyDiagram />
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
              AdaMM investigates brain metastasis segmentation with incomplete
              MRI. A complete-modality teacher guides a student with a
              combination-specific Adapter Bank, graph refinement and
              lesion-presence guidance.
            </p>
            <Link className="text-link" to="/workspace/research">
              Enter the research laboratory ↗
            </Link>
            <p className="research-note">
              Availability, training and measured improvement are distinct.
              Results are shown only when supplied by the backend.
            </p>
          </div>
          <div className="research-method-diagram">
            <ModelReadiness />
          </div>{" "}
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
  const recent = useApi<{
    recent_activity: { job_id: string; status: string }[];
  }>("/dashboard");
  const last = recent.data?.recent_activity.find((j) =>
    ["completed", "running", "queued"].includes(j.status),
  );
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
          {last && (
            <NavLink
              className="recent-analysis-shortcut"
              to={`/workspace/viewer/${last.job_id}`}
              onClick={() => setMobile(false)}
            >
              <Box size={18} />
              <span>Recent Analysis</span>
            </NavLink>
          )}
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
                ? available(caps.data.adamm_inference)
                  ? "AdaMM ready"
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
      <ModelReadiness />
      <div className="overview-banner">
        <div>
          <p className="eyebrow">MULTIMODAL BRAIN MRI</p>
          <h2>Explore your next perspective.</h2>
          <p>
            Upload an MRI study to explore segmentation, tumor regions and 3D
            reconstruction.
          </p>
          <Link to="/workspace/new" className="button primary">
            <Plus size={17} /> Start a new analysis
          </Link>
          {q.data?.recent_activity.find((j) => j.status === "completed") && (
            <Link
              className="button resume-analysis"
              to={`/workspace/viewer/${q.data.recent_activity.find((j) => j.status === "completed")!.job_id}`}
            >
              Resume recent analysis
            </Link>
          )}
        </div>
        <img
          className="dashboard-mri"
          src="/visual-kit/pretreat/annotation-overlay.png"
          alt="Pretreat validation MRI with expert annotation, not a prediction"
        />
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
            Database totals include historical overlapping WT / TC / ET regions.
            These are not a unique tumor count or AdaMM performance evidence.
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
                <StudyMethodLabel study={s} />
              </td>
              <td>{new Date(s.created_at + "Z").toLocaleDateString()}</td>
              <td>
                <Status value={s.status} />
              </td>
              <td>
                <StudyQuickOpen id={s.id} />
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
function studyMethod(study?: Study) {
  if (
    study?.pipeline === "adamm" ||
    study?.jobs?.some((j) => j.mode === "adamm")
  )
    return "adamm";
  if (
    study?.pipeline === "legacy" ||
    study?.jobs?.some((j) =>
      ["baseline", "improved", "comparative"].includes(j.mode),
    )
  )
    return "legacy";
  return "unknown";
}
function StudyMethodLabel({ study }: { study: Study }) {
  const detail = useApi<Study>(
    `/studies/${study.id}`,
    study.pipeline === undefined,
  );
  const method = studyMethod(
    study.pipeline !== undefined ? study : (detail.data ?? study),
  );
  return (
    <small className={`study-method ${method}`}>
      {method === "adamm"
        ? "Current AdaMM"
        : method === "legacy"
          ? "Historical MSD"
          : detail.isFetching
            ? "Reading methodology…"
            : "Methodology unclassified"}
    </small>
  );
}
function StudyQuickOpen({ id }: { id: string }) {
  const q = useApi<Study>(`/studies/${id}`);
  const job = q.data?.jobs
    ?.filter((j) => ["completed", "running", "queued"].includes(j.status))
    .at(-1);
  return job ? (
    <Link
      className="direct-workstation-link"
      to={`/workspace/viewer/${job.id}`}
    >
      {job.status === "completed" ? "Open Workstation" : "Resume analysis"}
      <small>
        {job.mode} · {job.status}
      </small>
    </Link>
  ) : (
    <Link to={`/workspace/studies/${id}`}>Study details</Link>
  );
}
export function Studies() {
  const [offset, setOffset] = useState(0);
  const [search, setSearch] = useState("");
  const [status, setStatus] = useState("all");
  const [method, setMethod] = useState("all");
  const q = useApi<{ total: number; items: Study[] }>(
    `/studies?limit=20&offset=${offset}`,
  );
  const details = useQueries({
    queries: (q.data?.items ?? []).map((s) => ({
      queryKey: [`/studies/${s.id}`],
      queryFn: ({ signal }: { signal: AbortSignal }) =>
        request<Study>(`/studies/${s.id}`, { signal }),
      enabled: s.pipeline === undefined,
      staleTime: 30000,
    })),
  });
  const items =
    q.data?.items
      .map((s, i) => ({ ...s, ...details[i]?.data }))
      .filter(
        (s) =>
          s.name.toLowerCase().includes(search.toLowerCase()) &&
          (status === "all" || s.status === status) &&
          (method === "all" || studyMethod(s) === method),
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
          <select
            aria-label="Filter study methodology"
            value={method}
            onChange={(e) => setMethod(e.target.value)}
          >
            <option value="all">All methodologies</option>
            <option value="adamm">Current AdaMM</option>
            <option value="legacy">Historical MSD</option>
            <option value="unknown">Unclassified</option>
          </select>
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
            {q.data.pipeline === "adamm" &&
              !q.data.jobs?.some((j) =>
                ["queued", "running"].includes(j.status),
              ) && (
                <>
                  <SavedAnalysis id={q.data.id} />
                  <Link to={`/workspace/new?study=${q.data.id}`}>
                    Add or replace MRI modalities
                  </Link>
                </>
              )}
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
export { default as NewAnalysis } from "./new-analysis";
export { default as System } from "./system-view";
