import { useRef, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import {
  available,
  post,
  request,
  retainSourceFiles,
  upload,
  useApi,
  type Study,
  type RecordData,
} from "./api";
import { fileHash, sourceIdentities } from "./identity";
import { inspectScan } from "./scan-preview";
import { sameGrid } from "./geometry";
import { checkMriFilename } from "./mri-filename";
import { ModelReadiness, modalities } from "./methodology";
import { ErrorBox, Heading } from "./ui";

export default function NewAnalysis() {
  const [params] = useSearchParams();
  const savedId = params.get("study");
  const saved = useApi<Study>(`/studies/${savedId}`, !!savedId, false);
  const caps = useApi<RecordData>("/system/capabilities");
  const [name, setName] = useState("");
  const [files, setFiles] = useState<Record<string, File>>({});
  const [previews, setPreviews] = useState<Record<string, string>>({});
  const [study, setStudy] = useState<string | undefined>(savedId ?? undefined);
  const [message, setMessage] = useState("");
  const [validated, setValidated] = useState<{
    status: string;
    missing_modalities: string[];
  }>();
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [checking, setChecking] = useState<string[]>([]);
  const tickets = useRef<Record<string, number>>({});
  const headers = useRef<
    Record<string, Awaited<ReturnType<typeof inspectScan>>["header"]>
  >({});
  const uploaded = useRef<Record<string, File>>({});
  const nav = useNavigate();
  const client = useQueryClient();
  const stored = saved.data?.files?.map((f) => f.modality) ?? [];
  const studyName = name || saved.data?.name || "";
  const present = modalities.filter((m) => files[m] || stored.includes(m));
  const missing = modalities.filter((m) => !present.includes(m));
  const assign = async (m: string, file?: File) => {
    if (!file) return;
    setValidated(undefined);
    const ticket = (tickets.current[m] ?? 0) + 1;
    tickets.current[m] = ticket;
    setErrors((e) => ({ ...e, [m]: "" }));
    setFiles((f) => {
      const next = { ...f };
      delete next[m];
      return next;
    });
    delete headers.current[m];
    setChecking((c) => [...new Set([...c, m])]);
    try {
      if (!/\.nii(\.gz)?$/i.test(file.name))
        throw Error("Select a NIfTI file (.nii or .nii.gz).");
      const filenameError = checkMriFilename(file.name, m);
      if (filenameError) throw Error(filenameError);
      if (!file.size || file.size > 500 * 1048576)
        throw Error("Files must be nonempty and no larger than 500 MB.");
      const scan = await inspectScan(file, false);
      if (tickets.current[m] !== ticket) return;
      headers.current[m] = scan.header;
      setFiles((f) => ({ ...f, [m]: file }));
      setPreviews((p) => ({ ...p, [m]: scan.preview }));
    } catch (e) {
      if (tickets.current[m] === ticket)
        setErrors((old) => ({
          ...old,
          [m]: e instanceof Error ? e.message : String(e),
        }));
    } finally {
      if (tickets.current[m] === ticket)
        setChecking((c) => c.filter((k) => k !== m));
    }
  };
  const geometry = Object.values(headers.current);
  const aligned = geometry.every((h) => sameGrid(geometry[0], h));
  const ready =
    !!studyName.trim() &&
    (!savedId || saved.data?.pipeline === "adamm") &&
    present.length > 0 &&
    !checking.length &&
    !Object.values(errors).some(Boolean) &&
    aligned;
  const run = useMutation({
    mutationFn: async (submit: boolean) => {
      if (!ready)
        throw Error(
          "Assign at least one valid, spatially aligned modality and a study name.",
        );
      let id = study;
      if (!id) {
        id = (
          await post<Study>("/studies", {
            name: studyName.trim(),
            pipeline: "adamm",
          })
        ).id;
        setStudy(id);
      }
      for (const m of present) {
        if (!files[m] || uploaded.current[m] === files[m]) continue;
        await upload(id, m, files[m], (n) =>
          setMessage(`${m}: ${n}% uploaded`),
        );
        uploaded.current[m] = files[m];
      }
      setMessage("Validating with the backend…");
      const validation = await post<{
        status: string;
        missing_modalities: string[];
      }>(`/studies/${id}/validate`);
      setValidated(validation);
      void client.invalidateQueries({
        queryKey: ["/studies?limit=20&offset=0"],
      });
      if (!submit) {
        setMessage(
          validation.status === "validated"
            ? `Study prepared and validated.${validation.missing_modalities.length ? ` Accepted missing inputs: ${validation.missing_modalities.join(", ")}.` : " Complete input."} Ready to submit AdaMM analysis.`
            : `Uploads saved. Backend validation did not accept this study. Missing inputs: ${validation.missing_modalities.join(", ") || "none reported"}. No inference submitted.`,
        );
        return;
      }
      if (validation.status !== "validated")
        throw Error(
          `Backend validation did not accept this study. Missing: ${validation.missing_modalities.join(", ") || "none reported"}. Your uploads are saved. Check input geometry and the backend validation requirements.`,
        );
      // Recheck live availability before initiating potentially expensive inference.
      const live = await request<RecordData>("/system/capabilities");
      if (!available(live.adamm_inference))
        throw Error(
          "AdaMM checkpoint unavailable. Study preparation is preserved.",
        );
      const hashes: Record<string, string> = {};
      for (const m of present)
        if (files[m]) hashes[m] = await fileHash(files[m]);
      setMessage("Submitting AdaMM analysis…");
      const job = await post<{ job_id: string }>(`/studies/${id}/jobs`, {
        mode: "adamm",
      });
      retainSourceFiles(job.job_id, files);
      sourceIdentities.set(job.job_id, hashes);
      void client.invalidateQueries();
      nav(`/workspace/viewer/${job.job_id}`);
    },
  });
  return (
    <div className="new-analysis-page">
      <Heading eyebrow="NEW MRI ANALYSIS" title="Start with the scan.">
        AdaMM · brain metastasis research · separate 3D NIfTI modalities
      </Heading>
      <ModelReadiness />
      <p className="notice">
        Public research demo: upload only authorized, de-identified research
        MRI. Do not upload private patient studies.
      </p>
      {saved.error && <ErrorBox error={saved.error} />}
      {savedId && (
        <p className="notice">
          Continuing saved AdaMM study. Existing uploads are retained. Replacing
          a modality changes the saved study inputs; existing completed
          predictions keep their original provenance. Newly selected volumes
          must belong to this study.
        </p>
      )}
      <div className="analysis-layout">
        <section className="panel upload-panel">
          <label className="field">
            Study name
            <input
              value={studyName}
              disabled={run.isPending || !!study}
              onChange={(e) => setName(e.target.value)}
              placeholder="Research study 01"
            />
          </label>
          <div className="file-pills" aria-label="Modality presence">
            {modalities.map((m) => (
              <span key={m}>
                {m} ·{" "}
                {files[m]
                  ? "Present"
                  : stored.includes(m)
                    ? "Saved on backend"
                    : "Missing"}
              </span>
            ))}
          </div>
          <div className="uploads">
            {modalities.map((m) => (
              <div key={m}>
                <label
                  className={`dropzone ${files[m] ? "has-file" : ""}`}
                  onDragOver={(e) => e.preventDefault()}
                  onDrop={(e) => {
                    e.preventDefault();
                    if (!run.isPending) void assign(m, e.dataTransfer.files[0]);
                  }}
                >
                  <input
                    type="file"
                    aria-label={`Upload ${m}`}
                    accept=".nii,.nii.gz"
                    disabled={run.isPending}
                    onChange={(e) => void assign(m, e.target.files?.[0])}
                  />
                  {files[m] && previews[m] && (
                    <img
                      className="upload-scan-preview"
                      src={previews[m]}
                      alt={`${m} actual local MRI preview`}
                    />
                  )}
                  <strong>{m}</strong>
                  <span>
                    {checking.includes(m)
                      ? "Reading NIfTI…"
                      : files[m]?.name ||
                        (stored.includes(m)
                          ? "Saved on backend. Browse to replace."
                          : "Drop NIfTI here or browse")}
                  </span>
                  <small>
                    {files[m]
                      ? `${(files[m].size / 1048576).toFixed(1)} MB · validated 3D header`
                      : ".nii / .nii.gz · up to 500 MB"}
                  </small>
                </label>
                {files[m] && !uploaded.current[m] && (
                  <button
                    disabled={run.isPending}
                    onClick={() => {
                      delete headers.current[m];
                      setFiles((f) => {
                        const next = { ...f };
                        delete next[m];
                        return next;
                      });
                    }}
                  >
                    Remove {m}
                  </button>
                )}
                {errors[m] && <ErrorBox error={errors[m]} />}
              </div>
            ))}
          </div>
          {!aligned && (
            <ErrorBox error="Modality dimensions or affines differ. Supply aligned volumes from the same study." />
          )}
          <p className="muted">
            Recognizable filenames: T1 = t1n, T1Gd = t1c, T2 = t2w, FLAIR = t2f.
            Conflicting assignments are rejected. Unrecognized names require
            manual verification.
          </p>
          <p className="muted">
            Order: T1 → T1Gd → T2 → FLAIR. At least one modality is required.
            Local header checks do not establish patient identity; only assign
            volumes from the same patient.
          </p>
          {run.error && (
            <ErrorBox
              error={run.error}
              retry={() => run.mutate(run.variables ?? false)}
            />
          )}
          <p role="status" className="upload-status">
            {message}
          </p>
          {study && (
            <Link to={`/workspace/studies/${study}`}>Open saved study</Link>
          )}
        </section>
        <aside>
          <section className="panel">
            <p className="eyebrow">ANALYSIS CONFIGURATION</p>
            <h2>One student. Fifteen combinations.</h2>
            <p className="analysis-explanation">
              The architecture routes each nonempty combination to its own
              adapter. Capability is separate from demonstrated performance on
              that combination.
            </p>
            <p>
              {present.length} present · {missing.length} missing
              {missing.length
                ? ` (${missing.join(", ")})`
                : " · complete input"}
            </p>
            <div className="notice" aria-label="Missing-modality guidance">
              {validated
                ? validated.status === "validated"
                  ? `Backend validation accepted ${modalities.filter((m) => !validated.missing_modalities.includes(m)).join(", ")}${validated.missing_modalities.length ? ` with ${validated.missing_modalities.join(", ")} missing` : ""}.`
                  : "Backend validation did not accept this study. Your uploads are saved; review the validation feedback."
                : "Choose any nonempty input combination. Prepare & validate checks the current backend's acceptance of your inputs before analysis."}
            </div>
            <div className="actions">
              <button
                disabled={!ready || run.isPending}
                onClick={() => run.mutate(false)}
              >
                Prepare & validate
              </button>
              <button
                className="primary"
                disabled={
                  !ready ||
                  run.isPending ||
                  !available(caps.data?.adamm_inference)
                }
                onClick={() => run.mutate(true)}
              >
                {run.isPending ? "Working…" : "Run AdaMM analysis"}
              </button>
            </div>
            <details className="upload-details">
              <summary>Input and model details</summary>
              <p className="muted">
                Checkpoint readiness refreshes every 30 seconds. Analysis uses
                AdaMM. Source files remain in browser memory for this session.
              </p>
            </details>
            <Link to="/workspace/studies">Inspect existing studies</Link>
          </section>
        </aside>
      </div>
    </div>
  );
}
