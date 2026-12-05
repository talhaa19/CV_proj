import AdaMMEvidence from "./adamm-evidence";
import DeployedResearch from "./deployed-research";
import {
  ModelReadiness,
  ModalityCombinations,
  MethodologyDiagram,
  ResearchIdentity,
} from "./methodology";
import TrainingHistory from "./training-history";
import Evidence, { collectRows } from "./evidence";
import { useState } from "react";
import { useApi, type RecordData } from "./api";
import { DataView, ErrorBox, Heading, State } from "./ui";
export default function Research({
  experiments = false,
}: {
  experiments?: boolean;
}) {
  const results = useApi<RecordData>("/research/robustness-results");
  const provenance = useApi<RecordData>("/research/model-provenance");
  const dataset = useApi<RecordData>("/system/dataset-summary");
  const [offset, setOffset] = useState(0);
  const list = useApi<{
    total: number;
    experiments: {
      id: string;
      name: string;
      description: string;
      created_at: string;
    }[];
  }>(`/research/experiments?limit=20&offset=${offset}`);
  const [selected, setSelected] = useState("");
  const detail = useApi<RecordData>(
    `/research/experiments/${selected}/results`,
    !!selected,
  );
  const [patient, setPatient] = useState("all");
  const selectedArtifact = detail.data?.results as RecordData | undefined;
  const [condition, setCondition] = useState("all");
  const rows = Array.isArray(results.data?.rows)
    ? (results.data.rows as RecordData[])
    : [];
  const patients = [...new Set(rows.map((r) => String(r.patient)))];
  const conditions = [...new Set(rows.map((r) => String(r.condition)))];
  const filtered = rows.filter(
    (r) =>
      (patient === "all" || r.patient === patient) &&
      (condition === "all" || r.condition === condition),
  );
  return (
    <>
      <Heading
        eyebrow={experiments ? "EXPERIMENT HISTORY" : "RESEARCH LABORATORY"}
        title={experiments ? "A traceable record." : "Evidence, with context."}
      >
        {experiments
          ? "Registered experiments and their supplied artifacts."
          : "AdaMM methodology, genuine registered experiments and explicitly historical evidence."}
      </Heading>
      <ModelReadiness />
      {!experiments && (
        <>
          <AdaMMEvidence />
          <details className="panel research-method-details">
            <summary>Paper, dataset and methodology</summary>
            <ResearchIdentity />
            <section>
              <h2>AdaMM methodology</h2>
              <MethodologyDiagram />
            </section>
            <ModalityCombinations />
          </details>
        </>
      )}
      {!experiments && (
        <details className="panel historical-research">
          <summary>Historical MSD / SegResNet experiments · not AdaMM</summary>
          <div className="notice">
            Historical pretrained patient overlap is unresolved. These artifacts
            do not demonstrate AdaMM performance.
          </div>
          <div className="arm-grid">
            {[
              ["A", "Pretrained SegResNet", "Acquired reference checkpoint"],
              [
                "B",
                "Augmentation control",
                "Availability and evaluation reported by registered experiments",
              ],
              [
                "C",
                "Feature-distilled student",
                "Availability and evaluation reported by registered experiments",
              ],
            ].map(([a, b, c]) => (
              <div key={a}>
                <span>{a}</span>
                <h3>{b}</h3>
                <p>{c}</p>
              </div>
            ))}
          </div>
          <section className="panel">
            <div className="panel-heading">
              <h2>Baseline robustness measurements</h2>
              <span>
                {patients.length} evaluated patients · {conditions.length}{" "}
                conditions
              </span>
            </div>
            <p className="muted">
              Validation subset · Patient-level results. Confidence intervals
              and held-out test evidence are displayed only when supplied.
            </p>
            {results.error ? (
              <ErrorBox
                error={results.error}
                retry={() => void results.refetch()}
              />
            ) : rows.length ? (
              <>
                <div className="filter-row">
                  <label>
                    Patient{" "}
                    <select
                      value={patient}
                      onChange={(e) => setPatient(e.target.value)}
                    >
                      <option value="all">All patients</option>
                      {patients.map((p) => (
                        <option key={p}>{p}</option>
                      ))}
                    </select>
                  </label>
                  <label>
                    Condition{" "}
                    <select
                      value={condition}
                      onChange={(e) => setCondition(e.target.value)}
                    >
                      <option value="all">All conditions</option>
                      {conditions.map((p) => (
                        <option key={p}>{p}</option>
                      ))}
                    </select>
                  </label>
                </div>
                <Evidence rows={filtered} />
              </>
            ) : (
              <State
                title={
                  results.isPending ? "Loading results…" : "Evaluation pending"
                }
              >
                <p>
                  {String(
                    results.data?.detail ||
                      "No measured robustness rows supplied.",
                  )}
                </p>
              </State>
            )}
          </section>
          <section className="panel">
            <h2>Dataset & frozen split</h2>
            {dataset.error ? (
              <ErrorBox error={dataset.error} />
            ) : (
              <>
                <p className="muted">
                  {String(dataset.data?.patient_count ?? "—")} patients · frozen
                  patient-level train / validation / test split.
                </p>
                <details>
                  <summary>Inspect dataset and split provenance</summary>
                  <DataView data={dataset.data} />
                </details>
              </>
            )}
          </section>
          <section className="panel">
            <h2>Checkpoint provenance</h2>
            {provenance.error ? (
              <ErrorBox error={provenance.error} />
            ) : (
              <details>
                <summary>Inspect complete checkpoint provenance</summary>
                <DataView data={provenance.data} />
              </details>
            )}
          </section>
        </details>
      )}
      <section className="panel">
        <div className="panel-heading">
          <h2>Registered experiments</h2>
          <span>{list.data?.total ?? "—"} registered</span>
        </div>
        {list.error ? (
          <ErrorBox error={list.error} retry={() => void list.refetch()} />
        ) : list.data?.experiments.length ? (
          <div className="experiment-list">
            {list.data.experiments.map((e) => (
              <button
                key={e.id}
                className={selected === e.id ? "selected" : ""}
                onClick={() => setSelected(e.id)}
              >
                <strong>{e.name}</strong>
                <span>
                  {e.description?.startsWith("Selected checkpoint:") && (
                    <b>
                      Checkpoint-selection summary · not the final cohort
                      evaluation.{" "}
                    </b>
                  )}
                  {e.description || "No description supplied"}
                </span>
                <small>{new Date(e.created_at + "Z").toLocaleString()}</small>
              </button>
            ))}
          </div>
        ) : (
          <State
            title={
              list.isPending
                ? "Loading experiments…"
                : "No registered experiments"
            }
          >
            <p>
              CPU / AdaMM and historical experiment results appear here when the
              backend registers their artifacts.
            </p>
          </State>
        )}
        <div className="pagination">
          <button
            disabled={offset === 0}
            onClick={() => setOffset(offset - 20)}
          >
            Previous
          </button>
          <span>Page {offset / 20 + 1}</span>
          <button
            disabled={!list.data || offset + 20 >= list.data.total}
            onClick={() => setOffset(offset + 20)}
          >
            Next
          </button>
        </div>
      </section>
      {selected && (
        <section className="panel">
          <h2>Supplied experiment results</h2>
          <p className="notice">
            Verify the original experiment name, dataset, checkpoint hash and
            protocol below before interpreting these metrics. Archived defective
            student experiments remain historical.
          </p>
          <p className="muted">
            Supplied keys, arms, cohorts, conditions and metrics are preserved
            without replacing undefined values.
          </p>
          {detail.error ? (
            <ErrorBox error={detail.error} />
          ) : detail.isPending ? (
            <State title="Loading experiment…" />
          ) : selectedArtifact?.student_by_condition &&
            Array.isArray(selectedArtifact.per_patient_evaluation_rows) ? (
            <DeployedResearch artifact={selectedArtifact} />
          ) : (
            <>
              <Evidence rows={collectRows(detail.data)} />
              <TrainingHistory data={detail.data} />
              <details>
                <summary>Complete supplied experiment artifact</summary>
                <DataView data={detail.data} />
              </details>
            </>
          )}
        </section>
      )}
    </>
  );
}
