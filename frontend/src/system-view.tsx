import { ModelReadiness, ResearchIdentity } from "./methodology";
import { useState } from "react";
import { Check, Copy, Server, Monitor, Layers, Database } from "lucide-react";
import { useApi, type RecordData } from "./api";
import { DataView, ErrorBox, Heading, Status } from "./ui";
function Technical({ data }: { data: unknown }) {
  return (
    <details className="technical-details">
      <summary>Technical details · all supplied fields</summary>
      <DataView data={data} />
    </details>
  );
}
function Hash({ value }: { value: string }) {
  const [expanded, setExpanded] = useState(false);
  const [copied, setCopied] = useState(false);
  return (
    <div className="hash-value">
      <code>
        {expanded ? value : `${value.slice(0, 12)}…${value.slice(-8)}`}
      </code>
      <button
        aria-label="Copy hash"
        onClick={() =>
          void navigator.clipboard.writeText(value).then(() => setCopied(true))
        }
      >
        {copied ? <Check size={14} /> : <Copy size={14} />}
      </button>
      <button onClick={() => setExpanded(!expanded)}>
        {expanded ? "Collapse" : "Expand"}
      </button>
    </div>
  );
}
function Value({ value }: { value: unknown }) {
  if (typeof value === "string") {
    if (/^[a-f\d]{40,}$/i.test(value)) return <Hash value={value} />;
    if (/^https?:\/\//.test(value))
      return (
        <a
          className="source-link"
          href={value}
          target="_blank"
          rel="noreferrer"
        >
          {new URL(value).hostname} · View source
        </a>
      );
    return <span className="long-value">{value}</span>;
  }
  return <DataView data={value} />;
}
export default function SystemView() {
  const ready = useApi<RecordData>("/system/ready");
  const device = useApi<RecordData>("/system/device");
  const caps = useApi<RecordData>("/system/capabilities");
  const registry = useApi<RecordData>("/system/model-registry");
  const dataset = useApi<RecordData>("/system/dataset-summary");
  const primaryDataset = dataset.data
    ?.primary_dataset_pretreat_metstobrain_masks as RecordData | undefined;
  const validation = primaryDataset?.dataset_validation as
    RecordData | undefined;
  const checkpoint = primaryDataset?.checkpoint_provenance as
    RecordData | undefined;
  const models = Array.isArray(registry.data?.trained_models)
    ? (registry.data.trained_models as RecordData[])
    : [];
  return (
    <>
      <Heading eyebrow="SYSTEM & PROVENANCE" title="Know your environment.">
        Readiness, capabilities and the origins of every result.
      </Heading>
      <ModelReadiness />
      <ResearchIdentity />
      <section className="panel" aria-label="Primary AdaMM checkpoint">
        <h2>Deployed AdaMM model</h2>
        {dataset.isPending ? (
          <p role="status">Loading primary dataset and checkpoint…</p>
        ) : checkpoint ? (
          <>
            <p>
              Pretreat-MetsToBrain-Masks ·{" "}
              {String(validation?.n_patients_valid ?? "Unavailable")} verified
              patients · {String(checkpoint.state)} checkpoint
            </p>
            <Value value={checkpoint.student_checkpoint_sha256} />
            <details>
              <summary>
                Primary dataset, frozen split and checkpoint provenance
              </summary>
              <DataView data={primaryDataset} />
            </details>
          </>
        ) : (
          !dataset.error && <p>Primary checkpoint provenance is unavailable.</p>
        )}
      </section>
      <section className="panel">
        <h2>Primary method registry</h2>
        <dl className="structured-fields">
          {Object.entries(
            (registry.data?.primary_methodology as RecordData) ?? {},
          ).map(([key, value]) => (
            <div key={key}>
              <dt>{key.replaceAll("_", " ")}</dt>
              <dd>
                <Value value={value} />
              </dd>
            </div>
          ))}
        </dl>
        <p className="muted">
          Checkpoint identity, hash, training configuration and evaluation
          provenance appear here when the backend supplies them. Availability
          does not establish demonstrated performance.
        </p>
      </section>
      <div className="system-health-strip">
        <div>
          <Server size={23} />
          <span>
            Backend readiness
            <strong>
              {ready.isPending
                ? "Checking…"
                : ready.error
                  ? "Unreachable"
                  : String(
                      ready.data?.status ??
                        (ready.data?.ready ? "Ready" : "See readiness checks"),
                    )}
            </strong>
          </span>
        </div>
        <div>
          <Monitor size={23} />
          <span>
            Compute device
            <strong>
              {String(device.data?.device ?? "Unavailable").toUpperCase()}
            </strong>
          </span>
        </div>
        <div>
          <Layers size={23} />
          <span>
            Primary model
            <strong>AdaMM student</strong>
          </span>
        </div>
        <div>
          <Database size={23} />
          <span>
            Primary AdaMM cohort
            <strong>
              {validation?.n_patients_valid === undefined
                ? "—"
                : String(validation.n_patients_valid)}{" "}
              patients
            </strong>
          </span>
        </div>
      </div>
      {[ready.error, device.error, caps.error, registry.error, dataset.error]
        .filter(Boolean)
        .map((error, i) => (
          <ErrorBox
            key={i}
            error={error}
            retry={() => {
              void ready.refetch();
              void device.refetch();
              void caps.refetch();
              void registry.refetch();
              void dataset.refetch();
            }}
          />
        ))}
      <section className="panel">
        <div className="panel-heading">
          <h2>Capability matrix</h2>
          <span>Refreshed from the research backend</span>
        </div>
        <div className="capability-matrix">
          {Object.entries(caps.data || {}).map(([key, value]) => {
            const status =
              key === "adamm_inference_state" && typeof value === "string"
                ? value
                : typeof value === "string" &&
                    /^available(?: \(legacy\))?$/.test(value)
                  ? "available"
                  : typeof value === "boolean"
                    ? value
                      ? "yes"
                      : "no"
                    : "unavailable";
            return (
              <div key={key}>
                <div>
                  <h3>
                    {key === "feature_distillation_training"
                      ? "Legacy feature-distillation training"
                      : key.replaceAll("_", " ")}
                  </h3>
                  {typeof value === "string" && value !== "available" && (
                    <p>
                      {value
                        .replace(/^unavailable:\s*/, "")
                        .replace(/\s*--\s*see\s+[^)]*/g, "")
                        .replace(/\(see .*?\)/g, "")
                        .trim()}
                    </p>
                  )}
                </div>
                <Status value={status} />
              </div>
            );
          })}
        </div>
        <Technical data={caps.data} />
      </section>
      <details className="panel historical-system">
        <summary>Historical SegResNet model registry</summary>
        <div className="panel-heading">
          <h2>Historical model registry</h2>
          <span>Availability does not establish evaluation or superiority</span>
        </div>
        {models.map((model, i) => (
          <article className="model-record" key={i}>
            <div className="model-record-heading">
              <Layers size={23} />
              <h3>
                {String(
                  model.name ??
                    model.architecture ??
                    model.model_name ??
                    `Acquired model ${i + 1}`,
                )}
              </h3>
              <Status value="available" />
            </div>
            <dl className="structured-fields">
              {Object.entries(model).map(([key, value]) => (
                <div key={key}>
                  <dt>{key.replaceAll("_", " ")}</dt>
                  <dd>
                    <Value value={value} />
                  </dd>
                </div>
              ))}
            </dl>
          </article>
        ))}
        <p className="muted">
          {String(
            registry.data?.improved_model_status ??
              "Reading student checkpoint availability…",
          ).replace(/\(see .*?\)/g, "")}
        </p>
        <Technical data={registry.data} />
      </details>
      <div className="system-bottom-grid">
        <details className="panel historical-system">
          <summary>Historical MSD dataset provenance</summary>
          <h2>Historical MSD dataset provenance</h2>
          <dl className="structured-fields">
            {Object.entries(dataset.data || {})
              .filter(
                ([key]) =>
                  ![
                    "integrity_checks_total",
                    "integrity_failures",
                    "duplicate_patient_ids_found",
                    "duplicate_content_found",
                  ].includes(key),
              )
              .map(([key, value]) => (
                <div key={key}>
                  <dt>{key.replaceAll("_", " ")}</dt>
                  <dd>
                    <Value value={value} />
                  </dd>
                </div>
              ))}
          </dl>
          <Technical data={dataset.data} />
        </details>
        <section className="panel">
          <h2>Runtime & readiness</h2>
          <dl className="structured-fields">
            {Object.entries({ ...device.data, ...ready.data }).map(
              ([key, value]) => (
                <div key={key}>
                  <dt>{key.replaceAll("_", " ")}</dt>
                  <dd>
                    <Value value={value} />
                  </dd>
                </div>
              ),
            )}
          </dl>
          <div className="notice">
            Research environment. Predictions require independent evaluation.
            Historical pretrained checkpoint patient overlap remains unresolved.
          </div>
          <Technical data={{ device: device.data, readiness: ready.data }} />
        </section>
      </div>
    </>
  );
}
