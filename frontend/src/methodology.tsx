import { useState } from "react";
import { available, useApi, type RecordData } from "./api";
import { ErrorBox } from "./ui";

export const modalities = ["T1", "T1Gd", "T2", "FLAIR"];
export const regionNames: Record<string, string> = {
  NET: "Necrotic tumor core",
  ED: "Edema",
  ET: "Enhancing tumor",
  WT: "Whole tumor",
  TC: "Tumor core",
};
export function regionsFor(variant: string) {
  return variant === "adamm" ? ["NET", "ED", "ET"] : ["WT", "TC", "ET"];
}

export function ModelReadiness() {
  const caps = useApi<RecordData>("/system/capabilities");
  const registry = useApi<RecordData>("/system/model-registry");
  const primary = registry.data?.primary_methodology as RecordData | undefined;
  const ready = available(caps.data?.adamm_inference);
  const status = String(primary?.status ?? "Reading model registry...").split(
    /\s*--\s*see|\s*\(see/i,
  )[0];
  return (
    <section className="methodology-status" aria-label="AdaMM model readiness">
      <div className="readiness-line">
        <strong>AdaMM</strong>
        <span className={`readiness-dot ${ready ? "ready" : ""}`} />
        <span>
          {ready
            ? `${String(caps.data?.adamm_inference_state ?? "available")} model - ready for analysis`
            : caps.isPending
              ? "Checking readiness..."
              : "Analysis unavailable"}
        </span>
        <details>
          <summary>Model details</summary>
          <p>{status}</p>
          <p>
            Checkpoint availability and evaluated performance are separate.
            Upload preparation remains available.
          </p>
        </details>
      </div>
      {caps.error && (
        <ErrorBox error={caps.error} retry={() => void caps.refetch()} />
      )}
      {registry.error && (
        <ErrorBox
          error={registry.error}
          retry={() => void registry.refetch()}
        />
      )}
    </section>
  );
}

export function MethodologyDiagram() {
  return (
    <figure className="adamm-diagram">
      <svg
        viewBox="0 0 820 235"
        role="img"
        aria-label="AdaMM complete-modality teacher and missing-modality student architecture"
      >
        <defs>
          <marker
            id="compact-arrow"
            viewBox="0 0 10 10"
            refX="9"
            refY="5"
            markerWidth="5"
            markerHeight="5"
            orient="auto"
          >
            <path d="M0 0L10 5L0 10" fill="#608a79" />
          </marker>
        </defs>
        <g
          fill="none"
          stroke="#608a79"
          strokeWidth="1.4"
          markerEnd="url(#compact-arrow)"
        >
          <path d="M200 45H300M490 45H590M200 157H230M350 157H380M500 157H530M650 157H680" />
          <path d="M395 65V96H440V137" strokeDasharray="4 4" />
          <path d="M685 65V96H590V137" />
        </g>
        <g fill="#edf3e9" stroke="#b6c9b8">
          <rect x="10" y="25" width="190" height="40" rx="4" />
          <rect x="300" y="25" width="190" height="40" rx="4" />
          <rect x="590" y="25" width="190" height="40" rx="4" />
          <rect x="10" y="137" width="190" height="40" rx="4" />
          {[230, 380, 530, 680].map((x) => (
            <rect key={x} x={x} y="137" width="120" height="40" rx="4" />
          ))}
        </g>
        <g
          fill="#214c40"
          textAnchor="middle"
          fontFamily="sans-serif"
          fontSize="13"
        >
          <text x="105" y="50">
            Complete MRI - four inputs
          </text>
          <text x="395" y="50">
            Teacher encoder / decoder
          </text>
          <text x="685" y="50">
            Shared LGRM guidance
          </text>
          <text x="105" y="162">
            Available MRI + encoder
          </text>
          <text x="290" y="162">
            Adapter Bank
          </text>
          <text x="440" y="162">
            GARM
          </text>
          <text x="590" y="162">
            Decoder
          </text>
          <text x="740" y="162">
            NET / ED / ET
          </text>
          <text x="395" y="91" textAnchor="end" fontSize="11">
            BBDM - training only
          </text>
          <text x="10" y="202" textAnchor="start" fontSize="11">
            Student: 15 nonempty input combinations. Prediction masks retain
            native geometry for 3D reconstruction.
          </text>
        </g>
      </svg>
      <figcaption>
        <a href="https://arxiv.org/html/2509.15017v2">
          AdaMM architecture, section 3
        </a>
        . BBDM: Bi-Bottleneck Distillation; GARM: Graph-guided Adaptive
        Refinement; LGRM: Lesion-Presence-Guided Reliability. Dashed paths are
        training guidance. Architecture schematic, not a performance claim.
      </figcaption>
    </figure>
  );
}

export function ResearchIdentity() {
  return (
    <section className="panel">
      <p className="eyebrow">INSTRUCTOR-APPROVED RESEARCH</p>
      <h2>No Modality Left Behind</h2>
      <p>
        Adapting to Missing Modalities via Knowledge Distillation for Brain
        Tumor Segmentation.
      </p>
      <p>
        <a href="https://doi.org/10.1016/j.media.2026.104108">
          Medical Image Analysis, 2026 · AdaMM
        </a>
      </p>
      <dl className="simple-data">
        <div>
          <dt>Dataset</dt>
          <dd>
            <a href="https://doi.org/10.7937/6be1-r748">
              Pretreat-MetsToBrain-Masks
            </a>
          </dd>
        </div>
        <div>
          <dt>Verified patients</dt>
          <dd>200 · brain metastases</dd>
        </div>
        <div>
          <dt>Frozen patient split</dt>
          <dd>137 train / 24 validation / 39 held-out test</dd>
        </div>
        <div>
          <dt>Input / output</dt>
          <dd>T1, T1Gd, T2, FLAIR / disjoint NET, ED, ET</dd>
        </div>
      </dl>
      <p className="muted">
        Local manifest and frozen split, verified December 5, 2026. Reduced CPU
        training protocol; no claim of full numerical reproduction or clinical
        validation.
      </p>
    </section>
  );
}

export function ModalityCombinations() {
  const [selected, setSelected] = useState(15);
  return (
    <section className="panel">
      <h2>Fifteen nonempty modality combinations</h2>
      <p className="muted">
        Select a routing example. Filled circles mean a sequence is present.
        These are architecture routes, not evidence that every route has been
        evaluated.
      </p>
      <div className="combination-grid">
        {Array.from({ length: 15 }, (_, i) => i + 1).map((mask) => (
          <button
            key={mask}
            aria-pressed={selected === mask}
            onClick={() => setSelected(mask)}
            className={selected === mask ? "selected" : ""}
            aria-label={modalities
              .filter((_, bit) => mask & (1 << bit))
              .join(" + ")}
          >
            <svg
              viewBox="0 0 128 42"
              role="img"
              aria-label={`Combination ${mask}`}
            >
              {modalities.map((m, bit) => (
                <g key={m}>
                  <circle
                    cx={16 + bit * 32}
                    cy="12"
                    r="6"
                    fill={mask & (1 << bit) ? "#397765" : "none"}
                    stroke="#397765"
                  />
                  <text
                    x={16 + bit * 32}
                    y="35"
                    textAnchor="middle"
                    fontSize="9"
                    fill="#173f35"
                  >
                    {m}
                  </text>
                </g>
              ))}
            </svg>
          </button>
        ))}
      </div>
      <p role="status">
        Present:{" "}
        {modalities.filter((_, bit) => selected & (1 << bit)).join(", ")} →
        Adapter Bank route {selected}. All-missing input has no route.
      </p>
    </section>
  );
}
