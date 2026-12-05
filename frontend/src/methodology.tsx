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
  return (
    <section
      className="panel methodology-status"
      aria-label="AdaMM model readiness"
    >
      <div className="panel-heading">
        <h2>AdaMM · primary methodology</h2>
        <span className="status">
          {available(caps.data?.adamm_inference)
            ? "Checkpoint available"
            : caps.isPending
              ? "Checking readiness…"
              : "Analysis unavailable"}
        </span>
      </div>
      <p>
        {
          String(
            primary?.status ?? "Reading the backend model registry…",
          ).split(/\s*--\s*see|\s*\(see/i)[0]
        }
      </p>
      <p className="muted">
        Architecture implementation, checkpoint availability and evaluated
        performance are separate milestones. A checkpoint alone does not
        demonstrate accuracy. Studies and upload preparation remain available.
      </p>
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
        viewBox="0 0 1000 470"
        role="img"
        aria-labelledby="adamm-title adamm-description"
      >
        <title id="adamm-title">
          AdaMM teacher and missing-modality student
        </title>
        <desc id="adamm-description">
          Training uses a complete-modality teacher with BBDM distillation. The
          student routes one of fifteen nonempty modality combinations through
          its encoder, Adapter Bank, GARM and decoder. Shared LGRM provides
          lesion presence guidance. Inference retains the student. Prediction
          masks can be reconstructed as native geometry meshes.
        </desc>
        <defs>
          <marker
            id="adamm-arrow"
            viewBox="0 0 10 10"
            refX="9"
            refY="5"
            markerWidth="6"
            markerHeight="6"
            orient="auto-start-reverse"
          >
            <path d="M0 0L10 5L0 10" fill="#376b60" />
          </marker>
        </defs>
        <g
          fill="none"
          stroke="#376b60"
          strokeWidth="2"
          markerEnd="url(#adamm-arrow)"
        >
          <path d="M215 88H290M540 88H650M420 120V170M420 225V278M215 310H260M375 310H405M520 310H550M665 310H695M810 310H850M900 340V395" />
          <path d="M740 120V170H550M740 225V278" strokeDasharray="6 5" />
        </g>
        <g fill="#e8eee4" stroke="#adc3b3">
          <rect x="20" y="55" width="195" height="65" rx="5" />
          <rect x="290" y="55" width="250" height="65" rx="5" />
          <rect x="650" y="55" width="180" height="65" rx="5" />
          <rect x="290" y="170" width="260" height="55" rx="5" />
          <rect x="650" y="170" width="180" height="55" rx="5" />
          <rect x="20" y="278" width="195" height="65" rx="5" />
          {[260, 405, 550, 695, 850].map((x) => (
            <rect key={x} x={x} y="278" width="115" height="65" rx="5" />
          ))}
          <rect x="790" y="395" width="195" height="55" rx="5" />
        </g>
        <g
          fill="#173f35"
          textAnchor="middle"
          fontFamily="sans-serif"
          fontSize="17"
        >
          <text x="117" y="82">
            Complete MRI
          </text>
          <text x="117" y="105" fontSize="13">
            T1 · T1Gd · T2 · FLAIR
          </text>
          <text x="415" y="83">
            Teacher
          </text>
          <text x="415" y="105" fontSize="13">
            Independent encoder → decoder
          </text>
          <text x="740" y="83">
            Shared LGRM
          </text>
          <text x="740" y="105" fontSize="13">
            Lesion presence guidance
          </text>
          <text x="420" y="195">
            BBDM · training only
          </text>
          <text x="420" y="214" fontSize="12">
            Style matching + adversarial alignment
          </text>
          <text x="740" y="202">
            Reliability guidance
          </text>
          <text x="117" y="305">
            Available MRI
          </text>
          <text x="117" y="327" fontSize="13">
            15 nonempty combinations
          </text>
          <text x="317" y="315">
            Encoder
          </text>
          <text x="462" y="306">
            Adapter
          </text>
          <text x="462" y="328">
            Bank
          </text>
          <text x="607" y="315">
            GARM
          </text>
          <text x="752" y="315">
            Decoder
          </text>
          <text x="907" y="305">
            Prediction
          </text>
          <text x="907" y="327" fontSize="13">
            NET · ED · ET
          </text>
          <text x="887" y="428">
            3D reconstruction
          </text>
          <text x="20" y="387" textAnchor="start" fontSize="14">
            Student inference path · missing channels are zero-filled
          </text>
        </g>
      </svg>
      <figcaption>
        Architecture schematic derived from{" "}
        <a href="https://arxiv.org/html/2509.15017v2">AdaMM §3</a> and the
        implemented model. GARM: Graph-guided Adaptive Refinement Module. BBDM:
        Bi-Bottleneck Distillation Module. LGRM: Lesion-Presence-Guided
        Reliability Module. Reconstruction is an application step; this diagram
        makes no measured performance claim.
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
