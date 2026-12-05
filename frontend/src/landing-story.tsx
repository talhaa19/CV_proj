import asset from "../public/visual-kit/pretreat/provenance.json";

import { lazy, Suspense, useState } from "react";

import { Link } from "react-router-dom";

import OverlayReveal from "./visual-kit/react/OverlayReveal";

const Hero = lazy(() => import("./visual-kit/react/SliceStackHero"));

export function MedicalHero() {
  return (
    <Suspense
      fallback={
        <img
          className="hero-real-fallback"

          src="/visual-kit/pretreat/hero-fallback.png"

          alt="Pretreat validation MRI with expert annotation, not prediction"
        />
      }
    >
      <Hero />
    </Suspense>
  );
}

export function ModalityStory() {
  const [modality, setModality] = useState("T1");

  return (
    <section className="modality-story" id="modalities">
      <div className="story-intro">
        <p className="eyebrow">ONE STUDY. FOUR COMPLEMENTARY VIEWS.</p>

        <h2>
          Anatomy, <em>in alignment.</em>
        </h2>

        <p>
          Explore the same axial plane in four MRI sequences. Each reveals a
          different aspect of the original scan.
        </p>

        <div
          className="modality-tabs"

          role="group"

          aria-label="Demonstration MRI sequence"
        >
          {[
            ["FLAIR", "Fluid-sensitive"],

            ["T1", "Anatomical"],

            ["T1Gd", "Contrast-enhanced"],

            ["T2", "Fluid-sensitive"],
          ].map(([m, label]) => (
            <button
              key={m}

              aria-pressed={modality === m}

              className={modality === m ? "selected" : ""}

              onClick={() => setModality(m)}
            >
              <strong>{m}</strong>

              <small>{label}</small>
            </button>
          ))}
        </div>

        <details className="modality-schema">
          <summary>How the sequences complement each other</summary>

          <img
            className="scientific-diagram"

            src="/visual-kit/svg/modality-identifiers.svg"

            alt="Conceptual schematic of four complementary MRI sequences"
          />
        </details>

        <p className="provenance-caption">
          {asset.patient_id} · validation · axial voxel {asset.axial_voxel}
          <br />
          Pretreat-MetsToBrain-Masks / CC BY 4.0 ·{" "}
          <a href="/visual-kit/pretreat/provenance.json">Asset provenance</a>
        </p>
      </div>

      <figure className="modality-figure">
        <img
          src={`/visual-kit/pretreat/modality-${modality}.png`}

          alt={`${asset.patient_id} ${modality}, native axial slice ${asset.axial_voxel}`}
        />

        <figcaption>
          {modality} <span>Original MRI · no prediction overlay</span>
        </figcaption>
      </figure>
    </section>
  );
}

export function SegmentationStory() {
  return (
    <section className="segmentation-story">
      <div className="story-intro">
        <p className="eyebrow">FROM INTENSITY TO LOCALIZATION</p>

        <h2>
          Inspect the <em>annotation.</em>
        </h2>

        <p>
          Slide between genuine source MRI and the dataset expert annotation on
          the same voxel grid. This is ground truth, not an AdaMM prediction.
        </p>

        <p className="annotation-legend">
          <span>NET · Necrotic tumor core</span>
          <span>ED · Edema</span>
          <span>ET · Enhancing tumor</span>
        </p>

        <Link className="text-link" to="/workspace/new">
          Explore a study in the workstation
        </Link>
      </div>

      <OverlayReveal
        source="/visual-kit/pretreat/modality-FLAIR.png"

        overlay="/visual-kit/pretreat/annotation-overlay.png"

        caption={`${asset.patient_id} - FLAIR - axial voxel ${asset.axial_voxel} - Expert annotation, NOT a model prediction. Source hashes and affine verified during generation.`}
      />
    </section>
  );
}
