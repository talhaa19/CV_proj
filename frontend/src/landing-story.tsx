import asset from "../public/visual-kit/pretreat/provenance.json";
import { useVisualManifest } from "./visual-assets";
import { Brand } from "./ui";

import { lazy, Suspense, useState } from "react";

import { Link } from "react-router-dom";

import OverlayReveal from "./visual-kit/react/OverlayReveal";
import { BrainHeroPlaceholder } from "./visual-kit/react/brain-hero-parts";

const Hero = lazy(() => import("./visual-kit/react/BrainHero"));

// The placeholder has the hero's full frame (render, mode buttons, caption),
// so nothing shifts while the Three.js chunk downloads.
export function MedicalHero() {
  return (
    <Suspense fallback={<BrainHeroPlaceholder />}>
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
        <div className="mri-preview-window">
          <img
            src={`/visual-kit/pretreat/modality-${modality}.png`}

            alt={`${asset.patient_id} ${modality}, native axial slice ${asset.axial_voxel}`}
          />
        </div>

        <figcaption>
          {modality} <span>Original MRI · no prediction overlay</span>
        </figcaption>
      </figure>
    </section>
  );
}

export function SegmentationStory() {
  const manifest = useVisualManifest();
  const prediction = manifest.data?.comparison;
  return (
    <section className="segmentation-story">
      <div className="story-intro">
        <p className="eyebrow">FROM INTENSITY TO LOCALIZATION</p>

        <h2>
          Inspect the <em>{prediction ? "prediction." : "annotation."}</em>
        </h2>

        <p>
          {prediction
            ? `Inspect source MRI and the AdaMM prediction for ${prediction.case_id}. Model output is research evidence, not a clinical diagnosis.`
            : "Slide between genuine source MRI and the dataset expert annotation on the same voxel grid. This is ground truth, not an AdaMM prediction."}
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

      <div className="annotation-comparison">
        <OverlayReveal
          source={
            prediction?.source ?? "/visual-kit/pretreat/modality-FLAIR.png"
          }

          overlay={
            prediction?.overlay ?? "/visual-kit/pretreat/annotation-overlay.png"
          }

          prediction={!!prediction}
          caption={
            prediction
              ? `${prediction.case_id} · AdaMM prediction · checkpoint ${prediction.checkpoint_sha256.slice(0, 12)} · job ${prediction.job_id}`
              : `${asset.patient_id} - FLAIR - axial voxel ${asset.axial_voxel} - Expert annotation, NOT a model prediction. Source hashes and affine verified during generation.`
          }
        />
        {prediction && (
          <a className="prediction-provenance" href={prediction.provenance_url}>
            Prediction asset provenance
          </a>
        )}
      </div>
    </section>
  );
}

export function WorkstationPreview() {
  const manifest = useVisualManifest();
  const preview = manifest.data?.workstation_preview;
  return (
    <div className="preview-frame">
      <div className="preview-bar">
        <Brand />
        <span>IMAGING WORKSTATION</span>
        <span className="status">
          {preview
            ? "AdaMM workstation capture"
            : "Historical workstation capture"}
        </span>
      </div>
      <img
        className="workstation-preview-image"
        src={preview?.image ?? "/visual-kit/real/workstation-preview.png"}
        alt={
          preview
            ? `AdaMM workstation for ${preview.case_id}, checkpoint ${preview.checkpoint_sha256.slice(0, 12)}`
            : "Historical MSD workstation capture with genuine MRI and legacy segmentation"
        }
        loading="lazy"
      />
      <div className="preview-bottom">
        Axial · Coronal · Sagittal{" "}
        <span>
          {preview ? (
            <a href={preview.provenance_url}>
              AdaMM · {preview.case_id} · asset provenance
            </a>
          ) : (
            "Historical MSD / SegResNet example · not AdaMM"
          )}
        </span>
      </div>
    </div>
  );
}
