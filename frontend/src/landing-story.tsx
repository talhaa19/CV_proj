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
          src="/visual-kit/real/hero-fallback.png"
          alt="Genuine MRI demonstration"
        />
      }
    >
      <Hero />
    </Suspense>
  );
}
export function ModalityStory() {
  const [modality, setModality] = useState("FLAIR");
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
            ["T1w", "Anatomical"],
            ["T1gd", "Contrast-enhanced"],
            ["T2w", "Fluid-sensitive"],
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
          BRATS_004 · frozen validation cohort · axial voxel 94
          <br />
          MSD Task01 / CC BY-SA 4.0 ·{" "}
          <a href="/visual-kit/real/provenance.json">Asset provenance</a>
        </p>
      </div>
      <figure className="modality-figure">
        <img
          src={`/visual-kit/real/modality-${modality}.png`}
          alt={`BRATS_004 ${modality}, aligned axial slice 94`}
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
          Reveal the <em>prediction.</em>
        </h2>
        <p>
          Slide between the source MRI and the genuine pretrained segmentation,
          exported together from the same voxel grid.
        </p>
        <img
          className="region-legend-svg"
          src="/visual-kit/svg/tumor-region-legend.svg"
          alt="Whole tumor, tumor core and enhancing tumor are overlapping regions"
        />
        <Link className="text-link" to="/workspace/new">
          Explore a study in the workstation
        </Link>
      </div>
      <OverlayReveal
        source="/visual-kit/real/modality-FLAIR.png"
        overlay="/visual-kit/real/flair-prediction-overlay.png"
        caption="BRATS_004 · FLAIR · slice 94 · native-grid alignment and source upload SHA-256 verified. Prediction is not ground truth."
      />
    </section>
  );
}
