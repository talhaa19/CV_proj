// Pieces of the landing brain that the loading placeholder and the live hero
// share. The placeholder renders the same frame (stage, mode buttons, caption)
// so nothing below the hero moves when the Three.js chunk arrives. This file
// stays in the main bundle, so it must not import three.
import provenance from "../../../public/visual-kit/adamm/brain/provenance.json";
import type { BrainMode } from "../webgl/brain-scene";

export const BRAIN_FALLBACK = "/visual-kit/adamm/brain/brain-render.webp";
export const BRAIN_FALLBACK_ALT =
  "3D surface of this patient's brain, reconstructed from T1Gd MRI";
export const MODES: [BrainMode, string][] = [
  ["anatomy", "Anatomy"],
  ["segmentation", "Segmentation"],
  ["combined", "Combined"],
];
export const anatomy = provenance.anatomy;
export const prediction = provenance.prediction;

export function BrainModes({
  mode,
  onMode,
  isDisabled,
}: {
  mode: BrainMode;
  onMode?: (mode: BrainMode) => void;
  isDisabled: (mode: BrainMode) => boolean;
}) {
  return (
    <div className="brain-modes" role="group" aria-label="3D view mode">
      {MODES.map(([value, label]) => (
        <button
          key={value}
          aria-pressed={mode === value}
          disabled={isDisabled(value)}
          onClick={() => onMode?.(value)}
        >
          {label}
        </button>
      ))}
    </div>
  );
}

export function BrainCaption({
  showsPrediction,
}: {
  showsPrediction: boolean;
}) {
  return (
    <figcaption>
      Surface reconstructed from this patient&apos;s T1Gd MRI (
      {provenance.case_id} · {provenance.dataset} · {provenance.license}).
      Anatomy, not a model output.
      {showsPrediction && (
        <>
          {" "}
          ED is the AdaMM research prediction for job{" "}
          {prediction.job_id.slice(0, 8)}, shown unmodified. It includes false
          positives and is not clinical evidence.
        </>
      )}{" "}
      <a href="/visual-kit/adamm/brain/provenance.json">Provenance</a>
    </figcaption>
  );
}

export function BrainHeroPlaceholder() {
  return (
    <figure className="brain-hero" data-status="loading" data-mode="anatomy">
      <div className="brain-stage">
        <img
          className="brain-fallback"
          src={BRAIN_FALLBACK}
          alt={BRAIN_FALLBACK_ALT}
        />
      </div>
      <div className="brain-controls">
        <BrainModes mode="anatomy" isDisabled={() => true} />
      </div>
      <BrainCaption showsPrediction={false} />
    </figure>
  );
}
