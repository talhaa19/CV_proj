import { useEffect, useRef, useState } from "react";
import { Minus, Pause, Play, Plus, RotateCcw } from "lucide-react";
import {
  mountBrainScene,
  type BrainMode,
  type BrainSceneController,
  type PredictionState,
} from "../webgl/brain-scene";
import {
  BRAIN_FALLBACK,
  BRAIN_FALLBACK_ALT,
  BrainCaption,
  BrainModes,
  anatomy,
  prediction,
} from "./brain-hero-parts";

const TAGS: Record<BrainMode, string> = {
  anatomy: "PATIENT MRI · 3D SURFACE",
  segmentation: "ADAMM PREDICTION · ED",
  combined: "MRI SURFACE + ADAMM ED",
};
const emptyRegions = prediction.empty_regions.join(" · ");

function useReducedMotion() {
  const query = "(prefers-reduced-motion: reduce)";
  const [reduced, setReduced] = useState(() => matchMedia(query).matches);
  useEffect(() => {
    const media = matchMedia(query);
    const change = () => setReduced(media.matches);
    media.addEventListener("change", change);
    return () => media.removeEventListener("change", change);
  }, []);
  return reduced;
}

export default function BrainHero() {
  const host = useRef<HTMLDivElement>(null);
  const scene = useRef<BrainSceneController | null>(null);
  const reduced = useReducedMotion();
  const [status, setStatus] = useState<"loading" | "ready" | "failed">(
    "loading",
  );
  const [epoch, setEpoch] = useState(0);
  const [mode, setMode] = useState<BrainMode>("anatomy");
  const [opacity, setOpacity] = useState(0.3);
  // null = follow the reduced-motion preference until the user decides.
  const [userRotation, setUserRotation] = useState<boolean | null>(null);
  const rotating = userRotation ?? !reduced;
  const [predictionState, setPredictionState] =
    useState<PredictionState>("idle");
  // Retrying is the user's explicit choice, so it also accepts software WebGL.
  const [allowSoftware, setAllowSoftware] = useState(false);
  const latest = useRef({ mode, opacity, rotating, allowSoftware });
  latest.current = { mode, opacity, rotating, allowSoftware };

  useEffect(() => {
    const node = host.current;
    if (!node) return;
    let controller: BrainSceneController;
    try {
      controller = mountBrainScene(node, {
        anatomyUrl: anatomy.url,
        predictionUrl: prediction.meshes.ED.url,
        rotate: latest.current.rotating,
        allowSoftware: latest.current.allowSoftware,
        onReady: () => setStatus("ready"),
        onError: () => setStatus("failed"),
        onContextLost: () => setStatus("failed"),
        // The failed state hides the canvas host, so remount as loading.
        onContextRestored: () => {
          setStatus("loading");
          setEpoch((n) => n + 1);
        },
        onPrediction: setPredictionState,
      });
    } catch {
      // WebGL could not be created: the static render stays in place.
      queueMicrotask(() => setStatus("failed"));
      return;
    }
    controller.setAnatomyOpacity(latest.current.opacity);
    controller.setMode(latest.current.mode);
    scene.current = controller;
    return () => {
      controller.dispose();
      scene.current = null;
    };
  }, [epoch]);

  useEffect(() => scene.current?.setMode(mode), [mode]);
  useEffect(() => scene.current?.setAnatomyOpacity(opacity), [opacity]);
  useEffect(() => scene.current?.setRotation(rotating), [rotating]);

  const ready = status === "ready";
  const showsPrediction = mode !== "anatomy";
  const retry = () => {
    setAllowSoftware(true);
    setStatus("loading");
    setEpoch((n) => n + 1);
  };

  return (
    <figure className="brain-hero" data-status={status} data-mode={mode}>
      <div className={`brain-stage ${ready ? "is-ready" : ""}`}>
        <img
          className="brain-fallback"
          src={BRAIN_FALLBACK}
          alt={BRAIN_FALLBACK_ALT}
          aria-hidden={ready}
        />
        <div className="brain-canvas-host" ref={host} />
        <span className="visual-tag">{TAGS[mode]}</span>
        {showsPrediction && (
          <div className="brain-legend">
            <span>
              <i className="region-dot ED" /> ED · edema, predicted
            </span>
            {emptyRegions && <span>{emptyRegions} · none predicted</span>}
            {predictionState === "loading" && (
              <span role="status">Loading prediction mesh…</span>
            )}
            {predictionState === "error" && (
              <button
                className="brain-retry"
                onClick={() => scene.current?.retryPrediction()}
              >
                Prediction mesh unavailable · Retry
              </button>
            )}
          </div>
        )}
        {status === "failed" ? (
          <span className="brain-hint">
            Static render · 3D unavailable{" "}
            <button className="brain-retry" onClick={retry}>
              Retry 3D
            </button>
          </span>
        ) : (
          <span className="brain-hint">
            <span className="fine-pointer">
              Drag to orbit · Ctrl + scroll to zoom
            </span>
            <span className="coarse-pointer">
              Swipe sideways to turn · pinch to zoom
            </span>
          </span>
        )}
        <div
          className="brain-toolbar"
          role="toolbar"
          aria-label="3D view controls"
        >
          <button
            aria-label={rotating ? "Pause rotation" : "Resume rotation"}
            title={rotating ? "Pause rotation" : "Resume rotation"}
            disabled={!ready}
            onClick={() => setUserRotation(!rotating)}
          >
            {rotating ? <Pause size={15} /> : <Play size={15} />}
          </button>
          <button
            aria-label="Zoom out"
            title="Zoom out"
            disabled={!ready}
            onClick={() => scene.current?.zoom(-1)}
          >
            <Minus size={15} />
          </button>
          <button
            aria-label="Zoom in"
            title="Zoom in"
            disabled={!ready}
            onClick={() => scene.current?.zoom(1)}
          >
            <Plus size={15} />
          </button>
          <button
            aria-label="Reset view"
            title="Reset view"
            disabled={!ready}
            onClick={() => scene.current?.reset()}
          >
            <RotateCcw size={15} />
          </button>
        </div>
      </div>
      <div className="brain-controls">
        <BrainModes
          mode={mode}
          onMode={setMode}
          isDisabled={(value) => status === "failed" && value !== "anatomy"}
        />
        {mode === "combined" && (
          <label className="brain-opacity">
            Anatomy opacity
            <input
              type="range"
              min={0.1}
              max={0.9}
              step={0.05}
              value={opacity}
              onChange={(e) => setOpacity(+e.target.value)}
            />
          </label>
        )}
      </div>
      <BrainCaption showsPrediction={showsPrediction} />
    </figure>
  );
}
