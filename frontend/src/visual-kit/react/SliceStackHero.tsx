import { useEffect, useRef, useState } from "react";
import { RotateCcw, Move3D } from "lucide-react";
import defaultAssets from "../../../public/visual-kit/hero-assets.json";
import {
  mountSliceStack,
  type SliceStackController,
} from "../webgl/slice-stack.mjs";
export default function SliceStackHero() {
  const [assets, setAssets] = useState(defaultAssets);
  useEffect(() => {
    const abort = new AbortController();
    void fetch("/visual-kit/hero-assets.json", {
      signal: abort.signal,
      cache: "no-cache",
    })
      .then((r) => (r.ok ? r.json() : null))
      .then((a) => {
        if (
          !a ||
          !["annotation", "prediction"].includes(a.kind) ||
          !Array.isArray(a.textures) ||
          a.textures.length !== 5
        )
          return;
        if (
          ![...a.textures, a.fallback, a.provenance_url].every(
            (p) => typeof p === "string" && p.startsWith("/visual-kit/"),
          )
        )
          return;
        if (
          a.kind === "prediction" &&
          (a.model_variant !== "adamm" ||
            !/^[a-f0-9]{64}$/i.test(a.checkpoint_sha256 ?? ""))
        )
          return;
        setAssets(a);
      })
      .catch(() => {});
    return () => abort.abort();
  }, []);
  const canvas = useRef<HTMLCanvasElement>(null);
  const controller = useRef<SliceStackController | null>(null);
  const [failed, setFailed] = useState(false);
  const [ready, setReady] = useState(false);
  const [epoch, setEpoch] = useState(0);
  const [spread, setSpread] = useState(0.48);
  const [reduced, setReduced] = useState(
    () => matchMedia("(prefers-reduced-motion: reduce)").matches,
  );
  useEffect(() => {
    const media = matchMedia("(prefers-reduced-motion: reduce)");
    const change = () => setReduced(media.matches);
    media.addEventListener("change", change);
    return () => media.removeEventListener("change", change);
  }, []);
  useEffect(() => {
    if (reduced || !canvas.current) return;
    let active = true;
    setReady(false);
    setFailed(false);
    mountSliceStack(canvas.current, {
      textures: assets.textures,
      onError: (error) => {
        if (!active) return;
        if (error.message.includes("restored")) setEpoch((n) => n + 1);
        else setFailed(true);
      },
    })
      .then((c) => {
        if (!active) {
          c.dispose();
          return;
        }
        controller.current = c;
        setSpread(0.48);
        setReady(true);
      })
      .catch(() => {
        if (active) setFailed(true);
      });
    return () => {
      active = false;
      controller.current?.dispose();
      controller.current = null;
    };
  }, [epoch, reduced, assets]);
  return (
    <figure className="slice-stack-hero">
      <div className="slice-stack-stage">
        <span className="visual-tag">
          {assets.kind === "prediction"
            ? "ADAMM / MODEL PREDICTION"
            : "PRETREAT / EXPERT ANNOTATION"}
        </span>
        {(!ready || failed || reduced) && (
          <img
            className="hero-real-fallback"
            src={assets.fallback}
            alt={
              assets.kind === "prediction"
                ? "Genuine AdaMM prediction with checkpoint provenance"
                : "Pretreat validation MRI with expert annotation; not model prediction"
            }
          />
        )}
        <canvas
          ref={canvas}
          className={failed || reduced ? "canvas-disabled" : ""}
          tabIndex={failed || reduced ? -1 : 0}
          aria-label="Interactive MRI slice stack. Drag or use arrow keys to rotate. Home resets."
        />
        <span className="hero-interaction">
          <Move3D size={15} />
          {reduced
            ? "Static MRI · reduced motion"
            : failed
              ? "Static MRI · WebGL unavailable"
              : "Drag to explore · keyboard arrows to rotate"}
        </span>
      </div>
      <div className="hero-visual-controls">
        <label>
          Slice separation
          <input
            aria-label="Hero slice separation"
            disabled={!ready || failed || reduced}
            type="range"
            min=".16"
            max=".60"
            step=".005"
            value={spread}
            onChange={(e) => {
              setSpread(+e.target.value);
              controller.current?.setSpread(+e.target.value);
            }}
          />
        </label>
        <button
          onClick={() => {
            if (failed) setEpoch((n) => n + 1);
            else {
              controller.current?.reset();
              setSpread(0.48);
            }
          }}
          disabled={reduced}
        >
          <RotateCcw size={14} />
          {failed ? "Retry WebGL" : "Reset view"}
        </button>
      </div>
      <figcaption>
        {assets.kind === "prediction"
          ? "MRI + AdaMM prediction. Illustrative plane spacing."
          : "Genuine MRI + expert annotation. Illustrative color and plane spacing."}
        <br />
        NET / ED / ET ·{" "}
        {assets.kind === "prediction"
          ? "model output, not clinical evidence."
          : "not AdaMM predictions."}{" "}
        <a href={assets.provenance_url}>Asset provenance</a>
        {assets.kind === "prediction" && assets.voxel_counts && (
          <small className="hero-prediction-regions">
            {" "}
            Nonempty output:{" "}
            {Object.entries(assets.voxel_counts)
              .filter(([, count]) => count > 0)
              .map(([region]) => region)
              .join(", ") || "none"}
            . Empty classes are not rendered.
          </small>
        )}
      </figcaption>
    </figure>
  );
}
