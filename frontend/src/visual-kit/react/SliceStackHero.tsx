import { useEffect, useRef, useState } from "react";
import { RotateCcw, Move3D } from "lucide-react";
import {
  mountSliceStack,
  type SliceStackController,
} from "../webgl/slice-stack.mjs";
const textures = Array.from(
  { length: 7 },
  (_, i) => `/visual-kit/real/layer-${String(i).padStart(2, "0")}.png`,
);
export default function SliceStackHero() {
  const canvas = useRef<HTMLCanvasElement>(null);
  const controller = useRef<SliceStackController | null>(null);
  const [failed, setFailed] = useState(false);
  const [ready, setReady] = useState(false);
  const [epoch, setEpoch] = useState(0);
  const [spread, setSpread] = useState(0.13);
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
      textures,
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
        c.setSpread(0.13);
        setSpread(0.13);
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
  }, [epoch, reduced]);
  return (
    <figure className="slice-stack-hero">
      <div className="slice-stack-stage">
        <span className="visual-tag">BRATS_004 / VALIDATION</span>
        {(!ready || failed || reduced) && (
          <img
            className="hero-real-fallback"
            src="/visual-kit/real/hero-fallback.png"
            alt="Genuine BRATS_004 MRI slice and pretrained segmentation"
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
          {failed
            ? "Static MRI · WebGL unavailable"
            : reduced
              ? "Static MRI · reduced motion"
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
            min=".025"
            max=".36"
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
              controller.current?.setSpread(0.13);
              setSpread(0.13);
            }
          }}
          disabled={reduced}
        >
          <RotateCcw size={14} />
          {failed ? "Retry WebGL" : "Reset view"}
        </button>
      </div>
      <figcaption>
        Real MRI + pretrained prediction · texture-based planes, exploded
        spacing.
        <br />
        TC / WT / ET overlap. Research visualization, not clinical evidence.
      </figcaption>
    </figure>
  );
}
