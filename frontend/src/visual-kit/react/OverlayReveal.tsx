import { useState } from "react";
/** Use ONLY source + overlay PNGs exported on the exact same voxel grid. */
export default function OverlayReveal({
  source,
  overlay,
  caption,
  prediction = false,
}: {
  source: string;
  overlay: string;
  caption: string;
  prediction?: boolean;
}) {
  const [position, setPosition] = useState(50);
  return (
    <figure
      className={`overlay-reveal${prediction ? " prediction-preview" : ""}`}
      style={{ margin: 0 }}
    >
      <div
        className="mri-preview-window reveal-window"
        style={{
          position: "relative",
          background: "#080e10",
          overflow: "hidden",
        }}
      >
        <img
          src={source}
          alt="Source MRI slice"
          style={{ width: "100%", display: "block" }}
        />
        <div
          className="reveal-overlay"
          style={{
            position: "absolute",
            inset: 0,
            clipPath: `inset(0 ${100 - position}% 0 0)`,
          }}
        >
          <img
            src={overlay}
            alt={
              prediction
                ? "Aligned AdaMM prediction overlay"
                : "Aligned expert annotation overlay"
            }
            style={{
              position: "absolute",
              inset: 0,
              width: "100%",
              height: "100%",
            }}
          />
        </div>
        <span
          aria-hidden
          style={{
            position: "absolute",
            left: `${position}%`,
            top: 0,
            bottom: 0,
            borderLeft: "2px solid white",
          }}
        />
      </div>
      <label>
        {prediction ? "Reveal AdaMM prediction" : "Reveal expert annotation"}{" "}
        <input
          type="range"
          min="0"
          max="100"
          value={position}
          onChange={(e) => setPosition(Number(e.target.value))}
        />
      </label>
      <figcaption>{caption}</figcaption>
    </figure>
  );
}
