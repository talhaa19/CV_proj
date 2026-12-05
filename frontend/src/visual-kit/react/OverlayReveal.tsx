import { useState } from "react";
/** Use ONLY source + overlay PNGs exported on the exact same voxel grid. */
export default function OverlayReveal({
  source,
  overlay,
  caption,
}: {
  source: string;
  overlay: string;
  caption: string;
}) {
  const [position, setPosition] = useState(50);
  return (
    <figure style={{ margin: 0 }}>
      <div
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
        <img
          src={overlay}
          alt="Aligned expert annotation overlay"
          style={{
            position: "absolute",
            inset: 0,
            width: "100%",
            height: "100%",
            clipPath: `inset(0 ${100 - position}% 0 0)`,
          }}
        />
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
        Reveal expert annotation{" "}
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
