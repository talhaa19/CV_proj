import { useState } from "react";
import type { RecordData } from "./api";
export function findHistories(
  data: unknown,
  path = "Supplied history",
  depth = 0,
): { name: string; rows: RecordData[] }[] {
  if (depth > 10 || !data || typeof data !== "object") return [];
  if (Array.isArray(data)) {
    if (
      data.length > 1 &&
      data.every(
        (r) => r && typeof r === "object" && typeof r.epoch === "number",
      )
    )
      return [{ name: path, rows: data }];
    return data.flatMap((v, i) => findHistories(v, `${path} ${i}`, depth + 1));
  }
  return Object.entries(data).flatMap(([k, v]) =>
    findHistories(v, k, depth + 1),
  );
}
export default function TrainingHistory({ data }: { data: unknown }) {
  const histories = findHistories(data);
  const [metric, setMetric] = useState("");
  if (!histories.length) return null;
  const keys = [
    ...new Set(histories.flatMap((h) => h.rows.flatMap((r) => Object.keys(r)))),
  ].filter(
    (k) =>
      k !== "epoch" &&
      histories.some((h) => h.rows.some((r) => typeof r[k] === "number")),
  );
  const selected = keys.includes(metric)
    ? metric
    : keys.includes("val_loss")
      ? "val_loss"
      : keys[0];
  return (
    <section className="training-history">
      <h3>Supplied training history</h3>
      <label>
        Series{" "}
        <select
          value={selected}
          aria-label="Training history metric"
          onChange={(e) => setMetric(e.target.value)}
        >
          {keys.map((k) => (
            <option key={k}>{k}</option>
          ))}
        </select>
      </label>
      {histories.map((history) => {
        const points = history.rows.filter(
          (r) =>
            typeof r[selected] === "number" &&
            Number.isFinite(r[selected] as number),
        );
        if (!points.length) return null;
        const min = Math.min(...points.map((r) => r[selected] as number)),
          max = Math.max(...points.map((r) => r[selected] as number));
        const minEpoch = Math.min(...points.map((r) => r.epoch as number)),
          maxEpoch = Math.max(...points.map((r) => r.epoch as number));
        const line = points
          .map(
            (r) =>
              `${30 + (((r.epoch as number) - minEpoch) / Math.max(1, maxEpoch - minEpoch)) * 640},${190 - (((r[selected] as number) - min) / Math.max(0.00001, max - min)) * 150}`,
          )
          .join(" ");
        return (
          <figure key={history.name}>
            <figcaption>
              {history.name} · {selected} · {points.length} supplied samples
            </figcaption>
            <svg
              viewBox="0 0 700 225"
              role="img"
              aria-label={`${history.name} ${selected} by supplied epoch`}
            >
              <path d="M30 25V195H680" fill="none" stroke="#c0d1ba" />
              <polyline
                fill="none"
                stroke="#548e73"
                strokeWidth="2"
                points={line}
              />
              <text x="30" y="220">
                Epoch {minEpoch}
              </text>
              <text x="570" y="220">
                Epoch {maxEpoch}
              </text>
              <text x="35" y="20">
                {min.toPrecision(4)}–{max.toPrecision(4)}
              </text>
            </svg>
          </figure>
        );
      })}
    </section>
  );
}
