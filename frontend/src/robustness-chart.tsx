import { useState } from "react";
import { metric, type RecordData } from "./api";
export default function RobustnessChart({ rows }: { rows: RecordData[] }) {
  const keys = [...new Set(rows.flatMap((row) => Object.keys(row)))].filter(
    (k) => /^(WT|TC|ET)_/.test(k),
  );
  const [selected, setSelected] = useState("WT_dice");
  const conditions = [...new Set(rows.map((row) => String(row.condition)))];
  const groups = conditions.map((condition) => {
    const cohort = rows.filter((row) => row.condition === condition);
    const values = cohort
      .map((row) => row[selected])
      .filter((v): v is number => typeof v === "number" && Number.isFinite(v));
    return {
      condition,
      total: cohort.length,
      n: values.length,
      mean: values.length
        ? values.reduce((a, b) => a + b, 0) / values.length
        : null,
    };
  });
  const maximum = /(dice|iou|precision|recall)$/.test(selected)
    ? 1
    : Math.max(...groups.map((g) => g.mean ?? 0), 1);
  return (
    <div className="robustness-chart">
      <div className="filter-row">
        <label>
          Measured metric{" "}
          <select
            aria-label="Chart metric"
            value={selected}
            onChange={(e) => setSelected(e.target.value)}
          >
            {keys.map((k) => (
              <option key={k} value={k}>
                {k.replaceAll("_", " ")}
              </option>
            ))}
          </select>
        </label>
        <span className="muted">
          Arithmetic mean · no inferred confidence interval
        </span>
      </div>
      {groups.map((group) => (
        <div className="chart-row" key={group.condition}>
          <span>{group.condition.replaceAll("_", " ")}</span>
          <div className="chart-track">
            <div
              style={{
                width: `${Math.max(0, (group.mean ?? 0) / maximum) * 100}%`,
              }}
            />
          </div>
          <strong>{metric(group.mean)}</strong>
          <small>
            {group.n}/{group.total} defined
          </small>
        </div>
      ))}
      <p className="muted">
        Undefined and infinite values remain in the table and are excluded from
        these finite means. Axis: 0–{metric(maximum)}.
      </p>
    </div>
  );
}
