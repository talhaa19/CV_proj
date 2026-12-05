import { useState } from "react";
import { metric, type RecordData } from "./api";
export function collectRows(
  data: unknown,
  context: RecordData = {},
  depth = 0,
): RecordData[] {
  if (depth > 12 || !data || typeof data !== "object") return [];
  if (Array.isArray(data))
    return data.flatMap((v) => collectRows(v, context, depth + 1));
  const row = data as RecordData;
  const conditionGroups = Object.entries(row).filter(
    ([k, v]) =>
      /_by_condition$/.test(k) &&
      v &&
      typeof v === "object" &&
      !Array.isArray(v),
  );
  if (conditionGroups.length)
    return conditionGroups.flatMap(([k, v]) =>
      Object.entries(v as RecordData).flatMap(([condition, metrics]) =>
        collectRows(
          metrics,
          { ...context, model: k.replace(/_by_condition$/, ""), condition },
          depth + 1,
        ),
      ),
    );
  const inherited = {
    ...context,
    ...Object.fromEntries(
      Object.entries(row).filter(
        ([k, v]) =>
          [
            "arm",
            "model",
            "split",
            "cohort",
            "condition",
            "patient",
            "patient_id",
          ].includes(k) && typeof v !== "object",
      ),
    ),
  };
  const flat = { ...inherited, ...row };
  for (const [key, value] of Object.entries(row)) {
    const lesion = /^lesion_(NET|ED|ET|WT|TC)_(.+)$/.exec(key);
    if (lesion) flat[`${lesion[1]}_lesion_${lesion[2]}`] = value;
  }
  for (const r of ["NET", "ED", "WT", "TC", "ET"])
    if (row[r] && typeof row[r] === "object")
      for (const [k, v] of Object.entries(row[r] as RecordData))
        flat[`${r}_${k}`] = v;
  if (
    Object.keys(flat).some((k) =>
      /^(NET|ED|WT|TC|ET)_(dice|iou|hd95|precision|recall|sensitivity)/i.test(
        k,
      ),
    )
  )
    return [flat];
  return Object.entries(row).flatMap(([k, v]) =>
    collectRows(
      v,
      {
        ...inherited,
        ...(/^(teacher|student|baseline|control|distilled|arm_[abc])$/i.test(k)
          ? { arm: k }
          : {}),
      },
      depth + 1,
    ),
  );
}
function csv(rows: RecordData[]) {
  const keys = [...new Set(rows.flatMap((r) => Object.keys(r)))].filter((k) =>
    rows.every((r) => typeof r[k] !== "object" || r[k] === null),
  );
  const quote = (v: unknown) =>
    `"${String(v ?? "Undefined").replaceAll('"', '""')}"`;
  const text = [
    keys.map(quote).join(","),
    ...rows.map((r) => keys.map((k) => quote(r[k])).join(",")),
  ].join("\r\n");
  const url = URL.createObjectURL(
    new Blob([text], { type: "text/csv;charset=utf-8" }),
  );
  const a = document.createElement("a");
  a.href = url;
  a.download = "oncoscope-supplied-research.csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
export default function Evidence({ rows }: { rows: RecordData[] }) {
  const [region, setRegion] = useState("WT");
  const [measure, setMeasure] = useState("dice");
  const [search, setSearch] = useState("");
  const regions = rows.some((r) =>
    Object.keys(r).some((k) => /^(NET|ED)_/.test(k)),
  )
    ? ["NET", "ED", "ET"]
    : ["WT", "TC", "ET"];
  const activeRegion = regions.includes(region) ? region : regions[0];
  const keys = [...new Set(rows.flatMap((r) => Object.keys(r)))].filter((k) =>
    k.startsWith(activeRegion + "_"),
  );
  const metrics = keys.map((k) => k.slice(activeRegion.length + 1));
  const chosen = metrics.includes(measure) ? measure : metrics[0] || "dice";
  const field = `${activeRegion}_${chosen}`;
  const groups = [
    ...new Set(
      rows.map(
        (r) =>
          `${r.arm ?? r.model ?? "Supplied model"}|${r.condition ?? "supplied condition"}`,
      ),
    ),
  ].map((key) => {
    const [arm, condition] = key.split("|");
    const cohort = rows.filter(
      (r) =>
        String(r.arm ?? r.model ?? "Supplied model") === arm &&
        String(r.condition ?? "supplied condition") === condition,
    );
    const values = cohort
      .map((r) => r[field])
      .filter((v): v is number => typeof v === "number" && Number.isFinite(v));
    return {
      arm,
      condition,
      n: values.length,
      total: cohort.length,
      value: values.length
        ? values.reduce((a, b) => a + b, 0) / values.length
        : null,
    };
  });
  const max = /(dice|iou|precision|recall)$/.test(chosen)
    ? 1
    : Math.max(1, ...groups.map((g) => g.value ?? 0));
  const visible = rows.filter((r) =>
    JSON.stringify(r).toLowerCase().includes(search.toLowerCase()),
  );
  const columns = [
    "dice",
    "iou",
    "hd95_mm",
    "precision",
    "recall",
    "fp_volume_mm3",
    "fn_volume_mm3",
    "sensitivity",
    "hd95_vox",
    ...metrics.filter((k) => k.startsWith("lesion_")),
  ].filter((k) => metrics.includes(k));
  return (
    <div className="evidence">
      <div className="evidence-controls">
        <div className="segmented">
          {regions.map((r) => (
            <button
              key={r}
              className={r === activeRegion ? "selected" : ""}
              onClick={() => setRegion(r)}
            >
              {r}
            </button>
          ))}
        </div>
        <label>
          Metric{" "}
          <select
            aria-label="Research metric"
            value={chosen}
            onChange={(e) => setMeasure(e.target.value)}
          >
            {metrics.map((k) => (
              <option value={k} key={k}>
                {k.replaceAll("_", " ")}
              </option>
            ))}
          </select>
        </label>
        <span>
          {
            new Set(rows.map((r) => r.patient ?? r.patient_id).filter(Boolean))
              .size
          }{" "}
          supplied patients · {rows.length} observations
        </span>
      </div>
      <div
        className="evidence-chart"
        role="img"
        aria-label={`${activeRegion} ${chosen} actual measured values by condition and arm`}
      >
        {groups.map((g, i) => (
          <div className="evidence-bar-row" key={i}>
            <div>
              <strong>{g.condition.replaceAll("_", " ")}</strong>
              <small>{g.arm}</small>
            </div>
            <div className="evidence-track">
              <span style={{ width: `${((g.value ?? 0) / max) * 100}%` }} />
            </div>
            <b>{metric(g.value)}</b>
            <small>
              n={g.n}/{g.total}
            </small>
          </div>
        ))}
      </div>
      <p className="muted">
        Arithmetic mean of supplied finite values. Axis 0–{metric(max)}
        {chosen.includes("mm3") ? " mm³" : chosen.includes("mm") ? " mm" : ""}.
        Undefined values are preserved below; no confidence interval is
        inferred.
      </p>
      <div className="finding-strip">
        <strong>Missing-modality degradation</strong>
        <p>
          {groups.some((g) => g.condition.includes("missing"))
            ? "Compare the measured missing-sequence conditions with the complete-input reference above. These are observed failure modes, not independent generalization evidence."
            : "No missing-modality condition supplied for this selection."}
        </p>
      </div>
      <details className="raw-evidence">
        <summary>Inspect patient-level measurements · {activeRegion}</summary>
        <div className="filter-row">
          <input
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search supplied research rows"
            aria-label="Search research measurements"
          />
          <button onClick={() => csv(visible)}>
            Export supplied rows as CSV
          </button>
        </div>
        <p className="muted">
          CSV is generated locally from these supplied rows.
        </p>
        <div className="table-scroll">
          <table className="research-table">
            <thead>
              <tr>
                <th>Patient</th>
                <th>Condition / arm</th>
                {columns.map((k) => (
                  <th key={k}>
                    {activeRegion} {k.replaceAll("_", " ")}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {visible.map((r, i) => (
                <tr key={i}>
                  <td>{String(r.patient ?? r.patient_id ?? "Not supplied")}</td>
                  <td>
                    {String(r.condition ?? "Not supplied")}
                    <small>
                      {String(r.arm ?? r.model ?? "Supplied model")}
                    </small>
                  </td>
                  {columns.map((k) => (
                    <td key={k}>{metric(r[`${activeRegion}_${k}`])}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </div>
  );
}
