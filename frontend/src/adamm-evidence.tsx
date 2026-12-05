import DeployedResearch from "./deployed-research";
import { useState } from "react";
import { useApi, type RecordData } from "./api";
import Evidence, { collectRows } from "./evidence";
import TrainingHistory from "./training-history";
import { DataView, ErrorBox, State } from "./ui";

export default function AdaMMEvidence() {
  const list = useApi<{
    experiments: {
      id: string;
      name: string;
      description: string;
      results_json_path?: string;
    }[];
  }>("/research/experiments?limit=50&offset=0");
  const [selected, setSelected] = useState("");
  const runs = (list.data?.experiments ?? []).filter(
    (e) =>
      /adamm/i.test(`${e.name} ${e.results_json_path ?? ""}`) &&
      !/defective|legacy|archived/i.test(
        `${e.name} ${e.description} ${e.results_json_path ?? ""}`,
      ),
  );
  const id = runs.some((r) => r.id === selected)
    ? selected
    : (
        runs.find((r) =>
          /eval|selected.model|final/i.test(
            `${r.name} ${r.results_json_path ?? ""}`,
          ),
        ) ?? runs[0]
      )?.id;
  const detail = useApi<RecordData>(
    `/research/experiments/${id}/results`,
    !!id,
  );
  const rows = collectRows(detail.data).filter((r) =>
    Object.keys(r).some((k) => /^(NET|ED)_/.test(k)),
  );
  const artifact = detail.data?.results as RecordData | undefined;
  const deployed =
    !!artifact?.student_by_condition &&
    Array.isArray(artifact?.per_patient_evaluation_rows);
  return (
    <section className="panel adamm-evidence">
      <h2>Corrected AdaMM evidence</h2>
      <p className="muted">
        Registered AdaMM measurements. Archived and defective runs are excluded;
        published paper results are separate from these measurements.
      </p>
      {list.error && (
        <ErrorBox error={list.error} retry={() => void list.refetch()} />
      )}
      {runs.length > 0 && (
        <label>
          Registered AdaMM experiment{" "}
          <select
            aria-label="AdaMM experiment"
            value={id}
            onChange={(e) => setSelected(e.target.value)}
          >
            {runs.map((r) => (
              <option value={r.id} key={r.id}>
                {r.name}
              </option>
            ))}
          </select>
        </label>
      )}
      {detail.error && (
        <ErrorBox error={detail.error} retry={() => void detail.refetch()} />
      )}
      {deployed ? (
        <DeployedResearch artifact={artifact!} />
      ) : rows.length ? (
        <Evidence rows={rows} />
      ) : (
        <State
          title={
            list.isPending || (id && detail.isPending)
              ? "Loading AdaMM evidence…"
              : "AdaMM evaluation pending"
          }
        >
          <p>
            No NET / ED / ET evaluation rows have been supplied by a registered
            AdaMM experiment. No scores are inferred from training loss or
            checkpoint availability.
          </p>
        </State>
      )}
      {detail.data && !deployed && (
        <details className="evidence-support" open={!rows.length}>
          <summary>Supplied training histories</summary>
          <TrainingHistory data={detail.data} />
        </details>
      )}
      {!deployed && (
        <details className="evidence-support">
          <summary>Metric conventions and availability</summary>
          <p className="muted">
            Charts support supplied teacher / corrected-student histories and
            per-patient or missing-modality metrics. Dice, IoU, HD95 with
            supplied units, sensitivity, precision, false-positive /
            false-negative volumes, lesion-level results and latency stay
            undefined until measured and registered. The current aggregate
            robustness endpoint serves historical MSD results.
          </p>
        </details>
      )}
      {detail.data && !deployed && (
        <details>
          <summary>
            Supplied configuration, provenance and evaluation artifact
          </summary>
          <DataView data={detail.data} />
        </details>
      )}
    </section>
  );
}
