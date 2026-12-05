import { useState } from "react";
import { metric, type RecordData } from "./api";
import { checkedComparison, mainHistory, numericRow } from "./adamm-data";
import Evidence from "./evidence";
import TrainingHistory from "./training-history";
import { DataView } from "./ui";
import { modalities } from "./methodology";

const regions = ["NET", "ED", "ET"];
const metrics: Record<string, string> = {
  dice: "Dice",
  iou: "IoU",
  hd95_mm: "HD95 (mm)",
  precision: "Precision",
  recall: "Sensitivity / recall",
  fp_volume_mm3: "False-positive volume (mm³)",
  fn_volume_mm3: "False-negative volume (mm³)",
};
const shown = (value: unknown) =>
  typeof value === "number" && Number.isFinite(value)
    ? value.toFixed(4)
    : metric(value);

export default function DeployedResearch({
  artifact,
}: {
  artifact: RecordData;
}) {
  const [selected, setSelected] = useState("dice");
  const student = artifact.student_by_condition as Record<string, RecordData>;
  const cohort = artifact.validation_cohort as RecordData;
  const summary = artifact.training_completion_summary as RecordData;
  const teacherHistory = mainHistory(artifact.teacher_training_history);
  const studentHistory = mainHistory(
    artifact.corrected_student_training_history,
  );
  const comparison = checkedComparison(artifact);
  const rows = (
    (artifact.per_patient_evaluation_rows as RecordData[]) ?? []
  ).map(numericRow);
  const conditions = Object.entries(student).sort(([a, x], [b, y]) =>
    a === "complete"
      ? -1
      : b === "complete"
        ? 1
        : Number(y.n_present_modalities_mean) -
          Number(x.n_present_modalities_mean),
  );
  const finite = (data: RecordData, region: string, measure: string) =>
    Number(data[`${region}_${measure}_n_total`] ?? 0) -
    Number(data[`${region}_${measure}_n_undefined_or_infinite`] ?? 0);
  return (
    <div className="deployed-research">
      <div className="notice scientific-limitations">
        <strong>Low segmentation accuracy — research use only.</strong>
        <p>
          The student failed NET segmentation in this evaluation (mean defined
          NET Dice is zero). False positives and missed lesions remain
          substantial. Teacher scores are higher on all three complete-input
          regions. These results do not establish clinical utility, a controlled
          ablation, or an improvement over the teacher.
        </p>
        <p>
          Reduced CPU protocol: {String(summary.epochs_completed)} corrected
          student epochs; {teacherHistory.rows.length} teacher epochs;{" "}
          {String(summary.patch_size)}³ training patches;{" "}
          {String(summary.total_hours_authorized)}-hour student budget. Eight
          validation patients were evaluated, not the 39 held-out test patients.
          Patch-validation scores used during training are distinct from
          full-volume evaluation.
        </p>
      </div>
      <div className="research-facts">
        <span>
          <strong>{String(cohort.n_val_patients)}</strong> validation patients
        </span>
        <span>
          <strong>{conditions.length}</strong> modality combinations
        </span>
        <span>
          <strong>{rows.length}</strong> patient-condition observations
        </span>
      </div>
      <section aria-label="All modality combinations">
        <div className="panel-heading">
          <h3>Student · all 15 modality combinations</h3>
          <label>
            Evaluation metric{" "}
            <select
              aria-label="Combination evaluation metric"
              value={selected}
              onChange={(e) => setSelected(e.target.value)}
            >
              {Object.entries(metrics).map(([key, label]) => (
                <option key={key} value={key}>
                  {label}
                </option>
              ))}
            </select>
          </label>
        </div>
        <p className="muted">
          Reported means exclude undefined/nonfinite observations. Each cell
          includes its finite-patient count; zero is not replaced by an absent
          value.
        </p>
        <div className="table-scroll condition-table">
          <table>
            <thead>
              <tr>
                <th>Present MRI modalities</th>
                {regions.map((r) => (
                  <th key={r}>
                    {r} {metrics[selected]}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {conditions.map(([condition, data]) => {
                const missing = condition.startsWith("missing_")
                  ? condition.slice(8).split("_")
                  : [];
                return (
                  <tr key={condition} data-condition={condition}>
                    <th scope="row">
                      {modalities
                        .filter((m) => !missing.includes(m))
                        .join(" + ")}
                      <small>
                        {condition === "complete"
                          ? "Complete input"
                          : condition.replaceAll("_", " ")}
                      </small>
                    </th>
                    {regions.map((r) => (
                      <td key={r}>
                        <strong>{shown(data[`${r}_${selected}_mean`])}</strong>
                        <small>
                          {finite(data, r, selected)} /{" "}
                          {String(data[`${r}_${selected}_n_total`])} finite
                          patients
                        </small>
                      </td>
                    ))}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
      <section className="teacher-comparison">
        <h3>Teacher versus student · same complete-input cohort</h3>
        {comparison ? (
          <>
            <p className="muted">
              Identical {comparison.ids.length}-patient validation cohort;
              complete T1 / T1Gd / T2 / FLAIR inputs. Both bars use a fixed Dice
              axis from 0 to 1.
            </p>
            <svg
              viewBox="0 0 760 235"
              role="img"
              aria-label="Teacher versus student Dice on the verified eight-patient complete-modality cohort"
            >
              <path d="M100 22V205H650" fill="none" stroke="#bccdbb" />
              {[0, 0.25, 0.5, 0.75, 1].map((x) => (
                <g key={x}>
                  <path d={`M${100 + x * 550} 22V205`} stroke="#dce5d7" />
                  <text
                    x={100 + x * 550}
                    y="225"
                    textAnchor="middle"
                    fontSize="11"
                    fill="#657b6b"
                  >
                    {x}
                  </text>
                </g>
              ))}
              {regions.map((r, i) => (
                <g key={r}>
                  <text x="20" y={49 + i * 62} fill="#214c40">
                    {r}
                  </text>
                  {(["teacher", "student"] as const).map((model, j) => {
                    const value = comparison.regions[r][
                      `${model}_dice_mean`
                    ] as number;
                    return (
                      <g key={model}>
                        <rect
                          x="100"
                          y={30 + i * 62 + j * 22}
                          width={value * 550}
                          height="14"
                          fill={model === "teacher" ? "#246a54" : "#c29c62"}
                        />
                        <text
                          x="665"
                          y={42 + i * 62 + j * 22}
                          fontSize="11"
                          fill="#214c40"
                        >
                          {model}: {shown(value)}
                        </text>
                      </g>
                    );
                  })}
                </g>
              ))}
            </svg>
            <p className="muted">
              Teacher (emerald), student (ochre). NET has{" "}
              {finite(comparison.teacher, "NET", "dice")} teacher and{" "}
              {finite(comparison.student, "NET", "dice")} student finite
              observations of {comparison.ids.length}; absent-in-both Dice is
              undefined. This is an observational model comparison, not an
              isolated experimental ablation.
            </p>
            <details>
              <summary>Verified comparison cohort</summary>
              <p className="mono long-value">{comparison.ids.join(" · ")}</p>
            </details>
          </>
        ) : (
          <p className="notice">
            Comparison provenance does not match the registered cohort and
            aggregate metrics. No comparison chart is inferred.
          </p>
        )}
      </section>
      <section className="deployed-training">
        <h3>Actual training curves · probes excluded</h3>
        <p
          className="notice"
          aria-label="Checkpoint selection versus final evaluation"
        >
          Training-time best patch-validation Dice:{" "}
          {shown(summary.best_val_dice)}. Separate checkpoint-candidate
          selection score:{" "}
          {shown(
            (
              (artifact.selection_scores as RecordData | undefined)
                ?.student_best as RecordData | undefined
            )?.mean_dice,
          )}{" "}
          (complete-input selection pass). Neither is the final eight-patient
          evaluation score. Final evaluation: the eight-patient full-volume,
          per-region results and all 15 input conditions above. These use a
          different evaluation protocol and must not be presented as the same
          score.
        </p>
        <p className="muted">
          Teacher: {teacherHistory.rows.length} epochs; corrected student:{" "}
          {studentHistory.rows.length} epochs. Probe-prefix rows filtered from
          the supplied histories: {teacherHistory.excluded} teacher,{" "}
          {studentHistory.excluded} student. Each chart has its own y scale; the
          loss objectives are not directly comparable.
        </p>
        <TrainingHistory
          data={{
            teacher_main: teacherHistory.rows,
            corrected_student: studentHistory.rows,
          }}
        />
      </section>
      <details className="evidence-support">
        <summary>Per-patient results · {rows.length} observations</summary>
        <Evidence rows={rows} />
      </details>
      <details className="evidence-support">
        <summary>
          Checkpoint hashes, gating, adapter updates and metric conventions
        </summary>
        <DataView
          data={{
            checkpoint_hashes: artifact.checkpoint_hashes,
            gating_configuration: artifact.gating_configuration,
            adapter_update_counts: artifact.adapter_update_counts,
            metric_conventions: artifact.metric_conventions,
            validation_cohort: cohort,
          }}
        />
      </details>
    </div>
  );
}
