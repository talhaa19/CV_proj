import { describe, it, expect } from "vitest";
import { readFileSync } from "node:fs";
import { mainHistory, numericRow, checkedComparison } from "./adamm-data";
import type { RecordData } from "./api";

// Backend artifacts may contain Python nonfinite literals. The serving API
// converts those literals to null; mirror that serialization for this fixture.
const artifact = JSON.parse(
  readFileSync(
    "../artifacts/adamm_cpu/final_experiment_artifact.json",
    "utf8",
  ).replace(/:\s*(?:NaN|-?Infinity)(?=\s*[,}])/g, ": null"),
);
describe("registered AdaMM evidence semantics", () => {
  it("parses actual CSV numbers without converting undefined Dice to zero", () => {
    expect(
      numericRow({
        NET_dice: "nan",
        ED_dice: "0",
        ET_hd95_mm: "inf",
        patient: "BraTS-MET-00090-000",
      }),
    ).toEqual({
      NET_dice: null,
      ED_dice: 0,
      ET_hd95_mm: Infinity,
      patient: "BraTS-MET-00090-000",
    });
  });
  it("keeps the actual 11 teacher and 16 corrected-student epochs, excluding probe prefixes", () => {
    const teacher = mainHistory(artifact.teacher_training_history).rows;
    const student = mainHistory(
      artifact.corrected_student_training_history,
    ).rows;
    expect(teacher.map((r) => r.epoch)).toEqual(
      Array.from({ length: 11 }, (_, i) => i),
    );
    expect(student.map((r) => r.epoch)).toEqual(
      Array.from({ length: 16 }, (_, i) => i),
    );
    expect(typeof teacher[0].val_loss).toBe("number");
  });
  it("verifies the real eight-patient comparison against both aggregate dictionaries", () => {
    expect(checkedComparison(artifact)?.ids).toHaveLength(8);
    expect(Object.keys(artifact.student_by_condition)).toHaveLength(15);
    expect(artifact.per_patient_evaluation_rows).toHaveLength(120);
  });
  it("rejects mismatched cohorts and unverified comparison scores", () => {
    const mismatched = structuredClone(artifact) as RecordData;
    (mismatched.teacher_vs_student_comparison as RecordData).val_patient_ids = [
      "P1",
      "P2",
    ];
    expect(checkedComparison(mismatched)).toBeUndefined();
    const wrong = structuredClone(artifact);
    wrong.teacher_vs_student_comparison.per_region.ED.teacher_dice_mean = 1;
    expect(checkedComparison(wrong)).toBeUndefined();
    wrong.teacher_vs_student_comparison.per_region.ED.teacher_dice_mean = Infinity;
    expect(checkedComparison(wrong)).toBeUndefined();
  });
});
