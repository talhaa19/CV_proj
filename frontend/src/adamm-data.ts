import type { RecordData } from "./api";

export function numericRow(row: RecordData): RecordData {
  return Object.fromEntries(
    Object.entries(row).map(([key, value]) => {
      if (typeof value !== "string") return [key, value];
      if (/^[+-]?(?:nan)$/i.test(value)) return [key, null];
      if (/^[+]?inf(?:inity)?$/i.test(value)) return [key, Infinity];
      if (/^-inf(?:inity)?$/i.test(value)) return [key, -Infinity];
      return [
        key,
        /^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(value)
          ? Number(value)
          : value,
      ];
    }),
  );
}

export function mainHistory(input: unknown) {
  const rows = Array.isArray(input)
    ? input.map((row) => numericRow(row as RecordData))
    : [];
  // These recorded CSV histories append a discarded one-epoch probe before a
  // fresh run restarts at zero. Keep the final contiguous epoch sequence only.
  const zero = rows.map((row) => row.epoch).lastIndexOf(0);
  const restarted =
    zero > 0 && rows.slice(zero).every((row, i) => row.epoch === i);
  return {
    rows: restarted ? rows.slice(zero) : rows,
    excluded: restarted ? zero : 0,
  };
}

export function checkedComparison(artifact: RecordData) {
  const comparison = artifact.teacher_vs_student_comparison as
    RecordData | undefined;
  const cohort = artifact.validation_cohort as RecordData | undefined;
  const ids = comparison?.val_patient_ids as string[] | undefined;
  const expected = cohort?.val_patient_ids as string[] | undefined;
  if (
    !ids?.length ||
    new Set(ids).size !== ids.length ||
    !expected ||
    ids.length !== expected.length ||
    ids.some((id) => !expected.includes(id)) ||
    comparison?.n_val_patients !== ids.length ||
    cohort?.n_val_patients !== ids.length
  )
    return;
  const teacher = (
    artifact.teacher_by_condition as Record<string, RecordData> | undefined
  )?.complete;
  const student = (
    artifact.student_by_condition as Record<string, RecordData> | undefined
  )?.complete;
  const regions = comparison?.per_region as
    Record<string, RecordData> | undefined;
  if (!teacher || !student || !regions) return;
  for (const region of ["NET", "ED", "ET"]) {
    for (const [model, aggregate] of [
      ["teacher", teacher],
      ["student", student],
    ] as const) {
      const reported = regions[region]?.[`${model}_dice_mean`];
      const value = aggregate[`${region}_dice_mean`];
      if (
        typeof reported !== "number" ||
        typeof value !== "number" ||
        !Number.isFinite(reported) || !Number.isFinite(value) ||
        Math.abs(value - reported) > 1e-10
      )
        return;
    }
  }
  return { comparison, ids, teacher, student, regions };
}
