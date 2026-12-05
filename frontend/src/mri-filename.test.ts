import { describe, it, expect } from "vitest";
import { checkMriFilename } from "./mri-filename";
describe("recognizable MRI sequence names", () => {
  it.each([
    ["t1n", "T1"],
    ["t1c", "T1Gd"],
    ["t2w", "T2"],
    ["t2f", "FLAIR"],
  ])("accepts %s only in the %s slot", (token, modality) => {
    expect(
      checkMriFilename(
        `BraTS-MET-00090-000-${token.toUpperCase()}.nii.gz`,
        modality,
      ),
    ).toBeUndefined();
    expect(
      checkMriFilename(`patient_${token}.nii`, modality === "T1" ? "T2" : "T1"),
    ).toContain("Filename identifies");
  });
  it("keeps generic filenames usable and avoids substring matches", () => {
    expect(checkMriFilename("patient_t1normal.nii.gz", "T2")).toBeUndefined();
    expect(checkMriFilename("anonymous-scan.nii.gz", "FLAIR")).toBeUndefined();
    expect(checkMriFilename("patient_t1n_t2f.nii.gz", "T1")).toContain(
      "conflicting",
    );
  });
});
