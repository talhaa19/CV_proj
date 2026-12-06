import { describe, expect, it } from "vitest";
import { fieldLabel } from "./field-label";

describe("fieldLabel", () => {
  it("writes acronyms exactly and the rest in sentence case", () => {
    expect(fieldLabel("cuda_available")).toBe("CUDA available");
    expect(fieldLabel("adamm_inference_state")).toBe("AdaMM inference state");
    expect(fieldLabel("brain_mri_baseline_inference")).toBe(
      "Brain MRI baseline inference",
    );
    expect(fieldLabel("whole_body_pet_ct_inference")).toBe(
      "Whole body PET/CT inference",
    );
    expect(fieldLabel("student_checkpoint_sha256")).toBe(
      "Student checkpoint SHA-256",
    );
  });

  it("keeps words that already carry capitals", () => {
    expect(fieldLabel("NET_dice")).toBe("NET dice");
    expect(fieldLabel("missing_T1Gd")).toBe("Missing T1Gd");
  });

  it("never prints Object.prototype members", () => {
    expect(fieldLabel("constructor")).toBe("Constructor");
    expect(fieldLabel("model_toString")).toBe("Model toString");
  });

  it("returns empty input unchanged", () => {
    expect(fieldLabel("")).toBe("");
    expect(fieldLabel("_")).toBe("_");
  });
});
