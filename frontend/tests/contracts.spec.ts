import { test, expect } from "@playwright/test";
test("actual backend rejects incomplete input and invalid upload", async ({
  request,
}) => {
  const created = await request.post("/api/v1/studies", {
    data: { name: "Frontend contract rejection test" },
  });
  expect(created.ok()).toBeTruthy();
  const { id } = await created.json();
  try {
    const invalid = await request.post(
      `/api/v1/studies/${id}/upload?modality=4D`,
      {
        multipart: {
          file: {
            name: "invalid.txt",
            mimeType: "text/plain",
            buffer: Buffer.from("intentionally invalid input"),
          },
        },
      },
    );
    expect(invalid.status()).toBe(400);
    const validated = await request.post(`/api/v1/studies/${id}/validate`);
    const body = await validated.json();
    expect(body.status).toBe("invalid");
    expect(body.missing_modalities).toHaveLength(4);
    const job = await request.post(`/api/v1/studies/${id}/jobs`, {
      data: { mode: "baseline" },
    });
    expect(job.status()).toBe(400);
  } finally {
    expect((await request.delete(`/api/v1/studies/${id}`)).ok()).toBeTruthy();
  }
});
test("isolated unsupported geometry and empty-region responses remain explicit", async ({
  page,
}) => {
  await page.route("**/api/v1/jobs/geometry-fixture", (r) =>
    r.fulfill({
      json: {
        id: "geometry-fixture",
        status: "completed",
        mode: "baseline",
        progress: 1,
        error_detail: null,
      },
    }),
  );
  await page.route("**/api/v1/jobs/geometry-fixture/result", (r) =>
    r.fulfill({
      json: {
        job_id: "geometry-fixture",
        latency_seconds: 1,
        device: "cpu",
        missing_modalities: [],
        voxel_counts: { WT: 0, TC: 0, ET: 0 },
        comparison: null,
      },
    }),
  );
  await page.route("**/api/v1/jobs/geometry-fixture/export/nifti", (r) =>
    r.fulfill({
      status: 422,
      json: {
        detail:
          "Oblique geometry fixture: native export unavailable in this isolated test",
      },
    }),
  );
  await page.route("**/api/v1/jobs/geometry-fixture/slices/**", (r) =>
    r.fulfill({
      status: 422,
      json: { detail: "Oblique affine: resampling is not implemented" },
    }),
  );
  await page.route("**/api/v1/jobs/geometry-fixture/measurements?*", (r) =>
    r.fulfill({
      status: 422,
      json: { detail: "Oblique affine: physical measurements unavailable" },
    }),
  );
  await page.route("**/api/v1/jobs/geometry-fixture/mesh/**", (r) =>
    r.fulfill({
      status: 404,
      json: { detail: "Region has no segmented voxels: nothing to mesh" },
    }),
  );
  await page.goto("/workspace/viewer/geometry-fixture");
  await expect(
    page.getByText("Oblique affine: physical measurements unavailable"),
  ).toBeVisible();
  await expect(
    page.getByText("Region has no segmented voxels: nothing to mesh"),
  ).toBeVisible();
});
test("isolated absent baseline checkpoint prevents inference", async ({
  page,
}) => {
  await page.route("**/api/v1/system/capabilities", (r) =>
    r.fulfill({
      json: {
        brain_mri_baseline_inference: "unavailable: checkpoint not present",
        brain_mri_improved_inference: "unavailable: checkpoint not present",
        whole_body_pet_ct_inference: "unavailable: no checkpoint",
      },
    }),
  );
  await page.goto("/workspace/new");
  await expect(page.getByRole("radio").first()).toBeDisabled();
  await expect(
    page.getByRole("button", { name: "Run analysis", exact: true }),
  ).toBeDisabled();
  await expect(page.getByText("Model unavailable")).toBeVisible();
});
