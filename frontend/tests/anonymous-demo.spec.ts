import { test, expect } from "@playwright/test";
import { readFileSync, mkdirSync } from "node:fs";
import path from "node:path";
// Anonymous transport fixture with genuine authorized research bytes.
// Upload/job-submission responses are isolated contracts, not new inference.
const root = process.env.ONCOSCOPE_ASSET_ROOT || path.resolve("..");
const sample = JSON.parse(
  readFileSync(
    path.join(
      root,
      "artifacts/adamm_cpu/visualization_assets/sample_export.json",
    ),
    "utf8",
  ),
);
const proof = JSON.parse(
  readFileSync(
    path.join(root, "frontend/public/visual-kit/adamm/provenance.json"),
    "utf8",
  ),
);
const manifest = JSON.parse(
  readFileSync(
    path.join(root, "data/manifests/pretreat_metstobrain_masks_manifest.json"),
    "utf8",
  ),
);
const patient = manifest.find(
  (p: { patient_id: string }) => p.patient_id === proof.case_id,
);
const folder = "artifacts/anonymous-demo";
mkdirSync(folder, { recursive: true });

test("anonymous upload/submission contract and genuine research visualization/downloads", async ({
  page,
}) => {
  test.setTimeout(180000);
  const seen = new Set<string>();
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.route("**/api/v1/**", async (route) => {
    const req = route.request();
    const url = new URL(req.url());
    const endpoint = url.pathname.replace(/^\/api\/v1/, "");
    const headers = {
      "access-control-allow-origin": new URL(
        test.info().project.use.baseURL as string,
      ).origin,
    };
    const json = (body: unknown, status = 200) =>
      route.fulfill({ json: body, status, headers });
    if (req.method() === "OPTIONS")
      return route.fulfill({
        status: 204,
        headers: {
          ...headers,
          "access-control-allow-methods": "GET,POST,DELETE,OPTIONS",
          "access-control-allow-headers": "content-type",
        },
      });
    expect(req.headers()["x-api-key"]).toBeUndefined();
    expect(req.headers()["authorization"]).toBeUndefined();
    seen.add(`${req.method()} ${endpoint}`);
    if (endpoint === "/system/capabilities")
      return json({
        adamm_inference: "available",
        adamm_inference_state: "evaluated",
        brain_mri_baseline_inference: "unavailable",
        brain_mri_improved_inference: "unavailable",
        whole_body_pet_ct_inference: "unavailable",
      });
    if (endpoint === "/system/model-registry")
      return json({
        primary_methodology: { status: "Isolated transport test" },
      });
    if (endpoint === "/dashboard")
      return json({
        total_studies: 1,
        completed_analyses: 1,
        pending_analyses: 0,
        failed_analyses: 0,
        available_models: 1,
        research_experiment_count: 0,
        total_lesions_detected: 139,
        recent_activity: [{ job_id: sample.job.job_id, status: "completed" }],
      });
    const study = {
      id: proof.study_id,
      name: "Isolated transport test · genuine saved AdaMM output",
      status: "validated",
      pipeline: "adamm",
      created_at: "2026-12-05T00:00:00",
      jobs: [{ id: sample.job.job_id, status: "completed", mode: "adamm" }],
      files: ["T1", "T1Gd", "T2", "FLAIR"].map((m) => ({
        id: m,
        modality: m,
        sha256: proof.source_sha256[m],
      })),
    };
    if (endpoint === "/studies")
      return req.method() === "POST"
        ? json(study)
        : json({ total: 1, items: [study] });
    if (endpoint.endsWith("/upload")) {
      expect(req.headers()["content-type"]).toContain("multipart/form-data;");
      expect(req.postDataBuffer()!.toString()).toContain("filename=");
      return json({ status: "uploaded" });
    }
    if (endpoint.endsWith("/validate"))
      return json({
        status: "validated",
        missing_modalities: ["T1Gd", "T2", "FLAIR"],
      });
    if (endpoint.endsWith("/jobs"))
      return json({ job_id: sample.job.job_id, status: "queued" });
    if (endpoint === `/studies/${proof.study_id}`) return json(study);
    if (endpoint.includes("/files/")) {
      const modality = endpoint.split("/").at(-2)!;
      return route.fulfill({
        body: readFileSync(path.join(root, patient.modality_paths[modality])),
        contentType: "application/gzip",
        headers,
      });
    }
    if (endpoint === `/jobs/${sample.job.job_id}`)
      return json({
        id: sample.job.job_id,
        status: "completed",
        mode: "adamm",
        progress: 1,
      });
    if (endpoint.endsWith("/result")) return json(sample.job);
    if (endpoint.endsWith("/measurements")) return json(sample.measurements);
    if (endpoint.endsWith("/export/json")) return json(sample);
    if (endpoint.endsWith("/export/nifti"))
      return route.fulfill({
        body: readFileSync(
          path.join(root, "data/app_storage", sample.job.mask_path),
        ),
        contentType: "application/gzip",
        headers,
      });
    if (endpoint.includes("/mesh/"))
      return endpoint.endsWith("/ED")
        ? route.fulfill({
            body: readFileSync(
              path.join(
                root,
                "artifacts/adamm_cpu/visualization_assets/ED_mesh.glb",
              ),
            ),
            contentType: "model/gltf-binary",
            headers,
          })
        : json({ detail: "nothing to mesh" }, 404);
    return json({ detail: "unhandled isolated route" }, 404);
  });
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/");
  await expect(page.locator("h1")).toContainText("See beyond");
  await expect(page.locator('input[type="password"]')).toHaveCount(0);
  await page.goto("/workspace/new");
  await page
    .getByLabel("Study name", { exact: true })
    .fill("Authorized de-identified research transport test");
  await page
    .getByLabel("Upload T1", { exact: true })
    .setInputFiles(path.join(root, patient.modality_paths.T1));
  await expect(
    page.getByRole("button", { name: "Run AdaMM analysis", exact: true }),
  ).toBeEnabled({ timeout: 60000 });
  await page
    .getByRole("button", { name: "Run AdaMM analysis", exact: true })
    .click();
  await expect(page).toHaveURL(`/workspace/viewer/${sample.job.job_id}`);
  await page.goto(`/workspace/viewer/${sample.job.job_id}`);
  await expect(
    page.getByText("Geometry verified:", { exact: false }),
  ).toBeVisible({ timeout: 60000 });
  await expect(page.locator(".mesh-state")).toContainText("ED mesh loaded", {
    timeout: 60000,
  });
  await expect(
    page.getByText("Source SHA-256 identity verified.", { exact: false }),
  ).toBeVisible();
  for (const name of ["NIfTI", "JSON", "GLB"]) {
    const downloaded = page.waitForEvent("download");
    await page.getByRole("button", { name, exact: true }).click();
    const bytes = readFileSync((await (await downloaded).path())!);
    if (name === "GLB") expect(bytes.subarray(0, 4).toString()).toBe("glTF");
    if (name === "NIfTI") expect([...bytes.subarray(0, 2)]).toEqual([31, 139]);
    if (name === "JSON")
      expect(JSON.parse(bytes.toString()).job.voxel_counts).toEqual(
        sample.job.voxel_counts,
      );
  }
  expect([...seen].some((s) => s.includes("/files/FLAIR/source"))).toBe(true);
  expect([...seen].some((s) => s.includes("/mesh/ED"))).toBe(true);
  expect(
    await page.evaluate(() => [localStorage.length, sessionStorage.length]),
  ).toEqual([0, 0]);
  await page.screenshot({
    path: `${folder}/anonymous-genuine-assets.png`,
    fullPage: true,
  });
  expect(
    [...seen].some((s) => s.startsWith("POST ") && s.endsWith("/upload")),
  ).toBe(true);
  expect(
    [...seen].some((s) => s.startsWith("POST ") && s.endsWith("/jobs")),
  ).toBe(true);
  await page.reload();
  await expect(
    page.getByRole("heading", { name: "Region measurements" }),
  ).toBeVisible();
  await expect(page.locator('input[type="password"]')).toHaveCount(0);
  expect(errors).toEqual([]);
});

test("backend 401 responses never reinstate an access screen", async ({
  page,
}) => {
  await page.route("**/api/v1/**", (route) =>
    route.fulfill({
      status: 401,
      json: { detail: "Demo API is not configured for anonymous access" },
    }),
  );
  for (const url of [
    "/",
    "/workspace",
    "/workspace/new",
    "/workspace/studies",
  ]) {
    await page.goto(url);
    await expect(page.locator("h1")).toBeVisible();
    await expect(page.locator('input[type="password"]')).toHaveCount(0);
    await expect(
      page.getByRole("heading", { name: "Research demo access" }),
    ).toHaveCount(0);
  }
  await expect(page.getByRole("alert").first()).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Retry", exact: true }).first(),
  ).toBeVisible();
});
