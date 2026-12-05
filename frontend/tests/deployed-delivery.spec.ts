import { test, expect } from "@playwright/test";
import { readFileSync, mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";

const captures = "artifacts/deployed-delivery";
mkdirSync(captures, { recursive: true });
const existing = "09a55765-1cbc-433f-916f-0b89545d5cb8";

test("final loaded landing and current-study screenshots", async ({ page }) => {
  for (const [width,height] of [[1440,900],[390,844]]) {
    await page.setViewportSize({ width, height });
    await page.goto("/");
    const preview = page.locator(".workstation-preview-image");
    await preview.scrollIntoViewIfNeeded();
    await expect.poll(() => preview.evaluate(img => (img as HTMLImageElement).naturalWidth)).toBeGreaterThan(0);
    await expect(page.getByAltText("Aligned AdaMM prediction overlay")).toBeVisible();
    await page.screenshot({ path: `${captures}/landing-${width}.png`, fullPage: true });
    await page.goto("/workspace/studies");
    await expect(page.locator(".study-method.adamm").first()).toBeVisible();
    await page.screenshot({ path: `${captures}/studies-${width}.png`, fullPage: true });
  }
});

test("delivered pages remain responsive with genuine predictions and evaluated readiness", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  for (const [width, height] of [
    [1920, 1080],
    [1440, 900],
    [1280, 720],
    [390, 844],
  ]) {
    await page.setViewportSize({ width, height });
    for (const [name, url] of [
      ["landing", "/"],
      ["new-analysis", "/workspace/new"],
      ["studies", "/workspace/studies"],
      ["research", "/workspace/research"],
    ]) {
      await page.goto(url);
      await expect(page.locator("h1")).toBeVisible();
      if (name === "landing") {
        await expect(
          page.getByText("AdaMM workstation capture", { exact: true }),
        ).toBeVisible();
        await expect(
          page.getByAltText("Aligned AdaMM prediction overlay"),
        ).toBeVisible();
      }
      if (name === "research")
        await expect(page.locator(".condition-table tbody tr")).toHaveCount(15);
      await expect
        .poll(() =>
          page.evaluate(
            () => document.documentElement.scrollWidth <= innerWidth + 1,
          ),
        )
        .toBe(true);
      await page.screenshot({
        path: `${captures}/${name}-${width}.png`,
        fullPage: true,
      });
    }
  }
  expect(errors).toEqual([]);
});

test("registered comprehensive evidence and verified source workstation", async ({
  page,
  request,
}) => {
  test.setTimeout(180000);
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  const list = await (await request.get("/api/v1/research/experiments")).json();
  const experiment = list.experiments.find((e: { results_json_path: string }) =>
    e.results_json_path.endsWith("final_experiment_artifact.json"),
  );
  const artifact = (
    await (
      await request.get(`/api/v1/research/experiments/${experiment.id}/results`)
    ).json()
  ).results;
  expect(artifact.validation_cohort.n_val_patients).toBe(8);
  expect(Object.keys(artifact.student_by_condition)).toHaveLength(15);
  expect(artifact.per_patient_evaluation_rows).toHaveLength(120);
  expect(artifact.teacher_vs_student_comparison.val_patient_ids).toEqual(
    artifact.validation_cohort.val_patient_ids,
  );
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/workspace/research");
  await expect(page.locator(".condition-table tbody tr")).toHaveCount(15);
  await expect(page.locator(".scientific-limitations")).toContainText(
    "failed NET segmentation",
  );
  await expect(page.locator(".deployed-training")).toContainText(
    "Teacher: 11 epochs; corrected student: 16 epochs.",
  );
  await expect(
    page.getByRole("img", {
      name: "Teacher versus student Dice on the verified eight-patient complete-modality cohort",
    }),
  ).toBeVisible();
  await page.screenshot({
    path: `${captures}/research-1440.png`,
    fullPage: true,
  });
  await page.goto(`/workspace/viewer/${existing}`);
  await expect(
    page.getByText("Geometry verified:", { exact: false }),
  ).toBeVisible({ timeout: 60000 });
  await expect(
    page.getByText("Source SHA-256 identity verified.", { exact: false }),
  ).toBeVisible();
  await expect(page.getByLabel("Show ED mesh")).toBeEnabled({ timeout: 60000 });
  await expect(page.locator(".mesh-control-footer")).toContainText("vertices");
  await expect(
    page.getByRole("button", { name: "Focus Tumor", exact: true }),
  ).toBeEnabled({ timeout: 60000 });
  await page.screenshot({
    path: `${captures}/workstation-1440.png`,
    fullPage: true,
  });
  for (const [width, height] of [
    [1920, 1080],
    [1280, 720],
    [390, 844],
  ]) {
    await page.setViewportSize({ width, height });
    await expect
      .poll(() =>
        page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth + 1,
        ),
      )
      .toBe(true);
    await page.screenshot({
      path: `${captures}/workstation-${width}.png`,
      fullPage: true,
    });
  }
  expect(errors).toEqual([]);
});

test("real complete and missing-T1Gd browser inference, measurements and exports", async ({
  page,
  request,
}) => {
  test.setTimeout(300000);
  const cases = JSON.parse(
    readFileSync(
      "../data/manifests/pretreat_metstobrain_masks_manifest.json",
      "utf8",
    ),
  );
  const evidence: unknown[] = [];
  for (const [patientId, missing] of [
    ["BraTS-MET-00090-000", ""],
    ["BraTS-MET-00100-000", "T1Gd"],
  ]) {
    const patient = cases.find(
      (p: { patient_id: string }) => p.patient_id === patientId,
    );
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/workspace/new");
    await page
      .getByLabel("Study name")
      .fill(
        `Final delivery ${missing ? "missing-T1Gd" : "complete"} - ${patientId}`,
      );
    for (const modality of ["T1", "T1Gd", "T2", "FLAIR"].filter(
      (m) => m !== missing,
    )) {
      await page
        .getByLabel(`Upload ${modality}`, { exact: true })
        .setInputFiles(path.resolve("..", patient.modality_paths[modality]));
    }
    await expect(
      page.getByRole("button", { name: "Run AdaMM analysis" }),
    ).toBeEnabled();
    await page.getByRole("button", { name: "Run AdaMM analysis" }).click();
    await expect(page).toHaveURL(/\/workspace\/viewer\//);
    const job = page.url().split("/").pop()!;
    await expect(
      page.getByRole("heading", { name: "Region measurements" }),
    ).toBeVisible({ timeout: 180000 });
    await expect(
      page.getByText("Geometry verified:", { exact: false }),
    ).toBeVisible({ timeout: 60000 });
    const result = await (
      await request.get(`/api/v1/jobs/${job}/result`)
    ).json();
    expect(result.model_variant).toBe("adamm");
    expect(result.missing_modalities).toEqual(missing ? [missing] : []);
    expect(Object.keys(result.voxel_counts).sort()).toEqual([
      "ED",
      "ET",
      "NET",
    ]);
    const measurement = await (
      await request.get(`/api/v1/jobs/${job}/measurements?variant=adamm`)
    ).json();
    for (const region of ["NET", "ED", "ET"])
      expect(measurement[region].total_volume_mm3).toBeGreaterThanOrEqual(0);
    const download = page.waitForEvent("download");
    await page.getByRole("button", { name: "JSON", exact: true }).click();
    const jsonPath = await (await download).path();
    const exported = JSON.parse(readFileSync(jsonPath!, "utf8"));
    expect(exported.job.model_variant).toBe("adamm");
    expect(exported.measurements.variant).toBe("adamm");
    expect(exported.job.voxel_counts).toEqual(result.voxel_counts);
    const nifti = page.waitForEvent("download");
    await page.getByRole("button", { name: "NIfTI", exact: true }).click();
    expect(readFileSync((await (await nifti).path())!).subarray(0, 2)).toEqual(
      Buffer.from([31, 139]),
    );
    const glb = page.waitForEvent("download");
    await page.getByRole("button", { name: "GLB", exact: true }).click();
    expect(
      readFileSync((await (await glb).path())!)
        .subarray(0, 4)
        .toString(),
    ).toBe("glTF");
    for (const region of ["NET", "ET"].filter(
      (r) => result.voxel_counts[r] === 0,
    )) {
      const empty = await request.get(
        `/api/v1/jobs/${job}/mesh/${region}?variant=adamm&format=glb`,
      );
      expect(empty.status()).toBe(404);
      expect(await empty.text()).toContain("nothing to mesh");
    }
    await page.screenshot({
      path: `${captures}/${missing ? "missing-T1Gd" : "complete"}-result.png`,
      fullPage: true,
    });
    evidence.push({
      patient: patientId,
      job,
      result,
      measurements: Object.fromEntries(["NET", "ED", "ET"].map(region => [region, { total_volume_mm3: measurement[region].total_volume_mm3, lesion_count: measurement[region].lesion_count }])),
      json_variant: exported.measurements.variant,
      exports: ["JSON", "NIfTI", "GLB"],
    });
    writeFileSync(
      `${captures}/browser-inference-verification.json`,
      JSON.stringify(evidence, null, 2),
    );
  }
});
