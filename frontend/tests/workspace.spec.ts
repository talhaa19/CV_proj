import { test, expect } from "@playwright/test";
import fs from "node:fs";
const artifacts = "artifacts";
const mri =
  "D:/Projects/TZ_CV_Proj/data/raw/msd_task01/Task01_BrainTumour/imagesTr/BRATS_004.nii.gz";
test("real MRI upload, inference, workstation, exports and reopening", async ({
  page,
  request,
}) => {
  test.skip(
    !fs.existsSync(mri),
    "Legacy MSD Task01 BRATS_004 source is not on this machine",
  );
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("/");
  await expect(page.getByRole("heading", { name: /See beyond/ })).toBeVisible();
  await page.getByRole("link", { name: "Launch Workspace" }).first().click();
  await expect(
    page.getByRole("heading", { name: "A clearer perspective." }),
  ).toBeVisible();
  await page
    .getByRole("link", { name: "New Analysis", exact: true })
    .first()
    .click();
  await page
    .getByPlaceholder("e.g. Research study 01")
    .fill("Frontend verification · BRATS_004");
  await page.getByLabel("Combined 4D MRI").setInputFiles(mri);
  await page.getByRole("button", { name: "Run analysis", exact: true }).click();
  await expect(page).toHaveURL(/workspace\/viewer\//, { timeout: 60000 });
  const id = page.url().split("/").pop()!;
  fs.writeFileSync(
    `${artifacts}/live-job.json`,
    JSON.stringify(
      { id, url: page.url(), started: new Date().toISOString() },
      null,
      2,
    ),
  );
  await expect(page.locator(".workstation h1")).toBeVisible({
    timeout: 180000,
  });
  await expect(
    page.getByLabel("Local original MRI with geometry-checked segmentation"),
  ).toBeVisible();
  await expect(
    page.getByText("Geometry verified:", { exact: false }),
  ).toBeVisible({ timeout: 60000 });
  await expect(page.locator(".mesh-host canvas")).toBeVisible();
  await expect(page.locator(".mesh-host .error")).toHaveCount(0);
  await expect(page.locator(".mesh-host .canvas-message")).toHaveCount(0);
  await expect(page.locator(".region-measure").first()).toContainText(
    /\d+\.\d+/,
    { timeout: 60000 },
  );
  await page.screenshot({
    path: `${artifacts}/live-workstation.png`,
    fullPage: true,
  });
  for (const format of ["nifti", "json"]) {
    const res = await request.get(`/api/v1/jobs/${id}/export/${format}`);
    expect(res.ok()).toBeTruthy();
    const b = await res.body();
    expect(b.length).toBeGreaterThan(100);
    if (format === "nifti") {
      expect(b[0]).toBe(0x1f);
      expect(b[1]).toBe(0x8b);
    }
  }
  const mesh = await request.get(`/api/v1/jobs/${id}/mesh/WT?format=glb`);
  expect(mesh.ok()).toBeTruthy();
  expect((await mesh.body()).subarray(0, 4).toString()).toBe("glTF");
  const measurements = await request.get(`/api/v1/jobs/${id}/measurements`);
  expect((await measurements.json()).WT.total_volume_mm3).toBeGreaterThan(0);
  const json = await (
    await request.get(`/api/v1/jobs/${id}/export/json`)
  ).json();
  fs.writeFileSync(
    `${artifacts}/live-integration.json`,
    JSON.stringify(
      {
        id,
        measurements: await measurements.json(),
        result: json.job,
        verified_exports: ["nifti", "json", "glb"],
        browser_errors: errors,
      },
      null,
      2,
    ),
  );
  await page.reload();
  await expect(page.getByAltText(/axial WT segmentation/)).toBeVisible();
  await expect(
    page.getByText(/Historical source retrieval is unavailable/),
  ).toBeVisible();
  expect(errors).toEqual([]);
});
test("principal pages, screen sizes and overflow", async ({
  page,
  request,
}) => {
  const dashboard = await (await request.get("/api/v1/dashboard")).json();
  const id = dashboard.recent_activity.find(
    (j: { status: string }) => j.status === "completed",
  ).job_id;
  const routes = [
    ["landing", "/"],
    ["dashboard", "/workspace"],
    ["new-analysis", "/workspace/new"],
    ["study-library", "/workspace/studies"],
    ["imaging-workstation", `/workspace/viewer/${id}`],
    ["comparison", `/workspace/compare/${id}`],
    ["research", "/workspace/research"],
    ["experiments", "/workspace/experiments"],
    ["system", "/workspace/system"],
  ];
  for (const [width, height] of [
    [1920, 1080],
    [1440, 900],
    [1280, 720],
    [390, 844],
  ]) {
    await page.setViewportSize({ width, height });
    for (const [name, path] of routes) {
      await page.goto(path);
      await expect(page.locator("h1").first()).toBeVisible();
      await page.waitForTimeout(900);
      if (name === "imaging-workstation") {
        await expect(page.locator(".region-measure").first()).toContainText(
          /\d+\.\d+/,
          { timeout: 60000 },
        );
        await expect(page.locator(".mesh-host .canvas-message")).toHaveCount(0);
      }
      expect(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= window.innerWidth,
        ),
        `${name} overflow at ${width}`,
      ).toBe(true);
      await page.screenshot({
        path: `${artifacts}/${name}-${width}.png`,
        fullPage: true,
      });
    }
  }
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto(`/workspace/viewer/${id}`);
  await page.getByRole("button", { name: "Expand 3D", exact: true }).click();
  await expect(page.locator(".mesh-host .canvas-message")).toHaveCount(0);
  await expect(page.locator(".region-measure").first()).toContainText(
    /\d+\.\d+/,
    { timeout: 60000 },
  );
  await page.screenshot({
    path: `${artifacts}/3d-viewer-1440.png`,
    fullPage: true,
  });
});
test("invalid job, unavailable modes, file rejection and disconnected backend", async ({
  page,
}) => {
  await page.goto("/workspace/viewer/invalid-id");
  await expect(page.getByRole("alert").last()).toContainText("not found");
  await page.goto("/workspace/new");
  await expect(page.getByRole("radio").nth(1)).toBeDisabled();
  await expect(page.getByRole("radio").nth(2)).toBeDisabled();
  await expect(
    page.getByText("Whole-body PET/CT", { exact: true }),
  ).toBeVisible();
  await page.getByLabel("Combined 4D MRI").setInputFiles({
    name: "wrong.txt",
    mimeType: "text/plain",
    buffer: Buffer.from("invalid"),
  });
  await expect(page.getByRole("alert")).toContainText("Select a NIfTI");
  await page.route("**/api/v1/**", (route) => route.abort("connectionrefused"));
  await page.goto("/workspace");
  await expect(page.getByText("Backend offline")).toBeVisible();
  await expect(page.getByRole("alert").first()).toBeVisible();
});
