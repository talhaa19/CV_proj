import { test, expect } from "@playwright/test";
import fs from "node:fs";
const mri =
  "D:/Projects/TZ_CV_Proj/data/raw/msd_task01/Task01_BrainTumour/imagesTr/BRATS_004.nii.gz";
test("real historical source reattachment, visible anatomy, frame and region controls", async ({
  page,
  request,
}) => {
  test.skip(
    !fs.existsSync(mri),
    "Legacy MSD Task01 BRATS_004 source is not on this machine",
  );
  const dashboard = await (await request.get("/api/v1/dashboard")).json();
  const id = dashboard.recent_activity.find(
    (j: { status: string }) => j.status === "completed",
  ).job_id;
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto(`/workspace/viewer/${id}`);
  await page.getByLabel("Attach original NIfTI source").setInputFiles(mri);
  await expect(page.locator(".anatomy-viewport")).toBeVisible({
    timeout: 60000,
  });
  const ownership = page.getByRole("checkbox", { name: /I verified/ });
  if (await ownership.count()) {
    await ownership.click();
    await expect(ownership).toHaveCount(0);
  }
  await expect(
    page.getByText("Geometry verified:", { exact: false }),
  ).toBeVisible({ timeout: 60000 });
  const canvas = page.getByLabel(
    "Local original MRI with geometry-checked segmentation",
  );
  const bounds = await canvas.boundingBox();
  expect(bounds?.height).toBeGreaterThan(300);
  expect(bounds?.width).toBeGreaterThan(350);
  await expect(page.locator(".region-measure").first()).toContainText(
    /\d+\.\d+/,
    { timeout: 60000 },
  );
  await expect(page.locator(".mesh-host .canvas-message")).toHaveCount(0);
  await page.getByLabel("Source MRI modality").selectOption("T1gd");
  await page.getByRole("button", { name: "TC", exact: true }).click();
  await page.getByLabel("Overlay opacity", { exact: true }).fill(".65");
  await expect(page.locator(".anatomy-caption")).toContainText("T1gd / TC");
  await page.getByRole("button", { name: "Focus Tumor", exact: true }).click();
  await page.getByLabel("MRI window", { exact: true }).fill("120");
  await page.getByLabel("MRI zoom", { exact: true }).fill("1.2");
  await expect(canvas).toBeVisible();
  await expect(page.locator(".mesh-host .canvas-message")).toHaveCount(0);
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({
    path: "artifacts/source-mri-verified.png",
    fullPage: true,
  });
  const downloadEvent = page.waitForEvent("download");
  await page.getByRole("button", { name: "NIfTI", exact: true }).click();
  const download = await downloadEvent;
  expect(download.suggestedFilename()).toContain("segmentation.nii.gz");
  expect(await download.failure()).toBeNull();
});
