import { test, expect, chromium } from "@playwright/test";
import fs from "node:fs";
const job = "e4d271fb-de3e-417a-8c3c-f95a22d7539c";
const adammJob = "09a55765-1cbc-433f-916f-0b89545d5cb8";
const mri =
  "D:/Projects/TZ_CV_Proj/data/raw/msd_task01/Task01_BrainTumour/imagesTr/BRATS_004.nii.gz";
// Tests that attach the legacy MSD source skip on machines without it.
const msdMissing = !fs.existsSync(mri);
const msdReason = "Legacy MSD Task01 BRATS_004 source is not on this machine";
test("actual NIfTI previews, incompatible channel rejection, example reopening and source detachment", async ({
  page,
}) => {
  test.skip(msdMissing, msdReason);
  await page.goto("/workspace/new");
  await page
    .getByPlaceholder("e.g. Research study 01")
    .fill("Header validation only");
  await page.getByLabel("Combined 4D MRI").setInputFiles(mri);
  await expect(page.getByAltText("4D actual local MRI preview")).toBeVisible({
    timeout: 60000,
  });
  await expect(
    page.getByRole("button", { name: "Run analysis", exact: true }),
  ).toBeEnabled();
  await page
    .getByRole("button", { name: "Separate sequences", exact: true })
    .click();
  await expect(page.locator(".upload-scan-preview")).toHaveCount(0);
  await page.getByLabel("FLAIR · Fluid-attenuated").setInputFiles(mri);
  await expect(page.getByRole("alert")).toContainText("single 3D volume");
  await expect(
    page.getByRole("button", { name: "Run analysis", exact: true }),
  ).toBeDisabled();
  await page.getByRole("link", { name: "Load Example Study" }).click();
  await expect(page).toHaveURL(new RegExp(job));
  await page.getByLabel("Attach original NIfTI source").setInputFiles(mri);
  await expect(
    page.getByText("Geometry verified:", { exact: false }),
  ).toBeVisible({ timeout: 60000 });
  await page
    .getByRole("button", { name: "Detach source", exact: true })
    .click();
  await expect(
    page.getByLabel("Local original MRI with geometry-checked segmentation"),
  ).toHaveCount(0);
  await expect(page.getByAltText(/axial WT segmentation/)).toBeVisible();
});
// The landing brain has its own checks in brain-hero.spec.ts.
test("landing modality story and aligned prediction reveal", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("/");
  expect(await page.getByText(/PNG SPACE RESERVED/).count()).toBe(0);
  await page.getByRole("button", { name: /T1Gd/ }).click();
  const slice = page.getByAltText(
    /^BraTS-MET-00090-000 T1Gd, native axial slice \d+$/,
  );
  await expect(slice).toHaveAttribute(
    "src",
    "/visual-kit/pretreat/modality-T1Gd.png",
  );
  await expect
    .poll(() => slice.evaluate((img: HTMLImageElement) => img.naturalWidth))
    .toBeGreaterThan(0);
  await page
    .getByRole("slider", { name: "Reveal AdaMM prediction" })
    .fill("75");
  await expect(page.locator(".reveal-overlay")).toHaveCSS(
    "clip-path",
    "inset(0px 25% 0px 0px)",
  );
  await expect(
    page.getByAltText("Aligned AdaMM prediction overlay"),
  ).toHaveAttribute("src", "/visual-kit/adamm/prediction-overlay.png");
  await expect(
    page.getByText(/AdaMM prediction · checkpoint 2af90debcf4c/),
  ).toBeVisible();
  expect(errors).toEqual([]);
});
test("unavailable WebGL: the landing keeps its static render and the workstation decodes MRI on the CPU", async ({
  browser,
}) => {
  const context = await browser.newContext();
  await context.addInitScript(() => {
    const original = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = function (
      type: string,
      ...args: unknown[]
    ) {
      if (type.startsWith("webgl")) return null;
      return original.apply(this, [type, ...args] as Parameters<
        typeof original
      >);
    } as typeof original;
  });
  const page = await context.newPage();
  await page.goto("/");
  await expect(page.getByText("Static render · 3D unavailable")).toBeVisible();
  await expect(
    page.getByRole("link", { name: "Launch Workspace" }).first(),
  ).toBeVisible();
  await page.screenshot({
    path: "artifacts/enhancement/webgl-unavailable.png",
  });
  // The AdaMM job's source MRI is retrieved from the backend, so nothing is attached.
  await page.goto(`/workspace/viewer/${adammJob}`);
  await expect(
    page.getByAltText(
      "Genuine local MRI slice, CPU fallback without segmentation overlay",
    ),
  ).toBeVisible({ timeout: 60000 });
  await expect(page.locator(".anatomy-caption")).toContainText("no overlay");
  await expect(
    page.getByRole("button", { name: "NIfTI", exact: true }),
  ).toBeEnabled();
  await page.screenshot({
    path: "artifacts/enhancement/cpu-anatomy-fallback.png",
    fullPage: true,
  });
  await context.close();
});
test("mobile touch navigates genuine MRI and rotates the actual tumor mesh", async ({
  browser,
}) => {
  test.skip(msdMissing, msdReason);
  const context = await browser.newContext({
    viewport: { width: 390, height: 844 },
    isMobile: true,
    hasTouch: true,
  });
  const page = await context.newPage();
  await page.goto(`/workspace/viewer/${job}`);
  await page.getByLabel("Attach original NIfTI source").setInputFiles(mri);
  await expect(
    page.getByText("Geometry verified:", { exact: false }),
  ).toBeVisible({ timeout: 60000 });
  const anatomy = page.getByLabel(
    "Local original MRI with geometry-checked segmentation",
  );
  await anatomy.scrollIntoViewIfNeeded();
  let box = (await anatomy.boundingBox())!;
  await page.touchscreen.tap(
    box.x + box.width * 0.58,
    box.y + box.height * 0.4,
  );
  await page.getByRole("button", { name: "sagittal", exact: true }).tap();
  await expect(anatomy).toBeVisible();
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({
    path: "artifacts/enhancement/mobile-anatomy-touch.png",
    fullPage: true,
  });
  await page.getByRole("button", { name: "3D", exact: true }).tap();
  await expect(page.locator(".mesh-host .canvas-message")).toHaveCount(0);
  const mesh = page.locator(".mesh-host canvas");
  await mesh.scrollIntoViewIfNeeded();
  box = (await mesh.boundingBox())!;
  const before = await mesh.screenshot();
  const cdp = await context.newCDPSession(page);
  const x = box.x + box.width * 0.45,
    y = box.y + box.height * 0.5;
  await cdp.send("Input.dispatchTouchEvent", {
    type: "touchStart",
    touchPoints: [{ x, y }],
  });
  for (let i = 1; i <= 6; i++)
    await cdp.send("Input.dispatchTouchEvent", {
      type: "touchMove",
      touchPoints: [{ x: x + i * 9, y: y + i * 3 }],
    });
  await cdp.send("Input.dispatchTouchEvent", {
    type: "touchEnd",
    touchPoints: [],
  });
  await page.waitForTimeout(200);
  expect(Buffer.compare(before, await mesh.screenshot())).not.toBe(0);
  await page.getByLabel("Show TC mesh", { exact: true }).tap();
  await expect(page.getByLabel("Show TC mesh", { exact: true })).toBeChecked();
  await page.screenshot({
    path: "artifacts/enhancement/mobile-mesh-touch.png",
    fullPage: true,
  });
  await context.close();
});
test("source hash mismatch never enables an overlay", async ({ page }) => {
  await page.goto(`/workspace/viewer/${job}`);
  await page.getByLabel("Attach original NIfTI source").setInputFiles({
    name: "BRATS_004.nii.gz",
    mimeType: "application/gzip",
    buffer: Buffer.from("another source using the same filename"),
  });
  await expect(page.getByRole("alert")).toContainText(
    "Source identity mismatch",
  );
  await expect(
    page.getByText("Geometry verified:", { exact: false }),
  ).toHaveCount(0);
});
test("tumor navigation, primary MRI, mesh controls and viewport expansion use genuine data", async ({
  page,
}) => {
  test.skip(msdMissing, msdReason);
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto(`/workspace/viewer/${job}`);
  await page.getByLabel("Attach original NIfTI source").setInputFiles(mri);
  await expect(
    page.getByText("Geometry verified:", { exact: false }),
  ).toBeVisible({ timeout: 60000 });
  await expect(
    page.getByText("Source SHA-256 identity verified.", { exact: false }),
  ).toBeVisible();
  const canvas = page.getByLabel(
    "Local original MRI with geometry-checked segmentation",
  );
  const before = await canvas.screenshot();
  await canvas.focus();
  await canvas.press("ArrowUp");
  await page.waitForTimeout(200);
  expect(Buffer.compare(before, await canvas.screenshot())).not.toBe(0);
  await page.getByRole("button", { name: "Focus Tumor", exact: true }).click();
  await expect(page.locator(".mesh-host .canvas-message")).toHaveCount(0);
  await page.getByLabel("Show TC mesh", { exact: true }).check();
  await page.getByLabel("WT mesh opacity", { exact: true }).fill(".35");
  await page.getByLabel("Mesh wireframe").check();
  await page.getByRole("button", { name: "Fit WT", exact: true }).click();
  await page.getByText("Lesion geometry · WT", { exact: true }).click();
  await page.getByRole("button", { name: /Component 1/ }).click();
  await page.getByLabel("MRI drag mode").selectOption("windowing");
  await page.getByLabel("MRI window", { exact: true }).fill("130");
  await page.getByLabel("MRI level", { exact: true }).fill("60");
  await page.evaluate(() => scrollTo(0, 0));
  await page.screenshot({
    path: "artifacts/enhancement/interactive-viewer.png",
    fullPage: true,
  });
  await page.getByRole("button", { name: "Expand anatomical MRI" }).click();
  await expect(page.locator(".anatomy-viewport")).toHaveClass(/expanded/);
  await page.getByRole("button", { name: "Expand anatomical MRI" }).click();
  await page.getByRole("button", { name: "Expand 3D", exact: true }).click();
  await expect(page.locator(".mesh-viewport")).toHaveClass(/expanded/);
  await page.screenshot({
    path: "artifacts/enhancement/interactive-3d.png",
    fullPage: true,
  });
});
test("research controls, CSV, structured models and direct reopening", async ({
  page,
}) => {
  await page.goto("/workspace/research");
  await expect(page.locator(".evidence-bar-row")).toHaveCount(6);
  await page.getByRole("button", { name: "ET", exact: true }).click();
  await page.getByLabel("Research metric").selectOption("hd95_mm");
  await page
    .getByText("Inspect patient-level measurements · ET", { exact: true })
    .click();
  await page.getByLabel("Search research measurements").fill("BRATS_006");
  await expect(page.locator(".research-table tbody tr")).toHaveCount(6);
  const download = page.waitForEvent("download");
  await page
    .getByRole("button", { name: "Export supplied rows as CSV" })
    .click();
  expect((await download).suggestedFilename()).toContain(".csv");
  await page.goto("/workspace/system");
  await expect(
    page.getByText("Capability matrix", { exact: true }),
  ).toBeVisible();
  await expect(page.locator(".model-record")).toHaveCount(1);
  await page.goto("/workspace/studies");
  await page
    .getByRole("link", { name: /Open Workstation/ })
    .first()
    .click();
  await expect(page).toHaveURL(/workspace\/viewer\//);
  await expect(
    page.getByRole("link", { name: "Recent Analysis" }),
  ).toBeVisible();
});
test("Chrome and Edge installed-channel smoke checks", async () => {
  const base = test.info().project.use.baseURL as string;
  const results = [];
  for (const channel of ["chrome", "msedge"] as const) {
    const browser = await chromium.launch({
      channel,
      headless: true,
      // The hero refuses software WebGL, so render on this machine's GPU.
      args:
        process.platform === "win32"
          ? ["--use-angle=d3d11", "--enable-gpu", "--ignore-gpu-blocklist"]
          : ["--enable-gpu", "--ignore-gpu-blocklist"],
    });
    try {
      const page = await browser.newPage();
      await page.goto(base + "/");
      await expect(page.locator(".brain-canvas")).toHaveAttribute(
        "data-rendered",
        "true",
        { timeout: 60000 },
      );
      await page
        .getByRole("button", { name: "Reset view", exact: true })
        .click();
      await page.goto(base + "/workspace");
      await expect(
        page.getByRole("heading", { name: "A clearer perspective." }),
      ).toBeVisible();
      results.push({ channel, version: browser.version(), status: "passed" });
    } finally {
      await browser.close();
    }
  }
  fs.writeFileSync(
    "artifacts/enhancement/browser-channels.json",
    JSON.stringify(results, null, 2),
  );
});
