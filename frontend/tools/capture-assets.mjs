import { chromium } from "@playwright/test";
import fs from "node:fs";
const root = "http://127.0.0.1:5173";
const browser = await chromium.launch({
  args: ["--enable-unsafe-swiftshader"],
});
const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
await page.goto(root);
await page.locator(".slice-stack-stage canvas[data-rendered=true]").waitFor();
await page.addStyleTag({
  content: ".visual-tag,.hero-interaction{visibility:hidden!important}",
});
await page.locator(".slice-stack-stage canvas").screenshot({
  path: "artifacts/enhancement/hero-fallback.png",
  omitBackground: true,
});
await page.goto(
  root + "/workspace/viewer/e4d271fb-de3e-417a-8c3c-f95a22d7539c",
);
await page
  .getByLabel("Attach original NIfTI source")
  .setInputFiles(
    "D:/Projects/TZ_CV_Proj/data/raw/msd_task01/Task01_BrainTumour/imagesTr/BRATS_004.nii.gz",
  );
await page
  .getByText("Geometry verified:", { exact: false })
  .waitFor({ timeout: 60000 });
await page
  .locator(".mesh-host .canvas-message")
  .waitFor({ state: "detached", timeout: 60000 });
await page.getByRole("button", { name: "Focus Tumor", exact: true }).click();
await page.evaluate(() => globalThis.scrollTo(0, 0));
await page.screenshot({
  path: "artifacts/enhancement/workstation-product-preview.png",
  fullPage: true,
});
fs.writeFileSync(
  "artifacts/enhancement/asset-capture.json",
  JSON.stringify(
    {
      job_id: "e4d271fb-de3e-417a-8c3c-f95a22d7539c",
      source: "authorized frozen validation BRATS_004",
      viewport: { width: 1920, height: 1080 },
      errors,
      captured: new Date().toISOString(),
    },
    null,
    2,
  ),
);
await browser.close();
fs.copyFileSync(
  "artifacts/enhancement/hero-fallback.png",
  "public/visual-kit/real/hero-fallback.png",
);
fs.copyFileSync(
  "artifacts/enhancement/workstation-product-preview.png",
  "public/visual-kit/real/workstation-preview.png",
);
