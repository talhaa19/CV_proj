// Captures the landing page's workstation preview from the running app:
// the real viewer for the job named in hero-assets.json, after its source
// geometry is verified, the ED mesh and the measurements have loaded, and
// "Focus Tumor" has moved the crosshair to the prediction.
//
// The page must reach a backend that holds that job. Uses the GPU, because
// the mesh viewer needs WebGL.
// usage (from frontend/): node tools/capture-workstation-preview.mjs [base-url]
import { chromium } from "@playwright/test";
import fs from "node:fs";

const base = process.argv[2] || "http://127.0.0.1:5173";
const out = "public/visual-kit/adamm/workstation-preview.png";
const manifest = JSON.parse(
  fs.readFileSync("public/visual-kit/hero-assets.json", "utf8"),
);
const job = manifest.workstation_preview.job_id;

const browser = await chromium.launch({
  args:
    process.platform === "win32"
      ? ["--use-angle=d3d11", "--enable-gpu", "--ignore-gpu-blocklist"]
      : ["--enable-gpu", "--ignore-gpu-blocklist"],
});
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
const errors = [];
page.on("pageerror", (error) => errors.push(error.message));
await page.goto(`${base}/workspace/viewer/${job}`);
const wait = { timeout: 120000 };
await page.getByText("Geometry verified:", { exact: false }).waitFor(wait);
await page
  .locator(".mesh-state")
  .filter({ hasText: "ED mesh loaded" })
  .waitFor(wait);
await page.getByText("Measurements loaded", { exact: false }).waitFor(wait);
await page.getByRole("button", { name: "Focus Tumor", exact: true }).click();
// Let the crosshair move and the mesh camera settle before the capture.
await page.waitForTimeout(1500);
await page.screenshot({ path: out });
await browser.close();
if (errors.length) throw new Error(`Page errors:\n${errors.join("\n")}`);
console.log(JSON.stringify({ job, out }));
