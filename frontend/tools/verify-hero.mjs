import { chromium } from "@playwright/test";
import fs from "node:fs";
import assert from "node:assert/strict";
import process from "node:process";

const out = "artifacts/hero-correction";
fs.mkdirSync(out, { recursive: true });
// Use the installed, visible Chrome browser for the requested visual review.
const browser = await chromium.launch({
  channel: "chrome",
  headless: false,
  args: ["--enable-unsafe-swiftshader"],
});
const page = await browser.newPage({ deviceScaleFactor: 2 });
const errors = [],
  httpErrors = [],
  views = [];
page.on("pageerror", (error) => errors.push(error.message));
page.on("response", (response) => {
  if (response.status() >= 400)
    httpErrors.push({ url: response.url(), status: response.status() });
});
for (const [width, height] of [
  [1920, 1080],
  [1440, 900],
  [1280, 800],
  [390, 844],
]) {
  await page.setViewportSize({ width, height });
  await page.goto("http://127.0.0.1:5173/");
  const canvas = page.locator(".slice-stack-stage canvas");
  if (width === 390) await canvas.scrollIntoViewIfNeeded();
  await page.locator("canvas[data-motion=idle]").waitFor();
  await page.getByRole("button", { name: "Reset view", exact: true }).click();
  await page.waitForTimeout(180);
  const framing = await canvas.evaluate((node) => ({
    ...node.dataset,
    width: node.clientWidth,
    height: node.clientHeight,
  }));
  assert.equal(
    await page.evaluate(
      () =>
        globalThis.document.documentElement.scrollWidth <=
        globalThis.innerWidth,
    ),
    true,
  );
  await page.screenshot({ path: `${out}/chrome-${width}.png`, scale: "css" });
  await page
    .locator(".slice-stack-hero")
    .screenshot({ path: `${out}/hero-${width}.png`, scale: "css" });
  if (width === 1440) {
    // Snapshot only the real renderer; labels remain live accessible HTML.
    await canvas.screenshot({
      path: `${out}/hero-fallback.png`,
      omitBackground: true,
    });
  }
  await page.getByLabel("Hero slice separation").fill(".60");
  for (let i = 0; i < 20; i++) await canvas.press("ArrowUp");
  for (let i = 0; i < 20; i++) await canvas.press("ArrowRight");
  for (let i = 0; i < 4; i++) await canvas.press("+");
  await page.waitForTimeout(120);
  const maximum = await canvas.evaluate((node) =>
    JSON.parse(node.dataset.bounds),
  );
  assert(maximum.every((value) => value < 0.92));
  await canvas.evaluate((node) => node.blur());
  await page.screenshot({ path: `${out}/maximum-${width}.png`, scale: "css" });
  views.push({
    width,
    height,
    framing,
    maximum_projected_half_extents: maximum,
  });
}
fs.writeFileSync(
  `${out}/chrome-verification.json`,
  JSON.stringify(
    {
      browser: "installed Chrome, visible window",
      version: browser.version(),
      renderer:
        "native WebGL; SwiftShader verification, not a hardware benchmark",
      errors,
      http_errors: httpErrors,
      viewports: views,
      captured: new Date().toISOString(),
    },
    null,
    2,
  ),
);
await browser.close();
assert.deepEqual(errors, []);
assert.deepEqual(httpErrors, []);
// Copy after closing Chrome so Vite cannot reload a live capture mid-frame.
fs.copyFileSync(
  `${out}/hero-fallback.png`,
  "public/visual-kit/real/hero-fallback.png",
);
process.stdout.write(
  "Chrome screenshots and maximum framing passed at all four widths.\n",
);
