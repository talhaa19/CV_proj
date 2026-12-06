// Verifies the landing brain at the four acceptance viewports on this
// machine's GPU: framing through a whole revolution, no page overflow, the
// three modes, and screenshots for review. Run with the dev server up:
//   node tools/verify-hero.mjs
// Writes artifacts/brain-hero/*.png and brain-hero-verification.json.
import { chromium } from "@playwright/test";
import fs from "node:fs";
import assert from "node:assert/strict";
import process from "node:process";
import { setTimeout as wait } from "node:timers/promises";

const base = process.env.ONCOSCOPE_TEST_BASE_URL || "http://127.0.0.1:5173";
const out = "artifacts/brain-hero";
const VIEWPORTS = [
  [1920, 1080],
  [1440, 900],
  [1280, 720],
  [390, 844],
];
const REVOLUTION_MS = 22000;
const SAMPLES = 8;
// Makes everything but the WebGL scene a flat key colour for measuring.
const CHROMA = `.brain-stage { background: #ff00ff !important; border-color: #ff00ff !important; }
  .visual-tag, .brain-hint, .brain-toolbar, .brain-legend { visibility: hidden !important; }`;

fs.mkdirSync(out, { recursive: true });
const browser = await chromium.launch({
  args:
    process.platform === "win32"
      ? ["--use-angle=d3d11", "--enable-gpu", "--ignore-gpu-blocklist"]
      : ["--enable-gpu", "--ignore-gpu-blocklist"],
});
const errors = [];
const views = [];

/** Bounding boxes of the brain (lit, so green) and of brain plus shadow. */
async function measure(page, stage) {
  // Whole pixels inside the stage only: an element screenshot rounds a
  // fractional box outwards and picks up a row of the page below.
  const clip = await stage.evaluate((node) => {
    const r = node.querySelector(".brain-canvas-host").getBoundingClientRect();
    const left = Math.ceil(r.left);
    const top = Math.ceil(r.top);
    return {
      x: left,
      y: top,
      width: Math.floor(r.right) - left,
      height: Math.floor(r.bottom) - top,
    };
  });
  const png = await page.screenshot({ clip, scale: "css" });
  return page.evaluate(async (encoded) => {
    const image = new Image();
    image.src = `data:image/png;base64,${encoded}`;
    await image.decode();
    const canvas = document.createElement("canvas");
    canvas.width = image.naturalWidth;
    canvas.height = image.naturalHeight;
    const context = canvas.getContext("2d");
    context.drawImage(image, 0, 0);
    const { data, width, height } = context.getImageData(
      0,
      0,
      canvas.width,
      canvas.height,
    );
    const box = () => ({ left: width, top: height, right: -1, bottom: -1 });
    const brain = box();
    const all = box();
    const grow = (b, x, y) => {
      b.left = Math.min(b.left, x);
      b.top = Math.min(b.top, y);
      b.right = Math.max(b.right, x);
      b.bottom = Math.max(b.bottom, y);
    };
    for (let y = 0; y < height; y++)
      for (let x = 0; x < width; x++) {
        const i = (y * width + x) * 4;
        const [r, g, b] = [data[i], data[i + 1], data[i + 2]];
        if (255 - r + g + (255 - b) > 40) grow(all, x, y);
        if (g > 60) grow(brain, x, y);
      }
    return { width, height, brain, all };
  }, png.toString("base64"));
}

try {
  for (const [width, height] of VIEWPORTS) {
    const mobile = width < 600;
    const context = await browser.newContext({
      viewport: { width, height },
      ...(mobile
        ? { isMobile: true, hasTouch: true, deviceScaleFactor: 2 }
        : {}),
    });
    const page = await context.newPage();
    page.on("pageerror", (error) => errors.push(`${width}: ${error.message}`));
    await page.goto(base + "/");
    const canvas = page.locator(".brain-canvas");
    await canvas.waitFor({ state: "attached", timeout: 60000 });
    if (await page.getByText("Research demo access").count())
      throw new Error(
        "The backend asked for an access key. Start Vite with ONCOSCOPE_API_KEY set (see README).",
      );
    await page
      .locator(".brain-canvas[data-rendered=true]")
      .waitFor({ timeout: 60000 });
    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth > innerWidth,
    );
    assert.equal(overflow, false, `horizontal overflow at ${width}px`);
    await page
      .locator(".brain-canvas[data-motion=rotating]")
      .waitFor({ timeout: 30000 });
    await page.screenshot({ path: `${out}/landing-${width}x${height}.png` });
    const stage = page.locator(".brain-stage");
    if (mobile) {
      await stage.scrollIntoViewIfNeeded();
      await page.screenshot({ path: `${out}/hero-${width}x${height}.png` });
    }
    const chroma = await page.addStyleTag({ content: CHROMA });

    // Sample the turntable through one revolution.
    const samples = [];
    for (let i = 0; i < SAMPLES; i++) {
      samples.push(await measure(page, stage));
      await wait(REVOLUTION_MS / SAMPLES);
    }
    const margin = Math.min(
      ...samples.map((s) =>
        Math.min(
          s.all.left,
          s.all.top,
          s.width - 1 - s.all.right,
          s.height - 1 - s.all.bottom,
        ),
      ),
    );
    const fill = (axis) =>
      Math.max(
        ...samples.map((s) =>
          axis === "x"
            ? (s.brain.right - s.brain.left + 1) / s.width
            : (s.brain.bottom - s.brain.top + 1) / s.height,
        ),
      );
    assert.ok(
      margin >= 2,
      `brain or shadow touches the frame at ${width}px (margin ${margin})`,
    );
    const view = {
      viewport: [width, height],
      stage_css_px: [samples[0].width, samples[0].height],
      pixel_ratio: Number(await canvas.getAttribute("data-pixel-ratio")),
      revolution_samples: SAMPLES,
      min_margin_px: margin,
      max_brain_fill: {
        width: +fill("x").toFixed(3),
        height: +fill("y").toFixed(3),
      },
    };
    await chroma.evaluate((node) => node.remove());

    if (width === 1440) {
      await page.getByRole("button", { name: "Pause rotation" }).click();
      await page.getByRole("button", { name: "Reset view" }).click();
      await wait(900);
      for (const mode of ["Anatomy", "Segmentation", "Combined"]) {
        await page.getByRole("button", { name: mode, exact: true }).click();
        await page
          .locator(`.brain-canvas[data-mode=${mode.toLowerCase()}]`)
          .waitFor();
        await page
          .getByText("Loading prediction mesh…")
          .waitFor({ state: "detached" });
        await wait(400);
        await page
          .locator(".brain-hero")
          .screenshot({ path: `${out}/mode-${mode.toLowerCase()}.png` });
      }
    }
    views.push(view);
    await context.close();
  }
} finally {
  await browser.close();
}
assert.deepEqual(errors, []);
fs.writeFileSync(
  `${out}/brain-hero-verification.json`,
  JSON.stringify(
    {
      renderer: "Chromium headless on this machine's GPU (ANGLE)",
      base_url: base,
      viewports: views,
      captured: new Date().toISOString(),
    },
    null,
    2,
  ),
);
process.stdout.write(
  `${JSON.stringify(views, null, 1)}\nFraming, overflow and modes passed at all four viewports.\n`,
);
