// Captures the static fallback for the landing-page brain: a screenshot of
// the live Three.js canvas, so it is a genuine render of the same mesh in
// the same materials. Run with the dev server up:
//   node tools/capture-brain-render.mjs
import { chromium } from "@playwright/test";
import fs from "node:fs";

const base = process.env.ONCOSCOPE_TEST_BASE_URL || "http://127.0.0.1:5173";
const out = "public/visual-kit/adamm/brain/brain-render.webp";
const browser = await chromium.launch({
  args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
});
// Reduced motion keeps the brain still in its initial pose.
const page = await browser.newPage({
  viewport: { width: 1440, height: 900 },
  deviceScaleFactor: 1.5,
  reducedMotion: "reduce",
});
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
// The hero needs no API. Failing API calls at the network level keeps the
// capture independent of the backend and of its access-key screen.
await page.route("**/api/**", (route) => route.abort());
await page.goto(base + "/");
await page.locator(".brain-canvas[data-rendered=true]").waitFor({ timeout: 120000 });
await page.addStyleTag({
  content: `html, body, .landing, .hero, .hero-art, .brain-stage { background: transparent !important; }
    .brain-stage { border-bottom-color: transparent !important; }
    .visual-tag, .brain-hint, .brain-toolbar, .brain-legend { visibility: hidden !important; }`,
});
await page.waitForTimeout(800);
const png = await page
  .locator(".brain-stage")
  .screenshot({ omitBackground: true, scale: "device" });
// Chromium encodes WebP with alpha; keeps the tool free of image libraries.
const webp = await page.evaluate(async (base64) => {
  const image = new Image();
  image.src = `data:image/png;base64,${base64}`;
  await image.decode();
  const canvas = document.createElement("canvas");
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  canvas.getContext("2d").drawImage(image, 0, 0);
  return canvas.toDataURL("image/webp", 0.9).split(",")[1];
}, png.toString("base64"));
await browser.close();
if (errors.length) throw new Error(errors.join("\n"));
fs.writeFileSync(out, Buffer.from(webp, "base64"));
console.log(`${out}: ${fs.statSync(out).size} bytes`);
