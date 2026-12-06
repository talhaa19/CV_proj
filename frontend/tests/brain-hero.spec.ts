import { test, expect, type Locator, type Page } from "@playwright/test";
import crypto from "node:crypto";

// The landing brain is checked on the machine's GPU. SwiftShader draws this
// mesh at about two frames per second, far too slow to time a turntable.
test.use({
  launchOptions: {
    args:
      process.platform === "win32"
        ? ["--use-angle=d3d11", "--enable-gpu", "--ignore-gpu-blocklist"]
        : ["--enable-gpu", "--ignore-gpu-blocklist"],
  },
});

// The hero needs no backend. Failing API calls at the network level keeps
// these checks independent of it and of its access-key screen.
test.beforeEach(async ({ context }) => {
  await context.route("**/api/**", (route) => route.abort());
});

const BRAIN = "/visual-kit/adamm/brain";

async function openHero(page: Page) {
  await page.goto("/");
  const canvas = page.locator(".brain-canvas");
  await expect(canvas).toHaveAttribute("data-rendered", "true", {
    timeout: 60000,
  });
  return canvas;
}

const numeric = async (canvas: Locator, name: string) =>
  Number(await canvas.getAttribute(`data-${name}`));

async function webglRenderer(page: Page) {
  return page.evaluate(() => {
    const gl = document.createElement("canvas").getContext("webgl2");
    const info = gl?.getExtension("WEBGL_debug_renderer_info");
    return gl && info ? String(gl.getParameter(info.UNMASKED_RENDERER_WEBGL)) : "";
  });
}

test("brain turns at about 22 s per revolution and stops rendering off-screen", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  const canvas = await openHero(page);
  await expect(page.locator(".slice-stack-stage")).toHaveCount(0);
  const renderer = await webglRenderer(page);
  test.skip(
    /swiftshader|llvmpipe|basic render/i.test(renderer),
    `Timing needs a hardware GPU; this browser uses ${renderer}`,
  );
  await expect(canvas).toHaveAttribute("data-motion", "rotating", {
    timeout: 20000,
  });
  const period = await page.evaluate(async () => {
    const node = document.querySelector<HTMLCanvasElement>(".brain-canvas")!;
    const start = Number(node.dataset.yaw);
    const t0 = performance.now();
    await new Promise((resolve) => setTimeout(resolve, 6000));
    const turned =
      (Number(node.dataset.yaw) - start + 2 * Math.PI) % (2 * Math.PI);
    return (2 * Math.PI * (performance.now() - t0)) / 1000 / turned;
  });
  expect(period).toBeGreaterThan(20);
  expect(period).toBeLessThan(25);

  await page.evaluate(() => scrollTo(0, document.body.scrollHeight));
  await page.waitForTimeout(400);
  const parked = await canvas.getAttribute("data-yaw");
  await page.waitForTimeout(1000);
  expect(await canvas.getAttribute("data-yaw")).toBe(parked);
  await page.evaluate(() => scrollTo(0, 0));
  await expect
    .poll(() => canvas.getAttribute("data-yaw"), { timeout: 10000 })
    .not.toBe(parked);
  expect(errors).toEqual([]);
});

test("interaction stops the turntable, which eases back in afterwards", async ({
  page,
}) => {
  const canvas = await openHero(page);
  await expect(canvas).toHaveAttribute("data-motion", "rotating", {
    timeout: 30000,
  });
  await canvas.focus();
  await canvas.press("ArrowRight");
  // Record every motion state the canvas reports until rotation is back.
  const states = await page.evaluate(async () => {
    const node = document.querySelector<HTMLCanvasElement>(".brain-canvas")!;
    const seen: string[] = [];
    const t0 = performance.now();
    while (performance.now() - t0 < 15000) {
      const state = node.dataset.motion!;
      if (seen[seen.length - 1] !== state) seen.push(state);
      if (state === "rotating" && seen.includes("paused")) break;
      await new Promise((resolve) => setTimeout(resolve, 40));
    }
    return seen;
  });
  const paused = states.indexOf("paused");
  expect(paused).toBeGreaterThan(-1);
  expect(states.slice(paused)).toEqual(["paused", "easing", "rotating"]);
});

test("pause, resume, orbit, zoom, wheel scrolling and reset", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  const canvas = await openHero(page);
  await page.getByRole("button", { name: "Pause rotation" }).click();
  await expect(canvas).toHaveAttribute("data-motion", "paused");
  const still = await canvas.getAttribute("data-yaw");
  await page.waitForTimeout(600);
  expect(await canvas.getAttribute("data-yaw")).toBe(still);

  await page.getByRole("button", { name: "Zoom in" }).click();
  await expect.poll(() => numeric(canvas, "distance")).toBeLessThan(0.85);
  await page.getByRole("button", { name: "Zoom out" }).click();
  await page.getByRole("button", { name: "Zoom out" }).click();
  await expect.poll(() => numeric(canvas, "distance")).toBeGreaterThan(1.1);

  await canvas.focus();
  const before = await canvas.screenshot();
  await canvas.press("ArrowLeft");
  await canvas.press("ArrowUp");
  await canvas.press("+");
  await page.waitForTimeout(500);
  expect(Buffer.compare(before, await canvas.screenshot())).not.toBe(0);

  const box = (await canvas.boundingBox())!;
  const dragged = await canvas.screenshot();
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 0.72, box.y + box.height * 0.56, {
    steps: 8,
  });
  await page.mouse.up();
  await page.waitForTimeout(500);
  expect(Buffer.compare(dragged, await canvas.screenshot())).not.toBe(0);

  // Ctrl + wheel zooms the brain; a plain wheel scrolls the page past it.
  const zoomed = await numeric(canvas, "distance");
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.keyboard.down("Control");
  await page.mouse.wheel(0, 240);
  await page.keyboard.up("Control");
  await expect
    .poll(() => numeric(canvas, "distance"))
    .not.toBeCloseTo(zoomed, 2);
  const distance = await numeric(canvas, "distance");
  await page.mouse.wheel(0, 300);
  await expect.poll(() => page.evaluate(() => scrollY)).toBeGreaterThan(0);
  expect(await numeric(canvas, "distance")).toBeCloseTo(distance, 3);
  await page.evaluate(() => scrollTo(0, 0));

  await page.getByRole("button", { name: "Reset view" }).click();
  await expect.poll(() => numeric(canvas, "distance")).toBeCloseTo(1, 2);
  await expect
    .poll(async () => Math.cos(await numeric(canvas, "yaw")))
    .toBeCloseTo(1, 3);

  await page.getByRole("button", { name: "Resume rotation" }).click();
  await expect(canvas).toHaveAttribute("data-motion", "rotating", {
    timeout: 15000,
  });
});

test("modes show the anatomy, the unmodified AdaMM ED mesh, or both", async ({
  page,
}) => {
  const glbs: string[] = [];
  page.on("request", (request) => {
    const path = new URL(request.url()).pathname;
    if (path.endsWith(".glb")) glbs.push(path);
  });
  const canvas = await openHero(page);
  // The prediction mesh is fetched only when a mode needs it.
  expect(glbs).toEqual([`${BRAIN}/anatomy-surface.glb`]);
  const legend = page.locator(".brain-legend");
  const caption = page.locator(".brain-hero figcaption");
  await expect(legend).toHaveCount(0);
  await expect(caption).toContainText("Anatomy, not a model output.");
  await expect(caption).not.toContainText("AdaMM");

  const segmentation = page.getByRole("button", {
    name: "Segmentation",
    exact: true,
  });
  await segmentation.click();
  await expect(segmentation).toHaveAttribute("aria-pressed", "true");
  await expect(canvas).toHaveAttribute("data-mode", "segmentation");
  await expect(page.locator(".visual-tag")).toHaveText("ADAMM PREDICTION · ED");
  await expect(legend).toContainText("ED · edema, predicted");
  await expect(legend).toContainText("NET · ET · none predicted");
  await expect(caption).toContainText(
    "ED is the AdaMM research prediction for job 09a55765",
  );
  await expect(page.getByText("Loading prediction mesh…")).toHaveCount(0, {
    timeout: 30000,
  });
  expect(glbs).toContain(`${BRAIN}/ed-prediction.glb`);

  await page.getByRole("button", { name: "Combined", exact: true }).click();
  await expect(canvas).toHaveAttribute("data-mode", "combined");
  const opacity = page.getByLabel("Anatomy opacity");
  await opacity.fill("0.6");
  await expect(opacity).toHaveValue("0.6");
  await page.getByRole("button", { name: "Anatomy", exact: true }).click();
  await expect(canvas).toHaveAttribute("data-mode", "anatomy");
  await expect(page.getByLabel("Anatomy opacity")).toHaveCount(0);
  await expect(legend).toHaveCount(0);
  expect(glbs.filter((path) => path.endsWith("ed-prediction.glb"))).toHaveLength(
    1,
  );
});

test("brain assets match their provenance and report no fabricated regions", async ({
  request,
}) => {
  const provenance = await (
    await request.get(`${BRAIN}/provenance.json`)
  ).json();
  expect(provenance.case_id).toBe("BraTS-MET-00090-000");
  expect(provenance.anatomy.kind).toBe("anatomy");
  expect(provenance.prediction.voxel_counts.NET).toBe(0);
  expect(provenance.prediction.voxel_counts.ET).toBe(0);
  expect(provenance.prediction.voxel_counts.ED).toBeGreaterThan(0);
  expect(provenance.prediction.empty_regions).toEqual(["NET", "ET"]);
  expect(Object.keys(provenance.prediction.meshes)).toEqual(["ED"]);
  for (const asset of [provenance.anatomy, provenance.prediction.meshes.ED]) {
    const body = await (await request.get(asset.url)).body();
    expect(body.length).toBe(asset.bytes);
    expect(crypto.createHash("sha256").update(body).digest("hex")).toBe(
      asset.sha256,
    );
  }
});

test("context loss shows the genuine static render and restoration remounts", async ({
  page,
}) => {
  const canvas = await openHero(page);
  await canvas.evaluate((node) =>
    node.dispatchEvent(new Event("webglcontextlost", { cancelable: true })),
  );
  await expect(page.getByText("Static render · 3D unavailable")).toBeVisible();
  await expect(page.getByAltText(/reconstructed from T1Gd MRI/)).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Segmentation", exact: true }),
  ).toBeDisabled();
  await canvas.evaluate((node) =>
    node.dispatchEvent(new Event("webglcontextrestored")),
  );
  await expect(page.locator(".brain-canvas")).toHaveAttribute(
    "data-rendered",
    "true",
  );
  await expect(
    page.getByText("Drag to orbit · Ctrl + scroll to zoom"),
  ).toBeVisible();
});

test("without WebGL the static render stays; reduced motion starts still", async ({
  browser,
}) => {
  const context = await browser.newContext();
  await context.route("**/api/**", (route) => route.abort());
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
  const still = page.getByAltText(/reconstructed from T1Gd MRI/);
  await expect(still).toBeVisible();
  expect(
    await still.evaluate((image: HTMLImageElement) => image.naturalWidth),
  ).toBeGreaterThan(800);
  await page.getByRole("button", { name: "Retry 3D" }).click();
  await expect(page.getByText("Static render · 3D unavailable")).toBeVisible();
  await expect(
    page.getByRole("link", { name: "Launch Workspace" }).first(),
  ).toBeVisible();
  await context.close();

  const reduced = await browser.newContext({ reducedMotion: "reduce" });
  await reduced.route("**/api/**", (route) => route.abort());
  const calm = await reduced.newPage();
  await calm.goto("/");
  const canvas = calm.locator(".brain-canvas");
  await expect(canvas).toHaveAttribute("data-rendered", "true", {
    timeout: 60000,
  });
  const resume = calm.getByRole("button", { name: "Resume rotation" });
  await expect(resume).toBeVisible();
  const yaw = await canvas.getAttribute("data-yaw");
  await calm.waitForTimeout(800);
  expect(await canvas.getAttribute("data-yaw")).toBe(yaw);
  await resume.click();
  await expect
    .poll(() => canvas.getAttribute("data-yaw"), { timeout: 15000 })
    .not.toBe(yaw);
  await reduced.close();
});

test("390 × 844 touch layout: large brain, sideways swipe orbits, page still scrolls", async ({
  browser,
}) => {
  const context = await browser.newContext({
    viewport: { width: 390, height: 844 },
    isMobile: true,
    hasTouch: true,
  });
  await context.route("**/api/**", (route) => route.abort());
  const page = await context.newPage();
  await page.goto("/");
  const canvas = page.locator(".brain-canvas");
  await expect(canvas).toHaveAttribute("data-rendered", "true", {
    timeout: 60000,
  });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
  await canvas.scrollIntoViewIfNeeded();
  await expect(
    page.getByText("Swipe sideways to turn · pinch to zoom"),
  ).toBeVisible();
  const box = (await canvas.boundingBox())!;
  expect(box.width).toBeGreaterThan(330);
  expect(box.height).toBeGreaterThan(330);

  await page.getByRole("button", { name: "Pause rotation" }).tap();
  await expect(canvas).toHaveAttribute("data-motion", "paused");
  const before = await canvas.screenshot();
  const cdp = await context.newCDPSession(page);
  const touch = async (points: [number, number][]) => {
    const [first, ...rest] = points;
    await cdp.send("Input.dispatchTouchEvent", {
      type: "touchStart",
      touchPoints: [{ x: first[0], y: first[1] }],
    });
    for (const [x, y] of rest)
      await cdp.send("Input.dispatchTouchEvent", {
        type: "touchMove",
        touchPoints: [{ x, y }],
      });
    await cdp.send("Input.dispatchTouchEvent", {
      type: "touchEnd",
      touchPoints: [],
    });
  };
  const x = box.x + box.width * 0.3;
  const y = box.y + box.height * 0.5;
  await touch(Array.from({ length: 8 }, (_, i) => [x + i * 18, y]));
  await page.waitForTimeout(500);
  expect(Buffer.compare(before, await canvas.screenshot())).not.toBe(0);

  const top = await page.evaluate(() => scrollY);
  await touch(Array.from({ length: 8 }, (_, i) => [x, y + 120 - i * 30]));
  await expect.poll(() => page.evaluate(() => scrollY)).toBeGreaterThan(top);
  await context.close();
});
