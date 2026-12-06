import { test, expect } from "@playwright/test";
import { mkdirSync, writeFileSync } from "node:fs";

const folder = "artifacts/submission-final";
const job = "09a55765-1cbc-433f-916f-0b89545d5cb8";
const study = "e192d7c6-f983-4562-9498-eb02285f5a54";
mkdirSync(folder, { recursive: true });
test.use({ actionTimeout: 15000 });

test("submission navigation, research controls and every major page", async ({
  page,
  context,
}) => {
  test.setTimeout(180000);
  await context.grantPermissions(["clipboard-read", "clipboard-write"]);
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  const inventory: unknown[] = [];
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/");
  for (const name of ["Technology", "Research"]) {
    await page
      .getByRole("navigation", { name: "Main navigation" })
      .getByRole("link", { name, exact: true })
      .click();
    await expect(page).toHaveURL(
      new RegExp(name === "Technology" ? "#technology$" : "#research$"),
    );
  }
  await page.getByRole("link", { name: "Launch Workspace" }).first().click();
  const routes = [
    ["Overview", "/workspace", "overview"],
    ["New Analysis", "/workspace/new", "new-analysis"],
    ["Studies", "/workspace/studies", "studies"],
    ["Research Laboratory", "/workspace/research", "research"],
    ["Experiments", "/workspace/experiments", "experiments"],
    ["System", "/workspace/system", "system"],
  ];
  for (const [name, url, capture] of routes) {
    await page
      .getByRole("navigation", { name: "Workspace navigation" })
      .getByRole("link", { name, exact: true })
      .click();
    await expect(page).toHaveURL(url);
    await expect(page.locator("h1")).toBeVisible();
    if (capture === "studies")
      await expect(page.locator(".study-method.adamm").first()).toBeVisible();
    if (capture === "research")
      await expect(page.locator(".condition-table tbody tr")).toHaveCount(15);
    if (capture === "experiments")
      await expect(
        page.locator(".experiment-list button").first(),
      ).toBeVisible();
    if (capture === "system") {
      await expect(
        page.locator(".capability-matrix .status.evaluated"),
      ).toHaveText("evaluated");
      const hash = page.locator(".hash-value").first();
      await hash.getByRole("button", { name: "Expand", exact: true }).click();
      const full = await hash.locator("code").innerText();
      await hash.getByRole("button", { name: "Copy hash" }).click();
      await expect
        .poll(() => page.evaluate(() => navigator.clipboard.readText()))
        .toBe(full);
      await hash.getByRole("button", { name: "Collapse", exact: true }).click();
    }
    inventory.push({
      route: url,
      controls: await page
        .locator("button,select,input,a,summary")
        .evaluateAll((nodes) =>
          nodes.map((n) => ({
            tag: n.tagName,
            name: n.getAttribute("aria-label") || n.textContent?.trim(),
            disabled: n.hasAttribute("disabled"),
            href: n.getAttribute("href"),
          })),
        ),
    });
    await page.screenshot({
      path: `${folder}/${capture}-1440.png`,
      fullPage: true,
    });
  }
  await page.getByLabel("Collapse navigation").click();
  await expect(page.locator(".app")).toHaveClass(/collapsed/);
  await page.getByLabel("Collapse navigation").click();
  await page.goto("/workspace/studies");
  await page.getByLabel("Filter study methodology").selectOption("adamm");
  await expect(page.locator(".study-method.legacy")).toHaveCount(0);
  await page.getByLabel("Search studies").fill("no-such-submission-study");
  await expect(
    page.getByRole("heading", { name: "No studies to display" }),
  ).toBeVisible();
  await page.getByLabel("Search studies").clear();
  await page.getByLabel("Filter study status").selectOption("validated");
  await page.getByLabel("Filter study status").selectOption("all");
  await page.getByLabel("Filter study methodology").selectOption("legacy");
  await expect(page.locator(".study-method.adamm")).toHaveCount(0);
  await page.getByLabel("Filter study methodology").selectOption("all");
  if (await page.getByLabel("Next page").isEnabled()) {
    await page.getByLabel("Next page").click();
    await expect(page.locator(".pagination")).toContainText("Page 2");
    await page.getByLabel("Previous page").click();
  }
  await page.goto(`/workspace/studies/${study}`);
  await expect(
    page.getByRole("heading", { name: "Associated analyses" }),
  ).toBeVisible();
  await page.screenshot({
    path: `${folder}/study-details-1440.png`,
    fullPage: true,
  });
  await page.getByRole("button", { name: "Delete study" }).click();
  await expect(page.getByRole("dialog")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog")).toHaveCount(0);
  await page.goto("/workspace/research");
  const metric = page.getByLabel("Combination evaluation metric");
  for (const value of await metric
    .locator("option")
    .evaluateAll((nodes) => nodes.map((n) => (n as HTMLOptionElement).value))) {
    await metric.selectOption(value);
    await expect(page.locator(".condition-table tbody tr")).toHaveCount(15);
  }
  await metric.selectOption("dice");
  const training = page.getByLabel("Training history metric");
  for (const value of await training
    .locator("option")
    .evaluateAll((nodes) => nodes.map((n) => (n as HTMLOptionElement).value)))
    await training.selectOption(value);
  for (const summary of await page
    .locator(
      ".research-method-details > summary, .historical-research > summary",
    )
    .all()) {
    await summary.click();
    await expect(summary.locator("..")).toHaveAttribute("open", "");
    await summary.click();
  }
  await page.goto("/workspace/experiments");
  const experiment = page
    .locator(".experiment-list button")
    .filter({ hasText: "AdaMM CPU training" })
    .first();
  await experiment.click();
  await expect(page.locator(".condition-table tbody tr")).toHaveCount(15);
  await page.screenshot({
    path: `${folder}/experiment-results-1440.png`,
    fullPage: true,
  });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByLabel("Open navigation").click();
  await expect(page.locator(".app")).toHaveClass(/mobile-open/);
  await page
    .getByRole("navigation", { name: "Workspace navigation" })
    .getByRole("link", { name: "Overview", exact: true })
    .click();
  await expect(page.locator(".app")).not.toHaveClass(/mobile-open/);
  await page.screenshot({ path: `${folder}/overview-390.png`, fullPage: true });
  for (const [, url, capture] of routes) {
    await page.goto(url);
    await expect(page.locator("h1")).toBeVisible();
    if (capture === "studies")
      await expect(page.locator(".study-method.adamm").first()).toBeVisible();
    if (capture === "research")
      await expect(page.locator(".condition-table tbody tr")).toHaveCount(15);
    await expect
      .poll(() =>
        page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth + 1,
        ),
      )
      .toBe(true);
    await page.screenshot({
      path: `${folder}/${capture}-390.png`,
      fullPage: true,
    });
  }
  expect(errors).toEqual([]);
  writeFileSync(
    `${folder}/control-inventory.json`,
    JSON.stringify(
      {
        errors,
        inventory,
        destructiveActions:
          "Delete confirmation opened and cancelled; existing data preserved",
      },
      null,
      2,
    ),
  );
});

test("submission genuine workstation interactive controls", async ({
  page,
}) => {
  test.setTimeout(180000);
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto(`/workspace/viewer/${job}`);
  await expect(
    page.getByText("Geometry verified:", { exact: false }),
  ).toBeVisible({ timeout: 60000 });
  await expect(
    page.getByRole("button", { name: "Focus Tumor", exact: true }),
  ).toBeEnabled({ timeout: 60000 });
  await expect(page.locator(".viewer-toolbar .segmented")).toHaveText(
    "NETEDET",
  );
  await page.getByRole("button", { name: "Focus Tumor", exact: true }).click();
  const layout = page.getByRole("group", { name: "MRI layout" });
  for (const view of ["Axial", "Coronal", "Sagittal", "MPR"]) {
    await layout.getByRole("button", { name: view, exact: true }).click();
    await expect(
      layout.getByRole("button", { name: view, exact: true }),
    ).toHaveAttribute("aria-pressed", "true");
  }
  const hint = page.locator(".anatomy-primary > small");
  await page.getByLabel("MRI drag mode").selectOption("pan");
  await expect(hint).toContainText("Wheel: zoom");
  await page.getByLabel("MRI drag mode").selectOption("none");
  await expect(hint).toContainText("Wheel or arrow keys: slices");
  await page.getByLabel("MRI drag mode").selectOption("windowing");
  await expect(hint).toContainText("Right-drag: window / level");
  for (const [name, value] of [
    ["MRI window", "110"],
    ["MRI level", "55"],
    ["MRI zoom", "1.2"],
    ["Overlay opacity", "0.5"],
    ["ED mesh opacity", "0.5"],
  ]) {
    await page.getByLabel(name, { exact: true }).fill(value);
    await expect(page.getByLabel(name, { exact: true })).toHaveValue(value);
  }
  for (const modality of ["T1Gd", "T2", "FLAIR", "T1"]) {
    await page.getByLabel("Source MRI modality").selectOption(modality);
    await expect(
      page.getByText("Geometry verified:", { exact: false }),
    ).toBeVisible({ timeout: 60000 });
  }
  await page.getByLabel("Show ED mesh").uncheck();
  await page.getByLabel("Show ED mesh").check();
  await page.getByLabel("Mesh wireframe").check();
  await page.getByLabel("Mesh wireframe").uncheck();
  await page.getByRole("button", { name: "Fit ED", exact: true }).click();
  await page.getByRole("button", { name: "Hide mesh", exact: true }).click();
  await page.getByRole("button", { name: "Show mesh", exact: true }).click();
  await page.getByRole("button", { name: "Reset 3D", exact: true }).click();
  await page.getByLabel("Expand 3D", { exact: true }).click();
  await page.screenshot({
    path: `${folder}/expanded-3d-1440.png`,
    fullPage: true,
  });
  await page.getByLabel("Expand 3D", { exact: true }).click();
  for (const region of ["NET", "ET"]) {
    await page
      .locator(".viewer-toolbar")
      .getByRole("button", { name: region, exact: true })
      .click();
    await expect(
      page.getByRole("button", { name: "GLB", exact: true }),
    ).toBeDisabled();
    await expect(
      page.getByRole("button", { name: "Focus Tumor", exact: true }),
    ).toBeDisabled();
  }
  await page
    .locator(".viewer-toolbar")
    .getByRole("button", { name: "ED", exact: true })
    .click();
  await page.screenshot({
    path: `${folder}/workstation-1440.png`,
    fullPage: true,
  });
  await page.getByLabel("Expand anatomical MRI").click();
  const anatomy = page.getByLabel(
    "Local original MRI with geometry-checked segmentation",
  );
  await anatomy.press("ArrowRight");
  await anatomy.press("ArrowLeft");
  await page.getByLabel("Expand anatomical MRI").click();
  await page
    .getByRole("button", { name: "Detach source", exact: true })
    .click();
  for (const plane of ["axial", "coronal", "sagittal"]) {
    const slider = page.getByRole("slider", {
      name: `${plane} slice`,
      exact: true,
    });
    await slider.fill("40");
    await expect(slider).toHaveValue("40");
    await page
      .getByRole("group", {
        name: `${plane} segmentation. Use arrow keys to navigate.`,
      })
      .press("ArrowRight");
    await expect(slider).toHaveValue("41");
  }
  await page.goto(`/workspace/compare/${job}`);
  await expect(
    page.getByText("Teacher-versus-student cohort comparisons", {
      exact: false,
    }),
  ).toBeVisible();
  await page.screenshot({
    path: `${folder}/comparison-1440.png`,
    fullPage: true,
  });
  expect(errors).toEqual([]);
});
