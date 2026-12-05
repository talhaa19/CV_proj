import { test, expect } from "@playwright/test";
import { readFileSync, mkdirSync } from "node:fs";
import path from "node:path";

const captures = "artifacts/frontend-polish";
mkdirSync(captures, { recursive: true });

test("desktop upload inputs and both primary actions fit the viewport", async ({
  page,
}) => {
  for (const [width, height] of [
    [1440, 900],
    [1280, 720],
  ]) {
    await page.setViewportSize({ width, height });
    await page.goto("/workspace/new");
    const run = page.getByRole("button", { name: "Run AdaMM analysis" });
    await expect(run).toBeVisible();
    expect(
      await run.evaluate((el) => el.getBoundingClientRect().bottom),
    ).toBeLessThan(height - 20);
    const slots = await page.locator(".uploads .dropzone").all();
    for (const slot of slots)
      expect(
        await slot.evaluate((el) => el.getBoundingClientRect().bottom),
      ).toBeLessThan(height - 20);
    await expect(
      page.getByText("requires all four", { exact: false }),
    ).toHaveCount(0);
    await page.screenshot({
      path: `${captures}/upload-${width}.png`,
      fullPage: true,
    });
  }
});

test("current AdaMM and historical MSD studies filter using persisted methodology", async ({
  page,
}) => {
  const items = [
    {
      id: "current",
      name: "Current fixture study",
      pipeline: "adamm",
      status: "created",
      created_at: "2026-12-05T08:00:00",
    },
    {
      id: "historical",
      name: "Historical fixture study",
      pipeline: "legacy",
      status: "validated",
      created_at: "2026-12-02T08:00:00",
    },
  ];
  await page.route("**/api/v1/studies?*", (r) =>
    r.fulfill({ json: { total: 2, items } }),
  );
  for (const study of items)
    await page.route(`**/api/v1/studies/${study.id}`, (r) =>
      r.fulfill({ json: { ...study, files: [], jobs: [] } }),
    );
  await page.goto("/workspace/studies");
  await expect(page.locator("tbody tr")).toHaveCount(2);
  await page.getByLabel("Filter study methodology").selectOption("adamm");
  await expect(page.locator("tbody tr")).toHaveCount(1);
  await expect(page.locator("tbody tr")).toContainText("Current AdaMM");
  await page.getByLabel("Filter study methodology").selectOption("legacy");
  await expect(page.locator("tbody tr")).toHaveCount(1);
  await expect(page.locator("tbody tr")).toContainText("Historical MSD");
});

test("missing-modality guidance follows actual successful partial validation", async ({
  page,
}) => {
  // Isolated HTTP simulation, not a real inference or backend acceptance claim.
  const cases = JSON.parse(
    readFileSync(
      "../data/manifests/pretreat_metstobrain_masks_manifest.json",
      "utf8",
    ),
  );
  const patient = cases.find(
    (r: { patient_id: string }) => r.patient_id === "BraTS-MET-00090-000",
  );
  await page.route("**/api/v1/studies", (r) =>
    r.fulfill({
      json: {
        id: "partial-fixture",
        name: "Partial validation fixture",
        status: "created",
      },
    }),
  );
  await page.route("**/api/v1/studies/partial-fixture/upload?*", (r) =>
    r.fulfill({ json: { status: "uploaded" } }),
  );
  await page.route("**/api/v1/studies/partial-fixture/validate", (r) =>
    r.fulfill({
      json: { status: "validated", missing_modalities: ["T1", "T1Gd", "T2"] },
    }),
  );
  await page.goto("/workspace/new");
  await page.getByLabel("Study name").fill("Partial validation fixture");
  await page
    .getByLabel("Upload FLAIR", { exact: true })
    .setInputFiles(path.resolve("..", patient.modality_paths.FLAIR));
  await expect(
    page.getByRole("button", { name: "Prepare & validate" }),
  ).toBeEnabled();
  await page.getByRole("button", { name: "Prepare & validate" }).click();
  await expect(page.getByLabel("Missing-modality guidance")).toHaveText(
    "Backend validation accepted FLAIR with T1, T1Gd, T2 missing.",
  );
});

test("prediction previews require provenance and integrate supplied AdaMM assets", async ({
  page,
}) => {
  const hero = JSON.parse(
    readFileSync("public/visual-kit/hero-assets.json", "utf8"),
  );
  const identity = {
    kind: "prediction",
    model_variant: "adamm",
    checkpoint_sha256: "a".repeat(64),
    case_id: "ISOLATED-ASSET-FIXTURE",
    job_id: "isolated-fixture-job",
    provenance_url: "/visual-kit/pretreat/provenance.json",
  };
  await page.route("**/visual-kit/hero-assets.json", (r) =>
    r.fulfill({
      json: {
        ...hero,
        workstation_preview: {
          ...identity,
          image: "/visual-kit/real/workstation-preview.png",
        },
        comparison: {
          ...identity,
          source: "/visual-kit/pretreat/modality-FLAIR.png",
          overlay: "/visual-kit/pretreat/annotation-overlay.png",
        },
      },
    }),
  );
  await page.goto("/");
  await expect(
    page.getByText("AdaMM workstation capture", { exact: true }),
  ).toBeVisible();
  await expect(
    page.getByAltText("Aligned AdaMM prediction overlay"),
  ).toBeVisible();
  await expect(
    page.getByRole("link", { name: "Prediction asset provenance" }),
  ).toBeVisible();
  // Invalid provenance never promotes annotation imagery into prediction imagery.
  await page.route("**/visual-kit/hero-assets.json", (r) =>
    r.fulfill({
      json: { ...hero, comparison: { ...identity, checkpoint_sha256: null } },
    }),
  );
  await page.reload();
  await expect(
    page.getByAltText("Aligned expert annotation overlay"),
  ).toBeVisible();
});
