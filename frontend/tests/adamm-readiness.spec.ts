import { test, expect } from "@playwright/test";
import { readFileSync, mkdirSync } from "node:fs";
import path from "node:path";

const root = path.resolve("..");
const cases = JSON.parse(
  readFileSync(
    path.join(root, "data/manifests/pretreat_metstobrain_masks_manifest.json"),
    "utf8",
  ),
);
const patient = cases.find(
  (r: { patient_id: string }) => r.patient_id === "BraTS-MET-00090-000",
);
const screenshots = path.resolve("artifacts/final-adamm");
mkdirSync(screenshots, { recursive: true });

test("isolated corrected experiment renders supplied histories and disjoint region metrics", async ({
  page,
}) => {
  await page.route("**/api/v1/research/experiments?*", (r) =>
    r.fulfill({
      json: {
        total: 2,
        experiments: [
          {
            id: "corrected",
            name: "AdaMM corrected student",
            description: "Isolated API fixture",
          },
          {
            id: "archived",
            name: "AdaMM legacy defective student",
            description: "Archived",
          },
        ],
      },
    }),
  );
  await page.route("**/api/v1/research/experiments/corrected/results", (r) =>
    r.fulfill({
      json: {
        results: {
          dataset: "ISOLATED TEST FIXTURE",
          teacher_history: [
            { epoch: 0, val_loss: 2 },
            { epoch: 1, val_loss: 1 },
          ],
          corrected_student_history: [
            { epoch: 0, val_loss: 3 },
            { epoch: 1, val_loss: 2 },
          ],
          rows: [
            {
              patient: "isolated-patient",
              condition: "T1_only",
              model: "corrected student fixture",
              NET_dice: 0,
              ED_dice: null,
              ET_dice: 0.1,
              NET_precision: 0.2,
              lesion_NET_precision: 0.3,
            },
          ],
        },
      },
    }),
  );
  await page.goto("/workspace/research");
  await expect(
    page.getByRole("combobox", { name: "AdaMM experiment" }),
  ).toHaveValue("corrected");
  await page.getByText("Supplied training histories", { exact: true }).click();
  await expect(
    page.getByText("teacher_history · val_loss", { exact: false }),
  ).toBeVisible();
  await expect(
    page.getByText("corrected_student_history · val_loss", { exact: false }),
  ).toBeVisible();
  await page
    .locator(".adamm-evidence")
    .getByText("Inspect patient-level measurements", { exact: false })
    .click();
  await expect(
    page.getByRole("columnheader", { name: "NET dice", exact: true }),
  ).toBeVisible();
  await expect(
    page.getByRole("cell", { name: "isolated-patient", exact: true }),
  ).toBeVisible();
  await page.screenshot({
    path: path.join(screenshots, "isolated-chart-fixture-NOT-results.png"),
    fullPage: true,
  });
});

test("live pages at submission viewports have no overflow or page errors", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  for (const [width, height] of [
    [1920, 1080],
    [1440, 900],
    [1280, 720],
    [390, 844],
  ]) {
    await page.setViewportSize({ width, height });
    for (const [name, route] of [
      ["landing", "/"],
      ["overview", "/workspace"],
      ["upload", "/workspace/new"],
      ["studies", "/workspace/studies"],
      ["research", "/workspace/research"],
      ["experiments", "/workspace/experiments"],
      ["system", "/workspace/system"],
    ]) {
      await page.goto(route);
      await expect(page.locator("h1")).toBeVisible();
      await expect
        .poll(() =>
          page.evaluate(
            () => document.documentElement.scrollWidth <= innerWidth + 1,
          ),
        )
        .toBe(true);
      await page.screenshot({
        path: path.join(screenshots, `${name}-${width}.png`),
        fullPage: true,
      });
    }
  }
  expect(errors).toEqual([]);
});

test("real validation MRI uploads prepare partial then complete AdaMM study without inference", async ({
  page,
  request,
}) => {
  let study = "";
  page.on("response", async (r) => {
    if (
      r.url().endsWith("/api/v1/studies") &&
      r.request().method() === "POST" &&
      r.ok()
    )
      study = (await r.json()).id;
  });
  let jobs = 0;
  page.on("request", (r) => {
    if (/\/studies\/[^/]+\/jobs$/.test(r.url())) jobs++;
  });
  try {
    await page.goto("/workspace/new");
    await page
      .getByLabel("Study name")
      .fill("Frontend AdaMM verification - disposable");
    await expect(
      page.getByRole("button", { name: "Prepare & validate" }),
    ).toBeDisabled();
    await page
      .getByLabel("Upload FLAIR", { exact: true })
      .setInputFiles(path.join(root, patient.modality_paths.FLAIR));
    await expect(
      page.getByRole("button", { name: "Prepare & validate" }),
    ).toBeEnabled();
    await page.getByRole("button", { name: "Prepare & validate" }).click();
    await expect(
      page.getByRole("status").filter({ hasText: "Uploads saved" }),
    ).toBeVisible();
    await page.getByRole("link", { name: "Open saved study" }).click();
    await page
      .getByRole("link", { name: "Add or replace MRI modalities" })
      .click();
    await expect(page.getByText("FLAIR · Saved on backend")).toBeVisible();
    for (const m of ["T1", "T1Gd", "T2"])
      await page
        .getByLabel(`Upload ${m}`, { exact: true })
        .setInputFiles(path.join(root, patient.modality_paths[m]));
    await expect(
      page.getByRole("button", { name: "Prepare & validate" }),
    ).toBeEnabled();
    await page.getByRole("button", { name: "Prepare & validate" }).click();
    await expect(
      page
        .getByRole("status")
        .filter({ hasText: "Study prepared and validated" }),
    ).toBeVisible();
    await expect(
      page.getByRole("button", { name: "Run AdaMM analysis" }),
    ).toBeDisabled();
    expect(jobs).toBe(0);
    await page.screenshot({
      path: path.join(screenshots, "real-uploads-validated.png"),
      fullPage: true,
    });
  } finally {
    if (study)
      expect(
        (
          await request.delete(`http://127.0.0.1:8000/api/v1/studies/${study}`)
        ).ok(),
      ).toBe(true);
  }
});

test("isolated readiness transition enables AdaMM submission and preserves exact pipeline and mode", async ({
  page,
}) => {
  // API simulation verifies the future ready/partial-input contract; it is not model evidence.
  await page.clock.install();
  let ready = false;
  await page.route("**/api/v1/system/capabilities", (r) =>
    r.fulfill({
      json: {
        adamm_inference: ready ? "available" : "unavailable: no checkpoint",
        brain_mri_baseline_inference: "unavailable",
        brain_mri_improved_inference: "unavailable",
        whole_body_pet_ct_inference: "unavailable",
      },
    }),
  );
  await page.route("**/api/v1/studies", async (r) => {
    expect(r.request().postDataJSON()).toEqual({
      name: "Isolated AdaMM fixture",
      pipeline: "adamm",
    });
    await r.fulfill({
      json: {
        id: "fixture",
        name: "Isolated AdaMM fixture",
        status: "created",
      },
    });
  });
  await page.route("**/api/v1/studies/fixture/upload?*", (r) =>
    r.fulfill({ json: { status: "uploaded" } }),
  );
  await page.route("**/api/v1/studies/fixture/validate", (r) =>
    r.fulfill({
      json: { status: "validated", missing_modalities: ["T1", "T1Gd", "T2"] },
    }),
  );
  await page.route("**/api/v1/studies/fixture/jobs", async (r) => {
    expect(r.request().postDataJSON()).toEqual({ mode: "adamm" });
    await r.fulfill({ json: { job_id: "fixture-job", status: "queued" } });
  });
  await page.route("**/api/v1/jobs/fixture-job", (r) =>
    r.fulfill({
      json: { id: "fixture-job", status: "queued", progress: 0, mode: "adamm" },
    }),
  );
  await page.goto("/workspace/new");
  await page.getByLabel("Study name").fill("Isolated AdaMM fixture");
  await page
    .getByLabel("Upload FLAIR", { exact: true })
    .setInputFiles(path.join(root, patient.modality_paths.FLAIR));
  await expect(
    page.getByRole("button", { name: "Prepare & validate" }),
  ).toBeEnabled();
  await expect(
    page.getByRole("button", { name: "Run AdaMM analysis" }),
  ).toBeDisabled();
  ready = true;
  await page.clock.runFor(31000);
  await expect(
    page.getByRole("button", { name: "Run AdaMM analysis" }),
  ).toBeEnabled();
  await page.getByRole("button", { name: "Run AdaMM analysis" }).click();
  await expect(page).toHaveURL(/viewer\/fixture-job/);
});

test("AdaMM viewer requests NET/ED/ET with honest variant and empty-region handling", async ({
  page,
}) => {
  const region = { total_volume_mm3: 0, lesion_count: 0, lesions: [] };
  await page.route("**/api/v1/jobs/adamm-fixture", (r) =>
    r.fulfill({
      json: {
        id: "adamm-fixture",
        mode: "adamm",
        status: "completed",
        progress: 1,
      },
    }),
  );
  await page.route("**/api/v1/jobs/adamm-fixture/result", (r) =>
    r.fulfill({
      json: {
        job_id: "adamm-fixture",
        model_variant: "adamm",
        device: "cpu",
        latency_seconds: 1,
        missing_modalities: [],
        voxel_counts: {},
        comparison: null,
      },
    }),
  );
  await page.route("**/api/v1/jobs/adamm-fixture/measurements?*", (r) => {
    expect(new URL(r.request().url()).searchParams.get("variant")).toBe(
      "adamm",
    );
    return r.fulfill({ json: { NET: region, ED: region, ET: region } });
  });
  await page.route("**/api/v1/jobs/adamm-fixture/mesh/**", (r) =>
    r.fulfill({
      status: 404,
      json: { detail: "region has no segmented voxels - nothing to mesh" },
    }),
  );
  await page.route("**/api/v1/jobs/adamm-fixture/export/nifti", (r) =>
    r.fulfill({
      status: 404,
      json: { detail: "isolated fixture has no volume" },
    }),
  );
  await page.route("**/api/v1/jobs/adamm-fixture/slices/**", (r) => {
    expect(new URL(r.request().url()).searchParams.get("variant")).toBe(
      "adamm",
    );
    return r.fulfill({ json: { png_base64: "", shape: [1, 1] } });
  });
  await page.goto("/workspace/viewer/adamm-fixture");
  await expect(
    page.getByText("Disjoint NET / ED / ET classes.", { exact: false }),
  ).toBeVisible();
  await expect(
    page.getByRole("button", { name: "NET Necrotic tumor core" }),
  ).toBeVisible();
  await expect(page.getByRole("button", { name: "ED Edema" })).toBeVisible();
  await expect(
    page.getByRole("button", { name: "GLB", exact: true }),
  ).toBeDisabled();
  await expect(page.getByRole("link", { name: "Compare models" })).toHaveCount(
    0,
  );
});

test("WebGL disabled and reduced motion keep real static annotation visible", async ({
  page,
}) => {
  await page.addInitScript(() => {
    const original = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = function (
      kind: string,
      ...args: unknown[]
    ) {
      if (/webgl/.test(kind)) return null;
      return Reflect.apply(original, this, [kind, ...args]);
    } as typeof original;
  });
  await page.goto("/");
  await expect(page.getByText("Static MRI · WebGL unavailable")).toBeVisible();
  await expect(page.locator(".hero-real-fallback")).toBeVisible();
  await page.emulateMedia({ reducedMotion: "reduce" });
  await expect(page.getByText("Static MRI · reduced motion")).toBeVisible();
});

test("live historical workstation retains controls, exports and mask-only truth at all viewports", async ({
  page,
  request,
}) => {
  const demo = JSON.parse(
    readFileSync("public/visual-kit/real/provenance.json", "utf8"),
  );
  await page.goto(`/workspace/viewer/${demo.job_id}`);
  await expect(
    page.getByRole("heading", { name: "Region measurements" }),
  ).toBeVisible();
  await expect(
    page.getByText("Historical source retrieval is unavailable.", {
      exact: false,
    }),
  ).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Focus Tumor", exact: true }),
  ).toBeEnabled();
  await page.getByRole("button", { name: "Focus Tumor", exact: true }).click();
  for (const [width, height] of [
    [1920, 1080],
    [1440, 900],
    [1280, 720],
    [390, 844],
  ]) {
    await page.setViewportSize({ width, height });
    await expect
      .poll(() =>
        page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth + 1,
        ),
      )
      .toBe(true);
    await page.screenshot({
      path: path.join(screenshots, `workstation-${width}.png`),
      fullPage: true,
    });
  }
  for (const resource of [
    "export/nifti",
    "export/json",
    "mesh/WT?format=glb&variant=improved",
  ])
    expect(
      (
        await request.get(
          `http://127.0.0.1:8000/api/v1/jobs/${demo.job_id}/${resource}`,
        )
      ).ok(),
    ).toBe(true);
  await page.getByRole("button", { name: "3d", exact: true }).click();
  await page.getByRole("button", { name: "Expand 3D", exact: true }).click();
  await expect(page.locator(".mesh-viewport.expanded")).toBeVisible();
});
