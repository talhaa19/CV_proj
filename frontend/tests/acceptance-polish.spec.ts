import { test, expect } from "@playwright/test";
import { mkdirSync, writeFileSync } from "node:fs";

const folder = "artifacts/acceptance-polish";
const complete = "46ee6cee-1615-4553-bcaa-9f0ae755c24e";
const missing = "0294f5eb-ae2f-4281-a1cd-ede12b6feafa";
mkdirSync(folder, { recursive: true });
test.use({ actionTimeout: 15000 });

test("recognizable filename rejection, primary provenance and score distinctions", async ({
  page,
  request,
}) => {
  const caps = await request.get("/api/v1/system/capabilities");
  expect(caps.ok()).toBe(true);
  expect(caps.headers()["content-type"]).toContain("application/json");
  expect((await caps.json()).adamm_inference).toBe("available");
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/workspace/new");
  for (const [slot, token, detected] of [
    ["T1", "t1c", "T1Gd"],
    ["T1Gd", "t2w", "T2"],
    ["T2", "t2f", "FLAIR"],
    ["FLAIR", "t1n", "T1"],
  ]) {
    await page.getByLabel(`Upload ${slot}`, { exact: true }).setInputFiles({
      name: `patient-${token}.nii.gz`,
      mimeType: "application/gzip",
      buffer: Buffer.from(
        "deliberately not an MRI; must reject name before parsing",
      ),
    });
    await expect(
      page.getByText(
        `Filename identifies ${detected}, but this slot is ${slot}. Assign it to ${detected} instead.`,
      ),
    ).toBeVisible();
  }
  await expect(
    page.getByRole("button", { name: "Run AdaMM analysis" }),
  ).toBeDisabled();
  await page.screenshot({
    path: `${folder}/filename-validation-1440.png`,
    fullPage: true,
  });
  await page.goto("/workspace/system");
  const primary = page.getByRole("region", {
    name: "Primary AdaMM checkpoint",
  });
  await expect(primary).toContainText("200 verified patients");
  await expect(primary).toContainText("2af90debcf4c");
  for (const details of await page.locator(".historical-system").all())
    await expect(details).not.toHaveAttribute("open");
  await page.screenshot({ path: `${folder}/system-1440.png`, fullPage: true });
  await page.setViewportSize({ width: 390, height: 844 });
  await expect
    .poll(() =>
      page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth + 1,
      ),
    )
    .toBe(true);
  await page.screenshot({ path: `${folder}/system-390.png`, fullPage: true });
  await page.goto("/workspace/research");
  await expect(
    page.getByLabel("Checkpoint selection versus final evaluation"),
  ).toContainText("0.1882");
  await expect(
    page.getByLabel("Checkpoint selection versus final evaluation"),
  ).toContainText("0.1805");
  await expect(
    page.getByLabel("Checkpoint selection versus final evaluation"),
  ).toContainText("Neither is the final eight-patient evaluation score");
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.screenshot({
    path: `${folder}/research-1440.png`,
    fullPage: true,
  });
});

test("isolated non-JSON measurements and mesh failures retry successfully against real outputs", async ({
  page,
}) => {
  test.setTimeout(180000);
  await page.setViewportSize({ width: 1440, height: 900 });
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  let failMeasurements = true,
    failMesh = true;
  await page.route(`**/jobs/${complete}/measurements?*`, async (route) => {
    if (failMeasurements) {
      await new Promise((resolve) => setTimeout(resolve, 1200));
      await route.fulfill({
        status: 502,
        contentType: "text/html",
        body: "<html>Bad gateway</html>",
      });
    } else await route.continue();
  });
  await page.route(`**/jobs/${complete}/mesh/ED?*`, (route) =>
    failMesh
      ? route.fulfill({
          status: 503,
          contentType: "text/plain",
          body: "Service unavailable",
        })
      : route.continue(),
  );
  await page.goto(`/workspace/viewer/${complete}`);
  await expect(
    page.getByText("Loading region measurements…", { exact: true }),
  ).toBeVisible();
  await expect(page.locator(".inspector [role=alert]")).toContainText(
    "HTTP 502",
  );
  await expect(page.locator(".mesh-host [role=alert]")).toContainText(
    "HTTP 503",
  );
  await expect(page.locator("body")).not.toContainText(
    /Unexpected token|JSON\.parse|not valid JSON/,
  );
  await expect(
    page.getByRole("button", { name: "GLB", exact: true }),
  ).toBeDisabled();
  await page.screenshot({
    path: `${folder}/retryable-errors-1440.png`,
    fullPage: true,
  });
  failMeasurements = false;
  failMesh = false;
  await page
    .locator(".inspector")
    .getByRole("button", { name: "Retry", exact: true })
    .click();
  await page
    .locator(".mesh-host")
    .getByRole("button", { name: "Retry", exact: true })
    .click();
  await expect(page.locator(".inspector [role=alert]")).toHaveCount(0, {
    timeout: 60000,
  });
  await expect(page.locator(".mesh-state")).toContainText("ED mesh loaded", {
    timeout: 60000,
  });
  await expect(
    page.getByRole("button", { name: "GLB", exact: true }),
  ).toBeEnabled({ timeout: 60000 });
  await expect(page.getByText("Geometry verified:", {exact:false})).toBeVisible({timeout:60000});
  await page.screenshot({path:`${folder}/recovered-workstation-1440.png`,fullPage:true});
  for (const region of ["NET", "ET"]) {
    await page
      .locator(".viewer-toolbar")
      .getByRole("button", { name: region, exact: true })
      .click();
    await expect(page.locator(".mesh-host")).toHaveAttribute(
      "data-visible-regions",
      "",
    );
    await expect(page.locator(".mesh-state")).toContainText(
      `Selected ${region} is empty`,
    );
    await expect(
      page.getByLabel("Show ED mesh", { exact: true }),
    ).not.toBeChecked();
    await expect(
      page.getByRole("button", { name: "GLB", exact: true }),
    ).toBeDisabled();
  }
  await page.screenshot({
    path: `${folder}/empty-ET-1440.png`,
    fullPage: true,
  });
  await page.getByLabel("Show multiple regions", { exact: true }).check();
  await page.getByLabel("Show ED mesh", { exact: true }).check();
  await expect(page.locator(".mesh-host")).toHaveAttribute(
    "data-visible-regions",
    "ED",
  );
  await expect(page.locator(".mesh-state")).toContainText(
    "Other explicitly enabled regions remain visible",
  );
  await expect(page.locator(".mesh-host .canvas-message")).toHaveCount(0);
  await page.screenshot({
    path: `${folder}/intentional-multiple-regions-1440.png`,
    fullPage: true,
  });
  await page.getByLabel("Show multiple regions", { exact: true }).uncheck();
  await expect(page.locator(".mesh-host")).toHaveAttribute(
    "data-visible-regions",
    "",
  );
  await page.getByLabel("Show ED mesh", { exact: true }).check();
  await expect(
    page.getByLabel("Show multiple regions", { exact: true }),
  ).toBeChecked();
  await expect(page.locator(".mesh-host")).toHaveAttribute(
    "data-visible-regions",
    "ED",
  );
  expect(errors).toEqual([]);
});

test("existing complete and missing studies reopen repeatedly with real measurements, sources and meshes", async ({
  page,
  request,
}) => {
  test.setTimeout(300000);
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  const evidence: unknown[] = [];
  const measurementRequests: Record<string, number> = {};
  page.on("request", (request) => {
    for (const id of [complete, missing])
      if (request.url().includes(`/jobs/${id}/measurements?`))
        measurementRequests[id] = (measurementRequests[id] ?? 0) + 1;
  });
  const library = (
    await (await request.get("/api/v1/studies?limit=100&offset=0")).json()
  ).items;
  const details = await Promise.all(
    library.map(async (s: { id: string }) =>
      (await request.get(`/api/v1/studies/${s.id}`)).json(),
    ),
  );
  await page.goto("/workspace/studies");
  for (let round = 0; round < 2; round++)
    for (const id of [complete, missing]) {
      const study = details.find((s: { jobs: { id: string }[] }) =>
        s.jobs.some((j) => j.id === id),
      );
      expect(study).toBeTruthy();
      await page.setViewportSize({ width: 1440, height: 900 });
      await page
        .locator(`a.study-name[href="/workspace/studies/${study.id}"]`)
        .click();
      await page
        .locator(".job-list")
        .getByRole("link")
        .filter({ hasText: id })
        .click();
      await expect(page).toHaveURL(`/workspace/viewer/${id}`);
      await expect(
        page.getByText("Geometry verified:", { exact: false }),
      ).toBeVisible({ timeout: 60000 });
      await expect(
        page.getByText("Source SHA-256 identity verified.", { exact: false }),
      ).toBeVisible();
      await expect(page.locator(".mesh-state")).toContainText(
        "ED mesh loaded",
        { timeout: 60000 },
      );
      await expect(page.locator(".inspector")).toContainText(
        "Measurements loaded",
        { timeout: 60000 },
      );
      const result = await (
        await request.get(`/api/v1/jobs/${id}/result`)
      ).json();
      expect(result.missing_modalities).toEqual(id === missing ? ["T1Gd"] : []);
      expect(result.voxel_counts).toEqual({
        NET: 0,
        ED: id === missing ? 32381 : 28335,
        ET: 0,
      });
      if (id === missing)
        await expect(
          page
            .getByLabel("Source MRI modality")
            .locator('option[value="T1Gd"], option')
            .filter({ hasText: /^T1Gd$/ }),
        ).toBeDisabled();
      await page.screenshot({
        path: `${folder}/${id === missing ? "missing" : "complete"}-reopened-${round + 1}.png`,
        fullPage: true,
      });
      evidence.push({
        round: round + 1,
        job: id,
        study: study.id,
        voxel_counts: result.voxel_counts,
        missing_modalities: result.missing_modalities,
        geometry: "verified",
        source_sha256: "verified",
      });
      await page
        .getByRole("navigation", { name: "Workspace navigation" })
        .getByRole("link", { name: "Studies", exact: true })
        .click();
    }
  expect(errors).toEqual([]);
  expect(measurementRequests).toEqual({ [complete]: 1, [missing]: 1 });
  writeFileSync(
    `${folder}/reopening-evidence.json`,
    JSON.stringify(
      { newInference: false, errors, measurementRequests, evidence },
      null,
      2,
    ),
  );
});
