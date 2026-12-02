import { test, expect } from "@playwright/test";
// Isolated API fixtures, never imported by the running application.
test("empty study list and pending research are honest states", async ({
  page,
}) => {
  await page.route("**/api/v1/studies?*", (r) =>
    r.fulfill({ json: { total: 0, items: [] } }),
  );
  await page.goto("/workspace/studies");
  await expect(
    page.getByRole("heading", { name: "No studies to display" }),
  ).toBeVisible();
  await page.route("**/api/v1/research/robustness-results", (r) =>
    r.fulfill({
      json: {
        status: "not_available",
        detail: "Evaluation not yet registered",
      },
    }),
  );
  await page.goto("/workspace/research");
  await expect(
    page.getByRole("heading", { name: "Evaluation pending" }),
  ).toBeVisible();
});
test("failed inference displays exact backend error", async ({ page }) => {
  await page.route("**/api/v1/jobs/failed-fixture", (r) =>
    r.fulfill({
      json: {
        id: "failed-fixture",
        status: "failed",
        mode: "baseline",
        progress: 0.1,
        error_detail: "Unsupported fixture geometry",
      },
    }),
  );
  await page.goto("/workspace/viewer/failed-fixture");
  await expect(page.getByRole("alert")).toHaveText(
    "Unsupported fixture geometry",
  );
});
