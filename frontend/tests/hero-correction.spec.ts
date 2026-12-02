import { test, expect } from "@playwright/test";

test("hero separates on entry, pauses for input, resumes bounded yaw and remains framed", async ({
  page,
}) => {
  await page.goto("/");
  const canvas = page.locator(".slice-stack-stage canvas");
  await expect(canvas).toHaveAttribute("data-rendered", "true");
  const initial = Number(await canvas.getAttribute("data-spread"));
  expect(initial).toBeLessThan(0.48);
  await expect(canvas).toHaveAttribute("data-motion", "idle");
  expect(Number(await canvas.getAttribute("data-spread"))).toBeCloseTo(0.48, 3);
  await canvas.press("ArrowRight");
  await expect(canvas).toHaveAttribute("data-motion", "paused");
  const still = await canvas.getAttribute("data-yaw");
  await page.waitForTimeout(400);
  expect(await canvas.getAttribute("data-yaw")).toBe(still);
  await expect(canvas).toHaveAttribute("data-motion", "idle", {
    timeout: 10000,
  });
  const resumed = Number(await canvas.getAttribute("data-yaw"));
  await page.waitForTimeout(900);
  const later = Number(await canvas.getAttribute("data-yaw"));
  expect(Math.abs(later - resumed)).toBeGreaterThan(0.0001);
  expect(Math.abs(later - Number(still))).toBeLessThan(0.08);
  await page.getByLabel("Hero slice separation").fill(".60");
  for (let i = 0; i < 20; i++) await canvas.press("ArrowLeft");
  for (let i = 0; i < 20; i++) await canvas.press("ArrowUp");
  for (let i = 0; i < 6; i++) await canvas.press("+");
  await page.waitForTimeout(150);
  const bounds = await canvas.evaluate((node) =>
    JSON.parse(node.dataset.bounds!),
  );
  expect(bounds.every((extent: number) => extent < 0.92)).toBe(true);
  await page.getByRole("button", { name: "Reset view", exact: true }).click();
  await expect(page.getByLabel("Hero slice separation")).toHaveValue("0.48");
});
