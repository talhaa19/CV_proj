import { defineConfig } from "@playwright/test";
export default defineConfig({
  testDir: "./tests",
  timeout: 240000,
  expect: { timeout: 15000 },
  workers: 1,
  use: {
    baseURL: process.env.ONCOSCOPE_TEST_BASE_URL || "http://127.0.0.1:5173",
    browserName: "chromium",
    launchOptions: {
      args: [
        "--use-gl=angle",
        "--use-angle=swiftshader",
        "--enable-unsafe-swiftshader",
      ],
    },
    screenshot: "only-on-failure",
  },
  reporter: [["list"], ["html", { open: "never" }]],
});
