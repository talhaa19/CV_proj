// Screenshot tour of the OncoScope 3D workstation for the report and slides.
//
// Runs against the isolated portable demo (http://127.0.0.1:8765, its own
// demo database), never the deployed backend. Uploads the bundled demo
// sample BraTS-MET-00090-000 twice (complete input, then without T1Gd),
// waits for each AdaMM job and captures the pages named in the defense
// directive. Usage (Playwright from the frontend's node_modules):
//
//   node capture_app.js <demo bundle dir> <output dir>
const path = require("path");
const fs = require("fs");
const { chromium } = require(path.resolve(__dirname, "../../../frontend/node_modules/playwright"));

const BASE = "http://127.0.0.1:8765";
const [bundle, outDir] = process.argv.slice(2);
const sample = path.join(bundle, "demo_samples", "BraTS-MET-00090-000");
const files = {
  T1: "BraTS-MET-00090-000-t1n.nii.gz",
  T1Gd: "BraTS-MET-00090-000-t1c.nii.gz",
  T2: "BraTS-MET-00090-000-t2w.nii.gz",
  FLAIR: "BraTS-MET-00090-000-t2f.nii.gz",
};
const log = [];
const note = (msg) => { console.log(msg); log.push(msg); };

async function shot(page, name, opts = {}) {
  await page.screenshot({ path: path.join(outDir, `${name}.png`), ...opts });
  note(`saved ${name}.png (${page.url()})`);
}

async function settle(page, ms = 2500) {
  await page.waitForLoadState("networkidle").catch(() => {});
  await page.waitForTimeout(ms);
}

async function waitForJob(page, jobId) {
  const started = Date.now();
  for (;;) {
    const job = await page.evaluate(async (id) => {
      const r = await fetch(`/api/v1/jobs/${id}`);
      return r.ok ? r.json() : { status: `http ${r.status}` };
    }, jobId);
    if (["completed", "failed", "error"].includes(job.status)) {
      note(`job ${jobId}: ${job.status} after ${((Date.now() - started) / 1000).toFixed(1)} s`);
      return job;
    }
    if (Date.now() - started > 240000) throw new Error(`job ${jobId} still ${job.status}`);
    await page.waitForTimeout(2000);
  }
}

async function upload(page, name, modalities) {
  await page.goto(`${BASE}/workspace/new`);
  await settle(page);
  await page.getByPlaceholder("Research study 01").fill(name);
  for (const m of modalities) {
    await page.locator(`input[aria-label="Upload ${m}"]`).setInputFiles(path.join(sample, files[m]));
  }
  await page.waitForFunction((n) => document.querySelectorAll(".dropzone.has-file").length === n,
    modalities.length, { timeout: 60000 });
  await page.waitForTimeout(2500);
}

async function runJob(page) {
  await page.getByRole("button", { name: "Run AdaMM analysis" }).click();
  await page.waitForURL(/\/workspace\/viewer\//, { timeout: 120000 });
  const jobId = page.url().split("/viewer/")[1].split(/[?#]/)[0];
  note(`submitted job ${jobId}`);
  return jobId;
}

(async () => {
  fs.mkdirSync(outDir, { recursive: true });
  const browser = await chromium.launch({ args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1.25 });
  page.on("pageerror", (e) => note(`pageerror: ${e.message}`));
  // PART=2 resumes after the complete-input job (used once, when the first run
  // stopped at the optional expand-MRI step).
  if (process.env.PART !== "2") await partOne(page);
  await partTwo(page);
  fs.writeFileSync(path.join(outDir, `capture_log${process.env.PART === "2" ? "_part2" : ""}.txt`),
    log.join("\n") + "\n");
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });

async function partOne(page) {
  await page.goto(BASE + "/");
  await settle(page, 4000);
  await shot(page, "app_01_home");

  await page.goto(`${BASE}/workspace`);
  await settle(page);
  await shot(page, "app_02_dashboard");

  await upload(page, "Demo 00090 complete", ["T1", "T1Gd", "T2", "FLAIR"]);
  await shot(page, "app_03_upload_complete");
  const job1 = await runJob(page);
  await shot(page, "app_04_inference_running");
  await waitForJob(page, job1);
  await page.reload();
  await settle(page, 9000);
  await shot(page, "app_05_viewer_complete");
  await shot(page, "app_05_viewer_complete_full", { fullPage: true });
  const expand3d = page.locator('[aria-label="Expand 3D"]');
  if (await expand3d.count()) {
    await expand3d.first().click();
    await page.waitForTimeout(6000);
    await shot(page, "app_06_3d_reconstruction");
    await page.keyboard.press("Escape");
    await page.waitForTimeout(1500);
  } else {
    note("no Expand 3D control found");
  }
}

async function partTwo(page) {
  await upload(page, "Demo 00090 without T1Gd", ["T1", "T2", "FLAIR"]);
  await shot(page, "app_08_upload_missing_t1gd");
  const job2 = await runJob(page);
  await waitForJob(page, job2);
  await page.reload();
  await settle(page, 9000);
  await shot(page, "app_09_viewer_missing_t1gd");

  for (const [route, name] of [["research", "app_10_research"], ["experiments", "app_11_experiments"],
                               ["system", "app_12_system"], ["studies", "app_13_studies"]]) {
    await page.goto(`${BASE}/workspace/${route}`);
    await settle(page, 3500);
    await shot(page, name);
    await shot(page, `${name}_full`, { fullPage: true });
  }
}
