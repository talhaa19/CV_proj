import { afterEach, expect, it, vi } from "vitest";
import { accessStore, apiFetch } from "./api-access";
import { request, post, upload, download } from "./api";
afterEach(() => {
  accessStore.clear();
  vi.unstubAllGlobals();
});
const fixtureKey = "isolated-transport-test-credential"; // Not a deployment credential.
it("authenticates JSON, polling, binary/source/mesh and export requests without URLs or cookies", async () => {
  const mock = vi
    .fn()
    .mockImplementation(
      async () =>
        new Response(
          JSON.stringify({
            job_id: "fixture",
            status: "queued",
            brain_mri_baseline_inference: "unavailable",
            brain_mri_improved_inference: "unavailable",
            whole_body_pet_ct_inference: "unavailable",
          }),
        ),
    );
  vi.stubGlobal("fetch", mock);
  accessStore.accept(fixtureKey);
  await request("/system/capabilities");
  await post("/studies/fixture/jobs", { mode: "adamm" });
  for (const path of [
    "/jobs/fixture",
    "/jobs/fixture/measurements?variant=adamm",
    "/studies/fixture/files/fixture/source",
    "/jobs/fixture/export/nifti",
    "/jobs/fixture/mesh/ED?format=glb",
    "/jobs/fixture/export/json",
  ])
    await apiFetch(path);
  for (const [url, init] of mock.mock.calls) {
    expect(url).not.toContain(fixtureKey);
    expect(new Headers(init.headers).get("X-API-Key")).toBe(fixtureKey);
    expect(init.credentials).toBe("omit");
    expect(init.redirect).toBe("error");
  }
});
it("adds the key to multipart XHR without forcing a content type", async () => {
  const headers: Record<string, string> = {};
  vi.stubGlobal(
    "XMLHttpRequest",
    class {
      status = 201;
      upload = {};
      onload = () => {};
      open() {}
      setRequestHeader(name: string, value: string) {
        headers[name.toLowerCase()] = value;
      }
      send(body: unknown) {
        expect(body).toBeInstanceOf(FormData);
        this.onload();
      }
    },
  );
  accessStore.accept(fixtureKey);
  await upload("fixture", "T1", new File(["fixture"], "fixture.nii"), () => {});
  expect(headers["x-api-key"]).toBe(fixtureKey);
  expect(headers["content-type"]).toBeUndefined();
});
it("expires rejected access and keeps download failures retryable", async () => {
  accessStore.accept(fixtureKey);
  vi.stubGlobal(
    "fetch",
    vi.fn().mockResolvedValue(new Response("Unauthorized", { status: 401 })),
  );
  await expect(
    download("/jobs/fixture/export/json", "fixture.json"),
  ).rejects.toThrow("HTTP 401");
  expect(accessStore.active()).toBe(false);
  expect(accessStore.required()).toBe(true);
  await apiFetch("/system/capabilities");
  const fetchMock = vi.mocked(fetch);
  expect(
    new Headers(fetchMock.mock.calls[1][1]?.headers).has("X-API-Key"),
  ).toBe(false);
});
