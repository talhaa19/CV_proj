import { afterEach, expect, it, vi } from "vitest";
import { apiFetch } from "./api-transport";
import { request, post, upload, download } from "./api";
afterEach(() => vi.unstubAllGlobals());

it("uses anonymous Fetch for submission, polling, source, measurements and binary downloads", async () => {
  const mock = vi
    .fn()
    .mockImplementation(
      async () =>
        new Response(JSON.stringify({ job_id: "fixture", status: "queued" })),
    );
  vi.stubGlobal("fetch", mock);
  await post("/studies/fixture/jobs", { mode: "adamm" });
  await request("/studies/fixture", { method: "DELETE" });
  for (const path of [
    "/jobs/fixture",
    "/jobs/fixture/measurements?variant=adamm",
    "/studies/fixture/files/fixture/source",
    "/jobs/fixture/export/nifti",
    "/jobs/fixture/mesh/ED?format=glb",
    "/jobs/fixture/export/json",
  ])
    await apiFetch(path);
  for (const [, init] of mock.mock.calls) {
    expect(new Headers(init.headers).has("X-API-Key")).toBe(false);
    expect(new Headers(init.headers).has("Authorization")).toBe(false);
    expect(init.credentials).toBe("omit");
  }
});
it("uploads multipart data without adding an authentication header or content type", async () => {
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
  await upload("fixture", "T1", new File(["fixture"], "fixture.nii"), () => {});
  expect(headers).toEqual({});
});
it("reports a backend authorization failure as an ordinary retryable error", async () => {
  vi.stubGlobal(
    "fetch",
    vi.fn().mockResolvedValue(new Response("Unauthorized", { status: 401 })),
  );
  await expect(
    download("/jobs/fixture/export/json", "fixture.json"),
  ).rejects.toThrow("HTTP 401");
});
