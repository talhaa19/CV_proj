import { describe, it, expect } from "vitest";
import { available, metric, request, ApiError } from "./api";
import { vi, afterEach } from "vitest";
const originalFetch = globalThis.fetch;
afterEach(() => {
  globalThis.fetch = originalFetch;
});
describe("truthful API presentation", () => {
  it("does not equate missing or unavailable with ready", () => {
    expect(available("available")).toBe(true);
    expect(available("unavailable: checkpoint missing")).toBe(false);
    expect(available(undefined)).toBe(false);
  });
  it("preserves zero and undefined metrics distinctly", () => {
    expect(metric(0)).toBe("0");
    expect(metric(null)).toBe("Undefined");
    expect(metric(Infinity)).toBe("∞");
    expect(metric(NaN)).toBe("Undefined");
  });
  it("preserves structured API status and detail", async () => {
    globalThis.fetch = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ detail: "oblique affine" }), {
        status: 422,
      }),
    );
    await expect(request("/test")).rejects.toEqual(
      new ApiError(422, "oblique affine"),
    );
  });
  it("rejects malformed successful responses", async () => {
    globalThis.fetch = vi.fn().mockResolvedValue(new Response("null"));
    await expect(request("/test")).rejects.toThrow("malformed");
  });
  it("rejects malformed generic dashboard dictionaries", async () => {
    globalThis.fetch = vi
      .fn()
      .mockResolvedValue(
        new Response(JSON.stringify({ total_studies: "not a number" })),
      );
    await expect(request("/dashboard")).rejects.toThrow(
      "expected number at total_studies",
    );
  });
});
