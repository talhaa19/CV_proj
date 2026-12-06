import { useQuery } from "@tanstack/react-query";
import { apiBase, apiFetch, accessHeaders, accessStore } from "./api-access";
export { apiFetch } from "./api-access";
export type RecordData = { [key: string]: unknown };
export interface Study {
  id: string;
  name: string;
  status: string;
  created_at: string;
  pipeline?: "adamm" | "legacy" | null;
  files?: { id?: string; modality: string; path: string; sha256?: string }[];
  jobs?: { id: string; mode: string; status: string }[];
}
export interface Job {
  id: string;
  status: string;
  progress: number;
  mode: string;
  error_detail: string | null;
}
export interface Result {
  job_id: string;
  latency_seconds: number;
  device: string;
  missing_modalities: string[];
  model_variant?: string;
  net_voxels?: number;
  ed_voxels?: number;
  et_voxels?: number;
  voxel_counts: Record<string, number>;
  comparison: RecordData | null;
}
export interface Measurement {
  total_volume_mm3: number;
  lesion_count: number;
  lesions: {
    component_index: number;
    volume_mm3: number;
    centroid: number[];
    bbox_min: number[];
    bbox_max: number[];
    physical_dimensions_mm: number[];
  }[];
}
export type Measurements = Record<string, Measurement>;
export const base = apiBase;
export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}
export async function httpError(response: Response): Promise<ApiError> {
  let detail: unknown;
  try {
    const body = JSON.parse(await response.text());
    detail = body?.detail;
  } catch {
    /* Proxies can return HTML, plain text, or an empty body. */
  }
  return new ApiError(
    response.status,
    typeof detail === "string" && detail.trim()
      ? detail
      : `The server could not complete the request (HTTP ${response.status}). Please retry.`,
  );
}
export async function request<T>(
  path: string,
  init: RequestInit = {},
): Promise<T> {
  const response = await apiFetch(path, {
    ...init,
    headers: {
      ...(init.body && !(init.body instanceof FormData)
        ? { "Content-Type": "application/json" }
        : {}),
      ...init.headers,
    },
  });
  if (!response.ok) throw await httpError(response);
  let data: unknown;
  try {
    data = await response.json();
  } catch {
    throw new ApiError(
      response.status,
      "The server returned an unreadable response. Please retry the request.",
    );
  }
  if (data === null || typeof data !== "object")
    throw new Error("The API returned a malformed response.");
  validateResponse(path, data as RecordData, init.method || "GET");
  return data as T;
}
function validateResponse(path: string, data: RecordData, method: string) {
  const route = path.split("?")[0];
  const requireKeys = (
    keys: Record<string, "string" | "number" | "array" | "object">,
  ) => {
    for (const [key, type] of Object.entries(keys)) {
      const value = data[key];
      if (
        type === "array"
          ? !Array.isArray(value)
          : type === "object"
            ? value === null ||
              typeof value !== "object" ||
              Array.isArray(value)
            : typeof value !== type
      )
        throw new Error(
          `Malformed API response for ${route}: expected ${type} at ${key}.`,
        );
    }
  };
  if (route === "/dashboard")
    requireKeys({
      total_studies: "number",
      completed_analyses: "number",
      pending_analyses: "number",
      failed_analyses: "number",
      available_models: "number",
      research_experiment_count: "number",
      total_lesions_detected: "number",
      recent_activity: "array",
    });
  else if (route === "/studies" && method === "GET")
    requireKeys({ total: "number", items: "array" });
  else if (route === "/studies" && method === "POST")
    requireKeys({ id: "string", name: "string", status: "string" });
  else if (/^\/studies\/[^/]+$/.test(route) && method === "GET")
    requireKeys({
      id: "string",
      name: "string",
      status: "string",
      files: "array",
      jobs: "array",
    });
  else if (/^\/studies\/[^/]+\/jobs$/.test(route) && method === "POST")
    requireKeys({ job_id: "string", status: "string" });
  else if (/^\/jobs\/[^/]+$/.test(route))
    requireKeys({
      id: "string",
      status: "string",
      mode: "string",
      progress: "number",
    });
  else if (/\/slices\//.test(route))
    requireKeys({ png_base64: "string", shape: "array" });
  else if (/^\/jobs\/[^/]+\/result$/.test(route))
    requireKeys({
      job_id: "string",
      latency_seconds: "number",
      device: "string",
      missing_modalities: "array",
      voxel_counts: "object",
    });
  else if (/\/measurements$/.test(route)) {
    const regions = /variant=adamm/.test(path)
      ? ["NET", "ED", "ET"]
      : ["WT", "TC", "ET"];
    requireKeys(Object.fromEntries(regions.map((r) => [r, "object" as const])));
    for (const region of regions) {
      const r = data[region] as RecordData;
      if (
        typeof r.total_volume_mm3 !== "number" ||
        typeof r.lesion_count !== "number" ||
        !Array.isArray(r.lesions)
      )
        throw new Error(`Malformed ${region} measurements.`);
    }
  } else if (route === "/system/capabilities")
    requireKeys({
      brain_mri_baseline_inference: "string",
      brain_mri_improved_inference: "string",
      whole_body_pet_ct_inference: "string",
    });
  else if (route === "/research/experiments")
    requireKeys({ total: "number", experiments: "array" });
}
export const post = <T>(path: string, body?: unknown) =>
  request<T>(path, {
    method: "POST",
    body: body === undefined ? undefined : JSON.stringify(body),
  });
export function useApi<T>(
  path: string,
  enabled = true,
  interval: number | false = 30000,
  staleTime = 15000,
) {
  return useQuery<T, Error>({
    queryKey: [path],
    queryFn: ({ signal }) => request<T>(path, { signal }),
    enabled,
    staleTime,
    refetchInterval: (query) => {
      if (/^\/jobs\/[^/?]+$/.test(path)) {
        const status = (query.state.data as Job | undefined)?.status;
        if (status && !["queued", "running"].includes(status)) return false;
      }
      return interval;
    },
    retry: 1,
  });
}
export async function download(path: string, name: string) {
  const response = await apiFetch(path);
  if (!response.ok) throw await httpError(response);
  const url = URL.createObjectURL(await response.blob());
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
export function upload(
  study: string,
  modality: string,
  file: File,
  onProgress: (n: number) => void,
): Promise<void> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open(
      "POST",
      `${base}/studies/${study}/upload?modality=${encodeURIComponent(modality)}`,
    );
    accessHeaders().forEach((value, name) => xhr.setRequestHeader(name, value));
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable)
        onProgress(Math.round((e.loaded / e.total) * 100));
    };
    xhr.onerror = () =>
      reject(new Error("Upload connection lost. Retry the same study."));
    xhr.onload = () => {
      if (xhr.status === 401) accessStore.clear();
      if (xhr.status >= 200 && xhr.status < 300) resolve();
      else {
        try {
          const detail = JSON.parse(xhr.responseText).detail;
          reject(
            new ApiError(
              xhr.status,
              typeof detail === "string"
                ? detail
                : `Upload failed (HTTP ${xhr.status}). Retry the same study.`,
            ),
          );
        } catch {
          reject(
            new ApiError(
              xhr.status,
              `Upload failed (HTTP ${xhr.status}). Retry the same study.`,
            ),
          );
        }
      }
    };
    const body = new FormData();
    body.append("file", file);
    xhr.send(body);
  });
}
export const available = (value: unknown) => value === "available";
export function metric(value: unknown): string {
  if (value === null || value === undefined) return "Undefined";
  if (typeof value === "number")
    return Number.isFinite(value)
      ? value.toLocaleString(undefined, { maximumFractionDigits: 4 })
      : value === Infinity
        ? "∞"
        : value === -Infinity
          ? "−∞"
          : "Undefined";
  return String(value);
}
export const sourceFiles = new Map<string, Record<string, File>>(); // memory only; intentionally cleared on reload
export function retainSourceFiles(job: string, files: Record<string, File>) {
  sourceFiles.delete(job);
  sourceFiles.set(job, files);
  while (sourceFiles.size > 2)
    sourceFiles.delete(sourceFiles.keys().next().value!);
}
