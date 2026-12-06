export const apiBase = (import.meta.env.VITE_API_BASE || "/api/v1")
  .trim()
  .replace(/\/+$/, "");

// Public demo requests never attach credentials or reuse browser cookies.
export function apiFetch(path: string, init: RequestInit = {}) {
  return fetch(apiBase + path, { ...init, credentials: "omit" });
}
