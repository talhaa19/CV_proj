export const apiBase = (import.meta.env.VITE_API_BASE || "/api/v1")
  .trim()
  .replace(/\/+$/, "");
let key = "";
let required =
  /^https?:\/\//.test(apiBase) &&
  (typeof location === "undefined" ||
    new URL(apiBase).origin !== location.origin);
let revision = 0;
const listeners = new Set<() => void>();
function notify() {
  revision++;
  listeners.forEach((listener) => listener());
}
export const accessStore = {
  subscribe(listener: () => void) {
    listeners.add(listener);
    return () => {
      listeners.delete(listener);
    };
  },
  snapshot: () => revision,
  required: () => required,
  active: () => !!key,
  accept(value: string) {
    key = value;
    required = false;
    notify();
  },
  clear() {
    key = "";
    required = true;
    notify();
  },
};
export function accessHeaders(init?: HeadersInit) {
  const headers = new Headers(init);
  if (key) headers.set("X-API-Key", key);
  return headers;
}
export async function apiFetch(path: string, init: RequestInit = {}) {
  const response = await fetch(apiBase + path, {
    ...init,
    headers: accessHeaders(init.headers),
    credentials: "omit",
    redirect: "error",
  });
  if (response.status === 401) accessStore.clear();
  return response;
}
