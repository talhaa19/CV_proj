import { useState, useSyncExternalStore, type ReactNode } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { apiBase, accessStore } from "./api-access";
import { sourceFiles } from "./api";

export default function DemoAccess({ children }: { children: ReactNode }) {
  useSyncExternalStore(accessStore.subscribe, accessStore.snapshot);
  const client = useQueryClient();
  const [value, setValue] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  if (!accessStore.required())
    return (
      <>
        {children}
        {accessStore.active() && (
          <button
            className="demo-lock"
            onClick={() => {
              accessStore.clear();
              void client.cancelQueries();
              client.clear();
              sourceFiles.clear();
            }}
          >
            Lock demo
          </button>
        )}
      </>
    );
  return (
    <main className="demo-access">
      <section className="panel">
        <p className="eyebrow">ONCOSCOPE 3D · RESEARCH DEMO</p>
        <h1>Research demo access</h1>
        <p>
          Enter the access key supplied by the research team. No account is
          required.
        </p>
        <form
          onSubmit={async (event) => {
            event.preventDefault();
            setBusy(true);
            setError("");
            try {
              const response = await fetch(`${apiBase}/system/capabilities`, {
                headers: { "X-API-Key": value.trim() },
                credentials: "omit",
                redirect: "error",
              });
              if (response.status === 401 || response.status === 403)
                throw Error(
                  "Access key was not accepted. Check the key and retry.",
                );
              if (!response.ok)
                throw Error(
                  `Demo backend unavailable (HTTP ${response.status}). Please retry.`,
                );
              let body;
              try {
                body = await response.json();
              } catch {
                throw Error(
                  "The backend returned an unreadable response. Check the API address and retry.",
                );
              }
              if (!body || typeof body.adamm_inference !== "string")
                throw Error(
                  "The API address did not return research capabilities. Check the deployment configuration.",
                );
              await client.cancelQueries();
              client.clear();
              sourceFiles.clear();
              accessStore.accept(value.trim());
              setValue("");
            } catch (failure) {
              setError(
                failure instanceof TypeError
                  ? "Cannot reach the demo API. Check the connection and backend CORS/preflight configuration, then retry."
                  : failure instanceof Error
                    ? failure.message
                    : "Demo access failed. Please retry.",
              );
            } finally {
              setBusy(false);
            }
          }}
        >
          <label className="field">
            Research demo access key
            <input
              type="password"
              autoComplete="off"
              value={value}
              disabled={busy}
              onChange={(event) => setValue(event.target.value)}
            />
          </label>
          {error && <p role="alert">{error}</p>}
          <button className="primary" disabled={busy || !value.trim()}>
            {busy ? "Checking access…" : "Unlock research demo"}
          </button>
        </form>
        <p className="muted">
          The key stays in this tab’s memory and is cleared on reload or
          locking. It is never saved to browser storage.
        </p>
      </section>
    </main>
  );
}
