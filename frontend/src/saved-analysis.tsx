import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { available, post, request, useApi, type RecordData } from "./api";
import { ErrorBox } from "./ui";

export default function SavedAnalysis({ id }: { id: string }) {
  const caps = useApi<RecordData>("/system/capabilities");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>();
  const nav = useNavigate();
  const submit = async () => {
    setBusy(true);
    setError(undefined);
    try {
      const live = await request<RecordData>("/system/capabilities");
      if (!available(live.adamm_inference))
        throw Error(
          "AdaMM checkpoint unavailable. Saved uploads are preserved.",
        );
      const validation = await post<{
        status: string;
        missing_modalities: string[];
      }>(`/studies/${id}/validate`);
      if (validation.status !== "validated")
        throw Error(
          `The backend rejected this modality combination. Missing: ${validation.missing_modalities.join(", ")}. Add the missing modalities before analysis.`,
        );
      const job = await post<{ job_id: string }>(`/studies/${id}/jobs`, {
        mode: "adamm",
      });
      nav(`/workspace/viewer/${job.job_id}`);
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  };
  return (
    <div>
      <button
        className="primary"
        disabled={busy || !available(caps.data?.adamm_inference)}
        onClick={() => void submit()}
      >
        {busy ? "Validating…" : "Analyze saved AdaMM study"}
      </button>
      <p className="muted">
        Uses the saved modalities. Enabled automatically when an AdaMM
        checkpoint is registered.
      </p>
      {!!error && <ErrorBox error={error} />}
    </div>
  );
}
