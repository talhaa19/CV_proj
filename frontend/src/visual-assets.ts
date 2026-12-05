import { useQuery } from "@tanstack/react-query";

interface PredictionPreview {
  kind: "prediction";
  model_variant: "adamm";
  checkpoint_sha256: string;
  case_id: string;
  job_id: string;
  provenance_url: string;
  image?: string;
  source?: string;
  overlay?: string;
}
export interface VisualManifest {
  workstation_preview?: PredictionPreview;
  comparison?: PredictionPreview;
}
const localAsset = (value: unknown) =>
  typeof value === "string" &&
  /^\/visual-kit\/[a-z\d/_\-.]+$/i.test(value) &&
  !value.includes("..");
export function verifiedPreview(
  value: unknown,
  comparison = false,
): PredictionPreview | undefined {
  if (!value || typeof value !== "object") return;
  const asset = value as PredictionPreview;
  if (
    asset.kind !== "prediction" ||
    asset.model_variant !== "adamm" ||
    !/^[a-f\d]{64}$/i.test(asset.checkpoint_sha256) ||
    typeof asset.case_id !== "string" ||
    !asset.case_id.trim() ||
    typeof asset.job_id !== "string" ||
    !asset.job_id.trim() ||
    !localAsset(asset.provenance_url)
  )
    return;
  if (
    comparison
      ? !localAsset(asset.source) || !localAsset(asset.overlay)
      : !localAsset(asset.image)
  )
    return;
  return asset;
}
export function useVisualManifest() {
  return useQuery({
    queryKey: ["visual-asset-manifest"],
    queryFn: async ({ signal }): Promise<VisualManifest> => {
      const response = await fetch("/visual-kit/hero-assets.json", {
        signal,
        cache: "no-cache",
      });
      if (!response.ok) return {};
      const data = await response.json();
      return {
        workstation_preview: verifiedPreview(data.workstation_preview),
        comparison: verifiedPreview(data.comparison, true),
      };
    },
    staleTime: 60000,
    retry: false,
  });
}
