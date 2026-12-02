import provenance from "../public/visual-kit/real/provenance.json";
export const sourceIdentities = new Map<string, Record<string, string>>();
export const demo = provenance;
export async function fileHash(file: File) {
  const digest = await crypto.subtle.digest(
    "SHA-256",
    await file.arrayBuffer(),
  );
  return Array.from(new Uint8Array(digest), (b) =>
    b.toString(16).padStart(2, "0"),
  ).join("");
}
export function expectedHash(job: string, modality: string) {
  const known = sourceIdentities.get(job);
  const curated = demo.verified_jobs as Record<
    string,
    { source_sha256: string }
  >;
  return known?.["4D"] || known?.[modality] || curated[job]?.source_sha256;
}
