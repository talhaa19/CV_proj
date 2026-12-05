const sequences: Record<string, string> = {
  t1n: "T1",
  t1c: "T1Gd",
  t2w: "T2",
  t2f: "FLAIR",
};
export function checkMriFilename(name: string, assigned: string) {
  const tokens = name
    .toLowerCase()
    .replace(/\.nii(\.gz)?$/, "")
    .split(/[^a-z0-9]+/);
  const recognized = [
    ...new Set(tokens.filter((t) => sequences[t]).map((t) => sequences[t])),
  ];
  if (recognized.length > 1)
    return "Filename contains conflicting MRI sequence labels. Verify the original file before assigning it.";
  if (recognized.length && recognized[0] !== assigned)
    return `Filename identifies ${recognized[0]}, but this slot is ${assigned}. Assign it to ${recognized[0]} instead.`;
  return undefined;
}
