import type { Measurement } from "./api";
export function nativeVoxelToMm(
  voxel: number[],
  affine: number[][],
): [number, number, number] {
  return affine
    .slice(0, 3)
    .map(
      (row) =>
        row[3] +
        row
          .slice(0, 3)
          .reduce((sum, value, axis) => sum + value * voxel[axis], 0),
    ) as [number, number, number];
}
export function sameGrid(
  a: { dims: number[]; affine: number[][] },
  b: { dims: number[]; affine: number[][] },
) {
  return (
    a.dims.slice(1, 4).every((v, i) => v === b.dims[i + 1]) &&
    a.affine.every((row, i) =>
      row.every((v, j) => Math.abs(v - b.affine[i][j]) < 0.001),
    )
  );
}
export function dominantCentroid(lesions: Measurement["lesions"]) {
  if (!lesions.length) return null;
  return lesions
    .reduce((a, b) => (a.volume_mm3 > b.volume_mm3 ? a : b))
    .centroid.map(Math.round);
}
