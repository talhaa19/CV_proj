import { describe, it, expect } from "vitest";
import { nativeVoxelToMm, sameGrid, dominantCentroid } from "./geometry";
import { collectRows } from "./evidence";
import { regionsFor } from "./methodology";
import { findHistories } from "./training-history";
import { fileHash } from "./identity";
import { sourceFiles, retainSourceFiles } from "./api";
import type { Measurement } from "./api";
describe("scientific visualization contracts", () => {
  it("keeps disjoint AdaMM and historical composite conventions distinct", () => {
    expect(regionsFor("adamm")).toEqual(["NET", "ED", "ET"]);
    expect(regionsFor("legacy")).toEqual(["WT", "TC", "ET"]);
    expect(
      collectRows({
        model: "student",
        rows: [{ NET_dice: 0, ED_dice: null, lesion_NET_precision: 0.5 }],
      }),
    ).toEqual([
      {
        model: "student",
        NET_dice: 0,
        ED_dice: null,
        lesion_NET_precision: 0.5,
        NET_lesion_precision: 0.5,
      },
    ]);
  });
  it("preserves measured model and modality conditions in aggregate AdaMM artifacts", () => {
    expect(
      collectRows({
        student_by_condition: {
          complete: { NET_dice_mean: 0.2 },
          T1_only: { ED_dice_mean: null },
        },
      }),
    ).toEqual([
      { model: "student", condition: "complete", NET_dice_mean: 0.2 },
      { model: "student", condition: "T1_only", ED_dice_mean: null },
    ]);
  });
  it("bounds original source retention to two analyses without persistent volume storage", () => {
    sourceFiles.clear();
    const source = new File(["unit fixture"], "fixture.nii");
    retainSourceFiles("a", { "4D": source });
    retainSourceFiles("b", { "4D": source });
    retainSourceFiles("c", { "4D": source });
    expect([...sourceFiles.keys()]).toEqual(["b", "c"]);
    sourceFiles.clear();
  });
  it("preserves affine signs, physical spacing and origin", () => {
    expect(
      nativeVoxelToMm(
        [2, 3, 4],
        [
          [-2, 0, 0, 10],
          [0, 3, 0, -5],
          [0, 0, 4, 1],
          [0, 0, 0, 1],
        ],
      ),
    ).toEqual([6, 4, 17]);
  });
  it("rejects matching dimensions with a different affine", () => {
    const affine = [
      [1, 0, 0, 0],
      [0, 1, 0, 0],
      [0, 0, 1, 0],
      [0, 0, 0, 1],
    ];
    expect(
      sameGrid(
        { dims: [4, 10, 20, 30, 4], affine },
        { dims: [4, 10, 20, 30, 3], affine },
      ),
    ).toBe(true);
    expect(
      sameGrid(
        { dims: [4, 10, 20, 30], affine },
        { dims: [4, 10, 20, 30], affine: [[1, 0, 0, 5], ...affine.slice(1)] },
      ),
    ).toBe(false);
  });
  it("focuses the largest actual connected component and preserves empty masks", () => {
    expect(dominantCentroid([])).toBeNull();
    expect(
      dominantCentroid([
        { volume_mm3: 3, centroid: [1, 2, 3] },
        { volume_mm3: 20, centroid: [12.4, 21.6, 31.2] },
      ] as Measurement["lesions"]),
    ).toEqual([12, 22, 31]);
  });
  it("discovers supplied arms without manufacturing missing results", () => {
    expect(
      collectRows({
        arms: {
          baseline: { rows: [{ patient: "a", WT_dice: 0.8 }] },
          distilled: { rows: [] },
        },
      }),
    ).toEqual([{ arm: "baseline", patient: "a", WT_dice: 0.8 }]);
  });
  it("discovers nested actual metric dictionaries", () => {
    expect(
      collectRows({
        rows: [{ patient: "a", WT: { dice: 0.7, hd95_mm: null } }],
      }),
    ).toMatchObject([{ patient: "a", WT_dice: 0.7, WT_hd95_mm: null }]);
  });
  it("detects genuine epoch histories but does not invent a pending curve", () => {
    expect(findHistories({ status: "pending" })).toEqual([]);
    expect(
      findHistories({
        control: {
          history: [
            { epoch: 1, loss: 0.5 },
            { epoch: 2, loss: 0.4 },
          ],
        },
      })[0].rows,
    ).toHaveLength(2);
  });
  it("hashes actual bytes, so equal geometry or names cannot spoof source identity", async () => {
    expect(await fileHash(new File(["abc"], "same.nii"))).toBe(
      "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    );
    expect(await fileHash(new File(["abd"], "same.nii"))).not.toBe(
      await fileHash(new File(["abc"], "same.nii")),
    );
  });
});
