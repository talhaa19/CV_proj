// Backend field keys are snake_case. CSS capitalisation would print "Adamm",
// "Mri" and "Cuda", so labels are built here in sentence case instead.
// Only exact lowercase words are mapped; words that already carry capitals
// (NET_dice, T1Gd) are kept as written. A Map, so keys such as "constructor"
// never resolve to Object.prototype members.
const fieldWords = new Map(
  Object.entries({
    adamm: "AdaMM",
    api: "API",
    cpu: "CPU",
    ct: "CT",
    cuda: "CUDA",
    doi: "DOI",
    fn: "FN",
    fp: "FP",
    gpu: "GPU",
    hd95: "HD95",
    id: "ID",
    ids: "IDs",
    iou: "IoU",
    mri: "MRI",
    msd: "MSD",
    nifti: "NIfTI",
    pet: "PET",
    sha256: "SHA-256",
    url: "URL",
  }),
);

export function fieldLabel(key: string) {
  const label = key
    .split(/[_\s]+/)
    .filter(Boolean)
    .map((w) => fieldWords.get(w) ?? w)
    .join(" ")
    .replace("PET CT", "PET/CT");
  return label ? label[0].toUpperCase() + label.slice(1) : key;
}
