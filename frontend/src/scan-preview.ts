export async function inspectScan(file: File, combined: boolean) {
  const { NVImage } = await import("@niivue/niivue");
  const image = await NVImage.loadFromFile({ file });
  const hdr = image.hdr;
  if (!hdr || hdr.dims.slice(1, 4).some((n) => n < 1))
    throw new Error("The NIfTI header has invalid spatial dimensions.");
  const frames = hdr.dims[4] || 1;
  if (combined ? frames !== 4 : frames !== 1)
    throw new Error(
      combined
        ? "Combined MRI must contain exactly four channels."
        : "Each separate modality must be a single 3D volume.",
    );
  const w = hdr.dims[1],
    h = hdr.dims[2],
    z = Math.floor(hdr.dims[3] / 2);
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  if (!ctx || !image.img)
    return {
      preview: "",
      dims: hdr.dims.slice(1, 4),
      header: { dims: hdr.dims, affine: hdr.affine },
    };
  const pixels = ctx.createImageData(w, h);
  const lo = image.cal_min ?? 0,
    span = Math.max(1, (image.cal_max ?? 1) - lo);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const value = Number(image.img[x + y * w + z * w * h]);
      const c = Math.max(0, Math.min(255, ((value - lo) / span) * 255));
      const i = (x + (h - y - 1) * w) * 4;
      pixels.data[i] = pixels.data[i + 1] = pixels.data[i + 2] = c;
      pixels.data[i + 3] = 255;
    }
  ctx.putImageData(pixels, 0, 0);
  return {
    preview: canvas.toDataURL(),
    dims: hdr.dims.slice(1, 4),
    header: { dims: hdr.dims, affine: hdr.affine },
  };
}
