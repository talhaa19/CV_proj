import { nativeVoxelToMm, sameGrid } from "./geometry";
import { useEffect, useRef, useState } from "react";
import {
  DRAG_MODE,
  MULTIPLANAR_TYPE,
  Niivue,
  NVImage,
  SHOW_RENDER,
} from "@niivue/niivue";
import { ErrorBox } from "./ui";
import { fileHash } from "./identity";
const channels: Record<string, number> = { TC: 0, WT: 1, NET: 0, ED: 1, ET: 2 };
const planeIndex: Record<string, number> = {
  axial: 0,
  coronal: 1,
  sagittal: 2,
};
const views = [
  ["mpr", "MPR"],
  ["axial", "Axial"],
  ["coronal", "Coronal"],
  ["sagittal", "Sagittal"],
] as const;
type View = (typeof views)[number][0];
// What the right (and middle) mouse button does. The left button always
// moves the crosshair and Ctrl + left always pans.
type DragMode = "windowing" | "pan" | "none";
const rightButton: Record<DragMode, DRAG_MODE> = {
  windowing: DRAG_MODE.windowing,
  pan: DRAG_MODE.pan,
  none: DRAG_MODE.none,
};
// NiiVue's wheel zooms while the drag mode is pan and steps slices otherwise.
const dragHints: Record<DragMode, string> = {
  windowing:
    "Click or drag: crosshair · Wheel or arrow keys: slices · Right-drag: window / level · Ctrl-drag: pan",
  pan: "Click or drag: crosshair · Wheel: zoom · Arrow keys: slices · Right-drag or Ctrl-drag: pan",
  none: "Click or drag: crosshair · Wheel or arrow keys: slices · Ctrl-drag: pan",
};
const phone = () => matchMedia("(max-width:600px)").matches;
// Phones show the plane picked in the viewer's tabs; wider screens follow
// the layout buttons (3 = NiiVue's multiplanar slice type).
const sliceTypeFor = (plane: string, view: View) =>
  phone() ? (planeIndex[plane] ?? 0) : view === "mpr" ? 3 : planeIndex[view];
function applyDragMode(viewer: Niivue, mode: DragMode) {
  viewer.setMouseEventConfig({
    leftButton: { primary: DRAG_MODE.crosshair, withCtrl: DRAG_MODE.pan },
    rightButton: rightButton[mode],
    centerButton: rightButton[mode],
  });
  viewer.setDragMode(mode);
}
export default function Anatomy({
  file,
  mask,
  modality,
  region,
  opacity,
  expected,
  position,
  onPosition,
  plane,
  reset,
  regionEmpty = false,
}: {
  file: File;
  mask?: ArrayBuffer;
  modality: string;
  region: string;
  opacity: number;
  expected?: string;
  position: number[];
  onPosition: (xyz: number[]) => void;
  /** Plane chosen in the phone tabs; desktop uses its own layout buttons. */
  plane: string;
  reset: number;
  /** The selected region has no predicted voxels, so no overlay is drawn. */
  regionEmpty?: boolean;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const nv = useRef<Niivue | undefined>(undefined);
  const [message, setMessage] = useState("Reading local NIfTI…");
  const [error, setError] = useState<unknown>();
  const [approvedFile, setApprovedFile] = useState<File>();
  const ack = approvedFile === file;
  const [ready, setReady] = useState(false);
  const [contrast, setContrast] = useState(100);
  const [level, setLevel] = useState(50);
  const [zoom, setZoom] = useState(1);
  const [retry, setRetry] = useState(0);
  const [fallback, setFallback] = useState<string>();
  const [view, setView] = useState<View>("mpr");
  const [dragMode, setDragMode] = useState<DragMode>("windowing");
  const values = useRef({
    modality,
    region,
    opacity,
    position,
    plane,
    onPosition,
    view,
    dragMode,
  });
  values.current = {
    modality,
    region,
    opacity,
    position,
    plane,
    onPosition,
    view,
    dragMode,
  };
  const range = useRef([0, 1]);
  useEffect(() => {
    if (!expected && !ack) return;
    if (!canvas.current) return;
    let active = true;
    let viewer: Niivue | undefined;
    const init = async () => {
      try {
        setError(undefined);
        setReady(false);
        setFallback(undefined);
        if (expected && (await fileHash(file)) !== expected)
          throw new Error(
            "Source identity mismatch: this file is not the verified original upload for this analysis. No overlay was attached.",
          );
        if (!active) return;
        const source = await NVImage.loadFromFile({ file });
        if (!active) return;
        const frames = source.hdr?.dims[4] || 1;
        if (![1, 4].includes(frames))
          throw new Error(
            "Expected one 3D MRI sequence or a combined four-channel MRI.",
          );
        // A genuine CPU-rendered source slice remains available if WebGL2 cannot initialize.
        const dims = source.hdr!.dims;
        const raw = source.img;
        const slice = Math.max(
          0,
          Math.min(dims[3] - 1, Math.round(values.current.position[2])),
        );
        if (raw && dims[1] && dims[2]) {
          const cpu = document.createElement("canvas");
          cpu.width = dims[1];
          cpu.height = dims[2];
          const ctx = cpu.getContext("2d");
          if (ctx) {
            const image = ctx.createImageData(cpu.width, cpu.height);
            const lo = source.cal_min ?? 0,
              hi = Math.max(lo + 1, source.cal_max ?? 1);
            for (let y = 0; y < cpu.height; y++)
              for (let x = 0; x < cpu.width; x++) {
                const value = Number(
                  raw[x + y * cpu.width + slice * cpu.width * cpu.height],
                );
                const color = Math.max(
                  0,
                  Math.min(255, ((value - lo) / (hi - lo)) * 255),
                );
                const p = (x + (cpu.height - y - 1) * cpu.width) * 4;
                image.data[p] = image.data[p + 1] = image.data[p + 2] = color;
                image.data[p + 3] = 255;
              }
            ctx.putImageData(image, 0, 0);
            setFallback(cpu.toDataURL());
          }
        }
        viewer = new Niivue({
          backColor: [0.035, 0.065, 0.075, 1],
          isResizeCanvas: true,
          // AUTO picks the grid, row or column that gives the largest planes.
          multiplanarLayout: MULTIPLANAR_TYPE.AUTO,
          // No volume-render tile: the 3D panel already shows the mesh, and
          // ray casting on every crosshair move is costly on integrated GPUs.
          multiplanarShowRender: SHOW_RENDER.NEVER,
          show3Dcrosshair: true,
        });
        await viewer.attachToCanvas(canvas.current!);
        if (!active) {
          viewer.cleanup();
          return;
        }
        nv.current = viewer;
        for (const [name, [r, g, b]] of Object.entries({
          WT: [89, 183, 161],
          TC: [217, 167, 93],
          NET: [217, 167, 93],
          ED: [89, 183, 161],
          ET: [179, 129, 188],
        }))
          viewer.addColormap(name.toLowerCase(), {
            R: [0, r],
            G: [0, g],
            B: [0, b],
            A: [0, 255],
            I: [0, 255],
          });
        viewer.addVolume(source);
        range.current = [source.cal_min ?? 0, source.cal_max ?? 1];
        if (mask) {
          const segmentation = await NVImage.loadFromUrl({
            url: mask.slice(0),
            name: "prediction.nii.gz",
            colormap: values.current.region.toLowerCase(),
            opacity: values.current.opacity,
          });
          if (!active) return;
          const a = source.hdr!,
            b = segmentation.hdr!;
          if (!sameGrid(a, b))
            throw new Error(
              "Overlay disabled: source dimensions or affine do not match this prediction.",
            );
          viewer.addVolume(segmentation);
          viewer.setFrame4D(segmentation.id, channels[values.current.region]);
        }
        viewer.setFrame4D(
          source.id,
          frames === 4
            ? ["FLAIR", "T1w", "T1gd", "T2w"].indexOf(values.current.modality)
            : 0,
        );
        viewer.setSliceType(
          sliceTypeFor(values.current.plane, values.current.view),
        );
        const mm = nativeVoxelToMm(values.current.position, source.hdr!.affine);
        viewer.scene.crosshairPos = viewer.mm2frac(mm);
        viewer.onLocationChange = (location) => {
          const point = (location as { vox?: number[] }).vox;
          if (point && point.length >= 3)
            values.current.onPosition(point.slice(0, 3).map(Math.round));
        };
        // Keep the sliders in step with right-drag windowing.
        viewer.onIntensityChange = (volume) => {
          if (volume.id !== source.id) return;
          const [lo, hi] = range.current;
          const span = hi - lo || 1;
          const min = volume.cal_min ?? lo;
          const max = volume.cal_max ?? hi;
          const clamp = (v: number, a: number, b: number) =>
            Math.min(b, Math.max(a, Math.round(v)));
          setContrast(clamp(((max - min) / span) * 100, 10, 200));
          setLevel(clamp((((max + min) / 2 - lo) / span) * 100, 0, 100));
        };
        viewer.drawScene();
        applyDragMode(viewer, values.current.dragMode);
        setMessage(
          mask
            ? `Geometry verified: native dimensions and affine match. ${expected ? "Source SHA-256 identity verified." : "Source ownership confirmed by operator; backend hash unavailable."}`
            : "Anatomy only · variant-specific prediction export unavailable.",
        );
        setReady(true);
      } catch (e) {
        if (active) {
          setError(e);
          setMessage(
            "Interactive anatomy is unavailable. A genuine source slice is shown when decoding succeeds.",
          );
        }
      }
    };
    void init();
    return () => {
      active = false;
      nv.current = undefined;
      viewer?.cleanup();
    };
  }, [file, mask, expected, ack, retry]);
  useEffect(() => {
    const viewer = nv.current;
    if (!viewer?.volumes[0]) return;
    const source = viewer.volumes[0];
    viewer.setFrame4D(
      source.id,
      (source.hdr?.dims[4] || 1) === 4
        ? ["FLAIR", "T1w", "T1gd", "T2w"].indexOf(modality)
        : 0,
    );
    if (viewer.volumes[1]) {
      viewer.setFrame4D(viewer.volumes[1].id, channels[region]);
      viewer.setColormap(viewer.volumes[1].id, region.toLowerCase());
      viewer.setOpacity(1, opacity);
    }
    const mm = nativeVoxelToMm(position, source.hdr!.affine);
    viewer.scene.crosshairPos = viewer.mm2frac(mm);
    viewer.setSliceType(sliceTypeFor(plane, view));
    viewer.drawScene();
  }, [modality, region, opacity, position, plane, view]);
  useEffect(() => {
    const viewer = nv.current;
    if (!viewer?.volumes[0] || !ready) return;
    const span = range.current[1] - range.current[0];
    const width = Math.max(0.01, contrast / 100) * span;
    const center = range.current[0] + (level / 100) * span;
    viewer.volumes[0].cal_min = center - width / 2;
    viewer.volumes[0].cal_max = center + width / 2;
    viewer.updateGLVolume();
    viewer.drawScene();
  }, [contrast, level, ready]);
  // Zoom on its own, keeping the current pan.
  useEffect(() => {
    const viewer = nv.current;
    if (!viewer || !ready) return;
    const [x, y, z] = viewer.scene.pan2Dxyzmm;
    viewer.setPan2Dxyzmm([x, y, z, zoom]);
  }, [zoom, ready]);
  useEffect(() => {
    if (nv.current && ready) applyDragMode(nv.current, dragMode);
  }, [dragMode, ready]);
  useEffect(() => {
    if (!nv.current) return;
    setContrast(100);
    setLevel(50);
    setZoom(1);
    nv.current.setPan2Dxyzmm([0, 0, 0, 1]);
    nv.current.drawScene();
  }, [reset]);
  useEffect(() => {
    const node = canvas.current;
    if (!node) return;
    const lost = (e: Event) => {
      e.preventDefault();
      setError(
        new Error(
          "WebGL2 context lost. The source slice fallback remains available.",
        ),
      );
    };
    const restored = () => setRetry((n) => n + 1);
    node.addEventListener("webglcontextlost", lost);
    node.addEventListener("webglcontextrestored", restored);
    return () => {
      node.removeEventListener("webglcontextlost", lost);
      node.removeEventListener("webglcontextrestored", restored);
    };
  }, [expected, ack]);
  if (!expected && !ack)
    return (
      <div className="identity-gate">
        <h3>Confirm the original study source</h3>
        <p>
          This historical study has no retrievable source hash. Matching
          geometry alone cannot establish patient identity.
        </p>
        <label>
          <input
            type="checkbox"
            checked={ack}
            onChange={(e) =>
              setApprovedFile(e.target.checked ? file : undefined)
            }
          />{" "}
          I verified that this original MRI belongs to this study.
        </label>
        <p>The original source is never uploaded by this attachment control.</p>
      </div>
    );
  return (
    <div className="local-volume anatomy-primary">
      <div className="anatomy-caption">
        {/* Layout, drag and window controls only exist while NiiVue can render. */}
        {!error && (
          <div className="anatomy-views" role="group" aria-label="MRI layout">
            {views.map(([value, label]) => (
              <button
                key={value}
                aria-pressed={view === value}
                disabled={!ready}
                onClick={() => setView(value)}
              >
                {label}
              </button>
            ))}
          </div>
        )}
        <span>
          {error
            ? "CPU source · first channel · no overlay"
            : `${modality} / ${region}${regionEmpty ? " · none predicted" : ""} · voxel ${position.join(", ")}`}
        </span>
      </div>
      <div className="nifti-canvas">
        {!!error && fallback && (
          <img
            className="cpu-anatomy-fallback"
            src={fallback}
            alt="Genuine local MRI slice, CPU fallback without segmentation overlay"
          />
        )}
        <canvas
          ref={canvas}
          className={error ? "canvas-disabled" : ""}
          aria-label="Local original MRI with geometry-checked segmentation"
          tabIndex={0}
          onKeyDown={(e) => {
            if (
              !["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"].includes(
                e.key,
              )
            )
              return;
            e.preventDefault();
            // Step through the plane in focus; MPR steps axial slices.
            const focus = phone() ? plane : view === "mpr" ? "axial" : view;
            const axis = focus === "coronal" ? 1 : focus === "sagittal" ? 0 : 2;
            const next = [...position];
            const limit =
              nv.current?.volumes[0]?.hdr?.dims[axis + 1] ?? Infinity;
            next[axis] = Math.max(
              0,
              Math.min(
                limit - 1,
                next[axis] +
                  (["ArrowUp", "ArrowRight"].includes(e.key) ? 1 : -1),
              ),
            );
            onPosition(next);
          }}
        />
      </div>
      <p className="anatomy-status" role="status">
        {message}
      </p>
      {!!error && (
        <ErrorBox error={error} retry={() => setRetry((n) => n + 1)} />
      )}
      {!error && (
        <>
          <div className="anatomy-controls">
            <label>
              Drag mode
              <select
                aria-label="MRI drag mode"
                disabled={!ready}
                value={dragMode}
                onChange={(e) => setDragMode(e.target.value as DragMode)}
              >
                <option value="windowing">Window / level</option>
                <option value="pan">Pan / zoom</option>
                <option value="none">Crosshair only</option>
              </select>
            </label>
            <label>
              Window
              <input
                aria-label="MRI window"
                type="range"
                min={10}
                max={200}
                value={contrast}
                disabled={!ready}
                onChange={(e) => setContrast(+e.target.value)}
              />
            </label>
            <label>
              Level
              <input
                aria-label="MRI level"
                type="range"
                min={0}
                max={100}
                value={level}
                disabled={!ready}
                onChange={(e) => setLevel(+e.target.value)}
              />
            </label>
            <label>
              Zoom
              <input
                aria-label="MRI zoom"
                type="range"
                min={0.5}
                max={3}
                step={0.1}
                value={zoom}
                disabled={!ready}
                onChange={(e) => setZoom(+e.target.value)}
              />
            </label>
          </div>
          <small>{dragHints[dragMode]}</small>
        </>
      )}
    </div>
  );
}
