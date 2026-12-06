import { regionsFor } from "./methodology";
import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { apiFetch, httpError } from "./api";
import { ErrorBox } from "./ui";
const colors: Record<string, number> = {
  WT: 0x59b7a1,
  TC: 0xd9a75d,
  NET: 0xd9a75d,
  ED: 0x59b7a1,
  ET: 0xb381bc,
};
// Refined from the supplied visual kit TumorMesh adapter. Geometry is never smoothed or deformed.
export default function Mesh({
  id,
  region,
  variant,
  reset,
  visible = true,
  emptyRegions,
}: {
  id: string;
  region: string;
  variant: string;
  reset: number;
  visible?: boolean;
  /** Regions with no predicted voxels; undefined until the result is known. */
  emptyRegions?: string[];
}) {
  const host = useRef<HTMLDivElement>(null);
  const [error, setError] = useState<Error>();
  const [loading, setLoading] = useState(true);
  const [epoch, setEpoch] = useState(0);
  const [wireframe, setWireframe] = useState(false);
  const [multiple, setMultiple] = useState(false);
  const [opacity, setOpacity] = useState<Record<string, number>>({
    NET: 1,
    ED: 0.72,
    WT: 0.72,
    TC: 1,
    ET: 1,
  });
  const [shown, setShown] = useState<Record<string, boolean>>({
    NET: region === "NET",
    ED: region === "ED",
    WT: region === "WT",
    TC: region === "TC",
    ET: region === "ET",
  });
  const [stats, setStats] = useState<
    Record<string, { vertices: number; faces: number }>
  >({});
  const [regionErrors, setRegionErrors] = useState<Record<string, string>>({});
  const fit = useRef<(selected?: string) => void>(() => {});
  const draw = useRef<() => void>(() => {});
  const objects = useRef<Record<string, THREE.Object3D>>({});
  const settings = useRef({ region, visible });
  settings.current = { region, visible };
  // Empty regions have no mesh, so they are never requested.
  const emptyKey = emptyRegions?.join(",");
  useEffect(() => {
    if (!host.current || emptyKey === undefined) return;
    const node = host.current;
    const skipped = emptyKey ? emptyKey.split(",") : [];
    let renderer: THREE.WebGLRenderer;
    let active = true,
      frame = 0,
      onScreen = true;
    const controller = new AbortController();
    setError(undefined);
    setLoading(true);
    setStats({});
    setRegionErrors({});
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: true,
        powerPreference: "low-power",
      });
    } catch {
      setError(
        new Error(
          "WebGL2 is unavailable. Native segmentation slices and GLB downloads remain available.",
        ),
      );
      setLoading(false);
      return;
    }
    renderer.setPixelRatio(
      Math.min(
        devicePixelRatio || 1,
        matchMedia("(max-width:600px)").matches ? 1 : 1.5,
      ),
    );
    renderer.setClearColor(0x10272b, 1);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    node.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(36, 1, 0.01, 10000);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = false;
    scene.add(new THREE.HemisphereLight(0xf1fff8, 0x35434a, 1.8));
    const key = new THREE.DirectionalLight(0xfff5e8, 2.3);
    key.position.set(3, 5, 6);
    camera.add(key);
    scene.add(camera);
    const fill = new THREE.DirectionalLight(0x90c8d3, 1.2);
    fill.position.set(-300, 200, -100);
    scene.add(fill);
    const render = () => {
      if (!active || frame || !onScreen) return;
      frame = requestAnimationFrame(() => {
        frame = 0;
        if (active && onScreen) renderer.render(scene, camera);
      });
    };
    draw.current = render;
    controls.addEventListener("change", render);
    const resize = () => {
      const w = Math.max(1, node.clientWidth),
        h = Math.max(1, node.clientHeight);
      renderer.setSize(w, h);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      render();
    };
    const observer = new ResizeObserver(resize);
    observer.observe(node);
    const intersection = new IntersectionObserver((entries) => {
      onScreen = entries[0].isIntersecting;
      if (onScreen) render();
    });
    intersection.observe(node);
    const fitObject = (selected?: string) => {
      const box = new THREE.Box3();
      const selectedObject = selected ? objects.current[selected] : undefined;
      if (selectedObject) box.setFromObject(selectedObject);
      else
        Object.values(objects.current).forEach((o) =>
          box.union(new THREE.Box3().setFromObject(o)),
        );
      if (box.isEmpty()) return;
      const center = box.getCenter(new THREE.Vector3());
      const radius = box.getBoundingSphere(new THREE.Sphere()).radius;
      // Closest distance that keeps the mesh inside 90% of the view on both
      // axes, solved on sampled vertices. A bounding sphere, or even the
      // box, leaves a scattered prediction small in the middle.
      const toCamera = new THREE.Vector3(1, 0.55, 1.15).normalize();
      const right = new THREE.Vector3()
        .crossVectors(camera.up, toCamera)
        .normalize();
      const up = new THREE.Vector3().crossVectors(toCamera, right);
      const tanY = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * 0.9;
      const tanX = tanY * camera.aspect;
      const point = new THREE.Vector3();
      let distance = 0;
      for (const root of selectedObject
        ? [selectedObject]
        : Object.values(objects.current)) {
        root.updateMatrixWorld(true);
        root.traverse((child) => {
          if (!(child instanceof THREE.Mesh)) return;
          const positions = child.geometry.getAttribute("position");
          const step = Math.max(1, Math.floor(positions.count / 6000));
          for (let i = 0; i < positions.count; i += step) {
            point
              .fromBufferAttribute(positions, i)
              .applyMatrix4(child.matrixWorld)
              .sub(center);
            const depth = point.dot(toCamera);
            distance = Math.max(
              distance,
              depth + Math.abs(point.dot(right)) / tanX,
              depth + Math.abs(point.dot(up)) / tanY,
            );
          }
        });
      }
      controls.target.copy(center);
      camera.position.copy(center).addScaledVector(toCamera, distance);
      camera.near = Math.max(0.001, radius / 100);
      camera.far = distance + radius * 30;
      camera.updateProjectionMatrix();
      controls.update();
      render();
    };
    fit.current = fitObject;
    Promise.all(
      regionsFor(variant)
        .filter((r) => !skipped.includes(r))
        .map(async (r) => {
        try {
          const response = await apiFetch(
            `/jobs/${id}/mesh/${r}?format=glb&variant=${variant}`,
            { signal: controller.signal },
          );
          if (!response.ok) throw await httpError(response);
          let gltf;
          try {
            gltf = await new GLTFLoader().parseAsync(
              await response.arrayBuffer(),
              "",
            );
          } catch {
            throw new Error(
              "The server returned an unreadable 3D mesh. Retry mesh loading.",
            );
          }
          if (!active) {
            dispose(gltf.scene);
            return;
          }
          let vertices = 0,
            faces = 0;
          gltf.scene.traverse((child) => {
            if (child instanceof THREE.Mesh) {
              vertices += child.geometry.getAttribute("position").count;
              faces +=
                (child.geometry.index?.count ??
                  child.geometry.getAttribute("position").count) / 3;
              for (const m of Array.isArray(child.material)
                ? child.material
                : [child.material])
                m.dispose();
              child.geometry.computeVertexNormals();
              child.material = new THREE.MeshStandardMaterial({
                color: colors[r],
                roughness: 0.62,
                metalness: 0.03,
                side: THREE.DoubleSide,
                transparent: true,
                opacity: r === "WT" ? 0.72 : 1,
                depthWrite: r !== "WT",
              });
            }
          });
          gltf.scene.visible =
            settings.current.visible && r === settings.current.region;
          objects.current[r] = gltf.scene;
          scene.add(gltf.scene);
          setStats((s) => ({ ...s, [r]: { vertices, faces } }));
        } catch (e) {
          if (active && !(e instanceof Error && e.name === "AbortError"))
            setRegionErrors((s) => ({
              ...s,
              [r]: e instanceof Error ? e.message : String(e),
            }));
        }
      }),
    ).then(() => {
      if (active) {
        setLoading(false);
        fitObject(settings.current.region);
        resize();
      }
    });
    const lost = (event: Event) => {
      event.preventDefault();
      setError(
        new Error(
          "WebGL context lost. Retry rendering or download the genuine GLB.",
        ),
      );
    };
    const restored = () => setEpoch((n) => n + 1);
    renderer.domElement.addEventListener("webglcontextlost", lost);
    renderer.domElement.addEventListener("webglcontextrestored", restored);
    resize();
    return () => {
      active = false;
      controller.abort();
      cancelAnimationFrame(frame);
      observer.disconnect();
      intersection.disconnect();
      controls.dispose();
      renderer.domElement.removeEventListener("webglcontextlost", lost);
      renderer.domElement.removeEventListener("webglcontextrestored", restored);
      Object.values(objects.current).forEach(dispose);
      objects.current = {};
      renderer.dispose();
      renderer.forceContextLoss();
      renderer.domElement.remove();
      draw.current = () => {};
      fit.current = () => {};
    };
  }, [id, variant, epoch, emptyKey]);
  useEffect(() => {
    setShown((s) => (multiple ? { ...s, [region]: true } : { [region]: true }));
    fit.current(region);
  }, [region, multiple]);
  useEffect(() => {
    fit.current(region);
  }, [region, reset]);
  useEffect(() => {
    for (const [r, object] of Object.entries(objects.current)) {
      object.visible = visible && !!shown[r] && (multiple || r === region);
      object.traverse((child) => {
        if (child instanceof THREE.Mesh) {
          for (const material of Array.isArray(child.material)
            ? child.material
            : [child.material]) {
            if (material instanceof THREE.MeshStandardMaterial) {
              material.opacity = opacity[r];
              material.wireframe = wireframe;
              material.depthWrite = opacity[r] >= 1;
              material.needsUpdate = true;
            }
          }
        }
      });
    }
    if (host.current)
      host.current.dataset.visibleRegions = Object.entries(objects.current)
        .filter(([, object]) => object.visible)
        .map(([r]) => r)
        .join(",");
    draw.current();
  }, [shown, opacity, wireframe, visible, loading, multiple, region]);
  // Known empty from the result, or reported empty by the mesh endpoint.
  const isEmpty = (r: string) =>
    !!emptyRegions?.includes(r) ||
    /no segmented voxels|nothing to mesh/.test(regionErrors[r] ?? "");
  const empty = isEmpty(region);
  const otherShown =
    multiple &&
    visible &&
    Object.keys(stats).some((r) => r !== region && shown[r]);
  return (
    <div className="advanced-mesh">
      <div className="mesh-host" ref={host}>
        {loading && (
          <span className="canvas-message">Loading genuine tumor meshes…</span>
        )}
        {error && (
          <div className="canvas-message">
            <ErrorBox error={error} retry={() => setEpoch((n) => n + 1)} />
          </div>
        )}
        {!loading &&
          !error &&
          (empty || regionErrors[region]) &&
          !(empty && otherShown) && (
            <div className="canvas-message">
              {empty ? (
                <p>
                  No segmented {region} voxels. An empty region is a valid
                  prediction outcome.
                </p>
              ) : (
                <ErrorBox
                  error={regionErrors[region]}
                  retry={() => setEpoch((n) => n + 1)}
                />
              )}
            </div>
          )}
        <span className="mesh-hint">Orbit · Scroll zoom · Right-drag pan</span>
      </div>
      <div className="mesh-controls">
        <p role="status" className="mesh-state">
          {loading
            ? "Loading meshes…"
            : error
              ? "3D rendering unavailable."
              : !visible
                ? "Meshes hidden."
                : empty
                  ? `Selected ${region} is empty.${otherShown ? " Other explicitly enabled regions remain visible in multi-region mode." : " No selected-region mesh is displayed."}`
                  : regionErrors[region]
                    ? `Selected ${region} mesh unavailable. Retry loading.`
                    : stats[region]
                      ? `${region} mesh loaded.${shown[region] ? "" : " Selected mesh is hidden."}`
                      : "No mesh available for the selected region."}
        </p>
        <label>
          <input
            type="checkbox"
            aria-label="Show multiple regions"
            checked={multiple}
            onChange={(e) => setMultiple(e.target.checked)}
          />{" "}
          Show multiple regions
        </label>
        {regionsFor(variant).map((r) =>
          isEmpty(r) ? (
            <div className="mesh-region-control is-empty" key={r}>
              <span className="mesh-region-name">
                <i className={`region-dot ${r}`} />
                {r}
              </span>
              <span>No voxels predicted · no mesh</span>
            </div>
          ) : (
          <div className="mesh-region-control" key={r}>
            <label>
              <input
                aria-label={`Show ${r} mesh`}
                type="checkbox"
                checked={!!shown[r] && !regionErrors[r] && !!stats[r]}
                disabled={!!error || !!regionErrors[r] || loading}
                onChange={(e) => {
                  if (e.target.checked && r !== region) setMultiple(true);
                  setShown((s) => ({ ...s, [r]: e.target.checked }));
                }}
              />
              <i className={`region-dot ${r}`} />
              {r}
            </label>
            <input
              aria-label={`${r} mesh opacity`}
              type="range"
              min={0.05}
              max={1}
              step={0.05}
              value={opacity[r]}
              disabled={!!error || loading || !!regionErrors[r]}
              onChange={(e) =>
                setOpacity((s) => ({ ...s, [r]: +e.target.value }))
              }
            />
          </div>
          ),
        )}
        <div className="mesh-control-footer">
          <button
            onClick={() => fit.current(region)}
            disabled={loading || !!error || !stats[region]}
          >
            Fit {region}
          </button>
          <label>
            <input
              type="checkbox"
              aria-label="Mesh wireframe"
              disabled={loading || !!error}
              checked={wireframe}
              onChange={(e) => setWireframe(e.target.checked)}
            />{" "}
            Wireframe
          </label>
          <span>
            {stats[region]
              ? `${stats[region].vertices.toLocaleString()} vertices · ${stats[region].faces.toLocaleString()} faces`
              : "No mesh statistics"}
          </span>
        </div>
        <small>Unmodified prediction geometry in native mesh coordinates.</small>
      </div>
    </div>
  );
}
function dispose(root: THREE.Object3D) {
  root.traverse((child) => {
    if (child instanceof THREE.Mesh) {
      child.geometry.dispose();
      for (const m of Array.isArray(child.material)
        ? child.material
        : [child.material]) {
        Object.values(m).forEach((v) => {
          if (v instanceof THREE.Texture) v.dispose();
        });
        m.dispose();
      }
    }
  });
}
