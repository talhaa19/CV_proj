import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { base, ApiError } from "./api";
import { ErrorBox } from "./ui";
export default function Mesh({
  id,
  region,
  variant,
  reset,
  visible = true,
}: {
  id: string;
  region: string;
  variant: string;
  reset: number;
  visible?: boolean;
}) {
  const host = useRef<HTMLDivElement>(null);
  const [error, setError] = useState<Error>();
  const [loading, setLoading] = useState(true);
  useEffect(() => {
    if (!host.current) return;
    setError(undefined);
    setLoading(true);
    const node = host.current;
    const controller = new AbortController();
    let disposed = false;
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    } catch {
      setError(
        new Error(
          "WebGL is unavailable. Download the genuine GLB to inspect it in a compatible viewer.",
        ),
      );
      setLoading(false);
      return;
    }
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    node.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(38, 1, 0.01, 10000);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = false;
    scene.add(new THREE.HemisphereLight(0xe5ffff, 0x284448, 3));
    const light = new THREE.DirectionalLight(0xffffff, 4);
    light.position.set(2, 3, 4);
    scene.add(light);
    const render = () => {
      if (!disposed) renderer.render(scene, camera);
    };
    controls.addEventListener("change", render);
    const resize = () => {
      const w = node.clientWidth,
        h = node.clientHeight;
      renderer.setSize(w, h);
      camera.aspect = w / Math.max(h, 1);
      camera.updateProjectionMatrix();
      render();
    };
    const observer = new ResizeObserver(resize);
    observer.observe(node);
    fetch(`${base}/jobs/${id}/mesh/${region}?format=glb&variant=${variant}`, {
      signal: controller.signal,
    })
      .then(async (response) => {
        if (!response.ok) {
          const body = await response.json();
          throw new ApiError(response.status, body.detail);
        }
        return response.arrayBuffer();
      })
      .then((buffer) => new GLTFLoader().parseAsync(buffer, ""))
      .then((gltf) => {
        if (disposed) {
          disposeObject(gltf.scene);
          return;
        }
        const object = gltf.scene;
        const box = new THREE.Box3().setFromObject(object);
        const size = box.getSize(new THREE.Vector3());
        const center = box.getCenter(new THREE.Vector3());
        object.position.sub(center);
        object.visible = visible;
        object.traverse((child) => {
          if (child instanceof THREE.Mesh) {
            const old = child.material;
            if (Array.isArray(old)) old.forEach((m) => m.dispose());
            else old.dispose();
            child.geometry.computeVertexNormals();
            child.material = new THREE.MeshStandardMaterial({
              color:
                region === "WT"
                  ? 0x55c5b3
                  : region === "TC"
                    ? 0xf1b66c
                    : 0xc895d6,
              emissive:
                region === "WT"
                  ? 0x194e43
                  : region === "TC"
                    ? 0x5a3d1b
                    : 0x43274c,
              emissiveIntensity: 0.3,
              roughness: 0.65,
              metalness: 0,
              flatShading: true,
              side: THREE.DoubleSide,
            });
          }
        });
        scene.add(object);
        const distance = Math.max(size.x, size.y, size.z, 1) * 2.5;
        camera.position.set(distance * 0.8, distance * 0.5, distance);
        camera.lookAt(0, 0, 0);
        controls.target.set(0, 0, 0);
        controls.update();
        setLoading(false);
        resize();
      })
      .catch((e) => {
        if (!disposed) {
          setError(e);
          setLoading(false);
        }
      });
    return () => {
      disposed = true;
      controller.abort();
      observer.disconnect();
      controls.dispose();
      disposeObject(scene);
      renderer.dispose();
      renderer.forceContextLoss();
      renderer.domElement.remove();
    };
  }, [id, region, variant, reset, visible]);
  return (
    <div className="mesh-host" ref={host}>
      {loading && (
        <span className="canvas-message">Loading genuine tumor mesh…</span>
      )}
      {error && (
        <div className="canvas-message">
          <ErrorBox error={error} />
        </div>
      )}
      <span className="mesh-hint">
        Orbit · Scroll to zoom · Right-drag to pan
      </span>
    </div>
  );
}
function disposeObject(root: THREE.Object3D) {
  root.traverse((child) => {
    if (child instanceof THREE.Mesh) {
      child.geometry.dispose();
      const materials = Array.isArray(child.material)
        ? child.material
        : [child.material];
      materials.forEach((m) => {
        Object.values(m).forEach((v) => {
          if (v instanceof THREE.Texture) v.dispose();
        });
        m.dispose();
      });
    }
  });
}
