import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { HorizontalBlurShader } from "three/addons/shaders/HorizontalBlurShader.js";
import { VerticalBlurShader } from "three/addons/shaders/VerticalBlurShader.js";

export type BrainMode = "anatomy" | "segmentation" | "combined";
export type PredictionState = "idle" | "loading" | "ready" | "error";

export interface BrainSceneOptions {
  anatomyUrl: string;
  predictionUrl: string;
  rotate: boolean;
  /**
   * Accept a software WebGL implementation (SwiftShader, WARP). Off by
   * default: at a few frames per second it would load the CPU and slow the
   * whole page, so the static render shows instead until the user retries.
   */
  allowSoftware?: boolean;
  onReady: () => void;
  onError: (error: Error) => void;
  onContextLost: () => void;
  onContextRestored: () => void;
  onPrediction: (state: PredictionState) => void;
}

export interface BrainSceneController {
  setMode: (mode: BrainMode) => void;
  setAnatomyOpacity: (opacity: number) => void;
  setRotation: (enabled: boolean) => void;
  zoom: (direction: 1 | -1) => void;
  reset: () => void;
  retryPrediction: () => void;
  dispose: () => void;
}

/** One turntable revolution, in seconds. */
export const REVOLUTION_SECONDS = 22;
const OMEGA = (2 * Math.PI) / REVOLUTION_SECONDS;
const RESUME_DELAY_MS = 1600;
/**
 * Render scales the renderer steps down through while the GPU keeps missing
 * frames, highest first. Integrated GPUs such as Intel HD 2500 pay mostly per
 * pixel and per MSAA sample, so resolution is the lever that matters.
 */
const RESOLUTION_STEPS = [1.5, 1.25, 1, 0.85, 0.75];
const SAMPLE_FRAMES = 90;
const WARMUP_FRAMES = 10;
/** Share of frames in a sample that may miss the display's refresh. */
const MISSED_SHARE = 0.12;
const FOV = 26;
/** Share of the frame the brain may fill in its widest pose. */
const FILL = 0.95;
// Initial camera direction in display space: patient's left, a little
// anterior and above (+x right, +y superior, -z anterior).
const VIEW_DIRECTION = new THREE.Vector3(-1, 0.3, -0.42).normalize();
const ANATOMY_COLOR = 0xe6e0d0;
const ED_COLOR = 0x59b7a1; // same ED colour as the 2D overlays and workstation

interface Tween {
  from: number;
  to: number;
  start: number;
  duration: number;
  apply: (value: number) => void;
}

/**
 * Mounts the landing-page brain. Throws synchronously when WebGL cannot be
 * created so the caller can show the static render instead.
 *
 * Both meshes stay in the backend's array frame (voxel index x spacing, mm),
 * so the AdaMM prediction sits exactly where the model put it relative to the
 * anatomy. One shared transform maps that frame to the display.
 */
export function mountBrainScene(
  host: HTMLElement,
  options: BrainSceneOptions,
): BrainSceneController {
  const renderer = new THREE.WebGLRenderer({
    antialias: true,
    alpha: true,
    powerPreference: "high-performance",
    failIfMajorPerformanceCaveat: !options.allowSoftware,
  });
  const devicePixelRatio = window.devicePixelRatio || 1;
  let pixelRatio = Math.min(devicePixelRatio, RESOLUTION_STEPS[0]);
  // Never below half the display's own resolution.
  const minPixelRatio = Math.min(
    pixelRatio,
    Math.max(
      RESOLUTION_STEPS[RESOLUTION_STEPS.length - 1],
      devicePixelRatio / 2,
    ),
  );
  renderer.setPixelRatio(pixelRatio);
  renderer.setClearColor(0x000000, 0);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.NeutralToneMapping;
  const canvas = renderer.domElement;
  canvas.className = "brain-canvas";
  canvas.tabIndex = 0;
  canvas.setAttribute("role", "img");
  canvas.setAttribute(
    "aria-label",
    "Interactive 3D brain. Drag or use the arrow keys to orbit, plus and minus to zoom, Home to reset.",
  );
  host.appendChild(canvas);

  const scene = new THREE.Scene();
  const pmrem = new THREE.PMREMGenerator(renderer);
  const room = new RoomEnvironment();
  const environment = pmrem.fromScene(room, 0.04);
  room.dispose();
  pmrem.dispose();
  scene.environment = environment.texture;
  scene.environmentIntensity = 0.5;

  const camera = new THREE.PerspectiveCamera(FOV, 1, 1, 4000);
  scene.add(camera);
  scene.add(new THREE.HemisphereLight(0xfbf8ef, 0x7d978a, 0.7));
  // Lights ride with the camera, so the brain stays lit from the viewer's
  // upper left whichever side the user orbits to.
  for (const [color, intensity, x, y, z] of [
    [0xfff3e2, 2.0, -1, 1.25, 0.75],
    [0xe2efe8, 0.55, 1.2, 0.1, 0.6],
    [0xbfe5d5, 1.25, 0.45, 0.8, -1.3],
  ] as const) {
    const light = new THREE.DirectionalLight(color, intensity);
    light.position.set(x, y, z);
    camera.add(light, light.target);
  }

  const spin = new THREE.Group();
  const orient = new THREE.Group();
  orient.rotation.x = -Math.PI / 2; // array (R, A, S) -> display (x, -z, y)
  const content = new THREE.Group();
  orient.add(content);
  spin.add(orient);
  scene.add(spin);

  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.085;
  controls.enablePan = false;
  controls.rotateSpeed = 0.75;
  controls.zoomSpeed = 0.7;
  controls.minPolarAngle = 0.12 * Math.PI;
  controls.maxPolarAngle = 0.66 * Math.PI;
  // Vertical swipes scroll the page on touch screens; horizontal swipes
  // orbit and two fingers pinch-zoom.
  canvas.style.touchAction = "pan-y";

  let disposed = false;
  let visible = true;
  let raf = 0;
  let last = 0;
  let rotationEnabled = options.rotate;
  let interacting = false;
  let lastInteraction = -Infinity;
  let speed = 0;
  let mode: BrainMode = "anatomy";
  let anatomyOpacity = 0.3;
  let fitDistance = 400;
  let zoomRatio = 1;
  let rendered = false;
  let resumeTimer = 0;
  let frameTimes: number[] = [];
  let warmup = WARMUP_FRAMES;
  let strikes = 0;
  let lastPublished = 0;
  const tweens = new Map<string, Tween>();
  const disposables: { dispose: () => void }[] = [environment];

  const anatomyMaterial = new THREE.MeshStandardMaterial({
    color: ANATOMY_COLOR,
    roughness: 0.6,
    metalness: 0,
    vertexColors: true,
  });
  const fresnel = { value: 0 };
  anatomyMaterial.onBeforeCompile = (shader) => {
    shader.uniforms.fresnelBoost = fresnel;
    shader.fragmentShader = shader.fragmentShader
      .replace("void main() {", "uniform float fresnelBoost;\nvoid main() {")
      .replace(
        "#include <normal_fragment_maps>",
        `#include <normal_fragment_maps>
        float rim = 1.0 - abs(dot(normal, normalize(vViewPosition)));
        diffuseColor.a = clamp(diffuseColor.a + fresnelBoost * rim * rim, 0.0, 1.0);`,
      );
  };
  // Depth-only pre-pass. The shaded pass then lights each pixel once instead
  // of every fold behind it (most of the cost on integrated GPUs), and a
  // translucent brain blends just its nearest layer. The small offset keeps
  // the shaded pass from failing its own depth on rounding differences.
  const depthMaterial = new THREE.MeshBasicMaterial({
    colorWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: 1,
    polygonOffsetUnits: 1,
  });
  const predictionMaterial = new THREE.MeshStandardMaterial({
    color: ED_COLOR,
    roughness: 0.42,
    metalness: 0,
    // The backend's marching cubes winds every face inward (all 82 closed
    // ED components have negative signed volume), so the outer surface is
    // the back side. Culling the rest halves the work without touching the
    // geometry; three.js flips back-face normals for shading.
    side: THREE.BackSide,
  });
  disposables.push(anatomyMaterial, depthMaterial, predictionMaterial);

  let anatomy: THREE.Mesh | null = null;
  let anatomyDepth: THREE.Mesh | null = null;
  let prediction: THREE.Object3D | null = null;
  let predictionState: PredictionState = "idle";
  let shadow: THREE.Object3D | null = null;
  /** Height, in drawing-buffer pixels, over which the shadow fades out. */
  const shadowFade = { value: 1 };

  const setPrediction = (state: PredictionState) => {
    predictionState = state;
    options.onPrediction(state);
  };

  const applyMode = () => {
    const showAnatomy = mode !== "segmentation";
    const translucent = mode === "combined";
    if (anatomy && anatomyDepth) {
      anatomy.visible = showAnatomy;
      anatomyDepth.visible = showAnatomy;
      anatomyMaterial.transparent = translucent;
      anatomyMaterial.depthWrite = !translucent;
      anatomyMaterial.opacity = translucent ? anatomyOpacity : 1;
      fresnel.value = translucent ? 0.55 : 0;
      anatomyMaterial.needsUpdate = true;
    }
    if (shadow) shadow.visible = showAnatomy;
    if (prediction) prediction.visible = mode !== "anatomy";
    if (mode !== "anatomy" && predictionState === "idle") loadPrediction();
    canvas.dataset.mode = mode;
    measureAgain(); // combined mode costs more than the anatomy alone
    refit();
    wake();
  };

  /** Re-fit for the visible meshes, keeping the user's zoom ratio. */
  function refit() {
    if (!anatomy) return;
    const before = fitDistance;
    frame();
    if (!rendered || Math.abs(fitDistance - before) < 1e-6) return;
    const from = camera.position.distanceTo(controls.target);
    tween("zoom", from, from * (fitDistance / before), 450, (d) =>
      camera.position.sub(controls.target).setLength(d).add(controls.target),
    );
  }

  const loader = new GLTFLoader();
  loader
    .loadAsync(options.anatomyUrl)
    .then((gltf) => {
      const mesh = findMesh(gltf.scene);
      if (disposed || !mesh) {
        disposeTree(gltf.scene);
        if (!mesh && !disposed)
          options.onError(new Error("Anatomy GLB has no mesh"));
        return;
      }
      const geometry = mesh.geometry as THREE.BufferGeometry;
      disposeMaterials(mesh);
      geometry.computeBoundingBox();
      const center = geometry.boundingBox!.getCenter(new THREE.Vector3());
      content.position.copy(center).multiplyScalar(-1);
      anatomy = new THREE.Mesh(geometry, anatomyMaterial);
      anatomy.renderOrder = 2;
      anatomyDepth = new THREE.Mesh(geometry, depthMaterial);
      anatomyDepth.renderOrder = 1;
      content.add(anatomyDepth, anatomy);
      disposables.push(geometry);
      spin.updateMatrixWorld(true);
      shadow = bakeContactShadow(
        renderer,
        anatomy,
        spin,
        disposables,
        shadowFade,
      );
      spin.add(shadow);
      frame();
      applyMode();
      resize();
    })
    .catch((error: unknown) => {
      if (!disposed)
        options.onError(
          error instanceof Error ? error : new Error(String(error)),
        );
    });

  function loadPrediction() {
    setPrediction("loading");
    loader
      .loadAsync(options.predictionUrl)
      .then((gltf) => {
        if (disposed) return disposeTree(gltf.scene);
        gltf.scene.traverse((child) => {
          if (child instanceof THREE.Mesh) {
            disposeMaterials(child);
            // Normals are derived for shading only; positions and faces are
            // the backend's unmodified marching-cubes output.
            child.geometry.computeVertexNormals();
            child.material = predictionMaterial;
            disposables.push(child.geometry);
          }
        });
        prediction = gltf.scene;
        content.add(prediction);
        predictionPoints = turntablePoints(prediction);
        setPrediction("ready");
        applyMode();
      })
      .catch(() => {
        if (!disposed) setPrediction("error");
      });
  }

  let anatomyPoints: THREE.Vector3[] = [];
  let predictionPoints: THREE.Vector3[] = [];

  /** Every seventh vertex under `root`, in the turntable's own frame. */
  function turntablePoints(root: THREE.Object3D) {
    spin.updateMatrixWorld(true);
    const inverse = spin.matrixWorld.clone().invert();
    const toSpin = new THREE.Matrix4();
    const points: THREE.Vector3[] = [];
    root.traverse((child) => {
      if (!(child instanceof THREE.Mesh)) return;
      toSpin.multiplyMatrices(inverse, child.matrixWorld);
      const position = child.geometry.getAttribute("position");
      for (let i = 0; i < position.count; i += 7)
        points.push(
          new THREE.Vector3()
            .fromBufferAttribute(position, i)
            .applyMatrix4(toSpin),
        );
    });
    return points;
  }

  /**
   * Fit the turning brain exactly. For sampled vertices at 24 turntable
   * angles, a point at depth d toward the camera and offset s from the view
   * axis stays inside FILL of the frame when the camera distance is at least
   * d + |s| / (tan(fov / 2) * FILL). Low parts near the camera project lower
   * than the brain's own height suggests, so a bounding-sphere fit clips.
   * Modes that show the prediction fit it too: a few ED components lie
   * outside the anatomy surface and must not leave the frame.
   */
  function frame() {
    if (!anatomy) return;
    if (!anatomyPoints.length) anatomyPoints = turntablePoints(anatomy);
    const fitPoints =
      mode !== "anatomy" && predictionPoints.length
        ? anatomyPoints.concat(predictionPoints)
        : anatomyPoints;
    const forward = VIEW_DIRECTION.clone().negate();
    const right = new THREE.Vector3()
      .crossVectors(forward, camera.up)
      .normalize();
    const up = new THREE.Vector3().crossVectors(right, forward);
    const tanV = Math.tan(THREE.MathUtils.degToRad(FOV / 2)) * FILL;
    const tanH = tanV * camera.aspect;
    const turn = new THREE.Matrix4();
    const p = new THREE.Vector3();
    let distance = 0;
    for (let k = 0; k < 24; k++) {
      turn.makeRotationY((k / 24) * Math.PI * 2);
      for (const point of fitPoints) {
        p.copy(point).applyMatrix4(turn);
        const depth = p.dot(VIEW_DIRECTION);
        distance = Math.max(
          distance,
          depth + Math.abs(p.dot(up)) / tanV,
          depth + Math.abs(p.dot(right)) / tanH,
        );
      }
    }
    fitDistance = distance;
    controls.minDistance = fitDistance * 0.5;
    controls.maxDistance = fitDistance * 1.7;
    camera.near = fitDistance * 0.05;
    camera.far = fitDistance * 4;
    camera.updateProjectionMatrix();
  }

  function placeCamera(distance: number) {
    camera.position.copy(VIEW_DIRECTION).multiplyScalar(distance);
    controls.target.set(0, 0, 0);
    controls.update();
  }

  function resize() {
    const width = Math.max(1, host.clientWidth);
    const height = Math.max(1, host.clientHeight);
    renderer.setSize(width, height, false);
    shadowFade.value = Math.max(1, canvas.height * 0.15);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    if (anatomy) {
      const current = camera.position.distanceTo(controls.target);
      if (rendered && current > 0) zoomRatio = current / fitDistance;
      frame();
      if (!rendered) placeCamera(fitDistance);
      else
        camera.position
          .sub(controls.target)
          .setLength(fitDistance * zoomRatio)
          .add(controls.target);
    }
    wake();
  }

  function tween(
    name: string,
    from: number,
    to: number,
    duration: number,
    apply: (v: number) => void,
  ) {
    tweens.set(name, { from, to, start: performance.now(), duration, apply });
    wake();
  }

  function stepTweens(now: number) {
    for (const [name, t] of tweens) {
      const k = Math.min(1, (now - t.start) / t.duration);
      const eased = 1 - Math.pow(1 - k, 3);
      t.apply(t.from + (t.to - t.from) * eased);
      if (k >= 1) tweens.delete(name);
    }
    return tweens.size > 0;
  }

  function wake() {
    if (raf || disposed || !visible || document.hidden) return;
    raf = requestAnimationFrame(tick);
  }

  /** Stops the loop; the next frame starts timing afresh. */
  function halt() {
    cancelAnimationFrame(raf);
    raf = 0;
    last = 0;
  }

  function tick(now: number) {
    raf = 0;
    if (disposed || !anatomy) return;
    // Frame interval from consecutive rAF timestamps. The first frame after
    // the loop was idle or paused advances nothing.
    const dt = last ? Math.min(0.1, Math.max(0, (now - last) / 1000)) : 0;
    last = now;
    const wantSpin =
      rotationEnabled &&
      !interacting &&
      now - lastInteraction > RESUME_DELAY_MS &&
      !tweens.has("spin");
    const target = wantSpin ? 1 : 0;
    // Ease in gently when resuming, stop quickly when the user grabs it.
    const tau = target > speed ? 0.7 : 0.12;
    speed += (target - speed) * (1 - Math.exp(-dt / tau));
    if (Math.abs(target - speed) < 0.002) speed = target;
    if (speed > 0)
      spin.rotation.y = (spin.rotation.y + OMEGA * speed * dt) % (Math.PI * 2);
    const tweening = stepTweens(now);
    const moved = controls.update();
    renderer.render(scene, camera);
    if (!rendered) {
      rendered = true;
      canvas.dataset.rendered = "true";
      options.onReady();
    }
    adaptResolution(dt);
    const keepGoing =
      speed > 0 || speed !== target || tweening || moved || interacting;
    // The last frame before the loop idles always reports its final state.
    publish(now, !keepGoing);
    if (keepGoing) wake();
    else last = 0;
  }

  function measureAgain() {
    frameTimes = [];
    warmup = WARMUP_FRAMES;
    strikes = 0;
  }

  /**
   * Lowers the resolution one step when two samples in a row (about three
   * seconds of motion) miss the display's refresh too often. Cost varies
   * with the pose, so sampling continues for as long as the brain moves.
   * Only lowers, so it never oscillates. Throttled frames (hidden pane,
   * background tab) are ignored rather than mistaken for a slow GPU.
   */
  function adaptResolution(dt: number) {
    if (pixelRatio <= minPixelRatio || !(speed >= 1 || interacting)) return;
    if (dt <= 0 || dt >= 0.1) return;
    if (warmup > 0) {
      warmup--;
      return;
    }
    frameTimes.push(dt);
    if (frameTimes.length < SAMPLE_FRAMES) return;
    const sorted = [...frameTimes].sort((a, b) => a - b);
    const refresh = sorted[Math.floor(sorted.length * 0.1)];
    const limit = Math.max(0.025, refresh * 1.5);
    const missed = frameTimes.filter((t) => t > limit).length;
    frameTimes = [];
    strikes = missed > SAMPLE_FRAMES * MISSED_SHARE ? strikes + 1 : 0;
    if (strikes < 2) return;
    pixelRatio = Math.max(
      minPixelRatio,
      RESOLUTION_STEPS.find((step) => step < pixelRatio - 0.01) ??
        minPixelRatio,
    );
    renderer.setPixelRatio(pixelRatio);
    resize();
    measureAgain();
  }

  function publish(now: number, force = false) {
    if (!force && now - lastPublished < 120) return;
    lastPublished = now;
    canvas.dataset.yaw = spin.rotation.y.toFixed(4);
    canvas.dataset.motion = interacting
      ? "interacting"
      : speed >= 1
        ? "rotating"
        : speed > 0
          ? "easing"
          : "paused";
    canvas.dataset.distance = (
      camera.position.distanceTo(controls.target) / fitDistance
    ).toFixed(3);
    canvas.dataset.pixelRatio = String(pixelRatio);
  }

  const markInteraction = () => {
    lastInteraction = performance.now();
    window.clearTimeout(resumeTimer);
    resumeTimer = window.setTimeout(wake, RESUME_DELAY_MS + 30);
  };
  controls.addEventListener("start", () => {
    interacting = true;
    tweens.delete("spin");
    wake();
  });
  controls.addEventListener("end", () => {
    interacting = false;
    markInteraction();
    wake();
  });
  controls.addEventListener("change", wake);

  // A plain wheel scrolls the page; Ctrl/Cmd + wheel (and trackpad pinch,
  // which browsers report as Ctrl + wheel) zooms the brain.
  const onWheel = (event: WheelEvent) => {
    if (!event.ctrlKey && !event.metaKey) event.stopImmediatePropagation();
    else markInteraction();
  };
  canvas.addEventListener("wheel", onWheel, { capture: true });

  const orbitBy = (dTheta: number, dPhi: number) => {
    const offset = camera.position.clone().sub(controls.target);
    const spherical = new THREE.Spherical().setFromVector3(offset);
    const fromTheta = spherical.theta;
    const fromPhi = spherical.phi;
    const toPhi = THREE.MathUtils.clamp(
      fromPhi + dPhi,
      controls.minPolarAngle,
      controls.maxPolarAngle,
    );
    tween("orbit", 0, 1, 260, (k) => {
      spherical.theta = fromTheta + dTheta * k;
      spherical.phi = fromPhi + (toPhi - fromPhi) * k;
      camera.position.setFromSpherical(spherical).add(controls.target);
    });
    markInteraction();
  };
  const onKey = (event: KeyboardEvent) => {
    const step = Math.PI / 14;
    const actions: Record<string, () => void> = {
      ArrowLeft: () => orbitBy(-step, 0),
      ArrowRight: () => orbitBy(step, 0),
      ArrowUp: () => orbitBy(0, -step / 1.5),
      ArrowDown: () => orbitBy(0, step / 1.5),
      "+": () => controller.zoom(1),
      "=": () => controller.zoom(1),
      "-": () => controller.zoom(-1),
      _: () => controller.zoom(-1),
      Home: () => controller.reset(),
      "0": () => controller.reset(),
    };
    const action = actions[event.key];
    if (!action) return;
    event.preventDefault();
    action();
  };
  canvas.addEventListener("keydown", onKey);

  const resizeObserver = new ResizeObserver(resize);
  resizeObserver.observe(host);
  const intersection = new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    if (!visible) halt();
    else wake();
  });
  intersection.observe(host);
  const onVisibilityChange = () => {
    if (!document.hidden) return wake();
    halt();
  };
  document.addEventListener("visibilitychange", onVisibilityChange);
  const onLost = (event: Event) => {
    event.preventDefault();
    halt();
    options.onContextLost();
  };
  const onRestored = () => options.onContextRestored();
  canvas.addEventListener("webglcontextlost", onLost);
  canvas.addEventListener("webglcontextrestored", onRestored);

  const controller: BrainSceneController = {
    setMode(next) {
      mode = next;
      applyMode();
    },
    setAnatomyOpacity(value) {
      anatomyOpacity = THREE.MathUtils.clamp(value, 0.05, 1);
      if (mode === "combined") anatomyMaterial.opacity = anatomyOpacity;
      wake();
    },
    setRotation(enabled) {
      rotationEnabled = enabled;
      if (enabled) lastInteraction = -Infinity;
      wake();
    },
    zoom(direction) {
      const from = camera.position.distanceTo(controls.target);
      // Step from where a running zoom is heading, not from the eased
      // in-between distance, so quick repeated clicks give full steps.
      const base = tweens.get("zoom")?.to ?? from;
      const to = THREE.MathUtils.clamp(
        base * (direction > 0 ? 0.8 : 1.25),
        controls.minDistance,
        controls.maxDistance,
      );
      tween("zoom", from, to, 280, (d) =>
        camera.position.sub(controls.target).setLength(d).add(controls.target),
      );
      markInteraction();
    },
    reset() {
      tweens.delete("orbit");
      tweens.delete("zoom");
      const offset = camera.position.clone().sub(controls.target);
      const from = new THREE.Spherical().setFromVector3(offset);
      const to = new THREE.Spherical().setFromVector3(
        VIEW_DIRECTION.clone().multiplyScalar(fitDistance),
      );
      let dTheta = to.theta - from.theta;
      dTheta = Math.atan2(Math.sin(dTheta), Math.cos(dTheta));
      tween("camera", 0, 1, 650, (k) => {
        const s = new THREE.Spherical(
          from.radius + (to.radius - from.radius) * k,
          from.phi + (to.phi - from.phi) * k,
          from.theta + dTheta * k,
        );
        camera.position.setFromSpherical(s).add(controls.target);
      });
      if (!rotationEnabled) {
        const start = spin.rotation.y;
        const delta = Math.atan2(Math.sin(-start), Math.cos(-start));
        tween("spin", start, start + delta, 650, (y) => (spin.rotation.y = y));
      }
      zoomRatio = 1;
    },
    retryPrediction() {
      if (predictionState === "error") {
        setPrediction("idle");
        applyMode();
      }
    },
    dispose() {
      disposed = true;
      halt();
      window.clearTimeout(resumeTimer);
      resizeObserver.disconnect();
      intersection.disconnect();
      document.removeEventListener("visibilitychange", onVisibilityChange);
      canvas.removeEventListener("wheel", onWheel, { capture: true });
      canvas.removeEventListener("keydown", onKey);
      canvas.removeEventListener("webglcontextlost", onLost);
      canvas.removeEventListener("webglcontextrestored", onRestored);
      controls.dispose();
      disposables.forEach((d) => d.dispose());
      renderer.dispose();
      renderer.forceContextLoss();
      canvas.remove();
    },
  };
  resize();
  return controller;
}

function findMesh(root: THREE.Object3D): THREE.Mesh | undefined {
  let found: THREE.Mesh | undefined;
  root.traverse((child) => {
    if (!found && child instanceof THREE.Mesh) found = child;
  });
  return found;
}

function disposeMaterials(mesh: THREE.Mesh) {
  for (const material of Array.isArray(mesh.material)
    ? mesh.material
    : [mesh.material])
    material.dispose();
}

function disposeTree(root: THREE.Object3D) {
  root.traverse((child) => {
    if (child instanceof THREE.Mesh) {
      child.geometry.dispose();
      disposeMaterials(child);
    }
  });
}

/**
 * Soft contact shadow, rendered once from below the brain and blurred.
 * It lives in the turntable group, so it turns with the brain and never
 * needs re-rendering.
 */
function bakeContactShadow(
  renderer: THREE.WebGLRenderer,
  anatomy: THREE.Mesh,
  spin: THREE.Group,
  disposables: { dispose: () => void }[],
  fadeHeight: { value: number },
): THREE.Object3D {
  // Everything below is in the turntable's own frame.
  const toSpin = spin.matrixWorld
    .clone()
    .invert()
    .multiply(anatomy.matrixWorld);
  anatomy.geometry.computeBoundingBox();
  const box = anatomy.geometry.boundingBox!.clone().applyMatrix4(toSpin);
  const size = box.getSize(new THREE.Vector3());
  const span = Math.max(size.x, size.z) * 1.45;
  const resolution = 256;
  const targets = [0, 1].map(() => {
    const t = new THREE.WebGLRenderTarget(resolution, resolution);
    t.texture.generateMipmaps = false;
    disposables.push(t);
    return t;
  });

  const group = new THREE.Group();
  group.position.set(
    (box.min.x + box.max.x) / 2,
    box.min.y - size.y * 0.035,
    (box.min.z + box.max.z) / 2,
  );
  // Looks straight up from the floor; parts of the brain nearer the floor
  // come out darker, like a real contact shadow.
  // Only the lowest quarter of the brain (temporal lobes, cerebellum) darkens
  // the floor, as a contact shadow; the raised poles would cast far forward.
  const camera = new THREE.OrthographicCamera(
    -span / 2,
    span / 2,
    span / 2,
    -span / 2,
    0,
    size.y * 0.25,
  );
  camera.rotation.x = Math.PI / 2;
  const cameraFrame = new THREE.Group();
  cameraFrame.position.copy(group.position);
  cameraFrame.add(camera);

  const depth = new THREE.MeshDepthMaterial();
  depth.depthTest = false;
  depth.depthWrite = false;
  depth.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader.replace(
      "gl_FragColor = vec4( vec3( 1.0 - fragCoordZ ), opacity );",
      "gl_FragColor = vec4( vec3( 0.0 ), ( 1.0 - fragCoordZ ) * 1.1 );",
    );
  };
  const proxy = new THREE.Mesh(anatomy.geometry, depth);
  proxy.matrixAutoUpdate = false;
  proxy.matrix.copy(toSpin);
  const bake = new THREE.Scene();
  bake.add(proxy, cameraFrame);
  bake.updateMatrixWorld(true);

  const previousTarget = renderer.getRenderTarget();
  const previousAlpha = renderer.getClearAlpha();
  renderer.setClearAlpha(0);
  renderer.setRenderTarget(targets[0]);
  renderer.clear();
  renderer.render(bake, camera);

  const plane = new THREE.PlaneGeometry(span, span).rotateX(Math.PI / 2);
  const blurPlane = new THREE.Mesh(plane);
  blurPlane.position.copy(group.position);
  blurPlane.position.y += 1; // just in front of the upward-looking camera
  const blurScene = new THREE.Scene();
  blurScene.add(blurPlane);
  blurScene.updateMatrixWorld(true);
  const horizontal = new THREE.ShaderMaterial({
    ...HorizontalBlurShader,
    uniforms: THREE.UniformsUtils.clone(HorizontalBlurShader.uniforms),
  });
  const vertical = new THREE.ShaderMaterial({
    ...VerticalBlurShader,
    uniforms: THREE.UniformsUtils.clone(VerticalBlurShader.uniforms),
  });
  horizontal.depthTest = vertical.depthTest = false;
  const blur = (amount: number) => {
    blurPlane.material = horizontal;
    horizontal.uniforms.tDiffuse.value = targets[0].texture;
    horizontal.uniforms.h.value = amount / resolution;
    renderer.setRenderTarget(targets[1]);
    renderer.render(blurScene, camera);
    blurPlane.material = vertical;
    vertical.uniforms.tDiffuse.value = targets[1].texture;
    vertical.uniforms.v.value = amount / resolution;
    renderer.setRenderTarget(targets[0]);
    renderer.render(blurScene, camera);
  };
  blur(3.2);
  blur(1.4);
  renderer.setRenderTarget(previousTarget);
  renderer.setClearAlpha(previousAlpha);
  depth.dispose();
  horizontal.dispose();
  vertical.dispose();

  // Radial fade: full strength under the middle of the brain, gone before
  // the poles' blurred tail would meet the bottom of the frame.
  const fadeSize = 64;
  const fade = new Uint8Array(fadeSize * fadeSize * 4);
  for (let y = 0; y < fadeSize; y++)
    for (let x = 0; x < fadeSize; x++) {
      const r = Math.hypot(
        (x + 0.5) / fadeSize - 0.5,
        (y + 0.5) / fadeSize - 0.5,
      );
      const v = Math.round(
        255 * (1 - THREE.MathUtils.smoothstep(r, 0.16, 0.34)),
      );
      fade.set([v, v, v, 255], (y * fadeSize + x) * 4);
    }
  const alphaMap = new THREE.DataTexture(fade, fadeSize, fadeSize);
  alphaMap.magFilter = alphaMap.minFilter = THREE.LinearFilter;
  alphaMap.needsUpdate = true;

  const material = new THREE.MeshBasicMaterial({
    map: targets[0].texture,
    alphaMap,
    transparent: true,
    opacity: 0.5,
    depthWrite: false,
  });
  // Screen-space fade near the canvas bottom: in poses where a pole faces
  // the camera its shadow projects low, and it should dissolve, not be cut.
  material.onBeforeCompile = (shader) => {
    shader.uniforms.fadeHeight = fadeHeight;
    shader.fragmentShader = shader.fragmentShader
      .replace("void main() {", "uniform float fadeHeight;\nvoid main() {")
      .replace(
        "#include <dithering_fragment>",
        `#include <dithering_fragment>
        gl_FragColor.a *= smoothstep(0.0, fadeHeight, gl_FragCoord.y);`,
      );
  };
  const shadow = new THREE.Mesh(plane, material);
  shadow.scale.y = -1;
  shadow.renderOrder = 0;
  group.add(shadow);
  disposables.push(plane, material, alphaMap);
  return group;
}
