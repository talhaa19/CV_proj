/** Genuine MRI on decorative zero-thickness glass. Spacing is illustrative.
 * Image and supporting glass share one fragment pass, avoiding z-fighting.
 * Parallel nonintersecting sheets are composited back-to-front. */
export async function mountSliceStack(canvas, options = {}) {
  const gl = canvas.getContext("webgl", {
    alpha: true,
    antialias: true,
    premultipliedAlpha: true,
  });
  if (!gl) throw Error("WebGL unavailable");
  const DEFAULT = 0.48;
  let disposed = false,
    lost = false,
    visible = true,
    frame = 0,
    lastFrame = 0,
    previous = 0,
    elapsed = 0;
  let yaw = -0.63,
    pitch = 0.32,
    zoom = 1,
    target = DEFAULT,
    opacity = 1,
    drag = null,
    interacted = -Infinity,
    intro = true;
  const vertex = `attribute vec2 p; varying vec2 point;
    uniform float yaw,pitch,height,scale,aspect,ground;
    void main(){point=p;vec3 v=vec3(p.x*1.9*(1.0+ground*.55),height,p.y*1.9*(1.0+ground*.55));
      float c=cos(yaw),s=sin(yaw);v=vec3(c*v.x+s*v.z,v.y,-s*v.x+c*v.z);
      c=cos(pitch);s=sin(pitch);v=vec3(v.x,c*v.y-s*v.z,s*v.y+c*v.z);
      gl_Position=vec4(v.x*scale/aspect,v.y*scale,0.0,1.0);}`;
  const fragment = `precision highp float;varying vec2 point;uniform sampler2D tex;
    uniform float opacity,feather,ground,layer;
    float roundedBox(vec2 p){vec2 q=abs(p)-vec2(.925);return length(max(q,0.0))+min(max(q.x,q.y),0.0)-.075;}
    void main(){
      if(ground>.5){float a=exp(-dot(point,point)*4.0)*.17;gl_FragColor=vec4(vec3(.19,.39,.32)*a,a);return;}
      float d=roundedBox(point),coverage=1.0-smoothstep(-feather,feather,d);
      float rim=(1.0-smoothstep(feather,feather*2.8,abs(d+.008)))*coverage;
      float reflection=pow(max(0.0,1.0-abs(point.x*.35+point.y*.65-.38)),12.0);
      vec3 glass=mix(vec3(.08,.35,.27),vec3(.37,.62,.47),.5+point.y*.22);
      float a=(.11+reflection*.10+layer*.009)*coverage;vec3 color=glass*a;
      float edge=rim*(.65+max(0.0,point.x+point.y)*.12);
      vec3 rimColor=mix(vec3(.18,.47,.35),vec3(.88,.97,.87),smoothstep(-.4,.8,point.x-point.y));
      color=mix(color,rimColor,edge);a=edge+a*(1.0-edge);
      vec2 uv=vec2((point.x/1.12+1.0)*.5,(1.0-point.y/1.12)*.5);
      float inside=step(0.0,uv.x)*step(uv.x,1.0)*step(0.0,uv.y)*step(uv.y,1.0);
      vec4 mri=texture2D(tex,clamp(uv,0.0,1.0));
      // Artistic optical-density transfer of genuine intensity samples.
      // Low-intensity edge voxels become transparent rather than black outlines.
      vec3 source=mri.rgb/max(mri.a,.0001);
      float intensity=dot(source,vec3(.299,.587,.114));
      float chroma=max(source.r,max(source.g,source.b))-min(source.r,min(source.g,source.b));
      float prediction=smoothstep(.012,.055,chroma);
      vec3 tissue=mix(vec3(.015,.075,.055),vec3(.66,.82,.72),pow(intensity,.82));
      vec3 predictionInk=clamp(source+(source-vec3(intensity))*.65,0.0,1.0);
      vec3 ink=mix(tissue,predictionInk,prediction);
      float imageAlpha=mri.a*inside*mix(.28+.68*sqrt(intensity),.96,prediction);
      color=ink*imageAlpha+color*(1.0-imageAlpha);a=imageAlpha+a*(1.0-imageAlpha);
      gl_FragColor=vec4(color*opacity,a*opacity);}`;
  function shader(type, source) {
    const s = gl.createShader(type);
    gl.shaderSource(s, source);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      const error = gl.getShaderInfoLog(s);
      gl.deleteShader(s);
      throw Error(error);
    }
    return s;
  }
  const vert = shader(gl.VERTEX_SHADER, vertex),
    frag = shader(gl.FRAGMENT_SHADER, fragment),
    program = gl.createProgram();
  gl.attachShader(program, vert);
  gl.attachShader(program, frag);
  gl.linkProgram(program);
  gl.deleteShader(vert);
  gl.deleteShader(frag);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS))
    throw Error(gl.getProgramInfoLog(program));
  const buffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
  gl.bufferData(
    gl.ARRAY_BUFFER,
    new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]),
    gl.STATIC_DRAW,
  );
  const textures = [],
    anisotropy = gl.getExtension("EXT_texture_filter_anisotropic");
  async function load(url) {
    const im = new Image();
    im.crossOrigin = "anonymous";
    im.src = url;
    await im.decode();
    if (disposed) throw Error("Disposed");
    const t = gl.createTexture();
    textures.push(t);
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, im);
    const pot =
      (im.width & (im.width - 1)) === 0 && (im.height & (im.height - 1)) === 0;
    if (pot) gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(
      gl.TEXTURE_2D,
      gl.TEXTURE_MIN_FILTER,
      pot ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR,
    );
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    if (anisotropy)
      gl.texParameterf(
        gl.TEXTURE_2D,
        anisotropy.TEXTURE_MAX_ANISOTROPY_EXT,
        Math.min(8, gl.getParameter(anisotropy.MAX_TEXTURE_MAX_ANISOTROPY_EXT)),
      );
    return t;
  }
  let ordered;
  try {
    ordered = await Promise.all((options.textures ?? []).map(load));
    if (!ordered.length) throw Error("Real MRI textures required");
  } catch (e) {
    textures.forEach((t) => gl.deleteTexture(t));
    gl.deleteBuffer(buffer);
    gl.deleteProgram(program);
    throw e;
  }
  const u = Object.fromEntries(
    [
      "yaw",
      "pitch",
      "height",
      "scale",
      "aspect",
      "opacity",
      "feather",
      "ground",
      "layer",
      "tex",
    ].map((k) => [k, gl.getUniformLocation(program, k)]),
  );
  const loc = gl.getAttribLocation(program, "p");
  // Fit the full allowed angle/separation envelope once: no camera pumping.
  let extentX = 0,
    extentY = 0;
  for (const y of [-1.05, -0.63, -0.21])
    for (const p of [0.24, 0.32, 0.44])
      for (const x of [-1, 1])
        for (const z of [-1, 1])
          for (const side of [-1, 1]) {
            const rz = (-Math.sin(y) * x + Math.cos(y) * z) * 1.9;
            extentX = Math.max(
              extentX,
              Math.abs(Math.cos(y) * x + Math.sin(y) * z) * 1.9,
            );
            extentY = Math.max(
              extentY,
              Math.abs(
                (Math.cos(p) * side * (ordered.length - 1) * 0.6) / 2 -
                  Math.sin(p) * rz,
              ),
            );
          }
  function schedule() {
    if (!frame && !disposed && !lost && visible && !document.hidden)
      frame = requestAnimationFrame(render);
  }
  function render(time) {
    frame = 0;
    if (disposed || lost || !visible || document.hidden) {
      previous = 0;
      return;
    }
    if (time - lastFrame < 32) {
      schedule();
      return;
    }
    if (previous) elapsed += Math.min(0.08, (time - previous) / 1000);
    previous = time;
    lastFrame = time;
    const progress = Math.min(1, elapsed / 1.65),
      ease = 1 - Math.pow(1 - progress, 3);
    const spread = intro ? 0.035 + (target - 0.035) * ease : target;
    if (progress === 1) intro = false;
    const idle = Math.min(1, Math.max(0, (time - interacted - 5000) / 2200));
    const angle =
      yaw + (drag ? 0 : Math.sin((elapsed * Math.PI) / 10) * 0.075 * idle);
    const dpr = Math.min(devicePixelRatio || 1, 2),
      w = Math.max(1, Math.round(canvas.clientWidth * dpr)),
      h = Math.max(1, Math.round(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const aspect = w / h,
      scale =
        (Math.min((aspect * 0.9) / extentX, 0.84 / extentY) * zoom) / 1.05;
    gl.viewport(0, 0, w, h);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.useProgram(program);
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.disable(gl.DEPTH_TEST);
    gl.depthMask(false);
    gl.uniform1i(u.tex, 0);
    gl.activeTexture(gl.TEXTURE0);
    for (const [k, v] of Object.entries({
      yaw: angle,
      pitch,
      scale,
      aspect,
      opacity,
      feather: 1.5 / (h * scale),
    }))
      gl.uniform1f(u[k], v);
    gl.uniform1f(u.ground, 1);
    gl.uniform1f(u.height, (-(ordered.length - 1) * target) / 2 - 0.17);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.uniform1f(u.ground, 0);
    for (let i = 0; i < ordered.length; i++) {
      gl.bindTexture(gl.TEXTURE_2D, ordered[i]);
      gl.uniform1f(u.height, (i - (ordered.length - 1) / 2) * spread);
      gl.uniform1f(u.layer, i / (ordered.length - 1));
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }
    canvas.dataset.rendered = "true";
    canvas.dataset.motion = intro
      ? "separating"
      : drag || idle === 0
        ? "paused"
        : "idle";
    canvas.dataset.spread = spread.toFixed(4);
    canvas.dataset.yaw = angle.toFixed(4);
    let maxX = 0,
      maxY = 0;
    for (const x of [-1, 1])
      for (const z of [-1, 1])
        for (const side of [-1, 1]) {
          const rz = (-Math.sin(angle) * x + Math.cos(angle) * z) * 1.9;
          maxX = Math.max(
            maxX,
            Math.abs(
              ((Math.cos(angle) * x + Math.sin(angle) * z) * 1.9 * scale) /
                aspect,
            ),
          );
          maxY = Math.max(
            maxY,
            Math.abs(
              ((Math.cos(pitch) * side * (ordered.length - 1) * spread) / 2 -
                Math.sin(pitch) * rz) *
                scale,
            ),
          );
        }
    canvas.dataset.bounds = JSON.stringify([maxX, maxY]);
    schedule();
  }
  function interaction() {
    interacted = performance.now();
    intro = false;
    schedule();
  }
  function reset() {
    yaw = -0.63;
    pitch = 0.32;
    zoom = 1;
    target = DEFAULT;
    opacity = 1;
    interacted = performance.now();
    schedule();
  }
  const handlers = {
    pointerdown(e) {
      interaction();
      drag = [e.clientX, e.clientY];
      canvas.setPointerCapture(e.pointerId);
    },
    pointermove(e) {
      if (!drag) return;
      yaw = Math.max(
        -0.975,
        Math.min(-0.285, yaw + (e.clientX - drag[0]) * 0.005),
      );
      pitch = Math.max(
        0.24,
        Math.min(0.44, pitch + (e.clientY - drag[1]) * 0.0015),
      );
      drag = [e.clientX, e.clientY];
      interaction();
    },
    pointerup() {
      drag = null;
      interaction();
    },
    pointercancel() {
      drag = null;
      interaction();
    },
    keydown(e) {
      if (
        ![
          "ArrowLeft",
          "ArrowRight",
          "ArrowUp",
          "ArrowDown",
          "Home",
          "+",
          "-",
          "=",
        ].includes(e.key)
      )
        return;
      e.preventDefault();
      interaction();
      if (e.key === "Home") reset();
      else if (e.key === "ArrowLeft") yaw = Math.max(-0.975, yaw - 0.05);
      else if (e.key === "ArrowRight") yaw = Math.min(-0.285, yaw + 0.05);
      else if (e.key === "ArrowUp") pitch = Math.min(0.44, pitch + 0.04);
      else if (e.key === "ArrowDown") pitch = Math.max(0.24, pitch - 0.04);
      else
        zoom = Math.max(
          0.86,
          Math.min(1.05, zoom + (e.key === "-" ? -0.04 : 0.04)),
        );
    },
    wheel(e) {
      if (!e.ctrlKey && !e.metaKey) return;
      e.preventDefault();
      interaction();
      zoom = Math.max(0.86, Math.min(1.05, zoom - e.deltaY * 0.0006));
    },
    webglcontextlost(e) {
      e.preventDefault();
      lost = true;
      cancelAnimationFrame(frame);
      frame = 0;
      options.onError?.(Error("WebGL context lost; show static fallback"));
    },
    webglcontextrestored() {
      options.onError?.(
        Error("WebGL context restored; remount to recreate resources"),
      );
    },
  };
  for (const [event, fn] of Object.entries(handlers))
    canvas.addEventListener(
      event,
      fn,
      event === "wheel" ? { passive: false } : undefined,
    );
  const resize = new ResizeObserver(schedule);
  resize.observe(canvas);
  const intersection = new IntersectionObserver((entries) => {
    visible = entries[0].isIntersecting;
    if (visible) schedule();
  });
  intersection.observe(canvas);
  document.addEventListener("visibilitychange", schedule);
  schedule();
  return {
    setSpread(v) {
      target = Math.max(0.16, Math.min(0.6, Number(v)));
      interaction();
    },
    setOpacity(v) {
      opacity = Math.max(0.1, Math.min(1, Number(v)));
      schedule();
    },
    setZoom(v) {
      zoom = Math.max(0.86, Math.min(1.05, Number(v)));
      interaction();
    },
    reset,
    dispose() {
      disposed = true;
      cancelAnimationFrame(frame);
      resize.disconnect();
      intersection.disconnect();
      document.removeEventListener("visibilitychange", schedule);
      for (const [event, fn] of Object.entries(handlers))
        canvas.removeEventListener(event, fn);
      textures.forEach((t) => gl.deleteTexture(t));
      gl.deleteBuffer(buffer);
      gl.deleteProgram(program);
    },
  };
}
