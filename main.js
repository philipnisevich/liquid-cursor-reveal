// liquid cursor reveal
// A recreation of the landonorris.com hero effect (built by OFF+BRAND):
// a GPU Navier-Stokes fluid simulation is driven by the pointer, the fluid's
// density field is thresholded into a mask, and that mask reveals a second
// layer underneath the base image. The fluid dissipates, so the reveal
// "heals" closed again.
//
// Motion and mask tuning follow noth.in's fluid reveal: no vorticity
// confinement, a thin brush, slow density dissipation, and a clean
// smoothstep mask with no artificial edge noise. The torn-liquid edge comes
// from the fluid simulation itself, not from shader noise.
//
// Written from scratch on three.js. No assets or code from either site.

import * as THREE from 'three';
import { PORTRAIT_SRC, HELMET_SRC } from './images.js';

const CONFIG = {
  simResolution: 256,       // velocity/pressure grid (short side)
  dyeResolution: 512,       // density field resolution (short side)
  dt: 0.016,                // fixed timestep
  pressureIterations: 20,
  curl: 0,                  // vorticity confinement off: calm flow, no eddies
  velocityDissipation: 0.962,
  densityDissipation: 0.988, // slow fade: the reveal lingers like a puddle
  mouseForce: 5900,         // applied to the uv delta directly (per frame)
  splatRadius: 0.001,        // gaussian splat radius (uv^2 units): matches the reference's on-screen brush size (their fluid canvas is 3x the viewport tall, so their 6e-5 uv radius is ~16x larger in pixels)
  splatAmount: 1.0,         // dye injected per frame of movement
  revealSize: 3.9,          // dye gain before the mask cutoff
  edgeSoftness: 0.5,        // smoothstep lower edge (on dye * revealSize)
  edgeWidth: 0.01,          // smoothstep band: near-hard edge, still anti-aliased
};

const VERT = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

// Semi-Lagrangian advection with optional BFECC error correction.
const ADVECT_FRAG = /* glsl */ `
  precision highp float;
  varying vec2 vUv;
  uniform sampler2D uVelocity;
  uniform sampler2D uSource;
  uniform vec2 texelSize;     // velocity grid texel
  uniform float dt;
  uniform float dissipation;
  uniform float bfecc;      // 1 = full BFECC correction, 0 = plain semi-Lagrangian

  void main() {
    vec2 vel = texture2D(uVelocity, vUv).xy;
    vec2 coord = vUv - dt * vel * texelSize;
    vec4 forward = texture2D(uSource, coord);

    // BFECC: advect the result back and correct with the error.
    vec4 back = texture2D(uSource, vUv + dt * vel * texelSize);
    vec4 src = texture2D(uSource, vUv);
    vec4 corrected = forward + 0.5 * (src - back);

    // clamp to the 4-neighborhood of the source to stay stable
    vec2 t = texelSize;
    vec4 n0 = texture2D(uSource, vUv + vec2(-t.x, 0.0));
    vec4 n1 = texture2D(uSource, vUv + vec2( t.x, 0.0));
    vec4 n2 = texture2D(uSource, vUv + vec2(0.0, -t.y));
    vec4 n3 = texture2D(uSource, vUv + vec2(0.0,  t.y));
    vec4 mn = min(min(n0, n1), min(n2, n3));
    vec4 mx = max(max(n0, n1), max(n2, n3));
    corrected = clamp(corrected, mn - 0.5, mx + 0.5);

    gl_FragColor = dissipation * mix(forward, corrected, bfecc);
  }
`;

const SPLAT_FRAG = /* glsl */ `
  precision highp float;
  varying vec2 vUv;
  uniform sampler2D uTarget;
  uniform float aspectRatio;
  uniform vec3 color;
  uniform vec2 point;
  uniform float radius;

  void main() {
    vec2 p = vUv - point;
    p.x *= aspectRatio;
    vec3 splat = exp(-dot(p, p) / radius) * color;
    vec4 base = texture2D(uTarget, vUv);
    gl_FragColor = vec4(base.xyz + splat, 1.0);
  }
`;

const CURL_FRAG = /* glsl */ `
  precision highp float;
  varying vec2 vUv;
  uniform sampler2D uVelocity;
  uniform vec2 texelSize;

  void main() {
    float L = texture2D(uVelocity, vUv - vec2(texelSize.x, 0.0)).y;
    float R = texture2D(uVelocity, vUv + vec2(texelSize.x, 0.0)).y;
    float T = texture2D(uVelocity, vUv + vec2(0.0, texelSize.y)).x;
    float B = texture2D(uVelocity, vUv - vec2(0.0, texelSize.y)).x;
    float vorticity = 0.5 * ((R - L) - (T - B));
    gl_FragColor = vec4(vorticity, 0.0, 0.0, 1.0);
  }
`;

const VORTICITY_FRAG = /* glsl */ `
  precision highp float;
  varying vec2 vUv;
  uniform sampler2D uVelocity;
  uniform sampler2D uCurl;
  uniform vec2 texelSize;
  uniform float curl;
  uniform float dt;

  void main() {
    float L = texture2D(uCurl, vUv - vec2(texelSize.x, 0.0)).x;
    float R = texture2D(uCurl, vUv + vec2(texelSize.x, 0.0)).x;
    float T = texture2D(uCurl, vUv + vec2(0.0, texelSize.y)).x;
    float B = texture2D(uCurl, vUv - vec2(0.0, texelSize.y)).x;
    float C = texture2D(uCurl, vUv).x;

    vec2 force = 0.5 * vec2(abs(T) - abs(B), abs(R) - abs(L));
    force /= length(force) + 0.0001;
    force *= curl * C;
    force.y *= -1.0;

    vec2 velocity = texture2D(uVelocity, vUv).xy + force * dt;
    velocity = clamp(velocity, vec2(-1000.0), vec2(1000.0));
    gl_FragColor = vec4(velocity, 0.0, 1.0);
  }
`;

const DIVERGENCE_FRAG = /* glsl */ `
  precision highp float;
  varying vec2 vUv;
  uniform sampler2D uVelocity;
  uniform vec2 texelSize;

  void main() {
    float L = texture2D(uVelocity, vUv - vec2(texelSize.x, 0.0)).x;
    float R = texture2D(uVelocity, vUv + vec2(texelSize.x, 0.0)).x;
    float T = texture2D(uVelocity, vUv + vec2(0.0, texelSize.y)).y;
    float B = texture2D(uVelocity, vUv - vec2(0.0, texelSize.y)).y;
    vec2 C = texture2D(uVelocity, vUv).xy;
    if (vUv.x - texelSize.x < 0.0) { L = -C.x; }
    if (vUv.x + texelSize.x > 1.0) { R = -C.x; }
    if (vUv.y - texelSize.y < 0.0) { B = -C.y; }
    if (vUv.y + texelSize.y > 1.0) { T = -C.y; }
    float div = 0.5 * (R - L + T - B);
    gl_FragColor = vec4(div, 0.0, 0.0, 1.0);
  }
`;

const PRESSURE_FRAG = /* glsl */ `
  precision highp float;
  varying vec2 vUv;
  uniform sampler2D uPressure;
  uniform sampler2D uDivergence;
  uniform vec2 texelSize;

  void main() {
    float L = texture2D(uPressure, vUv - vec2(texelSize.x, 0.0)).x;
    float R = texture2D(uPressure, vUv + vec2(texelSize.x, 0.0)).x;
    float T = texture2D(uPressure, vUv + vec2(0.0, texelSize.y)).x;
    float B = texture2D(uPressure, vUv - vec2(0.0, texelSize.y)).x;
    float divergence = texture2D(uDivergence, vUv).x;
    float pressure = (L + R + T + B - divergence) * 0.25;
    gl_FragColor = vec4(pressure, 0.0, 0.0, 1.0);
  }
`;

const GRADIENT_SUBTRACT_FRAG = /* glsl */ `
  precision highp float;
  varying vec2 vUv;
  uniform sampler2D uPressure;
  uniform sampler2D uVelocity;
  uniform vec2 texelSize;

  void main() {
    float L = texture2D(uPressure, vUv - vec2(texelSize.x, 0.0)).x;
    float R = texture2D(uPressure, vUv + vec2(texelSize.x, 0.0)).x;
    float T = texture2D(uPressure, vUv + vec2(0.0, texelSize.y)).x;
    float B = texture2D(uPressure, vUv - vec2(0.0, texelSize.y)).x;
    vec2 velocity = texture2D(uVelocity, vUv).xy - 0.5 * vec2(R - L, T - B);
    gl_FragColor = vec4(velocity, 0.0, 1.0);
  }
`;

const COMPOSITE_FRAG = /* glsl */ `
  precision highp float;
  varying vec2 vUv;
  uniform sampler2D tBase;
  uniform sampler2D tReveal;
  uniform sampler2D tDye;
  uniform vec2 coverScale;   // maps screen uv -> image uv (cover fit)
  uniform float revealSize;
  uniform float edgeSoftness;
  uniform float edgeWidth;

  void main() {
    vec2 imgUv = (vUv - 0.5) * coverScale + 0.5;

    float d = texture2D(tDye, vUv).r;
    // clean liquid edge: the fluid's own ragged silhouette, amplified and
    // cut by a near-hard smoothstep. no added noise, so the edge only moves
    // when the fluid does
    float raw = d * revealSize;
    float mask = clamp(smoothstep(edgeSoftness, edgeSoftness + edgeWidth, raw), 0.0, 1.0);

    vec4 base = texture2D(tBase, imgUv);
    vec4 reveal = texture2D(tReveal, imgUv);

    // lift the reveal layer so it reads clearly against the base
    float lum = dot(reveal.rgb, vec3(0.299, 0.587, 0.114));
    reveal.rgb = clamp(mix(vec3(lum), reveal.rgb, 1.3) * 1.08, 0.0, 1.0);

    gl_FragColor = mix(base, reveal, mask);
  }
`;

function fail() {
  document.getElementById('fallback').style.display = 'flex';
}

function main() {
  const container = document.getElementById('app');
  const renderer = new THREE.WebGLRenderer({ antialias: false, alpha: false });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.autoClear = false;
  container.appendChild(renderer.domElement);

  const gl = renderer.getContext();
  const isWebGL2 = renderer.capabilities.isWebGL2;
  if (!isWebGL2) { fail(); return; }
  gl.getExtension('OES_texture_float_linear');
  // half-float render targets with linear filtering are core in WebGL2
  const rtType = THREE.HalfFloatType;

  // ---- fullscreen triangle --------------------------------------------
  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array([
    -1, -1, 0, 3, -1, 0, -1, 3, 0,
  ]), 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(new Float32Array([
    0, 0, 2, 0, 0, 2,
  ]), 2));
  const quad = new THREE.Mesh(geo, null);
  quad.frustumCulled = false;
  const scene = new THREE.Scene();
  scene.add(quad);

  function blit(material, target) {
    quad.material = material;
    renderer.setRenderTarget(target);
    renderer.render(scene, camera);
  }

  // ---- render targets ---------------------------------------------------
  function createFBO(w, h, filter) {
    const f = filter || THREE.LinearFilter;
    return new THREE.WebGLRenderTarget(w, h, {
      wrapS: THREE.ClampToEdgeWrapping,
      wrapT: THREE.ClampToEdgeWrapping,
      minFilter: f,
      magFilter: f,
      format: THREE.RGBAFormat,
      type: rtType,
      depthBuffer: false,
      stencilBuffer: false,
    });
  }
  function createDoubleFBO(w, h, filter) {
    const a = createFBO(w, h, filter);
    const b = createFBO(w, h, filter);
    return {
      read: a, write: b,
      swap() { const t = this.read; this.read = this.write; this.write = t; },
    };
  }

  // the reference uses SQUARE fluid grids regardless of canvas aspect
  // (256x256 sim, 512x512 dye): advection distances are isotropic in uv,
  // which is part of how the streak spreads and sloshes the way it does
  function resolution(shortSide) {
    return { w: shortSide, h: shortSide };
  }

  const simSize = resolution(CONFIG.simResolution);
  const dyeSize = resolution(CONFIG.dyeResolution);

  const velocity = createDoubleFBO(simSize.w, simSize.h);
  const pressure = createDoubleFBO(simSize.w, simSize.h, THREE.NearestFilter);
  const divergence = createFBO(simSize.w, simSize.h, THREE.NearestFilter);
  const curl = createFBO(simSize.w, simSize.h, THREE.NearestFilter);
  const dye = createDoubleFBO(dyeSize.w, dyeSize.h);

  const simTexel = new THREE.Vector2(1 / simSize.w, 1 / simSize.h);
  const dyeTexel = new THREE.Vector2(1 / dyeSize.w, 1 / dyeSize.h);

  // ---- shader materials -------------------------------------------------
  function program(frag, uniforms) {
    return new THREE.ShaderMaterial({
      vertexShader: VERT,
      fragmentShader: frag,
      uniforms,
      depthTest: false,
      depthWrite: false,
      blending: THREE.NoBlending,
    });
  }

  // NOTE: advection dt is 1.0, matching the reference bundle (its uDt is
  // initialized to 1 and never reassigned). The fluid moves vel * texelSize
  // per frame, not 0.016 * vel * texelSize: that ~60x stronger advection is
  // what makes the reveal slosh and spread like water instead of drawing a
  // thin static line.
  const advectMat = program(ADVECT_FRAG, {
    uVelocity: { value: null },
    uSource: { value: null },
    texelSize: { value: simTexel },
    dt: { value: 1.0 },
    dissipation: { value: 1.0 },
    bfecc: { value: 1.0 },
  });
  const splatMat = program(SPLAT_FRAG, {
    uTarget: { value: null },
    aspectRatio: { value: window.innerWidth / window.innerHeight },
    color: { value: new THREE.Vector3() },
    point: { value: new THREE.Vector2() },
    radius: { value: CONFIG.splatRadius },
  });
  const curlMat = program(CURL_FRAG, {
    uVelocity: { value: null },
    texelSize: { value: simTexel },
  });
  const vorticityMat = program(VORTICITY_FRAG, {
    uVelocity: { value: null },
    uCurl: { value: null },
    texelSize: { value: simTexel },
    curl: { value: CONFIG.curl },
    dt: { value: CONFIG.dt },
  });
  const divergenceMat = program(DIVERGENCE_FRAG, {
    uVelocity: { value: null },
    texelSize: { value: simTexel },
  });
  const pressureMat = program(PRESSURE_FRAG, {
    uPressure: { value: null },
    uDivergence: { value: null },
    texelSize: { value: simTexel },
  });
  const gradientMat = program(GRADIENT_SUBTRACT_FRAG, {
    uPressure: { value: null },
    uVelocity: { value: null },
    texelSize: { value: simTexel },
  });

  // ---- images ------------------------------------------------------------
  const loader = new THREE.TextureLoader();
  function loadTexture(url) {
    return new Promise((resolve) => {
      loader.load(url, (tex) => {
        tex.minFilter = THREE.LinearFilter;
        tex.magFilter = THREE.LinearFilter;
        tex.generateMipmaps = false;
        resolve(tex);
      }, undefined, () => resolve(null));
    });
  }

  const compositeMat = program(COMPOSITE_FRAG, {
    tBase: { value: null },
    tReveal: { value: null },
    tDye: { value: null },
    coverScale: { value: new THREE.Vector2(1, 1) },
    revealSize: { value: CONFIG.revealSize },
    edgeSoftness: { value: CONFIG.edgeSoftness },
    edgeWidth: { value: CONFIG.edgeWidth },
  });

  function updateCoverScale(imgAspect) {
    const screenA = window.innerWidth / window.innerHeight;
    const s = compositeMat.uniforms.coverScale.value;
    if (screenA > imgAspect) {
      s.set(1, imgAspect / screenA);
    } else {
      s.set(screenA / imgAspect, 1);
    }
  }

  // ---- pointer -----------------------------------------------------------
  const pointer = {
    x: 0.5, y: 0.5,   // latest pointer position
    px: 0.5, py: 0.5, // position at the last splat
    moved: false,
    interacted: false,
  };

  function onMove(clientX, clientY) {
    const rect = renderer.domElement.getBoundingClientRect();
    pointer.x = (clientX - rect.left) / rect.width;
    pointer.y = 1.0 - (clientY - rect.top) / rect.height;
    pointer.moved = true;
    pointer.interacted = true;
  }
  window.addEventListener('pointermove', (e) => onMove(e.clientX, e.clientY), { passive: true });
  window.addEventListener('touchmove', (e) => {
    if (e.touches.length > 0) onMove(e.touches[0].clientX, e.touches[0].clientY);
  }, { passive: true });

  function splat(x, y, dx, dy, amount) {
    // velocity
    splatMat.uniforms.uTarget.value = velocity.read.texture;
    splatMat.uniforms.aspectRatio.value = window.innerWidth / window.innerHeight;
    splatMat.uniforms.point.value.set(x, y);
    splatMat.uniforms.radius.value = CONFIG.splatRadius;
    splatMat.uniforms.color.value.set(dx, dy, 0);
    blit(splatMat, velocity.write);
    velocity.swap();
    // dye
    splatMat.uniforms.uTarget.value = dye.read.texture;
    splatMat.uniforms.color.value.set(amount, amount, amount);
    blit(splatMat, dye.write);
    dye.swap();
  }

  // intro sweep so the effect demos itself on load (stops on first real input)
  const intro = { t: 0, active: true, lastX: 0.5, lastY: 0.5 };

  // flat per-frame dissipation, matching the reference (noth.in): the sim
  // advances one fixed step per frame, so decay is per frame too
  function step() {
    const velDecay = CONFIG.velocityDissipation;
    const dyeDecay = CONFIG.densityDissipation;
    // intro autopilot
    if (intro.active) {
      if (pointer.interacted) { intro.active = false; }
      else if (intro.t < 2.6) {
        intro.t += CONFIG.dt;
        const a = intro.t * 2.2;
        const x = 0.5 + 0.3 * Math.sin(a);
        const y = 0.55 + 0.24 * Math.sin(a * 1.7);
        const dx = x - intro.lastX;
        const dy = y - intro.lastY;
        if (Math.abs(dx) + Math.abs(dy) > 0.0001) {
          splat(x, y, dx * CONFIG.mouseForce, dy * CONFIG.mouseForce, CONFIG.splatAmount * 0.9);
        }
        intro.lastX = x;
        intro.lastY = y;
      }
    }

    if (pointer.moved) {
      const dx = pointer.x - pointer.px;
      const dy = pointer.y - pointer.py;
      splat(pointer.x, pointer.y, dx * CONFIG.mouseForce, dy * CONFIG.mouseForce, CONFIG.splatAmount);
      pointer.px = pointer.x;
      pointer.py = pointer.y;
      pointer.moved = false;
    }

    // curl + vorticity confinement (curl: 0 keeps the flow calm)
    curlMat.uniforms.uVelocity.value = velocity.read.texture;
    blit(curlMat, curl);

    vorticityMat.uniforms.uVelocity.value = velocity.read.texture;
    vorticityMat.uniforms.uCurl.value = curl.texture;
    blit(vorticityMat, velocity.write);
    velocity.swap();

    // advect velocity with the raw splat force still in it, before the
    // pressure projection (plain advection: smooth, no sharpening)
    advectMat.uniforms.texelSize.value = simTexel;
    advectMat.uniforms.uVelocity.value = velocity.read.texture;
    advectMat.uniforms.uSource.value = velocity.read.texture;
    advectMat.uniforms.dissipation.value = velDecay;
    advectMat.uniforms.bfecc.value = 0.0;
    blit(advectMat, velocity.write);
    velocity.swap();

    // advect dye; the dye grid's own texel size keeps the streak where the
    // stroke put it instead of flinging it downwind
    advectMat.uniforms.texelSize.value = dyeTexel;
    advectMat.uniforms.uVelocity.value = velocity.read.texture;
    advectMat.uniforms.uSource.value = dye.read.texture;
    advectMat.uniforms.dissipation.value = dyeDecay;
    advectMat.uniforms.bfecc.value = 0.0;
    blit(advectMat, dye.write);
    dye.swap();
    advectMat.uniforms.texelSize.value = simTexel;

    // divergence
    divergenceMat.uniforms.uVelocity.value = velocity.read.texture;
    blit(divergenceMat, divergence);

    // pressure solve from a clean field each frame
    renderer.setRenderTarget(pressure.read);
    renderer.clear(true, false, false);
    renderer.setRenderTarget(null);
    pressureMat.uniforms.uDivergence.value = divergence.texture;
    for (let i = 0; i < CONFIG.pressureIterations; i++) {
      pressureMat.uniforms.uPressure.value = pressure.read.texture;
      blit(pressureMat, pressure.write);
      pressure.swap();
    }

    // subtract pressure gradient
    gradientMat.uniforms.uPressure.value = pressure.read.texture;
    gradientMat.uniforms.uVelocity.value = velocity.read.texture;
    blit(gradientMat, velocity.write);
    velocity.swap();
  }

  function render() {
    compositeMat.uniforms.tDye.value = dye.read.texture;
    blit(compositeMat, null);
  }

  Promise.all([loadTexture(PORTRAIT_SRC), loadTexture(HELMET_SRC)]).then(([base, reveal]) => {
    if (!base || !reveal) { fail(); return; }
    compositeMat.uniforms.tBase.value = base;
    compositeMat.uniforms.tReveal.value = reveal;
    updateCoverScale(base.image.width / base.image.height);

    window.addEventListener('resize', () => {
      renderer.setSize(window.innerWidth, window.innerHeight);
      updateCoverScale(base.image.width / base.image.height);
    });

    renderer.setAnimationLoop(() => {
      step();
      render();
    });
  });
}

try {
  main();
} catch (e) {
  console.error(e);
  fail();
}
