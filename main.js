// liquid cursor reveal
// A recreation of the landonorris.com hero effect (built by OFF+BRAND):
// a GPU Navier-Stokes fluid simulation is driven by the pointer, the fluid's
// density field is hard-thresholded (step) into a mask, and that mask reveals
// a second layer underneath the base image. The fluid dissipates, so the
// reveal "heals" closed again.
//
// Written from scratch on three.js. No assets or code from the original site.

import * as THREE from 'three';
import { PORTRAIT_SRC, HELMET_SRC } from './images.js';

const CONFIG = {
  simResolution: 160,       // velocity/pressure grid (short side)
  dyeResolution: 768,       // density field resolution (short side)
  dt: 0.014,                // fixed timestep, matches the original's 0.014
  pressureIterations: 22,
  curl: 22,                 // vorticity confinement: swirls the trail into eddies
  velocityDissipation: 0.96,
  densityDissipation: 0.972, // ~ the original's 0.96: how fast the reveal heals
  mouseForce: 6000,         // applied to the uv delta directly (per frame)
  splatRadius: 0.010,       // gaussian splat radius (uv^2 units): broad brush
  splatAmount: 1.2,         // dye injected per frame of movement
  threshold: 0.07,          // step() cutoff for the mask (~ original's 0.1)
  edgeNoise: 0.85,          // per-pixel threshold wobble: ragged torn edge
  edgeNoiseScale: 8.0,      // spatial frequency of the largest edge lobes
  refract: 0.00015,         // uv distortion inside the revealed region
};

const VERT = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

// Semi-Lagrangian advection with BFECC error correction (sharper, closer to
// the original, which ships an isBFECC uniform).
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
  uniform sampler2D tVelocity;
  uniform vec2 coverScale;   // maps screen uv -> image uv (cover fit)
  uniform float threshold;
  uniform float refract;
  uniform float edgeNoise;
  uniform float edgeNoiseScale;
  uniform float time;

  float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
  float vnoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x),
               mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x), f.y);
  }

  void main() {
    vec2 imgUv = (vUv - 0.5) * coverScale + 0.5;

    float d = texture2D(tDye, vUv).r;
    // wobble the cutoff per-pixel so the hard step produces a torn liquid
    // edge instead of a smooth gaussian outline; the dense core of the trail
    // stays well above the highest wobbled threshold, so the interior of the
    // reveal remains coherent
    // three octaves: broad finger-like lobes + mid wobble + fine tear,
    // drifting slowly in time so the edge crawls like liquid
    vec2 np = vUv * edgeNoiseScale + vec2(time * 0.11, -time * 0.07);
    float n = vnoise(np) * 0.5
            + vnoise(np * 2.7 + 13.7) * 0.33
            + vnoise(np * 5.9 + 41.3) * 0.17;
    float th = threshold * mix(1.0 - edgeNoise, 1.0 + edgeNoise, n);
    float mask = step(th, d);

    vec2 vel = texture2D(tVelocity, vUv).xy;
    vec2 revealUv = imgUv + vel * refract * mask;

    vec4 base = texture2D(tBase, imgUv);
    vec4 reveal = texture2D(tReveal, revealUv);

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
  function createFBO(w, h) {
    return new THREE.WebGLRenderTarget(w, h, {
      wrapS: THREE.ClampToEdgeWrapping,
      wrapT: THREE.ClampToEdgeWrapping,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      format: THREE.RGBAFormat,
      type: rtType,
      depthBuffer: false,
      stencilBuffer: false,
    });
  }
  function createDoubleFBO(w, h) {
    const a = createFBO(w, h);
    const b = createFBO(w, h);
    return {
      read: a, write: b,
      swap() { const t = this.read; this.read = this.write; this.write = t; },
    };
  }

  function resolution(shortSide) {
    const aspect = window.innerWidth / window.innerHeight;
    return aspect >= 1
      ? { w: Math.round(shortSide * aspect), h: shortSide }
      : { w: shortSide, h: Math.round(shortSide / aspect) };
  }

  const simSize = resolution(CONFIG.simResolution);
  const dyeSize = resolution(CONFIG.dyeResolution);

  const velocity = createDoubleFBO(simSize.w, simSize.h);
  const pressure = createDoubleFBO(simSize.w, simSize.h);
  const divergence = createFBO(simSize.w, simSize.h);
  const curl = createFBO(simSize.w, simSize.h);
  const dye = createDoubleFBO(dyeSize.w, dyeSize.h);

  const simTexel = new THREE.Vector2(1 / simSize.w, 1 / simSize.h);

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

  const advectMat = program(ADVECT_FRAG, {
    uVelocity: { value: null },
    uSource: { value: null },
    texelSize: { value: simTexel },
    dt: { value: CONFIG.dt },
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
    tVelocity: { value: null },
    coverScale: { value: new THREE.Vector2(1, 1) },
    threshold: { value: CONFIG.threshold },
    edgeNoise: { value: CONFIG.edgeNoise },
    edgeNoiseScale: { value: CONFIG.edgeNoiseScale },
    time: { value: 0 },
    refract: { value: CONFIG.refract },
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
    px: 0.5, py: 0.5, // last splatted position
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

  function splat(x, y, dx, dy, amount, radiusScale) {
    // velocity
    splatMat.uniforms.uTarget.value = velocity.read.texture;
    splatMat.uniforms.aspectRatio.value = window.innerWidth / window.innerHeight;
    splatMat.uniforms.point.value.set(x, y);
    splatMat.uniforms.radius.value = CONFIG.splatRadius * (radiusScale || 1.0);
    splatMat.uniforms.color.value.set(dx, dy, 0);
    blit(splatMat, velocity.write);
    velocity.swap();
    // dye
    splatMat.uniforms.uTarget.value = dye.read.texture;
    splatMat.uniforms.color.value.set(amount, amount, amount);
    blit(splatMat, dye.write);
    dye.swap();
  }

  // splat along the segment from the last splatted position to the latest
  // pointer position, so fast drags leave a continuous liquid trail
  function splatSegment(x0, y0, x1, y1, amount) {
    const dx = x1 - x0;
    const dy = y1 - y0;
    const dist = Math.hypot(dx, dy);
    if (dist < 0.0001) return;
    const n = Math.min(24, Math.max(1, Math.ceil(dist / 0.004)));
    // spread force and dye across the sub-splats so segment length doesn't
    // multiply what one frame of movement injects
    const fx = (dx * CONFIG.mouseForce) / n;
    const fy = (dy * CONFIG.mouseForce) / n;
    const amt = amount / n;
    for (let i = 1; i <= n; i++) {
      const t = i / n;
      // jitter the brush size along the stroke so the trail edge is organic
      splat(x0 + dx * t, y0 + dy * t, fx, fy, amt, 0.75 + Math.random() * 0.55);
    }
  }

  // intro sweep so the effect demos itself on load (stops on first real input)
  const intro = { t: 0, active: true, lastX: 0.5, lastY: 0.5 };

  // frame-rate aware dissipation: CONFIG values are per 60fps frame
  let lastTime = performance.now();
  function decayFactor(perFrame) {
    const now = performance.now();
    const elapsed = Math.min(100, now - lastTime);
    return Math.pow(perFrame, elapsed / (CONFIG.dt * 1000));
  }

  function step() {
    const velDecay = decayFactor(CONFIG.velocityDissipation);
    const dyeDecay = decayFactor(CONFIG.densityDissipation);
    lastTime = performance.now();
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
      splatSegment(pointer.px, pointer.py, pointer.x, pointer.y, CONFIG.splatAmount);
      pointer.px = pointer.x;
      pointer.py = pointer.y;
      pointer.moved = false;
    }

    // curl + vorticity confinement
    curlMat.uniforms.uVelocity.value = velocity.read.texture;
    blit(curlMat, curl);

    vorticityMat.uniforms.uVelocity.value = velocity.read.texture;
    vorticityMat.uniforms.uCurl.value = curl.texture;
    blit(vorticityMat, velocity.write);
    velocity.swap();

    // divergence
    divergenceMat.uniforms.uVelocity.value = velocity.read.texture;
    blit(divergenceMat, divergence);

    // pressure solve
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

    // advect velocity (BFECC keeps the swirl sharp)
    advectMat.uniforms.uVelocity.value = velocity.read.texture;
    advectMat.uniforms.uSource.value = velocity.read.texture;
    advectMat.uniforms.dissipation.value = velDecay;
    advectMat.uniforms.bfecc.value = 1.0;
    blit(advectMat, velocity.write);
    velocity.swap();

    // advect dye (plain advection keeps the mask smooth, no holes)
    advectMat.uniforms.uVelocity.value = velocity.read.texture;
    advectMat.uniforms.uSource.value = dye.read.texture;
    advectMat.uniforms.dissipation.value = dyeDecay;
    advectMat.uniforms.bfecc.value = 0.0;
    blit(advectMat, dye.write);
    dye.swap();
  }

  function render() {
    compositeMat.uniforms.tDye.value = dye.read.texture;
    compositeMat.uniforms.tVelocity.value = velocity.read.texture;
    compositeMat.uniforms.time.value = performance.now() / 1000;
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
