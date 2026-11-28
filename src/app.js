/* app.js — camera, interaction tools, UI and main loop for 粒子水槽.
 * Depends on globals from math.js (M4, V3), sim.js (FlipFluid3D), render.js (WaterRenderer). */
(function () {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
  const lerp = (a, b, t) => a + (b - a) * t;

  // ---------------------------------------------------------------- config
  const TANK = [1.62, 0.9, 0.72];      // requested interior size (m); the sim rounds to whole cells
  const PIVOT = [0, 0.62, 0];          // hinge on top of the pedestal, world space
  const QUALITY = { low: { h: 0.055 }, mid: { h: 0.045 }, high: { h: 0.038 } };
  const MAX_TILT = 0.42;               // rad, about 24°
  const FLOW_RATE = 0.010;             // m³/s while pouring
  const POUR_R = 0.045;
  const POUR_SPEED = 1.6;
  const STIR_R = 0.075;
  const DRAIN_R = 0.07;
  const MAX_FILL = 0.58;               // pouring stops at this fraction of the tank volume
  const MAX_BALLS = 8;
  const WATER_TINT = [0.70, 0.90, 0.97];
  const DYES = [
    { name: '胭脂红', tint: [0.95, 0.26, 0.30], swatch: '#d8343f' },
    { name: '柠檬黄', tint: [0.98, 0.88, 0.22], swatch: '#efc21a' },
    { name: '薄荷绿', tint: [0.30, 0.93, 0.48], swatch: '#27b866' },
    { name: '葡萄紫', tint: [0.72, 0.30, 0.92], swatch: '#9149d4' },
    { name: '墨黑', tint: [0.22, 0.25, 0.33], swatch: '#2a3240' },
  ];
  const FLOAT_COLORS = [[0.95, 0.40, 0.18], [0.98, 0.80, 0.18], [0.90, 0.22, 0.27], [0.15, 0.62, 0.56], [0.94, 0.94, 0.92]];
  const HEAVY_COLOR = [0.33, 0.36, 0.40];
  const HINTS = {
    stir: '在水里按住拖动，用探针球搅起水流',
    pour: '按住在水槽上方倒水，拖动可以移动水流',
    dye: '按住倒入彩色的水，看颜色怎么扩散、混合',
    drain: '按住指向水面，把那里的水吸走',
    ball: '点一下放下一个球；水里的球也可以直接抓起来扔',
    rock: '按住左右或前后拖动来晃水槽，松手后它会自己摆回去',
  };
  const TOOLS = ['stir', 'pour', 'dye', 'drain', 'ball', 'rock'];
  const MODES = ['water', 'particles', 'speed'];

  const store = {
    get(k, d) { try { const v = localStorage.getItem('pw.' + k); return v == null ? d : v; } catch (e) { return d; } },
    set(k, v) { try { localStorage.setItem('pw.' + k, String(v)); } catch (e) { /* storage unavailable */ } },
  };

  // ---------------------------------------------------------------- state
  const state = {
    tool: 'stir',
    mode: 'water',
    quality: null,
    qualityChosen: false,
    scene: 'dam',
    paused: false,
    flipRatio: 0.92,
    gravity: 9.8,
    dye: 0,
    ballKind: 'float',
  };

  const canvas = $('scene');
  let sim = null;
  let renderer = null;
  let ballColorIdx = 0;

  // ---------------------------------------------------------------- camera
  const cam = {
    yaw: 0.55, pitch: 0.34, dist: 2.6,
    tYaw: 0.55, tPitch: 0.34, tDist: 2.6,
    userZoomed: false,
    fovY: 38 * Math.PI / 180, near: 0.05, far: 80, aspect: 1,
    target: [0, PIVOT[1] + TANK[1] * 0.42, 0],
    eye: [0, 0, 0],
    view: M4.create(), proj: M4.create(), viewProj: M4.create(), invViewProj: M4.create(),
    right: [1, 0, 0], fwdH: [0, 0, -1], fwd: [0, 0, -1],
    shiftX: 0, shiftY: 0,
  };

  function fitDistance() {
    const w = canvas.clientWidth || 1, h = canvas.clientHeight || 1;
    const t = Math.tan(cam.fovY / 2);
    const usableW = w * (1 - Math.abs(cam.shiftX));
    const tw = t * (usableW / h);
    // portrait screens: let the tank use more of the narrow width
    const halfW = usableW < h ? 0.98 : 1.12;
    return clamp(Math.max(halfW / tw, 0.72 / t) + 0.42, 1.9, 7.5);
  }

  function updateCamera(dt) {
    const k = 1 - Math.exp(-dt * 10);
    cam.yaw += (cam.tYaw - cam.yaw) * k;
    cam.pitch += (cam.tPitch - cam.pitch) * k;
    cam.dist += (cam.tDist - cam.dist) * k;
    const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    const sy = Math.sin(cam.yaw), cy = Math.cos(cam.yaw);
    const t = cam.target;
    cam.eye[0] = t[0] + cam.dist * cp * sy;
    cam.eye[1] = t[1] + cam.dist * sp;
    cam.eye[2] = t[2] + cam.dist * cp * cy;
    cam.right[0] = cy; cam.right[1] = 0; cam.right[2] = -sy;
    cam.fwdH[0] = -sy; cam.fwdH[1] = 0; cam.fwdH[2] = -cy;
    cam.fwd[0] = -cp * sy; cam.fwd[1] = -sp; cam.fwd[2] = -cp * cy;
    M4.lookAt(cam.view, cam.eye, t, [0, 1, 0]);
    M4.perspective(cam.proj, cam.fovY, cam.aspect, cam.near, cam.far);
    // Lens shift keeps the tank centred in the area not covered by the side rail / dock.
    cam.proj[8] = cam.shiftX;
    cam.proj[9] = cam.shiftY;
    M4.multiply(cam.viewProj, cam.proj, cam.view);
    M4.invert(cam.invViewProj, cam.viewProj);
  }

  // ---------------------------------------------------------------- tank pose
  const tank = {
    baseX: 0, baseZ: 0, baseTX: 0, baseTZ: 0,     // persistent tilt (pad / arrow keys)
    rockX: 0, rockZ: 0, rockVX: 0, rockVZ: 0,     // transient rocking (spring)
    rockTX: 0, rockTZ: 0,                         // rocking target while dragging with the rock tool
    shakeT: -1, shakeW: 3, shakeAmp: 0.17,
    tiltX: 0, tiltZ: 0,
    model: M4.create(), invModel: M4.create(),
    gSim: [0, -9.8, 0],
  };

  function startShake() {
    // Rock near the first sloshing mode of the current water depth so the waves build up.
    const d = clamp(meanDepth(), 0.05, 0.8);
    const L = sim ? sim.size[0] : TANK[0];
    const kx = Math.PI / L;
    tank.shakeW = Math.sqrt(state.gravity * kx * Math.tanh(kx * d));
    tank.shakeT = 0;
  }

  function updateTank(dt) {
    const kb = 1 - Math.exp(-dt * 4);
    tank.baseX += (tank.baseTX - tank.baseX) * kb;
    tank.baseZ += (tank.baseTZ - tank.baseZ) * kb;

    let tx = tank.rockTX, tz = tank.rockTZ;
    if (tank.shakeT >= 0) {
      tank.shakeT += dt;
      const T = 2 * (2 * Math.PI / tank.shakeW) + 0.6; // about two periods
      if (tank.shakeT > T) tank.shakeT = -1;
      else {
        const env = Math.sin(Math.PI * Math.min(1, tank.shakeT / T));
        tz += tank.shakeAmp * env * Math.sin(tank.shakeW * tank.shakeT);
      }
    }
    // Under-damped spring so a released tank swings back and settles.
    const w0 = 2 * Math.PI * 1.05, zeta = 0.2;
    const ks = w0 * w0, cs = 2 * zeta * w0;
    const n = Math.max(1, Math.ceil(dt / 0.008));
    const h = dt / n;
    for (let i = 0; i < n; i++) {
      tank.rockVX += (-ks * (tank.rockX - tx) - cs * tank.rockVX) * h;
      tank.rockVZ += (-ks * (tank.rockZ - tz) - cs * tank.rockVZ) * h;
      tank.rockX += tank.rockVX * h;
      tank.rockZ += tank.rockVZ * h;
    }
    tank.tiltX = clamp(tank.baseX + tank.rockX, -0.5, 0.5);
    tank.tiltZ = clamp(tank.baseZ + tank.rockZ, -0.5, 0.5);

    const L = sim.size;
    const m = tank.model;
    M4.fromTranslation(m, PIVOT);
    M4.rotateZ(m, m, tank.tiltZ);
    M4.rotateX(m, m, tank.tiltX);
    M4.translate(m, m, [-L[0] / 2, 0, -L[2] / 2]);
    M4.invert(tank.invModel, m);
    // gravity seen from inside the tank
    M4.transformDir(tank.gSim, tank.invModel, [0, -state.gravity, 0]);
  }

  function tiltFromPad(u, v) {
    // (u, v): pad position, right/down positive, |.| <= 1. The side the knob points at goes down.
    const dx = cam.right[0] * u - cam.fwdH[0] * v;
    const dz = cam.right[2] * u - cam.fwdH[2] * v;
    tank.baseTX = MAX_TILT * dz;
    tank.baseTZ = -MAX_TILT * dx;
  }
  function padFromTilt() {
    const dx = -tank.baseTZ / MAX_TILT, dz = tank.baseTX / MAX_TILT;
    const u = dx * cam.right[0] + dz * cam.right[2];
    const v = -(dx * cam.fwdH[0] + dz * cam.fwdH[2]);
    return [u, v];
  }

  // ---------------------------------------------------------------- geometry helpers
  function screenRay(cx, cy) {
    const r = canvas.getBoundingClientRect();
    const nx = ((cx - r.left) / r.width) * 2 - 1;
    const ny = 1 - ((cy - r.top) / r.height) * 2;
    const p0 = M4.transformPoint([0, 0, 0], cam.invViewProj, [nx, ny, -1]);
    const p1 = M4.transformPoint([0, 0, 0], cam.invViewProj, [nx, ny, 1]);
    const o = M4.transformPoint([0, 0, 0], tank.invModel, p0);
    const d = M4.transformDir([0, 0, 0], tank.invModel, V3.sub([0, 0, 0], p1, p0));
    V3.normalize(d, d);
    return { o, d }; // in sim space
  }
  function at(ray, t) { return [ray.o[0] + ray.d[0] * t, ray.o[1] + ray.d[1] * t, ray.o[2] + ray.d[2] * t]; }

  function rayBox(ray, lo, hi) {
    let t0 = 0, t1 = Infinity;
    for (let a = 0; a < 3; a++) {
      const o = ray.o[a], d = ray.d[a];
      if (Math.abs(d) < 1e-9) { if (o < lo[a] || o > hi[a]) return null; continue; }
      let ta = (lo[a] - o) / d, tb = (hi[a] - o) / d;
      if (ta > tb) { const s = ta; ta = tb; tb = s; }
      if (ta > t0) t0 = ta;
      if (tb < t1) t1 = tb;
      if (t1 < t0) return null;
    }
    return [t0, t1];
  }
  function raySphere(ray, c, r) {
    const ox = ray.o[0] - c[0], oy = ray.o[1] - c[1], oz = ray.o[2] - c[2];
    const b = ox * ray.d[0] + oy * ray.d[1] + oz * ray.d[2];
    const cc = ox * ox + oy * oy + oz * oz - r * r;
    const disc = b * b - cc;
    if (disc < 0) return -1;
    const t = -b - Math.sqrt(disc);
    return t > 0 ? t : -1;
  }
  function rayPlane(ray, p, n) {
    const den = V3.dot(ray.d, n);
    if (Math.abs(den) < 1e-6) return -1;
    const t = ((p[0] - ray.o[0]) * n[0] + (p[1] - ray.o[1]) * n[1] + (p[2] - ray.o[2]) * n[2]) / den;
    return t > 0 ? t : -1;
  }

  function waterHeightAt(x, z) {
    const hf = sim.heightField, n = sim.nx - 2, m = sim.nz - 2, h = sim.h;
    const fx = clamp(x / h - 0.5, 0, n - 1), fz = clamp(z / h - 0.5, 0, m - 1);
    const i0 = Math.floor(fx), k0 = Math.floor(fz);
    const i1 = Math.min(i0 + 1, n - 1), k1 = Math.min(k0 + 1, m - 1);
    const tx = fx - i0, tz = fz - k0;
    const a = lerp(hf[i0 + n * k0], hf[i1 + n * k0], tx);
    const b = lerp(hf[i0 + n * k1], hf[i1 + n * k1], tx);
    return lerp(a, b, tz);
  }
  function meanDepth() {
    if (!sim) return 0.3;
    const hf = sim.heightField;
    let s = 0;
    for (let i = 0; i < hf.length; i++) s += hf[i];
    return hf.length ? s / hf.length : 0.3;
  }
  // First point along the ray (inside the tank) that is under the water surface, or -1.
  function rayWater(ray) {
    const hit = rayBox(ray, [0, 0, 0], sim.size);
    if (!hit) return -1;
    const step = sim.h * 0.5;
    for (let t = hit[0]; t <= hit[1]; t += step) {
      const x = ray.o[0] + ray.d[0] * t, y = ray.o[1] + ray.d[1] * t, z = ray.o[2] + ray.d[2] * t;
      const w = waterHeightAt(x, z);
      if (w > 0.01 && y <= w) return t;
    }
    return -1;
  }
  function clampInside(p, r) {
    const L = sim.size;
    p[0] = clamp(p[0], r, L[0] - r);
    p[1] = clamp(p[1], r, L[1] - r);
    p[2] = clamp(p[2], r, L[2] - r);
    return p;
  }
  // Drag plane normal in sim space: camera forward with most of its vertical part removed,
  // so up/down mouse motion moves things up/down in the water.
  function dragNormal() {
    const n = [cam.fwd[0], cam.fwd[1] * 0.35, cam.fwd[2]];
    M4.transformDir(n, tank.invModel, n);
    return V3.normalize(n, n);
  }
  function pourPoint(ray) {
    const L = sim.size;
    const y = L[1] * 0.86;
    const t = rayPlane(ray, [0, y, 0], [0, 1, 0]);
    let p;
    if (t > 0) p = at(ray, t);
    else {
      const hit = rayBox(ray, [0, 0, 0], L);
      if (!hit) return null;
      p = at(ray, hit[0]);
    }
    const m = POUR_R + 0.02;
    p[0] = clamp(p[0], m, L[0] - m);
    p[1] = y;
    p[2] = clamp(p[2], m, L[2] - m);
    return p;
  }
  function pickBall(ray) {
    let best = null, bt = Infinity;
    for (const b of sim.balls) {
      const t = raySphere(ray, [b.x, b.y, b.z], b.r * 1.2);
      if (t > 0 && t < bt) { bt = t; best = b; }
    }
    return best ? { ball: best, t: bt } : null;
  }
  function overTank(ray) {
    const L = sim.size, m = 0.03;
    return rayBox(ray, [-m, -m, -m], [L[0] + m, L[1] + m, L[2] + m]);
  }

  // ---------------------------------------------------------------- sim setup
  function particleVolume() { const s = 2 * sim.particleRadius; return s * s * s; }
  function tankVolume() { return sim.size[0] * sim.size[1] * sim.size[2]; }

  function buildSim(q) {
    const h = QUALITY[q].h;
    const s = 0.6 * h;
    const vol = TANK[0] * TANK[1] * TANK[2];
    const maxParticles = Math.ceil((MAX_FILL + 0.06) * vol / (s * s * s)) + 2000;
    const keepBalls = sim ? sim.balls.map((b) => ({ ...b })) : [];
    sim = new FlipFluid3D({ size: TANK, h, maxParticles });
    sim.flipRatio = state.flipRatio;
    state.quality = q;
    renderer.setTank({ size: sim.size, pivotWorld: PIVOT });
    loadScene(state.scene, keepBalls);
  }

  function addFloatBall(x, y, z, r) {
    const c = FLOAT_COLORS[ballColorIdx++ % FLOAT_COLORS.length];
    return sim.addBall({ x, y, z, r, density: 380 + Math.random() * 260, color: c.slice() });
  }

  function loadScene(name, keepBalls) {
    state.scene = name;
    sim.reset();
    sim.clearBalls();
    sim.setStirrer(false, 0, 0, 0, 0, 0, 0, 0);
    const [Lx, Ly, Lz] = sim.size;
    if (name === 'dam') {
      sim.addBlock([0, 0, 0], [0.38 * Lx, 0.66 * Ly, Lz]);
    } else if (name === 'twin') {
      sim.addBlock([0, 0, 0], [0.24 * Lx, 0.62 * Ly, Lz]);
      sim.addBlock([0.76 * Lx, 0, 0], [Lx, 0.62 * Ly, Lz]);
    } else if (name === 'pool') {
      const d = 0.3 * Ly;
      sim.addBlock([0, 0, 0], [Lx, d, Lz]);
      addFloatBall(0.25 * Lx, d + 0.05, 0.45 * Lz, 0.085);
      addFloatBall(0.55 * Lx, d + 0.05, 0.62 * Lz, 0.07);
      addFloatBall(0.78 * Lx, d + 0.05, 0.35 * Lz, 0.078);
    } else if (name === 'drop') {
      sim.addBlock([0, 0, 0], [Lx, 0.24 * Ly, Lz]);
      sim.addSphere([0.5 * Lx, 0.7 * Ly, 0.5 * Lz], Math.min(0.17, 0.3 * Lz));
    }
    if (keepBalls && keepBalls.length && name !== 'pool') {
      for (const b of keepBalls.slice(0, MAX_BALLS)) {
        sim.addBall({ x: clamp(b.x, b.r, Lx - b.r), y: clamp(b.y, b.r, Ly - b.r), z: clamp(b.z, b.r, Lz - b.r), r: b.r, density: b.density, color: b.color });
      }
    }
    updateSceneButtons();
    updateQualityNote();
  }

  // ---------------------------------------------------------------- pointer input
  const pointers = new Map();
  let gesture = null;
  let hover = { x: 0, y: 0, inside: false, mouse: true };
  let hoverBall = null;
  let marker = null; // {x,y,z,r,color}

  function setCursor(cls) {
    const want = 'c-' + cls;
    if (canvas.dataset.cursor !== want) {
      if (canvas.dataset.cursor) canvas.classList.remove(canvas.dataset.cursor);
      canvas.classList.add(want);
      canvas.dataset.cursor = want;
    }
  }

  function onPointerDown(e) {
    if (!sim) return;
    canvas.focus({ preventScroll: true });
    try { canvas.setPointerCapture(e.pointerId); } catch (err) { /* capture is optional */ }
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    hideIntroHint();

    if (pointers.size === 2) {
      endGesture();
      const [a, b] = [...pointers.values()];
      gesture = { type: 'pinch', d: Math.hypot(a.x - b.x, a.y - b.y), mx: (a.x + b.x) / 2, my: (a.y + b.y) / 2 };
      return;
    }
    if (pointers.size > 2) return;

    if (e.button === 1 || e.button === 2) {
      gesture = { type: 'orbit', id: e.pointerId, lx: e.clientX, ly: e.clientY };
      setCursor('orbit');
      return;
    }
    const ray = screenRay(e.clientX, e.clientY);

    if (state.tool === 'rock') {
      gesture = { type: 'rock', id: e.pointerId, sx: e.clientX, sy: e.clientY };
      return;
    }
    const pb = pickBall(ray);
    if (pb) {
      const b = pb.ball;
      const n = dragNormal();
      const hit = at(ray, pb.t);
      gesture = {
        type: 'ball', id: e.pointerId, ball: b, n, p: [b.x, b.y, b.z],
        off: [b.x - hit[0], b.y - hit[1], b.z - hit[2]], vel: [0, 0, 0],
      };
      b.held = true;
      b.vx = b.vy = b.vz = 0;
      setCursor('grabbing');
      return;
    }
    const inTank = overTank(ray);
    if (!inTank) {
      gesture = { type: 'orbit', id: e.pointerId, lx: e.clientX, ly: e.clientY };
      setCursor('orbit');
      return;
    }
    if (state.tool === 'stir') {
      const tw = rayWater(ray);
      const mid = (inTank[0] + inTank[1]) / 2;
      let t = mid;
      if (tw >= 0) {
        // Grabbed through the top surface: just under it. Grabbed through a side wall below the
        // waterline: move in toward the middle of the tank, not against the glass.
        const e0 = at(ray, inTank[0]);
        const underwaterEntry = e0[1] < waterHeightAt(e0[0], e0[2]) - 0.01;
        t = underwaterEntry ? Math.max(tw + STIR_R * 0.7, mid) : tw + STIR_R * 0.7;
      }
      const p = at(ray, t);
      clampInside(p, STIR_R);
      gesture = { type: 'stir', id: e.pointerId, n: dragNormal(), plane: p.slice(), p, vel: [0, 0, 0] };
      sim.setStirrer(true, p[0], p[1], p[2], STIR_R, 0, 0, 0);
    } else if (state.tool === 'pour' || state.tool === 'dye') {
      gesture = { type: 'pour', id: e.pointerId, acc: 0, full: false };
    } else if (state.tool === 'drain') {
      gesture = { type: 'drain', id: e.pointerId, p: null };
    } else if (state.tool === 'ball') {
      // dropped on release, so a two-finger pinch or a drag never drops a ball by accident
      gesture = { type: 'tap', id: e.pointerId, sx: e.clientX, sy: e.clientY };
    }
  }

  function onPointerMove(e) {
    const p = pointers.get(e.pointerId);
    if (p) { p.px = p.x; p.py = p.y; p.x = e.clientX; p.y = e.clientY; }
    hover.x = e.clientX; hover.y = e.clientY; hover.inside = true; hover.mouse = e.pointerType === 'mouse';
    if (!gesture) return;
    if (gesture.type === 'pinch' && pointers.size >= 2) {
      const [a, b] = [...pointers.values()];
      const d = Math.hypot(a.x - b.x, a.y - b.y);
      const mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2;
      if (gesture.d > 0 && d > 0) { cam.tDist = clamp(cam.tDist * gesture.d / d, 1.2, 8); cam.userZoomed = true; }
      orbitBy(mx - gesture.mx, my - gesture.my);
      gesture.d = d; gesture.mx = mx; gesture.my = my;
    } else if (gesture.type === 'tap' && gesture.id === e.pointerId) {
      if (Math.hypot(e.clientX - gesture.sx, e.clientY - gesture.sy) > 10) {
        gesture = { type: 'orbit', id: e.pointerId, lx: e.clientX, ly: e.clientY };
        setCursor('orbit');
      }
    } else if (gesture.type === 'orbit' && gesture.id === e.pointerId) {
      orbitBy(e.clientX - gesture.lx, e.clientY - gesture.ly);
      gesture.lx = e.clientX; gesture.ly = e.clientY;
    } else if (gesture.type === 'rock' && gesture.id === e.pointerId) {
      const dxp = e.clientX - gesture.sx, dyp = e.clientY - gesture.sy;
      const k = 0.0022;
      const wx = (cam.right[0] * dxp - cam.fwdH[0] * dyp) * k;
      const wz = (cam.right[2] * dxp - cam.fwdH[2] * dyp) * k;
      let ax = wz, az = -wx;
      const mag = Math.hypot(ax, az);
      if (mag > MAX_TILT) { ax *= MAX_TILT / mag; az *= MAX_TILT / mag; }
      tank.rockTX = ax; tank.rockTZ = az;
    }
  }

  function orbitBy(dx, dy) {
    cam.tYaw -= dx * 0.006;
    cam.tPitch = clamp(cam.tPitch + dy * 0.005, -0.05, 1.35);
  }

  function endGesture() {
    if (!gesture) return;
    if (gesture.type === 'stir') sim.setStirrer(false, 0, 0, 0, 0, 0, 0, 0);
    if (gesture.type === 'ball') {
      const b = gesture.ball;
      b.held = false;
      const v = gesture.vel, sp = Math.hypot(v[0], v[1], v[2]), max = 4;
      const s = sp > max ? max / sp : 1;
      b.vx = v[0] * s; b.vy = v[1] * s; b.vz = v[2] * s;
    }
    if (gesture.type === 'rock') { tank.rockTX = 0; tank.rockTZ = 0; }
    gesture = null;
  }

  function onPointerUp(e) {
    pointers.delete(e.pointerId);
    try { canvas.releasePointerCapture(e.pointerId); } catch (err) { /* not captured */ }
    if (!gesture) return;
    if (gesture.type === 'pinch') {
      if (pointers.size < 2) gesture = null;
      else {
        const [a, b] = [...pointers.values()];
        gesture.d = Math.hypot(a.x - b.x, a.y - b.y); gesture.mx = (a.x + b.x) / 2; gesture.my = (a.y + b.y) / 2;
      }
      return;
    }
    if (gesture.id !== e.pointerId) return;
    if (gesture.type === 'tap' && e.clientX != null && sim) dropBall(screenRay(e.clientX, e.clientY));
    endGesture();
  }

  function onWheel(e) {
    e.preventDefault();
    const dy = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY;
    if (gesture && (gesture.type === 'stir' || gesture.type === 'ball')) {
      // push the dragged object deeper / closer along the view direction
      const s = clamp(dy, -120, 120) * 0.0012;
      const n = gesture.n;
      const tgt = gesture.type === 'stir' ? gesture.plane : gesture.p;
      tgt[0] += n[0] * s; tgt[1] += n[1] * s; tgt[2] += n[2] * s;
      return;
    }
    cam.tDist = clamp(cam.tDist * Math.exp(clamp(dy, -200, 200) * 0.0011), 1.2, 8);
    cam.userZoomed = true;
  }

  function dropBall(ray) {
    const L = sim.size;
    const heavy = state.ballKind === 'heavy';
    const r = heavy ? 0.062 : 0.068 + Math.random() * 0.024;
    const y = L[1] - r - 0.02;
    const t = rayPlane(ray, [0, y, 0], [0, 1, 0]);
    let p = t > 0 ? at(ray, t) : at(ray, (overTank(ray) || [0, 0])[0]);
    p = [clamp(p[0], r, L[0] - r), y, clamp(p[2], r, L[2] - r)];
    if (sim.balls.length >= MAX_BALLS) sim.removeBall(sim.balls[0]);
    if (heavy) sim.addBall({ x: p[0], y: p[1], z: p[2], r, density: 3000, color: HEAVY_COLOR.slice() });
    else addFloatBall(p[0], p[1], p[2], r);
  }

  // Per-frame tool work (continuous effects use the latest pointer position).
  function applyTools(dt) {
    marker = null;
    hoverBall = null;
    if (!gesture) {
      if (hover.inside && hover.mouse) {
        const ray = screenRay(hover.x, hover.y);
        const pb = state.tool === 'rock' ? null : pickBall(ray);
        if (pb) { hoverBall = pb.ball; setCursor('grab'); }
        else if (overTank(ray)) {
          setCursor(state.tool === 'dye' ? 'pour' : state.tool);
          if (state.tool === 'pour' || state.tool === 'dye') {
            const p = pourPoint(ray);
            if (p) marker = { x: p[0], y: p[1], z: p[2], r: POUR_R * 0.8, color: pourColor(), alpha: 0.35 };
          } else if (state.tool === 'drain') {
            const t = rayWater(ray);
            if (t >= 0) { const p = at(ray, t); marker = { x: p[0], y: p[1], z: p[2], r: DRAIN_R, color: [0.95, 0.36, 0.3], alpha: 0.3 }; }
          } else if (state.tool === 'ball') {
            const L = sim.size, y = L[1] - 0.1;
            const t = rayPlane(ray, [0, y, 0], [0, 1, 0]);
            if (t > 0) { const p = at(ray, t); marker = { x: clamp(p[0], 0.08, L[0] - 0.08), y, z: clamp(p[2], 0.08, L[2] - 0.08), r: 0.07, color: state.ballKind === 'heavy' ? HEAVY_COLOR : FLOAT_COLORS[ballColorIdx % FLOAT_COLORS.length], alpha: 0.35 }; }
          }
        } else setCursor('default');
      }
      return;
    }
    const ptr = pointers.get(gesture.id);
    if (!ptr) return;
    const ray = screenRay(ptr.x, ptr.y);

    if (gesture.type === 'stir') {
      const t = rayPlane(ray, gesture.plane, gesture.n);
      const tgt = t > 0 ? at(ray, t) : gesture.p.slice();
      clampInside(tgt, STIR_R);
      const p = gesture.p, k = 1 - Math.exp(-dt * 40);
      const nx = lerp(p[0], tgt[0], k), ny = lerp(p[1], tgt[1], k), nz = lerp(p[2], tgt[2], k);
      const inv = 1 / Math.max(dt, 1e-3);
      const v = gesture.vel;
      v[0] = lerp(v[0], (nx - p[0]) * inv, 0.5);
      v[1] = lerp(v[1], (ny - p[1]) * inv, 0.5);
      v[2] = lerp(v[2], (nz - p[2]) * inv, 0.5);
      const sp = Math.hypot(v[0], v[1], v[2]);
      if (sp > 5) { v[0] *= 5 / sp; v[1] *= 5 / sp; v[2] *= 5 / sp; }
      p[0] = nx; p[1] = ny; p[2] = nz;
      sim.setStirrer(true, nx, ny, nz, STIR_R, v[0], v[1], v[2]);
    } else if (gesture.type === 'ball') {
      const b = gesture.ball;
      if (!sim.balls.includes(b)) { gesture = null; return; }
      const t = rayPlane(ray, gesture.p, gesture.n);
      if (t > 0) {
        const hit = at(ray, t);
        const tgt = clampInside([hit[0] + gesture.off[0], hit[1] + gesture.off[1], hit[2] + gesture.off[2]], b.r);
        const inv = 1 / Math.max(dt, 1e-3), v = gesture.vel;
        v[0] = lerp(v[0], (tgt[0] - b.x) * inv, 0.4);
        v[1] = lerp(v[1], (tgt[1] - b.y) * inv, 0.4);
        v[2] = lerp(v[2], (tgt[2] - b.z) * inv, 0.4);
        b.x = tgt[0]; b.y = tgt[1]; b.z = tgt[2];
        b.vx = v[0]; b.vy = v[1]; b.vz = v[2];
        gesture.p[0] = hit[0]; gesture.p[1] = hit[1]; gesture.p[2] = hit[2];
      }
      b.held = true;
    } else if (gesture.type === 'pour') {
      const p = pourPoint(ray);
      if (!p) return;
      marker = { x: p[0], y: p[1], z: p[2], r: POUR_R * 0.8, color: pourColor(), alpha: 0.55 };
      if (state.paused) return;
      const cap = Math.min(sim.maxParticles, Math.floor(MAX_FILL * tankVolume() / particleVolume()));
      if (sim.numParticles >= cap) {
        if (!gesture.full) { toast('水槽快满了，换「抽水」工具吸掉一些吧'); gesture.full = true; }
        return;
      }
      gesture.acc += FLOW_RATE * dt / particleVolume();
      const n = Math.floor(gesture.acc);
      if (n > 0) {
        gesture.acc -= n;
        const g = tank.gSim, gl = Math.hypot(g[0], g[1], g[2]) || 1;
        const v = [g[0] / gl * POUR_SPEED, g[1] / gl * POUR_SPEED, g[2] / gl * POUR_SPEED];
        sim.emit(p, POUR_R, v, Math.min(n, cap - sim.numParticles), state.tool === 'dye' ? DYES[state.dye].tint : WATER_TINT);
      }
    } else if (gesture.type === 'drain') {
      const t = rayWater(ray);
      if (t >= 0) gesture.p = at(ray, t + DRAIN_R * 0.5);
      if (gesture.p) {
        const p = clampInside(gesture.p, DRAIN_R * 0.5);
        sim.removeSphere(p, DRAIN_R);
        marker = { x: p[0], y: p[1], z: p[2], r: DRAIN_R, color: [0.95, 0.36, 0.3], alpha: 0.5 };
      }
    }
  }

  function pourColor() {
    if (state.tool === 'dye') {
      const t = DYES[state.dye].tint;
      return [Math.pow(t[0], 3), Math.pow(t[1], 3), Math.pow(t[2], 3)];
    }
    return [0.3, 0.66, 0.92];
  }

  // ---------------------------------------------------------------- frame data
  const spherePool = [];
  for (let i = 0; i < 16; i++) spherePool.push({ x: 0, y: 0, z: 0, r: 0, color: [1, 1, 1], kind: 'ball', q: [0, 0, 0, 1], highlight: false, alpha: 1 });
  const frameData = {
    time: 0,
    view: cam.view, proj: cam.proj, eye: cam.eye,
    near: cam.near, far: cam.far, fovY: cam.fovY, aspect: 1,
    model: tank.model,
    particles: { count: 0, pos: null, vel: null, col: null, radius: 0 },
    spheres: [],
    heightField: { data: null, nx: 0, nz: 0, cell: 0 },
    mode: 'water',
  };

  function fillFrame(time) {
    const f = frameData;
    f.time = time;
    f.aspect = cam.aspect;
    f.mode = state.mode;
    const p = f.particles;
    p.count = sim.numParticles; p.pos = sim.pos; p.vel = sim.vel; p.col = sim.col; p.radius = sim.particleRadius;
    const hf = f.heightField;
    hf.data = sim.heightField; hf.nx = sim.nx - 2; hf.nz = sim.nz - 2; hf.cell = sim.h;
    const out = f.spheres;
    out.length = 0;
    let k = 0;
    for (const b of sim.balls) {
      const s = spherePool[k++];
      s.kind = 'ball'; s.x = b.x; s.y = b.y; s.z = b.z; s.r = b.r; s.color = b.color;
      s.q = b.q || s.q; s.highlight = b === hoverBall || !!b.held; s.alpha = 1;
      out.push(s);
    }
    const st = sim.stirrer;
    if (st && st.active) {
      const s = spherePool[k++];
      s.kind = 'stirrer'; s.x = st.x; s.y = st.y; s.z = st.z; s.r = st.r; s.color = [0.92, 0.96, 1];
      s.highlight = false; s.alpha = 1;
      out.push(s);
    }
    if (marker) {
      const s = spherePool[k++];
      s.kind = 'marker'; s.x = marker.x; s.y = marker.y; s.z = marker.z; s.r = marker.r; s.color = marker.color;
      s.highlight = false; s.alpha = marker.alpha;
      out.push(s);
    }
  }

  // ---------------------------------------------------------------- resolution & adaptivity
  let renderScale = 1;
  let maxScale = 1;
  const minScale = 0.4;
  let bufW = 0, bufH = 0;
  function resize() {
    const w = Math.max(1, canvas.clientWidth), h = Math.max(1, canvas.clientHeight);
    cam.aspect = w / h;
    const wide = window.innerWidth > 760;
    const rail = $('panel');
    cam.shiftX = wide && rail ? (rail.offsetWidth + 12) / w : 0;
    cam.shiftY = -Math.min(0.12, 70 / h);
    if (!cam.userZoomed) cam.tDist = fitDistance();
    const pr = Math.min(window.devicePixelRatio || 1, 2) * renderScale;
    const pw = Math.max(1, Math.round(w * pr)), ph = Math.max(1, Math.round(h * pr));
    if (pw !== bufW || ph !== bufH) {
      bufW = pw; bufH = ph;
      renderer.resize(pw, ph);
    }
    $('scaleVal').textContent = '渲染 ' + Math.round(renderScale * 100) + '%';
  }

  const perf = {
    frameMs: 16.7, simMs: 0, fps: 60, slowChecks: 0, fastChecks: 0, lastCheck: 0, lastStats: 0,
    simSlow: 0, autoLowered: false, trial: null, holdUntil: 0,
  };
  // Resolution follows measured frame time, but only as long as lowering it actually helps: a
  // display or power-saving cap (e.g. 30 fps) makes frames slow no matter the resolution, so a
  // downscale that brings no speed-up is undone and not retried for a while.
  function adapt(now) {
    if (now - perf.lastCheck < 1000) return;
    perf.lastCheck = now;
    if (perf.frameMs > 28) { perf.slowChecks++; perf.fastChecks = 0; }
    else if (perf.frameMs < 18) { perf.fastChecks++; perf.slowChecks = 0; }
    else { perf.slowChecks = 0; perf.fastChecks = 0; }
    if (perf.trial && now >= perf.trial.until) {
      if (perf.trial.frameMs / perf.frameMs < 1.1) {
        renderScale = perf.trial.scale;
        resize();
        perf.holdUntil = now + 45000;
      }
      perf.trial = null;
      perf.slowChecks = 0;
    }
    const simBound = perf.simMs > perf.frameMs * 0.65;
    if (!perf.trial && now >= perf.holdUntil && perf.slowChecks >= 2 && renderScale > minScale && !(simBound && renderScale <= 0.7)) {
      perf.trial = { scale: renderScale, frameMs: perf.frameMs, until: now + 2500 };
      renderScale = Math.max(minScale, renderScale * 0.85);
      perf.slowChecks = 0;
      resize();
    } else if (!perf.trial && perf.fastChecks >= 3 && renderScale < maxScale) {
      renderScale = Math.min(maxScale, renderScale * 1.1);
      perf.fastChecks = 0;
      resize();
    }
    // The physics itself is too slow for this device: drop one quality step once (never while paused,
    // when the last measured cost is frozen).
    if (state.paused) perf.simSlow = 0;
    else if (perf.simMs > 26) perf.simSlow++;
    else perf.simSlow = 0;
    if (perf.simSlow >= 4 && !state.qualityChosen && !perf.autoLowered && state.quality !== 'low') {
      perf.autoLowered = true;
      setQuality(state.quality === 'high' ? 'mid' : 'low', false);
      toast('这台设备算得有点吃力，已自动降低粒子精度');
    }
  }

  // ---------------------------------------------------------------- main loop
  let last = 0, simAcc = 0, t0 = 0, frameErrors = 0, stopped = false;
  const heldKeys = new Set();

  function loop(now) {
    if (stopped) return;
    requestAnimationFrame(loop);
    try {
      frame(now);
      frameErrors = 0;
    } catch (err) {
      frameErrors++;
      if (frameErrors === 1) console.error(err);
      if (frameErrors > 30) {
        stopped = true;
        fatal('水槽停止运行了', '渲染或物理计算反复出错：' + (err && err.message ? err.message : err), true);
      }
    }
  }

  function frame(now) {
    if (!last) { last = now; t0 = now; }
    let dt = (now - last) / 1000;
    last = now;
    if (dt > 0.1) dt = 0.1;
    if (dt <= 0) return;

    applyHeldKeys(dt);
    updateCamera(dt);
    updateTank(dt);
    applyTools(dt);

    sim.gravity[0] = tank.gSim[0]; sim.gravity[1] = tank.gSim[1]; sim.gravity[2] = tank.gSim[2];
    sim.flipRatio = state.flipRatio;

    simAcc += dt;
    if (!state.paused && simAcc >= 1 / 62) {
      sim.step(Math.min(simAcc, 1 / 30));
      simAcc = 0;
      const ms = sim.stats && sim.stats.stepMs ? sim.stats.stepMs : 0;
      perf.simMs = lerp(perf.simMs, ms, 0.1);
    } else if (state.paused) simAcc = 0;

    fillFrame((now - t0) / 1000);
    renderer.render(frameData);

    perf.frameMs = lerp(perf.frameMs, dt * 1000, 0.08);
    adapt(now);
    if (now - perf.lastStats > 500) {
      perf.lastStats = now;
      $('statFps').textContent = String(Math.round(1000 / perf.frameMs));
      $('statCount').textContent = sim.numParticles.toLocaleString('zh-CN');
      $('statSim').textContent = perf.simMs.toFixed(1) + ' ms';
      if (sim.numParticles !== perf.noteCount) { perf.noteCount = sim.numParticles; updateQualityNote(); }
    }
    updateTiltUi();
  }

  function applyHeldKeys(dt) {
    if (!heldKeys.size) return;
    let [u, v] = padFromTilt();
    const r = 1.3 * dt;
    if (heldKeys.has('ArrowLeft')) u -= r;
    if (heldKeys.has('ArrowRight')) u += r;
    if (heldKeys.has('ArrowUp')) v -= r;
    if (heldKeys.has('ArrowDown')) v += r;
    const m = Math.hypot(u, v);
    if (m > 1) { u /= m; v /= m; }
    tiltFromPad(u, v);
    // keys act on the persistent tilt directly so it does not lag behind
    tank.baseX = lerp(tank.baseX, tank.baseTX, 0.5);
    tank.baseZ = lerp(tank.baseZ, tank.baseTZ, 0.5);
  }

  // ---------------------------------------------------------------- UI
  let toastTimer = 0;
  function toast(msg, ms) {
    const el = $('toast');
    el.textContent = msg;
    el.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove('show'), ms || 2800);
  }

  let introHint = true;
  function hideIntroHint() {
    if (!introHint) return;
    introHint = false;
    setHint();
  }
  function setHint() {
    const el = $('hint');
    const touch = window.matchMedia && window.matchMedia('(pointer: coarse)').matches;
    el.textContent = introHint
      ? HINTS[state.tool] + (touch ? '　·　水槽外拖动旋转视角，双指缩放' : '　·　水槽外拖动或右键拖动旋转视角，滚轮缩放')
      : HINTS[state.tool];
  }

  function pressGroup(container, attr, value) {
    for (const b of container.querySelectorAll('[' + attr + ']')) {
      b.setAttribute('aria-pressed', String(b.getAttribute(attr) === value));
    }
  }

  function setTool(t) {
    if (!TOOLS.includes(t)) return;
    endGesture();
    state.tool = t;
    pressGroup($('dock'), 'data-tool', t);
    $('dyeOpts').hidden = t !== 'dye';
    $('ballOpts').hidden = t !== 'ball';
    setHint();
  }
  function setMode(m) {
    if (!MODES.includes(m)) return;
    if (m === 'water' && renderer && renderer.caps && renderer.caps.floatTargets === false) {
      toast('这台设备不支持浮点渲染，水体会以粒子方式显示');
    }
    state.mode = m;
    pressGroup($('modes'), 'data-mode', m);
  }
  function setQuality(q, chosen) {
    if (!QUALITY[q]) return;
    if (chosen) { state.qualityChosen = true; store.set('quality', q); }
    endGesture();
    buildSim(q);
    pressGroup($('qualities'), 'data-q', q);
  }
  function updateSceneButtons() { pressGroup($('scenes'), 'data-scene', state.scene); }
  function updateQualityNote() {
    if (!sim) return;
    $('qNote').innerHTML = '<b>' + sim.numParticles.toLocaleString('zh-CN') + '</b> 个粒子 · 网格 ' +
      (sim.nx - 2) + '×' + (sim.ny - 2) + '×' + (sim.nz - 2);
  }
  function setPaused(p) {
    state.paused = p;
    $('pauseBtn').textContent = p ? '继续' : '暂停';
    $('pauseBtn').setAttribute('aria-pressed', String(p));
  }
  const tiltUi = { tf: '', txt: '' };
  function updateTiltUi() {
    const [u, v] = padFromTilt();
    const knob = $('tiltKnob'), pad = $('tiltPad');
    const hw = (pad.clientWidth - 22) / 2, hh = (pad.clientHeight - 22) / 2;
    const tf = 'translate(' + (u * hw).toFixed(1) + 'px,' + (v * hh).toFixed(1) + 'px)';
    if (tf !== tiltUi.tf) { tiltUi.tf = tf; knob.style.transform = tf; }
    const deg = Math.hypot(tank.baseTX, tank.baseTZ) * 180 / Math.PI;
    const txt = deg < 0.5 ? '水平' : deg.toFixed(0) + '°';
    if (txt !== tiltUi.txt) {
      tiltUi.txt = txt;
      $('tiltVal').textContent = txt;
      pad.setAttribute('aria-valuetext', txt);
      pad.setAttribute('aria-valuenow', String(Math.round(deg)));
    }
  }

  function bindUi() {
    $('dock').addEventListener('click', (e) => {
      const b = e.target.closest('[data-tool]');
      if (b) setTool(b.dataset.tool);
    });
    const dyeOpts = $('dyeOpts');
    DYES.forEach((d, i) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'swatch';
      b.id = 'dye-' + i;
      b.style.background = d.swatch;
      b.title = d.name;
      b.setAttribute('aria-label', d.name);
      b.setAttribute('aria-pressed', String(i === state.dye));
      b.dataset.dye = String(i);
      dyeOpts.appendChild(b);
    });
    dyeOpts.addEventListener('click', (e) => {
      const b = e.target.closest('[data-dye]');
      if (!b) return;
      state.dye = Number(b.dataset.dye);
      pressGroup(dyeOpts, 'data-dye', b.dataset.dye);
    });
    $('ballOpts').addEventListener('click', (e) => {
      const b = e.target.closest('[data-ball]');
      if (b) { state.ballKind = b.dataset.ball; pressGroup($('ballOpts'), 'data-ball', state.ballKind); }
    });
    $('ball-clear').addEventListener('click', () => { endGesture(); sim.clearBalls(); });
    $('scenes').addEventListener('click', (e) => {
      const b = e.target.closest('[data-scene]');
      if (b) { endGesture(); loadScene(b.dataset.scene); }
    });
    $('modes').addEventListener('click', (e) => {
      const b = e.target.closest('[data-mode]');
      if (b) setMode(b.dataset.mode);
    });
    $('qualities').addEventListener('click', (e) => {
      const b = e.target.closest('[data-q]');
      if (b) setQuality(b.dataset.q, true);
    });
    $('pauseBtn').addEventListener('click', () => setPaused(!state.paused));
    $('resetBtn').addEventListener('click', () => { endGesture(); loadScene(state.scene); });
    $('shakeBtn').addEventListener('click', startShake);
    $('levelBtn').addEventListener('click', () => { tank.baseTX = 0; tank.baseTZ = 0; });

    const flip = $('flipRange');
    flip.addEventListener('input', () => { state.flipRatio = Number(flip.value); $('flipOut').textContent = state.flipRatio.toFixed(2); });
    const grav = $('gravRange');
    grav.addEventListener('input', () => { state.gravity = Number(grav.value); $('gravOut').textContent = state.gravity.toFixed(1); });

    // tilt pad
    const pad = $('tiltPad');
    let padDrag = false;
    const padSet = (e) => {
      const r = pad.getBoundingClientRect();
      // the knob centre travels 11 px inside the pad edges; map the pointer onto that range
      let u = ((e.clientX - r.left - 11) / Math.max(1, r.width - 22)) * 2 - 1;
      let v = ((e.clientY - r.top - 11) / Math.max(1, r.height - 22)) * 2 - 1;
      const m = Math.hypot(u, v);
      if (m > 1) { u /= m; v /= m; }
      tiltFromPad(u, v);
    };
    pad.addEventListener('pointerdown', (e) => { padDrag = true; try { pad.setPointerCapture(e.pointerId); } catch (err) { /* optional */ } padSet(e); });
    pad.addEventListener('pointermove', (e) => { if (padDrag) padSet(e); });
    pad.addEventListener('pointerup', () => { padDrag = false; });
    pad.addEventListener('pointercancel', () => { padDrag = false; });
    pad.addEventListener('dblclick', () => { tank.baseTX = 0; tank.baseTZ = 0; });
    pad.addEventListener('keydown', (e) => {
      if (!e.key.startsWith('Arrow')) return;
      e.preventDefault();
      let [u, v] = padFromTilt();
      const s = 0.12;
      if (e.key === 'ArrowLeft') u -= s;
      if (e.key === 'ArrowRight') u += s;
      if (e.key === 'ArrowUp') v -= s;
      if (e.key === 'ArrowDown') v += s;
      const m = Math.hypot(u, v);
      if (m > 1) { u /= m; v /= m; }
      tiltFromPad(u, v);
    });

    // mobile sheet
    const menu = $('menuBtn'), panel = $('panel');
    const setSheet = (open) => { panel.classList.toggle('open', open); menu.setAttribute('aria-expanded', String(open)); };
    menu.addEventListener('click', () => setSheet(!panel.classList.contains('open')));
    $('closeSheet').addEventListener('click', () => setSheet(false));

    // canvas input
    canvas.tabIndex = 0;
    canvas.addEventListener('pointerdown', onPointerDown);
    canvas.addEventListener('pointermove', onPointerMove);
    canvas.addEventListener('pointerup', onPointerUp);
    canvas.addEventListener('pointercancel', onPointerUp);
    canvas.addEventListener('pointerleave', () => { hover.inside = false; });
    canvas.addEventListener('contextmenu', (e) => e.preventDefault());
    canvas.addEventListener('wheel', onWheel, { passive: false });
    canvas.addEventListener('lostpointercapture', (e) => { if (pointers.has(e.pointerId)) onPointerUp(e); });

    window.addEventListener('keydown', (e) => {
      const t = e.target;
      if (t.closest && t.closest('input, textarea, select, .pad')) return;
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const k = e.key;
      if (e.repeat && !k.startsWith('Arrow')) return;
      if ((k === ' ' || k === 'Enter') && t.closest && t.closest('button, a, [role="slider"]')) return;
      if (k >= '1' && k <= '6') { setTool(TOOLS[Number(k) - 1]); return; }
      if (k === ' ') { e.preventDefault(); setPaused(!state.paused); return; }
      if (k === 'r' || k === 'R') { endGesture(); loadScene(state.scene); return; }
      if (k === 's' || k === 'S') { startShake(); return; }
      if (k === 'v' || k === 'V') { setMode(MODES[(MODES.indexOf(state.mode) + 1) % MODES.length]); return; }
      if (k.startsWith('Arrow')) { e.preventDefault(); heldKeys.add(k); }
    });
    window.addEventListener('keyup', (e) => heldKeys.delete(e.key));
    // A mouse click should not leave focus on a button, or Space would re-press it instead of pausing.
    document.addEventListener('click', (e) => {
      const b = e.target.closest && e.target.closest('#ui button');
      if (b && e.detail > 0) b.blur();
    });
    window.addEventListener('blur', () => { heldKeys.clear(); for (const id of [...pointers.keys()]) onPointerUp({ pointerId: id }); });

    window.addEventListener('resize', resize);
    if (window.ResizeObserver) new ResizeObserver(resize).observe(canvas);

    // follow the viewer's theme
    const mq = window.matchMedia ? window.matchMedia('(prefers-color-scheme: dark)') : null;
    const applyTheme = () => renderer.setTheme(currentTheme());
    if (mq && mq.addEventListener) mq.addEventListener('change', applyTheme);
    new MutationObserver(applyTheme).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });

    canvas.addEventListener('webglcontextlost', (e) => {
      e.preventDefault();
      endGesture();
      stopped = true;
      fatal('图形上下文丢失了', '显卡驱动重置或浏览器回收了 WebGL。重新加载页面就能恢复。', true);
    });
  }

  function currentTheme() {
    const t = document.documentElement.getAttribute('data-theme');
    if (t === 'dark' || t === 'light') return t;
    return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  }

  function fatal(title, msg, reload) {
    $('fatalTitle').textContent = title;
    $('fatalMsg').textContent = msg;
    const b = $('fatalReload');
    b.hidden = !reload;
    b.onclick = () => location.reload();
    $('fatal').hidden = false;
  }

  // ---------------------------------------------------------------- boot
  // Optional numeral face for the readouts; the CSS stack falls back to system monospace.
  function loadFonts() {
    try {
      const l = document.createElement('link');
      l.rel = 'stylesheet';
      l.href = 'https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&display=swap';
      document.head.appendChild(l);
    } catch (err) { /* fonts are cosmetic */ }
  }

  function boot() {
    if (typeof FlipFluid3D !== 'function' || typeof WaterRenderer !== 'function') {
      fatal('无法启动水槽', '页面脚本没有完整加载，请刷新重试。');
      return;
    }
    try {
      renderer = new WaterRenderer(canvas, { theme: currentTheme() });
    } catch (err) {
      fatal('这个浏览器跑不了 3D 水槽', '需要 WebGL2。请用新版 Chrome、Edge、Safari 或 Firefox 打开。（' + (err && err.message ? err.message : err) + '）');
      return;
    }
    const coarse = window.matchMedia && window.matchMedia('(pointer: coarse)').matches;
    const small = Math.min(window.screen.width || 9999, window.screen.height || 9999) < 820;
    let q = store.get('quality', '');
    if (QUALITY[q]) state.qualityChosen = true;
    else q = coarse && small ? 'low' : 'mid';
    const dpr = window.devicePixelRatio || 1;
    maxScale = dpr > 1.5 ? 0.75 : 1;
    renderScale = maxScale;
    if (renderer.setQuality) renderer.setQuality({ fluidScale: 0.75, smoothing: 3, foam: true, caustics: true });

    bindUi();
    setTool('stir');
    setMode(state.mode);
    pressGroup($('qualities'), 'data-q', q);
    state.quality = q;
    buildSim(q);
    resize();
    setHint();
    updateTiltUi();
    requestAnimationFrame(loop);
    loadFonts();
    // test hook for automated checks
    window.__water = { get sim() { return sim; }, get renderer() { return renderer; }, state, cam, tank, perf, setTool, setMode, setQuality, loadScene, startShake };
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();
})();
