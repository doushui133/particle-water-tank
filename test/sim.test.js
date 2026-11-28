// Node tests + benchmark for src/sim.js.  Run: node test/sim.test.js [--bench-only] [--no-bench]
'use strict';
const path = require('path');
const fs = require('fs');
const vm = require('vm');
const { FlipFluid3D } = require(path.join(__dirname, '..', 'src', 'sim.js'));

const SIZE = [1.62, 0.9, 0.72];
const args = new Set(process.argv.slice(2));
const results = [];
function record(name, pass, details) {
  results.push({ name, pass, details });
  console.log((pass ? 'PASS ' : 'FAIL ') + name + (details ? '  — ' + details : ''));
}

function check(sim) {
  const r = sim.particleRadius, L = sim.size, eps = 1e-5;
  let nan = 0, out = 0;
  for (let i = 0; i < sim.numParticles; i++) {
    for (let a = 0; a < 3; a++) {
      const p = sim.pos[3 * i + a], v = sim.vel[3 * i + a];
      if (!Number.isFinite(p) || !Number.isFinite(v)) nan++;
      else if (p < r - eps || p > L[a] - r + eps) out++;
    }
  }
  for (const b of sim.balls) if (!Number.isFinite(b.x + b.y + b.z + b.vx + b.vy + b.vz)) nan++;
  for (let i = 0; i < sim.heightField.length; i++) if (!Number.isFinite(sim.heightField[i])) nan++;
  return { nan, out };
}
function kinetic(sim) {
  let e = 0;
  for (let i = 0; i < 3 * sim.numParticles; i++) e += sim.vel[i] * sim.vel[i];
  return 0.5 * e / Math.max(1, sim.numParticles);
}
function hfStats(sim, lo = -Infinity, hi = Infinity) {
  let s = 0, s2 = 0, n = 0;
  for (const v of sim.heightField) if (v > lo && v < hi) { s += v; s2 += v * v; n++; }
  const mean = n ? s / n : 0;
  return { mean, std: n ? Math.sqrt(Math.max(0, s2 / n - mean * mean)) : 0, n };
}
function damBreak(h, maxParticles) {
  const sim = new FlipFluid3D({ size: SIZE, h, maxParticles: maxParticles || 80000 });
  const [Lx, Ly, Lz] = sim.size;
  sim.addBlock([0, 0, 0], [0.38 * Lx, 0.65 * Ly, Lz]);
  return sim;
}
function pool(h, depthFrac, maxParticles) {
  const sim = new FlipFluid3D({ size: SIZE, h, maxParticles: maxParticles || 80000 });
  const [Lx, Ly, Lz] = sim.size;
  sim.addBlock([0, 0, 0], [Lx, depthFrac * Ly, Lz]);
  return sim;
}
function run(sim, seconds, dt, each) {
  const n = Math.round(seconds / dt);
  for (let i = 0; i < n; i++) { if (each) each(i, i * dt); sim.step(dt); }
}

function testDamBreak() {
  const sim = damBreak(0.05);
  const n0 = sim.numParticles, d = 2 * sim.particleRadius;
  const expected = n0 * d * d * d / (sim.size[0] * sim.size[2]);
  let peak = 0, bad = null;
  run(sim, 6, 1 / 60, (i) => {
    if (i % 30 === 0) { const c = check(sim); if (c.nan || c.out) bad = bad || c; }
    const k = kinetic(sim); if (k > peak) peak = k;
  });
  const c = check(sim);
  const ke = kinetic(sim);
  const hs = hfStats(sim);
  const levelErr = Math.abs(hs.mean - expected) / expected;
  const pass = !bad && !c.nan && !c.out && ke < 0.05 * peak && levelErr < 0.1 && hs.std < 0.15 * expected;
  record('dam break (h=0.05)', pass,
    `${n0} particles, KE end/peak ${(ke / peak).toFixed(4)}, level ${hs.mean.toFixed(3)} vs ${expected.toFixed(3)} (${(levelErr * 100).toFixed(1)}%), surface std ${hs.std.toFixed(4)} m, rest ${sim.stats.restDensity.toFixed(2)}${bad ? ' (mid-run nan/out ' + JSON.stringify(bad) + ')' : ''}`);
}

function testTilt() {
  const sim = pool(0.05, 0.5);
  const th = 20 * Math.PI / 180;
  sim.gravity = [9.81 * Math.sin(th), -9.81 * Math.cos(th), 0];
  run(sim, 7, 1 / 60);
  // least-squares slope of the z-averaged surface vs x, ignoring dry or full columns
  const n = sim.hfNx, m = sim.hfNz, h = sim.h, Ly = sim.size[1];
  const xs = [], ys = [];
  for (let i = 0; i < n; i++) {
    let s = 0, c = 0;
    for (let k = 0; k < m; k++) { const v = sim.heightField[i + n * k]; s += v; c++; }
    const y = s / c;
    if (y > 0.04 && y < Ly - 0.04) { xs.push((i + 0.5) * h); ys.push(y); }
  }
  const mx = xs.reduce((a, b) => a + b, 0) / xs.length, my = ys.reduce((a, b) => a + b, 0) / ys.length;
  let sxy = 0, sxx = 0;
  for (let i = 0; i < xs.length; i++) { sxy += (xs[i] - mx) * (ys[i] - my); sxx += (xs[i] - mx) ** 2; }
  const slope = sxy / sxx, want = Math.tan(th);
  const c = check(sim);
  record('tilted gravity 20°', !c.nan && !c.out && Math.abs(slope - want) / want < 0.15,
    `slope ${slope.toFixed(3)} vs tan20 ${want.toFixed(3)} over ${xs.length} columns`);
}

function testBalls() {
  for (const [density, label] of [[500, 'floats'], [1500, 'sinks']]) {
    const sim = pool(0.05, 0.3);
    run(sim, 1.5, 1 / 60);
    const [Lx, Ly, Lz] = sim.size;
    const r = 0.08;
    const ball = sim.addBall({ x: 0.5 * Lx, y: 0.8 * Ly, z: 0.5 * Lz, r, density, color: [1, 0.4, 0.2] });
    let maxY = 0, minY = 1e9, bad = false;
    run(sim, 6, 1 / 60, () => {
      if (!Number.isFinite(ball.x + ball.y + ball.z)) bad = true;
      if (ball.y < ball.r - 1e-6 || ball.y > Ly - ball.r + 1e-6) bad = true;
    });
    // record the bobbing over the last second
    run(sim, 1, 1 / 60, () => { maxY = Math.max(maxY, ball.y); minY = Math.min(minY, ball.y); });
    const speed = Math.hypot(ball.vx, ball.vy, ball.vz);
    const level = sim._levelAround(ball.x, ball.z, r + 0.75 * sim.h);
    if (density < 1000) {
      const sub = ball.submerged;
      record('ball density 500 floats', !bad && speed < 0.15 && sub > 0.3 && sub < 0.75 && maxY - minY < 0.03,
        `y ${ball.y.toFixed(3)} level ${level.toFixed(3)} submerged ${sub.toFixed(2)} speed ${speed.toFixed(3)} bob ${(maxY - minY).toFixed(4)}`);
    } else {
      record('ball density 1500 sinks', !bad && ball.y < r + 0.02,
        `y ${ball.y.toFixed(3)} (r ${r}) speed ${speed.toFixed(3)}`);
    }
  }
}

// True submerged fraction of a ball measured against the far-field water level (columns more than
// 3r away), not the sim's own estimate, in open water and pinned into a corner.
function testBallDepth() {
  const notes = [];
  let ok = true;
  for (const h of [0.055, 0.045, 0.038]) {
    for (const where of ['open', 'corner']) {
      const sim = pool(h, 0.3);
      run(sim, 1, 1 / 60);
      const [Lx, Ly, Lz] = sim.size, r = 0.075;
      const x0 = where === 'open' ? 0.5 * Lx : r, z0 = where === 'open' ? 0.5 * Lz : r;
      const ball = sim.addBall({ x: x0, y: 0.5 * Ly, z: z0, r, density: 500 });
      let acc = 0, n = 0;
      run(sim, 8, 1 / 60, (i) => {
        ball.x = x0; ball.z = z0; ball.vx = 0; ball.vz = 0; // pin horizontally
        if (i < 360) return;
        let s = 0, c = 0;
        for (let k = 0; k < sim.hfNz; k++) for (let ii = 0; ii < sim.hfNx; ii++) {
          const cx = (ii + 0.5) * sim.h, cz = (k + 0.5) * sim.h;
          if (Math.hypot(cx - ball.x, cz - ball.z) > 3 * r) { s += sim.heightField[ii + sim.hfNx * k]; c++; }
        }
        const level = s / c, hs = Math.min(2 * r, Math.max(0, level - (ball.y - r)));
        acc += (Math.PI * hs * hs * (3 * r - hs) / 3) / (4 / 3 * Math.PI * r * r * r); n++;
      });
      const frac = acc / n;
      if (!(frac > 0.35 && frac < 0.68)) ok = false;
      notes.push(`h=${h} ${where} ${frac.toFixed(2)}`);
    }
  }
  record('density-500 ball floats half submerged (true depth, open + corner)', ok, notes.join(', '));
}

function testStirrer() {
  const sim = pool(0.05, 0.35);
  run(sim, 1, 1 / 30);
  const ke0 = kinetic(sim);
  const [Lx, Ly, Lz] = sim.size;
  let peakSpeed = 0, bad = null, keMax = 0;
  const R = 0.3, w = 2 * Math.PI * 1.5; // 1.5 rev/s → ~2.8 m/s
  run(sim, 3, 1 / 30, (i, t) => {
    const x = 0.5 * Lx + R * Math.cos(w * t), z = 0.5 * Lz + 0.6 * 0.5 * Lz * Math.sin(w * t);
    const vx = -R * w * Math.sin(w * t), vz = 0.6 * 0.5 * Lz * w * Math.cos(w * t);
    sim.setStirrer(true, x, 0.18, z, 0.075, vx, 0, vz);
    if (i % 10 === 0) { const c = check(sim); if (c.nan || c.out) bad = bad || c; }
    peakSpeed = Math.max(peakSpeed, sim.stats.maxSpeed);
    keMax = Math.max(keMax, kinetic(sim));
  });
  sim.setStirrer(false);
  run(sim, 1, 1 / 30);
  const c = check(sim);
  record('stirrer fast circle (dt=1/30)', !bad && !c.nan && !c.out && peakSpeed <= sim.maxParticleSpeed + 1e-6 && keMax > 20 * Math.max(ke0, 1e-4),
    `peak speed ${peakSpeed.toFixed(2)} m/s, KE ${ke0.toExponential(2)} → ${keMax.toExponential(2)}, substeps last ${sim.stats.substeps}`);
}

// Pouring into an empty tank must not lock a too-low rest density (water would stand too tall).
function testEmptyPour() {
  const sim = new FlipFluid3D({ size: SIZE, h: 0.045, maxParticles: 40000 });
  const [Lx, Ly, Lz] = sim.size, d = 2 * sim.particleRadius;
  run(sim, 10, 1 / 60, () => {
    const n = Math.round(0.01 / 60 / (d * d * d));
    sim.emit([0.5 * Lx, 0.85 * Ly, 0.5 * Lz], 0.045, [0, -1.6, 0], n);
  });
  run(sim, 6, 1 / 60);
  const expected = sim.numParticles * d * d * d / (Lx * Lz);
  const hs = hfStats(sim);
  const err = (hs.mean - expected) / expected;
  record('pour into empty tank keeps volume', Math.abs(err) < 0.12,
    `${sim.numParticles} particles, level ${hs.mean.toFixed(3)} vs ${expected.toFixed(3)} (${(err * 100).toFixed(1)}%), rest ${sim.stats.restDensity.toFixed(2)}`);
}

function testEmitDrain() {
  const sim = pool(0.05, 0.25, 16000);
  const [Lx, Ly, Lz] = sim.size;
  let over = false, bad = null;
  run(sim, 3, 1 / 60, (i) => {
    sim.emit([0.3 * Lx, 0.85 * Ly, 0.5 * Lz], 0.05, [0, -1.6, 0], 400, [0.95, 0.26, 0.3]);
    if (sim.numParticles > sim.maxParticles) over = true;
    if (i % 20 === 0) { const c = check(sim); if (c.nan || c.out) bad = bad || c; }
  });
  const full = sim.numParticles;
  let removed = 0;
  for (let i = 0; i < 60; i++) { removed += sim.removeSphere([0.5 * Lx, 0.1, 0.5 * Lz], 0.12); sim.step(1 / 60); }
  const c = check(sim);
  record('emit spam to max + drain', !over && !bad && !c.nan && !c.out && full === sim.maxParticles && removed > 500 && sim.numParticles === full - removed,
    `filled ${full}/${sim.maxParticles}, drained ${removed}, now ${sim.numParticles}`);
}

function testEdgeCases() {
  const notes = [];
  let ok = true;
  const empty = new FlipFluid3D({ size: SIZE, h: 0.05, maxParticles: 1000 });
  for (let i = 0; i < 30; i++) empty.step(1 / 60);
  const ce = check(empty);
  if (ce.nan || empty.numParticles !== 0) { ok = false; notes.push('empty failed'); }
  empty.addBall({ x: 0.5, y: 0.5, z: 0.3, r: 0.07, density: 500 });
  for (let i = 0; i < 60; i++) empty.step(1 / 30);
  if (!(empty.balls[0].y < 0.08)) { ok = false; notes.push('ball in dry tank did not fall: y=' + empty.balls[0].y.toFixed(3)); }

  const sim = damBreak(0.05);
  run(sim, 0.5, 1 / 60);
  sim.reset();
  const n = sim.addBlock([0.2, 0, 0.1], [0.6, 0.3, 0.5]);
  run(sim, 0.5, 1 / 60);
  let c = check(sim);
  if (c.nan || c.out || n <= 0) { ok = false; notes.push('reset+addBlock failed'); }

  sim.gravity = [-9.81, 0, 0];
  run(sim, 2, 1 / 30);
  c = check(sim);
  if (c.nan || c.out) { ok = false; notes.push('gravity 90° failed'); }

  const corner = new FlipFluid3D({ size: SIZE, h: 0.05, maxParticles: 20000 });
  for (let i = 0; i < 6000; i++) corner._addParticle(0.05 + Math.random() * 0.01, 0.05 + Math.random() * 0.01, 0.05 + Math.random() * 0.01, 0, 0, 0, 0.7, 0.9, 0.97);
  run(corner, 2, 1 / 30);
  c = check(corner);
  if (c.nan || c.out) { ok = false; notes.push('corner cram failed ' + JSON.stringify(c)); }
  notes.push('corner cram max speed ' + corner.stats.maxSpeed.toFixed(2));

  // params changed at runtime, absurd dt values
  sim.flipRatio = 0.5; sim.numPressureIters = 5; sim.numParticleIters = 0; sim.step(0); sim.step(-1); sim.step(NaN); sim.step(1);
  c = check(sim);
  if (c.nan || c.out) { ok = false; notes.push('runtime params failed'); }
  record('edge cases', ok, notes.join('; '));
}

function testClassicScript() {
  const code = fs.readFileSync(path.join(__dirname, '..', 'src', 'sim.js'), 'utf8');
  const ctx = { self: {}, performance: { now: () => 0 }, Math, Float32Array, Float64Array, Int32Array, Uint8Array };
  ctx.self = ctx;
  vm.createContext(ctx);
  vm.runInContext(code, ctx);
  record('loads as classic script (self.FlipFluid3D)', typeof ctx.FlipFluid3D === 'function', '');
}

function bench() {
  console.log('\nbenchmark: settled dam break, avg ms per step(1/60) over 120 steps');
  const rows = [];
  for (const h of [0.06, 0.05, 0.045, 0.04, 0.035]) {
    const sim = damBreak(h);
    run(sim, 2.5, 1 / 60);
    const t0 = process.hrtime.bigint();
    let sub = 0;
    for (let i = 0; i < 120; i++) { sim.step(1 / 60); sub += sim.stats.substeps; }
    const ms = Number(process.hrtime.bigint() - t0) / 1e6 / 120;
    rows.push({ h, particles: sim.numParticles, grid: `${sim.nx - 2}x${sim.ny - 2}x${sim.nz - 2}`, msPerStep: +ms.toFixed(2), substeps: +(sub / 120).toFixed(2) });
  }
  console.table(rows);
  return rows;
}

if (!args.has('--bench-only')) {
  testClassicScript();
  testDamBreak();
  testTilt();
  testBalls();
  testBallDepth();
  testEmptyPour();
  testStirrer();
  testEmitDrain();
  testEdgeCases();
  const failed = results.filter((r) => !r.pass).length;
  console.log(`\n${results.length - failed}/${results.length} passed`);
}
if (!args.has('--no-bench')) bench();
