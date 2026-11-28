/* sim.js — FlipFluid3D: CPU 3D FLIP/PIC particle water for the particle water tank.
 *
 * Bridson-style FLIP on a MAC grid, using the step structure of Matthias Müller's 2D
 * "FLIP water" demo generalised to 3D. One substep:
 *   integrate particles (gravity) → sort particles by cell (counting sort, physically reorders
 *   pos/vel/col) → push overlapping particles apart (also diffuses tint) → collide with the
 *   moving spheres and the walls → P2G (trilinear, half-cell offsets per component) + particle
 *   density at cell centres → SOR Gauss-Seidel pressure projection over a compact list of fluid
 *   cells with density-based drift compensation → G2P (PIC/FLIP blend over valid faces).
 * The stirrer and the balls are moving solid spheres for the grid; balls additionally feel
 * buoyancy (sphere cap under the local water level), drag toward the local water velocity,
 * gravity, and collide with the walls, each other and the stirrer.
 *
 * Grid: cell (i,j,k) → c = i + nx*(j + ny*k); i = 0 and i = nx-1 (likewise j, k) form the solid
 * border. Grid coordinates = sim coordinates + h. u[c] lies on the face between cells (i-1,j,k)
 * and (i,j,k), v[c] on the face below cell c, w[c] on the face behind it.
 */
(function (root) {
  'use strict';

  const AIR = 0, FLUID = 1, SOLID = 2;
  const MAX_BALLS = 8;
  const MAX_OBS = MAX_BALLS + 1;        // stirrer + balls
  const OBS = 8;                        // obstacle record: x y z R vx vy vz kind
  const BOX = 7;                        // obstacle cell box: i0 i1 j0 j1 k0 k1 obstacleIndex
  const KIND_STIRRER = 0, KIND_BALL = 1;
  const RHO_WATER = 1000;
  const DEFAULT_TINT = Object.freeze([0.70, 0.90, 0.97]);
  const ZERO3 = Object.freeze([0, 0, 0]);

  // 14 unit directions (6 axes + 8 cube diagonals) used to probe the water around a ball.
  const PROBE_DIRS = (function () {
    const d = [1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1];
    const s = 1 / Math.sqrt(3);
    for (let i = 0; i < 8; i++) d.push(i & 1 ? s : -s, i & 2 ? s : -s, i & 4 ? s : -s);
    return new Float64Array(d);
  })();
  // 8 unit directions in the xz plane (cos, sin) for sampling the water level around a ball.
  const RING = (function () {
    const a = new Float64Array(16);
    for (let i = 0; i < 8; i++) { a[2 * i] = Math.cos(i * Math.PI / 4); a[2 * i + 1] = Math.sin(i * Math.PI / 4); }
    return a;
  })();

  const nowMs = (typeof performance !== 'undefined' && performance && typeof performance.now === 'function')
    ? function () { return performance.now(); }
    : function () { return Date.now(); };

  // Largest float32 <= x and smallest float32 >= x (x > 0). Bounds rounded this way keep values that
  // were clamped in double precision inside [r, L - r] after they are stored in a Float32Array.
  const F32 = new Float32Array(1), I32 = new Int32Array(F32.buffer);
  function f32Floor(x) { F32[0] = x; if (F32[0] > x) I32[0] -= 1; return F32[0]; }
  function f32Ceil(x) { F32[0] = x; if (F32[0] < x) I32[0] += 1; return F32[0]; }
  function num(x, fallback) { x = +x; return Number.isFinite(x) ? x : fallback; }
  function clamp(x, a, b) { return x < a ? a : x > b ? b : x; }

  // The per-particle kernels below take their fractional inputs through this scratch array:
  // S = [tx, ty, tz, value]. Passing doubles as arguments to calls V8 does not inline boxes each
  // one as a heap number, which costs ~200 bytes per particle per substep and frequent GCs.
  const S = new Float64Array(4);

  // Trilinear splat of S[3] into f (weights into d). c = index of the low corner, (S[0..2]) the
  // fractional position inside the 2x2x2 stencil; nx / nxy are the y and z strides.
  function splat(f, d, c, nx, nxy) {
    const tx = S[0], ty = S[1], tz = S[2], val = S[3];
    const sx = 1 - tx, sy = 1 - ty, sz = 1 - tz;
    const c1 = c + nxy;
    let w;
    w = sx * sy * sz; f[c] += val * w; d[c] += w;
    w = tx * sy * sz; f[c + 1] += val * w; d[c + 1] += w;
    w = sx * ty * sz; f[c + nx] += val * w; d[c + nx] += w;
    w = tx * ty * sz; f[c + nx + 1] += val * w; d[c + nx + 1] += w;
    w = sx * sy * tz; f[c1] += val * w; d[c1] += w;
    w = tx * sy * tz; f[c1 + 1] += val * w; d[c1 + 1] += w;
    w = sx * ty * tz; f[c1 + nx] += val * w; d[c1 + nx] += w;
    w = tx * ty * tz; f[c1 + nx + 1] += val * w; d[c1 + nx + 1] += w;
  }
  function splatW(d, c, nx, nxy) {
    const tx = S[0], ty = S[1], tz = S[2];
    const sx = 1 - tx, sy = 1 - ty, sz = 1 - tz;
    const c1 = c + nxy;
    d[c] += sx * sy * sz; d[c + 1] += tx * sy * sz; d[c + nx] += sx * ty * sz; d[c + nx + 1] += tx * ty * sz;
    d[c1] += sx * sy * tz; d[c1 + 1] += tx * sy * tz; d[c1 + nx] += sx * ty * tz; d[c1 + nx + 1] += tx * ty * tz;
  }
  // G2P gather over the faces marked valid (valid[c] is 0 or 1). Writes G = [weight, PIC sum, FLIP sum]
  // where the FLIP sum accumulates (new - pre-solve) grid velocity.
  const G = new Float64Array(3);
  function gather(f, pf, valid, c, nx, nxy) {
    const tx = S[0], ty = S[1], tz = S[2];
    const sx = 1 - tx, sy = 1 - ty, sz = 1 - tz;
    const c1 = c + nxy;
    let ws = 0, pic = 0, dlt = 0, w, q, k;
    k = c;           w = sx * sy * sz * valid[k]; q = f[k]; ws += w; pic += w * q; dlt += w * (q - pf[k]);
    k = c + 1;       w = tx * sy * sz * valid[k]; q = f[k]; ws += w; pic += w * q; dlt += w * (q - pf[k]);
    k = c + nx;      w = sx * ty * sz * valid[k]; q = f[k]; ws += w; pic += w * q; dlt += w * (q - pf[k]);
    k = c + nx + 1;  w = tx * ty * sz * valid[k]; q = f[k]; ws += w; pic += w * q; dlt += w * (q - pf[k]);
    k = c1;          w = sx * sy * tz * valid[k]; q = f[k]; ws += w; pic += w * q; dlt += w * (q - pf[k]);
    k = c1 + 1;      w = tx * sy * tz * valid[k]; q = f[k]; ws += w; pic += w * q; dlt += w * (q - pf[k]);
    k = c1 + nx;     w = sx * ty * tz * valid[k]; q = f[k]; ws += w; pic += w * q; dlt += w * (q - pf[k]);
    k = c1 + nx + 1; w = tx * ty * tz * valid[k]; q = f[k]; ws += w; pic += w * q; dlt += w * (q - pf[k]);
    G[0] = ws; G[1] = pic; G[2] = dlt;
  }
  // Plain trilinear interpolation (no validity mask).
  function interp(f, c, nx, nxy, tx, ty, tz) {
    const sx = 1 - tx, sy = 1 - ty, sz = 1 - tz;
    const c1 = c + nxy;
    return sz * (sy * (sx * f[c] + tx * f[c + 1]) + ty * (sx * f[c + nx] + tx * f[c + nx + 1])) +
      tz * (sy * (sx * f[c1] + tx * f[c1 + 1]) + ty * (sx * f[c1 + nx] + tx * f[c1 + nx + 1]));
  }

  class FlipFluid3D {
    constructor(opts) {
      opts = opts || {};
      const size = opts.size || [1.6, 0.9, 0.72];
      const h = opts.h > 0 ? +opts.h : 0.045;
      const nx = Math.max(1, Math.round(num(size[0], 1.6) / h)) + 2;
      const ny = Math.max(1, Math.round(num(size[1], 0.9) / h)) + 2;
      const nz = Math.max(1, Math.round(num(size[2], 0.72) / h)) + 2;
      this.h = h; this.nx = nx; this.ny = ny; this.nz = nz;
      this.size = [(nx - 2) * h, (ny - 2) * h, (nz - 2) * h];
      const r = opts.particleRadius > 0 ? +opts.particleRadius : 0.3 * h;
      this.particleRadius = r;
      this.maxParticles = opts.maxParticles > 0 ? Math.floor(opts.maxParticles) : 60000;
      this.numParticles = 0;
      const maxP = this.maxParticles;
      this.pos = new Float32Array(3 * maxP);
      this.vel = new Float32Array(3 * maxP);
      this.col = new Float32Array(3 * maxP);
      this.hfNx = nx - 2;
      this.hfNz = nz - 2;
      this.heightField = new Float32Array(this.hfNx * this.hfNz);
      this.balls = [];
      this.stirrer = { active: false, x: 0, y: 0, z: 0, r: 0.07, vx: 0, vy: 0, vz: 0 };
      this.stats = { stepMs: 0, substeps: 0, maxSpeed: 0, restDensity: 0 };

      // Tunables from the contract.
      this.gravity = [0, -9.81, 0];
      this.flipRatio = 0.9;
      this.numPressureIters = 40;
      this.numParticleIters = 2;
      this.overRelaxation = 1.9;
      this.compensateDrift = true;
      this.maxSubsteps = 3;
      this.colorDiffusion = 0.002;
      // Extra knobs (safe defaults).
      this.driftStiffness = 1.0;      // m/s of target divergence per particle/cell of excess density
      this.driftThreshold = 0.25;     // dead zone around the rest density (fraction) before drift correction acts
      this.driftPull = 1.0;           // also draw water into under-dense interior cells (keeps volume after splashes)
      this.maxParticleSpeed = 8.0;    // m/s, safety cap against explosions
      this.cflNumber = 1.0;           // cells a particle may travel per substep before substepping
      this.ballLinearDrag = 3.0;      // 1/s at full submersion (damps bobbing)
      this.ballDragCoeff = 0.6;       // quadratic drag coefficient C_d
      this.ballRestitution = 0.3;     // wall / ball bounces

      // Particle bounds [r, L - r], rounded inward to float32.
      this._lo = new Float64Array(3);
      this._hi = new Float64Array(3);
      for (let a = 0; a < 3; a++) {
        let lo = f32Ceil(r), hi = f32Floor(this.size[a] - r);
        if (!(lo <= hi)) lo = hi = f32Floor(0.5 * this.size[a]);
        this._lo[a] = lo; this._hi[a] = hi;
      }
      // Rest density of a lattice with spacing 2r, in particles per cell (fallback / sanity range).
      this._latticeDensity = Math.pow(h / (2 * r), 3);
      this._restDensity = 0;

      // MAC grid.
      const nCells = nx * ny * nz;
      this._nCells = nCells;
      this._u = new Float32Array(nCells); this._v = new Float32Array(nCells); this._w = new Float32Array(nCells);
      // P2G weights; reused as face validity in G2P.
      this._du = new Float32Array(nCells); this._dv = new Float32Array(nCells); this._dw = new Float32Array(nCells);
      // Pre-solve velocities; reused as (u - flip*uPrev) in G2P.
      this._pu = new Float32Array(nCells); this._pv = new Float32Array(nCells); this._pw = new Float32Array(nCells);
      this._dens = new Float32Array(nCells);
      this._s = new Float32Array(nCells);           // 0 = solid, 1 = open
      this._type = new Uint8Array(nCells);
      this._fluidCells = new Int32Array(nCells);
      this._numFluid = 0;
      this._cellInvS = new Float32Array(nCells);    // per fluid-list entry: omega / (number of open faces)
      this._cellComp = new Float32Array(nCells);    // per fluid-list entry: drift-compensation target divergence

      // Moving spheres (stirrer + balls) and the cell boxes they marked solid last substep.
      this._obs = new Float64Array(MAX_OBS * OBS);
      this._numObs = 0;
      this._obsBox = new Int32Array(MAX_OBS * BOX);
      this._numObsBox = 0;
      this._stPrev = new Float64Array(3);
      this._stPrevActive = false;
      this._stInterp = false;
      this._g = new Float64Array(3);

      // Particle sorting / separation grid (cell size 2.2 r, one empty padding layer on every side,
      // y is the slowest axis so the occupied part is one contiguous index range).
      const sepH = 2.2 * r;
      this._sepInv = 1 / sepH;
      this._sepNx = Math.floor(this.size[0] / sepH) + 3;
      this._sepNy = Math.floor(this.size[1] / sepH) + 3;
      this._sepNz = Math.floor(this.size[2] / sepH) + 3;
      const sepCells = this._sepNx * this._sepNy * this._sepNz;
      this._sepStart = new Int32Array(sepCells + 1);
      const sx = this._sepNx, sxz = this._sepNx * this._sepNz;
      // The 13 "forward" neighbour cells (linear offset > 0): each particle pair is visited once.
      const offs = [];
      for (let dy = 0; dy <= 1; dy++) for (let dz = -1; dz <= 1; dz++) for (let dx = -1; dx <= 1; dx++) {
        const o = dx + sx * dz + sxz * dy;
        if (o > 0) offs.push(o);
      }
      this._sepOffsets = new Int32Array(offs);
      this._pCell = new Int32Array(maxP);
      this._sortedCell = new Int32Array(maxP);
      this._tmpPos = new Float32Array(3 * maxP);
      this._tmpVel = new Float32Array(3 * maxP);
      this._tmpCol = new Float32Array(3 * maxP);

      this._hfTmp = new Float32Array(this.hfNx * this.hfNz);
      this._hfTmp2 = new Float32Array(this.hfNx * this.hfNz);
      this._probe = new Float64Array(4);
      this._vtmp = new Float64Array(3);
      this._maxSpeed = 0;

      this._initCells();
    }

    // Border cells solid, everything else air; all velocities zero.
    _initCells() {
      const nx = this.nx, ny = this.ny, nz = this.nz, s = this._s, type = this._type;
      for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const c = i + nx * (j + ny * k);
        const border = i === 0 || j === 0 || k === 0 || i === nx - 1 || j === ny - 1 || k === nz - 1;
        s[c] = border ? 0 : 1;
        type[c] = border ? SOLID : AIR;
      }
      this._numFluid = 0;
      this._numObsBox = 0;
      this._u.fill(0); this._v.fill(0); this._w.fill(0);
      this._pu.fill(0); this._pv.fill(0); this._pw.fill(0);
      this._du.fill(0); this._dv.fill(0); this._dw.fill(0);
      this._dens.fill(0);
    }

    // ------------------------------------------------------------------ public API

    /** Remove all particles, clear the grid and forget the rest density. Balls are kept. */
    reset() {
      this.numParticles = 0;
      this._restDensity = 0;
      this._maxSpeed = 0;
      this._stPrevActive = false;
      this.stats.restDensity = 0;
      this.stats.maxSpeed = 0;
      this._initCells();
      this.heightField.fill(0);
    }

    /** Fill a box with particles on a 2r lattice (+ small jitter). opts = {vel, color}. */
    addBlock(min, max, opts) {
      opts = opts || {};
      const r = this.particleRadius, d = 2 * r, L = this.size;
      const v = opts.vel || ZERO3, c = this._tint(opts.color);
      const vx = num(v[0], 0), vy = num(v[1], 0), vz = num(v[2], 0);
      const lo = [0, 0, 0], cnt = [0, 0, 0];
      for (let a = 0; a < 3; a++) {
        const p = num(min && min[a], NaN), q = num(max && max[a], NaN);
        const a0 = Math.max(0, Math.min(p, q)), a1 = Math.min(L[a], Math.max(p, q));
        lo[a] = a0;
        cnt[a] = a1 > a0 ? Math.floor((a1 - a0) / d + 1e-6) : 0;
      }
      const jit = 0.1 * r;
      let added = 0;
      for (let k = 0; k < cnt[2]; k++) for (let j = 0; j < cnt[1]; j++) for (let i = 0; i < cnt[0]; i++) {
        const x = lo[0] + r + d * i + jit * (2 * Math.random() - 1);
        const y = lo[1] + r + d * j + jit * (2 * Math.random() - 1);
        const z = lo[2] + r + d * k + jit * (2 * Math.random() - 1);
        if (!this._addParticle(x, y, z, vx, vy, vz, c[0], c[1], c[2])) return added;
        added++;
      }
      return added;
    }

    /** Fill a sphere with particles on a 2r lattice centred on `center`. opts = {vel, color}. */
    addSphere(center, radius, opts) {
      opts = opts || {};
      const r = this.particleRadius, d = 2 * r;
      const cx = num(center && center[0], NaN), cy = num(center && center[1], NaN), cz = num(center && center[2], NaN);
      const R = num(radius, 0);
      if (!(R > 0) || !Number.isFinite(cx + cy + cz)) return 0;
      const v = opts.vel || ZERO3, c = this._tint(opts.color);
      const vx = num(v[0], 0), vy = num(v[1], 0), vz = num(v[2], 0);
      const m = Math.floor(R / d), R2 = R * R, L = this.size, jit = 0.1 * r;
      let added = 0;
      for (let k = -m; k <= m; k++) for (let j = -m; j <= m; j++) for (let i = -m; i <= m; i++) {
        const ox = i * d, oy = j * d, oz = k * d;
        if (ox * ox + oy * oy + oz * oz > R2) continue;
        const x = cx + ox, y = cy + oy, z = cz + oz;
        if (x < 0 || y < 0 || z < 0 || x > L[0] || y > L[1] || z > L[2]) continue;
        if (!this._addParticle(x + jit * (2 * Math.random() - 1), y + jit * (2 * Math.random() - 1),
          z + jit * (2 * Math.random() - 1), vx, vy, vz, c[0], c[1], c[2])) return added;
        added++;
      }
      return added;
    }

    /** Pouring: up to `count` particles at random points of a disk (radius) centred at `center`,
     *  perpendicular to `vel`, all moving with `vel`. Never exceeds maxParticles. */
    emit(center, radius, vel, count, color) {
      count = Math.floor(num(count, 0));
      const room = this.maxParticles - this.numParticles;
      if (count <= 0 || room <= 0) return 0;
      if (count > room) count = room;
      const cx = num(center && center[0], NaN), cy = num(center && center[1], NaN), cz = num(center && center[2], NaN);
      if (!Number.isFinite(cx + cy + cz)) return 0;
      const vx = num(vel && vel[0], 0), vy = num(vel && vel[1], 0), vz = num(vel && vel[2], 0);
      const sp = Math.sqrt(vx * vx + vy * vy + vz * vz);
      let ax = 0, ay = -1, az = 0;                        // stream axis
      if (sp > 1e-6) { ax = vx / sp; ay = vy / sp; az = vz / sp; }
      // Orthonormal basis (e1, e2) of the disk plane.
      let tx = 1, ty = 0, tz = 0;
      if (Math.abs(ax) > 0.9) { tx = 0; ty = 1; }
      let e1x = ay * tz - az * ty, e1y = az * tx - ax * tz, e1z = ax * ty - ay * tx;
      const l1 = Math.sqrt(e1x * e1x + e1y * e1y + e1z * e1z);
      e1x /= l1; e1y /= l1; e1z /= l1;
      const e2x = ay * e1z - az * e1y, e2y = az * e1x - ax * e1z, e2z = ax * e1y - ay * e1x;
      const rad = Math.max(0, num(radius, 0)), c = this._tint(color), r = this.particleRadius;
      for (let m = 0; m < count; m++) {
        const rr = rad * Math.sqrt(Math.random()), th = 2 * Math.PI * Math.random();
        const o1 = rr * Math.cos(th), o2 = rr * Math.sin(th), o3 = r * (2 * Math.random() - 1);
        this._addParticle(cx + e1x * o1 + e2x * o2 + ax * o3, cy + e1y * o1 + e2y * o2 + ay * o3,
          cz + e1z * o1 + e2z * o2 + az * o3, vx, vy, vz, c[0], c[1], c[2]);
      }
      return count;
    }

    /** Delete the particles inside a sphere (drain tool); live particles stay packed in 0..n-1. */
    removeSphere(center, radius) {
      const cx = num(center && center[0], NaN), cy = num(center && center[1], NaN), cz = num(center && center[2], NaN);
      const R = num(radius, 0);
      if (!(R > 0) || !Number.isFinite(cx + cy + cz)) return 0;
      const pos = this.pos, vel = this.vel, col = this.col, R2 = R * R;
      let n = this.numParticles, removed = 0, i = 0;
      while (i < n) {
        const i3 = 3 * i;
        const dx = pos[i3] - cx, dy = pos[i3 + 1] - cy, dz = pos[i3 + 2] - cz;
        if (dx * dx + dy * dy + dz * dz < R2) {
          n--;
          const l3 = 3 * n;                       // move the last particle into the hole
          pos[i3] = pos[l3]; pos[i3 + 1] = pos[l3 + 1]; pos[i3 + 2] = pos[l3 + 2];
          vel[i3] = vel[l3]; vel[i3 + 1] = vel[l3 + 1]; vel[i3 + 2] = vel[l3 + 2];
          col[i3] = col[l3]; col[i3 + 1] = col[l3 + 1]; col[i3 + 2] = col[l3 + 2];
          removed++;
        } else i++;
      }
      this.numParticles = n;
      return removed;
    }

    /** Kinematic probe sphere driven by the pointer. */
    setStirrer(active, x, y, z, r, vx, vy, vz) {
      const st = this.stirrer;
      st.active = !!active;
      st.x = num(x, st.x); st.y = num(y, st.y); st.z = num(z, st.z);
      st.r = Math.max(0, num(r, st.r));
      st.vx = num(vx, 0); st.vy = num(vy, 0); st.vz = num(vz, 0);
    }

    /** Add a dynamic floating ball ({x,y,z,r,density,color}); returns it, or null when 8 exist. */
    addBall(o) {
      o = o || {};
      if (this.balls.length >= MAX_BALLS) return null;
      const L = this.size;
      const r = clamp(num(o.r, 0.07), 0.005, 0.45 * Math.min(L[0], L[1], L[2]));
      const col = o.color && o.color.length >= 3 ? [num(o.color[0], 1), num(o.color[1], 0.5), num(o.color[2], 0.2)] : [0.95, 0.45, 0.2];
      const ball = {
        x: clamp(num(o.x, 0.5 * L[0]), r, L[0] - r),
        y: clamp(num(o.y, L[1] - r), r, L[1] - r),
        z: clamp(num(o.z, 0.5 * L[2]), r, L[2] - r),
        vx: num(o.vx, 0), vy: num(o.vy, 0), vz: num(o.vz, 0),
        r, density: num(o.density, 500) > 0 ? num(o.density, 500) : 500,
        color: col, held: false, q: [0, 0, 0, 1],
        wx: 0, wy: 0, wz: 0,     // angular velocity (rad/s), drives q
        submerged: 0,            // submerged volume fraction from the last step (0..1)
      };
      this.balls.push(ball);
      return ball;
    }

    removeBall(ball) {
      const i = this.balls.indexOf(ball);
      if (i >= 0) this.balls.splice(i, 1);
    }

    clearBalls() { this.balls.length = 0; }

    _tint(color) {
      if (!color || color.length < 3) return DEFAULT_TINT;
      return [clamp(num(color[0], 0.7), 0.001, 1), clamp(num(color[1], 0.9), 0.001, 1), clamp(num(color[2], 0.97), 0.001, 1)];
    }

    _addParticle(x, y, z, vx, vy, vz, c0, c1, c2) {
      const n = this.numParticles;
      if (n >= this.maxParticles) return false;
      const lo = this._lo, hi = this._hi, i = 3 * n;
      this.pos[i] = clamp(x, lo[0], hi[0]);
      this.pos[i + 1] = clamp(y, lo[1], hi[1]);
      this.pos[i + 2] = clamp(z, lo[2], hi[2]);
      this.vel[i] = vx; this.vel[i + 1] = vy; this.vel[i + 2] = vz;
      this.col[i] = c0; this.col[i + 1] = c1; this.col[i + 2] = c2;
      this.numParticles = n + 1;
      return true;
    }

    // ------------------------------------------------------------------ simulation

    /** Advance by dt seconds, sub-stepping by CFL on the fastest particle / ball / stirrer. */
    step(dt) {
      const t0 = nowMs();
      const st = this.stats;
      dt = num(dt, 0);
      if (!(dt > 0)) { st.stepMs = 0; st.substeps = 0; return; }
      if (dt > 0.05) dt = 0.05;
      const g = this._g, gin = this.gravity || ZERO3;
      g[0] = clamp(num(gin[0], 0), -60, 60);
      g[1] = clamp(num(gin[1], -9.81), -60, 60);
      g[2] = clamp(num(gin[2], 0), -60, 60);
      const gm = Math.sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
      let vmax = this._maxSpeed;
      const sr = this.stirrer;
      if (sr.active) vmax = Math.max(vmax, Math.sqrt(sr.vx * sr.vx + sr.vy * sr.vy + sr.vz * sr.vz));
      for (let b = 0; b < this.balls.length; b++) {
        const ball = this.balls[b];
        const bv = Math.sqrt(ball.vx * ball.vx + ball.vy * ball.vy + ball.vz * ball.vz);
        if (bv > vmax) vmax = bv;
      }
      if (!(vmax < 1e3)) vmax = 1e3; // also catches NaN
      const reach = (vmax + gm * dt) * dt;
      const maxSub = clamp(Math.floor(num(this.maxSubsteps, 3)), 1, 8);
      const cfl = Math.max(0.2, num(this.cflNumber, 1));
      const n = clamp(Math.ceil(reach / (cfl * this.h)), 1, maxSub);
      const sdt = dt / n;
      for (let s = 0; s < n; s++) this._substep(sdt, (s + 1) / n);
      this._stPrev[0] = sr.x; this._stPrev[1] = sr.y; this._stPrev[2] = sr.z;
      this._stPrevActive = sr.active;
      this._updateHeightField();
      st.substeps = n;
      st.maxSpeed = this._maxSpeed;
      st.restDensity = this._restDensity;
      st.stepMs = nowMs() - t0;
    }

    // Standard FLIP order: forces go through the grid so that water at rest stays exactly at rest
    // (pressure cancels gravity before any particle moves).
    _substep(dt, frac) {
      this._updateBalls(dt);
      this._markObstacles(frac);
      this._sortParticles();
      const iters = clamp(Math.floor(num(this.numParticleIters, 2)), 0, 6);
      if (iters > 0) this._separate(iters);
      this._collide();
      this._toGrid();
      this._addGravity(dt);
      this._solve();
      this._toParticles();
      this._advect(dt);
    }

    // Gravity on every grid face that is not next to a solid cell (after the pre-solve copy, so the
    // FLIP update carries gravity + pressure).
    _addGravity(dt) {
      const nC = this._nCells, nx = this.nx, nxy = nx * this.ny, s = this._s;
      const u = this._u, v = this._v, w = this._w, g = this._g;
      const gx = g[0] * dt, gy = g[1] * dt, gz = g[2] * dt;
      for (let c = nxy; c < nC; c++) {
        if (s[c] === 0) continue;
        if (s[c - 1] !== 0) u[c] += gx;
        if (s[c - nx] !== 0) v[c] += gy;
        if (s[c - nxy] !== 0) w[c] += gz;
      }
    }

    // Move particles with their new velocity: speed cap, NaN guard, wall clamp (keeps sort indices valid).
    _advect(dt) {
      const n = this.numParticles, pos = this.pos, vel = this.vel;
      const cap = Math.max(0.5, num(this.maxParticleSpeed, 8)), cap2 = cap * cap;
      const lo = this._lo, hi = this._hi;
      const lx = lo[0], ly = lo[1], lz = lo[2], hx = hi[0], hy = hi[1], hz = hi[2];
      for (let i3 = 0, e = 3 * n; i3 < e; i3 += 3) {
        let vx = vel[i3], vy = vel[i3 + 1], vz = vel[i3 + 2];
        const v2 = vx * vx + vy * vy + vz * vz;
        if (!(v2 <= cap2)) { // too fast, or NaN
          if (v2 > cap2 && v2 < Infinity) { const s = cap / Math.sqrt(v2); vx *= s; vy *= s; vz *= s; }
          else { vx = 0; vy = 0; vz = 0; }
        }
        let x = pos[i3] + vx * dt, y = pos[i3 + 1] + vy * dt, z = pos[i3 + 2] + vz * dt;
        if (!(x === x && y === y && z === z)) { x = 0.5 * (lx + hx); y = hy; z = 0.5 * (lz + hz); vx = vy = vz = 0; }
        if (x < lx) { x = lx; if (vx < 0) vx = 0; } else if (x > hx) { x = hx; if (vx > 0) vx = 0; }
        if (y < ly) { y = ly; if (vy < 0) vy = 0; } else if (y > hy) { y = hy; if (vy > 0) vy = 0; }
        if (z < lz) { z = lz; if (vz < 0) vz = 0; } else if (z > hz) { z = hz; if (vz > 0) vz = 0; }
        vel[i3] = vx; vel[i3 + 1] = vy; vel[i3 + 2] = vz;
        pos[i3] = x; pos[i3 + 1] = y; pos[i3 + 2] = z;
      }
    }

    // Floating balls: gravity + buoyancy of the submerged sphere cap (with added mass), drag toward
    // the local water velocity, wall bounces, ball-ball and stirrer-ball contacts, rolling spin.
    _updateBalls(dt) {
      const balls = this.balls, nb = balls.length;
      if (!nb) return;
      const g = this._g, L = this.size, h = this.h, vt = this._vtmp;
      const lin = Math.max(0, num(this.ballLinearDrag, 3));
      const cd = Math.max(0, num(this.ballDragCoeff, 0.6));
      const e = clamp(num(this.ballRestitution, 0.3), 0, 1);
      for (let q = 0; q < nb; q++) {
        const b = balls[q], r = b.r;
        if (!Number.isFinite(b.x + b.y + b.z + b.vx + b.vy + b.vz)) {
          b.x = 0.5 * L[0]; b.y = L[1] - r; b.z = 0.5 * L[2]; b.vx = b.vy = b.vz = 0;
        }
        if (b.held) {
          b.x = clamp(b.x, r, L[0] - r); b.y = clamp(b.y, r, L[1] - r); b.z = clamp(b.z, r, L[2] - r);
          continue;
        }
        const V = (4 / 3) * Math.PI * r * r * r;
        const m = Math.max(1e-6, b.density * V);
        const level = this._levelAround(b.x, b.z, r + 2 * h);
        const hs = clamp(level - (b.y - r), 0, 2 * r);
        const Vs = Math.PI * hs * hs * (3 * r - hs) / 3;
        const frac = Vs / V;
        b.submerged = frac;
        const mEff = m + 0.5 * RHO_WATER * Vs;
        const gs = (m - RHO_WATER * Vs) / mEff;     // net gravity scale after buoyancy
        const ax = g[0] * gs, ay = g[1] * gs, az = g[2] * gs;
        let k = 0, fvx = 0, fvy = 0, fvz = 0, haveFlow = false;
        if (frac > 0) {
          haveFlow = this._waterVelAround(b, vt);
          if (haveFlow) { fvx = vt[0]; fvy = vt[1]; fvz = vt[2]; }
          const rx = fvx - b.vx, ry = fvy - b.vy, rz = fvz - b.vz;
          const rel = Math.sqrt(rx * rx + ry * ry + rz * rz);
          k = frac * (lin + 0.5 * RHO_WATER * cd * Math.PI * r * r * rel / mEff);
        }
        // Drag is integrated implicitly so it is stable for any dt.
        const den = 1 + dt * (k + 0.05);
        b.vx = (b.vx + dt * (ax + k * fvx)) / den;
        b.vy = (b.vy + dt * (ay + k * fvy)) / den;
        b.vz = (b.vz + dt * (az + k * fvz)) / den;
        b.x += b.vx * dt; b.y += b.vy * dt; b.z += b.vz * dt;
        this._ballWalls(b, e);
        // Spin: roll on the floor, get turned by water flowing past a floating ball, decay otherwise.
        let tgx = 0, tgy = 0, tgz = 0, rate = 0.4 + 2.5 * frac;
        if (b.y <= r + 1e-3 && g[1] < 0) {
          tgx = b.vz / r; tgz = -b.vx / r; rate = 20;
          const f = 1 / (1 + dt * 1.2);           // rolling resistance
          b.vx *= f; b.vz *= f;
        } else if (haveFlow && frac < 1) {
          tgx = 0.5 * (fvz - b.vz) / r; tgz = -0.5 * (fvx - b.vx) / r; rate = 2;
        }
        const kk = 1 - Math.exp(-dt * rate);
        b.wx += (tgx - b.wx) * kk; b.wy += (tgy - b.wy) * kk; b.wz += (tgz - b.wz) * kk;
        this._spin(b, dt);
      }
      // contacts
      const st = this.stirrer;
      for (let i = 0; i < nb; i++) {
        const a = balls[i];
        const wa = a.held ? 0 : 1 / Math.max(1e-6, a.density * a.r * a.r * a.r);
        for (let j = i + 1; j < nb; j++) {
          const b = balls[j];
          const wb = b.held ? 0 : 1 / Math.max(1e-6, b.density * b.r * b.r * b.r);
          this._contact(a, wa, b.x, b.y, b.z, b.r, b.vx, b.vy, b.vz, wb, b, e);
        }
        if (st.active && st.r > 0 && wa > 0) this._contact(a, wa, st.x, st.y, st.z, st.r, st.vx, st.vy, st.vz, 0, null, e);
      }
      for (let i = 0; i < nb; i++) if (!balls[i].held) this._ballWalls(balls[i], e);
    }

    _ballWalls(b, e) {
      const L = this.size, r = b.r;
      if (b.x < r) { b.x = r; if (b.vx < 0) b.vx = -b.vx * e; } else if (b.x > L[0] - r) { b.x = L[0] - r; if (b.vx > 0) b.vx = -b.vx * e; }
      if (b.y < r) { b.y = r; if (b.vy < 0) b.vy = -b.vy * e; } else if (b.y > L[1] - r) { b.y = L[1] - r; if (b.vy > 0) b.vy = -b.vy * e; }
      if (b.z < r) { b.z = r; if (b.vz < 0) b.vz = -b.vz * e; } else if (b.z > L[2] - r) { b.z = L[2] - r; if (b.vz > 0) b.vz = -b.vz * e; }
    }

    // Sphere-sphere contact between ball a (inverse mass wa) and sphere o (wo, ball object ob or null).
    _contact(a, wa, ox, oy, oz, orad, ovx, ovy, ovz, wo, ob, e) {
      const dx = a.x - ox, dy = a.y - oy, dz = a.z - oz;
      const R = a.r + orad, d2 = dx * dx + dy * dy + dz * dz;
      if (d2 >= R * R) return;
      const W = wa + wo;
      if (!(W > 0)) return;
      const d = Math.sqrt(d2);
      let nx = 1, ny = 0, nz = 0;
      if (d > 1e-9) { nx = dx / d; ny = dy / d; nz = dz / d; }
      const pen = R - d, fa = wa / W, fo = wo / W;
      a.x += nx * pen * fa; a.y += ny * pen * fa; a.z += nz * pen * fa;
      if (ob) { ob.x -= nx * pen * fo; ob.y -= ny * pen * fo; ob.z -= nz * pen * fo; }
      const vn = (a.vx - ovx) * nx + (a.vy - ovy) * ny + (a.vz - ovz) * nz;
      if (vn < 0) {
        const J = -(1 + e) * vn / W;
        a.vx += J * wa * nx; a.vy += J * wa * ny; a.vz += J * wa * nz;
        if (ob) { ob.vx -= J * wo * nx; ob.vy -= J * wo * ny; ob.vz -= J * wo * nz; }
      }
    }

    // Integrate the orientation quaternion with the world-frame angular velocity: dq/dt = 0.5 * w * q.
    _spin(b, dt) {
      const q = b.q, wx = b.wx, wy = b.wy, wz = b.wz;
      if (!(Math.abs(wx) + Math.abs(wy) + Math.abs(wz) > 1e-9)) return;
      const qx = q[0], qy = q[1], qz = q[2], qw = q[3], hdt = 0.5 * dt;
      let nx = qx + hdt * (wx * qw + wy * qz - wz * qy);
      let ny = qy + hdt * (wy * qw + wz * qx - wx * qz);
      let nz = qz + hdt * (wz * qw + wx * qy - wy * qx);
      let nw = qw - hdt * (wx * qx + wy * qy + wz * qz);
      const l = Math.sqrt(nx * nx + ny * ny + nz * nz + nw * nw);
      if (!(l > 1e-9)) { q[0] = 0; q[1] = 0; q[2] = 0; q[3] = 1; return; }
      q[0] = nx / l; q[1] = ny / l; q[2] = nz / l; q[3] = nw / l;
    }

    // Build this substep's obstacle list (stirrer, then balls) and mark the cells they cover solid.
    _markObstacles(frac) {
      const s = this._s, box = this._obsBox, nx = this.nx, ny = this.ny, nz = this.nz;
      for (let b = 0, e = this._numObsBox * BOX; b < e; b += BOX) {      // undo last substep's marks
        for (let k = box[b + 4]; k <= box[b + 5]; k++) for (let j = box[b + 2]; j <= box[b + 3]; j++) {
          const row = nx * (j + ny * k);
          for (let i = box[b]; i <= box[b + 1]; i++) s[row + i] = 1;
        }
      }
      this._numObsBox = 0;
      const obs = this._obs;
      let m = 0;
      const st = this.stirrer;
      if (st.active && st.r > 0) {
        let x = st.x, y = st.y, z = st.z;
        if (this._stPrevActive) {          // walk the pointer path across substeps
          const p = this._stPrev;
          x = p[0] + (x - p[0]) * frac; y = p[1] + (y - p[1]) * frac; z = p[2] + (z - p[2]) * frac;
        }
        const o = m * OBS;
        obs[o] = x; obs[o + 1] = y; obs[o + 2] = z; obs[o + 3] = st.r;
        obs[o + 4] = st.vx; obs[o + 5] = st.vy; obs[o + 6] = st.vz; obs[o + 7] = KIND_STIRRER;
        m++;
      }
      for (let q = 0; q < this.balls.length && m < MAX_OBS; q++) {
        const b = this.balls[q], o = m * OBS;
        obs[o] = b.x; obs[o + 1] = b.y; obs[o + 2] = b.z; obs[o + 3] = b.r;
        obs[o + 4] = b.vx; obs[o + 5] = b.vy; obs[o + 6] = b.vz; obs[o + 7] = KIND_BALL;
        m++;
      }
      this._numObs = m;
      const h = this.h, inv = 1 / h;
      for (let q = 0; q < m; q++) {
        const o = q * OBS;
        const cx = obs[o] + h, cy = obs[o + 1] + h, cz = obs[o + 2] + h, R = obs[o + 3], R2 = R * R;
        if (!Number.isFinite(cx + cy + cz + R)) continue;
        const i0 = clamp(Math.floor((cx - R) * inv), 1, nx - 2), i1 = clamp(Math.floor((cx + R) * inv), 1, nx - 2);
        const j0 = clamp(Math.floor((cy - R) * inv), 1, ny - 2), j1 = clamp(Math.floor((cy + R) * inv), 1, ny - 2);
        const k0 = clamp(Math.floor((cz - R) * inv), 1, nz - 2), k1 = clamp(Math.floor((cz + R) * inv), 1, nz - 2);
        const bo = this._numObsBox * BOX;
        box[bo] = i0; box[bo + 1] = i1; box[bo + 2] = j0; box[bo + 3] = j1; box[bo + 4] = k0; box[bo + 5] = k1; box[bo + 6] = q;
        this._numObsBox++;
        for (let k = k0; k <= k1; k++) {
          const dz = (k + 0.5) * h - cz;
          for (let j = j0; j <= j1; j++) {
            const dy = (j + 0.5) * h - cy, row = nx * (j + ny * k);
            for (let i = i0; i <= i1; i++) {
              const dx = (i + 0.5) * h - cx;
              if (dx * dx + dy * dy + dz * dz < R2) s[row + i] = 0;
            }
          }
        }
      }
    }

    // Counting sort by separation-grid cell; physically reorders pos/vel/col for cache locality.
    _sortParticles() {
      const n = this.numParticles;
      if (n === 0) return;
      const pos = this.pos, vel = this.vel, col = this.col;
      const inv = this._sepInv, sx = this._sepNx, sxz = this._sepNx * this._sepNz;
      const start = this._sepStart, nCells = start.length - 1;
      const pCell = this._pCell, sorted = this._sortedCell;
      start.fill(0);
      for (let i = 0, i3 = 0; i < n; i++, i3 += 3) {
        const c = ((pos[i3] * inv) | 0) + 1 + sx * (((pos[i3 + 2] * inv) | 0) + 1) + sxz * (((pos[i3 + 1] * inv) | 0) + 1);
        pCell[i] = c;
        start[c]++;
      }
      let acc = 0;
      for (let c = 0; c < nCells; c++) { acc += start[c]; start[c] = acc; } // end of each cell
      start[nCells] = acc;
      const tp = this._tmpPos, tv = this._tmpVel, tc = this._tmpCol;
      for (let i = n - 1; i >= 0; i--) {
        const c = pCell[i], d = --start[c];                                  // ends become starts
        sorted[d] = c;
        const i3 = 3 * i, d3 = 3 * d;
        tp[d3] = pos[i3]; tp[d3 + 1] = pos[i3 + 1]; tp[d3 + 2] = pos[i3 + 2];
        tv[d3] = vel[i3]; tv[d3 + 1] = vel[i3 + 1]; tv[d3 + 2] = vel[i3 + 2];
        tc[d3] = col[i3]; tc[d3 + 1] = col[i3 + 1]; tc[d3 + 2] = col[i3 + 2];
      }
      pos.set(tp.subarray(0, 3 * n));
      vel.set(tv.subarray(0, 3 * n));
      col.set(tc.subarray(0, 3 * n));
    }

    // Push overlapping particles apart (each pair visited once via the 13 forward neighbour cells;
    // sorted order guarantees j > i) and let touching particles exchange a little tint.
    _separate(iters) {
      const n = this.numParticles;
      if (n < 2) return;
      const pos = this.pos, col = this.col, start = this._sepStart, cellOf = this._sortedCell;
      const offs = this._sepOffsets, nOff = offs.length;
      const minD = 2 * this.particleRadius, minD2 = minD * minD;
      const cd = clamp(num(this.colorDiffusion, 0), 0, 0.5);
      for (let it = 0; it < iters; it++) {
        const doCol = cd > 0 && it === 0;
        for (let i = 0; i < n; i++) {
          const c = cellOf[i], i3 = 3 * i;
          let px = pos[i3], py = pos[i3 + 1], pz = pos[i3 + 2];
          let j = i + 1, end = start[c + 1], o = -1;
          for (;;) {
            for (; j < end; j++) {
              const j3 = 3 * j;
              const dx = pos[j3] - px, dy = pos[j3 + 1] - py, dz = pos[j3 + 2] - pz;
              const d2 = dx * dx + dy * dy + dz * dz;
              if (d2 >= minD2 || d2 < 1e-14) continue;
              const d = Math.sqrt(d2), s = 0.5 * (minD - d) / d;
              const ox = dx * s, oy = dy * s, oz = dz * s;
              px -= ox; py -= oy; pz -= oz;
              pos[j3] += ox; pos[j3 + 1] += oy; pos[j3 + 2] += oz;
              if (doCol) {
                for (let a = 0; a < 3; a++) {
                  const ci = col[i3 + a], cj = col[j3 + a], mid = 0.5 * (ci + cj);
                  col[i3 + a] = ci + (mid - ci) * cd;
                  col[j3 + a] = cj + (mid - cj) * cd;
                }
              }
            }
            if (++o >= nOff) break;
            const c2 = c + offs[o];
            j = start[c2]; end = start[c2 + 1];
          }
          pos[i3] = px; pos[i3 + 1] = py; pos[i3 + 2] = pz;
        }
      }
    }

    // Push particles out of the moving spheres and keep them inside the tank.
    _collide() {
      const n = this.numParticles, pos = this.pos, vel = this.vel;
      const lo = this._lo, hi = this._hi, r = this.particleRadius;
      const lx = lo[0], ly = lo[1], lz = lo[2], hx = hi[0], hy = hi[1], hz = hi[2];
      const obs = this._obs, m = this._numObs;
      for (let i3 = 0, e = 3 * n; i3 < e; i3 += 3) {
        let x = pos[i3], y = pos[i3 + 1], z = pos[i3 + 2];
        for (let q = 0; q < m; q++) {
          const o = q * OBS, R = obs[o + 3] + r;
          const dx = x - obs[o], dy = y - obs[o + 1], dz = z - obs[o + 2];
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 >= R * R) continue;
          const d = Math.sqrt(d2);
          let ux = 0, uy = 1, uz = 0;
          if (d > 1e-9) { ux = dx / d; uy = dy / d; uz = dz / d; }
          x = obs[o] + ux * R; y = obs[o + 1] + uy * R; z = obs[o + 2] + uz * R;
          if (obs[o + 7] === KIND_STIRRER) {         // the probe drags water along with it
            vel[i3] = obs[o + 4]; vel[i3 + 1] = obs[o + 5]; vel[i3 + 2] = obs[o + 6];
          } else {                                    // water slides around a ball
            const vn = (vel[i3] - obs[o + 4]) * ux + (vel[i3 + 1] - obs[o + 5]) * uy + (vel[i3 + 2] - obs[o + 6]) * uz;
            if (vn < 0) { vel[i3] -= vn * ux; vel[i3 + 1] -= vn * uy; vel[i3 + 2] -= vn * uz; }
          }
        }
        if (x < lx) { x = lx; if (vel[i3] < 0) vel[i3] = 0; } else if (x > hx) { x = hx; if (vel[i3] > 0) vel[i3] = 0; }
        if (y < ly) { y = ly; if (vel[i3 + 1] < 0) vel[i3 + 1] = 0; } else if (y > hy) { y = hy; if (vel[i3 + 1] > 0) vel[i3 + 1] = 0; }
        if (z < lz) { z = lz; if (vel[i3 + 2] < 0) vel[i3 + 2] = 0; } else if (z > hz) { z = hz; if (vel[i3 + 2] > 0) vel[i3 + 2] = 0; }
        pos[i3] = x; pos[i3 + 1] = y; pos[i3 + 2] = z;
      }
    }

    // P2G: trilinear splat of particle velocities onto the staggered faces (u: x-faces, offset
    // (0, h/2, h/2); v: (h/2, 0, h/2); w: (h/2, h/2, 0)) and of particle counts onto cell centres.
    _toGrid() {
      const nx = this.nx, ny = this.ny, nz = this.nz, nxy = nx * ny, nC = this._nCells;
      const h = this.h, inv = 1 / h;
      const u = this._u, v = this._v, w = this._w, du = this._du, dv = this._dv, dw = this._dw, dens = this._dens;
      const s = this._s, type = this._type;
      u.fill(0); v.fill(0); w.fill(0); du.fill(0); dv.fill(0); dw.fill(0); dens.fill(0);
      for (let c = 0; c < nC; c++) type[c] = s[c] === 0 ? SOLID : AIR;
      const pos = this.pos, vel = this.vel, n = this.numParticles;
      const xm = nx - 2, ym = ny - 2, zm = nz - 2;
      for (let p3 = 0, e = 3 * n; p3 < e; p3 += 3) {
        const fx = (pos[p3] + h) * inv, fy = (pos[p3 + 1] + h) * inv, fz = (pos[p3 + 2] + h) * inv;
        let x0 = fx | 0, y0 = fy | 0, z0 = fz | 0;
        if (x0 > xm) x0 = xm; if (y0 > ym) y0 = ym; if (z0 > zm) z0 = zm;
        const hx = fx - 0.5, hy = fy - 0.5, hz = fz - 0.5;
        let xh = hx | 0, yh = hy | 0, zh = hz | 0;
        if (xh > xm) xh = xm; if (yh > ym) yh = ym; if (zh > zm) zh = zm;
        const tx = fx - x0, ty = fy - y0, tz = fz - z0, thx = hx - xh, thy = hy - yh, thz = hz - zh;
        const cell = x0 + nx * (y0 + ny * z0);
        if (type[cell] === AIR) type[cell] = FLUID;
        S[0] = tx; S[1] = thy; S[2] = thz; S[3] = vel[p3];
        splat(u, du, x0 + nx * (yh + ny * zh), nx, nxy);
        S[0] = thx; S[1] = ty; S[3] = vel[p3 + 1];
        splat(v, dv, xh + nx * (y0 + ny * zh), nx, nxy);
        S[1] = thy; S[2] = tz; S[3] = vel[p3 + 2];
        splat(w, dw, xh + nx * (yh + ny * z0), nx, nxy);
        S[2] = thz;
        splatW(dens, xh + nx * (yh + ny * zh), nx, nxy);
      }
      for (let c = 0; c < nC; c++) {
        const a = du[c]; if (a > 0) u[c] /= a;
        const b = dv[c]; if (b > 0) v[c] /= b;
        const d = dw[c]; if (d > 0) w[c] /= d;
      }
      this._applySolidVelocities();
      this._pu.set(u); this._pv.set(v); this._pw.set(w);
      if (this._restDensity === 0 && n > 0) this._computeRestDensity();
    }

    // Faces of obstacle cells take the sphere velocity; faces on the tank walls are still.
    _applySolidVelocities() {
      const nx = this.nx, ny = this.ny, nz = this.nz, nxy = nx * ny, h = this.h;
      const u = this._u, v = this._v, w = this._w, s = this._s, box = this._obsBox, obs = this._obs;
      for (let b = 0, e = this._numObsBox * BOX; b < e; b += BOX) {
        const o = box[b + 6] * OBS;
        const cx = obs[o] + h, cy = obs[o + 1] + h, cz = obs[o + 2] + h, R2 = obs[o + 3] * obs[o + 3];
        const ovx = obs[o + 4], ovy = obs[o + 5], ovz = obs[o + 6];
        for (let k = box[b + 4]; k <= box[b + 5]; k++) {
          const dz = (k + 0.5) * h - cz;
          for (let j = box[b + 2]; j <= box[b + 3]; j++) {
            const dy = (j + 0.5) * h - cy, row = nx * (j + ny * k);
            for (let i = box[b]; i <= box[b + 1]; i++) {
              const c = row + i;
              if (s[c] !== 0) continue;
              const dx = (i + 0.5) * h - cx;
              if (dx * dx + dy * dy + dz * dz >= R2) continue;
              u[c] = ovx; u[c + 1] = ovx; v[c] = ovy; v[c + nx] = ovy; w[c] = ovz; w[c + nxy] = ovz;
            }
          }
        }
      }
      for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) {
        const row = nx * (j + ny * k);
        u[row + 1] = 0; u[row + nx - 1] = 0;
      }
      for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) {
        v[i + nx * (1 + ny * k)] = 0; v[i + nx * (ny - 1 + ny * k)] = 0;
      }
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        w[i + nx * (j + ny)] = 0; w[i + nx * (j + ny * (nz - 1))] = 0;
      }
    }

    // Rest density = mean particle density of fully interior fluid cells on the first step after a reset.
    _computeRestDensity() {
      const nx = this.nx, ny = this.ny, nz = this.nz, nxy = nx * ny, type = this._type, dens = this._dens;
      let sum = 0, cnt = 0;
      for (let k = 1; k < nz - 1; k++) for (let j = 1; j < ny - 1; j++) {
        let c = 1 + nx * (j + ny * k);
        for (let i = 1; i < nx - 1; i++, c++) {
          if (type[c] !== FLUID) continue;
          if (type[c - 1] === FLUID && type[c + 1] === FLUID && type[c - nx] === FLUID &&
            type[c + nx] === FLUID && type[c - nxy] === FLUID && type[c + nxy] === FLUID) { sum += dens[c]; cnt++; }
        }
      }
      const lat = this._latticeDensity;
      // Only fully interior cells measure the packing; surface/wall cells and a first trickle of
      // poured water are sparse and would lock in a rest density far too low.
      let rest = cnt >= 8 ? sum / cnt : lat;
      this._restDensity = clamp(rest, 0.6 * lat, 1.15 * lat);
    }

    // Gauss-Seidel / SOR pressure projection over the compact fluid-cell list. Compressed cells
    // (more particles than the rest density) get a positive target divergence that pushes them apart.
    _solve() {
      const nx = this.nx, ny = this.ny, nz = this.nz, nxy = nx * ny;
      const u = this._u, v = this._v, w = this._w, s = this._s, type = this._type, dens = this._dens;
      const list = this._fluidCells, invS = this._cellInvS, comp = this._cellComp;
      const omega = clamp(num(this.overRelaxation, 1.9), 1, 1.98);
      const rest = this._restDensity;
      const drift = !!this.compensateDrift && rest > 0;
      const kd = Math.max(0, num(this.driftStiffness, 1));
      const dz = clamp(num(this.driftThreshold, 0.1), 0, 1);
      const restHi = rest * (1 + dz), restLo = rest * (1 - dz);
      const pull = Math.max(0, num(this.driftPull, 0)) * kd;
      let nf = 0;
      for (let k = 1; k < nz - 1; k++) for (let j = 1; j < ny - 1; j++) {
        let c = 1 + nx * (j + ny * k);
        for (let i = 1; i < nx - 1; i++, c++) {
          if (type[c] !== FLUID) continue;
          const ss = s[c - 1] + s[c + 1] + s[c - nx] + s[c + nx] + s[c - nxy] + s[c + nxy];
          if (ss === 0) continue;
          list[nf] = c;
          invS[nf] = omega / ss;
          let t = 0;
          if (drift) {
            const d = dens[c];
            if (d > restHi) t = kd * (d - restHi);
            else if (pull > 0 && d < restLo && type[c - 1] !== AIR && type[c + 1] !== AIR && type[c - nx] !== AIR &&
              type[c + nx] !== AIR && type[c - nxy] !== AIR && type[c + nxy] !== AIR) {
              t = pull * (d - restLo);   // under-dense interior cell (an air pocket): draw water in
            }
          }
          comp[nf] = t;
          nf++;
        }
      }
      this._numFluid = nf;
      const iters = clamp(Math.floor(num(this.numPressureIters, 40)), 0, 400);
      for (let it = 0; it < iters; it++) {
        for (let m = 0; m < nf; m++) {
          const c = list[m];
          const div = u[c + 1] - u[c] + v[c + nx] - v[c] + w[c + nxy] - w[c] - comp[m];
          const p = -div * invS[m];
          u[c] -= s[c - 1] * p; u[c + 1] += s[c + 1] * p;
          v[c] -= s[c - nx] * p; v[c + nx] += s[c + nx] * p;
          w[c] -= s[c - nxy] * p; w[c + nxy] += s[c + nxy] * p;
        }
      }
    }

    // G2P: PIC/FLIP blend using only faces next to fluid or solid cells.
    _toParticles() {
      const nx = this.nx, ny = this.ny, nz = this.nz, nxy = nx * ny, nC = this._nCells;
      const h = this.h, inv = 1 / h;
      const u = this._u, v = this._v, w = this._w, pu = this._pu, pv = this._pv, pw = this._pw;
      const vu = this._du, vv = this._dv, vw = this._dw, type = this._type;
      for (let c = 0; c < nC; c++) {
        const own = type[c] !== AIR;
        vu[c] = own || (c >= 1 && type[c - 1] !== AIR) ? 1 : 0;
        vv[c] = own || (c >= nx && type[c - nx] !== AIR) ? 1 : 0;
        vw[c] = own || (c >= nxy && type[c - nxy] !== AIR) ? 1 : 0;
      }
      const flip = clamp(num(this.flipRatio, 0.9), 0, 1), pic = 1 - flip;
      const pos = this.pos, vel = this.vel, n = this.numParticles;
      const xm = nx - 2, ym = ny - 2, zm = nz - 2;
      let max2 = 0;
      for (let p3 = 0, e = 3 * n; p3 < e; p3 += 3) {
        const fx = (pos[p3] + h) * inv, fy = (pos[p3 + 1] + h) * inv, fz = (pos[p3 + 2] + h) * inv;
        let x0 = fx | 0, y0 = fy | 0, z0 = fz | 0;
        if (x0 > xm) x0 = xm; if (y0 > ym) y0 = ym; if (z0 > zm) z0 = zm;
        const hx = fx - 0.5, hy = fy - 0.5, hz = fz - 0.5;
        let xh = hx | 0, yh = hy | 0, zh = hz | 0;
        if (xh > xm) xh = xm; if (yh > ym) yh = ym; if (zh > zm) zh = zm;
        const tx = fx - x0, ty = fy - y0, tz = fz - z0, thx = hx - xh, thy = hy - yh, thz = hz - zh;
        let vx = vel[p3], vy = vel[p3 + 1], vz = vel[p3 + 2];
        S[0] = tx; S[1] = thy; S[2] = thz;
        gather(u, pu, vu, x0 + nx * (yh + ny * zh), nx, nxy);
        if (G[0] > 0) { const iw = 1 / G[0]; vx = pic * G[1] * iw + flip * (vx + G[2] * iw); }
        S[0] = thx; S[1] = ty;
        gather(v, pv, vv, xh + nx * (y0 + ny * zh), nx, nxy);
        if (G[0] > 0) { const iw = 1 / G[0]; vy = pic * G[1] * iw + flip * (vy + G[2] * iw); }
        S[1] = thy; S[2] = tz;
        gather(w, pw, vw, xh + nx * (yh + ny * z0), nx, nxy);
        if (G[0] > 0) { const iw = 1 / G[0]; vz = pic * G[1] * iw + flip * (vz + G[2] * iw); }
        vel[p3] = vx; vel[p3 + 1] = vy; vel[p3 + 2] = vz;
        const v2 = vx * vx + vy * vy + vz * vz;
        if (v2 > max2) max2 = v2;
      }
      this._maxSpeed = max2 < 1e6 ? Math.sqrt(max2) : 1e3;
    }

    // ------------------------------------------------------------------ height field & sampling

    // Water surface per column from the cell-centre particle density. With trilinear splatting a
    // flat surface at offset t*h above a cell centre gives density rest*F(t), F(t) = 1/2 + t - t|t|/2,
    // so the surface height is recovered by inverting F on the topmost supported dense cell.
    _updateHeightField() {
      const hf = this.heightField, n = this.hfNx, m = this.hfNz;
      if (this.numParticles === 0) { hf.fill(0); return; }
      const nx = this.nx, ny = this.ny, h = this.h, dens = this._dens, s = this._s;
      const rest = this._restDensity > 0 ? this._restDensity : this._latticeDensity;
      const half = 0.5 * rest, tmp = this._hfTmp, t2 = this._hfTmp2;
      for (let k = 0; k < m; k++) for (let i = 0; i < n; i++) {
        let height = 0;
        const base = (i + 1) + nx * ny * (k + 1);
        for (let j = ny - 2; j >= 1; j--) {
          const c = base + nx * j, f = dens[c];
          if (f < half) continue;
          if (j > 1) { const b = c - nx; if (dens[b] < half && s[b] !== 0) continue; } // airborne blob: look lower
          const fr = Math.min(f / rest, 1);
          let y = (j - 0.5) * h + h * (1 - Math.sqrt(2 * (1 - fr)));
          if (j < ny - 2) {
            const fu = Math.min(dens[c + nx] / rest, 0.5);
            y = 0.5 * (y + (j + 0.5) * h + h * (Math.sqrt(2 * fu) - 1));
          }
          height = y;
          break;
        }
        tmp[i + n * k] = height;
      }
      for (let k = 0; k < m; k++) for (let i = 0; i < n; i++) {
        const a = tmp[(i > 0 ? i - 1 : 0) + n * k], b = tmp[i + n * k], c = tmp[(i < n - 1 ? i + 1 : n - 1) + n * k];
        t2[i + n * k] = 0.25 * (a + 2 * b + c);
      }
      const top = this.size[1];
      for (let k = 0; k < m; k++) for (let i = 0; i < n; i++) {
        const a = t2[i + n * (k > 0 ? k - 1 : 0)], b = t2[i + n * k], c = t2[i + n * (k < m - 1 ? k + 1 : m - 1)];
        hf[i + n * k] = clamp(0.25 * (a + 2 * b + c), 0, top);
      }
    }

    _heightAt(x, z) {
      const n = this.hfNx, m = this.hfNz, h = this.h, hf = this.heightField;
      const fx = clamp(x / h - 0.5, 0, n - 1), fz = clamp(z / h - 0.5, 0, m - 1);
      const i0 = Math.floor(fx), k0 = Math.floor(fz);
      const i1 = Math.min(i0 + 1, n - 1), k1 = Math.min(k0 + 1, m - 1);
      const tx = fx - i0, tz = fz - k0;
      const a = hf[i0 + n * k0] + (hf[i1 + n * k0] - hf[i0 + n * k0]) * tx;
      const b = hf[i0 + n * k1] + (hf[i1 + n * k1] - hf[i0 + n * k1]) * tx;
      return a + (b - a) * tz;
    }

    // Mean water level on a ring of 8 points around (x, z). Ring points outside the tank are
    // skipped rather than clamped: clamped onto the wall they would land under a ball resting
    // against it and read its own dent in the height field (balls in corners would float too deep).
    _levelAround(x, z, R) {
      const L = this.size;
      let s = 0, n = 0;
      for (let a = 0; a < 8; a++) {
        const px = x + R * RING[2 * a], pz = z + R * RING[2 * a + 1];
        if (px < 0 || px > L[0] || pz < 0 || pz > L[2]) continue;
        s += this._heightAt(px, pz);
        n++;
      }
      if (n > 0) return s / n;
      for (let a = 0; a < 8; a++) {
        s += this._heightAt(clamp(x + R * RING[2 * a], 0, L[0]), clamp(z + R * RING[2 * a + 1], 0, L[2]));
      }
      return s * 0.125;
    }

    // Mean grid velocity at the 6 axis probes just outside a ball that land in fluid cells.
    _waterVelAround(b, out) {
      const R = b.r + 0.6 * this.h, p = this._probe;
      let cnt = 0, sx = 0, sy = 0, sz = 0;
      for (let a = 0; a < 6; a++) {
        if (this._sampleVel(b.x + PROBE_DIRS[3 * a] * R, b.y + PROBE_DIRS[3 * a + 1] * R, b.z + PROBE_DIRS[3 * a + 2] * R, p)) {
          sx += p[0]; sy += p[1]; sz += p[2]; cnt++;
        }
      }
      if (!cnt) return false;
      out[0] = sx / cnt; out[1] = sy / cnt; out[2] = sz / cnt;
      return true;
    }

    // Trilinear grid velocity at a sim-space point; false if that point is not in a fluid cell.
    _sampleVel(x, y, z, out) {
      const L = this.size, h = this.h, inv = 1 / h, nx = this.nx, ny = this.ny, nz = this.nz, nxy = nx * ny;
      const fx = (clamp(x, 0, L[0]) + h) * inv, fy = (clamp(y, 0, L[1]) + h) * inv, fz = (clamp(z, 0, L[2]) + h) * inv;
      const x0 = Math.min(fx | 0, nx - 2), y0 = Math.min(fy | 0, ny - 2), z0 = Math.min(fz | 0, nz - 2);
      if (this._type[x0 + nx * (y0 + ny * z0)] !== FLUID) return false;
      const xh = Math.min((fx - 0.5) | 0, nx - 2), yh = Math.min((fy - 0.5) | 0, ny - 2), zh = Math.min((fz - 0.5) | 0, nz - 2);
      const tx = clamp(fx - x0, 0, 1), ty = clamp(fy - y0, 0, 1), tz = clamp(fz - z0, 0, 1);
      const thx = clamp(fx - 0.5 - xh, 0, 1), thy = clamp(fy - 0.5 - yh, 0, 1), thz = clamp(fz - 0.5 - zh, 0, 1);
      out[0] = interp(this._u, x0 + nx * (yh + ny * zh), nx, nxy, tx, thy, thz);
      out[1] = interp(this._v, xh + nx * (y0 + ny * zh), nx, nxy, thx, ty, thz);
      out[2] = interp(this._w, xh + nx * (yh + ny * z0), nx, nxy, thx, thy, tz);
      return true;
    }
  }

  FlipFluid3D.DEFAULT_TINT = DEFAULT_TINT;

  if (typeof module !== 'undefined' && module.exports) module.exports = { FlipFluid3D };
  else root.FlipFluid3D = FlipFluid3D;
})(typeof self !== 'undefined' ? self : this);
