# Architecture — module contract

The page is three plain classic scripts plus a tiny math helper. There are no ES modules and no
build step: `index.html` loads them in this order, and `tools/build.js` inlines them into one file.

| file | global | role |
|---|---|---|
| `src/math.js` | `M4`, `V3` | column-major mat4 / vec3 helpers (WebGL conventions) |
| `src/sim.js` | `FlipFluid3D` | 3D FLIP/PIC particle fluid on the CPU, floating balls, stirrer |
| `src/render.js` | `WaterRenderer` | WebGL2 scene + screen-space fluid rendering |
| `src/app.js` | — | camera, tools, UI, adaptive resolution, main loop |

Every module uses this wrapper, so node can `require()` it and it also runs in a Worker:

```js
(function (root) {
  'use strict';
  class FlipFluid3D { /* ... */ }
  if (typeof module !== 'undefined' && module.exports) module.exports = { FlipFluid3D };
  else root.FlipFluid3D = FlipFluid3D;
})(typeof self !== 'undefined' ? self : this);
```

## Coordinate frames

* **Sim space (tank-local)**: meters, +Y up. The tank interior is `[0, Lx] × [0, Ly] × [0, Lz]`
  (`sim.size`). Particle, ball and stirrer positions and the height field are in this space.
  Gravity is `sim.gravity`; the app rotates it when the tank tilts.
* **World space**: meters, +Y up, ground at `y = 0`. The tank hangs on a ball joint on top of a
  pedestal: `model = T(pivotWorld) · R(tilt) · T(-Lx/2, 0, -Lz/2)`, so the bottom-centre of the
  tank maps to `pivotWorld` (`[0, 0.62, 0]`).
* **Camera**: `view` / `proj` are column-major `Float32Array(16)`, right-handed, looking down −Z,
  clip z in [−1, 1]. The app adds a horizontal lens shift (`proj[8]`) so the tank stays centred
  beside the settings rail.

## `FlipFluid3D` (src/sim.js)

```js
const sim = new FlipFluid3D({ size: [1.62, 0.9, 0.72], h: 0.045, maxParticles: 60000 });
```

Grid: `nx = round(Lx/h) + 2` etc. (one solid border cell per side); `sim.size` is the interior
rounded to whole cells. Particle radius `r = 0.3·h`, initial spacing `2r` (≈4.6 particles per cell).
Quality presets in the app: `h` = 0.055 / 0.045 / 0.038.

One substep (standard FLIP order, so water at rest stays exactly at rest):
balls → mark moving spheres solid → counting-sort particles by cell (physically reordered) →
push overlapping particles apart (and diffuse dye) → collide with spheres and walls → P2G →
gravity on grid faces → Gauss–Seidel/SOR pressure projection with drift compensation → G2P
(PIC/FLIP blend) → advect.

Public fields: `h, nx, ny, nz, size, particleRadius, maxParticles, numParticles`,
`pos / vel / col` (`Float32Array(3·max)`), `heightField` (`(nx-2)·(nz-2)` water surface heights),
`balls`, `stirrer`, `stats {stepMs, substeps, maxSpeed, restDensity}`.

`col` is a per-particle tint: the colour light takes on through 0.2 m of that water
(`FlipFluid3D.DEFAULT_TINT = [0.70, 0.90, 0.97]`).

Tunables: `gravity, flipRatio, numPressureIters, numParticleIters, overRelaxation,
compensateDrift, driftStiffness, driftThreshold, driftPull, maxSubsteps, colorDiffusion`, ball
drag and restitution.

Methods: `reset()`, `addBlock(min, max, opts)`, `addSphere(c, r, opts)`,
`emit(center, radius, vel, count, color)`, `removeSphere(c, r)`,
`setStirrer(active, x, y, z, r, vx, vy, vz)`, `addBall({x, y, z, r, density, color})`,
`removeBall(b)`, `clearBalls()`, `step(dt)`.

Balls are moving solid obstacles for the water and feel it back: buoyancy from the submerged
sphere cap (water level sampled on a ring outside the ball), added mass, implicit drag toward the
local water velocity, wall / ball / stirrer contacts, rolling spin (`q` quaternion). While
`ball.held` is true the app drives it kinematically.

## `WaterRenderer` (src/render.js)

```js
const r = new WaterRenderer(canvas, { theme: 'light' });   // throws if WebGL2 is missing
r.setTank({ size, pivotWorld });
r.setTheme('light' | 'dark');
r.setQuality({ fluidScale, smoothing, foam, caustics });
r.resize(pixelWidth, pixelHeight);
r.render(frame);   // { time, view, proj, eye, near, far, model, particles, spheres, heightField, mode }
```

Frame passes in water mode:

1. scene → sRGB colour + depth texture (sky, ground, pedestal, tank frame, tiled floor with
   caustics, balls, stirrer, far glass panes);
2. particle impostors → nearest eye depth in a float target, occluded by the scene depth;
3. separable bilateral smoothing of that depth;
4. additive thickness pass (MRT): Σ absorbance·thickness, Σ thickness, foam weight;
5. composite to the canvas: normals from depth, refraction, Beer–Lambert transmittance,
   Fresnel reflection, sun glints, foam;
6. overlay: near glass panes and UI markers.

`mode: 'particles' | 'speed'` draws lit sphere impostors instead. Without float render targets
the water mode falls back to particles; with half-float targets only, depth is stored as an
fp16 hi/lo pair so normals keep full precision.

## Main loop (src/app.js)

```js
function frame(now) {
  // input → stirrer / pour / drain / ball drag; tilt → sim.gravity
  sim.step(Math.min(dt, 1 / 30));          // fixed ~60 Hz sim rate
  renderer.render({ ...camera, model, particles: { count, pos, vel, col, radius }, spheres, heightField, mode, time });
}
```

Resolution adapts to frame time, but a downscale that does not speed frames up (a 30 fps cap,
for example) is undone. On a device where the physics alone is too slow the app drops one
particle-quality step once.
