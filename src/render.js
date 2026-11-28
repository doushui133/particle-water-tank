/* render.js — WaterRenderer: WebGL2 renderer for 粒子水槽.
 *
 * Frame (water mode):
 *  1. scene pass  → sRGB colour + depth texture: sky, ground, pedestal, tank frame/floor
 *     (tiles + caustics), balls, stirrer, and the far glass panes;
 *  2. particle impostors → nearest eye depth (float target), occluded by the scene depth;
 *  3. separable bilateral smoothing of that depth (N iterations);
 *  4. additive thickness pass at reduced resolution (MRT): Σ absorbance·t, Σ t, and foam weight
 *     from fast particles near the front surface;
 *  5. composite → canvas: normals from smoothed depth, refraction of the scene, Beer–Lambert
 *     transmittance, Fresnel reflection of the environment, sun glints, foam;
 *  6. overlay: near glass panes and UI markers.
 * 'particles' / 'speed' modes draw lit sphere impostors straight into the scene pass instead.
 */
(function (root) {
  'use strict';

  // ------------------------------------------------------------------ small mat4 helpers
  const mat = {
    create() { const m = new Float32Array(16); m[0] = m[5] = m[10] = m[15] = 1; return m; },
    mul(o, a, b) {
      const a00 = a[0], a01 = a[1], a02 = a[2], a03 = a[3], a10 = a[4], a11 = a[5], a12 = a[6], a13 = a[7];
      const a20 = a[8], a21 = a[9], a22 = a[10], a23 = a[11], a30 = a[12], a31 = a[13], a32 = a[14], a33 = a[15];
      for (let i = 0; i < 4; i++) {
        const b0 = b[i * 4], b1 = b[i * 4 + 1], b2 = b[i * 4 + 2], b3 = b[i * 4 + 3];
        o[i * 4] = b0 * a00 + b1 * a10 + b2 * a20 + b3 * a30;
        o[i * 4 + 1] = b0 * a01 + b1 * a11 + b2 * a21 + b3 * a31;
        o[i * 4 + 2] = b0 * a02 + b1 * a12 + b2 * a22 + b3 * a32;
        o[i * 4 + 3] = b0 * a03 + b1 * a13 + b2 * a23 + b3 * a33;
      }
      return o;
    },
    inv(o, a) {
      const a00 = a[0], a01 = a[1], a02 = a[2], a03 = a[3], a10 = a[4], a11 = a[5], a12 = a[6], a13 = a[7];
      const a20 = a[8], a21 = a[9], a22 = a[10], a23 = a[11], a30 = a[12], a31 = a[13], a32 = a[14], a33 = a[15];
      const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10;
      const b03 = a01 * a12 - a02 * a11, b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12;
      const b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30, b08 = a20 * a33 - a23 * a30;
      const b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
      let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
      if (!det) return null;
      det = 1 / det;
      o[0] = (a11 * b11 - a12 * b10 + a13 * b09) * det; o[1] = (a02 * b10 - a01 * b11 - a03 * b09) * det;
      o[2] = (a31 * b05 - a32 * b04 + a33 * b03) * det; o[3] = (a22 * b04 - a21 * b05 - a23 * b03) * det;
      o[4] = (a12 * b08 - a10 * b11 - a13 * b07) * det; o[5] = (a00 * b11 - a02 * b08 + a03 * b07) * det;
      o[6] = (a32 * b02 - a30 * b05 - a33 * b01) * det; o[7] = (a20 * b05 - a22 * b02 + a23 * b01) * det;
      o[8] = (a10 * b10 - a11 * b08 + a13 * b06) * det; o[9] = (a01 * b08 - a00 * b10 - a03 * b06) * det;
      o[10] = (a30 * b04 - a31 * b02 + a33 * b00) * det; o[11] = (a21 * b02 - a20 * b04 - a23 * b00) * det;
      o[12] = (a11 * b07 - a10 * b09 - a12 * b06) * det; o[13] = (a00 * b09 - a01 * b07 + a02 * b06) * det;
      o[14] = (a31 * b01 - a30 * b03 - a32 * b00) * det; o[15] = (a20 * b03 - a21 * b01 + a22 * b00) * det;
      return o;
    },
    point(m, x, y, z, out) {
      out[0] = m[0] * x + m[4] * y + m[8] * z + m[12];
      out[1] = m[1] * x + m[5] * y + m[9] * z + m[13];
      out[2] = m[2] * x + m[6] * y + m[10] * z + m[14];
      return out;
    },
  };
  const norm = (v) => { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / l, v[1] / l, v[2] / l]; };
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  // sRGB hex → linear rgb
  const lin = (hex) => {
    const n = parseInt(hex.slice(1), 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255].map((c) => Math.pow(c / 255, 2.2));
  };
  const scale = (v, s) => [v[0] * s, v[1] * s, v[2] * s];

  // ------------------------------------------------------------------ themes
  function makeTheme(t) {
    t.sunDir = norm(t.sunDir);
    t.boxDir = norm(t.boxDir);
    const ref = Math.abs(t.boxDir[1]) > 0.95 ? [0, 0, 1] : [0, 1, 0];
    t.boxT1 = norm(cross(ref, t.boxDir));
    t.boxT2 = cross(t.boxDir, t.boxT1);
    return t;
  }
  const THEMES = {
    light: makeTheme({
      zenith: lin('#8FC1E3'), horizon: lin('#EAF2F6'), ground: lin('#D5DCDF'), grid: lin('#BCC7CC'),
      sunDir: [-0.42, 0.82, 0.38], sunCol: [1.0, 0.97, 0.92],
      ambSky: [0.40, 0.46, 0.52], ambGround: [0.27, 0.28, 0.29],
      boxDir: [0.38, 0.78, 0.5], boxCol: [1.4, 1.4, 1.38],
      metal: lin('#B6C0C6'), baseCol: lin('#8C979E'), tile: lin('#EEF5F6'), grout: lin('#9FB7BF'),
      caustic: [1.15, 1.12, 1.0], glassTint: lin('#BFE3DA'), spot: 0, spotCol: [0, 0, 0],
      scatter: scale(lin('#1C78A6'), 0.35), hilite: lin('#E0532B'),
    }),
    dark: makeTheme({
      zenith: lin('#07141C'), horizon: lin('#163241'), ground: lin('#0E1D26'), grid: lin('#1A3644'),
      sunDir: [0.12, 0.95, 0.28], sunCol: scale(lin('#FFD7A3'), 1.15),
      ambSky: [0.035, 0.06, 0.085], ambGround: [0.015, 0.022, 0.03],
      boxDir: [-0.35, 0.8, 0.45], boxCol: [0.36, 0.48, 0.6],
      metal: lin('#4F5B63'), baseCol: lin('#3A444B'), tile: lin('#C7D6DA'), grout: lin('#5F7882'),
      caustic: [0.55, 1.0, 1.15], glassTint: lin('#7FC7C0'), spot: 1, spotCol: lin('#FFD7A3'),
      scatter: scale(lin('#1D6F96'), 0.5), hilite: lin('#FF7346'),
    }),
  };

  // ------------------------------------------------------------------ GLSL
  const HEAD = '#version 300 es\nprecision highp float;\nprecision highp int;\nprecision highp sampler2D;\n';

  const ENV = `
uniform vec3 uZenith;
uniform vec3 uHorizon;
uniform vec3 uGroundCol;
uniform vec3 uSunDir;
uniform vec3 uSunCol;
uniform vec3 uAmbSky;
uniform vec3 uAmbGround;
uniform vec3 uBoxDir;
uniform vec3 uBoxT1;
uniform vec3 uBoxT2;
uniform vec3 uBoxCol;
vec3 skyGradient(vec3 d) {
  if (d.y >= 0.0) return mix(uHorizon, uZenith, pow(clamp(d.y, 0.0, 1.0), 0.55));
  return mix(uHorizon, uGroundCol * 0.8, clamp(-d.y * 5.0, 0.0, 1.0));
}
vec3 envColor(vec3 d) {
  vec3 c = skyGradient(d);
  float s = max(dot(d, uSunDir), 0.0);
  c += uSunCol * (pow(s, 1500.0) * 6.0 + pow(s, 48.0) * 0.1);
  float b = dot(d, uBoxDir);
  if (b > 0.0) {
    vec2 q = vec2(dot(d, uBoxT1), dot(d, uBoxT2)) / b;
    c += uBoxCol * (1.0 - smoothstep(0.24, 0.32, abs(q.x))) * (1.0 - smoothstep(0.11, 0.17, abs(q.y)));
  }
  return c;
}
vec3 ambientLight(vec3 n) { return mix(uAmbGround, uAmbSky, clamp(n.y * 0.5 + 0.5, 0.0, 1.0)); }
`;

  // Fluid eye depth. With float32 targets it is stored as is (.g unused, reads as 0). On the
  // half-float fallback it is split into an fp16 value plus its fp16 remainder in an RG16F target,
  // so finite-difference normals do not band (fp16 alone is ~2 mm at 2 m).
  const DEPTH_PACK = `
vec2 packDepth(float d) {
#ifdef DEPTH_HILO
  float h = unpackHalf2x16(packHalf2x16(vec2(d, 0.0))).x;
  return vec2(h, d - h);
#else
  return vec2(d, 0.0);
#endif
}
float unpackDepth(vec4 t) { return t.r + t.g; }
`;

  const LINEARIZE = `
uniform vec2 uNearFar;
float linearize(float d) {
  float z = d * 2.0 - 1.0;
  return 2.0 * uNearFar.x * uNearFar.y / (uNearFar.y + uNearFar.x - z * (uNearFar.y - uNearFar.x));
}
`;

  const FS_TRI_VS = `
out vec2 vUv;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  vUv = p;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

  const SKY_FS = ENV + `
in vec2 vUv;
uniform mat4 uInvViewProj;
out vec4 o;
void main() {
  vec2 ndc = vUv * 2.0 - 1.0;
  vec4 a = uInvViewProj * vec4(ndc, -1.0, 1.0);
  vec4 b = uInvViewProj * vec4(ndc, 1.0, 1.0);
  vec3 d = normalize(b.xyz / b.w - a.xyz / a.w);
  vec3 c = skyGradient(d);
  c += uSunCol * pow(max(dot(d, uSunDir), 0.0), 24.0) * 0.06;
  o = vec4(c, 1.0);
}`;

  const MESH_VS = `
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
uniform mat4 uModel;
uniform mat4 uViewProj;
out vec3 vWorld;
out vec3 vLocal;
out vec3 vN;
void main() {
  vec4 w = uModel * vec4(aPos, 1.0);
  vWorld = w.xyz;
  vLocal = aPos;
  vN = mat3(uModel) * aNormal;
  gl_Position = uViewProj * w;
}`;

  const GROUND_FS = ENV + `
in vec3 vWorld;
in vec3 vLocal;
in vec3 vN;
uniform vec3 uEye;
uniform vec3 uGridCol;
uniform vec4 uShadow;
uniform float uShadowSoft;
uniform float uSpot;
uniform vec3 uSpotCol;
uniform vec2 uPivot;
out vec4 o;
void main() {
  vec3 p = vWorld;
  float dist = length(p.xz - uEye.xz);
  vec2 g = p.xz / 0.5;
  vec2 fw = max(fwidth(g), vec2(1e-4));
  vec2 gd = abs(fract(g - 0.5) - 0.5) / fw;
  float line = (1.0 - clamp(min(gd.x, gd.y), 0.0, 1.0)) * (1.0 - smoothstep(3.0, 11.0, dist));
  vec3 base = mix(uGroundCol, uGridCol, line * 0.6);
  vec3 col = base * (ambientLight(vec3(0.0, 1.0, 0.0)) + uSunCol * max(uSunDir.y, 0.0));
  if (uSpot > 0.5) {
    float r = length(p.xz - uPivot - vec2(0.0, 0.1));
    col += base * uSpotCol * (1.0 - smoothstep(0.1, 2.4, r)) * 1.5;
  }
  vec2 q = abs(p.xz - uShadow.xy) - uShadow.zw;
  float sd = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0);
  float sh = 1.0 - 0.4 * (1.0 - smoothstep(-0.15, uShadowSoft, sd));
  sh *= 1.0 - 0.45 * (1.0 - smoothstep(0.22, 0.6, length(p.xz - uPivot)));
  col *= sh;
  float f = 1.0 - exp(-max(dist - 2.5, 0.0) * 0.09);
  o = vec4(mix(col, uHorizon, f), 1.0);
}`;

  const LIT_FS = ENV + `
in vec3 vWorld;
in vec3 vLocal;
in vec3 vN;
uniform vec3 uEye;
uniform vec3 uBase;
uniform float uShine;
uniform float uSpecK;
uniform float uMetal;
out vec4 o;
void main() {
  vec3 n = normalize(vN);
  vec3 v = normalize(uEye - vWorld);
  float nv = max(dot(n, v), 0.0);
  float nl = max(dot(n, uSunDir), 0.0);
  float f0 = mix(0.04, 0.55, uMetal);
  float fres = f0 + (1.0 - f0) * pow(1.0 - nv, 5.0);
  vec3 col = uBase * (ambientLight(n) + uSunCol * nl) * (1.0 - 0.55 * uMetal);
  col += envColor(reflect(-v, n)) * fres * mix(vec3(1.0), uBase, uMetal) * 0.65;
  col += uSunCol * pow(max(dot(n, normalize(uSunDir + v)), 0.0), uShine) * uSpecK;
  o = vec4(col, 1.0);
}`;

  const FLOOR_FS = ENV + `
in vec3 vWorld;
in vec3 vLocal;
in vec3 vN;
uniform sampler2D uHeight;
uniform vec3 uSize;
uniform float uTime;
uniform float uCaustics;
uniform float uHasHeight;
uniform vec3 uTile;
uniform vec3 uGrout;
uniform vec3 uCausticCol;
out vec4 o;
float hash1(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
vec2 hash2(vec2 p) { return fract(sin(vec2(dot(p, vec2(127.1, 311.7)), dot(p, vec2(269.5, 183.3)))) * 43758.5453); }
// Distance between the two nearest moving feature points: ~0 along Voronoi cell borders.
float cellEdge(vec2 x, float t) {
  vec2 n = floor(x), f = fract(x);
  float d1 = 8.0, d2 = 8.0;
  for (int j = -1; j <= 1; j++) {
    for (int i = -1; i <= 1; i++) {
      vec2 g = vec2(float(i), float(j));
      vec2 h = hash2(n + g);
      vec2 r = g + 0.5 + 0.42 * sin(t + 6.2831 * h) - f;
      float d = dot(r, r);
      if (d < d1) { d2 = d1; d1 = d; } else if (d < d2) { d2 = d; }
    }
  }
  return sqrt(d2) - sqrt(d1);
}
float caustics(vec2 p, float t) {
  float a = 1.0 - smoothstep(0.0, 0.22, cellEdge(p * 8.0, t * 0.8));
  float b = 1.0 - smoothstep(0.0, 0.18, cellEdge(p * 11.5 + vec2(3.1, 1.7), t * 1.05 + 1.3));
  return a * a * 0.7 + b * b * 0.45;
}
void main() {
  vec2 p = vLocal.xz;
  vec2 t = p / 0.06;
  vec2 fw = max(fwidth(t), vec2(1e-4));
  vec2 e = abs(fract(t) - 0.5);
  vec2 gm = smoothstep(vec2(0.44) - fw, vec2(0.44) + fw, e);
  float grout = max(gm.x, gm.y);
  vec3 base = mix(uTile * (0.93 + 0.09 * hash1(floor(t))), uGrout, grout);
  float depth = uHasHeight > 0.5 ? texture(uHeight, clamp(p / uSize.xz, 0.0, 1.0)).r : 0.0;
  float wet = smoothstep(0.004, 0.03, depth);
  vec3 n = normalize(vN);
  float nl = max(dot(n, uSunDir), 0.0);
  vec3 col = base * (ambientLight(n) + uSunCol * nl * (1.0 - 0.3 * wet));
  if (uCaustics > 0.5 && wet > 0.0) {
    float k = wet * (0.35 + 0.65 * smoothstep(0.03, 0.3, depth));
    col += base * uCausticCol * caustics(p, uTime) * k * (0.3 + nl);
  }
  o = vec4(col, 1.0);
}`;

  const GLASS_VS = `
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec4 aEdge;
uniform mat4 uModel;
uniform mat4 uViewProj;
out vec3 vWorld;
out vec3 vN;
out vec4 vEdge;
void main() {
  vec4 w = uModel * vec4(aPos, 1.0);
  vWorld = w.xyz;
  vN = mat3(uModel) * aNormal;
  vEdge = aEdge;
  gl_Position = uViewProj * w;
}`;

  const GLASS_FS = ENV + `
in vec3 vWorld;
in vec3 vN;
in vec4 vEdge;
uniform vec3 uEye;
uniform vec3 uTint;
uniform float uGamma;
out vec4 o;
void main() {
  vec3 n = normalize(vN);
  vec3 v = normalize(uEye - vWorld);
  float nv = dot(n, v);
  if (nv < 0.0) { n = -n; nv = -nv; }
  float fres = 0.04 + 0.96 * pow(1.0 - nv, 5.0);
  vec2 dm = min(vEdge.xy, vEdge.zw - vEdge.xy);
  float edge = 1.0 - smoothstep(0.0, 0.016, min(dm.x, dm.y));
  vec3 col = envColor(reflect(-v, n)) * fres + uTint * (0.04 + 0.4 * edge);
  float a = clamp(0.03 + fres * 0.85 + edge * 0.3, 0.0, 0.9);
  if (uGamma > 0.5) col = pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2));
  o = vec4(col, a);
}`;

  const SPHERE_VS = `
uniform mat4 uModelView;
uniform mat4 uProj;
uniform vec4 uSphere;
out vec3 vViewPos;
flat out vec3 vCenter;
flat out float vR;
void main() {
  vec2 c = vec2(float(gl_VertexID & 1), float((gl_VertexID >> 1) & 1)) * 2.0 - 1.0;
  vec3 cv = (uModelView * vec4(uSphere.xyz, 1.0)).xyz;
  float R = uSphere.w;
  float D = max(length(cv), R * 1.02);
  // half-size of the view-aligned quad: the silhouette half-angle, widened by the off-axis stretch
  float s = R / sqrt(1.0 - (R * R) / (D * D)) * 1.2 * D / max(-cv.z, 0.25 * D);
  vec3 p = cv + vec3(c * s, 0.0);
  vViewPos = p;
  vCenter = cv;
  vR = R;
  gl_Position = uProj * vec4(p, 1.0);
}`;

  const SPHERE_FS = ENV + `
in vec3 vViewPos;
flat in vec3 vCenter;
flat in float vR;
uniform mat4 uProj;
uniform mat4 uInvView;
uniform mat3 uWorldToObj;
uniform vec4 uQuat;
uniform vec3 uColor;
uniform int uKind;
uniform float uHighlight;
uniform float uAlpha;
uniform vec3 uHiCol;
out vec4 o;
vec3 qrotInv(vec4 q, vec3 v) {
  vec3 u = -q.xyz;
  float s = q.w;
  return 2.0 * dot(u, v) * u + (s * s - dot(u, u)) * v + 2.0 * s * cross(u, v);
}
void main() {
  vec3 d = normalize(vViewPos);
  float b = dot(d, vCenter);
  float c = dot(vCenter, vCenter) - vR * vR;
  float disc = b * b - c;
  if (disc < 0.0) discard;
  vec3 hit = d * (b - sqrt(disc));
  vec3 nv = (hit - vCenter) / vR;
  vec4 clip = uProj * vec4(hit, 1.0);
  gl_FragDepth = clamp(clip.z / clip.w * 0.5 + 0.5, 0.0, 1.0);
  vec3 n = normalize(mat3(uInvView) * nv);
  vec3 v = normalize(mat3(uInvView) * (-hit));
  float nvd = max(dot(n, v), 0.0);
  if (uKind == 3) {
    float rim = pow(1.0 - nvd, 2.0);
    vec3 mc = uColor * (0.6 + 0.6 * rim);
    o = vec4(pow(clamp(mc, 0.0, 1.0), vec3(1.0 / 2.2)), uAlpha * (0.35 + 0.65 * rim));
    return;
  }
  vec3 base = uColor;
  float shine = 90.0, specK = 0.9, f0 = 0.04;
  if (uKind == 0) {
    vec3 no = qrotInv(uQuat, uWorldToObj * n);
    float band = 1.0 - smoothstep(0.23, 0.27, abs(no.y));
    base = mix(base, vec3(0.9, 0.9, 0.88), band);
  } else if (uKind == 1) {
    base = vec3(0.78, 0.86, 0.93); shine = 220.0; specK = 1.5; f0 = 0.08;
  } else {
    shine = 60.0; specK = 0.7; f0 = 0.45;
  }
  float nl = max(dot(n, uSunDir), 0.0);
  float fres = f0 + (1.0 - f0) * pow(1.0 - nvd, 5.0);
  vec3 col = base * (ambientLight(n) + uSunCol * nl) * (1.0 - 0.5 * fres);
  col += envColor(reflect(-v, n)) * fres * (uKind == 2 ? base : vec3(1.0)) * 0.85;
  col += uSunCol * pow(max(dot(n, normalize(uSunDir + v)), 0.0), shine) * specK;
  if (uKind == 1) col += vec3(0.32, 0.48, 0.6) * pow(1.0 - nvd, 3.0);
  if (uHighlight > 0.5) col += uHiCol * pow(1.0 - nvd, 2.2) * 1.4;
  o = vec4(col, 1.0);
}`;

  const PART_VS = `
layout(location = 0) in vec2 aCorner;
layout(location = 1) in vec3 aPos;
layout(location = 2) in vec3 aVel;
layout(location = 3) in vec3 aCol;
uniform mat4 uModelView;
uniform mat4 uProj;
uniform float uRadius;
uniform int uColorMode;
uniform vec2 uFoam;
out vec2 vUv;
out vec3 vCenter;
flat out vec3 vColor;
flat out vec3 vSigma;
flat out float vFoam;
vec3 speedRamp(float s) {
  float t = clamp(s / 2.2, 0.0, 1.0);
  vec3 a = vec3(0.012, 0.05, 0.28), b = vec3(0.03, 0.52, 0.82), c = vec3(0.95, 0.98, 1.0);
  return t < 0.5 ? mix(a, b, t * 2.0) : mix(b, c, (t - 0.5) * 2.0);
}
void main() {
  vec3 cv = (uModelView * vec4(aPos, 1.0)).xyz;
  float sp = length(aVel);
  vUv = aCorner;
  vCenter = cv;
  vFoam = smoothstep(uFoam.x, uFoam.y, sp);
  vec3 tint = clamp(aCol, vec3(0.02), vec3(1.0));
  vSigma = -log(tint) / 0.2;
  vColor = uColorMode == 2 ? speedRamp(sp) : pow(tint, vec3(6.0)) * 1.1 + 0.015;
  gl_Position = uProj * vec4(cv + vec3(aCorner * uRadius, 0.0), 1.0);
}`;

  const PART_DEPTH_FS = LINEARIZE + DEPTH_PACK + `
in vec2 vUv;
in vec3 vCenter;
uniform float uRadius;
uniform mat4 uProj;
uniform sampler2D uSceneDepth;
uniform vec2 uInvSize;
out vec2 oDepth;
void main() {
  float r2 = dot(vUv, vUv);
  if (r2 > 1.0) discard;
  vec3 p = vCenter + vec3(vUv, sqrt(1.0 - r2)) * uRadius;
  float lz = -p.z;
  if (lz > linearize(texture(uSceneDepth, gl_FragCoord.xy * uInvSize).r)) discard;
  vec4 clip = uProj * vec4(p, 1.0);
  gl_FragDepth = clamp(clip.z / clip.w * 0.5 + 0.5, 0.0, 1.0);
  oDepth = packDepth(lz);
}`;

  const PART_THICK_FS = LINEARIZE + DEPTH_PACK + `
in vec2 vUv;
in vec3 vCenter;
flat in vec3 vSigma;
flat in float vFoam;
uniform float uRadius;
uniform float uThickScale;
uniform sampler2D uSceneDepth;
uniform sampler2D uFluidDepth;
uniform vec2 uInvSize;
layout(location = 0) out vec4 oAbs;
layout(location = 1) out vec4 oFoam;
void main() {
  float r2 = dot(vUv, vUv);
  if (r2 > 1.0) discard;
  float hgt = sqrt(1.0 - r2);
  vec2 uv = gl_FragCoord.xy * uInvSize;
  float lz = -(vCenter.z + hgt * uRadius);
  if (lz > linearize(texture(uSceneDepth, uv).r)) discard;
  float t = 2.0 * hgt * uRadius * uThickScale;
  oAbs = vec4(vSigma * t, t);
  float fd = unpackDepth(texture(uFluidDepth, uv));
  float surf = fd > 0.0 ? exp(-max(lz - fd, 0.0) / (2.0 * uRadius)) : 1.0;
  oFoam = vec4(vFoam * surf * hgt, surf * hgt, 0.0, 0.0);
}`;

  const PART_SHADE_FS = ENV + `
in vec2 vUv;
in vec3 vCenter;
flat in vec3 vColor;
uniform float uRadius;
uniform mat4 uProj;
uniform mat4 uInvView;
out vec4 o;
void main() {
  float r2 = dot(vUv, vUv);
  if (r2 > 1.0) discard;
  vec3 nv = vec3(vUv, sqrt(1.0 - r2));
  vec3 p = vCenter + nv * uRadius;
  vec4 clip = uProj * vec4(p, 1.0);
  gl_FragDepth = clamp(clip.z / clip.w * 0.5 + 0.5, 0.0, 1.0);
  vec3 n = normalize(mat3(uInvView) * nv);
  vec3 v = normalize(mat3(uInvView) * (-p));
  float nl = max(dot(n, uSunDir), 0.0);
  vec3 col = vColor * (ambientLight(n) * 1.25 + uSunCol * nl * 0.85);
  col += uSunCol * pow(max(dot(n, normalize(uSunDir + v)), 0.0), 60.0) * 0.3;
  o = vec4(col, 1.0);
}`;

  const SMOOTH_FS = DEPTH_PACK + `
uniform sampler2D uDepth;
uniform vec2 uDir;
uniform float uWorldR;
uniform float uPixPerM;
uniform float uFalloff;
uniform ivec2 uSize;
out vec2 o;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  float d0 = unpackDepth(texelFetch(uDepth, p, 0));
  if (d0 <= 0.0) { o = vec2(0.0); return; }
  float rPix = clamp(uWorldR * uPixPerM / d0, 1.0, 40.0);
  float stride = max(1.0, rPix / 10.0);
  float sg = rPix * 0.5;
  float inv2s2 = 1.0 / (2.0 * sg * sg);
  float invF2 = 1.0 / (uFalloff * uFalloff);
  float sum = d0, wsum = 1.0;
  for (int i = 1; i <= 10; i++) {
    float x = float(i) * stride;
    if (x > rPix) break;
    float ws = exp(-x * x * inv2s2);
    for (int s = -1; s <= 1; s += 2) {
      ivec2 q = clamp(p + ivec2(uDir * (x * float(s))), ivec2(0), uSize - 1);
      float d = unpackDepth(texelFetch(uDepth, q, 0));
      if (d <= 0.0) continue;
      float dz = d - d0;
      float w = ws * exp(-dz * dz * invF2);
      sum += d * w;
      wsum += w;
    }
  }
  o = packDepth(sum / wsum);
}`;

  const COMPOSITE_FS = ENV + LINEARIZE + DEPTH_PACK + `
in vec2 vUv;
uniform sampler2D uScene;
uniform sampler2D uSceneDepth;
uniform sampler2D uFluid;
uniform sampler2D uThick;
uniform sampler2D uFoamTex;
uniform int uHasFluid;
uniform ivec2 uFluidSize;
uniform vec4 uProjP;
uniform mat4 uInvView;
uniform float uAbsorb;
uniform float uRefract;
uniform float uFoamK;
uniform vec3 uScatter;
uniform int uDebug;
out vec4 o;
vec3 eyePos(vec2 uv, float d) {
  vec2 ndc = uv * 2.0 - 1.0;
  return vec3((ndc.x + uProjP.z) * d / uProjP.x, (ndc.y + uProjP.w) * d / uProjP.y, -d);
}
float fetchD(ivec2 q) { return unpackDepth(texelFetch(uFluid, clamp(q, ivec2(0), uFluidSize - 1), 0)); }
vec3 softclip(vec3 c) { vec3 x = max(c - 0.8, 0.0); return min(c, vec3(0.8)) + x / (1.0 + x * 5.0); }
void main() {
  vec3 scene = texture(uScene, vUv).rgb;
  vec3 col = scene;
  if (uDebug == 8) { o = vec4(pow(scene, vec3(1.0 / 2.2)), 1.0); return; }
  if (uHasFluid == 1) {
    vec2 fc = vUv * vec2(uFluidSize);
    vec2 f = fc - 0.5;
    ivec2 i0 = ivec2(floor(f));
    vec2 w = f - floor(f);
    float c00 = step(1e-6, fetchD(i0)), c10 = step(1e-6, fetchD(i0 + ivec2(1, 0)));
    float c01 = step(1e-6, fetchD(i0 + ivec2(0, 1))), c11 = step(1e-6, fetchD(i0 + ivec2(1, 1)));
    float cov = mix(mix(c00, c10, w.x), mix(c01, c11, w.x), w.y);
    if (cov > 0.0) {
      ivec2 ip = ivec2(fc);
      float d = fetchD(ip);
      if (d <= 0.0) {
        ip = c00 > 0.0 ? i0 : c10 > 0.0 ? i0 + ivec2(1, 0) : c01 > 0.0 ? i0 + ivec2(0, 1) : i0 + ivec2(1, 1);
        d = fetchD(ip);
      }
      if (linearize(texture(uSceneDepth, vUv).r) + 0.01 < d) cov = 0.0;   // object in front of the water here
      vec2 texel = 1.0 / vec2(uFluidSize);
      vec2 uvp = (vec2(ip) + 0.5) * texel;
      vec3 p = eyePos(uvp, d);
      float dR = fetchD(ip + ivec2(1, 0)), dL = fetchD(ip - ivec2(1, 0));
      float dU = fetchD(ip + ivec2(0, 1)), dD = fetchD(ip - ivec2(0, 1));
      vec3 ddx = dR > 0.0 ? eyePos(uvp + vec2(texel.x, 0.0), dR) - p : vec3(0.0);
      vec3 ddx2 = dL > 0.0 ? p - eyePos(uvp - vec2(texel.x, 0.0), dL) : vec3(0.0);
      if (dR <= 0.0 || (dL > 0.0 && abs(ddx2.z) < abs(ddx.z))) ddx = ddx2;
      vec3 ddy = dU > 0.0 ? eyePos(uvp + vec2(0.0, texel.y), dU) - p : vec3(0.0);
      vec3 ddy2 = dD > 0.0 ? p - eyePos(uvp - vec2(0.0, texel.y), dD) : vec3(0.0);
      if (dU <= 0.0 || (dD > 0.0 && abs(ddy2.z) < abs(ddy.z))) ddy = ddy2;
      vec3 n = cross(ddx, ddy);
      vec3 vdir = normalize(-p);
      n = dot(n, n) > 1e-20 ? normalize(n) : vdir;
      if (dot(n, vdir) < 0.0) n = -n;
      vec4 th = texture(uThick, vUv);
      float thick = th.a;
      if (uDebug == 1) { o = vec4(n * 0.5 + 0.5, 1.0); return; }
      if (uDebug == 2) { o = vec4(vec3(thick * 3.0), 1.0); return; }
      if (uDebug == 3) { o = vec4(vec3(fract(d * 4.0)), 1.0); return; }
      if (uDebug == 4) { vec2 fq = texture(uFoamTex, vUv).rg; o = vec4(vec3(fq.x / max(fq.y, 1e-4)), 1.0); return; }
      vec3 trans = exp(-th.rgb * uAbsorb);
      // refraction: shift the lookup against the surface slope; fade it out toward silhouettes,
      // where screen-space normals are unreliable
      vec2 ruv = clamp(vUv - n.xy * uRefract * min(thick, 0.15) * smoothstep(0.05, 0.45, n.z), vec2(0.001), vec2(0.999));
      vec3 behind = texture(uScene, ruv).rgb;
      if (linearize(texture(uSceneDepth, ruv).r) < d) behind = scene;
      vec3 nw = normalize(mat3(uInvView) * n);
      vec3 vw = normalize(mat3(uInvView) * vdir);
      float fres = 0.02 + 0.98 * pow(1.0 - max(dot(nw, vw), 0.0), 5.0);
      if (uDebug == 5) { o = vec4(pow(behind * trans, vec3(1.0 / 2.2)), 1.0); return; }
      if (uDebug == 6) { o = vec4(pow(envColor(reflect(-vw, nw)) * fres, vec3(1.0 / 2.2)), 1.0); return; }
      if (uDebug == 7) { o = vec4(vec3(cov), 1.0); return; }
      float body = 1.0 - exp(-thick * 3.0);
      vec3 water = behind * trans + uScatter * body * (0.3 + ambientLight(nw) + uSunCol * 0.3);
      water = mix(water, envColor(reflect(-vw, nw)), fres);
      // sun glints, kept off thin spray so droplets do not sparkle like confetti
      water += uSunCol * pow(max(dot(nw, normalize(uSunDir + vw)), 0.0), 500.0) * 2.5 * smoothstep(0.01, 0.06, thick);
      vec2 fm = texture(uFoamTex, vUv).rg;
      float foam = clamp(fm.x / max(fm.y, 1e-4) * smoothstep(0.05, 0.6, fm.y) * uFoamK, 0.0, 1.0);
      vec3 foamCol = ambientLight(nw) * 1.35 + uSunCol * (0.25 + 0.75 * max(dot(nw, uSunDir), 0.0));
      water = mix(water, foamCol, foam * 0.85);
      col = mix(scene, softclip(water), cov);
    }
  }
  o = vec4(pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2)), 1.0);
}`;

  // ------------------------------------------------------------------ meshes
  // Interleaved [x y z nx ny nz] triangles; quads are given counter-clockwise seen from outside.
  function Mesh() { this.v = []; }
  Mesh.prototype.quad = function (a, b, c, d, n) {
    const v = this.v;
    for (const p of [a, b, c, a, c, d]) v.push(p[0], p[1], p[2], n[0], n[1], n[2]);
  };
  Mesh.prototype.box = function (x0, y0, z0, x1, y1, z1) {
    this.quad([x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [1, 0, 0]);
    this.quad([x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], [-1, 0, 0]);
    this.quad([x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0], [0, 1, 0]);
    this.quad([x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1], [0, -1, 0]);
    this.quad([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], [0, 0, 1]);
    this.quad([x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [0, 0, -1]);
    return this;
  };
  Mesh.prototype.cylinder = function (cx, cz, r, y0, y1, seg) {
    const v = this.v;
    for (let i = 0; i < seg; i++) {
      const a0 = (i / seg) * Math.PI * 2, a1 = ((i + 1) / seg) * Math.PI * 2;
      const c0 = Math.cos(a0), s0 = Math.sin(a0), c1 = Math.cos(a1), s1 = Math.sin(a1);
      const p00 = [cx + r * c0, y0, cz + r * s0], p10 = [cx + r * c1, y0, cz + r * s1];
      const p01 = [cx + r * c0, y1, cz + r * s0], p11 = [cx + r * c1, y1, cz + r * s1];
      // side: smooth normals
      const tri = (p, n) => v.push(p[0], p[1], p[2], n[0], n[1], n[2]);
      const n0 = [c0, 0, s0], n1 = [c1, 0, s1];
      tri(p10, n1); tri(p00, n0); tri(p01, n0);
      tri(p10, n1); tri(p01, n0); tri(p11, n1);
      // caps
      tri([cx, y1, cz], [0, 1, 0]); tri(p11, [0, 1, 0]); tri(p01, [0, 1, 0]);
      tri([cx, y0, cz], [0, -1, 0]); tri(p00, [0, -1, 0]); tri(p10, [0, -1, 0]);
    }
    return this;
  };

  function glassPanes(L) {
    const [X, Y, Z] = L, v = [];
    const pane = (a, b, c, d, n, su, uOf) => {
      for (const p of [a, b, c, a, c, d]) v.push(p[0], p[1], p[2], n[0], n[1], n[2], uOf(p), p[1], su, Y);
    };
    pane([0, 0, 0], [0, 0, Z], [0, Y, Z], [0, Y, 0], [-1, 0, 0], Z, (p) => p[2]);
    pane([X, 0, Z], [X, 0, 0], [X, Y, 0], [X, Y, Z], [1, 0, 0], Z, (p) => p[2]);
    pane([X, 0, 0], [0, 0, 0], [0, Y, 0], [X, Y, 0], [0, 0, -1], X, (p) => p[0]);
    pane([0, 0, Z], [X, 0, Z], [X, Y, Z], [0, Y, Z], [0, 0, 1], X, (p) => p[0]);
    return new Float32Array(v);
  }

  // ------------------------------------------------------------------ GL helpers
  function compile(gl, type, src, label) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) {
      const log = gl.getShaderInfoLog(s) || '';
      const m = /ERROR: \d+:(\d+)/.exec(log);
      let ctx = '';
      if (m) {
        const lines = src.split('\n'), ln = +m[1];
        ctx = lines.slice(Math.max(0, ln - 3), ln + 2).map((l, i) => (ln - 2 + i) + ': ' + l).join('\n');
      }
      throw new Error('shader ' + label + ': ' + log + '\n' + ctx);
    }
    return s;
  }
  function program(gl, vs, fs, label, defs) {
    const p = gl.createProgram();
    gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, HEAD + (defs || '') + vs, label + '.vs'));
    gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, HEAD + (defs || '') + fs, label + '.fs'));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS) && !gl.isContextLost()) {
      throw new Error('link ' + label + ': ' + gl.getProgramInfoLog(p));
    }
    const u = {};
    const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) {
      const info = gl.getActiveUniform(p, i);
      u[info.name.replace(/\[0\]$/, '')] = gl.getUniformLocation(p, info.name);
    }
    return { p, u, label };
  }
  function texture(gl, w, h, internal, format, type, filter) {
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, h, 0, format, type, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return t;
  }
  function framebuffer(gl, colors, depthTex, depthRb) {
    const f = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, f);
    colors.forEach((t, i) => gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, t, 0));
    if (depthTex) gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, depthTex, 0);
    if (depthRb) gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depthRb);
    if (colors.length > 1) gl.drawBuffers(colors.map((_, i) => gl.COLOR_ATTACHMENT0 + i));
    const st = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return st === gl.FRAMEBUFFER_COMPLETE ? f : null;
  }
  function meshVao(gl, data, layout) {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    const stride = layout.reduce((a, b) => a + b, 0) * 4;
    let off = 0;
    layout.forEach((size, loc) => {
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, gl.FLOAT, false, stride, off);
      off += size * 4;
    });
    gl.bindVertexArray(null);
    return { vao, buf, count: data.length / (stride / 4) };
  }

  // ------------------------------------------------------------------ renderer
  class WaterRenderer {
    constructor(canvas, opts) {
      opts = opts || {};
      const gl = canvas.getContext('webgl2', {
        antialias: false, alpha: false, depth: false, stencil: false,
        premultipliedAlpha: false, preserveDrawingBuffer: false, powerPreference: 'high-performance',
      });
      if (!gl) throw new Error('WEBGL2_UNAVAILABLE: this browser cannot create a WebGL2 context');
      this.gl = gl;
      this.canvas = canvas;
      this.lost = false;
      canvas.addEventListener('webglcontextlost', () => { this.lost = true; });
      const cbf = gl.getExtension('EXT_color_buffer_float');
      const cbhf = cbf ? null : gl.getExtension('EXT_color_buffer_half_float');
      gl.getExtension('OES_texture_float_linear');
      this.caps = { floatTargets: !!(cbf || cbhf), depthFormat: cbf ? 'R32F' : 'R16F' };
      this.stats = { cpuMs: 0 };
      this.debugView = 0; // 1 normals, 2 thickness, 3 depth bands, 4 foam
      // look-dev constants (tunable at runtime)
      this.params = { absorb: 2.0, refract: 0.06, foamK: 1.0, foamLo: 2.0, foamHi: 4.0, depthR: 1.7, smoothR: 7.0, falloff: 4.0 };
      this.quality = { fluidScale: 0.75, smoothing: 3, foam: true, caustics: true };
      this.theme = THEMES[opts.theme === 'dark' ? 'dark' : 'light'];
      this.themeName = opts.theme === 'dark' ? 'dark' : 'light';
      this.width = 0; this.height = 0;
      this.tank = null;
      this._m = {
        modelView: mat.create(), viewProj: mat.create(), invViewProj: mat.create(), invView: mat.create(),
        invModel: mat.create(), ident: mat.create(), worldToObj: new Float32Array(9), tmp: [0, 0, 0],
      };
      this._initPrograms();
      this._initStatic();
      this._partCap = 0;
      this._ensureParticleCapacity(4096);
      this._hf = { tex: null, nx: 0, nz: 0 };
    }

    _initPrograms() {
      const gl = this.gl;
      this.pSky = program(gl, FS_TRI_VS, SKY_FS, 'sky');
      this.pGround = program(gl, MESH_VS, GROUND_FS, 'ground');
      this.pLit = program(gl, MESH_VS, LIT_FS, 'lit');
      this.pFloor = program(gl, MESH_VS, FLOOR_FS, 'floor');
      this.pGlass = program(gl, GLASS_VS, GLASS_FS, 'glass');
      this.pSphere = program(gl, SPHERE_VS, SPHERE_FS, 'sphere');
      this.pPartShade = program(gl, PART_VS, PART_SHADE_FS, 'particles');
      const defs = this.caps.depthFormat === 'R16F' ? '#define DEPTH_HILO\n' : '';
      if (this.caps.floatTargets) {
        this.pPartDepth = program(gl, PART_VS, PART_DEPTH_FS, 'fluidDepth', defs);
        this.pPartThick = program(gl, PART_VS, PART_THICK_FS, 'thickness', defs);
        this.pSmooth = program(gl, FS_TRI_VS, SMOOTH_FS, 'smooth', defs);
      }
      this.pComposite = program(gl, FS_TRI_VS, COMPOSITE_FS, 'composite', defs);
    }

    _initStatic() {
      const gl = this.gl;
      this.vaoEmpty = gl.createVertexArray();
      this._dummyTex = texture(gl, 1, 1, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, gl.NEAREST);
      const g = new Mesh();
      g.quad([-60, 0, 60], [60, 0, 60], [60, 0, -60], [-60, 0, -60], [0, 1, 0]);
      this.mGround = meshVao(gl, new Float32Array(g.v), [3, 3]);
      // particle quad + instance buffers
      this.vaoPart = gl.createVertexArray();
      gl.bindVertexArray(this.vaoPart);
      const corner = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, corner);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
      this.bPos = gl.createBuffer(); this.bVel = gl.createBuffer(); this.bCol = gl.createBuffer();
      [this.bPos, this.bVel, this.bCol].forEach((b, i) => {
        gl.bindBuffer(gl.ARRAY_BUFFER, b);
        gl.enableVertexAttribArray(i + 1);
        gl.vertexAttribPointer(i + 1, 3, gl.FLOAT, false, 0, 0);
        gl.vertexAttribDivisor(i + 1, 1);
      });
      gl.bindVertexArray(null);
    }

    _ensureParticleCapacity(n) {
      if (n <= this._partCap) return;
      const gl = this.gl, cap = Math.ceil(n * 1.25);
      for (const b of [this.bPos, this.bVel, this.bCol]) {
        gl.bindBuffer(gl.ARRAY_BUFFER, b);
        gl.bufferData(gl.ARRAY_BUFFER, cap * 12, gl.DYNAMIC_DRAW);
      }
      this._partCap = cap;
    }

    setTank(opts) {
      const gl = this.gl;
      const L = (opts && opts.size) || [1.6, 0.9, 0.72];
      const pivot = (opts && opts.pivotWorld) || [0, 0.62, 0];
      const old = this.tank;
      if (old) for (const m of [old.frame, old.base, old.floor, old.glass, old.pedestal]) { gl.deleteBuffer(m.buf); gl.deleteVertexArray(m.vao); }
      const w = 0.026, X = L[0], Y = L[1], Z = L[2];
      const frame = new Mesh();
      for (const [x0, x1] of [[-w, 0], [X, X + w]]) for (const [z0, z1] of [[-w, 0], [Z, Z + w]]) frame.box(x0, -0.02, z0, x1, Y + 0.004, z1);
      frame.box(-w, Y - 0.018, -w, X + w, Y + 0.004, 0);
      frame.box(-w, Y - 0.018, Z, X + w, Y + 0.004, Z + w);
      frame.box(-w, Y - 0.018, 0, 0, Y + 0.004, Z);
      frame.box(X, Y - 0.018, 0, X + w, Y + 0.004, Z);
      const base = new Mesh().box(-w - 0.006, -0.048, -w - 0.006, X + w + 0.006, 0, Z + w + 0.006);
      const floor = new Mesh();
      floor.quad([0, 0.0005, Z], [X, 0.0005, Z], [X, 0.0005, 0], [0, 0.0005, 0], [0, 1, 0]);
      const ped = new Mesh();
      ped.cylinder(pivot[0], pivot[2], 0.3, 0, 0.035, 40);
      ped.cylinder(pivot[0], pivot[2], 0.045, 0.035, pivot[1] - 0.09, 24);
      this.tank = {
        size: L.slice(), pivot: pivot.slice(),
        frame: meshVao(gl, new Float32Array(frame.v), [3, 3]),
        base: meshVao(gl, new Float32Array(base.v), [3, 3]),
        floor: meshVao(gl, new Float32Array(floor.v), [3, 3]),
        glass: meshVao(gl, glassPanes(L), [3, 3, 4]),
        pedestal: meshVao(gl, new Float32Array(ped.v), [3, 3]),
      };
    }

    setTheme(name) {
      this.themeName = name === 'dark' ? 'dark' : 'light';
      this.theme = THEMES[this.themeName];
    }

    setQuality(q) {
      if (!q) return;
      const old = this.quality.fluidScale;
      if (q.fluidScale != null) this.quality.fluidScale = Math.min(1, Math.max(0.25, +q.fluidScale || 1));
      if (q.smoothing != null) this.quality.smoothing = Math.min(4, Math.max(0, Math.round(+q.smoothing || 0)));
      if (q.foam != null) this.quality.foam = !!q.foam;
      if (q.caustics != null) this.quality.caustics = !!q.caustics;
      if (old !== this.quality.fluidScale && this.width) this._allocTargets();
    }

    resize(w, h) {
      w = Math.max(1, Math.floor(w)); h = Math.max(1, Math.floor(h));
      if (w === this.width && h === this.height && this.rt) return;
      this.canvas.width = w; this.canvas.height = h;
      this.width = w; this.height = h;
      this._allocTargets();
    }

    _freeTargets(rt) {
      const gl = this.gl;
      for (const t of rt.textures) gl.deleteTexture(t);
      for (const f of rt.fbos) if (f) gl.deleteFramebuffer(f);
      for (const r of rt.rbs) gl.deleteRenderbuffer(r);
    }

    // Builds the new render targets completely before releasing the old ones, and does nothing on a
    // lost context (render() is a no-op then; the size is kept for when targets can be built again).
    _allocTargets() {
      const gl = this.gl, W = this.width, H = this.height;
      if (this.lost || gl.isContextLost() || !W || !H) return;
      const rt = { textures: [], fbos: [], rbs: [] };
      const T = (...a) => { const t = texture(gl, ...a); rt.textures.push(t); return t; };
      rt.sceneColor = T(W, H, gl.SRGB8_ALPHA8, gl.RGBA, gl.UNSIGNED_BYTE, gl.LINEAR);
      rt.sceneDepth = T(W, H, gl.DEPTH_COMPONENT24, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, gl.NEAREST);
      rt.scene = framebuffer(gl, [rt.sceneColor], rt.sceneDepth, null);
      rt.fbos.push(rt.scene);
      if (!rt.scene) { this._freeTargets(rt); throw new Error('scene framebuffer incomplete'); }
      rt.fluid = false;
      if (this.caps.floatTargets) {
        const fw = Math.max(1, Math.round(W * this.quality.fluidScale)), fh = Math.max(1, Math.round(H * this.quality.fluidScale));
        const tw = Math.max(1, Math.round(fw * 0.5)), th = Math.max(1, Math.round(fh * 0.5));
        const f32 = this.caps.depthFormat === 'R32F';
        const df = f32 ? gl.R32F : gl.RG16F, dfmt = f32 ? gl.RED : gl.RG, dt = f32 ? gl.FLOAT : gl.HALF_FLOAT;
        rt.depthA = T(fw, fh, df, dfmt, dt, gl.NEAREST);
        rt.depthB = T(fw, fh, df, dfmt, dt, gl.NEAREST);
        const rb = gl.createRenderbuffer();
        gl.bindRenderbuffer(gl.RENDERBUFFER, rb);
        gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, fw, fh);
        rt.rbs.push(rb);
        rt.fboA = framebuffer(gl, [rt.depthA], null, rb);
        rt.fboB = framebuffer(gl, [rt.depthB], null, null);
        rt.thickAbs = T(tw, th, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT, gl.LINEAR);
        rt.thickFoam = T(tw, th, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT, gl.LINEAR);
        rt.fboThick = framebuffer(gl, [rt.thickAbs, rt.thickFoam], null, null);
        rt.fbos.push(rt.fboA, rt.fboB, rt.fboThick);
        rt.fw = fw; rt.fh = fh; rt.tw = tw; rt.th = th;
        rt.fluid = !!(rt.fboA && rt.fboB && rt.fboThick);
        if (!rt.fluid) this.caps.floatTargets = false;
      }
      const old = this.rt;
      this.rt = rt;
      if (old) this._freeTargets(old);
    }

    _env(prog) {
      const gl = this.gl, u = prog.u, t = this.theme;
      if (u.uZenith) gl.uniform3fv(u.uZenith, t.zenith);
      if (u.uHorizon) gl.uniform3fv(u.uHorizon, t.horizon);
      if (u.uGroundCol) gl.uniform3fv(u.uGroundCol, t.ground);
      if (u.uSunDir) gl.uniform3fv(u.uSunDir, t.sunDir);
      if (u.uSunCol) gl.uniform3fv(u.uSunCol, t.sunCol);
      if (u.uAmbSky) gl.uniform3fv(u.uAmbSky, t.ambSky);
      if (u.uAmbGround) gl.uniform3fv(u.uAmbGround, t.ambGround);
      if (u.uBoxDir) gl.uniform3fv(u.uBoxDir, t.boxDir);
      if (u.uBoxT1) gl.uniform3fv(u.uBoxT1, t.boxT1);
      if (u.uBoxT2) gl.uniform3fv(u.uBoxT2, t.boxT2);
      if (u.uBoxCol) gl.uniform3fv(u.uBoxCol, t.boxCol);
    }

    _use(prog) { this.gl.useProgram(prog.p); this._env(prog); return prog.u; }

    _uploadHeight(hf) {
      const gl = this.gl;
      if (!hf || !hf.data || !(hf.nx > 0) || !(hf.nz > 0)) return false;
      if (!this._hf.tex || this._hf.nx !== hf.nx || this._hf.nz !== hf.nz) {
        if (this._hf.tex) gl.deleteTexture(this._hf.tex);
        this._hf.tex = texture(gl, hf.nx, hf.nz, gl.R16F, gl.RED, gl.FLOAT, gl.LINEAR);
        this._hf.nx = hf.nx; this._hf.nz = hf.nz;
      }
      gl.bindTexture(gl.TEXTURE_2D, this._hf.tex);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, hf.nx, hf.nz, gl.RED, gl.FLOAT, hf.data, 0);
      return true;
    }

    render(frame) {
      const t0 = (typeof performance !== 'undefined' ? performance.now() : Date.now());
      const gl = this.gl;
      if (this.lost || gl.isContextLost() || !this.rt || !this.tank || !frame) return;
      const th = this.theme, M = this._m, rt = this.rt, tank = this.tank;
      const W = this.width, H = this.height;
      const view = frame.view, proj = frame.proj, model = frame.model;
      mat.mul(M.viewProj, proj, view);
      mat.inv(M.invViewProj, M.viewProj);
      mat.inv(M.invView, view);
      mat.mul(M.modelView, view, model);
      mat.inv(M.invModel, model);
      const im = M.invModel, w2o = M.worldToObj;
      w2o[0] = im[0]; w2o[1] = im[1]; w2o[2] = im[2]; w2o[3] = im[4]; w2o[4] = im[5]; w2o[5] = im[6]; w2o[6] = im[8]; w2o[7] = im[9]; w2o[8] = im[10];
      const eye = frame.eye, near = frame.near || 0.05, far = frame.far || 80;
      const P = frame.particles || { count: 0 };
      const count = P.count > 0 && P.pos ? P.count : 0;
      const pr = P.radius || 0.0135;
      const waterMode = frame.mode !== 'particles' && frame.mode !== 'speed';
      const fluid = waterMode && rt.fluid && this.caps.floatTargets && count > 0;

      if (count > 0) {
        this._ensureParticleCapacity(count);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.bPos); gl.bufferSubData(gl.ARRAY_BUFFER, 0, P.pos, 0, count * 3);
        if (P.vel) { gl.bindBuffer(gl.ARRAY_BUFFER, this.bVel); gl.bufferSubData(gl.ARRAY_BUFFER, 0, P.vel, 0, count * 3); }
        if (P.col) { gl.bindBuffer(gl.ARRAY_BUFFER, this.bCol); gl.bufferSubData(gl.ARRAY_BUFFER, 0, P.col, 0, count * 3); }
      }
      const hasHeight = this._uploadHeight(frame.heightField);

      // ---- 1. scene pass
      gl.bindFramebuffer(gl.FRAMEBUFFER, rt.scene);
      gl.viewport(0, 0, W, H);
      gl.disable(gl.BLEND);
      gl.disable(gl.CULL_FACE);
      gl.depthMask(true);
      gl.clearColor(0, 0, 0, 1);
      gl.clearDepth(1);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.disable(gl.DEPTH_TEST);
      gl.depthMask(false);
      let u = this._use(this.pSky);
      gl.uniformMatrix4fv(u.uInvViewProj, false, M.invViewProj);
      gl.bindVertexArray(this.vaoEmpty);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LESS);
      gl.depthMask(true);

      // ground with contact shadow of the tank (footprint projected along the light)
      u = this._use(this.pGround);
      gl.uniformMatrix4fv(u.uModel, false, M.ident);
      gl.uniformMatrix4fv(u.uViewProj, false, M.viewProj);
      gl.uniform3fv(u.uEye, eye);
      gl.uniform3fv(u.uGridCol, th.grid);
      const sh = this._shadowRect(model, th.sunDir);
      gl.uniform4f(u.uShadow, sh[0], sh[1], sh[2], sh[3]);
      gl.uniform1f(u.uShadowSoft, sh[4]);
      gl.uniform1f(u.uSpot, th.spot);
      gl.uniform3fv(u.uSpotCol, th.spotCol);
      gl.uniform2f(u.uPivot, tank.pivot[0], tank.pivot[2]);
      this._draw(this.mGround);

      // pedestal (world) and tank frame/base (tank space)
      u = this._use(this.pLit);
      gl.uniformMatrix4fv(u.uViewProj, false, M.viewProj);
      gl.uniform3fv(u.uEye, eye);
      gl.uniformMatrix4fv(u.uModel, false, M.ident);
      this._litMaterial(u, th.metal, 40, 0.5, 1);
      this._draw(tank.pedestal);
      gl.uniformMatrix4fv(u.uModel, false, model);
      this._draw(tank.frame);
      this._litMaterial(u, th.baseCol, 30, 0.25, 0.3);
      this._draw(tank.base);

      // tank floor
      u = this._use(this.pFloor);
      gl.uniformMatrix4fv(u.uModel, false, model);
      gl.uniformMatrix4fv(u.uViewProj, false, M.viewProj);
      gl.uniform3fv(u.uSize, tank.size);
      gl.uniform1f(u.uTime, frame.time || 0);
      gl.uniform1f(u.uCaustics, this.quality.caustics ? 1 : 0);
      gl.uniform1f(u.uHasHeight, hasHeight ? 1 : 0);
      gl.uniform3fv(u.uTile, th.tile);
      gl.uniform3fv(u.uGrout, th.grout);
      gl.uniform3fv(u.uCausticCol, th.caustic);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, hasHeight ? this._hf.tex : this._dummyTex);
      gl.uniform1i(u.uHeight, 0);
      this._draw(tank.floor);

      // spheres: balls + stirrer (tank space), pedestal joint (world)
      u = this._use(this.pSphere);
      gl.uniformMatrix4fv(u.uProj, false, proj);
      gl.uniformMatrix4fv(u.uInvView, false, M.invView);
      gl.uniformMatrix3fv(u.uWorldToObj, false, w2o);
      gl.uniform3fv(u.uHiCol, th.hilite);
      gl.bindVertexArray(this.vaoEmpty);
      gl.uniformMatrix4fv(u.uModelView, false, view);
      gl.uniform4f(u.uSphere, tank.pivot[0], tank.pivot[1] - 0.07, tank.pivot[2], 0.052);
      gl.uniform1i(u.uKind, 2);
      gl.uniform3fv(u.uColor, th.metal);
      gl.uniform1f(u.uHighlight, 0);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      gl.uniformMatrix4fv(u.uModelView, false, M.modelView);
      const spheres = frame.spheres || [];
      for (let i = 0; i < spheres.length; i++) {
        const s = spheres[i];
        if (s.kind === 'marker' || !(s.r > 0)) continue;
        gl.uniform4f(u.uSphere, s.x, s.y, s.z, s.r);
        gl.uniform1i(u.uKind, s.kind === 'stirrer' ? 1 : 0);
        gl.uniform3fv(u.uColor, s.color || [1, 0.5, 0.2]);
        const q = s.q || [0, 0, 0, 1];
        gl.uniform4f(u.uQuat, q[0], q[1], q[2], q[3]);
        gl.uniform1f(u.uHighlight, s.highlight ? 1 : 0);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      }

      // particles as lit spheres (debug looks, or fallback when float targets are missing)
      if (count > 0 && !fluid) {
        u = this._use(this.pPartShade);
        gl.uniformMatrix4fv(u.uModelView, false, M.modelView);
        gl.uniformMatrix4fv(u.uProj, false, proj);
        gl.uniformMatrix4fv(u.uInvView, false, M.invView);
        gl.uniform1f(u.uRadius, pr * 1.05);
        gl.uniform1i(u.uColorMode, frame.mode === 'speed' ? 2 : 1);
        gl.uniform2f(u.uFoam, 1.2, 3.0);
        gl.bindVertexArray(this.vaoPart);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, count);
      }

      // far glass panes (seen through the tank)
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      gl.enable(gl.CULL_FACE);
      gl.cullFace(gl.FRONT);
      u = this._use(this.pGlass);
      gl.uniformMatrix4fv(u.uModel, false, model);
      gl.uniformMatrix4fv(u.uViewProj, false, M.viewProj);
      gl.uniform3fv(u.uEye, eye);
      gl.uniform3fv(u.uTint, th.glassTint);
      gl.uniform1f(u.uGamma, 0);
      this._draw(tank.glass);
      gl.disable(gl.CULL_FACE);
      gl.disable(gl.BLEND);
      gl.depthMask(true);

      // ---- 2-4. fluid surface
      const p5 = proj[5];
      if (fluid) {
        const fw = rt.fw, fh = rt.fh;
        gl.bindFramebuffer(gl.FRAMEBUFFER, rt.fboA);
        gl.viewport(0, 0, fw, fh);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        gl.enable(gl.DEPTH_TEST);
        gl.depthFunc(gl.LESS);
        u = this._use(this.pPartDepth);
        gl.uniformMatrix4fv(u.uModelView, false, M.modelView);
        gl.uniformMatrix4fv(u.uProj, false, proj);
        gl.uniform1f(u.uRadius, pr * this.params.depthR);
        gl.uniform2f(u.uNearFar, near, far);
        gl.uniform2f(u.uInvSize, 1 / fw, 1 / fh);
        gl.uniform1i(u.uColorMode, 0);
        gl.uniform2f(u.uFoam, 1.2, 3.0);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, rt.sceneDepth);
        gl.uniform1i(u.uSceneDepth, 0);
        gl.bindVertexArray(this.vaoPart);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, count);
        gl.disable(gl.DEPTH_TEST);

        // bilateral smoothing, ping-pong A → B → A
        u = this._use(this.pSmooth);
        gl.uniform1f(u.uWorldR, pr * this.params.smoothR);
        gl.uniform1f(u.uPixPerM, p5 * fh * 0.5);
        gl.uniform1f(u.uFalloff, pr * this.params.falloff);
        gl.uniform2i(u.uSize, fw, fh);
        gl.uniform1i(u.uDepth, 0);
        gl.bindVertexArray(this.vaoEmpty);
        for (let i = 0; i < this.quality.smoothing; i++) {
          gl.bindFramebuffer(gl.FRAMEBUFFER, rt.fboB);
          gl.bindTexture(gl.TEXTURE_2D, rt.depthA);
          gl.uniform2f(u.uDir, 1, 0);
          gl.drawArrays(gl.TRIANGLES, 0, 3);
          gl.bindFramebuffer(gl.FRAMEBUFFER, rt.fboA);
          gl.bindTexture(gl.TEXTURE_2D, rt.depthB);
          gl.uniform2f(u.uDir, 0, 1);
          gl.drawArrays(gl.TRIANGLES, 0, 3);
        }

        // thickness / absorbance / foam
        gl.bindFramebuffer(gl.FRAMEBUFFER, rt.fboThick);
        gl.viewport(0, 0, rt.tw, rt.th);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.ONE, gl.ONE);
        u = this._use(this.pPartThick);
        const rT = pr * 2.0;
        gl.uniformMatrix4fv(u.uModelView, false, M.modelView);
        gl.uniformMatrix4fv(u.uProj, false, proj);
        gl.uniform1f(u.uRadius, rT);
        gl.uniform1f(u.uThickScale, (8 * pr * pr * pr) / ((4 / 3) * Math.PI * rT * rT * rT));
        gl.uniform2f(u.uNearFar, near, far);
        gl.uniform2f(u.uInvSize, 1 / rt.tw, 1 / rt.th);
        gl.uniform1i(u.uColorMode, 0);
        gl.uniform2f(u.uFoam, this.params.foamLo, this.params.foamHi);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, rt.sceneDepth);
        gl.uniform1i(u.uSceneDepth, 0);
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, rt.depthA);
        gl.uniform1i(u.uFluidDepth, 1);
        gl.bindVertexArray(this.vaoPart);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, count);
        gl.disable(gl.BLEND);
        gl.activeTexture(gl.TEXTURE0);
      }

      // ---- 5. composite to the canvas
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, W, H);
      u = this._use(this.pComposite);
      gl.uniform1i(u.uHasFluid, fluid ? 1 : 0);
      gl.uniform1i(u.uDebug, this.debugView | 0);
      gl.uniform2f(u.uNearFar, near, far);
      gl.uniform4f(u.uProjP, proj[0], proj[5], proj[8], proj[9]);
      gl.uniformMatrix4fv(u.uInvView, false, M.invView);
      gl.uniform1f(u.uAbsorb, this.params.absorb);
      gl.uniform1f(u.uRefract, this.params.refract);
      gl.uniform1f(u.uFoamK, this.quality.foam ? this.params.foamK : 0);
      gl.uniform3fv(u.uScatter, th.scatter);
      const bindT = (unit, tex, name) => { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, tex); gl.uniform1i(u[name], unit); };
      bindT(0, rt.sceneColor, 'uScene');
      bindT(1, rt.sceneDepth, 'uSceneDepth');
      if (fluid) {
        gl.uniform2i(u.uFluidSize, rt.fw, rt.fh);
        bindT(2, rt.depthA, 'uFluid');
        bindT(3, rt.thickAbs, 'uThick');
        bindT(4, rt.thickFoam, 'uFoamTex');
      } else {
        gl.uniform2i(u.uFluidSize, 1, 1);
        for (const [unit, name] of [[2, 'uFluid'], [3, 'uThick'], [4, 'uFoamTex']]) bindT(unit, rt.sceneColor, name);
      }
      gl.bindVertexArray(this.vaoEmpty);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      for (let i = 4; i >= 0; i--) { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, null); }

      // ---- 6. overlay: near glass, then markers
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.enable(gl.CULL_FACE);
      gl.cullFace(gl.BACK);
      u = this._use(this.pGlass);
      gl.uniformMatrix4fv(u.uModel, false, model);
      gl.uniformMatrix4fv(u.uViewProj, false, M.viewProj);
      gl.uniform3fv(u.uEye, eye);
      gl.uniform3fv(u.uTint, th.glassTint);
      gl.uniform1f(u.uGamma, 1);
      this._draw(tank.glass);
      gl.disable(gl.CULL_FACE);
      let markers = 0;
      for (let i = 0; i < spheres.length; i++) {
        const s = spheres[i];
        if (s.kind !== 'marker' || !(s.r > 0)) continue;
        if (!markers++) {
          u = this._use(this.pSphere);
          gl.uniformMatrix4fv(u.uProj, false, proj);
          gl.uniformMatrix4fv(u.uInvView, false, M.invView);
          gl.uniformMatrix4fv(u.uModelView, false, M.modelView);
          gl.uniform1i(u.uKind, 3);
          gl.bindVertexArray(this.vaoEmpty);
        }
        gl.uniform4f(u.uSphere, s.x, s.y, s.z, s.r);
        gl.uniform3fv(u.uColor, s.color || [1, 1, 1]);
        gl.uniform1f(u.uAlpha, s.alpha != null ? s.alpha : 0.5);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      }
      gl.disable(gl.BLEND);
      gl.bindVertexArray(null);
      this.stats.cpuMs = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
    }

    _draw(m) { const gl = this.gl; gl.bindVertexArray(m.vao); gl.drawArrays(gl.TRIANGLES, 0, m.count); }

    _litMaterial(u, base, shine, specK, metal) {
      const gl = this.gl;
      gl.uniform3fv(u.uBase, base);
      gl.uniform1f(u.uShine, shine);
      gl.uniform1f(u.uSpecK, specK);
      gl.uniform1f(u.uMetal, metal);
    }

    // Bounding rectangle (xz) of the tank's bottom outline projected onto the ground along the light.
    _shadowRect(model, sun) {
      const L = this.tank.size, p = this._m.tmp;
      let x0 = Infinity, x1 = -Infinity, z0 = Infinity, z1 = -Infinity, ySum = 0;
      for (const [x, z] of [[0, 0], [L[0], 0], [0, L[2]], [L[0], L[2]]]) {
        mat.point(model, x, 0, z, p);
        const t = p[1] / Math.max(0.2, sun[1]);
        const gx = p[0] - sun[0] * t, gz = p[2] - sun[2] * t;
        x0 = Math.min(x0, gx); x1 = Math.max(x1, gx); z0 = Math.min(z0, gz); z1 = Math.max(z1, gz);
        ySum += p[1];
      }
      const hgt = ySum / 4;
      return [(x0 + x1) / 2, (z0 + z1) / 2, (x1 - x0) / 2 - 0.05, (z1 - z0) / 2 - 0.05, 0.25 + hgt * 0.45];
    }

    dispose() {
      const gl = this.gl;
      const ext = gl.getExtension('WEBGL_lose_context');
      if (ext) ext.loseContext();
    }
  }

  WaterRenderer.THEMES = THEMES;
  if (typeof module !== 'undefined' && module.exports) module.exports = { WaterRenderer };
  else root.WaterRenderer = WaterRenderer;
})(typeof self !== 'undefined' ? self : this);
