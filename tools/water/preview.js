// Renders the open water (game/d3d12/open_water.hlsli) in headless
// Chromium, over a made-up shore and sky, to tune its look without a
// Windows build or the Xbox. The shading round it is water_ps.hlsl's, cut
// down: no land to mirror but a far hill, a plain sky.
//
//   node tools/water/preview.js views.json out_dir
//
// views.json: [{"name", "cam": height (m), "back": metres from the shore
//   (negative inland), "yaw": deg (0 straight out, 90 along the shore),
//   "pitch": deg, "open": 0..1, "beach": 0..1, "wind": mirrors.y,
//   "peat": 0..1, "tint": [r, g, b] 0..255, "cloud": 0..1, "sun": [x, y, z], "t": s}, ...]
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');
const shared = fs.readFileSync(path.resolve(__dirname, '../../game/d3d12/open_water.hlsli'), 'utf8');

const src = `#version 300 es
precision highp float; precision highp int;
#define float2 vec2
#define float3 vec3
#define float4 vec4
#define lerp mix
#define frac fract
#define saturate(x) clamp(x, 0.0, 1.0)
uniform vec3 fwd, right, up, sun, tint; uniform vec2 res; uniform float camY, back, openK, beachK, windK, cloud, t, peatK; out vec4 o;
float hash21(vec2 q) { vec3 p3 = fract(vec3(q.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
float noise2(vec2 q) { vec2 i = floor(q), f = fract(q); vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash21(i), hash21(i + vec2(1, 0)), u.x), mix(hash21(i + vec2(0, 1)), hash21(i + vec2(1, 1)), u.x), u.y); }
${shared}
float fbm(vec2 p) { float s = 0.0, a = 0.5; for (int k = 0; k < 6; k++) { s += a * noise2(p); p = p * 2.03 + 7.1; a *= 0.5; } return s; }
// The shore: the sea is +x, its line wandering.
float shoreX(float z) { return 40.0 * (noise2(vec2(z * 0.008, 3.0)) - 0.5) + 8.0 * (noise2(vec2(z * 0.05, 9.0)) - 0.5); }
float bedDepth(float d) { return d * mix(0.7, 0.06, beachK); }
vec3 skyBase(vec3 d) { float h = max(d.y, 0.0); vec3 s = mix(vec3(0.62, 0.72, 0.80), vec3(0.13, 0.27, 0.60), pow(h, 0.42));
  s = mix(s, vec3(0.50, 0.54, 0.58), cloud); return s + vec3(0.6, 0.5, 0.35) * pow(max(dot(d, sun), 0.0), 40.0) * (1.0 - cloud); }
vec3 skyAt(vec3 d) { vec3 s = skyBase(d); if (d.y > 0.01) { vec2 q = d.xz / (d.y + 0.08) * 1.4; float c = smoothstep(0.50, 0.66, fbm(q)); s = mix(s, vec3(0.95, 0.95, 0.94) * (1.0 - 0.4 * cloud), c * smoothstep(0.01, 0.12, d.y)); }
  float hill = 0.09 * noise2(vec2(atan(d.z, d.x) * 5.0, 1.0)) * smoothstep(0.9, 0.2, d.x); if (openK < 0.7) hill = 0.05 + 0.12 * noise2(vec2(atan(d.z, d.x) * 4.0, 1.0));
  if (d.y < hill) s = mix(vec3(0.05, 0.09, 0.04), vec3(0.40, 0.48, 0.55), 0.3); return s; }
vec3 spec(vec3 n, vec3 v, float r) { vec3 h = normalize(v + sun); float ndl = max(dot(n, sun), 0.0), ndv = max(dot(n, v), 1e-3), ndh = max(dot(n, h), 0.0), a2 = r * r * r * r, d = ndh * ndh * (a2 - 1.0) + 1.0;
  float D = a2 / (3.14159 * d * d), vis = 0.5 / (ndl * sqrt(ndv * ndv * (1.0 - a2) + a2) + ndv * sqrt(ndl * ndl * (1.0 - a2) + a2) + 1e-5); return vec3(D * vis * (0.04 + 0.96 * pow(1.0 - max(dot(v, h), 0.0), 5.0)) * 3.14159 * ndl); }
vec3 toned(vec3 c) { vec3 y = max(c, 0.0) / (max(c, 0.0) + 0.75) * 1.6; vec3 ov = max(y - 0.8, 0.0); y = min(y, vec3(0.8)) + 0.2 * (1.0 - exp(-ov / 0.2)); return pow(y, vec3(1.0 / 2.2)); }
vec3 shade(vec2 px) {
  vec2 ndc = px / res * 2.0 - 1.0; vec3 dir = normalize(fwd + right * ndc.x + up * ndc.y);
  if (dir.y > -0.0004) return skyAt(dir);
  vec3 cam = vec3(shoreX(0.0) + back, camY, 0.0); float dist = camY / -dir.y; vec3 w = cam + dir * dist; vec2 p = w.xz;
  float shoreM = min(p.x - shoreX(p.y), 250.0);
  vec3 sunC = vec3(1.55, 1.32, 1.05) * (1.0 - 0.85 * cloud), skyC = mix(vec3(0.42, 0.52, 0.68), vec3(0.5), cloud);
  vec3 sand = mix(vec3(0.10, 0.10, 0.09), vec3(0.42, 0.34, 0.22), beachK) * (0.8 + 0.4 * noise2(p * 3.0));
  vec3 lit = sand * (sunC * sun.y + skyC);
  if (shoreM < 0.0) { if (beachK < 0.5 || shoreM < -30.0) lit = vec3(0.10, 0.15, 0.03) * (sunC * sun.y + skyC); return mix(lit, skyBase(vec3(dir.x, 0.02, dir.z)), 1.0 - exp(-dist / 4000.0)); }
  // (Pixel footprints worked out by hand: neighbours' rays.)
  vec3 dx = normalize(fwd + right * (ndc.x + 2.0 / res.x) + up * ndc.y), dy = normalize(fwd + right * ndc.x + up * (ndc.y + 2.0 / res.y));
  vec2 gx = (cam + dx * (camY / max(-dx.y, 1e-4))).xz - p, gz = (cam + dy * (camY / max(-dy.y, 1e-4))).xz - p;
  vec3 v = -dir; float patchy = windPatches(p, t);
  float wind = windK * mix(0.10 + 0.75 * openK * patchy, 0.78 + 0.34 * patchy, smoothstep(0.6, 0.95, openK));
  wind *= mix(smoothstep(-2.0, 30.0 * openK + 2.0, shoreM) * 0.65 + 0.35, 1.0, smoothstep(0.6, 0.95, openK));
  Waves wv = openWaves(p, gx, gz, t, wind, mix(1.2, 26.0, saturate(openK * 1.2)));
  Surf sf = surfAt(p, shoreM, openK, beachK, t, wind);
  vec3 n = normalize(vec3(-wv.slope.x, 1.0, -wv.slope.y));
  float depth = bedDepth(shoreM) - sf.draw, pathM = min(max(depth, 0.0) / max(v.y, 0.08), 400.0);
  vec3 tn = pow(tint / 255.0, vec3(2.2)), sigma, dt; waterBody(tn, openK, peatK, sigma, dt); vec3 thr = exp(-sigma * pathM);
  vec3 under = lit * thr + dt * (sunC * sun.y * 0.12 + skyC * 0.35) * (1.0 - thr); under *= 1.0 + 0.35 * clamp(wv.lift, -0.6, 1.0) * saturate(wind);
  vec3 nf = nearFaces(n, v, wv.lost), rf = reflect(-v, nf); rf = normalize(vec3(rf.x, max(rf.y, 0.02), rf.z));
  float blur = saturate(sqrt(wv.lost + 0.25 * dot(n.xz, n.xz)) * 7.0);
  vec3 refl = mix(skyAt(rf), mix(skyBase(rf), skyC * 1.05, 0.25 + 0.35 * cloud), blur);
  float F = (0.02 + 0.98 * pow(1.0 - saturate(dot(nf, v)), 5.0)) * (1.0 - 0.6 * sf.face);
  vec3 col = mix(under, refl, F) + sunC * spec(n, v, 0.06 + sqrt(wv.lost) * 1.2);
  float foam = saturate(sf.foam + whiteHorses(p, wv.lift, t, wind, openK) * (1.0 - smoothstep(500.0, 1500.0, dist)));
  col = mix(col, 0.85 * (sunC * sun.y + skyC) * (0.72 + 0.4 * noise2(p * 3.1 + t * 0.1)), foam * 0.85);
  col = mix(lit * 0.72, col, smoothstep(0.0, 0.06 + 0.1 * noise2(p * 1.3), depth));
  return mix(col, skyBase(vec3(dir.x, 0.02, dir.z)), 1.0 - exp(-dist / 5000.0));
}
void main() { vec3 c = vec3(0); for (int k = 0; k < 4; k++) c += toned(shade(gl_FragCoord.xy + vec2(float(k & 1), float(k >> 1)) * 0.5 - 0.25)); o = vec4(c / 4.0, 1); }`;

(async () => {
  const views = JSON.parse(fs.readFileSync(process.argv[2], 'utf8')), out = process.argv[3];
  fs.mkdirSync(out, { recursive: true });
  const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const page = await browser.newPage();
  page.on('console', (m) => console.log(m.text()));
  const shots = await page.evaluate(({ src, views }) => {
    const c = document.createElement('canvas'), gl = c.getContext('webgl2', { preserveDrawingBuffer: true });
    const mk = (ty, s) => { const x = gl.createShader(ty); gl.shaderSource(x, s); gl.compileShader(x);
      if (!gl.getShaderParameter(x, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(x)); return x; };
    const p = gl.createProgram();
    gl.attachShader(p, mk(gl.VERTEX_SHADER, '#version 300 es\nvoid main() { vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); gl_Position = vec4(p * 2.0 - 1.0, 0, 1); }'));
    gl.attachShader(p, mk(gl.FRAGMENT_SHADER, src)); gl.linkProgram(p); gl.useProgram(p);
    const u = (n) => gl.getUniformLocation(p, n), r = {};
    for (const v of views) {
      const w = v.w || 960, h = v.h || 540; c.width = w; c.height = h; gl.viewport(0, 0, w, h);
      const ya = (v.yaw || 0) * Math.PI / 180, pi = (v.pitch || 0) * Math.PI / 180, ty = Math.tan((v.fov || 55) * Math.PI / 360);
      const f = [Math.cos(pi) * Math.cos(ya), Math.sin(pi), Math.cos(pi) * Math.sin(ya)], rt = [-Math.sin(ya), 0, Math.cos(ya)];
      const q = [rt[1] * f[2] - rt[2] * f[1], rt[2] * f[0] - rt[0] * f[2], rt[0] * f[1] - rt[1] * f[0]];
      gl.uniform3fv(u('fwd'), f); gl.uniform3fv(u('right'), rt.map((x) => x * ty * w / h)); gl.uniform3fv(u('up'), q.map((x) => x * ty));
      const s = v.sun || [-0.55, 0.62, -0.56], sl = Math.hypot(...s); gl.uniform3fv(u('sun'), s.map((x) => x / sl));
      gl.uniform3fv(u('tint'), v.tint || [47, 127, 154]); gl.uniform2f(u('res'), w, h);
      const f1 = { camY: v.cam, back: v.back, openK: v.open, beachK: v.beach, windK: v.wind, cloud: v.cloud || 0, peatK: v.peat || 0, t: v.t === undefined ? 20 : v.t };
      for (const k in f1) gl.uniform1f(u(k), f1[k]);
      gl.drawArrays(gl.TRIANGLES, 0, 3); gl.finish(); r[v.name] = c.toDataURL('image/png');
    }
    return r;
  }, { src, views });
  for (const n in shots) fs.writeFileSync(path.join(out, n + '.png'), Buffer.from(shots[n].split(',')[1], 'base64'));
  await browser.close();
})().catch((e) => { console.error(e.message); process.exit(1); });
