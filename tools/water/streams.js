// Renders a stream worked out by game/core/stream_sim.cpp, with the look
// of game/d3d12/stream_water.hlsli, in headless Chromium: to tune both
// without a Windows build or the Xbox. The land and stones are the game's
// own shapes under plain made-up colours, the sky a plain one.
//
//   node tools/water/streams.js scene.bin out_dir view [first [count [width]]]
//
// scene.bin: tools/water/dump_stream.cpp's. view: "chase" (the riding
// camera, behind and over the rider), "eye" (first person), "low" (stood
// beside the water), "top". Pictures: out_dir/<view>-NNN.jpg.
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');
const [bin, out, view = 'chase', first = '0', count = '1', width = '1280'] = process.argv.slice(2);
const look = fs.readFileSync(path.resolve(__dirname, '../../game/d3d12/stream_water.hlsli'), 'utf8');

function page(b64, look, W, H) {
  const raw = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
  const dv = new DataView(raw.buffer);
  let o = 0;
  const i32 = () => ((o += 4), dv.getInt32(o - 4, true));
  const f32 = (n) => { const a = new Float32Array(raw.buffer.slice(o, o + n * 4)); o += n * 4; return a; };
  const G = i32(), head = f32(8), land = f32(G * G), ns = i32(), stones = f32(ns * 3), tint = f32(3), F = i32();
  const frames = [];
  for (let k = 0; k < F; k++) {
    const r = f32(5), nv = i32(), ni = i32();
    frames.push({ r, nv, ni, v: raw.slice(o, o + nv * 36), x: raw.slice(o + nv * 36, o + nv * 36 + ni * 4) });
    o += nv * 36 + ni * 4;
  }
  const cv = document.createElement('canvas');
  cv.width = W, cv.height = H;
  const gl = cv.getContext('webgl2', { preserveDrawingBuffer: true, antialias: false });
  gl.getExtension('EXT_color_buffer_float');
  const lib = `#version 300 es
precision highp float; precision highp int;
#define float2 vec2
#define float3 vec3
#define float4 vec4
#define lerp mix
#define frac fract
#define saturate(x) clamp(x, 0.0, 1.0)
float hash21(vec2 q) { vec3 p3 = fract(vec3(q.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
float noise2(vec2 q) { vec2 i = floor(q), f = fract(q); vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash21(i), hash21(i + vec2(1, 0)), u.x), mix(hash21(i + vec2(0, 1)), hash21(i + vec2(1, 1)), u.x), u.y); }
const vec3 sun = vec3(0.45, 0.72, 0.53); const vec3 sunC = vec3(1.5, 1.35, 1.12), skyC = vec3(0.40, 0.48, 0.60);
vec3 skyAt(vec3 d) { float h = max(d.y, 0.0); vec3 s = mix(vec3(0.72, 0.78, 0.84), vec3(0.18, 0.32, 0.62), pow(h, 0.5));
  float c = smoothstep(0.45, 0.7, 0.6 * noise2(d.xz / (h + 0.2) * 1.5) + 0.4 * noise2(d.xz / (h + 0.2) * 4.0)); s = mix(s, vec3(0.95), 0.7 * c);
  float bank = 0.35 + 0.25 * noise2(vec2(atan(d.z, d.x) * 6.0, 2.0)); return mix(vec3(0.07, 0.09, 0.03), s, smoothstep(bank - 0.08, bank + 0.08, d.y)); }
vec3 toned(vec3 c) { vec3 y = c / (c + 0.75) * 1.6; return pow(min(y, vec3(1)), vec3(1.0 / 2.2)); }
`;
  const prog = (vs, fs) => {
    const p = gl.createProgram();
    for (const [t, s] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
      const h = gl.createShader(t);
      gl.shaderSource(h, s), gl.compileShader(h);
      if (!gl.getShaderParameter(h, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(h));
      gl.attachShader(p, h);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    return p;
  };
  const solid = prog(`#version 300 es
layout(location=0) in vec3 a; layout(location=1) in float k; uniform mat4 vp; out vec3 w; out float kind; void main() { w = a; kind = k; gl_Position = vp * vec4(a, 1); }`,
    lib + `in vec3 w; in float kind; uniform vec3 eye; layout(location=0) out vec4 o; layout(location=1) out vec4 z;
void main() { vec3 n = normalize(cross(dFdx(w), dFdy(w))); if (n.y < 0.0) n = -n;
  vec3 c = kind > 0.5 ? mix(vec3(0.16, 0.15, 0.13), vec3(0.34, 0.33, 0.29), noise2(w.xz * 6.0 + w.y * 5.0)) : mix(vec3(0.10, 0.13, 0.035), vec3(0.22, 0.20, 0.08), noise2(w.xz * 1.3));
  if (kind < 0.5) { float peb = noise2(w.xz * 9.0) * 0.6 + noise2(w.xz * 21.0) * 0.4; c = mix(c, mix(vec3(0.10, 0.08, 0.05), vec3(0.36, 0.31, 0.23), peb), 0.55); }
  else c = mix(c, vec3(0.08, 0.13, 0.03), 0.6 * smoothstep(0.75, 0.95, n.y) * noise2(w.xz * 4.0));
  c *= 0.75 + 0.5 * noise2(w.xz * 40.0);
  o = vec4(c * (sunC * max(dot(n, sun), 0.0) + skyC * (0.5 + 0.5 * n.y)), 1); z = vec4(length(w - eye), 0, 0, 1); }`);
  const water = prog(`#version 300 es
layout(location=0) in vec3 a; layout(location=1) in vec3 nn; layout(location=2) in vec2 f; uniform mat4 vp; out vec3 w; out vec3 nrm; out vec2 flow; void main() { w = a; nrm = nn; flow = f; gl_Position = vp * vec4(a, 1); }`,
    lib + look + `in vec3 w; in vec3 nrm; in vec2 flow; uniform vec3 eye, tint; uniform float t; uniform sampler2D below, far; uniform vec2 res; out vec4 o;
void main() { vec2 uv0 = gl_FragCoord.xy / res; float dist = length(w - eye); vec3 v = (eye - w) / dist; float behind = texture(far, uv0).x; if (behind < dist - 0.02) discard;
  vec2 rip = streamSlope(w.xz, flow, t, dist); vec3 n = normalize(vec3(-nrm.x - rip.x, 1.0, -nrm.z - rip.y));
  float depth = max(behind - dist, 0.0) * max(v.y, 0.08);
  vec2 uvR = uv0 + vec2(n.x, n.z) * streamBend(depth, dist); float bR = texture(far, uvR).x; if (bR < dist) { uvR = uv0; bR = behind; }
  vec3 bed = texture(below, uvR).rgb; float pathM = min(max(bR - dist, 0.0), 400.0); vec3 tl = pow(tint, vec3(2.2));
  float air = streamAir(w.xz, length(flow)); vec3 deep = tl * (sunC * sun.y * 0.12 + skyC * 0.35); vec3 under = streamBody(bed, deep, pathM, 0.3, air, 0.85 * (sunC * sun.y + skyC));
  vec3 r = reflect(-v, normalize(mix(n, vec3(0, 1, 0), 0.25))); r.y = max(r.y, 0.02); vec3 sky = skyAt(normalize(r));
  float Fr = 0.02 + 0.98 * pow(1.0 - clamp(dot(n, v), 0.0, 1.0), 5.0); vec3 h = normalize(v + sun); float ndh = max(dot(n, h), 0.0);
  vec3 c = mix(under, sky, Fr) + sunC * pow(ndh, 900.0) * 6.0;
  float fo = streamFroth(w.xz, flow, saturate(nrm.y - 2.0 + 0.8 * air), t, dist); c = mix(c, 0.85 * (sunC * sun.y + skyC), fo * 0.85);
  float lap = 0.06 + 0.1 * noise2(w.xz * 1.3); c = mix(texture(below, uv0).rgb * 0.72, c, smoothstep(0.0, lap, depth)); o = vec4(toned(c), 1); }`);
  const show = prog(`#version 300 es
void main() { gl_Position = vec4(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0, 0, 1); }`,
    lib + `uniform sampler2D below; uniform vec2 res; out vec4 o; void main() { o = vec4(toned(texture(below, gl_FragCoord.xy / res).rgb), 1); }`);
  // The land and stones, one buffer.
  const tris = [], g = head[2];
  for (let z = 0; z + 1 < G; z++) for (let x = 0; x + 1 < G; x++) {
    const P = (a, b) => [head[0] + (x + a) * g, land[(z + b) * G + x + a], head[1] + (z + b) * g, 0];
    tris.push(...P(0, 0), ...P(0, 1), ...P(1, 1), ...P(0, 0), ...P(1, 1), ...P(1, 0));
  }
  const all = new Float32Array(tris.length + ns * 4);
  all.set(tris);
  for (let i = 0; i < ns; i++) all.set([stones[i * 3], stones[i * 3 + 1], stones[i * 3 + 2], 1], tris.length + i * 4);
  const sv = gl.createVertexArray(), sb = gl.createBuffer();
  gl.bindVertexArray(sv), gl.bindBuffer(gl.ARRAY_BUFFER, sb), gl.bufferData(gl.ARRAY_BUFFER, all, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0), gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 16, 0), gl.enableVertexAttribArray(1), gl.vertexAttribPointer(1, 1, gl.FLOAT, false, 16, 12);
  const wv = gl.createVertexArray(), wb = gl.createBuffer(), wi = gl.createBuffer();
  gl.bindVertexArray(wv), gl.bindBuffer(gl.ARRAY_BUFFER, wb), gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, wi);
  gl.enableVertexAttribArray(0), gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 36, 0), gl.enableVertexAttribArray(1), gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 36, 16), gl.enableVertexAttribArray(2), gl.vertexAttribPointer(2, 2, gl.HALF_FLOAT, false, 36, 32);
  const tex = (fmt) => { const x = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, x), gl.texStorage2D(gl.TEXTURE_2D, 1, fmt, W, H);
    for (const q of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, q, gl.NEAREST); return x; };
  const below = tex(gl.RGBA16F), far = tex(gl.RGBA32F), fb = gl.createFramebuffer(), rb = gl.createRenderbuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fb), gl.bindRenderbuffer(gl.RENDERBUFFER, rb), gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT32F, W, H);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, below, 0), gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, far, 0);
  gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, rb), gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
  let had = '';
  window.draw = (k, view, fps) => {
    const fr = frames[Math.min(k, F - 1)], r = fr.r, U = (p, n) => gl.getUniformLocation(p, n);
    const wx = new Float32Array(fr.v.buffer, 0, 3), mid = [head[0] + G * g / 2, 0, head[1] + G * g / 2];
    let eye, at, fov = 60;
    if (view === 'chase') eye = [r[0] - r[3] * 5.5, r[1] + 2.6, r[2] - r[4] * 5.5], at = [r[0] + r[3] * 5, r[1] + 0.4, r[2] + r[4] * 5];
    else if (view === 'eye') eye = [r[0], r[1] + 1.6, r[2]], at = [r[0] + r[3] * 7, r[1] - 0.6, r[2] + r[4] * 7];
    else if (view === 'side') eye = [r[0], r[1] + 1.6, r[2]], at = [r[0] + r[3] * 2 - r[4] * 7, r[1] - 3.2, r[2] + r[4] * 2 + r[3] * 7];
    else if (view === 'low') {
      const V = new Float32Array(fr.v.buffer); let b = 1e9, q = [0, 0, 0];
      for (let i = 0; i < fr.nv; i++) { const d = Math.hypot(V[i * 9] - mid[0], V[i * 9 + 2] - mid[2] - 6); if (d < b) b = d, q = [V[i * 9], V[i * 9 + 1], V[i * 9 + 2]]; }
      let b2 = 1e9, q2 = q; for (let i = 0; i < fr.nv; i++) { const d = Math.abs(Math.hypot(V[i * 9] - q[0], V[i * 9 + 2] - q[2]) - 6) + (V[i * 9 + 1] < q[1] ? 3 : 0); if (d < b2) b2 = d, q2 = [V[i * 9], V[i * 9 + 1], V[i * 9 + 2]]; }
      eye = [q[0], q[1] + 1.6, q[2]], at = [q2[0], q2[1], q2[2]];
    } else eye = [mid[0], wx[1] + 24, mid[2] + 0.1], at = [mid[0], wx[1], mid[2]];
    const sub = (a, b) => a.map((x, i) => x - b[i]), cr = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], nm = (a) => { const l = Math.hypot(...a); return a.map((x) => x / l); }, dt = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const zf = nm(sub(eye, at)), xr = nm(cr([0, 1, 0], zf)), yu = cr(zf, xr), f = 1 / Math.tan(fov * Math.PI / 360), n0 = 0.1, f0 = 300, V = [xr[0], yu[0], zf[0], 0, xr[1], yu[1], zf[1], 0, xr[2], yu[2], zf[2], 0, -dt(xr, eye), -dt(yu, eye), -dt(zf, eye), 1], P = [f * H / W, 0, 0, 0, 0, f, 0, 0, 0, 0, (f0 + n0) / (n0 - f0), -1, 0, 0, 2 * f0 * n0 / (n0 - f0), 0];
    const vp = new Float32Array(16);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) { let s = 0; for (let q = 0; q < 4; q++) s += P[q * 4 + j] * V[i * 4 + q]; vp[i * 4 + j] = s; }
    gl.viewport(0, 0, W, H);
    const key = eye.join() + at.join();
    if (key !== had) {  // (a camera that stays put sees the same land)
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb), gl.enable(gl.DEPTH_TEST);
      gl.clearBufferfv(gl.COLOR, 0, [0.6, 0.68, 0.76, 1]), gl.clearBufferfv(gl.COLOR, 1, [1e4, 0, 0, 1]), gl.clearBufferfv(gl.DEPTH, 0, [1]);
      gl.useProgram(solid), gl.uniformMatrix4fv(U(solid, 'vp'), false, vp), gl.uniform3fv(U(solid, 'eye'), eye), gl.bindVertexArray(sv), gl.drawArrays(gl.TRIANGLES, 0, all.length / 4);
      had = key;
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null), gl.disable(gl.DEPTH_TEST);
    gl.activeTexture(gl.TEXTURE0), gl.bindTexture(gl.TEXTURE_2D, below), gl.activeTexture(gl.TEXTURE1), gl.bindTexture(gl.TEXTURE_2D, far);
    gl.useProgram(show), gl.uniform1i(U(show, 'below'), 0), gl.uniform2f(U(show, 'res'), W, H), gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.useProgram(water), gl.bindVertexArray(wv), gl.bindBuffer(gl.ARRAY_BUFFER, wb), gl.bufferData(gl.ARRAY_BUFFER, fr.v, gl.DYNAMIC_DRAW), gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, fr.x, gl.DYNAMIC_DRAW);
    gl.uniformMatrix4fv(U(water, 'vp'), false, vp), gl.uniform3fv(U(water, 'eye'), eye), gl.uniform3fv(U(water, 'tint'), tint), gl.uniform1f(U(water, 't'), 20 + k / fps), gl.uniform2f(U(water, 'res'), W, H), gl.uniform1i(U(water, 'below'), 0), gl.uniform1i(U(water, 'far'), 1);
    gl.drawElements(gl.TRIANGLES, fr.ni, gl.UNSIGNED_INT, 0);
    return cv.toDataURL('image/jpeg', 0.92);
  };
}

(async () => {
  const W = Number(width), H = Math.round(W * 9 / 16);
  const b = await chromium.launch();
  const p = await b.newPage();
  await p.evaluate(`(${page.toString()})(${JSON.stringify(fs.readFileSync(bin).toString('base64'))}, ${JSON.stringify(look)}, ${W}, ${H})`);
  fs.mkdirSync(out, { recursive: true });
  for (let k = Number(first); k < Number(first) + Number(count); k++) {
    const u = await p.evaluate(([k, v]) => window.draw(k, v, 30), [k, view]);
    fs.writeFileSync(path.join(out, `${view}-${String(k).padStart(3, '0')}.jpg`), Buffer.from(u.split(',')[1], 'base64'));
  }
  await b.close();
})();
