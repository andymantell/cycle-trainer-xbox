// The volumetric clouds over many frames, as the game builds them up
// (clouds_cs marching one pixel of each 2 x 2 a frame, clouds_tc_cs
// keeping a running average), in headless Chromium: to measure how much
// they flicker off the Xbox. For each view it runs `frames` frames and
// compares the last few with a still converged picture of the same
// clouds (the march averaged over 32 offsets).
//
//   node tools/clouds/temporal.js views.json out_dir [cloud_shape.hlsli]
//
// views.json: as preview.js, plus "frames" (60), "yawRate" (degrees a
// frame, 0: a still camera), "fresh" (the running average's share for a
// new march, as kFresh), "spread" (kSpread). Prints per view: flicker (mean
// change between consecutive frames beyond the reference's own) and error
// (mean distance from the reference), both in 0..255 of the toned picture,
// over the pixels with cloud; writes <name>-last.png, <name>-ref.png and
// <name>-diff.png (consecutive-frame change x 12).
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

const root = path.resolve(__dirname, '../..');
const shared = fs.readFileSync(process.argv[4] || path.join(root, 'game/d3d12/cloud_shape.hlsli'), 'utf8');
const prelude = `#version 300 es
precision highp float; precision highp int; precision highp sampler3D;
#define float2 vec2
#define float3 vec3
#define float4 vec4
#define int2 ivec2
#define lerp mix
#define frac fract
#define saturate(x) clamp(x, 0.0, 1.0)
#define static
`;

async function main() {
  const views = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
  const out = process.argv[3];
  fs.mkdirSync(out, { recursive: true });
  const cacheFile = path.join(out, 'noise-cache.json');
  const cache = fs.existsSync(cacheFile) ? fs.readFileSync(cacheFile, 'utf8') : null;
  const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const page = await browser.newPage();
  page.on('console', (m) => console.log('page:', m.text()));
  const result = await page.evaluate(async ({ prelude, shared, views, cache }) => {
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl2');
    if (!gl.getExtension('EXT_color_buffer_float')) throw new Error('no float targets');
    const vsSrc = `#version 300 es
      out vec2 uv; void main() { vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); uv = p; gl_Position = vec4(p * 2.0 - 1.0, 0, 1); }`;
    const prog = (fsSrc) => {
      const mk = (t, s) => { const o = gl.createShader(t); gl.shaderSource(o, s); gl.compileShader(o);
        if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(o)); return o; };
      const p = gl.createProgram(); gl.attachShader(p, mk(gl.VERTEX_SHADER, vsSrc)); gl.attachShader(p, mk(gl.FRAGMENT_SHADER, fsSrc)); gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p)); return p;
    };
    const stubs = `vec4 cloudShapeTex(vec3 u); vec4 cloudDetailTex(vec3 u); vec4 cloudMapTex(vec2 u);\n`;
    const none = `vec4 cloudShapeTex(vec3 u) { return vec4(0); } vec4 cloudDetailTex(vec3 u) { return vec4(0); } vec4 cloudMapTex(vec2 u) { return vec4(0); }`;
    const target = (w, h, fmt, type, fmt2) => { const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texImage2D(gl.TEXTURE_2D, 0, fmt, w, h, 0, fmt2 || gl.RGBA, type, null);
      for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      const fb = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0); return { t, fb, w, h }; };
    const bake3 = (n, fn) => {
      const p = prog(prelude + stubs + shared + `in vec2 uv; out vec4 o; uniform float z; uniform float n; ${none}
        void main() { vec3 u = vec3(floor(gl_FragCoord.xy) + 0.5, z + 0.5) / n; o = ${fn}(u); }`);
      const data = new Uint8Array(n * n * n * 4); const tg = target(n, n, gl.RGBA8, gl.UNSIGNED_BYTE);
      gl.viewport(0, 0, n, n); gl.useProgram(p); gl.uniform1f(gl.getUniformLocation(p, 'n'), n);
      for (let z = 0; z < n; z++) { gl.uniform1f(gl.getUniformLocation(p, 'z'), z); gl.drawArrays(gl.TRIANGLES, 0, 3);
        gl.readPixels(0, 0, n, n, gl.RGBA, gl.UNSIGNED_BYTE, data.subarray(z * n * n * 4, (z + 1) * n * n * 4)); }
      return data; };
    const b64 = (u8) => { let s = ''; for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000)); return btoa(s); };
    const unb64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
    let shape, detail, map;
    if (cache) { const c = JSON.parse(cache); shape = unb64(c.shape); detail = unb64(c.detail); map = unb64(c.map); }
    else {
      shape = bake3(128, 'cloudShapeVoxel'); detail = bake3(32, 'cloudDetailVoxel');
      const p = prog(prelude + stubs + shared + `in vec2 uv; out vec4 o; ${none}
        void main() { o = cloudMapTexel((floor(gl_FragCoord.xy) + 0.5) / 512.0); }`);
      const tg = target(512, 512, gl.RGBA8, gl.UNSIGNED_BYTE); gl.viewport(0, 0, 512, 512); gl.useProgram(p); gl.drawArrays(gl.TRIANGLES, 0, 3);
      map = new Uint8Array(512 * 512 * 4); gl.readPixels(0, 0, 512, 512, gl.RGBA, gl.UNSIGNED_BYTE, map);
    }
    const tex3 = (n, data) => { const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_3D, t);
      gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA8, n, n, n, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
      for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, k, gl.REPEAT);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR); return t; };
    const shapeT = tex3(128, shape), detailT = tex3(32, detail);
    const mapT = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, mapT);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 512, 512, 0, gl.RGBA, gl.UNSIGNED_BYTE, map);
    for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

    // clouds_cs: the march into the quarter picture (or, with refN > 0,
    // the converged march averaged over refN offsets into the half one).
    const march = prog(prelude + `uniform sampler3D shapeT, detailT; uniform sampler2D mapT;
      vec4 cloudShapeTex(vec3 u) { return textureLod(shapeT, u, 0.0); }
      vec4 cloudDetailTex(vec3 u) { return textureLod(detailT, u, 0.0); }
      vec4 cloudMapTex(vec2 u) { return textureLod(mapT, u, 0.0); }
      ` + shared + `
      out vec4 o;
      uniform vec3 fwd, right, up, sun, sunCol, ambTop, ambBase, cam; uniform vec4 look0, look1; uniform vec2 halfSz, block; uniform float frame, refN;
      vec3 skyAt(vec3 d) { float h = clamp(d.y, 0.0, 1.0);
        vec3 s = mix(vec3(0.62, 0.70, 0.80), vec3(0.16, 0.30, 0.66), pow(h, 0.45));
        float g = pow(max(dot(d, sun), 0.0), 8.0); return s + vec3(0.5, 0.45, 0.35) * g * 0.4; }
      vec4 one(vec2 px, vec3 dir, float jitter) {
        float depth; vec4 cl = cloudMarch(cam, dir, sun, sunCol, ambTop, ambBase, look0, look1, jitter, depth);
        float haze = 1.0 - exp(-depth / 20000.0);
        cl.rgb = mix(cl.rgb, skyAt(dir) * (1.0 - cl.a), haze); return cl; }
      void main() {
        vec2 px = refN > 0.0 ? floor(gl_FragCoord.xy) : floor(gl_FragCoord.xy) * 2.0 + block;
        if (px.x >= halfSz.x || px.y >= halfSz.y) { o = vec4(0, 0, 0, 1); return; }
        vec2 uv = (px + 0.5) / halfSz; vec2 ndc = vec2(uv.x * 2.0 - 1.0, uv.y * 2.0 - 1.0);
        vec3 dir = normalize(fwd + right * ndc.x + up * ndc.y);
        if (dir.y < 0.0) { o = vec4(0, 0, 0, 1); return; }
        float ign = fract(52.9829189 * fract(dot(px, vec2(0.06711056, 0.00583715))));
        if (refN > 0.0) { vec4 s = vec4(0); for (float k = 0.0; k < 64.0; k += 1.0) { if (k >= refN) break; s += one(px, dir, fract(ign + (k + 0.5) / refN)); } o = s / refN; return; }
        o = one(px, dir, fract(ign + floor(mod(frame, 64.0) / 4.0) * 0.618034));
      }`);
    // clouds_tc_cs, as GLSL.
    const tc = prog(prelude + `uniform sampler2D freshT, lastT; uniform vec3 fwd, right, up, pfwd, pright, pup; uniform vec2 halfSz, quarter, block; uniform float valid, kFresh, kSpread;
      out vec4 o;
      float lum3(vec3 v) { return dot(v, vec3(0.2126, 0.7152, 0.0722)); }
      vec4 squash(vec4 v) { return vec4(v.rgb / (1.0 + lum3(v.rgb)), v.a); }
      vec4 unsquash(vec4 v) { return vec4(v.rgb / max(1.0 - lum3(v.rgb), 1e-3), v.a); }
      vec4 lastAt(vec2 uv) {
        vec2 texel = 1.0 / halfSz; vec2 pos = uv * halfSz; vec2 t1 = floor(pos - 0.5) + 0.5; vec2 fr = pos - t1;
        vec2 w0 = fr * (-0.5 + fr * (1.0 - 0.5 * fr)); vec2 w1 = 1.0 + fr * fr * (-2.5 + 1.5 * fr);
        vec2 w2 = fr * (0.5 + fr * (2.0 - 1.5 * fr)); vec2 w3 = fr * fr * (-0.5 + 0.5 * fr); vec2 w12 = w1 + w2;
        vec2 t0 = (t1 - 1.0) * texel, t3 = (t1 + 2.0) * texel, t12 = (t1 + w2 / w12) * texel;
        float wa = w12.x * w0.y, wb = w0.x * w12.y, wc = w12.x * w12.y, wd = w3.x * w12.y, we = w12.x * w3.y;
        vec4 s = squash(textureLod(lastT, vec2(t12.x, t0.y), 0.0)) * wa + squash(textureLod(lastT, vec2(t0.x, t12.y), 0.0)) * wb +
                 squash(textureLod(lastT, t12, 0.0)) * wc + squash(textureLod(lastT, vec2(t3.x, t12.y), 0.0)) * wd + squash(textureLod(lastT, vec2(t12.x, t3.y), 0.0)) * we;
        return clamp(s / (wa + wb + wc + wd + we), 0.0, 1.0); }
      void main() {
        vec2 px = floor(gl_FragCoord.xy); vec2 uv = (px + 0.5) / halfSz; vec2 ndc = uv * 2.0 - 1.0;
        vec3 dir = normalize(fwd + right * ndc.x + up * ndc.y);
        ivec2 q = ivec2(px) >> 1; bool mine = all(equal(ivec2(px), q * 2 + ivec2(block)));
        vec4 now = squash(texelFetch(freshT, q, 0));
        vec2 fq = (px - block) / 2.0; vec4 near = squash(textureLod(freshT, (fq + 0.5) / quarter, 0.0));
        ivec2 qc = ivec2(round(fq)); vec4 m1 = vec4(0), m2 = vec4(0);
        for (int k = 0; k < 9; k++) { vec4 v = squash(texelFetch(freshT, clamp(qc + ivec2(k % 3 - 1, k / 3 - 1), ivec2(0), ivec2(quarter) - 1), 0)); m1 += v; m2 += v * v; }
        m1 /= 9.0; vec4 sigma = sqrt(max(m2 / 9.0 - m1 * m1, 0.0));
        float z = dot(dir, pfwd);
        vec2 pndc = vec2(dot(dir, pright) / (dot(pright, pright) * z), dot(dir, pup) / (dot(pup, pup) * z));
        vec2 puv = pndc * 0.5 + 0.5;
        bool have = valid > 0.5 && z > 0.0 && all(greaterThan(puv, vec2(0))) && all(lessThan(puv, vec2(1)));
        vec4 r;
        if (!have) r = mine ? now : near;
        else { vec4 prev = clamp(lastAt(puv), m1 - kSpread * sigma - 0.002, m1 + kSpread * sigma + 0.002); r = mine ? mix(prev, now, kFresh) : prev; }
        o = unsquash(r); }`);
    // The toned picture (sky behind), to measure in.
    const tone = prog(prelude + `uniform sampler2D picT; uniform vec3 fwd, right, up, sun; uniform vec2 halfSz; out vec4 o;
      vec3 skyAt(vec3 d) { float h = clamp(d.y, 0.0, 1.0); vec3 s = mix(vec3(0.62, 0.70, 0.80), vec3(0.16, 0.30, 0.66), pow(h, 0.45));
        float g = pow(max(dot(d, sun), 0.0), 8.0); return s + vec3(0.5, 0.45, 0.35) * g * 0.4; }
      vec3 toned(vec3 c) { vec3 y = max(c, 0.0) / (max(c, 0.0) + 0.75) * 1.6; vec3 over = max(y - 0.8, 0.0);
        y = min(y, vec3(0.8)) + 0.2 * (1.0 - exp(-over / 0.2)); return pow(y, vec3(1.0 / 2.2)); }
      void main() { vec2 uv = floor(gl_FragCoord.xy) / halfSz + 0.5 / halfSz; vec3 dir = normalize(fwd + right * (uv.x * 2.0 - 1.0) + up * (uv.y * 2.0 - 1.0));
        vec4 c = texelFetch(picT, ivec2(gl_FragCoord.xy), 0);
        if (dir.y < 0.0) { o = vec4(0.2, 0.24, 0.16, 0.0); return; }
        o = vec4(toned(skyAt(dir) * c.a + c.rgb), 1.0 - c.a); }`);
    const res = {};
    for (const v of views) {
      const W = v.w || 480, H = v.h || 270, QW = (W + 1) >> 1, QH = (H + 1) >> 1;
      const fresh = target(QW, QH, gl.RGBA16F, gl.HALF_FLOAT), pics = [target(W, H, gl.RGBA16F, gl.HALF_FLOAT), target(W, H, gl.RGBA16F, gl.HALF_FLOAT)];
      const ref = target(W, H, gl.RGBA16F, gl.HALF_FLOAT), toneT = target(W, H, gl.RGBA8, gl.UNSIGNED_BYTE);
      const ty = Math.tan((v.fov || 60) * Math.PI / 360), tx = ty * W / H;
      const camAt = (f) => { const yaw = ((v.yaw || 0) + (v.yawRate || 0) * f) * Math.PI / 180, pitch = (v.pitch || 10) * Math.PI / 180;
        const fw = [Math.cos(pitch) * Math.cos(yaw), Math.sin(pitch), Math.cos(pitch) * Math.sin(yaw)];
        const r0 = [-Math.sin(yaw), 0, Math.cos(yaw)];
        const upv = [r0[1] * fw[2] - r0[2] * fw[1], r0[2] * fw[0] - r0[0] * fw[2], r0[0] * fw[1] - r0[1] * fw[0]];
        return { fw, r: r0.map((x) => x * tx), u: upv.map((x) => x * ty) }; };
      const s = v.sun, sl = Math.hypot(...s), sun = s.map((x) => x / sl);
      const setMarch = (c, f, refN, block) => { gl.useProgram(march); const u = (n) => gl.getUniformLocation(march, n);
        gl.uniform3fv(u('fwd'), c.fw); gl.uniform3fv(u('right'), c.r); gl.uniform3fv(u('up'), c.u);
        gl.uniform3fv(u('sun'), sun); gl.uniform3fv(u('sunCol'), v.sunCol || [1.55, 1.32, 1.05]);
        gl.uniform3fv(u('ambTop'), v.ambTop || [0.30, 0.40, 0.58]); gl.uniform3fv(u('ambBase'), v.ambBase || [0.16, 0.19, 0.24]);
        gl.uniform3fv(u('cam'), [0, 0, 0]); gl.uniform4fv(u('look0'), v.look0); gl.uniform4fv(u('look1'), v.look1);
        gl.uniform2fv(u('halfSz'), [W, H]); gl.uniform2fv(u('block'), block); gl.uniform1f(u('frame'), f); gl.uniform1f(u('refN'), refN);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, shapeT); gl.uniform1i(u('shapeT'), 0);
        gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_3D, detailT); gl.uniform1i(u('detailT'), 1);
        gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, mapT); gl.uniform1i(u('mapT'), 2); };
      const toned = (src, c) => { gl.bindFramebuffer(gl.FRAMEBUFFER, toneT.fb); gl.viewport(0, 0, W, H); gl.useProgram(tone);
        const u = (n) => gl.getUniformLocation(tone, n);
        gl.uniform3fv(u('fwd'), c.fw); gl.uniform3fv(u('right'), c.r); gl.uniform3fv(u('up'), c.u); gl.uniform3fv(u('sun'), sun); gl.uniform2fv(u('halfSz'), [W, H]);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, src.t); gl.uniform1i(u('picT'), 0); gl.drawArrays(gl.TRIANGLES, 0, 3);
        const d = new Uint8Array(W * H * 4); gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, d); return d; };
      const order = [[0, 0], [1, 1], [1, 0], [0, 1]];
      const N = v.frames || 60, keep = 4, last = [], refs = [];
      let at = 0, prev = null; const t0 = performance.now(); let steps = 0;
      for (let f = 0; f < N; f++) {
        const c = camAt(f), block = order[f % 4];
        gl.bindFramebuffer(gl.FRAMEBUFFER, fresh.fb); gl.viewport(0, 0, QW, QH); setMarch(c, f, 0, block); gl.drawArrays(gl.TRIANGLES, 0, 3);
        const next = 1 - at; gl.bindFramebuffer(gl.FRAMEBUFFER, pics[next].fb); gl.viewport(0, 0, W, H); gl.useProgram(tc);
        const u = (n) => gl.getUniformLocation(tc, n);
        gl.uniform3fv(u('fwd'), c.fw); gl.uniform3fv(u('right'), c.r); gl.uniform3fv(u('up'), c.u);
        const p = prev || c; gl.uniform3fv(u('pfwd'), p.fw); gl.uniform3fv(u('pright'), p.r); gl.uniform3fv(u('pup'), p.u);
        gl.uniform2fv(u('halfSz'), [W, H]); gl.uniform2fv(u('quarter'), [QW, QH]); gl.uniform2fv(u('block'), block);
        gl.uniform1f(u('valid'), prev ? 1 : 0); gl.uniform1f(u('kFresh'), v.fresh ?? 0.15); gl.uniform1f(u('kSpread'), v.spread ?? 1.25);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, fresh.t); gl.uniform1i(u('freshT'), 0);
        gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, pics[at].t); gl.uniform1i(u('lastT'), 1);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        at = next; prev = c;
        if (f >= N - keep) {
          last.push(toned(pics[at], c));
          gl.bindFramebuffer(gl.FRAMEBUFFER, ref.fb); gl.viewport(0, 0, W, H); setMarch(c, f, v.refN || 32, [0, 0]); gl.drawArrays(gl.TRIANGLES, 0, 3);
          refs.push(toned(ref, c));
        }
      }
      const secs = (performance.now() - t0) / 1000;
      // Metrics over pixels with cloud (the reference's alpha channel holds its cover).
      let fl = 0, er = 0, n = 0;
      for (let i = 0; i < W * H; i++) {
        if (refs[keep - 1][i * 4 + 3] < 13) continue;
        n++;
        for (let ch = 0; ch < 3; ch++) {
          const k = i * 4 + ch;
          er += Math.abs(last[keep - 1][k] - refs[keep - 1][k]) / 3;
          for (let j = 1; j < keep; j++) fl += Math.abs((last[j][k] - last[j - 1][k]) - (refs[j][k] - refs[j - 1][k])) / 3 / (keep - 1);
        }
      }
      const png = (d) => { const c2 = document.createElement('canvas'); c2.width = W; c2.height = H; const x = c2.getContext('2d'); const im = x.createImageData(W, H);
        for (let y = 0; y < H; y++) for (let xx = 0; xx < W * 4; xx++) im.data[y * W * 4 + xx] = (xx & 3) == 3 ? 255 : d[(H - 1 - y) * W * 4 + xx];
        x.putImageData(im, 0, 0); return c2.toDataURL('image/png'); };
      const diff = new Uint8Array(W * H * 4);
      for (let i = 0; i < diff.length; i++) diff[i] = Math.min(255, Math.abs(last[keep - 1][i] - last[keep - 2][i]) * 12);
      res[v.name] = { flicker: fl / Math.max(n, 1), error: er / Math.max(n, 1), cloudPx: n, secs,
        last: png(last[keep - 1]), ref: png(refs[keep - 1]), diff: png(diff) };
    }
    return { res, cache: cache ? null : JSON.stringify({ shape: b64(shape), detail: b64(detail), map: b64(map) }) };
  }, { prelude, shared, views, cache });
  if (result.cache) fs.writeFileSync(cacheFile, result.cache);
  for (const [name, r] of Object.entries(result.res)) {
    console.log(`${name}: flicker ${r.flicker.toFixed(2)}  error ${r.error.toFixed(2)}  (${r.cloudPx} cloud px, ${r.secs.toFixed(1)} s)`);
    for (const k of ['last', 'ref', 'diff']) fs.writeFileSync(path.join(out, `${name}-${k}.png`), Buffer.from(r[k].split(',')[1], 'base64'));
  }
  await browser.close();
}
main().catch((e) => { console.error(e.message || e); process.exit(1); });
