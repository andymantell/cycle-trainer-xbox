// Renders the volumetric clouds (game/d3d12/cloud_shape.hlsli) in headless
// Chromium (WebGL2), to tune their look without a Windows build or the
// Xbox. The shared shader code is HLSL written to also compile as GLSL
// with a few #defines. Baked noise is cached next to the output.
//
//   node tools/clouds/preview.js views.json out_dir
//
// views.json: [{"name": "fair", "look0": [cover, base, top, sigma],
//   "look1": [baseDark, rain, windX, windZ], "sun": [x, y, z] (towards it),
//   "sunCol": [r, g, b], "yaw": deg, "pitch": deg, "fov": deg (vertical),
//   "front": [way x, way z, leading edge, depth], "storm": [cover, base, top, sigma],
//   "stormRain": 0..1 (a front, cloud_shape.hlsli CloudSky), "land": 1 (hills under it), "beams": 1 (sunbeams through the gaps),
//   "w": 640, "h": 360, "frames": 6}, ...]
// Writes out_dir/<name>.png for each. (Playwright's Chromium, SwiftShader.)
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

const root = path.resolve(__dirname, '../..');
const shared = fs.readFileSync(path.join(root, 'game/d3d12/cloud_shape.hlsli'), 'utf8');
const prelude = `#version 300 es
precision highp float; precision highp int; precision highp sampler3D;
#define float2 vec2
#define float3 vec3
#define float4 vec4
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
    const gl = canvas.getContext('webgl2', { preserveDrawingBuffer: true });
    const vsSrc = `#version 300 es
      out vec2 uv; void main() { vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); uv = p; gl_Position = vec4(p * 2.0 - 1.0, 0, 1); }`;
    const prog = (fsSrc) => {
      const mk = (t, s) => { const o = gl.createShader(t); gl.shaderSource(o, s); gl.compileShader(o);
        if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(o) + '\n' + s.split('\n').map((l, i) => (i + 1) + ': ' + l).join('\n').slice(0, 200)); return o; };
      const p = gl.createProgram(); gl.attachShader(p, mk(gl.VERTEX_SHADER, vsSrc)); gl.attachShader(p, mk(gl.FRAGMENT_SHADER, fsSrc)); gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p)); return p;
    };
    const stubs = `vec4 cloudShapeTex(vec3 u); vec4 cloudDetailTex(vec3 u); vec4 cloudMapTex(vec2 u);\n`;
    // Bakers.
    const bake3 = (n, fn) => {
      const p = prog(prelude + stubs + shared + `
        in vec2 uv; out vec4 o; uniform float z; uniform float n;
        vec4 cloudShapeTex(vec3 u) { return vec4(0); } vec4 cloudDetailTex(vec3 u) { return vec4(0); } vec4 cloudMapTex(vec2 u) { return vec4(0); }
        void main() { vec3 u = vec3(floor(gl_FragCoord.xy) + 0.5, z + 0.5) / n; o = ${fn}(u); }`);
      const data = new Uint8Array(n * n * n * 4);
      const tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, n, n, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      const fb = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      gl.viewport(0, 0, n, n); gl.useProgram(p); gl.uniform1f(gl.getUniformLocation(p, 'n'), n);
      for (let z = 0; z < n; z++) {
        gl.uniform1f(gl.getUniformLocation(p, 'z'), z); gl.drawArrays(gl.TRIANGLES, 0, 3);
        gl.readPixels(0, 0, n, n, gl.RGBA, gl.UNSIGNED_BYTE, data.subarray(z * n * n * 4, (z + 1) * n * n * 4));
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null); return data;
    };
    const b64 = (u8) => { let s = ''; for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000)); return btoa(s); };
    const unb64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
    let shape, detail, map;
    if (cache) { const c = JSON.parse(cache); shape = unb64(c.shape); detail = unb64(c.detail); map = unb64(c.map); }
    else {
      const t0 = performance.now();
      shape = bake3(128, 'cloudShapeVoxel'); detail = bake3(32, 'cloudDetailVoxel');
      // The map: one slice of 512^2 (z unused).
      const p = prog(prelude + stubs + shared + `
        in vec2 uv; out vec4 o;
        vec4 cloudShapeTex(vec3 u) { return vec4(0); } vec4 cloudDetailTex(vec3 u) { return vec4(0); } vec4 cloudMapTex(vec2 u) { return vec4(0); }
        void main() { o = cloudMapTexel((floor(gl_FragCoord.xy) + 0.5) / 512.0); }`);
      const tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 512, 512, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      const fb = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      gl.viewport(0, 0, 512, 512); gl.useProgram(p); gl.drawArrays(gl.TRIANGLES, 0, 3);
      map = new Uint8Array(512 * 512 * 4); gl.readPixels(0, 0, 512, 512, gl.RGBA, gl.UNSIGNED_BYTE, map);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      console.log('baked noise in ' + ((performance.now() - t0) / 1000).toFixed(1) + ' s');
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

    const march = prog(prelude + `uniform sampler3D shapeT, detailT; uniform sampler2D mapT;
      vec4 cloudShapeTex(vec3 u) { return textureLod(shapeT, u, 0.0); }
      vec4 cloudDetailTex(vec3 u) { return textureLod(detailT, u, 0.0); }
      vec4 cloudMapTex(vec2 u) { return textureLod(mapT, u, 0.0); }
      ` + shared + `
      in vec2 uv; out vec4 o;
      uniform vec3 fwd, right, up, sun, sunCol, ambTop, ambBase, cam; uniform vec4 look0, look1, storm, front; uniform float stormRain, land, beams; uniform float frame, frames, dbg, hazeK, mistM, veilK;
      vec3 toned(vec3 c) { vec3 y = max(c, 0.0) / (max(c, 0.0) + 0.75) * 1.6; vec3 over = max(y - 0.8, 0.0);
        y = min(y, vec3(0.8)) + 0.2 * (1.0 - exp(-over / 0.2)); return pow(y, vec3(1.0 / 2.2)); }
      vec3 skyAt(vec3 d) { float h = clamp(d.y, 0.0, 1.0);
        vec3 s = mix(vec3(0.62, 0.70, 0.80), vec3(0.16, 0.30, 0.66), pow(h, 0.45));
        float g = pow(max(dot(d, sun), 0.0), 8.0); return s + vec3(0.5, 0.45, 0.35) * g * 0.4; }
      CloudSky theSky() { CloudSky k; k.look0 = look0; k.look1 = look1; k.storm = storm; k.front = front; k.at = cam.xz; k.stormRain = stormRain; return k; }
      float hillAt(vec2 p) {  // low hills to stand the weather over (land 1)
        float d = length(p - cam.xz); vec2 q = p / 5200.0;
        return -30.0 + (110.0 + sin(q.x * 2.1 - 1.3) * cos(q.y * 1.7) * 150.0 + sin(q.x * 5.3) * sin(q.y * 4.1 + 2.0) * 50.0) * smoothstep(400.0, 4000.0, d); }
      void main() {
        CloudSky sky_ = theSky();
        vec2 ndc = uv * 2.0 - 1.0; vec3 dir = normalize(fwd + right * ndc.x + up * ndc.y);
        if (dbg > 0.0) {  // the sun's optical depth at the first cloud along the ray (red), its density (green)
          float t0 = look0.y / max(dir.y, 0.01); vec3 r = vec3(0);
          for (int k = 0; k < 400; k++) { vec3 p = cam + dir * (t0 + float(k) * 20.0); vec2 cv = cloudCoverAt(p.xz, look0, look1);
            float d = cloudDensityAt(p, look0, look1, cv, 1.0); if (d > 0.0) { r = vec3(cloudSunDepth(p, sun, sky_) / dbg, d, 0); break; } }
          o = vec4(r, 1); return; }
        vec3 sky = skyAt(dir); float seen = 65000.0;
        float lum = dot(sky, vec3(0.2126, 0.7152, 0.0722));
        sky = mix(sky, vec3(lum) * vec3(0.93, 0.97, 1.0) * (1.0 - 0.3 * look0.x), clamp(look0.x - 0.3, 0.0, 1.0) * 0.85);
        vec3 acc = vec3(0); float accT = 0.0;
        for (float f = 0.0; f < 16.0; f += 1.0) { if (f >= frames) break;
          float jit = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))) + f * 0.618034);
          float dep; vec4 c = cloudMarch(cam, dir, sun, sunCol, ambTop, ambBase, sky_, jit, dep);
          // Haze over far cloud.
          float haze = 1.0 - exp(-dep * hazeK / 20000.0);
          c.rgb = mix(c.rgb, mix(sky, ambTop * 0.3, look1.y * cloudRainNear(dep * length(dir.xz))) * (1.0 - c.a), haze);
          vec4 rc = front.w > 0.0 ? cloudShafts(cam, dir, 25000.0, sun, sunCol, ambTop, sky_, jit) : cloudRainCurtains(cam, dir, ambBase, look0, look1, jit);
          acc += front.w > 0.0 ? c.rgb * rc.a + rc.rgb : c.rgb + c.a * rc.rgb; accT += c.a * rc.a; }
        acc /= frames; accT /= frames;
        float fade = front.w > 0.0 ? 1.0 : smoothstep(0.0, 0.03, dir.y);
        vec3 col = sky * mix(1.0, accT, fade) + acc * fade;
        if (mistM > 0.0) {  // the game's low mist veil (sky_ps), camera under its floor, 60 m deep
          float bb = max(dir.y, 0.0) * 4000.0 / 60.0; float mean = bb > 1e-3 ? (1.0 - exp(-bb)) / bb : 1.0;
          float tau = mistM * 4000.0 * mean * mix(1.0, 0.45, clamp(dir.y * 4.0, 0.0, 1.0));
          float shut = (1.0 - accT) * fade;
          tau *= mix(1.0, 0.1, clamp(dir.y * 25.0, 0.0, 1.0) * clamp(look1.y * 1.4, 0.0, 1.0));
          vec3 veil = ambTop * 1.1 * veilK * mix(1.0, 0.8, shut) * mix(1.0, 0.6, shut * look1.y);
          col = mix(col, veil, 1.0 - exp(-tau)); }
        if (dir.y < 0.0) col = mix(vec3(0.20, 0.24, 0.16), col, 0.0);  // the land
        if (land > 0.0) {  // hills, lit by the sun the clouds let through, hazed, with the rain in front of them
          float t = 20.0; bool hit = false;
          for (int k = 0; k < 220; k++) { vec3 p = dir * t; float h = hillAt(p.xz + cam.xz); if (p.y < h) { hit = true; break; } t += max((p.y - h) * 0.6, t * 0.012); if (t > 30000.0) break; }
          if (hit) { seen = t; vec3 p = dir * t; vec2 w = p.xz + cam.xz; float e = 20.0;
            vec3 n = normalize(vec3(hillAt(w - vec2(e, 0)) - hillAt(w + vec2(e, 0)), 2.0 * e, hillAt(w - vec2(0, e)) - hillAt(w + vec2(0, e))));
            vec3 alb = mix(vec3(0.09, 0.13, 0.04), vec3(0.15, 0.11, 0.06), smoothstep(-20.0, 90.0, p.y));
            float lit = cloudSunOnLand(vec3(w.x, p.y, w.y), sun, sky_);
            col = alb * (sunCol * 2.2 * max(dot(n, sun), 0.0) * lit + ambTop * 1.1);
            col = mix(col, skyAt(normalize(vec3(dir.x, 0.0, dir.z))), 1.0 - exp(-t * hazeK / 14000.0));
            vec4 rc = cloudShafts(cam, dir, t, sun, sunCol, ambTop, sky_, 0.5); col = col * rc.a + rc.rgb; } }
        if (beams > 0.0) {  // sunbeams through the gaps (shafts_ps, from 150 m)
          float mu = dot(dir, sun), hg = (1.0 - 0.4225) / pow(1.4225 - 1.3 * mu, 1.5);
          vec3 b = vec3(0); for (float f = 0.0; f < frames; f += 1.0) b += cloudBeams(cam, dir, 150.0, seen, sun, sunCol * min(mix(hg, 1.0, 0.3), 8.0) * beams, ambTop, sky_, 1.6 / 3200.0, fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))) + f * 0.618034));
          col = max(col + b / frames, 0.0); }
        float disc = smoothstep(0.9999, 0.99996, dot(dir, sun)); col += sunCol * disc * 25.0;
        o = vec4(toned(col), 1.0);
      }`);
    const shots = {};
    for (const v of views) {
      const w = v.w || 640, h = v.h || 360; canvas.width = w; canvas.height = h; gl.viewport(0, 0, w, h);
      gl.useProgram(march);
      const u = (n) => gl.getUniformLocation(march, n);
      const yaw = (v.yaw || 0) * Math.PI / 180, pitch = (v.pitch || 10) * Math.PI / 180;
      const f = [Math.cos(pitch) * Math.cos(yaw), Math.sin(pitch), Math.cos(pitch) * Math.sin(yaw)];
      const r0 = [-Math.sin(yaw), 0, Math.cos(yaw)];
      const upv = [r0[1] * f[2] - r0[2] * f[1], r0[2] * f[0] - r0[0] * f[2], r0[0] * f[1] - r0[1] * f[0]];
      const ty = Math.tan((v.fov || 60) * Math.PI / 360), tx = ty * w / h;
      gl.uniform3fv(u('fwd'), f); gl.uniform3fv(u('right'), r0.map((x) => x * tx)); gl.uniform3fv(u('up'), upv.map((x) => x * ty));
      const s = v.sun; const sl = Math.hypot(...s);
      gl.uniform3fv(u('sun'), s.map((x) => x / sl)); gl.uniform3fv(u('sunCol'), v.sunCol || [1.55, 1.32, 1.05]);
      gl.uniform3fv(u('ambTop'), v.ambTop || [0.30, 0.40, 0.58]); gl.uniform3fv(u('ambBase'), v.ambBase || [0.16, 0.19, 0.24]);
      gl.uniform3fv(u('cam'), v.cam || [0, 0, 0]);
      gl.uniform4fv(u('look0'), v.look0); gl.uniform4fv(u('look1'), v.look1);
      gl.uniform4fv(u('front'), v.front || [0, 0, 0, 0]); gl.uniform4fv(u('storm'), v.storm || [0, 0, 0, 0]); gl.uniform1f(u('stormRain'), v.stormRain || 0); gl.uniform1f(u('land'), v.land || 0); gl.uniform1f(u('beams'), v.beams || 0);
      gl.uniform1f(u('frames'), v.frames || 6); gl.uniform1f(u('hazeK'), v.haze || 1); gl.uniform1f(u('mistM'), v.mist || 0); gl.uniform1f(u('veilK'), v.veil || 1); gl.uniform1f(u('dbg'), v.dbg || 0);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, shapeT); gl.uniform1i(u('shapeT'), 0);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_3D, detailT); gl.uniform1i(u('detailT'), 1);
      gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, mapT); gl.uniform1i(u('mapT'), 2);
      const t0 = performance.now();
      gl.drawArrays(gl.TRIANGLES, 0, 3); gl.finish();
      console.log(v.name + ' ' + ((performance.now() - t0) / 1000).toFixed(1) + ' s');
      shots[v.name] = canvas.toDataURL('image/png');
    }
    return { shots, cache: cache ? null : JSON.stringify({ shape: b64(shape), detail: b64(detail), map: b64(map) }) };
  }, { prelude, shared, views, cache });
  if (result.cache) fs.writeFileSync(cacheFile, result.cache);
  for (const [name, url] of Object.entries(result.shots))
    fs.writeFileSync(path.join(out, name + '.png'), Buffer.from(url.split(',')[1], 'base64'));
  await browser.close();
}
main().catch((e) => { console.error(e.message || e); process.exit(1); });
