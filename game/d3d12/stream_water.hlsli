// The look of a stream worked out by core/stream_sim.h: its surface is a
// mesh of 10 cm squares that already backs up, dips and breaks as the water
// does; this adds what is finer than that, and the froth. (Also read as
// GLSL by tools/water/streams.js, to tune it: keep to what both take, with
// noise2 and time given by whoever includes it.)

// The ripples' height for water moving at `flow` (m/s): partly carried off
// downstream, partly standing where the bed throws them up, drawn out
// across the current as a stream's are.
float streamRipple(float2 p, float2 dir, float speed, float2 off, float t) {
  float2 q = p - off;
  // (Noise pulled long across the current: sampled a little to each side.)
  float2 side = float2(-dir.y, dir.x) * 0.06;
  float moved = noise2((q + side) * 5.0) + noise2((q - side) * 5.0) + 0.7 * noise2(q * 11.0 + 7.3) + 0.35 * noise2(q * 23.0 + 3.1);
  float2 s = p + dir * 0.05 * sin(t * 2.1 + p.x * 3.0 + p.y * 2.3);
  float stood = noise2((s + side) * 7.0 + 31.0) + noise2((s - side) * 7.0 + 31.0);
  return moved * 0.33 + stood * 0.32 * saturate(speed * 1.2);
}

// The same from further off, where the finer ones are lost: a third of the work.
float streamRippleFar(float2 p, float2 dir, float speed, float2 off, float t) {
  float2 s = p + dir * 0.05 * sin(t * 2.1 + p.x * 3.0 + p.y * 2.3);
  return noise2((p - off) * 5.0) * 0.66 + noise2(s * 7.0 + 31.0) * 0.64 * saturate(speed * 1.2);
}

// Two copies carried by the flow, each fading out before it is stretched
// out of shape (the way flowingHeight does it), as a slope (dh/dx, dh/dz).
float2 streamSlope(float2 p, float2 flow, float t, float dist) {
  const float period = 0.9;
  float speed = length(flow);
  float2 dir = speed > 0.02 ? flow / speed : float2(1.0, 0.0);
  float a = frac(t / period), b = frac(t / period + 0.5), wa = 1.0 - abs(1.0 - 2.0 * a);
  float2 oa = flow * (a - 0.5) * period, ob = flow * (b - 0.5) * period + float2(0.37, 0.61);
  float e = 0.025 + dist * 0.0015;
  float2 px = p + float2(e, 0.0), pz = p + float2(0.0, e);
  float far = smoothstep(10.0, 16.0, dist);
  float2 rises = float2(0.0, 0.0);
  if (far < 1.0) {
    float h = streamRipple(p, dir, speed, oa, t) * wa + streamRipple(p, dir, speed, ob, t) * (1.0 - wa);
    float hx = streamRipple(px, dir, speed, oa, t) * wa + streamRipple(px, dir, speed, ob, t) * (1.0 - wa);
    float hz = streamRipple(pz, dir, speed, oa, t) * wa + streamRipple(pz, dir, speed, ob, t) * (1.0 - wa);
    rises = float2(hx - h, hz - h) * (1.0 - far);
  }
  if (far > 0.0) {
    float h = streamRippleFar(p, dir, speed, oa, t) * wa + streamRippleFar(p, dir, speed, ob, t) * (1.0 - wa);
    float hx = streamRippleFar(px, dir, speed, oa, t) * wa + streamRippleFar(px, dir, speed, ob, t) * (1.0 - wa);
    float hz = streamRippleFar(pz, dir, speed, oa, t) * wa + streamRippleFar(pz, dir, speed, ob, t) * (1.0 - wa);
    rises = rises + float2(hx - h, hz - h) * far;
  }
  // Slack water is nearly glass; a run is all broken up.
  float rise = (0.010 + 0.17 * smoothstep(0.1, 1.5, speed)) / (1.0 + dist * 0.035 + dist * dist * 0.006);
  return rises / e * rise;
}

// How much air a run has whipped into itself by its speed alone, 0..1: a
// shallow burn over a metre a second is broken water, foam behind a stone
// or not, but in patches.
float streamAir(float2 p, float speed) {
  if (speed <= 0.9) return 0.0;
  return smoothstep(0.9, 2.2, speed) * (0.35 + 0.65 * noise2(p * 0.9 + 4.7));
}

// The bed seen through it. Under water a bed is darker than the same
// stones dry (its light is caught under the surface, and half of it never
// leaves), and a burn is stained a little brown, more on peat (0..1); its
// bubbles lighten it. `path`: metres of water looked through; lit: white
// water's colour in this light.
float3 streamBody(float3 bed, float3 deep, float path, float peat, float air, float3 lit) {
  float3 sigma = lerp(float3(0.42, 0.22, 0.30), float3(1.1, 1.9, 3.4), 0.25 + 0.6 * peat);
  float3 through = exp(-sigma * path);
  // (What little light comes back out of it: a burn's brown, not a lake's blue.)
  deep = lerp(deep, dot(deep, float3(0.35, 0.45, 0.2)) * float3(1.0, 0.8, 0.42), 0.55 + 0.45 * peat) * 0.6;
  float3 under = bed * lerp(1.0, 0.44, smoothstep(0.0, 0.12, path)) * through + deep * (1.0 - through);
  return lerp(under, lit * 0.5, air * 0.30 * smoothstep(0.02, 0.2, path));
}

// How far the ripples shift what's seen through them (part of the
// picture's height, for each unit of slope).
float streamBend(float depth, float dist) { return 0.33 * min(depth, 0.8) / max(dist, 0.5); }

// How white the water is here, 0..1, for the foam the flow made and
// carried (thick, 0..1): threads and rafts of bubbles, not a wash of milk.
float streamFroth(float2 p, float2 flow, float thick, float t, float dist) {
  if (thick <= 0.03) return 0.0;  // (as the last line would have it)
  const float period = 1.3;
  float a = frac(t / period), b = frac(t / period + 0.5), wa = 1.0 - abs(1.0 - 2.0 * a);
  float2 pa = p - flow * (a - 0.5) * period, pb = p - flow * (b - 0.5) * period + float2(3.7, 1.9);
  float na = 0.5 * noise2(pa * 6.0) + 0.3 * noise2(pa * 15.0) + 0.2 * noise2(pa * 37.0);
  float nb = 0.5 * noise2(pb * 6.0) + 0.3 * noise2(pb * 15.0) + 0.2 * noise2(pb * 37.0);
  float n = na * wa + nb * (1.0 - wa);
  // (Blending two noises narrows them about a half: spread out again.)
  n = saturate((n - 0.5) * (1.0 + 0.6 * (1.0 - abs(2.0 * wa - 1.0))) + 0.5);
  // (Broken water is part air, part clear: soft-edged, and only the thickest of it white right through.)
  float need = lerp(0.76, 0.20, saturate(thick));
  float lace = smoothstep(need, need + 0.42 + dist * 0.004, n);
  return lace * (0.45 + 0.55 * saturate(thick * 1.4)) * smoothstep(0.03, 0.2, thick);
}
