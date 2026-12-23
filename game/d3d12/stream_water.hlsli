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

// Two copies carried by the flow, each fading out before it is stretched
// out of shape (the way flowingHeight does it), as a slope (dh/dx, dh/dz).
float2 streamSlope(float2 p, float2 flow, float t, float dist) {
  const float period = 0.9;
  float speed = length(flow);
  float2 dir = speed > 0.02 ? flow / speed : float2(1.0, 0.0);
  float a = frac(t / period), b = frac(t / period + 0.5), wa = 1.0 - abs(1.0 - 2.0 * a);
  float2 oa = flow * (a - 0.5) * period, ob = flow * (b - 0.5) * period + float2(0.37, 0.61);
  float e = 0.025 + dist * 0.0015;
  float h = streamRipple(p, dir, speed, oa, t) * wa + streamRipple(p, dir, speed, ob, t) * (1.0 - wa);
  float2 px = p + float2(e, 0.0), pz = p + float2(0.0, e);
  float hx = streamRipple(px, dir, speed, oa, t) * wa + streamRipple(px, dir, speed, ob, t) * (1.0 - wa);
  float hz = streamRipple(pz, dir, speed, oa, t) * wa + streamRipple(pz, dir, speed, ob, t) * (1.0 - wa);
  // Slack water is nearly glass; a run is all broken up.
  float rise = (0.005 + 0.030 * smoothstep(0.1, 1.4, speed)) / (1.0 + dist * 0.035);
  return float2(hx - h, hz - h) / e * rise;
}

// How white the water is here, 0..1, for the foam the flow made and
// carried (thick, 0..1): threads and rafts of bubbles, not a wash of milk.
float streamFroth(float2 p, float2 flow, float thick, float t, float dist) {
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
