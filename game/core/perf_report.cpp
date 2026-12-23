#include "perf_report.h"
#include "geo_cull.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>

#include "detail.h"
#include "grass.h"
#include "patches.h"

namespace {

const char* kPassNames[kPerfPasses] = {"shadow", "scene", "ao+taa", "bloom+blur", "composite", "2d", "total"};

struct Spread {
  int n = 0;
  float avg = -1, p50 = -1, p95 = -1, p99 = -1, max = -1;
};
Spread spread(std::vector<float> v) {
  Spread s;
  if (v.empty()) return s;
  std::sort(v.begin(), v.end());
  double t = 0;
  for (float x : v) t += x;
  auto at = [&](double q) { return v[std::min(v.size() - 1, size_t(double(v.size()) * q))]; };
  s.n = int(v.size());
  s.avg = float(t / double(v.size()));
  s.p50 = at(0.5), s.p95 = at(0.95), s.p99 = at(0.99), s.max = v.back();
  return s;
}

std::string f1(float x) {
  if (x < 0) return "-";
  char b[32];
  std::snprintf(b, sizeof b, "%.1f", double(x));
  return b;
}
std::string f2(float x) {
  if (x < 0) return "-";
  char b[32];
  std::snprintf(b, sizeof b, "%.2f", double(x));
  return b;
}
std::string count(double n) {
  char b[32];
  if (n >= 1e6) std::snprintf(b, sizeof b, "%.2fM", n / 1e6);
  else if (n >= 1e4) std::snprintf(b, sizeof b, "%.0fk", n / 1e3);
  else std::snprintf(b, sizeof b, "%.0f", n);
  return b;
}
// A CSV field: quoted, with quotes doubled.
std::string csv(const std::string& s) {
  std::string r = "\"";
  for (char c : s) {
    if (c == '"') r += '"';
    r += c;
  }
  return r + "\"";
}
std::string spreadLine(const Spread& s) {
  if (s.n == 0) return "not measured";
  return "avg " + f1(s.avg) + "  p50 " + f1(s.p50) + "  p95 " + f1(s.p95) + "  p99 " + f1(s.p99) + "  max " + f1(s.max) +
         " ms";
}

}  // namespace

const char* perfPassName(int pass) { return pass >= 0 && pass < kPerfPasses ? kPassNames[pass] : "?"; }

std::string perfClock(float seconds) {
  if (seconds < 0) seconds = 0;
  const int m = int(seconds / 60);
  char b[32];
  std::snprintf(b, sizeof b, "%d:%04.1f", m, double(seconds - float(m) * 60));
  return b;
}

void PerfRecorder::start(const std::string& kind, long startTime) {
  *this = PerfRecorder();
  started_ = true;
  kind_ = kind;
  startTime_ = startTime;
}

void PerfRecorder::section(const std::string& label, float splitSeconds) {
  if (label == label_ && splitSeconds == split_) return;
  label_ = label;
  split_ = splitSeconds;
  part_ = 0;
  sections_.push_back({});  // (an empty one is dropped when the next opens)
}

void PerfRecorder::note(const std::string& line) {
  if (notes_.size() < 200) notes_.push_back(perfClock(clock_) + "  " + line);
}

void PerfRecorder::add(const PerfSample& s, const std::string& where) {
  if (!started_) return;
  if (sections_.empty()) section(label_.empty() ? std::string("frames") : label_, split_);
  // A long section in parts ("Rolling hills, stage 1 @ 3:00").
  if (split_ > 0 && sections_.back().seconds >= split_) part_++, sections_.push_back({});
  Section& sec = sections_.back();
  if (sec.label.empty()) {
    const std::string at = perfClock(float(part_) * split_);  // "3:00.0"
    sec.label = part_ > 0 ? label_ + " @ " + at.substr(0, at.size() - 2) : label_;
  }
  // A stall: well over the frames just before it (2.5 times their middle,
  // and 40 ms at least, so a missed vblank at 60 isn't one).
  if (recent_.size() >= 10) {
    std::vector<float> r = recent_;
    std::nth_element(r.begin(), r.begin() + long(r.size() / 2), r.end());
    const float typical = r[r.size() / 2];
    if (s.frameMs > std::max(40.0f, typical * 2.5f)) {
      stallCount_++;
      if (int(stalls_.size()) < kMaxStalls) stalls_.push_back({clock_, sec.label, where, s});
    }
  }
  recent_.push_back(s.frameMs);
  if (recent_.size() > 120) recent_.erase(recent_.begin());

  frames_++;
  clock_ += s.frameMs / 1000;
  sec.seconds += s.frameMs / 1000;
  sec.frame.push_back(s.frameMs);
  if (s.gpu[kPerfGpuTotal] >= 0) {
    sec.gpuTotal.push_back(s.gpu[kPerfGpuTotal]);
    for (int i = 0; i < kPerfPasses; i++) sec.gpu[i] += std::max(0.0f, s.gpu[i]);
    sec.gpuN++;
  }
  if (s.cpuUpdateMs >= 0) sec.cpuUpdate.push_back(s.cpuUpdateMs);
  if (s.cpuRenderMs >= 0) sec.cpuRender.push_back(s.cpuRenderMs);
  if (s.updStreamMs >= 0) {
    sec.upd[0] += s.updStreamMs, sec.upd[1] += std::max(0.0f, s.updAheadMs);
    sec.upd[2] += std::max(0.0f, s.updParticlesMs), sec.upd[3] += std::max(0.0f, s.updWakeMs);
    sec.updVerts += double(s.updStreamVerts);
    sec.updN++;
  }
  if (s.building) sec.buildingN++;
  sec.uploads += s.uploads, sec.uploadPack += s.uploadPackMs, sec.uploadBuffer += s.uploadBufferMs;
  if (s.waitMs >= 0) sec.wait += s.waitMs, sec.waitN++;
  sec.shadowDraws += s.shadowDraws, sec.sceneDraws += s.sceneDraws;
  sec.shadowTris += double(s.shadowTris), sec.sceneTris += double(s.sceneTris);
  sec.scale += s.resScale;
  sec.minScale = std::min(sec.minScale, s.resScale);
  sec.appMem = std::max(sec.appMem, s.appMemMB);
  sec.gpuMem = std::max(sec.gpuMem, s.gpuMemMB);
  const float refresh = 1000.0f / float(setup_.refreshHz > 0 ? setup_.refreshHz : 60);
  sec.vblanks[s.frameMs < refresh * 1.5f ? 0 : s.frameMs < refresh * 2.5f ? 1 : 2]++;
}

std::string PerfRecorder::text(bool finished) const {
  std::vector<const Section*> secs;
  for (const Section& s : sections_)
    if (!s.frame.empty()) secs.push_back(&s);

  std::string o;
  auto line = [&](const std::string& l) { o += l + "\n"; };
  char when[64] = "unknown";
  const std::time_t t = std::time_t(startTime_);
  if (const std::tm* lt = std::localtime(&t)) std::strftime(when, sizeof when, "%Y-%m-%d %H:%M", lt);

  line("TRAILHEAD PERFORMANCE REPORT");
  line("report: " + kind_ + (finished ? " (finished)" : " (ended part way)"));
  line("id: " + std::to_string(startTime_) + "   started: " + when + " (local time)");
  line("build: " + (setup_.version.empty() ? std::string("unknown") : setup_.version) + "   host: " + setup_.host);
  line("gpu: " + (setup_.adapter.empty() ? std::string("unknown") : setup_.adapter) +
       (setup_.warp ? "   SOFTWARE RENDERING (WARP): set the app type to Game in Dev Home" : ""));
  line("picture: " + std::to_string(setup_.width) + "x" + std::to_string(setup_.height) + ", MSAA " +
       std::to_string(setup_.msaa) + "x, quality " + setup_.quality + ", refresh " + std::to_string(setup_.refreshHz) +
       " Hz (vsync on)");
  if (!setup_.materials.empty()) line("materials: " + setup_.materials);
  line(std::string("grass: ") + (!gGrassOn ? "off (--grass off)" : gGrassNew ? "on" : "old (--grass old)") + ", flowers: " + (gFlowersOn ? "on" : "off (--flowers off)") + ", reach " + std::to_string(int(gGrassReach)) + " m");
  line(std::string("detail: ") + (gDetailOn ? "on" : "off (--detail off)") + ", reach x" + std::to_string(gDetailReach).substr(0, 4));
  if (gPatchError != 2) line("Boulders' patches within " + std::to_string(gPatchError) + " pixels (--patch-error)");
  if (gGeoCull != kCullAll) line("GPU culling: " + (gGeoCull ? "parts " + std::to_string(gGeoCull) : std::string("off")) + " (--gpu-cull)");
  if (!setup_.pipeline.empty()) line("pipeline: " + setup_.pipeline);

  // Everything at once.
  std::vector<float> frame, gpu, upd, rnd;
  double passes[kPerfPasses] = {}, wait = 0, sd = 0, scd = 0, st = 0, sct = 0, scale = 0;
  int gpuN = 0, waitN = 0, vb[3] = {};
  float appMem = -1, gpuMem = -1, minScale = 1, seconds = 0;
  for (const Section* s : secs) {
    frame.insert(frame.end(), s->frame.begin(), s->frame.end());
    gpu.insert(gpu.end(), s->gpuTotal.begin(), s->gpuTotal.end());
    upd.insert(upd.end(), s->cpuUpdate.begin(), s->cpuUpdate.end());
    rnd.insert(rnd.end(), s->cpuRender.begin(), s->cpuRender.end());
    for (int i = 0; i < kPerfPasses; i++) passes[i] += s->gpu[i];
    gpuN += s->gpuN, wait += s->wait, waitN += s->waitN;
    sd += s->shadowDraws, scd += s->sceneDraws, st += s->shadowTris, sct += s->sceneTris, scale += s->scale;
    for (int i = 0; i < 3; i++) vb[i] += s->vblanks[i];
    appMem = std::max(appMem, s->appMem), gpuMem = std::max(gpuMem, s->gpuMem);
    minScale = std::min(minScale, s->minScale);
    seconds += s->seconds;
  }
  auto mb = [](float x) { return x < 0 ? std::string("-") : std::to_string(int(std::lround(x))) + " MB"; };
  line("memory: app " + mb(appMem) + " at most (limit " + mb(setup_.appMemLimitMB) + "), GPU " + mb(gpuMem) +
       " at most (budget " + mb(setup_.gpuBudgetMB) + ")");
  line("timed: " + std::to_string(frame.size()) + " frames over " + perfClock(seconds) + " in " +
       std::to_string(secs.size()) + " sections");
  line("");

  line("== OVERALL ==");
  const Spread fs = spread(frame);
  const double n = double(std::max<size_t>(1, frame.size()));
  line("fps " + f1(seconds > 0 ? float(double(frame.size()) / double(seconds)) : -1.0f) + "   frame " + spreadLine(fs));
  line("cpu update  " + spreadLine(spread(upd)));
  line("cpu render  " + spreadLine(spread(rnd)) + "   (waiting for GPU and vsync avg " +
       f1(waitN ? float(wait / waitN) : -1.0f) + ")");
  line("gpu total   " + spreadLine(spread(gpu)));
  if (gpuN > 0) {
    std::string p = "gpu passes (avg ms):";
    for (int i = 0; i < kPerfGpuTotal; i++) p += std::string(" ") + kPassNames[i] + " " + f2(float(passes[i] / gpuN));
    line(p);
  }
  line("draws per frame: shadow " + count(sd / n) + ", scene " + count(scd / n) + "   triangles: shadow " + count(st / n) +
       ", scene " + count(sct / n));
  line("resolution scale: avg " + std::to_string(int(std::lround(scale / n * 100))) + "%, lowest " +
       std::to_string(int(std::lround(minScale * 100))) + "%");
  const int frames = std::max(1, vb[0] + vb[1] + vb[2]);
  char b[160];
  std::snprintf(b, sizeof b, "frames shown for 1 refresh %.1f%%, 2 refreshes %.1f%%, 3 or more %.1f%%",
                100.0 * vb[0] / frames, 100.0 * vb[1] / frames, 100.0 * vb[2] / frames);
  line(b);
  line("stalls (frames over 2.5x the frames before them, 40 ms at least): " + std::to_string(stallCount_));
  line("");

  // The slowest places, for a quick read.
  std::vector<const Section*> slow = secs;
  std::sort(slow.begin(), slow.end(), [](const Section* a, const Section* b) {
    const float ga = a->gpuN ? float(a->gpu[kPerfGpuTotal] / a->gpuN) : spread(a->frame).avg;
    const float gb = b->gpuN ? float(b->gpu[kPerfGpuTotal] / b->gpuN) : spread(b->frame).avg;
    return ga > gb;
  });
  line("== SLOWEST SECTIONS (by average GPU time) ==");
  for (size_t i = 0; i < slow.size() && i < 8; i++) {
    const Section& s = *slow[i];
    const Spread f = spread(s.frame);
    std::string l = "  " + s.label + ": gpu " + f1(s.gpuN ? float(s.gpu[kPerfGpuTotal] / s.gpuN) : -1.0f) + " ms (";
    for (int p = 0; p < kPerfGpuTotal; p++)
      l += std::string(p ? ", " : "") + kPassNames[p] + " " + f1(s.gpuN ? float(s.gpu[p] / s.gpuN) : -1.0f);
    l += "), frame avg " + f1(f.avg) + " p95 " + f1(f.p95) + ", scene " +
         count(s.sceneTris / double(s.frame.size())) + " tris";
    line(l);
  }
  line("");

  // Where the update's time goes, in the places it is longest.
  std::vector<const Section*> busy = secs;
  std::sort(busy.begin(), busy.end(), [](const Section* a, const Section* b) {
    return spread(a->cpuUpdate).avg > spread(b->cpuUpdate).avg;
  });
  line("== SLOWEST UPDATES (avg ms: near scenery streamed up, next stage sent up, particles, wake, the rest) ==");
  for (size_t i = 0; i < busy.size() && i < 8; i++) {
    const Section& s = *busy[i];
    const Spread u = spread(s.cpuUpdate);
    std::string l = "  " + s.label + ": update " + f1(u.avg) + " p95 " + f1(u.p95);
    if (s.updN > 0) {
      const double k = s.updN;
      const float rest = u.avg - float((s.upd[0] + s.upd[1] + s.upd[2] + s.upd[3]) / k);
      l += " (stream " + f2(float(s.upd[0] / k)) + " for " + count(s.updVerts / k) + " verts, ahead " + f2(float(s.upd[1] / k)) +
           ", particles " + f2(float(s.upd[2] / k)) + ", wake " + f2(float(s.upd[3] / k)) + ", rest " + f2(rest) + ")";
    }
    const double fr = double(std::max<size_t>(1, s.frame.size()));
    l += ", next stage building " + std::to_string(int(std::lround(100.0 * s.buildingN / fr))) + "% of frames";
    char ub[120];
    std::snprintf(ub, sizeof ub, "; main-thread uploads %.1f a frame (pack %.2f, buffers %.2f ms)", s.uploads / fr,
                  s.uploadPack / fr, s.uploadBuffer / fr);
    l += ub;
    line(l);
  }
  line("");

  line("== SECTIONS (CSV, ms unless named) ==");
  std::string head = "section,frames,seconds,fps,frame_avg,frame_p50,frame_p95,frame_max,cpu_update_avg,cpu_update_p95,"
                     "cpu_render_avg,wait_avg,gpu_avg,gpu_p95,gpu_max";
  for (int i = 0; i < kPerfGpuTotal; i++) head += std::string(",gpu_") + kPassNames[i];
  head += ",shadow_draws,scene_draws,shadow_tris,scene_tris,res_scale,app_mb,gpu_mb,vblank1,vblank2,vblank3plus";
  head += ",upd_stream,upd_ahead,upd_particles,upd_wake,stream_verts,building_pct,uploads,upload_pack,upload_buffer";
  line(head);
  for (const Section* sp : secs) {
    const Section& s = *sp;
    const Spread f = spread(s.frame), g = spread(s.gpuTotal), u = spread(s.cpuUpdate), r = spread(s.cpuRender);
    const double k = double(s.frame.size());
    std::string l = csv(s.label) + "," + std::to_string(s.frame.size()) + "," + f1(s.seconds) + "," +
                    f1(s.seconds > 0 ? float(k / double(s.seconds)) : -1.0f) + "," + f2(f.avg) + "," + f2(f.p50) + "," +
                    f2(f.p95) + "," + f2(f.max) + "," + f2(u.avg) + "," + f2(u.p95) + "," + f2(r.avg) + "," +
                    f2(s.waitN ? float(s.wait / s.waitN) : -1.0f) + "," + f2(g.avg) + "," + f2(g.p95) + "," + f2(g.max);
    for (int i = 0; i < kPerfGpuTotal; i++) l += "," + f2(s.gpuN ? float(s.gpu[i] / s.gpuN) : -1.0f);
    l += "," + std::to_string(long(std::lround(s.shadowDraws / k))) + "," + std::to_string(long(std::lround(s.sceneDraws / k))) +
         "," + std::to_string(long(std::lround(s.shadowTris / k))) + "," + std::to_string(long(std::lround(s.sceneTris / k))) +
         "," + f2(float(s.scale / k)) + "," + f1(s.appMem) + "," + f1(s.gpuMem) + "," + std::to_string(s.vblanks[0]) + "," +
         std::to_string(s.vblanks[1]) + "," + std::to_string(s.vblanks[2]);
    for (int i = 0; i < 4; i++) l += "," + f2(s.updN ? float(s.upd[i] / s.updN) : -1.0f);
    l += "," + std::to_string(long(std::lround(s.updN ? s.updVerts / s.updN : 0))) + "," +
         std::to_string(int(std::lround(100.0 * s.buildingN / k))) + "," + f2(float(s.uploads / k)) + "," +
         f2(float(s.uploadPack / k)) + "," + f2(float(s.uploadBuffer / k));
    line(l);
  }
  line("");

  line("== STALLS ==");
  if (stalls_.empty()) line("  none");
  for (const Stall& s : stalls_)
    line("  " + perfClock(s.at) + "  frame " + f1(s.s.frameMs) + " ms (update " + f1(s.s.cpuUpdateMs) + ", render " +
         f1(s.s.cpuRenderMs) + ", wait " + f1(s.s.waitMs) + ", gpu " + f1(s.s.gpu[kPerfGpuTotal]) + ")" +
         // Where a render's own time went, and what the frame spent
         // outside the update and the render (the host's loop: events,
         // a resolution step's new targets).
         (s.s.drawMs >= 0 && s.s.cpuUpdateMs >= 0 && s.s.cpuRenderMs >= 0
              ? " (render: drawing " + f1(s.s.drawMs) + ", the rest " +
                    f1(std::max(0.0f, s.s.cpuRenderMs - std::max(0.0f, s.s.waitMs) - s.s.drawMs)) + "; outside update and render " +
                    f1(std::max(0.0f, s.s.frameMs - s.s.cpuUpdateMs - s.s.cpuRenderMs)) + ")"
              : std::string()) +
         (s.s.updStreamMs >= 0 ? " (update: stream " + f1(s.s.updStreamMs) + " for " + count(double(s.s.updStreamVerts)) +
                                     " verts, ahead " + f1(s.s.updAheadMs) + ", wake " + f1(s.s.updWakeMs) +
                                     (s.s.building ? ", building" : "") + "; " + std::to_string(s.s.uploads) + " uploads, pack " +
                                     f1(s.s.uploadPackMs) + ", buffers " + f1(s.s.uploadBufferMs) + ")"
                               : std::string()) +
         "  " + s.section +
         (s.where.empty() ? std::string() : "  |  " + s.where));
  if (stallCount_ > int(stalls_.size()))
    line("  ... and " + std::to_string(stallCount_ - int(stalls_.size())) + " more");
  if (!notes_.empty()) {
    line("");
    line("== NOTES ==");
    for (const std::string& n2 : notes_) line("  " + n2);
  }
  line("");
  line("(gpu times are the last finished frame's when the frame began, so they lag the frame by one or two)");
  return o;
}
