#include "web_pages.h"

#include <string.h>

namespace bridge {

const std::string* WebRequest::param(const char* name) const {
  for (const auto& kv : params)
    if (kv.first == name) return &kv.second;
  return nullptr;
}

std::string html_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    switch (c) {
      case '&': out += "&amp;"; break;
      case '<': out += "&lt;"; break;
      case '>': out += "&gt;"; break;
      case '"': out += "&quot;"; break;
      case '\'': out += "&#39;"; break;
      default: out += c;
    }
  }
  return out;
}

namespace {

std::string page(const char* title, const std::string& inner) {
  std::string t = html_escape(title);
  return "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
         "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
         "<title>" + t + "</title><style>"
         "body{font:17px/1.5 system-ui,sans-serif;margin:0;padding:24px 16px;background:#f4f2ee;color:#222}"
         "main{max-width:32em;margin:auto}h1{font-size:1.5em;margin:0 0 .6em}"
         "label{display:block;margin:1em 0 .3em;font-weight:600}"
         "input{width:100%;box-sizing:border-box;font:inherit;padding:.6em;border:1px solid #bbb;border-radius:8px}"
         "button{margin-top:1.4em;font:inherit;font-weight:600;padding:.7em 1.4em;border:0;border-radius:8px;"
         "background:#fc5200;color:#fff}.note{color:#666;font-size:.9em}a{color:#c43f00}"
         "a.btn{display:block;text-align:center;margin:.6em 0;padding:.8em;border-radius:8px;background:#fc5200;color:#fff;"
         "font-weight:600;text-decoration:none}a.btn.alt{background:#555}img{width:100%;border-radius:8px;margin:.4em 0}"
         "section{margin:1.4em 0;padding-bottom:1em;border-bottom:1px solid #ccc}ol{padding-left:1.2em}"
         "@media (prefers-color-scheme:dark){body{background:#1b1b1b;color:#eee}.note{color:#aaa}"
         "input{background:#2a2a2a;color:#eee;border-color:#555}a{color:#ff7a3d}}"
         "</style></head><body><main><h1>" + t + "</h1>" + inner + "</main></body></html>";
}

WebReply html(const char* title, const std::string& inner, int status = 200) {
  WebReply r;
  r.status = status;
  r.body = page(title, inner);
  return r;
}

const char* kExt[2] = {".fit", ".jpg"};

WebReply home(LinkServer& link, const RideStore& rides, const RideStore& perf) {
  std::string game = link.game_ready() ? std::string("connected (") + html_escape(link.game_name()) + ")"
                                       : std::string("not connected");
  return html("Trainer bridge", "<p>The game: " + game + ".</p><p><a href=\"/ride\">Rides from the Xbox</a> (" +
                                    std::to_string(rides.rides().size()) + ")</p><p><a href=\"/perf\">Performance reports</a> (" +
                                    std::to_string(perf.rides().size()) + ")</p>");
}

WebReply perf_page(const RideStore& perf) {
  if (perf.rides().empty())
    return html("Performance reports",
                "<p>None yet. The Xbox sends one here at the end of a scenery tour or a ride.</p>");
  std::string out = "<p class=\"note\">The newest is always at <a href=\"/perf/latest.txt\">/perf/latest.txt</a>. "
                    "They're kept until the bridge restarts.</p><ol>";
  for (const RideStore::Ride& r : perf.rides())
    out += "<li><a href=\"/perf/" + r.id + ".txt\">" + html_escape(r.title.empty() ? "A report" : r.title) + "</a> (" +
           std::to_string(r.files[0].size / 1024 + 1) + " KB, id " + r.id + ")</li>";
  return html("Performance reports", out + "</ol>");
}

WebReply perf_file(const std::string& path, const RideStore& perf) {
  static const std::string prefix = "/perf/", ext = ".txt";
  const RideStore::Ride* r = nullptr;
  if (path.size() > prefix.size() + ext.size() && path.compare(path.size() - ext.size(), ext.size(), ext) == 0) {
    const std::string id = path.substr(prefix.size(), path.size() - prefix.size() - ext.size());
    if (id == "latest") r = perf.rides().empty() ? nullptr : &perf.rides().front();
    else if (RideStore::valid_id(id)) r = perf.find(id);
  }
  if (!r || !r->files[0].size) {
    WebReply w = upload_reply(false, "No such report: see /perf");
    w.status = 404;
    return w;
  }
  WebReply w;
  w.type = "text/plain; charset=utf-8";
  w.data = r->files[0].data;
  w.size = r->files[0].size;
  return w;
}

WebReply ride_page(const RideStore& rides) {
  if (rides.rides().empty())
    return html("Your rides",
                "<p>No rides yet. After a ride, say yes to Save to Strava? and the Xbox sends it here.</p>");
  std::string out =
      "<ol><li>Save the ride (and the picture, if you'd like it).</li>"
      "<li>On Strava's upload page, choose the ride's file from Downloads.</li>"
      "<li>In the Strava app, open the new ride, Edit, and add the picture.</li></ol>"
      "<a class=\"btn alt\" href=\"https://www.strava.com/upload/select\">Open Strava's upload page</a>";
  for (const RideStore::Ride& r : rides.rides()) {
    const std::string base = "/ride/" + r.id;
    out += "<section><h2>" + html_escape(r.title.empty() ? "A ride" : r.title) + "</h2>";
    if (r.files[RideStore::Picture].size)
      out += "<img src=\"" + base + ".jpg\" alt=\"The ride\">"
             "<a class=\"btn alt\" href=\"" + base + ".jpg\" download=\"ride-" + r.id + ".jpg\">Save the picture</a>";
    if (r.files[RideStore::Fit].size)
      out += "<a class=\"btn\" href=\"" + base + ".fit\" download=\"ride-" + r.id + ".fit\">Save the ride for Strava</a>";
    out += "</section>";
  }
  return html("Your rides", out);
}

WebReply ride_file(const std::string& path, const RideStore& rides) {
  std::string id;
  RideStore::Kind kind;
  const RideStore::Ride* r = ride_file_path(path, &id, &kind) ? rides.find(id) : nullptr;
  if (!r || !r->files[kind].size) return html("Not here", "<p><a href=\"/ride\">Your rides</a></p>", 404);
  WebReply w;
  w.type = kind == RideStore::Fit ? "application/vnd.ant.fit" : "image/jpeg";
  w.data = r->files[kind].data;
  w.size = r->files[kind].size;
  w.filename = "ride-" + id + kExt[kind];
  return w;
}

}  // namespace

bool ride_file_path(const std::string& path, std::string* id, RideStore::Kind* kind) {
  static const std::string prefix = "/ride/";
  if (path.size() <= prefix.size() + 4 || path.compare(0, prefix.size(), prefix) != 0) return false;
  const std::string ext = path.substr(path.size() - 4);
  if (ext == kExt[0]) *kind = RideStore::Fit;
  else if (ext == kExt[1]) *kind = RideStore::Picture;
  else return false;
  *id = path.substr(prefix.size(), path.size() - prefix.size() - 4);
  return RideStore::valid_id(*id);
}

WebReply upload_reply(bool ok, const std::string& error) {
  WebReply w;
  w.type = "text/plain; charset=utf-8";
  w.status = ok ? 200 : 400;
  w.body = ok ? "ok" : error;
  return w;
}

WebReply answer(const WebRequest& req, LinkServer& link, const RideStore& rides, const RideStore& perf) {
  if (!req.post && req.path == "/") return home(link, rides, perf);
  if (!req.post && req.path == "/perf") return perf_page(perf);
  if (!req.post && req.path.compare(0, 6, "/perf/") == 0) return perf_file(req.path, perf);
  if (!req.post && req.path == "/ride") return ride_page(rides);
  if (!req.post && req.path.compare(0, 6, "/ride/") == 0) return ride_file(req.path, rides);
  return html("Not here", "<p><a href=\"/\">The bridge's page</a></p>", 404);
}

}  // namespace bridge
