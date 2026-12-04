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

bool fits(const std::string& s) { return s.size() <= TL_MAX_FIELD; }

void put(tl_form& f, int i, const std::string& s) {
  size_t n = s.size() < TL_MAX_FIELD ? s.size() : TL_MAX_FIELD;
  memcpy(f.fields[i], s.data(), n);
  f.fields[i][n] = 0;
}

const char* kNoGame =
    "<p>The Xbox game isn't connected to the bridge right now. Start the game, wait for it to find the bridge, "
    "then try again.</p>";

WebReply home(LinkServer& link) {
  std::string game = link.game_ready() ? std::string("connected (") + html_escape(link.game_name()) + ")"
                                       : std::string("not connected");
  return html("Trainer bridge", "<p>The game: " + game +
                                    ".</p><p><a href=\"/strava\">Strava app setup</a></p>");
}

WebReply strava_form() {
  return html("Strava app setup",
              "<p>Your Strava API app, from <a href=\"https://www.strava.com/settings/api\">strava.com/settings/api"
              "</a>. Its Authorization Callback Domain must be <b>andymantell.github.io</b>.</p>"
              "<form method=\"post\" action=\"/strava\">"
              "<label for=\"id\">Client ID</label><input id=\"id\" name=\"client_id\" inputmode=\"numeric\" "
              "autocomplete=\"off\" required>"
              "<label for=\"secret\">Client Secret</label><input id=\"secret\" name=\"client_secret\" "
              "type=\"password\" autocomplete=\"off\" required>"
              "<button type=\"submit\">Send to the Xbox</button></form>"
              "<p class=\"note\">The bridge passes these to the game and keeps neither. The game saves them on the "
              "Xbox.</p>");
}

WebReply strava_save(const WebRequest& req, LinkServer& link) {
  const std::string* id = req.param("client_id");
  const std::string* secret = req.param("client_secret");
  if (!id || !secret || id->empty() || secret->empty() || !fits(*id) || !fits(*secret))
    return html("Strava app setup", "<p>Both the client ID and the secret are needed.</p>"
                                    "<p><a href=\"/strava\">Back</a></p>", 400);
  tl_form f{};
  f.kind = TL_FORM_STRAVA_APP;
  f.count = 2;
  put(f, 0, *id);
  put(f, 1, *secret);
  if (!link.form(f)) return html("Strava app setup", kNoGame, 503);
  return html("Strava app setup", "<p>Sent to the Xbox. The game now shows Connect Strava on each profile.</p>");
}

WebReply strava_return(const WebRequest& req, LinkServer& link) {
  static const std::string none;
  const std::string* code = req.param("code");
  const std::string* state = req.param("state");
  const std::string* scope = req.param("scope");
  const std::string* error = req.param("error");
  code = code ? code : &none, state = state ? state : &none, scope = scope ? scope : &none,
  error = error ? error : &none;
  if (code->empty() && error->empty())
    return html("Strava", "<p>This page is where a Strava sign-in ends, and this one came with nothing.</p>", 400);
  if (!fits(*code) || !fits(*state) || !fits(*scope) || !fits(*error))
    return html("Strava", "<p>That didn't look like an answer from Strava.</p>", 400);
  tl_form f{};
  f.kind = TL_FORM_STRAVA_SIGN_IN;
  f.count = 4;
  put(f, 0, *code);
  put(f, 1, *state);
  put(f, 2, *scope);
  put(f, 3, *error);
  if (!link.form(f)) return html("Strava", kNoGame, 503);
  if (!error->empty())
    return html("Strava", "<p>Strava said no (" + html_escape(*error) + "). The TV has the details.</p>");
  return html("Strava", "<p>Sent to the Xbox. Look at the TV to see that it's connected. You can close this "
                        "page.</p>");
}

}  // namespace

WebReply answer(const WebRequest& req, LinkServer& link) {
  if (req.path == "/" && !req.post) return home(link);
  if (req.path == "/strava" && !req.post) return strava_form();
  if (req.path == "/strava" && req.post) return strava_save(req, link);
  if (req.path == "/strava/return" && !req.post) return strava_return(req, link);
  WebReply r = html("Not here", "<p><a href=\"/\">The bridge's page</a></p>", 404);
  return r;
}

}  // namespace bridge
