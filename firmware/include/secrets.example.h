// Copy this file to secrets.h in the same folder and fill it in.
// secrets.h is git-ignored: never commit it, and never paste it anywhere.
#pragma once
#define WIFI_SSID "your network"
#define WIFI_PASSWORD "your password"

// The Xbox's Device Portal (Dev Mode), for the Launch button. Leave the user
// empty to hide the button. XBOX_HOST is optional: an address or a name such
// as "XBOXONE"; empty means find the console by itself (see src/xbox_launch.h).
#define XBOX_PORTAL_USER ""
#define XBOX_PORTAL_PASSWORD ""
#define XBOX_HOST ""
// Optional: the console's Live ID (Settings > System > Console info, or
// learned by the bridge the first time it launches the game), to wake it
// from sleep. The console's power mode must be Sleep, not Shutdown.
#define XBOX_LIVE_ID ""
