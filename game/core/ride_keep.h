// Keeping rides: filing a finished ride for its profile, and picking up a
// ride that was cut short (a crash, a power cut, the window closed) from
// the journal the ride log writes as it goes (see RideLog::journal).
#pragma once
#include <string>
#include <vector>

#include "profile.h"
#include "ride_log.h"

// Where a profile's ride in progress is written while it is ridden.
std::string journalPath(const Profiles& ps, const Profile& p);

// Files a ride (as the end of a ride does in main.cpp): its summary into the profile's rides.json, and its FIT
// file beside it, or into pending/ for Strava when the profile uploads
// and a real trainer made all the power (`real`). False if the summary
// couldn't be saved. `queued` is set to whether it now waits for Strava.
bool keepRide(const Profiles& ps, const Profile& p, const RideSummary& s, const std::vector<RideSample>& samples,
              bool real, bool* queued = nullptr);

// Rides left in progress by a run that never finished them: each one long
// enough to count is filed as keepRide would, and its journal removed.
// Returns how many were filed. Call at start-up, before any ride.
int recoverRides(const Profiles& ps);

// Where a ride's FIT file waits for Strava (the upload queue is phase 2).
inline std::string pendingDir(const Profiles& ps, const Profile& p) { return ps.ridesDir(p) + "/pending"; }

// Whether this ride could go to Strava: the profile is connected and
// uploads, the app has its Strava id, and a real trainer made the power.
inline bool canUpload(const Profiles& ps, const Profile& p, bool real) {
  return real && p.strava.connected() && p.strava.enabled && ps.app.stravaReady();
}
// After the rider says yes: moves the ride's FIT file (kept by keepRide
// with real false) from beside the rides into pending/. False if it isn't there.
bool queueForStrava(const Profiles& ps, const Profile& p, long start);
