// Today's trail: one short ride a day, picked by the date, so there is
// something new to ride tomorrow and nothing to set up. Everyone in the
// house gets the same trail that day, whatever their weight or FTP.
//
// The place changes every day and comes round again only once every other
// has had its turn; the hills and the weather change with it. It's a
// mountain bike ride of kTodayMinutes, and the trail carries on after.
#pragma once
#include "workout.h"

constexpr int kTodayMinutes = 15;

// The ride for a day (localDay in training.h). `gentle`: a rider under 14
// lives here, so everyone's trail has the gentle obstacles. Its ftp and
// mass are fixed, since the road's lengths are worked out from them: the
// rider's own go in once the road is made.
WorkoutSpec todaySpec(long day, bool gentle);
