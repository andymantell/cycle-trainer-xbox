// A stage: one block of land of the ride, about 4 km of road with its
// land and scenery. Stages are built on a worker thread from the workout
// stream, one ahead of the rider, then sent to the GPU a slice per frame
// while the rider is still on the stage before, so the swap itself
// uploads nothing.
#pragma once
#include <future>
#include <memory>

#include "course.h"
#include "road.h"
#include "route.h"
#include "scenery.h"
#include "sky_map.h"
#include "soundscape.h"
#include "terrain.h"
#include "upload_queue.h"
#include "wind.h"
#include "workout.h"

struct Stage {
  int index = 0;
  Course course;
  Road road;
  std::unique_ptr<Terrain> terrain;
  Scenery scenery;
  Vector2 windWay{0.8f, 0.6f};  // the way the air moves, all the ride long (stage_view.h stageWindWay)
  WindMap wind;      // where the wind gets to (wind.h)
  SkyMap sky;        // how much of the sky its hollows see (sky_map.h)
  Soundscape sound;  // what can be heard where along it (soundscape.h)
  bool uploaded = false;  // all of it on the GPU, ready to draw
  float buildMs = 0;
  // How the upload went: frames it took, the vertices sent, and the
  // longest any one frame's slice took.
  int uploadFrames = 0;
  long uploadVerts = 0;
  float uploadWorstMs = 0;

  void upload();  // all at once (or whatever is left), e.g. behind a loading screen
  // The same on every core (a load, with nothing else to do): what is left,
  // at once. The first stage of a load, from the main thread.
  void uploadOnAllCores();
  // Up to `budget` vertices' worth of meshes this frame; true once it's all up.
  bool uploadSome(long budget);
  // The same, for about `ms` milliseconds of the calling thread's time.
  bool uploadFor(float ms);
  void unload();  // also safe part way through an upload

  // Full detail for the scenery tiles within kStreamIn of `focus`, nearest
  // first, up to `budget` vertices this frame (0: all of them); tiles past
  // kStreamOut are freed. Only once uploaded. Returns the vertices sent.
  // scale: of kStreamIn and kStreamOut (the render quality's streamScale).
  // async: the meshes are made on a thread of their own and put in place on
  // a later call (the ride's, each frame); without, here and now (a jump,
  // a shot, a load).
  long streamNear(Vector3 focus, long budget, float scale = 1, bool async = false);
  ~Stage();
  long nearPending = -1;  // vertices of full detail in range still to send (-1: not looked yet)
  long nearResident = 0;  // vertices of full detail on the GPU

 private:
  UploadQueue queue_;
  bool queued_ = false;
  // The near tiles being sent up on the streaming thread, and what they
  // became (Stage::streamNear, async).
  struct Streamed {
    Tile* tile;
    Mesh mesh;
  };
  std::future<std::vector<Streamed>> streaming_;
  std::vector<Tile*> inFlight_;
  long landStreamed();  // what the thread finished, put in place (waits for it)
  void queueAll();
};


// The ride's road, stage after stage: the courses the game rides, in order.
// classic: a named route (the spec's `route`, or the first course if it
// names none) as made, then the free road on from its finish.
struct Journey {
  WorkoutStream stream;
  bool classic = false;
  const Route* route = nullptr;
  int built = 0;           // stages handed out so far
  int leg = 0;             // the route's stage to hand out next (past the last: none)
  std::vector<int> legs;   // the ones handed out, in order
  float elevation = 1450;  // where the next stage starts
  Journey(const WorkoutSpec& spec, bool classic_);
  // How far along the ride the route's finish line is (0: no route).
  float finishAt() const;
  Course nextCourse();
};

// CPU only; call preloadParts() first.
// trim, density: see buildScenery; smooth: the land's shading (see Terrain).
std::unique_ptr<Stage> buildStage(Course course, int index, bool trim = true, float density = 1, bool smooth = false);
std::future<std::unique_ptr<Stage>> buildStageAsync(Course course, int index, float density = 1, bool smooth = false);

// A made-up col name for a climb, from its seed.
std::string colName(unsigned seed);
