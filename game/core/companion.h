// The trail dog (or cat) that comes along on a ride: it runs the trail ahead
// of the rider, walking, trotting or galloping as the pace asks. How far
// ahead says how the ride's going: with a best time on this trail to beat
// it's close in front while the rider keeps up that pace, and from where they
// drop off it runs on ahead at it, till they catch it again (Pacer, ghost.h;
// never so far that it's lost). With none it just keeps a little way in front.
//
// If the rider outruns it, down a fast descent, it's let past at the
// trail's edge and catches up again.
//
// Now and then it dashes on ahead, gets up on a boulder, a stump, a log or a
// wall beside the trail (perches.h; the dog, or where there's nothing to
// climb, sits at the trail's edge), turns to face the rider and watches
// them come by, then jumps down and catches them up. Not while the rider's
// chasing their best: how far ahead it is means something then.
//
// How it gets from one pose to the next is companion_body.h's.
#pragma once
#include "companion_body.h"
#include "perches.h"
#include "rl.h"

struct Stage;
class SceneSink;

enum class CompanionKind { None = 0, Dog, Cat };
constexpr int kCompanions = 3;
const char* companionName(CompanionKind k);  // "Nobody", "Trail dog", "Bobby"

class Companion {
 public:
  // Who comes along (its models are sent to the GPU the first time).
  void choose(CompanionKind k);
  CompanionKind kind() const { return kind_; }
  // Onto the trail ahead of a rider at s: a ride starting, a jump along it.
  void place(const Stage& st, float s, float lead = kClose + 2);
  // The stage just changed under the rider, now at s: carries on as it was.
  void newStage(const Stage& st, float s);
  // The rider at s, at speed (m/s). `ahead`: how far up the trail the
  // rider's best pace has got, m (0: they're with it); kNoPace with none.
  static constexpr float kNoPace = -1e9f;
  void update(const Stage& st, float s, float speed, float ahead, float dt);
  // Seen from behind the rider (the chase camera), it runs this much further
  // on, m: any nearer and their own back hides it.
  static constexpr float kChaseFurther = 6;
  float further = 0;
  void draw(SceneSink& out, bool shadow, Vector3 eye, const Matrix& camViewProj) const;

  static constexpr float kClose = 5, kFar = 24;  // m in front of the rider
  // Where it means to be, m in front.
  static float leadFor(float ahead, float time);

  // Off on its own to a perch and back, as above.
  bool errands = true;  // whether it ever goes
  enum class Errand { None, Dash, Up, Watch, Down };
  Errand errand() const { return errand_; }
  bool onPerch() const { return errand_ == Errand::Watch && climbs_; }
  // Sat on that perch already, watching the rider at s (a picture).
  void sitOn(const Stage& st, const Perch& p, float s);
  // Just setting off for that perch, from its place in front of the rider at s (a film).
  void goTo(const Stage& st, const Perch& p, float s);

  enum class Gait { Stand, Look, Sit, Walk, Trot, Run };
  Gait gait() const;
  float lead() const { return lead_; }
  float speed() const { return v_; }
  float side() const { return off_; }  // m right of the line
  Vector3 pos() const { return pos_; }
  Vector3 facing() const { return fwd_; }
  Vector3 watching() const;  // the way its head is turned
  const CompanionBody& body() const { return body_; }
  const CompanionPoses& poses() const;
  Matrix where() const;      // the model's place

 private:
  CompanionKind kind_ = CompanionKind::None;
  CompanionBody body_;
  bool placed_ = false;
  float lead_ = 0, v_ = 0, off_ = 0;
  int side_ = 1;        // the edge it lets the rider by on
  float still_ = 0;     // seconds stopped
  bool about_ = false;  // turned from the trail, to the rider behind
  float lift_ = 0;      // m up, for its feet to clear the ground as it pitches in a jump
  float time_ = 0;
  Vector3 pos_{}, fwd_{1, 0, 0};
  void stand(const Stage& st, float s, float dt);

  Errand errand_ = Errand::None;
  Perch perch_{};
  bool climbs_ = false;  // up on something, not at the trail's edge
  bool loose_ = false;   // off the trail, or on its way back to it
  float next_ = 0;       // seconds till it thinks of going again
  float for_ = 0;        // seconds into this part of it
  int looked_ = 0;       // times it found nothing to climb
  Vector3 from_{}, to_{};  // the jump
  bool setOff(const Stage& st, float s, float speed);
  bool edgeSpot(const Stage& st, float s, Perch* p) const;
  void runErrand(const Stage& st, float s, float speed, float dt);
  void act(CompanionBody::Act a, float pace, float round, float dt);
  // Round on the spot, step by step, to face dir (within `near` radians): whether it does.
  bool stepRound(Vector3 dir, float near, float fastest, float dt);
  // The jump that has begun, for_ seconds into the air (below 0: crouching to it).
  void fly(const Perch::Spot& of, const Perch::Spot& to, float s, float dt);
  void head(Vector3 was, float slope, float dt);
};
