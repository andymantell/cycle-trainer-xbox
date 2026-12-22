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
// The models are flipbooks (tools/animals/build_companions.py): 12 frames
// of the walk ("mam_collie_w0"..), 10 of the trot, 12 of the gallop, and
// "_stand", "_look", "_sit".
#pragma once
#include "rl.h"

struct Stage;
class SceneSink;

enum class CompanionKind { None = 0, Dog, Cat };
constexpr int kCompanions = 3;
const char* companionName(CompanionKind k);  // "Nobody", "Trail dog", "Trail cat"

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

  enum class Gait { Stand, Look, Sit, Walk, Trot, Run };
  Gait gait() const { return gait_; }
  float lead() const { return lead_; }
  float speed() const { return v_; }
  float side() const { return off_; }  // m right of the line
  Vector3 pos() const { return pos_; }
  Vector3 facing() const { return fwd_; }

 private:
  CompanionKind kind_ = CompanionKind::None;
  Gait gait_ = Gait::Stand;
  bool placed_ = false;
  float lead_ = 0, v_ = 0, off_ = 0;
  int side_ = 1;        // the edge it lets the rider by on
  float phase_ = 0;     // through the stride, 0..1
  float still_ = 0;     // seconds stopped
  float turn_ = 0;      // 0 along the trail, 1 round to look at the rider
  float time_ = 0;
  Vector3 pos_{}, fwd_{1, 0, 0};
  void stand(const Stage& st, float s, float dt);
};
