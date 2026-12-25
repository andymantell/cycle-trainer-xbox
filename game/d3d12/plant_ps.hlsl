// A plant writes down what it is (plant.hlsli), for plant_light_ps.
#include "plant.hlsli"
void main(VOut i, out uint4 a : SV_Target0, out uint4 b : SV_Target1, out float2 vel : SV_Target2) {
  const Plant p = plantAt(i, gradsAt(i));
  writeDown(p, a, b);
  vel = motionAt(i);
}
