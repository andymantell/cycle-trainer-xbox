# Graphics: towards photoreal

Agreed with Andy on 3 December 2026: take the Xbox game as close to
photoreal as the One X allows, replacing nearly everything, and step back
if it doesn't work. The full plan, with reasoning and sources, is a document
outside this repo; this is what the work follows.

Limits (Xbox One UWP in Game mode): Direct3D 12 at feature level 11.0,
shader models 5.1 to 6.4, no ray tracing, 5 GB of memory, full GPU, a weak
CPU. Target: 60 fps at 1080p.

| Stage | What | State |
| --- | --- | --- |
| R0 | GPU timers per pass, linear HDR scene, two frames in flight | done (#10) |
| R1 | Photo materials (triplanar, no UVs needed), BC texture arrays, GGX sun | done (#12) |
| R2 | Cascaded shadows (R2a); physical sky, clouds and matching haze (R2b) | Done (#13, #14) |
| R3 | Bloom and auto exposure (R3a); ambient occlusion (R3b); temporal antialiasing with motion vectors (R3c); tone curve shoulder and grade from the light (R3d) | R3a–c done (#15–#17); R3d this PR |
| R4 | Terrain: GPU LOD, blended photo materials, triplanar cliffs, textured road | R4a, R4b done (#19, #20); GPU LOD still to do |
| R5 | Canyon showcase: the go or step-back point | |
| R6 | Vegetation: instancing, GPU culling, grass, impostors, wind | R6a this PR: textured, alpha-tested canyon plants (cactus, scrub, dry grass) with their own normals, normal maps, cut-out shadows and translucency |
| R7 | Rider and bike: Blender models, skinned pedalling | R7a this PR: detailed textured road and MTB riders and bikes (rigid parts, same pivots) |
| R8 | Water reflections, buildings, animals | |
| R9 | The other 15 biomes | |
| R10 | Volumetric clouds. R10a: a cumulus slab marched in the sky pass. R10b: big cumulus the Horizon Zero Dawn / Frostbite way (`cloud_shape.hlsli`): a weather map, baked Perlin-Worley shape and Worley detail noise (compute, first frame), flat bases and domed, cauliflower tops, sun march with Beer's law and multiple-scattering octaves, rain curtains under shower cells; marched at quarter size, one pixel of each 2 x 2 per frame, rebuilt with reprojection (`clouds_cs`, `clouds_tc_cs`). Shaped by the weather (`CloudLook`, core/weather.h). `--clouds new\|old`; preview off the Xbox: `tools/clouds/preview.js` | R10b this PR |

Each stage merges on its own and keeps the game playable. Every stage ends
with a timing check: `trainer_desktop --shot x.png --frames 60` prints the
GPU's time per pass, and on the Xbox the View button shows it on screen
(it is also logged every 10 s). WARP times in CI mean nothing; real numbers
come from the console and Andy's laptop.

Assets: CC0 materials from Poly Haven and ambientCG; models scripted in
Blender (`game/blender/`).

## Judging progress: the scenery tour

The ride screen's last card, **Scenery tour**, rides itself through every
biome on the mountain bike (and two road legs), stopping about 8 s at each
thing worth seeing: mud, rivers, bridges, villages, gorges, waterfalls,
temples, grazing animals and each kind of trail obstacle. LB/RB skip to the
last/next stop, B ends it. Every frame is timed; the report shows each
place's frame rate and GPU time and is saved as `scenery-tour.txt` in the
app's LocalState. Desktop: `trainer_desktop --mode tour`. Legs and stops:
`core/tour.cpp`.
