# Round 2 notes (fur + anatomy pass)
- Round-1 script backed up as tools/animals/build_companions_round1.py.bak (5394 / 4478 tris).
- No partial round-2 work was found (script mtime 03:22 = round 1 final; no notes).
- Plan: reference photos (look only) -> reshape plans -> cut skin tessellation to free tris -> fur cards -> repaint atlas -> full render.
- Refs viewed (not stored in repo, /tmp only): Wikimedia Commons Border_Collie_600.jpg, Border_Collie_Macho_Blanco_y_Negro, Black_mackerel_tabby_DSH, Felis_catus-cat_on_snow, Mackerel_tabby_profile, Cat_August_2010-4.
- Done so far (collie): atlas re-laid out (tuftL/tuftS regions), make_cards rewritten (twisted, 1-2 segment locks, host normals),
  `coat()` scatter helper, new strand tufts (fan of thin hairs, no straight card edges), skin tessellation cut (C=20, legs C=8),
  rings fattened for coat mass, shorter/blunter muzzle, new tipped ears, smaller darker eyes. 5168 tris.
- Lesson: flat shingle cards are edge-on at every silhouette -> cards are twisted 20-45 deg about their length.
- TODO: cat (shape, short-fur cards, shared stripe function for card tone), legs, full renders.
- Cat done: rings reshaped (rump above withers, rounder belly, waist), head x1.17 (HeadFrame.k), bigger ears, almond tilted eyes,
  crouched stand pose (lift -0.02, neck forward), stripes as a function of 3D position (cat_fields) shared by painter and card tone (cat_tone),
  ~590 short locks + whiskers. Pre-existing 1-2 mm "out of reach" warnings (collie r6, cat w4/w10/r5) are also in round 1.
- Locks that would go below ground are lifted whole (pose_model.locks_up); check passes (slip 0.0 mm, strides/speeds unchanged).
- still() now writes the 1920x1080 three-panel sheet. Final render: `python3 -I tools/animals/build_companions.py still turntable run preview=/mnt/project-files/trail-dog/round2`
- Final (round 2): collie 5332 tris / cat 4484 tris per pose, 37 poses each, check ok. Deliverables in /mnt/project-files/trail-dog/round2/.
  Run video defaults lowered (2 s a gait, 960x412, 6 samples) because Cycles on 4 CPU cores is ~10-15 s a frame.
- Known weak points: locks still read as feathery shards close up (hard ray-traced shadows), cat face is stylised up close,
  cat "look" pose pinches the neck, collie ears are simple shells, no real CC0 mesh was used (all procedural).

# Round 3 notes (ears, the cat's neck and tail, the collie's legs)
- Judged with small close-up sheets only (8 samples, ~15 s each on 4 cores), written from a scratch root:
  `python3 -I tools/animals/build_companions.py textures models check /tmp/r3`, then `sheet(...)` with `at=` / `dist=` on the part.
  Final stills once: `python3 -I tools/animals/build_companions.py still preview=/mnt/project-files/trail-dog/round3` (about 2 min). No videos.
- Ears (both animals, one builder): a 10-point section with a wall (`wall`, thick at the base), a rolled `rim`, a hollowed face (`cup`),
  the outer edge set back (`lean`), a rounded tip, the first row under the skull's skin and the lower rows lit with the skull's normals (`blend`).
  Cat: wider, cup 0.62, the back painted in the crown's ticked coat shading to a dark tip. Collie: 11 cm, triangular, the top third
  folded over forwards. At 11 cm and folded 128 deg they read as horns: now 9.8 cm, wider, folded 158 deg from 0.42 to 0.80 of their length.
- Cat neck: the hard edge was rings 12/13 crossing (the head was scaled 1.17 about the poll in round 2 and the neck not redrawn: the throat
  ran forward and then back, and the nape stepped up 14 mm). Rings 9-13 redrawn as one line above and below; the trunk's stripes now fade
  into the head's over rings 12.5-13.7 instead of stopping at a line.
- Cat "look": a new joint `nky`, an even twist of every ring from the withers to the skull about the neck's own middle (104 deg), in place
  of 44 + 46 + 50 deg of yaw at three joints 2 cm apart. Lesson: a neck 4 cm long cannot bend 140 deg at centre pivots; it can twist.
- Cat tail: a rest curve (down, an arc, the last third lifting), radius 25 -> 12 mm, 8 sides, a rounded tip (`round`), its root lit as the
  croup (`blend`); `tail_pitch(path, elevations)` gives joint angles for a wanted shape, so walk (upright, hooked), trot (lower, trailing)
  and gallop (a shallow S streaming behind) each have their own shape, and the wave down it is 2-3 times larger. Its hair lies along the bend.
- Collie legs: the round-2 thickening (x1.3 below elbow and hock) is gone above the paws; 15 stations a leg with the point of the elbow,
  a tapering forearm, the wrist's knob and pad, a slighter pastern; stifle, second thigh, hamstring, point of hock, a straight cannon.
  Feathering behind the forearm is 22 longer locks (was 14), a short fringe below the hock. Paw stations, bones and gaits are untouched.
- Kept: file names, poses and frame counts, strides and speeds, atlas layout and size, slip 0.0 mm. The cat's bounding length reads
  0.72 m (was 0.76) only because the tail now hangs in a curve; head and body are the same size.
- Final (round 3): collie 5834 tris / cat 4716 tris per pose, 37 poses each, check ok.
- Remaining weak points: at 6 m from behind the gain is modest (slimmer hind legs, taller ears, a curved tail); a folded collie ear seen
  edge-on from the front is a thin hook; the cat's far ear is edge-on from some angles; a small dark tuft stands up at the cat's tail root
  (there since round 2); in "look" the neck's stripes spiral and the head sits low in the neck seen from the far side; the collie's
  forelegs are still straight seen from the front, and its locks are still shard-like close up; the collie's own "look" pose and
  head-neck join were not touched.
# Round 4 notes (the cat is Bobby)
- The tabby gave way to a real cat, Bobby. Heads sculpted in code did not come to look like him; a shape made by a person from a real cat, with
  his own coat laid over it, did. `bobby.py` builds him; `build_companions.py` poses and checks him as it does the collie.
- The shape: "3d modelling my cat: Fripouille" by guillaume bolis, https://sketchfab.com/3d-models/none-0ab14bf98e754f8d90fe1bf1c84ca66c,
  CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Changed: its head is reshaped, its texture is replaced by Bobby's coat, it has eyes of its own, new joints,
  a brush on its tail, and whiskers. The credit must stay in game/assets/plants/CREDITS.md while he is in the game.
- `bobby/skin.npz` is that skin with its place in the atlas; `bobby/coat.png` his part of the atlas, made from photographs of him: each was warped
  onto the model's front and side views by matching landmarks (corners of the eyes, nose, ears, joints; a thin-plate spline), and each texel took
  its colour from the view that sees it best. The photographs are not in the repo. His irises are drawn, in the colour they have in the photographs.
- His face is his own shape, not the model's: 18 landmarks (corners of the eyes, nose, mouth, chin, cheeks, ears) were solved in three dimensions from
  four photographs at once, with the camera of each, and the head's skin was carried from the model's landmarks to them (radial basis functions).
  The model's face was about 12 % too wide for him, its nose too short and too high.
- Joints: a bone's own weight along each leg, a paw all one piece, his haunches let down on the ground to sit. His walk is 0.40 m a stride
  (`kBreeds` in game/core/companion.cpp must agree).

# Round 5 notes (between the poses)
- The game no longer swaps one pose for the next: all of an animal's poses are one set on the GPU, drawn as a mix of up to four
  (`game/core/companion_body.h`, `PoseMix` in scene.h). A straight line between two poses shortens what turns between them, so there
  must be a pose wherever a joint turns more than 40 degrees or so.
- New poses: "wt", "tr" (a stride halfway between two gaits, `halfway`: a half-and-half mix of a trot and a gallop frame would have the legs
  meet in the middle), "down" (to the sit, one hind foot stepping under and then the other), "glance", "right"/"left" (`turn_spec`: round on the
  spot TURN degrees a stride, a paw on the ground staying where it is), "sitl"/"sitr"/"sittail", and the cat's "leap".
- Every gait now starts as the left hind foot lands (the trot was half a stride out), so that they run together at one phase.
- TURN and HEAD_ROUND are kTurnStep and kHeadRound in companion_body.h; the strides are kBreeds in companion.cpp.
- `game/tests/companion_test.cpp` measures how far the body moves in a frame, and that it never turns without a step.
