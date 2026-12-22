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
- The tabby gave way to a real cat, Bobby, from two photographs of him (kept out of the repo; only his left side shows, both sides wear it).
  His marks are `cat_fields`: saddle edge from the nape to the elbow, the white wedge on the thigh, black down to the hock, mask, blaze, collar,
  two arcs of white hairs on the flank. Deeper chest, thicker neck and legs, a rounder head with a short muzzle, bigger eyes, a brush of a
  tail carried up (`_CAT_GREET`) standing and looking back. The coat's relief is halved (it read as wrinkles on white).
- Weak points: the ears' insides still go brownish at the tip, the white hairs over the eyes are thick, the hock is angular in the stand.
- The head is a sculpt (`cat_face`): a smooth union of skull, cheeks, brows, bridge, muzzle, whisker pads, chin and nose leather, less the eye
  sockets and nostrils, as signed distances. `cat_sculpt` lays the skin on it by rays from inside, its rows closest together at the tip of
  the nose; the painter finds the nose, nostrils and lips from the same distances. Eyeballs sit in the sockets under modelled lids
  (`eye_lids`). No separate jaw: his mouth is shut. 6,958 triangles a pose (the budget for both animals is now 8,000).
- Third pass: the muzzle 8 mm longer and wider, one full line of flesh from the cheekbone to the whisker pads, the temples filled and the sockets
  shallow, so that no part of the face reads as sucked in. When the face's surface moves, move the eyes (`pl["eye"]["at"]`) with it: their
  fronts stand about 1 mm proud of where the skin would be. Ears wider with round tips, pale inside, white hairs across them.
- Fourth pass, against photographs from the same angles (views 93,0; 74,26; 130,12; 172,0): the head carried 15 degrees higher (`HeadFrame`),
  the crown flat with the ears on its corners, the muzzle drawn out another 9 mm, eyes a quarter larger with an almond opening and all iris,
  ears painted black at the base, white hairs over the inner half and pink along the outer edge (`mirror`: both ears wear the same picture),
  and the head's part of the atlas made two and a half times the size.
