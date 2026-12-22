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
