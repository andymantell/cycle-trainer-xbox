# Plant assets - credits

All models (`*.glb`) and texture atlases (`textures/*`) in this directory are generated
procedurally by `tools/plants/build_plants.py` and its siblings there (`build_utah.py`, `build_broadleaf.py`,
`build_autumn.py`, `build_more.py`, `build_japan.py`, `build_tropic.py`, `build_wild.py`, `build_waterside.py`, `build_last.py`, `build_provence.py`, `build_rainforest.py`, `build_coast.py`, `build_savanna.py`, `build_spring.py`, `build_woodfloor.py`, and `tools/buildings/build_coast_buildings.py` (the "cornish" atlas: engine house, Cornish hedge); numpy painting + generated geometry, exported
with Blender's glTF exporter). Third-party sources are noted below.

`tools/plants/build_oak.py` (the "oak" atlas; `oak_0..2`, their `_mid` and `_far` twins) grows its skeletons with a
Python port of the branching model of EZ-Tree (https://github.com/dgreenheck/ez-tree, MIT License, Copyright (c) 2024
Daniel Greenheck; the notice is in the script's header). Only the algorithm is used: none of EZ-Tree's leaf or bark
images or presets is shipped. The bark strip is laid from Poly Haven's `jolcham_oak_bark_01` scan (CC0), as the Autumn
and Spring woods' oak bark is. The leaves are painted by the script; the photographs they were painted from
(iNaturalist observations of *Quercus robur* and *Q. petraea*, CC BY / CC BY-NC / CC0) were reference only and are not
in the repository.
