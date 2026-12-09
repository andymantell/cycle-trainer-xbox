# Plant assets - credits

All models (`*.glb`) and texture atlases (`textures/*`) in this directory are generated
procedurally by `tools/plants/build_plants.py` and its siblings there (`build_utah.py`, `build_broadleaf.py`,
`build_autumn.py`, `build_more.py`, `build_japan.py`, `build_tropic.py`, `build_wild.py`, `build_waterside.py`, `build_last.py`, `build_provence.py`, `build_rainforest.py`, `build_coast.py`, `build_savanna.py`, `build_spring.py`, `build_woodfloor.py`, and `tools/buildings/build_coast_buildings.py` (the "cornish" atlas: engine house, Cornish hedge); numpy painting + generated geometry, exported
with Blender's glTF exporter). No third-party or downloaded assets are used.

Exception: the tiling photo atlases `masonry`, `timber` and `drystone` (`textures/<name>_*`) are CC0 scans from
Poly Haven (polyhaven.com: castle_wall_varriation, weathered_planks, stone_wall), fetched by
`tools/buildings/bridge_textures.py`.
