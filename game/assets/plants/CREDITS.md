# Plant assets - credits

All models (`*.glb`) and texture atlases (`textures/*`) in this directory are generated
procedurally by `tools/plants/build_plants.py` and its siblings there (`build_utah.py`, `build_broadleaf.py`,
`build_autumn.py`, `build_more.py`, `build_japan.py`, `build_tropic.py`, `build_wild.py`, `build_waterside.py`, `build_last.py`, `build_provence.py`, `build_rainforest.py`, `build_coast.py`, `build_savanna.py`, `build_spring.py`, `build_woodfloor.py`, and `tools/buildings/build_coast_buildings.py` (the "cornish" atlas: engine house, Cornish hedge); numpy painting + generated geometry, exported
with Blender's glTF exporter). Third-party sources are noted below.

Exception: the tiling photo atlases `masonry`, `timber` and `drystone` (`textures/<name>_*`) are CC0 scans from
Poly Haven (polyhaven.com: castle_wall_varriation, weathered_planks, stone_wall), fetched by
`tools/buildings/bridge_textures.py`.

`tools/plants/build_oak.py` (the "oak" atlas; `oak_0..2`, their `_mid` and `_far` twins) grows its skeletons with a
Python port of the branching model of EZ-Tree (https://github.com/dgreenheck/ez-tree, MIT License, Copyright (c) 2024
Daniel Greenheck; the notice is in the script's header). Only the algorithm is used: none of EZ-Tree's leaf or bark
images or presets is shipped. The bark strip is laid from Poly Haven's `jolcham_oak_bark_01` scan (CC0), as the Autumn
and Spring woods' oak bark is. The leaves are painted by the script; the photographs they were painted from
(iNaturalist observations of *Quercus robur* and *Q. petraea*, CC BY / CC BY-NC / CC0) were reference only and are not
in the repository.

`tools/plants/build_woodtrees.py` (the "beech", "hornbeam", "maple" and "silverbirch" atlases; `beech_0..2`,
`hornbeam_0..2`, `maple_0..2`, `silverbirch_0..2`, their `_mid` and `_far` twins) uses the same port of EZ-Tree's
branching model (MIT License, Copyright (c) 2024 Daniel Greenheck; the notice is in the script's header too), its
habits started from the numbers of EZ-Tree's ash and aspen presets; none of EZ-Tree's images is shipped. The beech's
bark strip is laid from Poly Haven's `chinese_hackberry_bark` scan and the field maple's from `tree_bark_03` (both
CC0, polyhaven.com/license), recoloured; the hornbeam's and the silver birch's barks are painted. The leaves are
painted by the script; the photographs they and the trees' habits were made from (iNaturalist research-grade
observations in the UK, CC BY / CC BY-NC / CC0) were reference only and are not in the repository:

| species | licence | attribution | observation |
|---|---|---|---|
| common beech (*Fagus sylvatica*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/115067612 |
| common beech (*Fagus sylvatica*) | cc-by | (c) Jenn Wren, some rights reserved (CC BY) | https://www.inaturalist.org/observations/185704566 |
| common beech (*Fagus sylvatica*) | cc-by-nc | (c) ameliaberger, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/292021109 |
| common beech (*Fagus sylvatica*) | cc-by-nc | (c) philip_fentem, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/212585862 |
| common beech (*Fagus sylvatica*) | cc-by | (c) Nigel Bentley, some rights reserved (CC BY) | https://www.inaturalist.org/observations/79392932 |
| common beech (*Fagus sylvatica*) | cc-by-nc | (c) wconnor19, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/4993862 |
| common beech (*Fagus sylvatica*) | cc-by | (c) libby hepburn, some rights reserved (CC BY) | https://www.inaturalist.org/observations/140941205 |
| common beech (*Fagus sylvatica*) | cc-by | (c) Kieran Roy Powell, some rights reserved (CC BY) | https://www.inaturalist.org/observations/214569460 |
| common beech (*Fagus sylvatica*) | cc-by | (c) Kieran Roy Powell, some rights reserved (CC BY) | https://www.inaturalist.org/observations/214554922 |
| common beech (*Fagus sylvatica*) | cc-by | (c) Y. Liu, some rights reserved (CC BY) | https://www.inaturalist.org/observations/160304732 |
| common beech (*Fagus sylvatica*) | cc-by-nc | (c) simonmorris1965, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/77434157 |
| common beech (*Fagus sylvatica*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/276561790 |
| common beech (*Fagus sylvatica*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/277480466 |
| hornbeam (*Carpinus betulus*) | cc-by | (c) Justin Cormack, some rights reserved (CC BY) | https://www.inaturalist.org/observations/274696004 |
| hornbeam (*Carpinus betulus*) | cc-by-nc | (c) Sidmouth Arboretum, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/71152968 |
| hornbeam (*Carpinus betulus*) | cc-by-nc | (c) Mark Howden, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/159370098 |
| hornbeam (*Carpinus betulus*) | cc-by | (c) ReWild Your School, some rights reserved (CC BY) | https://www.inaturalist.org/observations/166109589 |
| hornbeam (*Carpinus betulus*) | cc-by-nc | (c) rubecula, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/142976723 |
| hornbeam (*Carpinus betulus*) | cc-by-nc | (c) Simon Holloway, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/33860452 |
| hornbeam (*Carpinus betulus*) | cc-by-nc | (c) Neil Taylor, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/353414731 |
| hornbeam (*Carpinus betulus*) | cc-by | (c) Owen and Carol Fawcett., some rights reserved (CC BY) | https://www.inaturalist.org/observations/343288732 |
| hornbeam (*Carpinus betulus*) | cc-by-nc | (c) mot, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/42552033 |
| hornbeam (*Carpinus betulus*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/350476696 |
| field maple (*Acer campestre*) | cc-by | (c) mark beaumont, some rights reserved (CC BY) | https://www.inaturalist.org/observations/210022720 |
| field maple (*Acer campestre*) | cc-by-nc | (c) stonechat, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/191669928 |
| field maple (*Acer campestre*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/280494605 |
| field maple (*Acer campestre*) | cc-by | (c) Mary E. Macaulay, P.Eng., some rights reserved (CC BY) | https://www.inaturalist.org/observations/395188974 |
| field maple (*Acer campestre*) | cc-by-nc | (c) Jon Ball, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/67699561 |
| field maple (*Acer campestre*) | cc-by-nc | (c) sshells17, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/275595538 |
| field maple (*Acer campestre*) | cc-by | (c) Pennie Hedge, some rights reserved (CC BY) | https://www.inaturalist.org/observations/157574922 |
| field maple (*Acer campestre*) | cc-by-nc | (c) Julia Chandler, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/155651717 |
| field maple (*Acer campestre*) | cc-by | (c) Andrew Skotnicki, some rights reserved (CC BY) | https://www.inaturalist.org/observations/114323030 |
| silver birch (*Betula pendula*) | cc-by | (c) Jenn Wren, some rights reserved (CC BY) | https://www.inaturalist.org/observations/193921186 |
| silver birch (*Betula pendula*) | cc-by-nc | (c) nenp_stpetershigh, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/330957437 |
| silver birch (*Betula pendula*) | cc-by-nc | (c) retiredranger, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/70100684 |
| silver birch (*Betula pendula*) | cc-by-nc | (c) Mark D. Read, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/150842049 |
| silver birch (*Betula pendula*) | cc-by-nc | (c) wesker432, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/309521712 |
| silver birch (*Betula pendula*) | cc-by-nc | (c) nenp_stpetershigh, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/330958675 |
| silver birch (*Betula pendula*) | cc-by-nc | (c) chiff_chaff, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/158195845 |
| silver birch (*Betula pendula*) | cc-by-nc | (c) Caroline Wiechmann, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/97281934 |
| silver birch (*Betula pendula*) | cc-by | (c) Iona Cowell, some rights reserved (CC BY) | https://www.inaturalist.org/observations/158644746 |
| silver birch (*Betula pendula*) | cc-by-nc | (c) chairkcg, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/278335000 |
| silver birch (*Betula pendula*) | cc-by | (c) Sivi Sivanesan, some rights reserved (CC BY) | https://www.inaturalist.org/observations/272924130 |
| silver birch (*Betula pendula*) | cc-by-nc | (c) nicolad, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/23615586 |
| silver birch (*Betula pendula*) | cc-by-nc | (c) Kieran Holliday, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/218613366 |
| silver birch (*Betula pendula*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/210697390 |
| silver birch (*Betula pendula*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/206260604 |
| silver birch (*Betula pendula*) | cc-by-nc | (c) joystevens, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/212387908 |
