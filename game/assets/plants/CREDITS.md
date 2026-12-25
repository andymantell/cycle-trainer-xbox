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

The same trees in autumn (`tools/plants/build_oak.py autumn`, `tools/plants/build_woodtrees.py autumn`: the "oakau",
"beechau", "hornbeamau", "mapleau" and "silverbirchau" atlases; `oakau_0..2`, `beechau_0..2`, `hornbeamau_0..2`,
`mapleau_0..2`, `silverbirchau_0..2`, their `_mid` and `_far` twins) are the same skeletons and the same painted leaves,
turned in colour and thinned; the barks are the spring atlases' own. The photographs the autumn colours were taken from
(iNaturalist research-grade observations in the UK, October and November, CC BY / CC BY-NC / CC0) were reference only
and are not in the repository:

| species | licence | attribution | observation |
|---|---|---|---|
| pedunculate / sessile oak (*Quercus robur*, *Q. petraea*) | cc-by | (c) Owen and Carol Fawcett., some rights reserved (CC BY) | https://www.inaturalist.org/observations/247900401 |
| pedunculate / sessile oak (*Quercus robur*, *Q. petraea*) | cc-by-nc | (c) partonez, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/251885482 |
| pedunculate / sessile oak (*Quercus robur*, *Q. petraea*) | cc-by | (c) Aaron Wallace, some rights reserved (CC BY) | https://www.inaturalist.org/observations/251199565 |
| pedunculate / sessile oak (*Quercus robur*, *Q. petraea*) | cc-by-nc | (c) Andrew Jacobs, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/251353002 |
| pedunculate / sessile oak (*Quercus robur*, *Q. petraea*) | cc-by-nc | (c) sinit1000, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/253057832 |
| pedunculate / sessile oak (*Quercus robur*, *Q. petraea*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/63041967 |
| common beech (*Fagus sylvatica*) | cc-by-nc | (c) Dave Roberts, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/148998543 |
| common beech (*Fagus sylvatica*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/143378402 |
| common beech (*Fagus sylvatica*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/63753530 |
| common beech (*Fagus sylvatica*) | cc-by-nc | (c) styas20, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/64109158 |
| common beech (*Fagus sylvatica*) | cc-by | (c) joshuadaly, some rights reserved (CC BY) | https://www.inaturalist.org/observations/64856581 |
| common beech (*Fagus sylvatica*) | cc-by-nc | (c) Przemek, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/408686667 |
| common beech (*Fagus sylvatica*) | cc-by | (c) nmiroch, some rights reserved (CC BY) | https://www.inaturalist.org/observations/414339161 |
| hornbeam (*Carpinus betulus*) | cc-by-nc | (c) Cowcornerman, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/186893509 |
| hornbeam (*Carpinus betulus*) | cc-by-nc | (c) Maryna Sidarovich, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/413351238 |
| hornbeam (*Carpinus betulus*) | cc-by-nc | (c) shanipet, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/97624543 |
| hornbeam (*Carpinus betulus*) | cc-by-nc | (c) The Environment and Me (TEaM), some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/248747116 |
| hornbeam (*Carpinus betulus*) | cc-by-nc | (c) anthonyrking, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/328545741 |
| field maple (*Acer campestre*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/18032984 |
| field maple (*Acer campestre*) | cc-by-nc | (c) Ali, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/97580644 |
| field maple (*Acer campestre*) | cc-by | (c) Chris Kirby-Lambert, some rights reserved (CC BY) | https://www.inaturalist.org/observations/415262231 |
| field maple (*Acer campestre*) | cc-by | (c) Ewan Shilland, some rights reserved (CC BY) | https://www.inaturalist.org/observations/417735639 |
| field maple (*Acer campestre*) | cc-by | (c) Daniel Cahen, some rights reserved (CC BY) | https://www.inaturalist.org/observations/64818750 |
| field maple (*Acer campestre*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/191401155 |
| silver birch (*Betula pendula*) | cc-by-nc | (c) Edo, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/98803165 |
| silver birch (*Betula pendula*) | cc-by | (c) Sean Hartnett, some rights reserved (CC BY) | https://www.inaturalist.org/observations/190945283 |
| silver birch (*Betula pendula*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/35829274 |
| silver birch (*Betula pendula*) | cc-by-nc | (c) Kelsey Green, some rights reserved (CC BY-NC) | https://www.inaturalist.org/observations/247283695 |

## Rotorua's trees at their real size (tools/plants/build_rotorua_trees.py)

Reference photographs only (not shipped): New Zealand observations on iNaturalist, which shaped the coast redwoods
(sequoia_), radiata pines (radiata_) and kanuka (kunzea_), with the Volcano stage's own reference sheet. The leaves and
barks are painted (build_rotorua.py's brushes), the barks given the Poly Haven scans metasequoia_bark, pine_bark and
chinese_cedar_bark (CC0).

| species | licence | attribution | observation |
|---|---|---|---|
| coast redwood (*Sequoia sempervirens*) | cc-by | (c) Peter Cooper, some rights reserved (CC BY) | https://www.inaturalist.org/observations/363235736 |
| coast redwood (*Sequoia sempervirens*) | cc-by | (c) Peter Cooper, some rights reserved (CC BY) | https://www.inaturalist.org/observations/363235736 |
| coast redwood (*Sequoia sempervirens*) | cc-by | (c) Joe Dillon, some rights reserved (CC BY) | https://www.inaturalist.org/observations/237594831 |
| coast redwood (*Sequoia sempervirens*) | cc-by | (c) Joe Dillon, some rights reserved (CC BY) | https://www.inaturalist.org/observations/237594831 |
| coast redwood (*Sequoia sempervirens*) | cc-by | (c) boytouchgrass, some rights reserved (CC BY) | https://www.inaturalist.org/observations/236423950 |
| radiata pine (*Pinus radiata*) | cc-by | (c) Jon Sullivan, some rights reserved (CC BY) | https://www.inaturalist.org/observations/948856 |
| radiata pine (*Pinus radiata*) | cc-by | (c) Andy McKay, some rights reserved (CC BY) | https://www.inaturalist.org/observations/108846933 |
| radiata pine (*Pinus radiata*) | cc-by | (c) Joe Dillon, some rights reserved (CC BY) | https://www.inaturalist.org/observations/114039019 |
| kanuka (*Kunzea*) | cc-by | (c) John Barkla, some rights reserved (CC BY) | https://www.inaturalist.org/observations/10286458 |
| kanuka (*Kunzea*) | cc-by | (c) Alice Shanks, some rights reserved (CC BY) | https://www.inaturalist.org/observations/18468750 |
| kanuka (*Kunzea*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/9108211 |
| kanuka (*Kunzea*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/9108211 |
| kanuka (*Kunzea*) | cc-by | (c) John Barkla, some rights reserved (CC BY) | https://www.inaturalist.org/observations/1017321 |
| kanuka (*Kunzea*) | cc-by | (c) Jon Sullivan, some rights reserved (CC BY) | https://www.inaturalist.org/observations/12570196 |
| kanuka (*Kunzea*) | cc-by | (c) Barrie, some rights reserved (CC BY) | https://www.inaturalist.org/observations/103604551 |
| kanuka (*Kunzea*) | cc-by | (c) Mitch Van Dyke, some rights reserved (CC BY) | https://www.inaturalist.org/observations/328110300 |
| kanuka (*Kunzea*) | cc-by | (c) Mitch Van Dyke, some rights reserved (CC BY) | https://www.inaturalist.org/observations/328110300 |

## The Alpine stage's trees at their real size (tools/plants/build_alpine_trees.py)

Reference photographs only (not shipped): Swiss and Austrian observations on iNaturalist, which shaped the Norway
spruces (spruce_), European larches (larch_) and Swiss stone pines (arolla_). The leaves and barks are painted (in the
style of build_rotorua.py's brushes), the barks given the Poly Haven scans pine_bark (spruce), metasequoia_bark (larch)
and chinese_cedar_bark (arolla, greyed) (CC0).

| species | licence | attribution | observation |
|---|---|---|---|
| Norway spruce (*Picea abies*) | cc-by | (c) Valentin Moser, some rights reserved (CC BY) | https://www.inaturalist.org/observations/272242114 |
| Norway spruce (*Picea abies*) | cc-by | (c) Nick Kleinschmidt, some rights reserved (CC BY) | https://www.inaturalist.org/observations/98631831 |
| Norway spruce (*Picea abies*) | cc-by | (c) Dave Richardson, some rights reserved (CC BY) | https://www.inaturalist.org/observations/125786817 |
| Norway spruce (*Picea abies*) | cc-by | (c) Gabriel Mayrhofer, some rights reserved (CC BY) | https://www.inaturalist.org/observations/47554945 |
| Norway spruce (*Picea abies*) | cc-by | (c) Christian Berg, some rights reserved (CC BY) | https://www.inaturalist.org/observations/62330389 |
| Norway spruce (*Picea abies*) | cc-by | (c) norgram, some rights reserved (CC BY) | https://www.inaturalist.org/observations/155226770 |
| Norway spruce (*Picea abies*) | cc-by | (c) Codrin Bucur, some rights reserved (CC BY) | https://www.inaturalist.org/observations/195160022 |
| Norway spruce (*Picea abies*) | cc-by | (c) Heiko Weber, some rights reserved (CC BY) | https://www.inaturalist.org/observations/204971001 |
| Norway spruce (*Picea abies*) | cc-by | (c) Juraj Ahel, some rights reserved (CC BY) | https://www.inaturalist.org/observations/99278141 |
| Norway spruce (*Picea abies*) | cc-by | (c) Dave Richardson, some rights reserved (CC BY) | https://www.inaturalist.org/observations/125786817 |
| Norway spruce (*Picea abies*) | cc-by | (c) Gabriel Mayrhofer, some rights reserved (CC BY) | https://www.inaturalist.org/observations/47554945 |
| Norway spruce (*Picea abies*) | cc-by | (c) Codrin Bucur, some rights reserved (CC BY) | https://www.inaturalist.org/observations/105428525 |
| Norway spruce (*Picea abies*) | cc-by | (c) Heiko Weber, some rights reserved (CC BY) | https://www.inaturalist.org/observations/204971001 |
| Norway spruce (*Picea abies*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/145963274 |
| European larch (*Larix decidua*) | cc-by | (c) Karsten Rohweder, some rights reserved (CC BY) | https://www.inaturalist.org/observations/35532973 |
| European larch (*Larix decidua*) | cc-by | (c) ahabo, some rights reserved (CC BY) | https://www.inaturalist.org/observations/124635826 |
| European larch (*Larix decidua*) | cc-by | (c) Jens-Christian Svenning, some rights reserved (CC BY) | https://www.inaturalist.org/observations/126778246 |
| European larch (*Larix decidua*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/155603151 |
| European larch (*Larix decidua*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/155603151 |
| European larch (*Larix decidua*) | cc-by | (c) Codrin Bucur, some rights reserved (CC BY) | https://www.inaturalist.org/observations/195160124 |
| European larch (*Larix decidua*) | cc-by | (c) Jens-Christian Svenning, some rights reserved (CC BY) | https://www.inaturalist.org/observations/373153117 |
| European larch (*Larix decidua*) | cc-by | (c) Jason Grant, some rights reserved (CC BY) | https://www.inaturalist.org/observations/50452794 |
| European larch (*Larix decidua*) | cc-by | (c) Jason Grant, some rights reserved (CC BY) | https://www.inaturalist.org/observations/84187014 |
| European larch (*Larix decidua*) | cc-by | (c) Marco Mussita, some rights reserved (CC BY) | https://www.inaturalist.org/observations/297285138 |
| European larch (*Larix decidua*) | cc-by | (c) Larissa Schatz, some rights reserved (CC BY) | https://www.inaturalist.org/observations/187469810 |
| European larch (*Larix decidua*) | cc-by | (c) Sylvain Eichhorn, some rights reserved (CC BY) | https://www.inaturalist.org/observations/366415150 |
| Swiss stone pine (*Pinus cembra*) | cc-by | (c) Bob, some rights reserved (CC BY) | https://www.inaturalist.org/observations/337960214 |
| Swiss stone pine (*Pinus cembra*) | cc-by | (c) Ben Costamagna, some rights reserved (CC BY) | https://www.inaturalist.org/observations/266139839 |
| Swiss stone pine (*Pinus cembra*) | cc-by | (c) E. A., some rights reserved (CC BY) | https://www.inaturalist.org/observations/249185596 |
| Swiss stone pine (*Pinus cembra*) | cc-by | (c) Wolfgang Jauch, some rights reserved (CC BY) | https://www.inaturalist.org/observations/118928341 |
| Swiss stone pine (*Pinus cembra*) | cc-by | (c) Daniel Linzbauer, some rights reserved (CC BY) | https://www.inaturalist.org/observations/125409561 |
| Swiss stone pine (*Pinus cembra*) | cc-by | (c) Ben Costamagna, some rights reserved (CC BY) | https://www.inaturalist.org/observations/298141589 |
| Swiss stone pine (*Pinus cembra*) | cc-by | (c) Rolf A. Engelmann, some rights reserved (CC BY) | https://www.inaturalist.org/observations/299542069 |
| Swiss stone pine (*Pinus cembra*) | cc-by | (c) Milan Chytrý, some rights reserved (CC BY) | https://www.inaturalist.org/observations/196052850 |
| Swiss stone pine (*Pinus cembra*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/382042230 |
| Swiss stone pine (*Pinus cembra*) | cc-by | (c) Christian Berg, some rights reserved (CC BY) | https://www.inaturalist.org/observations/51511762 |
| Swiss stone pine (*Pinus cembra*) | cc-by | (c) Vladimír Fuka, some rights reserved (CC BY) | https://www.inaturalist.org/observations/132583318 |
| Swiss stone pine (*Pinus cembra*) | cc-by | (c) E. A., some rights reserved (CC BY) | https://www.inaturalist.org/observations/249185596 |
| Swiss stone pine (*Pinus cembra*) | cc-by | (c) Rolf A. Engelmann, some rights reserved (CC BY) | https://www.inaturalist.org/observations/299542069 |
| Swiss stone pine (*Pinus cembra*) | cc-by | (c) Codrin Bucur, some rights reserved (CC BY) | https://www.inaturalist.org/observations/194967821 |
| Swiss stone pine (*Pinus cembra*) | cc-by | (c) Codrin Bucur, some rights reserved (CC BY) | https://www.inaturalist.org/observations/194967821 |

## The Fjords stage's trees at their real size (tools/plants/build_fjord_trees.py)

Reference photographs only (not shipped): Norwegian observations on iNaturalist, which shaped the downy birches
(downybirch_), Scots pines (nordpine_) and rowans (rowan_). The leaves and barks are painted (build_woodtrees.py's
leaf blade and spray planner; needle brushes in the style of build_rotorua.py's). The downy birch's bark is painted
throughout (no birch scan); the Scots pine's is the Poly Haven scan pine_bark in three stretches (grey-brown plates,
tawny, orange) and the rowan's sakura_bark, greyed (CC0).

| species | licence | attribution | observation |
|---|---|---|---|
| downy birch (*Betula pubescens*) | cc-by | (c) Anders Gravbrøt Finstad, some rights reserved (CC BY) | https://www.inaturalist.org/observations/18397879 |
| downy birch (*Betula pubescens*) | cc-by | (c) Rukaya Johaadien, some rights reserved (CC BY) | https://www.inaturalist.org/observations/55895911 |
| downy birch (*Betula pubescens*) | cc-by | (c) nbasargin, some rights reserved (CC BY) | https://www.inaturalist.org/observations/130851330 |
| downy birch (*Betula pubescens*) | cc-by | (c) nbasargin, some rights reserved (CC BY) | https://www.inaturalist.org/observations/130851330 |
| downy birch (*Betula pubescens*) | cc-by | (c) Olav Skarpaas, some rights reserved (CC BY) | https://www.inaturalist.org/observations/58884184 |
| downy birch (*Betula pubescens*) | cc-by | (c) Paweł Zuzelski, some rights reserved (CC BY) | https://www.inaturalist.org/observations/294007955 |
| downy birch (*Betula pubescens*) | cc-by | (c) Jens-Christian Svenning, some rights reserved (CC BY) | https://www.inaturalist.org/observations/88156506 |
| downy birch (*Betula pubescens*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/6979730 |
| downy birch (*Betula pubescens*) | cc-by | (c) Paweł Zuzelski, some rights reserved (CC BY) | https://www.inaturalist.org/observations/294010300 |
| downy birch (*Betula pubescens*) | cc-by | (c) Paweł Zuzelski, some rights reserved (CC BY) | https://www.inaturalist.org/observations/294009824 |
| downy birch (*Betula pubescens*) | cc-by | (c) Wolfgang Jauch, some rights reserved (CC BY) | https://www.inaturalist.org/observations/17900059 |
| downy birch (*Betula pubescens*) | cc-by | (c) Jens-Christian Svenning, some rights reserved (CC BY) | https://www.inaturalist.org/observations/87864116 |
| downy birch (*Betula pubescens*) | cc-by | (c) Nathan May, some rights reserved (CC BY) | https://www.inaturalist.org/observations/392241959 |
| downy birch (*Betula pubescens*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/132192038 |
| downy birch (*Betula pubescens*) | cc-by | (c) Michelle Norcéide, some rights reserved (CC BY) | https://www.inaturalist.org/observations/303195356 |
| downy birch (*Betula pubescens*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/65077678 |
| Scots pine (*Pinus sylvestris*) | cc-by | (c) Георгий Виноградов (Georgy Vinogradov), some rights reserved (CC BY) | https://www.inaturalist.org/observations/20341914 |
| Scots pine (*Pinus sylvestris*) | cc-by | (c) Adi Peter, some rights reserved (CC BY) | https://www.inaturalist.org/observations/235685172 |
| Scots pine (*Pinus sylvestris*) | cc-by | (c) Rukaya Johaadien, some rights reserved (CC BY) | https://www.inaturalist.org/observations/55897171 |
| Scots pine (*Pinus sylvestris*) | cc-by | (c) jabo0021, some rights reserved (CC BY) | https://www.inaturalist.org/observations/56033330 |
| Scots pine (*Pinus sylvestris*) | cc-by | (c) Paulius Rupšas, some rights reserved (CC BY) | https://www.inaturalist.org/observations/356818336 |
| Scots pine (*Pinus sylvestris*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/7435813 |
| Scots pine (*Pinus sylvestris*) | cc-by | (c) Paweł Zuzelski, some rights reserved (CC BY) | https://www.inaturalist.org/observations/294008330 |
| Scots pine (*Pinus sylvestris*) | cc-by | (c) Demian Hiß, some rights reserved (CC BY) | https://www.inaturalist.org/observations/196990311 |
| Scots pine (*Pinus sylvestris*) | cc-by | (c) Rosario Douglas, some rights reserved (CC BY) | https://www.inaturalist.org/observations/168089155 |
| Scots pine (*Pinus sylvestris*) | cc-by | (c) ragnvald, some rights reserved (CC BY) | https://www.inaturalist.org/observations/1626767 |
| Scots pine (*Pinus sylvestris*) | cc-by | (c) Nikolaus Helmer, some rights reserved (CC BY) | https://www.inaturalist.org/observations/406837041 |
| Scots pine (*Pinus sylvestris*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/55779543 |
| Scots pine (*Pinus sylvestris*) | cc-by | (c) Paweł Zuzelski, some rights reserved (CC BY) | https://www.inaturalist.org/observations/294009898 |
| Scots pine (*Pinus sylvestris*) | cc-by | (c) Jens-Christian Svenning, some rights reserved (CC BY) | https://www.inaturalist.org/observations/88156452 |
| Scots pine (*Pinus sylvestris*) | cc-by | (c) Paulius Rupšas, some rights reserved (CC BY) | https://www.inaturalist.org/observations/356814774 |
| Scots pine (*Pinus sylvestris*) | cc-by | (c) Hilary Rose Dawson, some rights reserved (CC BY) | https://www.inaturalist.org/observations/168094992 |
| Scots pine (*Pinus sylvestris*) | cc-by | (c) Rosario Douglas, some rights reserved (CC BY) | https://www.inaturalist.org/observations/168089155 |
| rowan (*Sorbus aucuparia*) | cc-by | (c) Josiah Londerée, some rights reserved (CC BY) | https://www.inaturalist.org/observations/220062714 |
| rowan (*Sorbus aucuparia*) | cc-by | (c) Paulius Rupšas, some rights reserved (CC BY) | https://www.inaturalist.org/observations/356813330 |
| rowan (*Sorbus aucuparia*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/222890587 |
| rowan (*Sorbus aucuparia*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/222890587 |
| rowan (*Sorbus aucuparia*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/60538716 |
| rowan (*Sorbus aucuparia*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/299619965 |
| rowan (*Sorbus aucuparia*) | cc-by | (c) jabo0021, some rights reserved (CC BY) | https://www.inaturalist.org/observations/26865318 |
| rowan (*Sorbus aucuparia*) | cc-by | (c) Louis Imbeau, some rights reserved (CC BY) | https://www.inaturalist.org/observations/234265136 |

## The Rainforest's trees (tools/plants/build_rftrees.py)

Reference photographs only (not shipped), from Wikimedia Commons. Bark scans: Poly Haven (CC0): tree_bark_03, japanese_hackberry_bark, chinese_hackberry_bark, trident_maple_bark.

| species | licence | author | source |
|---|---|---|---|
| gavilán (*Pentaclethra macroloba*) | CC BY-SA 4.0 | Dick Culbert | https://commons.wikimedia.org/wiki/File:Pentaclethra_macroloba,_foliage_of_the_Gavilan_tree._(10150211423).jpg |
| gavilán (*Pentaclethra macroloba*) | CC BY-SA 2.0 | Joan Simon from Barcelona, España | https://commons.wikimedia.org/wiki/File:Pentaclethra_macroloba_(11033434866).jpg |
| gavilán (*Pentaclethra macroloba*) | CC BY-SA 2.0 | Joan Simon from Barcelona, España | https://commons.wikimedia.org/wiki/File:Pentaclethra_macroloba_(11033240165).jpg |
| gavilán (*Pentaclethra macroloba*) | CC BY-SA 2.0 | Joan Simon from Barcelona, España | https://commons.wikimedia.org/wiki/File:Pentaclethra_macroloba_(11034085044).jpg |
| gavilán (*Pentaclethra macroloba*) | CC BY-SA 2.0 | Joan Simon from Barcelona, España | https://commons.wikimedia.org/wiki/File:Pentaclethra_macroloba_(11033477803).jpg |
| gavilán (*Pentaclethra macroloba*) | CC BY-SA 2.0 | Joan Simon from Barcelona, España | https://commons.wikimedia.org/wiki/File:Pentaclethra_macroloba_(11033881075).jpg |
| gavilán (*Pentaclethra macroloba*) | CC BY-SA 3.0 | Gabriele Kothe-Heinrich | https://commons.wikimedia.org/wiki/File:Pentaclethra_macroloba_Costa_Rica.jpg |
| gavilán (*Pentaclethra macroloba*) | see source | see source | https://commons.wikimedia.org/wiki/File:Pentaclethra_macroloba_(11033462974).jpg |
| *Virola koschnyi* | CC BY-SA 4.0 | Photo by David J. Stang | https://commons.wikimedia.org/wiki/File:Virola_koschnyi_1zz.jpg |
| *Virola koschnyi* | CC BY-SA 4.0 | Photo by David J. Stang | https://commons.wikimedia.org/wiki/File:Virola_koschnyi_0zz.jpg |
| *Virola koschnyi* | CC BY 2.0 | Dick Culbert from Gibsons, B.C., Canada | https://commons.wikimedia.org/wiki/File:Virola_koschnyi,_known_as_Bogamani_(9755162904).jpg |
| kapok (*Ceiba pentandra*) | CC0 | Geo Sebras | https://commons.wikimedia.org/wiki/File:Ceiba_pentandra_roots_at_San_Ignacio_Park.jpg |
| kapok (*Ceiba pentandra*) | CC BY-SA 4.0 | RuB (Ruddy BENEZET) | https://commons.wikimedia.org/wiki/File:Ceiba-pentandra-RuB-8466.JPG |
| kapok (*Ceiba pentandra*) | CC BY-SA 4.0 | Krzysztof Ziarnek, Kenraiz | https://commons.wikimedia.org/wiki/File:Ceiba_pentandra_kz04.jpg |
| kapok (*Ceiba pentandra*) | CC BY-SA 4.0 | Krzysztof Ziarnek, Kenraiz | https://commons.wikimedia.org/wiki/File:Ceiba_pentandra_kz02.jpg |
| kapok (*Ceiba pentandra*) | CC BY-SA 4.0 | Josedimaria237 | https://commons.wikimedia.org/wiki/File:Ceiba_pentandra_near_Owu_Waterfalls.jpg |
| kapok (*Ceiba pentandra*) | CC BY-SA 4.0 | Christian Pirkl | https://commons.wikimedia.org/wiki/File:Ceiba_pentandra_294A3265_Iroko.jpg |
| kapok (*Ceiba pentandra*) | CC BY-SA 4.0 | Krzysztof Ziarnek, Kenraiz | https://commons.wikimedia.org/wiki/File:Ceiba_pentandra_kz01.jpg |
| kapok (*Ceiba pentandra*) | CC BY-SA 4.0 | FBenjr123 | https://commons.wikimedia.org/wiki/File:Ceiba_pentandra_in_the_Philippines_07.jpg |
| kapok (*Ceiba pentandra*) | CC BY-SA 4.0 | FBenjr123 | https://commons.wikimedia.org/wiki/File:Ceiba_pentandra_in_the_Philippines_01.jpg |
| kapok (*Ceiba pentandra*) | CC BY 4.0 | David McCorquodale | https://commons.wikimedia.org/wiki/File:Ceiba_pentandra_398559977.jpg |
| kapok (*Ceiba pentandra*) | CC BY 4.0 | Alan Prather | https://commons.wikimedia.org/wiki/File:Ceiba_pentandra_352343317.jpg |
| kapok (*Ceiba pentandra*) | CC BY 4.0 | David McCorquodale | https://commons.wikimedia.org/wiki/File:Ceiba_pentandra_398559975.jpg |
| kapok (*Ceiba pentandra*) | CC BY 4.0 | David McCorquodale | https://commons.wikimedia.org/wiki/File:Ceiba_pentandra_398559908.jpg |
| kapok (*Ceiba pentandra*) | CC BY 4.0 | David McCorquodale | https://commons.wikimedia.org/wiki/File:Ceiba_pentandra_398559913.jpg |
| almendro (*Dipteryx oleifera*) | CC BY 4.0 | keesgroenendijk | https://commons.wikimedia.org/wiki/File:Dipteryx_oleifera_1.jpg |
| almendro (*Dipteryx oleifera*) | CC BY 4.0 | Aitor | https://commons.wikimedia.org/wiki/File:Dipteryx_oleifera.jpg |
| almendro (*Dipteryx oleifera*) | CC BY 4.0 | Chelina Batista | https://commons.wikimedia.org/wiki/File:Dipteryx_oleifera_-_Chelina_Batista_01.jpg |

## The Lapland (Winter) stage's trees at their real size (tools/plants/build_lapland_trees.py)

Reference photographs only (not shipped), which shaped the snow-laden northern spruces (snowspruce_), the Scots pines
in winter (snowscots_) and the leafless mountain birches (mtnbirch_): photographs of Pallastunturi,
Riisitunturi, Tolja and Lommoltunturi on Wikimedia Commons (the second table; the author as its file page gives it)
and winter observations from northern Fennoscandia on iNaturalist (the first). The cards are painted (build_alpine_trees.py's spruce
strands and build_fjord_trees.py's pine tufts under painted snow; bare birch twigs with hoar frost). The spruce's and
the pine's bark is the Poly Haven scan pine_bark (CC0), the pine's in three stretches as the Fjords' Scots pine's;
the mountain birch's is painted throughout (no birch scan). The branching model is a port of EZ-Tree (MIT,
Copyright (c) 2024 Daniel Greenheck; build_oak.py's header has the notice); none of its images is used.

| species | licence | attribution | observation |
|---|---|---|---|
| downy (mountain) birch (*Betula pubescens*) | cc-by | (c) Carlos Otávio Gussoni, some rights reserved (CC BY) | https://www.inaturalist.org/observations/259337643 |
| downy (mountain) birch (*Betula pubescens*) | cc-by | (c) Carlos Otávio Gussoni, some rights reserved (CC BY) | https://www.inaturalist.org/observations/259051656 |
| downy (mountain) birch (*Betula pubescens*) | cc-by | (c) Carlos Otávio Gussoni, some rights reserved (CC BY) | https://www.inaturalist.org/observations/258827307 |
| downy (mountain) birch (*Betula pubescens*) | cc-by | (c) Carlos Otávio Gussoni, some rights reserved (CC BY) | https://www.inaturalist.org/observations/259429775 |
| downy (mountain) birch (*Betula pubescens*) | cc-by | (c) Carlos Otávio Gussoni, some rights reserved (CC BY) | https://www.inaturalist.org/observations/259429307 |
| downy (mountain) birch (*Betula pubescens*) | cc-by | (c) Carlos Otávio Gussoni, some rights reserved (CC BY) | https://www.inaturalist.org/observations/258827339 |
| downy (mountain) birch (*Betula pubescens*) | cc-by | (c) Carlos Otávio Gussoni, some rights reserved (CC BY) | https://www.inaturalist.org/observations/259337932 |
| downy (mountain) birch (*Betula pubescens*) | cc-by | (c) Carlos Otávio Gussoni, some rights reserved (CC BY) | https://www.inaturalist.org/observations/259337727 |
| downy (mountain) birch (*Betula pubescens*) | cc-by | (c) Carlos Otávio Gussoni, some rights reserved (CC BY) | https://www.inaturalist.org/observations/259337727 |
| Scots pine (*Pinus sylvestris*) | cc-by | (c) Sylvain Gérard, some rights reserved (CC BY) | https://www.inaturalist.org/observations/341405267 |
| Scots pine (*Pinus sylvestris*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/341704459 |
| Scots pine (*Pinus sylvestris*) | cc-by | (c) Sylvain Gérard, some rights reserved (CC BY) | https://www.inaturalist.org/observations/341853274 |
| Scots pine (*Pinus sylvestris*) | cc-by | (c) Sylvain Gérard, some rights reserved (CC BY) | https://www.inaturalist.org/observations/341407263 |
| Norway spruce (*Picea abies*) | cc-by | (c) Carlos Otávio Gussoni, some rights reserved (CC BY) | https://www.inaturalist.org/observations/259246531 |
| Norway spruce (*Picea abies*) | cc-by | (c) Sylvain Gérard, some rights reserved (CC BY) | https://www.inaturalist.org/observations/341404596 |
| Norway spruce (*Picea abies*) | cc-by | (c) Carlos Otávio Gussoni, some rights reserved (CC BY) | https://www.inaturalist.org/observations/259051578 |

| Wikimedia Commons file | licence | author | page |
|---|---|---|---|
| Laponie1.jpg | CC BY-SA 3.0 | Anthere | https://commons.wikimedia.org/wiki/File:Laponie1.jpg |
| Misty Morning in Pallas-Yllästunturi National Park (148429695).jpg | CC BY-SA 3.0 | see the file page | https://commons.wikimedia.org/wiki/File:Misty_Morning_in_Pallas-Yll%C3%A4stunturi_National_Park_(148429695).jpg |
| Pallastunturi from the east, Kittilä, Finland, 2019 January.jpg | CC BY-SA 3.0 | Ximonic | https://commons.wikimedia.org/wiki/File:Pallastunturi_from_the_east,_Kittil%C3%A4,_Finland,_2019_January.jpg |
| Pallastunturi winter landscape with Palkaskero and Pallaskero in Muonio, Finland, 2019 January.jpg | CC BY-SA 3.0 | Ximonic | https://commons.wikimedia.org/wiki/File:Pallastunturi_winter_landscape_with_Palkaskero_and_Pallaskero_in_Muonio,_Finland,_2019_January.jpg |
| Pallastunturi, February morning 2.JPG | CC BY 2.5 | Ximonic | https://commons.wikimedia.org/wiki/File:Pallastunturi,_February_morning_2.JPG |
| Pallastunturi, February morning 3.JPG | CC BY 2.5 | Ximonic | https://commons.wikimedia.org/wiki/File:Pallastunturi,_February_morning_3.JPG |
| Pallastunturi, February morning.JPG | CC BY 2.5 | Ximonic | https://commons.wikimedia.org/wiki/File:Pallastunturi,_February_morning.JPG |
| Riisitunturi, Finland.jpg | CC BY 2.0 | Ninara | https://commons.wikimedia.org/wiki/File:Riisitunturi,_Finland.jpg |
| Ski track at Pallastunturi.JPG | CC BY 2.5 | Ximonic | https://commons.wikimedia.org/wiki/File:Ski_track_at_Pallastunturi.JPG |
| Spruces at Pallastunturi against evening sky.JPG | CC BY 2.5 | Ximonic | https://commons.wikimedia.org/wiki/File:Spruces_at_Pallastunturi_against_evening_sky.JPG |
| Spruse - Flickr - kooikkari.jpg | CC BY-SA 2.0 | see the file page | https://commons.wikimedia.org/wiki/File:Spruse_-_Flickr_-_kooikkari.jpg |
| Tolja forest in winter.jpg | CC BY-SA 4.0 | see the file page | https://commons.wikimedia.org/wiki/File:Tolja_forest_in_winter.jpg |
| Wintry forest on north side of Lommoltunturi in Pallas-Yllästunturi National Park, Lapland, Finland, 2019 January.jpg | CC BY-SA 4.0 | Ximonic | https://commons.wikimedia.org/wiki/File:Wintry_forest_on_north_side_of_Lommoltunturi_in_Pallas-Yll%C3%A4stunturi_National_Park,_Lapland,_Finland,_2019_January.jpg |

## The Dunes stage's pines at their real size (tools/plants/build_dunes_trees.py)

Reference photographs only (not shipped), which shaped the plantations' black pines (corsican_) and the open dunes'
Scots pines (dunescots_): observations from the Netherlands on iNaturalist (the first table) and photographs of the
Schoorlse Duinen themselves on Wikimedia Commons (the second; the author as its file page gives it). The black
pine's needles are painted (after build_alpine_trees.py's arolla brushes); its bark is the Poly Haven scan pine_bark
(CC0), greyed and darkened, in three stretches as the Fjords' Scots pine's. The Scots pines wear the Fjords' Scots
pine atlas (nordpine) as it is. The branching model is a port of EZ-Tree (MIT, Copyright (c) 2024 Daniel Greenheck;
build_oak.py's header has the notice); none of its images is used.

| species | licence | attribution | observation |
|---|---|---|---|
| black pine (*Pinus nigra*) | cc-by | (c) Ane Hos, some rights reserved (CC BY) | https://www.inaturalist.org/observations/15508530 |
| black pine (*Pinus nigra*) | cc-by | (c) Ane Hos, some rights reserved (CC BY) | https://www.inaturalist.org/observations/71228881 |
| black pine (*Pinus nigra*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/220294544 |
| black pine (*Pinus nigra*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/108992209 |
| black pine (*Pinus nigra*) | cc-by | (c) Michel Langeveld, some rights reserved (CC BY) | https://www.inaturalist.org/observations/150593088 |
| black pine (*Pinus nigra*) | cc-by | (c) Ane Hos, some rights reserved (CC BY) | https://www.inaturalist.org/observations/110285115 |
| black pine (*Pinus nigra*) | cc-by | (c) Michel Langeveld, some rights reserved (CC BY) | https://www.inaturalist.org/observations/258836012 |
| black pine (*Pinus nigra*) | cc-by | (c) Ane Hos, some rights reserved (CC BY) | https://www.inaturalist.org/observations/110198132 |
| black pine (*Pinus nigra*) | cc-by | (c) Michel Langeveld, some rights reserved (CC BY) | https://www.inaturalist.org/observations/150839940 |
| black pine (*Pinus nigra*) | cc-by | (c) Ane Hos, some rights reserved (CC BY) | https://www.inaturalist.org/observations/15884933 |
| black pine (*Pinus nigra*) | cc-by | (c) Michel Langeveld, some rights reserved (CC BY) | https://www.inaturalist.org/observations/293504348 |
| Scots pine (*Pinus sylvestris*) | cc-by | (c) Ane Hos, some rights reserved (CC BY) | https://www.inaturalist.org/observations/60240394 |
| Scots pine (*Pinus sylvestris*) | cc-by | (c) Michel Langeveld, some rights reserved (CC BY) | https://www.inaturalist.org/observations/104984229 |
| Scots pine (*Pinus sylvestris*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/321195819 |
| Scots pine (*Pinus sylvestris*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/136146525 |
| Scots pine (*Pinus sylvestris*) | cc-by | (c) Michel Langeveld, some rights reserved (CC BY) | https://www.inaturalist.org/observations/127117560 |
| Scots pine (*Pinus sylvestris*) | cc-by | (c) Michel Langeveld, some rights reserved (CC BY) | https://www.inaturalist.org/observations/149055296 |
| Scots pine (*Pinus sylvestris*) | cc-by | (c) Michel Langeveld, some rights reserved (CC BY) | https://www.inaturalist.org/observations/166675763 |
| Scots pine (*Pinus sylvestris*) | cc-by | (c) Ane Hos, some rights reserved (CC BY) | https://www.inaturalist.org/observations/194893778 |
| Scots pine (*Pinus sylvestris*) | cc-by | (c) Michiel de Groot, some rights reserved (CC BY) | https://www.inaturalist.org/observations/104100737 |
| Scots pine (*Pinus sylvestris*) | cc-by | (c) Michel Langeveld, some rights reserved (CC BY) | https://www.inaturalist.org/observations/198307664 |
| Scots pine (*Pinus sylvestris*) | cc-by | (c) Michel Langeveld, some rights reserved (CC BY) | https://www.inaturalist.org/observations/263535432 |
| Scots pine (*Pinus sylvestris*) | cc-by | (c) Jens-Christian Svenning, some rights reserved (CC BY) | https://www.inaturalist.org/observations/330251737 |
| Scots pine (*Pinus sylvestris*) | cc-by | (c) Michel Langeveld, some rights reserved (CC BY) | https://www.inaturalist.org/observations/240394047 |
| Scots pine (*Pinus sylvestris*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/155444404 |
| Scots pine (*Pinus sylvestris*) | cc-by | (c) Michel Langeveld, some rights reserved (CC BY) | https://www.inaturalist.org/observations/59720039 |
| Scots pine (*Pinus sylvestris*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/139313538 |
| Scots pine (*Pinus sylvestris*) | cc-by | (c) Claude Kolwelter, some rights reserved (CC BY) | https://www.inaturalist.org/observations/412498820 |
| Scots pine (*Pinus sylvestris*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/136690846 |
| Scots pine (*Pinus sylvestris*) | cc-by | (c) Japie87, some rights reserved (CC BY) | https://www.inaturalist.org/observations/266725617 |
| Scots pine (*Pinus sylvestris*) | cc-by | (c) Michel Langeveld, some rights reserved (CC BY) | https://www.inaturalist.org/observations/102939746 |

| Wikimedia Commons file | licence | author | page |
|---|---|---|---|
| Bergen-Schoorl, de Schoorlse Duinen IMG 3287 2024-06-23 16.14.jpg | CC BY 4.0 | Michielverbeek | https://commons.wikimedia.org/wiki/File:Bergen-Schoorl,_de_Schoorlse_Duinen_IMG_3287_2024-06-23_16.14.jpg |
| Dünensee in den Schoorlser Dünen.jpg | CC BY-SA 4.0 | Jörg Braukmann | https://commons.wikimedia.org/wiki/File:D%C3%BCnensee_in_den_Schoorlser_D%C3%BCnen.jpg |
| Schoorlse Duinen.jpg | CC BY-SA 4.0 | Jiří Komárek | https://commons.wikimedia.org/wiki/File:Schoorlse_Duinen.jpg |
| Schoorlse Duinen (02).jpg | CC BY-SA 4.0 | Jiří Komárek | https://commons.wikimedia.org/wiki/File:Schoorlse_Duinen_(02).jpg |
| Schoorlse Duinen (03).jpg | CC BY-SA 4.0 | Jiří Komárek | https://commons.wikimedia.org/wiki/File:Schoorlse_Duinen_(03).jpg |
| Schoorlse Duinen (04).jpg | CC BY-SA 4.0 | Jiří Komárek | https://commons.wikimedia.org/wiki/File:Schoorlse_Duinen_(04).jpg |
| Schoorlse Duinen (06).jpg | CC BY-SA 4.0 | Jiří Komárek | https://commons.wikimedia.org/wiki/File:Schoorlse_Duinen_(06).jpg |
| Schoorlse Duinen (08).jpg | CC BY-SA 4.0 | Jiří Komárek | https://commons.wikimedia.org/wiki/File:Schoorlse_Duinen_(08).jpg |
| Schoorlse Duinen (09).jpg | CC BY-SA 4.0 | Jiří Komárek | https://commons.wikimedia.org/wiki/File:Schoorlse_Duinen_(09).jpg |
| Schoorlse Duinen 08.jpg | CC BY-SA 4.0 | FrDr | https://commons.wikimedia.org/wiki/File:Schoorlse_Duinen_08.jpg |
| Schoorlse Duinen 2024.jpg | CC BY-SA 4.0 | Jörg Braukmann | https://commons.wikimedia.org/wiki/File:Schoorlse_Duinen_2024.jpg |
| Speelkuil, Schoorlse Duinen, 2022.jpg | CC0 | DimiTalen | https://commons.wikimedia.org/wiki/File:Speelkuil,_Schoorlse_Duinen,_2022.jpg |

## The Cherry blossom valley's trees at their real size (tools/plants/build_sakura_trees.py)

Reference photographs only (not shipped), which shaped the avenues' Somei-yoshino cherries in bloom (yoshino_) and
the plantations' Japanese cedars (sugi_): observations from Japan on iNaturalist (the mountain cherry's for the
flowers, the first bronze leaves and the bark). The blossom and the cedar's sprays are painted (the latter with
build_alpine_trees.py's planners); the cherry's bark is the Poly Haven scan sakura_bark (CC0), darkened, the cedar's
the Poly Haven scan japanese_cedar_bark (CC0), brought to a sugi's red-brown. The branching model is a port of
EZ-Tree (MIT, Copyright (c) 2024 Daniel Greenheck; build_oak.py's header has the notice); none of its images is used.

| species | licence | attribution | observation |
|---|---|---|---|
| Somei-yoshino cherry (*Prunus* × *yedoensis*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/389675612 |
| Somei-yoshino cherry (*Prunus* × *yedoensis*) | cc-by | (c) Yoshihiro Tokue, some rights reserved (CC BY) | https://www.inaturalist.org/observations/40638234 |
| Somei-yoshino cherry (*Prunus* × *yedoensis*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/346134074 |
| Somei-yoshino cherry (*Prunus* × *yedoensis*) | cc-by | (c) Yoshihiro Tokue, some rights reserved (CC BY) | https://www.inaturalist.org/observations/269974767 |
| Somei-yoshino cherry (*Prunus* × *yedoensis*) | cc-by | (c) Yoshihiro Tokue, some rights reserved (CC BY) | https://www.inaturalist.org/observations/40638369 |
| mountain cherry (*Prunus jamasakura*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/21726568 |
| mountain cherry (*Prunus jamasakura*) | cc-by | (c) WATANABE Hitoshi 渡辺仁, some rights reserved (CC BY) | https://www.inaturalist.org/observations/205819599 |
| mountain cherry (*Prunus jamasakura*) | cc-by | (c) yajapin, some rights reserved (CC BY) | https://www.inaturalist.org/observations/349260443 |
| mountain cherry (*Prunus jamasakura*) | cc-by | (c) Marco Mussita, some rights reserved (CC BY) | https://www.inaturalist.org/observations/40874425 |
| mountain cherry (*Prunus jamasakura*) | cc-by | (c) Marco Mussita, some rights reserved (CC BY) | https://www.inaturalist.org/observations/33922966 |
| mountain cherry (*Prunus jamasakura*) | cc-by | (c) WATANABE Hitoshi 渡辺仁, some rights reserved (CC BY) | https://www.inaturalist.org/observations/194255661 |
| mountain cherry (*Prunus jamasakura*) | cc-by | (c) Marco Mussita, some rights reserved (CC BY) | https://www.inaturalist.org/observations/10543224 |
| mountain cherry (*Prunus jamasakura*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/214502900 |
| mountain cherry (*Prunus jamasakura*) | cc-by | (c) りなべる, some rights reserved (CC BY) | https://www.inaturalist.org/observations/152338963 |
| mountain cherry (*Prunus jamasakura*) | cc-by | (c) WATANABE Hitoshi 渡辺仁, some rights reserved (CC BY) | https://www.inaturalist.org/observations/206420179 |
| mountain cherry (*Prunus jamasakura*) | cc-by | (c) WATANABE Hitoshi 渡辺仁, some rights reserved (CC BY) | https://www.inaturalist.org/observations/206420216 |
| mountain cherry (*Prunus jamasakura*) | cc-by | (c) Marco Mussita, some rights reserved (CC BY) | https://www.inaturalist.org/observations/206916954 |
| mountain cherry (*Prunus jamasakura*) | cc-by | (c) WATANABE Hitoshi 渡辺仁, some rights reserved (CC BY) | https://www.inaturalist.org/observations/206420199 |
| mountain cherry (*Prunus jamasakura*) | cc-by | (c) WATANABE Hitoshi 渡辺仁, some rights reserved (CC BY) | https://www.inaturalist.org/observations/154294304 |
| mountain cherry (*Prunus jamasakura*) | cc-by | (c) Marco Mussita, some rights reserved (CC BY) | https://www.inaturalist.org/observations/22134087 |
| Japanese cedar (*Cryptomeria japonica*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/19126796 |
| Japanese cedar (*Cryptomeria japonica*) | cc-by | (c) りなべる, some rights reserved (CC BY) | https://www.inaturalist.org/observations/68805318 |
| Japanese cedar (*Cryptomeria japonica*) | cc-by | (c) Yoshihiro Tokue, some rights reserved (CC BY) | https://www.inaturalist.org/observations/147698421 |
| Japanese cedar (*Cryptomeria japonica*) | cc-by | (c) WATANABE Hitoshi 渡辺仁, some rights reserved (CC BY) | https://www.inaturalist.org/observations/244471141 |
| Japanese cedar (*Cryptomeria japonica*) | cc-by | (c) Daniel J. Layton, some rights reserved (CC BY) | https://www.inaturalist.org/observations/248995344 |
| Japanese cedar (*Cryptomeria japonica*) | cc-by | (c) Marco Mussita, some rights reserved (CC BY) | https://www.inaturalist.org/observations/37982998 |
| Japanese cedar (*Cryptomeria japonica*) | cc-by | (c) florawhite, some rights reserved (CC BY) | https://www.inaturalist.org/observations/203461506 |
| Japanese cedar (*Cryptomeria japonica*) | cc-by | (c) Marco Mussita, some rights reserved (CC BY) | https://www.inaturalist.org/observations/194014915 |
| Japanese cedar (*Cryptomeria japonica*) | cc-by | (c) David Stern, some rights reserved (CC BY) | https://www.inaturalist.org/observations/172938328 |
| Japanese cedar (*Cryptomeria japonica*) | cc-by | (c) Marco Mussita, some rights reserved (CC BY) | https://www.inaturalist.org/observations/327591784 |
| Japanese cedar (*Cryptomeria japonica*) | cc-by | (c) WATANABE Hitoshi 渡辺仁, some rights reserved (CC BY) | https://www.inaturalist.org/observations/356423078 |
| Japanese cedar (*Cryptomeria japonica*) | cc-by | (c) りなべる, some rights reserved (CC BY) | https://www.inaturalist.org/observations/69083055 |
| Japanese cedar (*Cryptomeria japonica*) | cc-by | (c) Yoav Daniel Bar-Ness, some rights reserved (CC BY) | https://www.inaturalist.org/observations/133447383 |
| Japanese cedar (*Cryptomeria japonica*) | cc-by | (c) Marco Mussita, some rights reserved (CC BY) | https://www.inaturalist.org/observations/42942935 |
| Japanese cedar (*Cryptomeria japonica*) | cc-by | (c) Oleg Kosterin, some rights reserved (CC BY) | https://www.inaturalist.org/observations/202627188 |
| Japanese cedar (*Cryptomeria japonica*) | cc-by | (c) Jenny Saito, some rights reserved (CC BY) | https://www.inaturalist.org/observations/144282695 |
| Japanese cedar (*Cryptomeria japonica*) | cc-by | (c) Wang.QG, some rights reserved (CC BY) | https://www.inaturalist.org/observations/298589980 |
| Japanese cedar (*Cryptomeria japonica*) | cc-by | (c) WATANABE Hitoshi 渡辺仁, some rights reserved (CC BY) | https://www.inaturalist.org/observations/251774617 |
| Japanese cedar (*Cryptomeria japonica*) | cc-by | (c) Daniel J. Layton, some rights reserved (CC BY) | https://www.inaturalist.org/observations/249327181 |
| Japanese cedar (*Cryptomeria japonica*) | cc-by | (c) Dan Scali, some rights reserved (CC BY) | https://www.inaturalist.org/observations/253653554 |
| Japanese cedar (*Cryptomeria japonica*) | cc-by | (c) Santiago Martín-Bravo, some rights reserved (CC BY) | https://www.inaturalist.org/observations/281984234 |
| Japanese cedar (*Cryptomeria japonica*) | cc-by | (c) 曾昱承 Yu-Cheng Zeng, some rights reserved (CC BY) | https://www.inaturalist.org/observations/202061535 |
| Japanese cedar (*Cryptomeria japonica*) | cc-by | (c) WATANABE Hitoshi 渡辺仁, some rights reserved (CC BY) | https://www.inaturalist.org/observations/332460837 |
| Japanese cedar (*Cryptomeria japonica*) | cc-by | (c) WATANABE Hitoshi 渡辺仁, some rights reserved (CC BY) | https://www.inaturalist.org/observations/341896918 |
| Japanese cedar (*Cryptomeria japonica*) | cc-by | (c) Daniel J. Layton, some rights reserved (CC BY) | https://www.inaturalist.org/observations/150270846 |
| Japanese cedar (*Cryptomeria japonica*) | cc-by | (c) W Rao, some rights reserved (CC BY) | https://www.inaturalist.org/observations/155994926 |
| Japanese cedar (*Cryptomeria japonica*) | cc-by | (c) WATANABE Hitoshi 渡辺仁, some rights reserved (CC BY) | https://www.inaturalist.org/observations/160354440 |
| Japanese cedar (*Cryptomeria japonica*) | cc-by | (c) Marco Mussita, some rights reserved (CC BY) | https://www.inaturalist.org/observations/35467033 |
| Japanese cedar (*Cryptomeria japonica*) | cc-by | (c) Daniel J. Layton, some rights reserved (CC BY) | https://www.inaturalist.org/observations/262680665 |
| Japanese cedar (*Cryptomeria japonica*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/195805854 |

## Tuscany's and Provence's trees at their real size (tools/plants/build_med_trees.py)

Reference photographs only (not shipped), which shaped the groves' olives (olivetree_), the Italian cypresses of the
avenues and the crests (ccypress_) and the stone pines (umbrella_): observations from Italy and France on
iNaturalist. The olive's sprays and the cypress's plumes are painted, the stone pine's needles with
build_dunes_trees.py's branch ends; the olive's bark is the Poly Haven scan bark_willow_02 (CC0), greyed, the
cypress's the Poly Haven scan japanese_cedar_bark (CC0), greyed, the stone pine's the Poly Haven scan pine_bark
(CC0). The branching model is a port of EZ-Tree (MIT, Copyright (c) 2024 Daniel Greenheck; build_oak.py's header has
the notice); none of its images is used.

| species | licence | attribution | observation |
|---|---|---|---|
| Olive (*Olea europaea*) | cc-by | (c) Riccardo Riva, some rights reserved (CC BY) | https://www.inaturalist.org/observations/333465439 |
| Olive (*Olea europaea*) | cc-by | (c) Deborah Spurr, some rights reserved (CC BY) | https://www.inaturalist.org/observations/362151167 |
| Olive (*Olea europaea*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/253093880 |
| Olive (*Olea europaea*) | cc-by | (c) Andrew Sebastian, some rights reserved (CC BY) | https://www.inaturalist.org/observations/275745515 |
| Olive (*Olea europaea*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/5148918 |
| Olive (*Olea europaea*) | cc-by | (c) Riccardo Rocca, some rights reserved (CC BY) | https://www.inaturalist.org/observations/144409033 |
| Olive (*Olea europaea*) | cc-by | (c) Marcin Dyderski, some rights reserved (CC BY) | https://www.inaturalist.org/observations/288771121 |
| Olive (*Olea europaea*) | cc-by | (c) Benoit Renaud, some rights reserved (CC BY) | https://www.inaturalist.org/observations/319901040 |
| Olive (*Olea europaea*) | cc-by | (c) Giacomo Navari, some rights reserved (CC BY) | https://www.inaturalist.org/observations/256510373 |
| Olive (*Olea europaea*) | cc-by | (c) Giacomo Navari, some rights reserved (CC BY) | https://www.inaturalist.org/observations/256510373 |
| Olive (*Olea europaea*) | cc-by | (c) Samuele Papeschi, some rights reserved (CC BY) | https://www.inaturalist.org/observations/259366135 |
| Olive (*Olea europaea*) | cc-by | (c) Samuele Papeschi, some rights reserved (CC BY) | https://www.inaturalist.org/observations/259366135 |
| Olive (*Olea europaea*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/139034550 |
| Olive (*Olea europaea*) | cc-by | (c) Drepanostoma, some rights reserved (CC BY) | https://www.inaturalist.org/observations/4486548 |
| Olive (*Olea europaea*) | cc-by | (c) Drepanostoma, some rights reserved (CC BY) | https://www.inaturalist.org/observations/4486548 |
| Olive (*Olea europaea*) | cc-by | (c) Elliot Greiner, some rights reserved (CC BY) | https://www.inaturalist.org/observations/294553835 |
| Olive (*Olea europaea*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/252714478 |
| Olive (*Olea europaea*) | cc-by | (c) Eric Knight, some rights reserved (CC BY) | https://www.inaturalist.org/observations/304818597 |
| Olive (*Olea europaea*) | cc-by | (c) Eric Knight, some rights reserved (CC BY) | https://www.inaturalist.org/observations/304818597 |
| Olive (*Olea europaea*) | cc-by | (c) Joey Bom, some rights reserved (CC BY) | https://www.inaturalist.org/observations/101352095 |
| Olive (*Olea europaea*) | cc-by | (c) Francesco Santoro, some rights reserved (CC BY) | https://www.inaturalist.org/observations/260730286 |
| Olive (*Olea europaea*) | cc-by | (c) Francesco Santoro, some rights reserved (CC BY) | https://www.inaturalist.org/observations/260730286 |
| Olive (*Olea europaea*) | cc-by | (c) hecklemore, some rights reserved (CC BY) | https://www.inaturalist.org/observations/201981549 |
| Olive (*Olea europaea*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/139653210 |
| Olive (*Olea europaea*) | cc-by | (c) Drepanostoma, some rights reserved (CC BY) | https://www.inaturalist.org/observations/20800766 |
| Olive (*Olea europaea*) | cc-by | (c) Drepanostoma, some rights reserved (CC BY) | https://www.inaturalist.org/observations/20800766 |
| Olive (*Olea europaea*) | cc-by | (c) Daniel Cahen, some rights reserved (CC BY) | https://www.inaturalist.org/observations/184037344 |
| Olive (*Olea europaea*) | cc-by | (c) Daniel Cahen, some rights reserved (CC BY) | https://www.inaturalist.org/observations/184037344 |
| Olive (*Olea europaea*) | cc-by | (c) Marcin Dyderski, some rights reserved (CC BY) | https://www.inaturalist.org/observations/289539653 |
| Olive (*Olea europaea*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/141613794 |
| Olive (*Olea europaea*) | cc-by | (c) Elliot Greiner, some rights reserved (CC BY) | https://www.inaturalist.org/observations/294800573 |
| Olive (*Olea europaea*) | cc-by | (c) Drepanostoma, some rights reserved (CC BY) | https://www.inaturalist.org/observations/20800782 |
| Olive (*Olea europaea*) | cc-by | (c) Nikolaus Helmer, some rights reserved (CC BY) | https://www.inaturalist.org/observations/321053819 |
| Olive (*Olea europaea*) | cc-by | (c) Bob, some rights reserved (CC BY) | https://www.inaturalist.org/observations/150800801 |
| Olive (*Olea europaea*) | cc-by | (c) Marcin Dyderski, some rights reserved (CC BY) | https://www.inaturalist.org/observations/289272135 |
| Olive (*Olea europaea*) | cc-by | (c) Marcin Dyderski, some rights reserved (CC BY) | https://www.inaturalist.org/observations/289566427 |
| Olive (*Olea europaea*) | cc-by | (c) Benoit Renaud, some rights reserved (CC BY) | https://www.inaturalist.org/observations/319889443 |
| Olive (*Olea europaea*) | cc-by | (c) Benoit Renaud, some rights reserved (CC BY) | https://www.inaturalist.org/observations/319889443 |
| Italian cypress (*Cupressus sempervirens*) | cc-by | (c) Marcin Dyderski, some rights reserved (CC BY) | https://www.inaturalist.org/observations/288777471 |
| Italian cypress (*Cupressus sempervirens*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/314866604 |
| Italian cypress (*Cupressus sempervirens*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/314866604 |
| Italian cypress (*Cupressus sempervirens*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/326604845 |
| Italian cypress (*Cupressus sempervirens*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/326604845 |
| Italian cypress (*Cupressus sempervirens*) | cc-by | (c) Anders Hastings, some rights reserved (CC BY) | https://www.inaturalist.org/observations/145592368 |
| Italian cypress (*Cupressus sempervirens*) | cc-by | (c) Richard Jacob, some rights reserved (CC BY) | https://www.inaturalist.org/observations/381720943 |
| Italian cypress (*Cupressus sempervirens*) | cc-by | (c) Richard Jacob, some rights reserved (CC BY) | https://www.inaturalist.org/observations/381720943 |
| Italian cypress (*Cupressus sempervirens*) | cc-by | (c) fabrizio_mariani_montesorbo, some rights reserved (CC BY) | https://www.inaturalist.org/observations/339581533 |
| Italian cypress (*Cupressus sempervirens*) | cc-by | (c) Daniele Giugia, some rights reserved (CC BY) | https://www.inaturalist.org/observations/150920571 |
| Italian cypress (*Cupressus sempervirens*) | cc-by | (c) Daniele Giugia, some rights reserved (CC BY) | https://www.inaturalist.org/observations/150920571 |
| Italian cypress (*Cupressus sempervirens*) | cc-by | (c) Mary Lata, some rights reserved (CC BY) | https://www.inaturalist.org/observations/319320042 |
| Italian cypress (*Cupressus sempervirens*) | cc-by | (c) Mary Lata, some rights reserved (CC BY) | https://www.inaturalist.org/observations/319320042 |
| Italian cypress (*Cupressus sempervirens*) | cc-by | (c) fabrizio_mariani_montesorbo, some rights reserved (CC BY) | https://www.inaturalist.org/observations/339577009 |
| Italian cypress (*Cupressus sempervirens*) | cc-by | (c) fabrizio_mariani_montesorbo, some rights reserved (CC BY) | https://www.inaturalist.org/observations/339577009 |
| Italian cypress (*Cupressus sempervirens*) | cc-by | (c) Drepanostoma, some rights reserved (CC BY) | https://www.inaturalist.org/observations/71476023 |
| Italian cypress (*Cupressus sempervirens*) | cc-by | (c) Drepanostoma, some rights reserved (CC BY) | https://www.inaturalist.org/observations/71476023 |
| Stone pine (*Pinus pinea*) | cc-by | (c) Gianni Del Bufalo bygdb, some rights reserved (CC BY) | https://www.inaturalist.org/observations/333282249 |
| Stone pine (*Pinus pinea*) | cc-by | (c) Paul Asman and Jill Lenoble, some rights reserved (CC BY) | https://www.inaturalist.org/observations/99001540 |
| Stone pine (*Pinus pinea*) | cc-by | (c) Crap Fou, some rights reserved (CC BY) | https://www.inaturalist.org/observations/30035189 |
| Stone pine (*Pinus pinea*) | cc-by | (c) Crap Fou, some rights reserved (CC BY) | https://www.inaturalist.org/observations/30035189 |
| Stone pine (*Pinus pinea*) | cc-by | (c) Augustin Soulard, some rights reserved (CC BY) | https://www.inaturalist.org/observations/356561255 |
| Stone pine (*Pinus pinea*) | cc-by | (c) Augustin Soulard, some rights reserved (CC BY) | https://www.inaturalist.org/observations/356561255 |
| Stone pine (*Pinus pinea*) | cc-by | (c) Bob, some rights reserved (CC BY) | https://www.inaturalist.org/observations/315557637 |
| Stone pine (*Pinus pinea*) | cc-by | (c) Augustin Soulard, some rights reserved (CC BY) | https://www.inaturalist.org/observations/271505560 |
| Stone pine (*Pinus pinea*) | cc-by | (c) K.P., some rights reserved (CC BY) | https://www.inaturalist.org/observations/318710680 |
| Stone pine (*Pinus pinea*) | cc-by | (c) K.P., some rights reserved (CC BY) | https://www.inaturalist.org/observations/318710680 |
| Stone pine (*Pinus pinea*) | cc-by | (c) Yves Bas, some rights reserved (CC BY) | https://www.inaturalist.org/observations/109648370 |
| Stone pine (*Pinus pinea*) | cc-by | (c) Yves Bas, some rights reserved (CC BY) | https://www.inaturalist.org/observations/109648370 |
| Stone pine (*Pinus pinea*) | cc-by | (c) anasacuta, some rights reserved (CC BY) | https://www.inaturalist.org/observations/48788917 |
| Stone pine (*Pinus pinea*) | cc-by | (c) anasacuta, some rights reserved (CC BY) | https://www.inaturalist.org/observations/48788917 |
| Stone pine (*Pinus pinea*) | cc-by | (c) Paul Asman and Jill Lenoble, some rights reserved (CC BY) | https://www.inaturalist.org/observations/99000657 |
| Stone pine (*Pinus pinea*) | cc-by | (c) Crap Fou, some rights reserved (CC BY) | https://www.inaturalist.org/observations/30035976 |
| Stone pine (*Pinus pinea*) | cc-by | (c) Marcin Dyderski, some rights reserved (CC BY) | https://www.inaturalist.org/observations/289272111 |
| Stone pine (*Pinus pinea*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/389445191 |
| Stone pine (*Pinus pinea*) | cc-by | (c) Thomas Koffel, some rights reserved (CC BY) | https://www.inaturalist.org/observations/263198094 |
| Stone pine (*Pinus pinea*) | cc-by | (c) Alessia Guggisberg, some rights reserved (CC BY) | https://www.inaturalist.org/observations/112285188 |
| Stone pine (*Pinus pinea*) | cc-by | (c) Alessia Guggisberg, some rights reserved (CC BY) | https://www.inaturalist.org/observations/112285188 |
| Stone pine (*Pinus pinea*) | cc-by | (c) Elliot Greiner, some rights reserved (CC BY) | https://www.inaturalist.org/observations/294800840 |
| Stone pine (*Pinus pinea*) | cc-by | (c) Elliot Greiner, some rights reserved (CC BY) | https://www.inaturalist.org/observations/294541947 |
| Stone pine (*Pinus pinea*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/174446585 |
| Stone pine (*Pinus pinea*) | cc-by | (c) Aubin NORMAND, some rights reserved (CC BY) | https://www.inaturalist.org/observations/277369110 |
| Stone pine (*Pinus pinea*) | cc-by | (c) Augustin Soulard, some rights reserved (CC BY) | https://www.inaturalist.org/observations/271505558 |
| Stone pine (*Pinus pinea*) | cc-by | (c) Augustin Soulard, some rights reserved (CC BY) | https://www.inaturalist.org/observations/271505558 |
| Stone pine (*Pinus pinea*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/174702199 |
| Stone pine (*Pinus pinea*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/174702199 |
| Stone pine (*Pinus pinea*) | cc-by | (c) Augustin Soulard, some rights reserved (CC BY) | https://www.inaturalist.org/observations/271505552 |
| Stone pine (*Pinus pinea*) | cc-by | (c) Ben Costamagna, some rights reserved (CC BY) | https://www.inaturalist.org/observations/70931618 |
| Stone pine (*Pinus pinea*) | cc-by | (c) Ben Costamagna, some rights reserved (CC BY) | https://www.inaturalist.org/observations/70931618 |
| Stone pine (*Pinus pinea*) | cc-by | (c) Paul Asman and Jill Lenoble, some rights reserved (CC BY) | https://www.inaturalist.org/observations/99001535 |
| Stone pine (*Pinus pinea*) | cc-by | (c) Augustin Soulard, some rights reserved (CC BY) | https://www.inaturalist.org/observations/212301779 |
| Stone pine (*Pinus pinea*) | cc-by | (c) Christoph Moning, some rights reserved (CC BY) | https://www.inaturalist.org/observations/347844926 |
| Stone pine (*Pinus pinea*) | cc-by | (c) Julien Tchilinguirian, some rights reserved (CC BY) | https://www.inaturalist.org/observations/39213634 |
| Stone pine (*Pinus pinea*) | cc-by | (c) Rafael Medina, some rights reserved (CC BY) | https://www.inaturalist.org/observations/14700378 |
| Stone pine (*Pinus pinea*) | cc-by | (c) Rafael Medina, some rights reserved (CC BY) | https://www.inaturalist.org/observations/14700378 |
| Stone pine (*Pinus pinea*) | cc-by | (c) Andrew Sebastian, some rights reserved (CC BY) | https://www.inaturalist.org/observations/277979642 |
| Stone pine (*Pinus pinea*) | cc-by | (c) Samuele Papeschi, some rights reserved (CC BY) | https://www.inaturalist.org/observations/247136277 |

## The Savanna's thorn trees at their real size (tools/plants/build_savanna_trees.py)

Reference photographs only (not shipped), which shaped the umbrella thorn (tortilis_) and the fever tree (yfever_):
observations from Kenya and elsewhere in Africa on iNaturalist. The feathery leaf of both is painted; the umbrella
thorn's bark is the Poly Haven scan bark_willow_02 (CC0), darkened and browned, the fever tree's the Poly Haven scan
fever_tree_bark (CC0), brought to its powdery yellow-green. The branching model is a port of EZ-Tree (MIT, Copyright
(c) 2024 Daniel Greenheck; build_oak.py's header has the notice); none of its images is used.

| species | licence | attribution | observation |
|---|---|---|---|
| Umbrella thorn (*Vachellia tortilis*) | cc-by | (c) Tim, some rights reserved (CC BY) | https://www.inaturalist.org/observations/258258628 |
| Umbrella thorn (*Vachellia tortilis*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/67719263 |
| Umbrella thorn (*Vachellia tortilis*) | cc-by | (c) Михаил Голомысов, some rights reserved (CC BY) | https://www.inaturalist.org/observations/342732647 |
| Umbrella thorn (*Vachellia tortilis*) | cc-by | (c) Dave Richardson, some rights reserved (CC BY) | https://www.inaturalist.org/observations/241293612 |
| Umbrella thorn (*Vachellia tortilis*) | cc-by | (c) Karim Haddad, some rights reserved (CC BY) | https://www.inaturalist.org/observations/141556627 |
| Umbrella thorn (*Vachellia tortilis*) | cc-by | (c) Robert Taylor, some rights reserved (CC BY) | https://www.inaturalist.org/observations/353555150 |
| Umbrella thorn (*Vachellia tortilis*) | cc-by | (c) Karim Haddad, some rights reserved (CC BY) | https://www.inaturalist.org/observations/106506807 |
| Umbrella thorn (*Vachellia tortilis*) | cc-by | (c) Loïc Chalmandrier, some rights reserved (CC BY) | https://www.inaturalist.org/observations/348896342 |
| Umbrella thorn (*Vachellia tortilis*) | cc-by | (c) Jay Pruett, some rights reserved (CC BY) | https://www.inaturalist.org/observations/118406016 |
| Umbrella thorn (*Vachellia tortilis*) | cc-by | (c) Dave Richardson, some rights reserved (CC BY) | https://www.inaturalist.org/observations/268401129 |
| Umbrella thorn (*Vachellia tortilis*) | cc-by | (c) Dave Richardson, some rights reserved (CC BY) | https://www.inaturalist.org/observations/268401129 |
| Umbrella thorn (*Vachellia tortilis*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/259965488 |
| Fever tree (*Vachellia xanthophloea*) | cc-by | (c) William Stephens, some rights reserved (CC BY) | https://www.inaturalist.org/observations/61768289 |
| Fever tree (*Vachellia xanthophloea*) | cc-by | (c) William Stephens, some rights reserved (CC BY) | https://www.inaturalist.org/observations/61768289 |
| Fever tree (*Vachellia xanthophloea*) | cc-by | (c) Doug Macaulay, some rights reserved (CC BY) | https://www.inaturalist.org/observations/4886902 |
| Fever tree (*Vachellia xanthophloea*) | cc-by | (c) Elliot Greiner, some rights reserved (CC BY) | https://www.inaturalist.org/observations/128057312 |
| Fever tree (*Vachellia xanthophloea*) | cc-by | (c) Mathew Rees, some rights reserved (CC BY) | https://www.inaturalist.org/observations/386869074 |
| Fever tree (*Vachellia xanthophloea*) | cc-by | (c) Lera Miles, some rights reserved (CC BY) | https://www.inaturalist.org/observations/9742912 |
| Fever tree (*Vachellia xanthophloea*) | cc-by | (c) Tim, some rights reserved (CC BY) | https://www.inaturalist.org/observations/255388885 |
| Fever tree (*Vachellia xanthophloea*) | cc-by | (c) Tim, some rights reserved (CC BY) | https://www.inaturalist.org/observations/255388885 |
| Fever tree (*Vachellia xanthophloea*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/32274519 |
| Fever tree (*Vachellia xanthophloea*) | cc-by | (c) Annika Lindqvist, some rights reserved (CC BY) | https://www.inaturalist.org/observations/32078763 |
| Fever tree (*Vachellia xanthophloea*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/33478624 |
| Fever tree (*Vachellia xanthophloea*) | cc-by | (c) Doug Macaulay, some rights reserved (CC BY) | https://www.inaturalist.org/observations/4969575 |
| Fever tree (*Vachellia xanthophloea*) | cc-by | (c) Guillaume Rischard, some rights reserved (CC BY) | https://www.inaturalist.org/observations/240748176 |
| Fever tree (*Vachellia xanthophloea*) | cc-by | (c) Ram Dayal Vaishnav, some rights reserved (CC BY) | https://www.inaturalist.org/observations/330872763 |
| Fever tree (*Vachellia xanthophloea*) | cc-by | (c) Jacek Pietruszewski, some rights reserved (CC BY) | https://www.inaturalist.org/observations/137676953 |
| Fever tree (*Vachellia xanthophloea*) | cc-by | (c) Jacek Pietruszewski, some rights reserved (CC BY) | https://www.inaturalist.org/observations/137676953 |

## The Red rock canyon's trees at their real size (tools/plants/build_canyon_trees.py)

Reference photographs only (not shipped), which shaped the Utah juniper (osteo_) and the two-needle pinyon (edulis_):
observations from Utah on iNaturalist. The leaf of both is painted; the juniper's bark is the Poly Haven scan
chinese_cedar_bark (CC0), greyed to silver-tan, the pinyon's the Poly Haven scan pine_bark (CC0), darkened and
greyed. The branching model is a port of EZ-Tree (MIT, Copyright (c) 2024 Daniel Greenheck; build_oak.py's header
has the notice); none of its images is used.

| species | licence | attribution | observation |
|---|---|---|---|
| Utah juniper (*Juniperus osteosperma*) | cc-by | (c) Michael J. Papay, some rights reserved (CC BY) | https://www.inaturalist.org/observations/66610196 |
| Utah juniper (*Juniperus osteosperma*) | cc-by | (c) Michael J. Papay, some rights reserved (CC BY) | https://www.inaturalist.org/observations/66610196 |
| Utah juniper (*Juniperus osteosperma*) | cc-by | (c) anguspritchard, some rights reserved (CC BY) | https://www.inaturalist.org/observations/252617159 |
| Utah juniper (*Juniperus osteosperma*) | cc-by | (c) anguspritchard, some rights reserved (CC BY) | https://www.inaturalist.org/observations/252617159 |
| Utah juniper (*Juniperus osteosperma*) | cc-by | (c) Jared Tholen, some rights reserved (CC BY) | https://www.inaturalist.org/observations/345834400 |
| Utah juniper (*Juniperus osteosperma*) | cc-by | (c) Jared Tholen, some rights reserved (CC BY) | https://www.inaturalist.org/observations/345834400 |
| Utah juniper (*Juniperus osteosperma*) | cc-by | (c) Zac Peterson, some rights reserved (CC BY) | https://www.inaturalist.org/observations/69850886 |
| Utah juniper (*Juniperus osteosperma*) | cc-by | (c) Lyrae, some rights reserved (CC BY) | https://www.inaturalist.org/observations/163921114 |
| Utah juniper (*Juniperus osteosperma*) | cc-by | (c) Lyrae, some rights reserved (CC BY) | https://www.inaturalist.org/observations/163921114 |
| Utah juniper (*Juniperus osteosperma*) | cc-by | (c) Dominic Gentilcore, some rights reserved (CC BY) | https://www.inaturalist.org/observations/93406694 |
| Utah juniper (*Juniperus osteosperma*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/401920168 |
| Utah juniper (*Juniperus osteosperma*) | cc-by | (c) lyddsterr43, some rights reserved (CC BY) | https://www.inaturalist.org/observations/364909358 |
| Utah juniper (*Juniperus osteosperma*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/107013487 |
| Utah juniper (*Juniperus osteosperma*) | cc-by | (c) John Brew, some rights reserved (CC BY) | https://www.inaturalist.org/observations/186897576 |
| Utah juniper (*Juniperus osteosperma*) | cc-by | (c) John Brew, some rights reserved (CC BY) | https://www.inaturalist.org/observations/186897576 |
| Utah juniper (*Juniperus osteosperma*) | cc-by | (c) Indio Brown, some rights reserved (CC BY) | https://www.inaturalist.org/observations/343758226 |
| Two-needle pinyon (*Pinus edulis*) | cc-by | (c) Anders Hastings, some rights reserved (CC BY) | https://www.inaturalist.org/observations/226997295 |
| Two-needle pinyon (*Pinus edulis*) | cc-by | (c) Anders Hastings, some rights reserved (CC BY) | https://www.inaturalist.org/observations/226997295 |
| Two-needle pinyon (*Pinus edulis*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/365080836 |
| Two-needle pinyon (*Pinus edulis*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/248360122 |
| Two-needle pinyon (*Pinus edulis*) | cc-by | (c) Noland Martin, some rights reserved (CC BY) | https://www.inaturalist.org/observations/103857048 |
| Two-needle pinyon (*Pinus edulis*) | cc-by | (c) Bren Zo, some rights reserved (CC BY) | https://www.inaturalist.org/observations/213011063 |
| Two-needle pinyon (*Pinus edulis*) | cc-by | (c) Indio Brown, some rights reserved (CC BY) | https://www.inaturalist.org/observations/337906328 |
| Two-needle pinyon (*Pinus edulis*) | cc-by | (c) Indio Brown, some rights reserved (CC BY) | https://www.inaturalist.org/observations/337906328 |
| Two-needle pinyon (*Pinus edulis*) | cc-by | (c) Grant Chovil, some rights reserved (CC BY) | https://www.inaturalist.org/observations/110729865 |
| Two-needle pinyon (*Pinus edulis*) | cc-by | (c) avocat, some rights reserved (CC BY) | https://www.inaturalist.org/observations/7404090 |
| Two-needle pinyon (*Pinus edulis*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/202483944 |
| Two-needle pinyon (*Pinus edulis*) | cc-by | (c) Jody Shugart, some rights reserved (CC BY) | https://www.inaturalist.org/observations/291237513 |
| Two-needle pinyon (*Pinus edulis*) | cc-by | (c) brettaugust, some rights reserved (CC BY) | https://www.inaturalist.org/observations/72188380 |
| Two-needle pinyon (*Pinus edulis*) | cc-by | (c) John Brew, some rights reserved (CC BY) | https://www.inaturalist.org/observations/67832274 |

## The British stages' hawthorn at its real size (tools/plants/build_hawthorn_trees.py)

Reference photographs only (not shipped), which shaped the common hawthorn (thorn_) of the Coast, the Coast path and
the Moor: observations from the United Kingdom on iNaturalist. The leaf is painted; the bark is the Poly Haven scan
bark_willow_02 (CC0), greyed. The branching model is a port of EZ-Tree (MIT, Copyright (c) 2024 Daniel Greenheck;
build_oak.py's header has the notice); none of its images is used.

| species | licence | attribution | observation |
|---|---|---|---|
| Common hawthorn (*Crataegus monogyna*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/141821719 |
| Common hawthorn (*Crataegus monogyna*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/175240380 |
| Common hawthorn (*Crataegus monogyna*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/175240380 |
| Common hawthorn (*Crataegus monogyna*) | cc-by | (c) guywallbanks, some rights reserved (CC BY) | https://www.inaturalist.org/observations/415675276 |
| Common hawthorn (*Crataegus monogyna*) | cc-by | (c) jamie-aa, some rights reserved (CC BY) | https://www.inaturalist.org/observations/320946833 |
| Common hawthorn (*Crataegus monogyna*) | cc-by | (c) jamie-aa, some rights reserved (CC BY) | https://www.inaturalist.org/observations/320946833 |
| Common hawthorn (*Crataegus monogyna*) | cc-by | (c) Owen and Carol Fawcett., some rights reserved (CC BY) | https://www.inaturalist.org/observations/404118083 |
| Common hawthorn (*Crataegus monogyna*) | cc0 | no rights reserved | https://www.inaturalist.org/observations/350602509 |
| Common hawthorn (*Crataegus monogyna*) | cc-by | (c) jamie-aa, some rights reserved (CC BY) | https://www.inaturalist.org/observations/162711556 |
| Common hawthorn (*Crataegus monogyna*) | cc-by | (c) Rich Agar, some rights reserved (CC BY) | https://www.inaturalist.org/observations/296059986 |
| Common hawthorn (*Crataegus monogyna*) | cc-by | (c) Nick Butcher, some rights reserved (CC BY) | https://www.inaturalist.org/observations/327836639 |
| Common hawthorn (*Crataegus monogyna*) | cc-by | (c) Mary E. Macaulay, P.Eng., some rights reserved (CC BY) | https://www.inaturalist.org/observations/396949897 |

The trail cat (the "companions" atlas; `../models/mam_trailcat_*`; `tools/animals/bobby.py`): its shape is
"3d modelling my cat: Fripouille" by guillaume bolis
(https://sketchfab.com/3d-models/none-0ab14bf98e754f8d90fe1bf1c84ca66c), licensed under CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/). Changed here: a reshaped head, a new coat made from photographs of another cat, new eyes,
joints, poses, tail hair and whiskers. The collie is generated by `tools/animals/build_companions.py`.

## Fallen trunks, an old stump and roots from scans (tools/plants/build_deadwood.py)

The "deadwood", "deadwood2" and "deadwood3" atlases and `../models/fallen_*`, `../models/oldstump_*`,
`../models/trailroots_*`: from Poly Haven, CC0 (https://polyhaven.com/license):
Dead Tree Trunk 02 (https://polyhaven.com/a/dead_tree_trunk_02), Dead Tree Trunk
(https://polyhaven.com/a/dead_tree_trunk), Tree Stump 01 (https://polyhaven.com/a/tree_stump_01), photogrammetry
scans, and Chinese Cedar Bark (https://polyhaven.com/a/chinese_cedar_bark) on the roots, which are modelled by the script.
Changed here: cut into patches at every level of detail, half of the ambient occlusion laid into the colour, moss painted on the
trunks' upper sides, and the photos of the thin trunk and the bark made lighter.

## The oaks' lower trunks (tools/plants/build_boles.py)

`../models/oakbole_*`: modelled by the script round the trunks of build_oak.py's trees, their furrows from the height map of
Jolcham Oak Bark 01 (https://polyhaven.com/a/jolcham_oak_bark_01), Poly Haven, CC0 (https://polyhaven.com/license), the bark the
oaks already wear.
