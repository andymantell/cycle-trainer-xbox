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
