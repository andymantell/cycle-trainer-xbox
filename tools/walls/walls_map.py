# walls_map.py - a map of a stage's dry-stone walls (core/walls.cpp), from the dump
# scenery.cpp writes with WALLS_DEBUG=1 WALLS_DUMP=<dir> (e.g. running lod_test): the land's
# height shaded, water blue, the trail red, the walls white. Writes <dump>.png beside each.
#
# Run:  python3 -I tools/walls/walls_map.py /tmp/wd/walls-moor-8-mtb.txt
import sys, numpy as np
from PIL import Image, ImageDraw
for path in sys.argv[1:]:
    L=open(path).read().splitlines()
    x0,x1,z0,z1,wy=map(float,L[0].split()[1:])
    H=np.array([list(map(float,l.split()[1:])) for l in L if l.startswith('h ')])
    S=1000/max(x1-x0,z1-z0)
    img=Image.new('RGB',(int((x1-x0)*S),int((z1-z0)*S)))
    h=(H-H.min())/(np.ptp(H)+1e-6)
    a=(np.stack([h*120+60,h*140+70,h*90+50],-1)).astype(np.uint8)
    a[H<wy]=[40,70,140]
    im=Image.fromarray(a).resize(img.size)
    d=ImageDraw.Draw(im)
    P=lambda x,z:((x-x0)*S,(z-z0)*S)
    for l in L:
        if l.startswith('road'):
            v=list(map(float,l.split()[1:])); d.line([P(v[i],v[i+1]) for i in range(0,len(v),2)],fill=(230,60,40),width=3)
        if l.startswith('wall'):
            v=list(map(float,l.split()[1:])); d.line([P(v[i],v[i+1]) for i in range(0,len(v),2)],fill=(250,250,250),width=1)
    im.save(path.replace('.txt','.png'))
