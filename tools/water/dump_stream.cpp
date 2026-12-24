// A stage's stream, worked out frame by frame (game/core/stream_sim.h), with
// the land and stones round it, for tools/water/streams.js to draw. Link
// against the game's core library (cmake -S game -B build), then:
//
//   dump_stream moor 4 428 scene.bin 90 30 [speed]
//
// biome, seed, course distance, the file, frames, frames a second, and how
// fast the rider rides on from there (m/s; left out: they stand still).
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <string>
#include "stage.h"
#include "biome.h"
#include "meshes.h"
#include "stream_sim.h"
int main(int c,char**v){ gStreams=true; preloadParts(); BiomeId b; biomeFromKey(v[1],&b); WorkoutSpec sp=defaultSpec(Mode::Rolling); sp.seed=atoi(v[2]); sp.scenery=int(b)+1; sp.bike=1; Journey j(sp,false); auto st=buildStage(j.nextCourse(),0);
 float s=atof(v[3]); int F=atoi(v[5]); float dt=1.f/atof(v[6]); bool ride=c>7&&atof(v[7])>0; float V=ride?atof(v[7]):0;
 auto rp=st->road.at(s); auto a=st->road.at(s+(ride?V*F*dt*.5f:0)+4).pos; StreamSim sim; sim.follow(*st,a); sim.run(8);
 FILE*f=fopen(v[4],"wb"); auto W=[&](const void*p,size_t n){fwrite(p,1,n,f);}; 
 int G=300; float g=.15f; float ox=a.x-G*g/2,oz=a.z-G*g/2; float hd[8]={ox,oz,g,rp.pos.x,rp.pos.y,rp.pos.z,rp.forward.x,rp.forward.z}; W(&G,4); W(hd,32);
 for(int z=0;z<G;z++)for(int x=0;x<G;x++){float y=st->terrain->surfaceAt(ox+x*g,oz+z*g); W(&y,4);} 
 std::vector<float> t; for(auto&w:st->scenery.wading){ if(std::hypot(w.m.m12-a.x,w.m.m14-a.z)>22) continue; for(auto&q:part(w.name).pos){auto p=Vector3Transform(q,w.m); t.insert(t.end(),{p.x,p.y,p.z});}} int n=t.size()/3; W(&n,4); W(t.data(),t.size()*4);
 Color wt=biome(b).waterTop; float tc[3]={wt.r/255.f,wt.g/255.f,wt.b/255.f}; W(tc,12);
 W(&F,4); StreamSurface sf; for(int k=0;k<F;k++){ StreamPush pu[2]; float at=s+V*k*dt; for(int q=0;q<2;q++){auto r=st->road.at(at+(q?1.1f:0));pu[q]={r.pos,Vector3Scale(r.forward,V),.13f};} sim.run(dt,pu,ride?2:0); sim.surface(sf,a.x,a.z,16.4f); auto r=st->road.at(at); float rr[5]={r.pos.x,r.pos.y,r.pos.z,r.forward.x,r.forward.z}; W(rr,20); int nv=sf.verts.size(),ni=sf.index.size(); W(&nv,4);W(&ni,4);W(sf.verts.data(),nv*36);W(sf.index.data(),ni*4);} fclose(f); printf("%s stones %d verts\n",v[1],n);}
