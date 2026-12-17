// Switches for the lit pass's ways of lighting that can be turned back to
// how they were, to compare them (stage_demo --contact, --tone; the GPU
// probe), and the tone curves on the CPU.
#pragma once

// Contact shadows (d3d12/contact_cs.hlsl): the short shadows where things
// meet the ground and each other, which the sun's shadow maps are too
// coarse to draw, marched through the depth pre-pass towards the sun. On
// by default; --contact off: as before.
extern bool gContactShadows;

// The filmic tone curve (d3d12/tone.hlsli): a toe that deepens the shade,
// mid grey where it was. On by default; --tone old: the curve as before.
extern bool gToneFilm;

// The far land's cover (d3d12/farcover.hlsli): woods drawn as crowns,
// fields with walls and hedges, bracken and heather in patches, scree,
// past ~150 m where the land is otherwise its vertex colour alone. On by
// default; --farcover off: as before.
extern bool gFarCover;

namespace tone {
// The curves as tone.hlsli has them, one channel: linear HDR in, display
// linear out (before the 1/2.2), and back.
float old(float c);
float oldInverse(float y);
float film(float c);  // with kFilmGain
float filmInverse(float y);
// A colour channel given as it should look (sRGB 0..255) back to the light
// that shows as it, by the curve in use (gToneFilm).
float untone(unsigned char c);
}  // namespace tone
