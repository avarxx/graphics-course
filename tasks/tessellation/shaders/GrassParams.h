#ifndef GRASS_PARAMS_H_INCLUDED
#define GRASS_PARAMS_H_INCLUDED

#include "cpp_glsl_compat.h"

// Keep this in sync with the placement buffer in the C++ renderer
#define GRASS_MAX_INSTANCES 1500000

// One instance is exactly one blade: a tessellation patch of two base corners and the tip
#define GRASS_PATCH_CONTROL_POINTS 3

// Number of segments along the blade at full detail, also used when adaptivity is turned off
#define GRASS_MAX_TESS_LEVEL 8


// Push constants of the GPU placement compute shader (not needed by the draw passes)
struct GrassPlacementPush
{
  shader_vec4 grid;  // x = cells per side, y = cell size (m), z = radius (m), w = blades per cell
  shader_vec4 extra; // x = seed, y = 1 if per-blade frustum culling is enabled
};


#endif // GRASS_PARAMS_H_INCLUDED
