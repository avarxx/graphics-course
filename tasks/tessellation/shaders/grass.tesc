#version 450
#extension GL_ARB_separate_shader_objects : enable
#extension GL_GOOGLE_include_directive : require

// Adaptive tessellation of a blade. The three control points form a long thin triangle: the base
// is the short edge and both sides run along the blade, so only the sides need many segments.
// The level is interpolated from the distance to the camera, which keeps the close blades
// smooth and the far ones cheap. Switching adaptivity off gives the fixed number of segments.

#include "SceneParams.h"

layout(vertices = 3) out;

layout(location = 0) in vec3 vBase[];
layout(location = 1) in vec4 vShape[];
layout(location = 2) in vec4 vColorHeight[];
layout(location = 3) in vec2 vLocalCoord[];

layout(location = 0) out vec3 tBase[];
layout(location = 1) out vec4 tShape[];
layout(location = 2) out vec4 tColorHeight[];
layout(location = 3) out vec2 tLocalCoord[];

layout(binding = 1) uniform SceneUbo
{
  SceneParams params;
};

void main()
{
  tBase[gl_InvocationID] = vBase[gl_InvocationID];
  tShape[gl_InvocationID] = vShape[gl_InvocationID];
  tColorHeight[gl_InvocationID] = vColorHeight[gl_InvocationID];
  tLocalCoord[gl_InvocationID] = vLocalCoord[gl_InvocationID];

  // Every invocation writes the same levels, so only one of them has to compute them
  if (gl_InvocationID != 0)
    return;

  float level = params.grassTess.x;
  if (params.grassTess.w > 0.5)
  {
    const float dist = length(params.cameraPos.xyz - vBase[0]);
    const float start = params.grassTess.y;
    const float end = max(params.grassTess.z, start + 1.0);
    const float falloff = clamp((dist - start) / (end - start), 0.0, 1.0);
    level *= 1.0 - falloff;
  }
  level = clamp(level, 1.0, 64.0);

  // Edge 0 joins control points 1 and 2 (right side), edge 1 joins 2 and 0 (left side),
  // edge 2 joins 0 and 1 (the short base edge).
  gl_TessLevelOuter[0] = level;
  gl_TessLevelOuter[1] = level;
  gl_TessLevelOuter[2] = clamp(level * 0.25, 1.0, 4.0);
  gl_TessLevelInner[0] = level;
}
