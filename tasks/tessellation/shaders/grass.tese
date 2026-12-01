#version 450
#extension GL_ARB_separate_shader_objects : enable
#extension GL_GOOGLE_include_directive : require

// Every generated vertex is interpolated from the three control points with barycentric
// coordinates and only then displaced by the wind, so the extra vertices really bend the blade
// instead of sliding along a straight edge. Barycentrics: x = base left, y = base right,
// z = tip, which gives the height fraction and the side coordinate of the strip directly.

#include "SceneParams.h"

layout(triangles, fractional_odd_spacing, ccw) in;

layout(location = 0) in vec3 tBase[];
layout(location = 1) in vec4 tShape[];
layout(location = 2) in vec4 tColorHeight[];
layout(location = 3) in vec2 tLocalCoord[];

layout(binding = 1) uniform SceneUbo
{
  SceneParams params;
};

layout(location = 0) out VS_OUT
{
  vec3 wPos;
  vec3 wNorm;
  vec3 color;
  float t;
}
vOut;

out gl_PerVertex
{
  invariant vec4 gl_Position;
};

void main()
{
  const vec3 base = tBase[0];
  const float height = tColorHeight[0].w;
  const float width = tShape[0].x;
  const float yaw = tShape[0].y;
  const float lean = tShape[0].z;
  const float phase = tShape[0].w;

  const float sideCoord = gl_TessCoord.y - gl_TessCoord.x;
  const float t = clamp(gl_TessCoord.z, 0.0, 1.0);

  // Camera-facing ribbon: the blade is always seen from its wide side, but the random yaw
  // twists it a little so that the field does not look like a fan of identical billboards.
  const vec3 toCamera = params.cameraPos.xyz - base;
  const vec3 up = vec3(0.0, 1.0, 0.0);
  vec3 right = cross(up, toCamera);
  right = length(right) > 1e-5 ? normalize(right) : vec3(1.0, 0.0, 0.0);
  const vec3 forward = normalize(cross(right, up));
  right = normalize(right * cos(yaw) + forward * sin(yaw));

  // Wind: two travelling waves along the wind direction, with a per-blade phase. The wave is
  // sampled in world space, so gusts visibly run over the field instead of every blade moving
  // in sync.
  const vec2 windDir = normalize(vec2(params.grassWind.x, params.grassWind.y));
  const float time = params.cameraPos.w;
  const float along = dot(base.xz, windDir);
  const float wave = 0.65 * sin(time * params.grassWind.w + phase + along * 0.11) +
    0.35 * sin(time * params.grassWind.w * 1.73 + phase * 0.7 + along * 0.037);
  const float bendAmount = params.grassWind.z * height * (0.25 + 0.75 * wave);

  const vec3 leanDir = vec3(cos(yaw * 3.0 + phase), 0.0, sin(yaw * 3.0 + phase));
  const float curve = t * t;

  // Base is fixed, tip bends: the bend grows quadratically with height along the blade.
  const vec3 bend = vec3(windDir.x, 0.0, windDir.y) * bendAmount + leanDir * (lean * height);
  const vec3 offset = up * (t * height) + bend * curve;

  // The strip narrows towards the tip, ending almost in a point.
  const float widthScale = 1.0 - 0.92 * t;
  const vec3 side = right * (sideCoord * width * 0.5 * widthScale);

  vOut.wPos = base + side + offset;
  vOut.color = tColorHeight[0].rgb * mix(0.55, 1.0, t);
  vOut.t = t;

  // Tangent of the bent curve, used to build a normal that follows the blade
  const vec3 tangent = normalize(up * height + bend * (2.0 * t));
  const vec3 n = cross(right, tangent);
  vOut.wNorm = length(n) > 1e-5 ? normalize(n) : up;

  gl_Position = params.viewProj * vec4(vOut.wPos, 1.0);
}
