#version 450
#extension GL_ARB_separate_shader_objects : enable
#extension GL_GOOGLE_include_directive : require

// One grass blade is a single tessellation patch of three control points: the two corners of the
// base and the tip. The tessellation control shader picks how fine the patch is, the evaluation
// shader interpolates the bend, so the CPU only ever submits three vertices per blade.

layout(location = 0) in vec2 vLocal; // (-1, 0) = base left, (+1, 0) = base right, (0, 1) = tip

struct GrassInstance
{
  vec4 posHeight; // xyz = base world position, w = height
  vec4 shape;     // x = width, y = yaw (radians), z = lean, w = wind phase
  vec4 color;     // rgb = albedo (linear)
};

layout(std430, binding = 0) readonly buffer Instances
{
  GrassInstance instances[];
};

layout(location = 0) out vec3 vBase;
layout(location = 1) out vec4 vShape;
layout(location = 2) out vec4 vColorHeight;
layout(location = 3) out vec2 vLocalCoord;

out gl_PerVertex
{
  vec4 gl_Position;
};

void main()
{
  const GrassInstance inst = instances[gl_InstanceIndex];

  vBase = inst.posHeight.xyz;
  vShape = inst.shape;
  vColorHeight = vec4(inst.color.rgb, inst.posHeight.w);
  vLocalCoord = vLocal;

  // The patch is a triangle in world space, so the control points already carry the base point.
  gl_Position = vec4(vBase, 1.0);
}
