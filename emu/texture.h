/* texture.h — CUDA arrays and texture objects: what the device functions of texture_indirect_functions.h read.
 *
 * The rules are those of a GB10 (tests/texture has its answers): where a coordinate lands, how many bits a weight has, how
 * texels are cut and rounded when they are blended. docs/CUDA_SCOPE.md has them in words. What is not there stops. */
#ifndef CUDA_EMU_TEXTURE_H
#define CUDA_EMU_TEXTURE_H

#include <stddef.h>
#include <stdint.h>

#include "texture_types.h"

namespace emu {

/* Gather is tex2Dgather and tld4 of a plane; LayeredGather, CubeGather and LayeredCubeGather are those of tld4 over layers of planes (.a2d),
 * cubemaps (.cube) and layers of cubemaps (.acube), which take the component from `component`. */
enum class Shape { Fetch, D1, D2, D3, Layered1, Layered2, Gather, Cube, LayeredCube, LayeredGather, CubeGather, LayeredCubeGather };
enum class Detail { Base, Level, Gradient }; // which mipmap level: the first, the one asked for, the one the derivatives give

struct TextureRead {
  Shape shape;
  Detail detail = Detail::Base;
  float at[3] = {0, 0, 0};
  int32_t layer = 0;     // the texel of Fetch, the component of Gather too
  int32_t component = 0; // of LayeredGather, CubeGather and LayeredCubeGather: 0 to 3 for r, g, b and a
  float level = 0;
  float dx[3] = {0, 0, 0}, dy[3] = {0, 0, 0};
  /* What only PTX has, and tests/texture_modes holds to a GB10: an offset in texels, -8 to 7, and with `whole` the coordinates `texel` in place of `at`. */
  int32_t offset[3] = {0, 0, 0}, texel[3] = {0, 0, 0};
  bool whole = false;
};
struct Texel {
  uint32_t word[4];
  bool resident;
};
/* The four registers of the instruction. A name that does not live stops the process. */
Texel read_texture(cudaTextureObject_t object, const TextureRead& read);
/* txq.width, txq.height and txq.depth of PTX, and their .level forms: the size of a level of the texture (of its view), as a GB10 answers
 * (tests/texture_txq_width). A line answers a height of 1, layers of a line their number as the height, layers of planes and of cubemaps
 * their number as the depth; linear memory has a width alone. A level that the texture does not have answers 0; txq without .level is level 0.
 * The other attributes of txq are not here: a GB10 refuses to launch a kernel that has them. */
enum class TextureQuery { Width, Height, Depth };
uint32_t query_texture(cudaTextureObject_t object, TextureQuery what, int32_t level = 0);
/* cudaMemcpy3D where one side or both are CUDA arrays. The runtime has checked the direction, and records the error. */
cudaError_t copy_with_arrays(const cudaMemcpy3DParms* p);

} // namespace emu

#endif
