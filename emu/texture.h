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

enum class Shape { Fetch, D1, D2, D3, Layered1, Layered2, Gather, Cube, LayeredCube };
enum class Detail { Base, Level, Gradient }; // which mipmap level: the first, the one asked for, the one the derivatives give

struct TextureRead {
  Shape shape;
  Detail detail = Detail::Base;
  float at[3] = {0, 0, 0};
  int32_t layer = 0; // the texel of Fetch, the component of Gather too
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
/* What txq.width, .height and .depth of PTX give (axis 0, 1, 2), and txq.level.* with `level`: the sides of that level of the array, as a GB10
 * has them (tests/texture_queries). A 1D array is 1 high; the layers of a layered 1D array are its height and those of a layered 2D array its
 * depth; a cubemap is 0 deep and a layered one as deep as its cubes; linear memory is its texels wide; a level that is not there is 0. */
uint32_t texture_size(cudaTextureObject_t object, int axis, uint32_t level);
/* istypep of PTX, which looks at the value alone: .texref is bit 61, .samplerref bit 62 and .surfref bit 63 (tests/texture_queries). */
inline bool handle_is(uint64_t value, int kind) { return (value >> (61 + kind)) & 1; } // kind 0 texref, 1 samplerref, 2 surfref
/* cudaMemcpy3D where one side or both are CUDA arrays. The runtime has checked the direction, and records the error. */
cudaError_t copy_with_arrays(const cudaMemcpy3DParms* p);

} // namespace emu

#endif
