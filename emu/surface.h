#ifndef CUDA_EMULATOR_SURFACE_H
#define CUDA_EMULATOR_SURFACE_H

#include <stddef.h>
#include "surface_types.h"

// Declared only, so that this header reads no runtime API under CUDA_EMU_CORE_TYPES_ONLY (tests/core_types);
// texture_types.h has it whole.
struct cudaChannelFormatDesc;

namespace emu {

// Non-owning binding. Keep the packed bytes and the binding alive until all launches finish.
// Height and depth are one for unused axes. Depth counts layers or faces for arrays and cubes.
class Surface {
 public:
  Surface(int kind, void* data, size_t capacity, int element_bytes, int width, int height = 1, int depth = 1);
  // With the channel format of a CUDA array for surface loads and stores. It takes the formats a GB10 takes and
  // stops for the others; the element is as wide as the format.
  Surface(const cudaChannelFormatDesc& format, int kind, void* data, size_t capacity, int width, int height = 1, int depth = 1);
  ~Surface();
  Surface(const Surface&) = delete;
  Surface& operator=(const Surface&) = delete;
  cudaSurfaceObject_t object() const { return id_; }

 private:
  cudaSurfaceObject_t id_;
};

namespace surface {
// The channel format of a binding, as cudaGetChannelDesc gives it for the array on a GB10. Stops for a binding made
// with an element size alone.
cudaChannelFormatDesc format(cudaSurfaceObject_t object);
}  // namespace surface

namespace surface {
void transfer(cudaSurfaceObject_t object, int kind, int x, int y, int z, cudaSurfaceBoundaryMode mode,
              void* value, size_t bytes, bool write);
// What suq.width, suq.height and suq.depth of PTX give on a GB10: elements, and 0 for an axis the kind lacks.
// A 1D layered surface has its layers in the height, a 2D layered or cubemap surface its layers or faces in the depth.
void extent(cudaSurfaceObject_t object, unsigned& width, unsigned& height, unsigned& depth);
}  // namespace surface
}  // namespace emu

#endif
