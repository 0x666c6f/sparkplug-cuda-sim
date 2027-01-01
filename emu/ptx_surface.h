// SPDX-License-Identifier: Apache-2.0
// What tools/inline_ptx.py calls for suld.b and sust.b of PTX, over the surface objects of surface.h. Not for use by hand. docs/INLINE_PTX.md has the rules.
#ifndef CUDA_EMU_PTX_SURFACE_H
#define CUDA_EMU_PTX_SURFACE_H

#include "cuda_emu.h"
#include "surface.h"

namespace emu::ptx::surface {
enum Kind { k1D = cudaSurfaceType1D, k2D = cudaSurfaceType2D, k3D = cudaSurfaceType3D, k1DLayered = cudaSurfaceType1DLayered, k2DLayered = cudaSurfaceType2DLayered };  // macros, which are gone when the translator comes
/* x counts bytes. A layer is in z, as surface::transfer has it. */
template <class Part, size_t N>
inline void load(uint64_t object, int kind, uint32_t x, uint32_t y, uint32_t z, cudaSurfaceBoundaryMode mode, Part (&part)[N]) {
  ::emu::surface::transfer(object, kind, int(x), int(y), int(z), mode, part, sizeof part, false);
}
template <class Part, size_t N>
inline void store(uint64_t object, int kind, uint32_t x, uint32_t y, uint32_t z, cudaSurfaceBoundaryMode mode, const Part (&part)[N]) {
  Part copy[N];
  memcpy(copy, part, sizeof part);
  ::emu::surface::transfer(object, kind, int(x), int(y), int(z), mode, copy, sizeof copy, true);
}
/* sured.b: combine value into the element at byte x, as a GB10 does (tests/ptx_surface_reduce/README.md). The boundary mode is the one of
 * transfer: trap stops, zero leaves the surface as it is, clamp takes the element at the edge. The element must be as wide as the value;
 * a GB10 also takes narrower parts of wider elements, which stop here with the size of transfer. Lanes take turns and nothing between the
 * read and the write gives the turn away, so the two are one atomic step, as on a GB10. */
enum Reduction { kAdd, kMin, kMax, kAnd, kOr };
template <int OP, class T>
inline void reduce(uint64_t object, int kind, uint32_t x, uint32_t y, uint32_t z, cudaSurfaceBoundaryMode mode, T value) {
  static_assert(sizeof(T) == 4 || sizeof(T) == 8, "sured.b combines 32 or 64 bits");
  T old;
  ::emu::surface::transfer(object, kind, int(x), int(y), int(z), mode, &old, sizeof old, false);
  T result = OP == kAdd ? T(old + value) : OP == kMin ? (value < old ? value : old) : OP == kMax ? (old < value ? value : old)
           : OP == kAnd ? T(old & value) : T(old | value);
  ::emu::surface::transfer(object, kind, int(x), int(y), int(z), mode, &result, sizeof result, true);
}
/* suq.width, suq.height and suq.depth: 0 width, 1 height, 2 depth (emu::surface::extent, tests/ptx_surface_query). */
inline uint32_t query(uint64_t object, int what) {
  unsigned extent[3];
  ::emu::surface::extent(object, extent[0], extent[1], extent[2]);
  return extent[what];
}
}  // namespace emu::ptx::surface

#endif
