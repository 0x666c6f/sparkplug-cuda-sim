// SPDX-License-Identifier: Apache-2.0
// Scalar video minimum, maximum, clamped shifts, multiply-add and compare (PTX ISA 9.5 Section 9.7.17) for
// tools/inline_ptx.py (outside API 1), as a GB10 gives them (tests/ptx_video_scalar_minmax).
#ifndef CUDA_EMULATOR_PTX_VIDEO_SCALAR_MISC_H
#define CUDA_EMULATOR_PTX_VIDEO_SCALAR_MISC_H

#include "cuda_emu.h"

namespace emu::ptx::video_scalar_misc {

// vmin and vmax on whole words: a and b read by their type; .sat cannot change the result.
template <bool Signed, bool Max>
inline uint32_t minmax(uint32_t a, uint32_t b) {
  const bool less = Signed ? int32_t(a) < int32_t(b) : a < b;
  return Max ? (less ? b : a) : (less ? a : b);
}

// vshl and vshr .u32.u32.u32.clamp: the count is clamped to 32, so a count of 32 or more gives 0.
template <bool Left>
inline uint32_t shift_clamp(uint32_t a, uint32_t b) {
  if (b >= 32u) return 0u;
  return Left ? a << b : a >> b;
}

// vmad.u32.u32.u32: the low 32 bits of a * b + c.
inline uint32_t mad(uint32_t a, uint32_t b, uint32_t c) { return uint32_t(uint64_t(a) * b + c); }

// vset.u32.u32.eq: 1 if a equals b, else 0.
inline uint32_t set_eq(uint32_t a, uint32_t b) { return a == b ? 1u : 0u; }

}  // namespace emu::ptx::video_scalar_misc

#endif
