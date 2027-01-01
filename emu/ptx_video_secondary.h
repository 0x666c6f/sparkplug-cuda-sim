// SPDX-License-Identifier: Apache-2.0
// Scalar video instructions with a secondary operation (PTX ISA 9.5 Section 9.7.17) for tools/inline_ptx.py
// (outside API 1), as a GB10 gives them (tests/ptx_video_scalar_secondary).
#ifndef CUDA_EMULATOR_PTX_VIDEO_SECONDARY_H
#define CUDA_EMULATOR_PTX_VIDEO_SECONDARY_H

#include "cuda_emu.h"

namespace emu::ptx::video_secondary {

enum Op { add, sub, absdiff, min, max };
enum Op2 { plus, lower, upper };

// vadd, vsub, vabsdiff, vmin and vmax d, a, b, c with .add, .min or .max: a and b read by their types and combined
// exactly; .sat clamps that result to the destination type; c is read by the destination type; the secondary operation
// adds c or takes the smaller or the larger exactly; the low 32 bits are kept.
template <bool DSigned, bool ASigned, bool BSigned, Op O, bool Sat, Op2 O2>
inline uint32_t word(uint32_t a, uint32_t b, uint32_t c) {
  const int64_t x = ASigned ? int64_t(int32_t(a)) : int64_t(a), y = BSigned ? int64_t(int32_t(b)) : int64_t(b);
  int64_t t = O == add ? x + y : O == sub ? x - y : O == absdiff ? (x < y ? y - x : x - y) : O == min ? (x < y ? x : y) : (x < y ? y : x);
  if (Sat) {
    const int64_t lo = DSigned ? -(int64_t(1) << 31) : 0, hi = DSigned ? (int64_t(1) << 31) - 1 : (int64_t(1) << 32) - 1;
    t = t < lo ? lo : t > hi ? hi : t;
  }
  const int64_t z = DSigned ? int64_t(int32_t(c)) : int64_t(c);
  const int64_t r = O2 == plus ? t + z : O2 == lower ? (t < z ? t : z) : (t < z ? z : t);
  return uint32_t(r);
}

}  // namespace emu::ptx::video_secondary

#endif
