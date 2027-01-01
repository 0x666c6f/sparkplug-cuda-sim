// SPDX-License-Identifier: Apache-2.0
// The FP32 functions of include/cuda_tile.h with the bits of a GB10. They are in the library, since device_math.h, which has them, makes macros of their names.
#ifndef CUDA_EMU_TILE_MATH_H
#define CUDA_EMU_TILE_MATH_H

namespace emu::tile_math {
enum class One { kRootFast, kInverseRoot, kExp, kExpFast, kExp2, kLog, kLog2, kSin, kCos, kTan, kSinh, kCosh, kTanh, kTanhFast };
enum class Two { kPow, kAtan2, kQuotientFast, kQuotientFull };
// flush: subnormal numbers are 0, going in and coming out.
float of(One f, float x, bool flush = false);
float of(Two f, float x, float y, bool flush = false);
float power(float x, int n);
}  // namespace emu::tile_math

#endif
