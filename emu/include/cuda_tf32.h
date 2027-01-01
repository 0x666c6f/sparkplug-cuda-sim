// SPDX-License-Identifier: Apache-2.0
// In place of the toolkit's cuda_tf32.h: a number with the exponent of FP32 and 10 bits of mantissa, in the word of an FP32. Outside API 1.
// The low 13 bits of a word from memory stay, and only tensor cores leave them out. CUDA has these members in kernels of tiles only.
#ifndef __CUDA_TF32_H__
#define __CUDA_TF32_H__

#include <stdint.h>

#include "../rounding.h"
#include "cuda_bf16.h"
#include "cuda_fp16.h"

namespace emu::tf32 {
struct Format {
  typedef uint32_t Value, Bits;
  static constexpr int M = 10, E = 8;
  static constexpr Bits kNan = 0x3FFFFu;
};
template <rounding::Mode MODE, class From>
inline uint32_t word(typename From::Value v) {
  const rounding::Number n = rounding::number<From>(v);
  if (n.kind == rounding::Number::nan) return Format::kNan << 13;
  if (n.kind == rounding::Number::infinite || !n.m) return rounding::special<Format>(n.negative, n.kind == rounding::Number::infinite) << 13;
  return rounding::rounded<Format, MODE>(n.negative, n.m, n.e) << 13;
}
template <class T>
inline uint32_t whole(T v) {
  const bool negative = v < T(0);
  const unsigned long long m = negative ? 0ull - (unsigned long long)(v) : (unsigned long long)(v);
  return m ? rounding::rounded<Format, rounding::rn>(negative, m, 0) << 13 : 0u;
}
}  // namespace emu::tf32

struct alignas(4) __nv_tf32 {
  __nv_tf32() = default;
  explicit __nv_tf32(float x) : __x(emu::tf32::word<emu::rounding::rn, emu::rounding::F32>(x)) {}
  explicit __nv_tf32(double x) : __x(emu::tf32::word<emu::rounding::rn, emu::rounding::F64>(x)) {}
  explicit __nv_tf32(__half x) : __nv_tf32(__half2float(x)) {}
  explicit __nv_tf32(__nv_bfloat16 x) : __nv_tf32(__bfloat162float(x)) {}
  explicit __nv_tf32(unsigned short x) : __x(emu::tf32::whole(x)) {}
  explicit __nv_tf32(unsigned x) : __x(emu::tf32::whole(x)) {}
  explicit __nv_tf32(unsigned long x) : __x(emu::tf32::whole(x)) {}
  explicit __nv_tf32(unsigned long long x) : __x(emu::tf32::whole(x)) {}
  explicit __nv_tf32(short x) : __x(emu::tf32::whole(x)) {}
  explicit __nv_tf32(int x) : __x(emu::tf32::whole(x)) {}
  explicit __nv_tf32(long x) : __x(emu::tf32::whole(x)) {}
  explicit __nv_tf32(long long x) : __x(emu::tf32::whole(x)) {}
  explicit operator float() const { return emu::bits<float>(__x); }
  uint32_t __x;  // private in CUDA's header
};

#endif
