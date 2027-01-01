// SPDX-License-Identifier: Apache-2.0
// In front of <cuda/std/__cmath/lerp.h> in libcu++. Its __lerp computes t * b + (1 - t) * a, or a + t * (b - a), with plain operators, and g++ rounds them as the host's
// options say: twice at -O0, once where it contracts at -O3, and with the host's NaNs. nvcc of CUDA 13.0 and 13.5 makes one sequence of sm_121 at -O0 and at -O3 alike,
// for float, double, __half and __nv_bfloat16 (whose overloads take the float one):
//
//   u = -t + 1   m = a * u   r = fma(t, b, m)                           when a and b are not of strictly the same sign
//   d = -a + b   x = fma(t, d, a)                                       else, when t is not 1; then b < x or x < b picks x or b, as in the source
//
// Here is that sequence, rounded once per step in integers (rounding.h), with the GB10's NaNs: FP32 makes its one NaN, FP64 passes that of the operand the
// instruction takes first (DADD and DMUL their second, DFMA its second, third, first), made quiet, with its own sign even where the instruction negates it. With CUDA_EMU_FTZ, as with
// nvcc -ftz=true, the FP32 steps and comparisons take a subnormal for 0 and make none. What the function returns unchanged, b and x, keeps its bits.
// libcu++'s functions stay under other names: a constant expression takes theirs, which nvcc's front end works out too, and so does long double.
#ifndef CUDA_EMU_CMATH_LERP_H
#define CUDA_EMU_CMATH_LERP_H

#if !__has_include_next(<cuda/std/__cmath/lerp.h>)
#error "libcu++ is not on the include path: add the toolkit's include/cccl behind the emulator's include"
#endif

#include "../../../../rounding.h"

namespace emu {
namespace lerp_gb10 {
#ifdef CUDA_EMU_FTZ
constexpr bool kFtz = true;
#else
constexpr bool kFtz = false;
#endif
typedef rounding::F32 F32;
typedef rounding::F64 F64;

inline uint32_t w32(float v) { return bits<uint32_t>(v); }
inline uint64_t w64(double v) { return bits<uint64_t>(v); }
inline float in(float v) { return kFtz && (w32(v) & 0x7FFFFFFFu) < 0x00800000u ? bits<float>(w32(v) & 0x80000000u) : v; }
inline float neg(float v) { return bits<float>(w32(v) ^ 0x80000000u); }
inline bool nan(double v) { return (w64(v) & 0x7FFFFFFFFFFFFFFFu) > 0x7FF0000000000000u; }
inline double neg(double v) { return nan(v) ? v : bits<double>(w64(v) ^ 0x8000000000000000u); }  // a NaN passes with its own sign
inline double quiet(double v) { return bits<double>(w64(v) | 0x0008000000000000u); }

// A GB10 decides with an unbounded exponent whether an FP32 result is subnormal: one that rounds up to 2^-126 from far enough below is 0 too, which the same
// step on an operand times 2^24 shows.
template <class Again> inline float flushed(float v, Again again) {
  const uint32_t m = w32(v) & 0x7FFFFFFFu;
  if (!kFtz || m > 0x00800000u) return v;
  if (m == 0x00800000u) {
    const float s = again();
    if (!(s > -0x1p-102f && s < 0x1p-102f)) return v;
  }
  return bits<float>(w32(v) & 0x80000000u);
}
inline float add(float a, float b) { return in(rounding::add<F32, rounding::rn>(in(a), in(b))); }
inline float mul(float a, float b) {
  a = in(a), b = in(b);
  return flushed(rounding::mul<F32, rounding::rn>(a, b), [=] {
    const bool first = (w32(a) & 0x7FFFFFFFu) < (w32(b) & 0x7FFFFFFFu);
    return rounding::mul<F32, rounding::rn>(first ? a * 0x1p24f : a, first ? b : b * 0x1p24f);
  });
}
inline float fma(float a, float b, float c) {
  a = in(a), b = in(b), c = in(c);
  return flushed(rounding::fma<F32, rounding::rn>(a, b, c), [=] {
    const bool first = (w32(a) & 0x7FFFFFFFu) < (w32(b) & 0x7FFFFFFFu);
    return rounding::fma<F32, rounding::rn>(first ? a * 0x1p24f : a, first ? b : b * 0x1p24f, c * 0x1p24f);
  });
}
inline double add(double a, double b) { return rounding::add<F64, rounding::rn>(b, a); }  // a NaN b first
inline double mul(double a, double b) { return rounding::mul<F64, rounding::rn>(b, a); }
inline double fma(double a, double b, double c) {
  if (nan(b) || nan(c) || nan(a)) return quiet(nan(b) ? b : nan(c) ? c : a);
  return rounding::fma<F64, rounding::rn>(a, b, c);
}
inline bool le0(float v) { return in(v) <= 0.0f; }
inline bool ge0(float v) { return in(v) >= 0.0f; }
inline bool eq(float a, float b) { return in(a) == in(b); }
inline bool gt(float a, float b) { return in(a) > in(b); }
inline bool lt(float a, float b) { return in(a) < in(b); }
inline bool le0(double v) { return v <= 0.0; }
inline bool ge0(double v) { return v >= 0.0; }
inline bool eq(double a, double b) { return a == b; }
inline bool gt(double a, double b) { return a > b; }
inline bool lt(double a, double b) { return a < b; }

template <class F> inline F lerp(F a, F b, F t) {
  if ((le0(a) && ge0(b)) || (ge0(a) && le0(b))) return fma(t, b, mul(a, add(neg(t), F(1))));
  if (eq(t, F(1))) return b;
  const F x = fma(t, add(neg(a), b), a);
  if (gt(t, F(1)) == gt(b, a)) return lt(b, x) ? x : b;
  return lt(x, b) ? x : b;
}
}  // namespace lerp_gb10
}  // namespace emu

#define __lerp cuda_emu_libcudacxx_lerp_steps
#define lerp cuda_emu_libcudacxx_lerp
#include_next <cuda/std/__cmath/lerp.h>
#undef lerp
#undef __lerp

#if defined(_CCCL_BEGIN_NAMESPACE_CUDA_STD)
_CCCL_BEGIN_NAMESPACE_CUDA_STD
#else
_LIBCUDACXX_BEGIN_NAMESPACE_STD
#endif
[[nodiscard]] constexpr float lerp(float __a, float __b, float __t) noexcept {
  return __builtin_is_constant_evaluated() ? cuda_emu_libcudacxx_lerp(__a, __b, __t) : ::emu::lerp_gb10::lerp(__a, __b, __t);
}
[[nodiscard]] constexpr double lerp(double __a, double __b, double __t) noexcept {
  return __builtin_is_constant_evaluated() ? cuda_emu_libcudacxx_lerp(__a, __b, __t) : ::emu::lerp_gb10::lerp(__a, __b, __t);
}
#if _LIBCUDACXX_HAS_NVFP16()
[[nodiscard]] inline __half lerp(__half __a, __half __b, __half __t) noexcept {
  return __float2half(::emu::lerp_gb10::lerp(__half2float(__a), __half2float(__b), __half2float(__t)));
}
#endif
#if _LIBCUDACXX_HAS_NVBF16()
[[nodiscard]] inline __nv_bfloat16 lerp(__nv_bfloat16 __a, __nv_bfloat16 __b, __nv_bfloat16 __t) noexcept {
  return __float2bfloat16(::emu::lerp_gb10::lerp(__bfloat162float(__a), __bfloat162float(__b), __bfloat162float(__t)));
}
#endif
// long double as libcu++ has it, and arithmetic operands of other types in the type they promote to: float or double as above.
template <class _A1, class _A2, class _A3>
[[nodiscard]] constexpr auto lerp(_A1 __a, _A2 __b, _A3 __t) noexcept -> decltype(cuda_emu_libcudacxx_lerp(__a, __b, __t)) {
  typedef decltype(cuda_emu_libcudacxx_lerp(__a, __b, __t)) _Rp;
  if constexpr (::std::is_same<_Rp, float>::value || ::std::is_same<_Rp, double>::value) {
    return ::cuda::std::lerp(_Rp(__a), _Rp(__b), _Rp(__t));
  } else {
    return cuda_emu_libcudacxx_lerp(__a, __b, __t);
  }
}
#if defined(_CCCL_BEGIN_NAMESPACE_CUDA_STD)
_CCCL_END_NAMESPACE_CUDA_STD
#else
_LIBCUDACXX_END_NAMESPACE_STD
#endif

#endif
