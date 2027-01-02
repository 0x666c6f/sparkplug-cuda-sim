// SPDX-License-Identifier: Apache-2.0
// Runtime support for tools/inline_ptx.py, outside API 1. Include via ptx_traps.h.
#ifndef CUDA_EMULATOR_PTX_INLINE_H
#define CUDA_EMULATOR_PTX_INLINE_H

#include "ptx_fp_self.h"
#include "ptx_packed_wrap.h"
#include "add_bf16x2.h"
#include "e2m1x2.h"
#include "e4m3x2.h"
#include "e5m2x2.h"
#include "approx_unit.h"
#include "ptx_fp32_fp46.h"
#include "ptx_packed_extrema.h"
#include "bulk.h"
#include "ptx_fp32_fp8.h"
#include "ptx_fp32_half_pair_rn.h"
#include "mma_gb10.h"
#include "ptx_fp46_half.h"
#include "mma_s8.h"
#include "ptx_packed_half_fp46.h"
#include "ptx_bits.h"
#include "ptx_packed_bf16_expand.h"
#include "ptx_int.h"
#include "ptx_sreg.h"
#include "ptx_mem_order.h"
#include "ptx_cvt_int.h"
#include "ptx_video.h"
#include "ptx_cvt_f64_short.h"
#include "ptx_cvt_short_cross.h"
#include "ptx_cvt_short_f64.h"
#include "ptx_cvt_fp32_short.h"
#include "ptx_fp8_narrow.h"
#include "ptx_mov.h"
#include "ptx_fp32_half_pair_rz.h"
#include "ptx_shared_ldst.h"
#include "ptx_gb10_smem.h"
#include "ptx_atom_scalar.h"
#include "ptx_local_ldst.h"
#include "ptx_atom_order.h"
#include "ptx_global_ldst.h"
#include "ptx_carry.h"
#include "rounding.h"
#include "sqrt_bf16_rn.h"
#include "ue8m0x2.h"
#include "ptx_packed_integer.h"
#include "ptx_tf32_narrow.h"
#include "ptx_cvt_s2f6_scaled.h"
#include "ptx_cvt_fp8_scaled.h"
#include "ptx_cvt_fp6_scaled.h"
#include "ptx_cvt_s2f6_expand_scale.h"

#ifdef CUDA_EMU_ATOMICS
#include "atomics.h"
#endif

#include "ptx_bf16_fp8.h"

namespace emu::ptx {

// q is one device register. Keep a single 16-byte operation even when the
// host needs libatomic. Intrinsic declarations remain in the atomics layer.
using Register128 = unsigned __int128;

template <class Reg, class T>
inline constexpr bool wide_operand = std::is_same_v<Reg, Register128> && std::is_same_v<T, __int128>;

// Copy the register bits, never perform an implicit numeric conversion.
// The only pointer constraint of this subset is "l" on a 64-bit host.
template <class Reg, class T>
inline Reg input(T x) {
  static_assert((std::is_integral_v<T> && std::is_unsigned_v<Reg>) ||
                (std::is_pointer_v<T> && std::is_same_v<Reg, uint64_t>) ||
                std::is_same_v<T, Reg> || wide_operand<Reg, T>, "inline PTX input constraint and type disagree");
  return bits<Reg>(x);
}

template <class T, class Reg>
inline void output(T& x, Reg value) {
  using V = std::remove_cv_t<T>;
  static_assert((std::is_integral_v<V> && std::is_unsigned_v<Reg>) || (std::is_pointer_v<V> && std::is_same_v<Reg, uint64_t>) ||
                std::is_same_v<V, Reg> || wide_operand<Reg, V>, "inline PTX output constraint and type disagree");
  x = bits<V>(value);
}

// Preserve an asm volatile even when the caller ignores the output. A memory
// clobber additionally bounds compiler motion on both sides of the statement.
struct WideDoubleToHalf {
  using Value = uint16_t;
  using Bits = uint16_t;
  static constexpr int M = 10, E = 5;
};

template <rounding::Mode Mode, bool Saturate>
inline uint16_t narrow_double_to_wide_half(double source) {
  const auto n = rounding::number<rounding::F64>(source);
  const uint64_t word = bits<uint64_t>(source);
  if (n.kind == rounding::Number::nan) {
    if constexpr (Saturate) return 0u;
    return (uint16_t(n.negative) << 15) | 0x7e00u | ((word >> 42) & 0x3ffu);
  }
  if constexpr (Saturate) {
    if (n.negative) return 0u;
    if (word >= 0x3ff0000000000000ull) return 0x3c00u;
  }
  if (n.kind == rounding::Number::infinite)
    return rounding::special<WideDoubleToHalf>(n.negative, true);
  return rounding::rounded<WideDoubleToHalf, Mode>(n.negative, n.m, n.e);
}

template <class T>
inline T sum(T a, T b) { return T(a + b); }
inline uint32_t saturating_add_u32(uint32_t a, uint32_t b) {
  const uint64_t sum = uint64_t(a) + b;
  return sum > UINT32_MAX ? UINT32_MAX : uint32_t(sum);
}

// add.sat on Lanes lanes of Bits bits packed in one 32-bit register, as
// add.sat.s32/u32, .s16x2/.u16x2 and .s8x4/.u8x4: each lane is summed
// exactly and clamped to its own signed or unsigned range.
template <unsigned Bits, bool Signed>
inline uint32_t add_sat(uint32_t a, uint32_t b) {
  static_assert(Bits == 8 || Bits == 16 || Bits == 32, "add.sat lanes are 8, 16 or 32 bits");
  constexpr uint64_t mask = (uint64_t(1) << Bits) - 1;
  constexpr int64_t lo = Signed ? -(int64_t(1) << (Bits - 1)) : 0;
  constexpr int64_t hi = Signed ? (int64_t(1) << (Bits - 1)) - 1 : int64_t(mask);
  auto lane = [](uint32_t word, unsigned at) {
    const uint64_t raw = (word >> at) & mask;
    return Signed && (raw >> (Bits - 1)) ? int64_t(raw) - int64_t(mask) - 1 : int64_t(raw);
  };
  uint32_t out = 0;
  for (unsigned at = 0; at < 32; at += Bits) {
    int64_t total = lane(a, at) + lane(b, at);
    total = total < lo ? lo : total > hi ? hi : total;
    out |= uint32_t(uint64_t(total) & mask) << at;
  }
  return out;
}
template <class T>
inline void consume(T x) { __asm__ volatile("" : : "g"(x)); }
inline void clobber() { __asm__ volatile("" ::: "memory"); }

// Selection on raw unsigned fields. No floating comparison can quiet
// a signaling NaN, turn two zeros into a tie, or discard a subnormal.
template <unsigned Fraction, unsigned Count, bool Max, bool Flush, bool Nan, bool Abs, class U>
inline U extremum_lane(U a, U b, U c) {
  constexpr U sign = U(1) << (sizeof(U) * 8 - 1);
  constexpr U mag = sign - 1;
  constexpr U unit = U(1) << Fraction;
  constexpr U inf = sign - unit;
  if constexpr (sizeof(U) == 8) {
    // When both inputs are NaNs the compiled instruction may choose
    // either payload. Only proceed when quieting both gives one answer.
    if ((a & mag) > inf && (b & mag) > inf) {
      constexpr U q = unit / 2;
      if ((a | q) != (b | q))
        stop(Max ? "max.f64: ambiguous NaN payloads" : "min.f64: ambiguous NaN payloads");
      return a | q;
    }
  }
  U selected = mag;  // canonical NaN on FP16, BF16 and FP32
  const U items[] = {a, b, c};
  for (unsigned i = 0; i < Count; ++i) {
    U v = items[i];
    if ((v & mag) > inf) {
      if constexpr (Nan) return mag;
      continue;
    }
    if (Flush && (v & mag) < unit) v &= sign;
    if constexpr (Abs) v &= mag;
    // Negative words precede positive words. Among negatives the
    // larger unsigned word denotes the smaller number. Thus -0 < +0.
    const bool less = ((v ^ selected) & sign) ? (v & sign) != 0
                                             : (v & sign) ? v > selected : v < selected;
    if (selected == mag || (Max ? !less : less)) selected = v;
  }
  if constexpr (Abs && Count == 2) {
    if (selected != mag) selected |= (a ^ b) & sign;
  }
  return selected;
}

template <unsigned Fraction, unsigned Count, bool Max, bool Flush, bool Nan, bool Abs, class T>
inline T extremum(T x, T y, T z = {}) {
  using Word = std::conditional_t<sizeof(T) == 2, uint16_t, std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>>;
  using LaneBits = std::conditional_t<(Fraction == 7 || Fraction == 10), uint16_t, Word>;
  const Word a = bits<Word>(x), b = bits<Word>(y), c = bits<Word>(z);
  Word result = 0;
  for (unsigned n = 0; n < sizeof(Word) * 8; n += sizeof(LaneBits) * 8) {
    const auto v = extremum_lane<Fraction, Count, Max, Flush, Nan, Abs>(
        LaneBits(a >> n), LaneBits(b >> n), LaneBits(c >> n));
    result |= Word(v) << n;
  }
  return bits<T>(result);
}

inline uint32_t half_pair(float hi, float lo) {
  return uint32_t(half_rn(hi)) << 16 | half_rn(lo);
}

template <bool Bfloat, bool Flush, bool Saturate>
inline float short_to_float(uint16_t word) {
  uint32_t raw;
  if constexpr (Bfloat) {
    raw = uint32_t(word) << 16;
    if constexpr (Flush) {
      // The FTZ conversion also canonicalizes NaNs. Plain widening
      // preserves their payloads and sign, including signaling encodings.
      const uint16_t magnitude = word & 0x7fff;
      if (magnitude > 0x7f80) return rounding::nan<rounding::F32>();
      if (magnitude < 0x80) raw &= 0x80000000u;
    }
  } else {
    // All nonzero finite binary16 inputs widen to normal FP32 values.
    raw = bits<uint32_t>(float_of_half(word));
  }
  if constexpr (Saturate) {
    if (raw > 0x7f800000u) return 0.0f;
    if (raw >= 0x3f800000u) return 1.0f;
  }
  return bits<float>(raw);
}

template <int Fraction>
struct ShortLimitFormat {
  using Value = uint16_t;
  using Bits = uint16_t;
  static constexpr int M = Fraction, E = 15 - M;
};

template <int Fraction, rounding::Mode Round, bool Finite, bool Relu>
inline uint16_t narrow_fp32_limits(float x) {
  using Format = ShortLimitFormat<Fraction>;
  constexpr uint16_t infinity = ((1u << Format::E) - 1) << Fraction;
  const auto value = rounding::number<rounding::F32>(x);
  if (value.kind == rounding::Number::nan) return 0x7fffu;
  if (Relu && value.negative) return 0;
  auto result = value.kind == rounding::Number::infinite
      ? rounding::special<Format>(value.negative, true)
      : rounding::rounded<Format, Round>(value.negative, value.m, value.e);
  if (Finite && (result & 0x7fffu) == infinity) --result;
  return result;
}

template <bool Up, bool Sat>
inline uint16_t ue8m0_scale(float hi, float lo) {
  return ue8m0_detail::pack(bits<uint32_t>(hi), bits<uint32_t>(lo), Up, Sat);
}

// Both FP8 decoders canonicalize NaNs to positive FP16 NaNs. ReLU
// therefore clears any remaining sign-bit value, including negative zero.
template <bool E5M2>
constexpr uint32_t fp8_pair_relu(uint16_t input) {
  const uint32_t bits = E5M2 ? cvt_rn_f16x2_e5m2x2(input) : cvt_rn_f16x2_e4m3x2(input);
  const uint32_t high = (bits & 0x80000000u) ? 0u : (bits & 0xffff0000u);
  const uint32_t low = (bits & 0x8000u) ? 0u : (bits & 0xffffu);
  return high | low;
}

template <class Dest, bool Bfloat, rounding::Mode Mode>
inline Dest short_to_int32(uint16_t word) {
  const float value = Bfloat ? bits<float>(uint32_t(word) << 16) : float_of_half(word);
  return rounding::integer<rounding::F32, Dest, Mode>(value);
}

// A wider PTX register supplies binary16 in its low halfword.
template <class Dest, bool Sat>
inline Dest widen_fp16_register(uint16_t source) {
  const uint16_t magnitude = source & 0x7fffu;
  if constexpr (Sat) {
    if ((source & 0x8000u) || magnitude > 0x7c00u) return Dest(0);
    if (magnitude >= 0x3c00u) return Dest(1);
  }
  if constexpr (std::is_same_v<Dest, double>) {
    if (magnitude > 0x7c00u) {
      const auto sign = uint64_t(source >> 15) << 63;
      const auto payload = uint64_t(source & 0x3ffu) << 42;
      return bits<double>(sign | 0x7ff8000000000000ull | payload);
    }
  }
  return static_cast<Dest>(float_of_half(source));
}

inline uint16_t e4m3_pair(float hi, float lo) {
  return cvt_rn_satfinite_e4m3x2_f32(bits<uint32_t>(hi), bits<uint32_t>(lo));
}

template <class Dest, bool Bfloat, rounding::Mode Mode>
inline Dest short_to_int64(uint16_t word) {
  // Widening is exact for all finite inputs, including BF16 subnormals.
  const float value = Bfloat ? bits<float>(uint32_t(word) << 16) : float_of_half(word);
  return rounding::integer<rounding::F32, Dest, Mode>(value);
}

// device_math.h exposes the CUDA name as an object-like macro. Preserve
// the caller's mapping, but keep the integer operation below qualified.
#pragma push_macro("rsqrt")
#undef rsqrt
// These forms use GB10's flush-to-zero operations on raw register bits.
template <unsigned Op>
inline float measured(float x) {
  static_assert(Op < 3);
  const uint32_t v = bits<uint32_t>(x);
  if constexpr (Op == 0) return bits<float>(approx_unit::ex2(v));
  if constexpr (Op == 1) return bits<float>(approx_unit::rcp(v));
  return bits<float>(approx_unit::inverse_root(v));
}

#pragma pop_macro("rsqrt")

// PTX permits a narrow integer source to occupy a wider register.
template <class Dest, class Source, bool Saturate>
inline Dest narrow_int_to_float(uint16_t word) {
  using Unsigned = std::make_unsigned_t<Source>;
  const Source value = bits<Source>(Unsigned(word));
  if constexpr (Saturate) return value <= 0 ? Dest(0) : Dest(1);
  // All signed or unsigned 8- and 16-bit integers are exact in FP32 or FP64.
  return Dest(value);
}

// Precision conversions use the integer rounding primitives. Only the FP32
// end of a conversion may flush subnormals. A flushed value keeps its sign.
inline float flush_float(float x) {
  const uint32_t v = bits<uint32_t>(x);
  return bits<float>((v & 0x7f800000u) ? v : v & 0x80000000u);
}

// Floating conversion clips before extending the byte to its PTX register.
template <class Dest, rounding::Mode Mode>
inline uint16_t half_to_int8(uint16_t word) {
  return uint16_t(rounding::integer<rounding::F32, Dest, Mode>(float_of_half(word)));
}

struct WideFp16Result {
  using Value = uint16_t;
  using Bits = uint16_t;
  static constexpr int M = 10, E = 5;
};

template <rounding::Mode Mode, bool Unit, bool Relu, bool Finite>
inline uint16_t fp16_wide_destination(float x) {
  const auto value = rounding::number<rounding::F32>(x);
  if (value.kind == rounding::Number::nan) return Unit ? 0u : 0x7fffu;
  if ((Unit || Relu) && value.negative) return 0u;
  if (Unit && bits<uint32_t>(x) >= 0x3f800000u) return 0x3c00u;
  const uint16_t result = value.kind == rounding::Number::infinite
      ? rounding::special<WideFp16Result>(value.negative, true)
      : rounding::rounded<WideFp16Result, Mode>(value.negative, value.m, value.e);
  return Finite && (result & 0x7fffu) == 0x7c00u ? result - 1u : result;
}

inline double widen(float x) {
  const auto a = rounding::number<rounding::F32>(x);
  if (a.kind == rounding::Number::nan) {
    // The sign and all 23 payload bits survive, with the quiet bit set.
    const uint32_t v = bits<uint32_t>(x);
    const uint64_t payload = uint64_t(v & 0x7fffffu) << 29;
    return bits<double>((uint64_t(v >> 31) << 63) | 0x7ff8000000000000ull | payload);
  }
  if (a.kind == rounding::Number::infinite) return rounding::special<rounding::F64>(a.negative, true);
  return rounding::rounded<rounding::F64, rounding::rn>(a.negative, a.m, a.e);
}

struct WideIntHalf {
  using Value = uint16_t;
  using Bits = uint16_t;
  static constexpr int M = 10;
  static constexpr int E = 5;
};

// Round before encoding overflow: directed modes can return the largest
// finite FP16 value even when an integer is far beyond the FP16 range.
template <class Source, rounding::Mode Mode, class Reg>
inline uint16_t wide_integer_to_half(Reg word) {
  return rounding::from<WideIntHalf, Source, Mode>(bits<Source>(word));
}

template <class F, rounding::Mode Mode>
inline typename F::Value integral_value(typename F::Value x) {
  const auto a = rounding::number<F>(x);
  if (a.kind == rounding::Number::nan) return rounding::passed<F>(x, x, x);
  if (a.kind == rounding::Number::infinite || a.e >= 0) return x;
  // A finite number with a negative shift has magnitude below 2^52.
  // Restoring an integer this small as a float of the same type is exact.
  const int64_t i = rounding::integer<F, int64_t, Mode>(x);
  if (!i) return rounding::special<F>(a.negative, false);
  return rounding::from<F, int64_t, rounding::rn>(i);
}

// Both 16-bit formats widen exactly to FP32. Integer rounding clips to the
// destination range even without a .sat qualifier, and NaNs become zero.
template <class Dest, bool Bfloat, rounding::Mode Mode>
inline uint16_t short_to_int16(uint16_t word) {
  const float value = Bfloat ? bits<float>(uint32_t(word) << 16) : float_of_half(word);
  return bits<uint16_t>(rounding::integer<rounding::F32, Dest, Mode>(value));
}

template <class T>
using Layout = std::conditional_t<sizeof(T) == 4, rounding::F32, rounding::F64>;

template <bool Bfloat>
struct IntegralShortLayout {
  using Value = uint16_t;
  using Bits = uint16_t;
  static constexpr int M = Bfloat ? 7 : 10;
  static constexpr int E = Bfloat ? 8 : 5;
  static constexpr uint16_t kNan = 0x7fff;
};

template <bool Bfloat, rounding::Mode Mode, bool Saturate>
inline uint16_t round_short_integral(uint16_t word) {
  using Format = IntegralShortLayout<Bfloat>;
  const uint16_t rounded = integral_value<Format, Mode>(word);
  if constexpr (Saturate) {
    constexpr uint16_t infinity = ((1 << Format::E) - 1) << Format::M;
    constexpr uint16_t unity = ((1 << (Format::E - 1)) - 1) << Format::M;
    // Saturation maps negative values, negative zero and NaNs to +0.
    if (rounded > infinity) return 0;
    return rounded < unity ? rounded : unity;
  }
  return rounded;
}

// With FTZ, GB10 rounds to 24 significant bits at the source exponent
// before discarding a result below 2^-126. The FP64 spacing just below
// that point is 2^-179. A 24-bit normal at exponent -127 has spacing
// 2^-150, or 2^29 such steps, half the final FP32 subnormal interval.
template <rounding::Mode Mode>
inline float narrow_ftz(double x) {
  constexpr uint64_t edge = 0x3810000000000000ull;
  const uint64_t raw = bits<uint64_t>(x), mag = raw & 0x7fffffffffffffffull;
  if (mag >= edge) return rounding::narrow<Mode>(x);
  const uint64_t gap = edge - mag;
  const uint32_t sign = uint32_t(raw >> 63) << 31;
  const bool away = Mode == (sign ? rounding::rd : rounding::ru);
  const bool carry = Mode == rounding::rn ? gap <= (1u << 28) : away && gap < (1u << 29);
  return bits<float>(sign | (carry ? 0x00800000u : 0u));
}

struct WideIntBfloat {
  using Value = uint16_t;
  using Bits = uint16_t;
  static constexpr int M = 7;
  static constexpr int E = 8;
};

// Round the original integer directly. An FP32 intermediate can erase the
// distinction between a BF16 midpoint and the integer on either side.
template <class Source, rounding::Mode Mode, class Reg>
inline uint16_t wide_int_to_bfloat(Reg word) {
  return rounding::from<WideIntBfloat, Source, Mode>(bits<Source>(word));
}

// Clip to a byte before extending to the 16-bit inline PTX register.
template <class Dest, rounding::Mode Mode, bool Flush>
inline uint16_t float_to_byte(float value) {
  if constexpr (Flush) value = flush_float(value);
  return uint16_t(rounding::integer<rounding::F32, Dest, Mode>(value));
}

template <class Dest, class Source, rounding::Mode Mode, bool Flush>
inline Dest convert_value(Source x) {
  if constexpr (std::is_integral_v<Dest>) return rounding::integer<Layout<Source>, Dest, Mode>(x);
  else if constexpr (std::is_integral_v<Source>) return rounding::from<Layout<Dest>, Source, Mode>(x);
  else if constexpr (std::is_same_v<Dest, Source>) return integral_value<Layout<Dest>, Mode>(x);
  else if constexpr (sizeof(Dest) == 4 && Flush) return narrow_ftz<Mode>(x);
  else if constexpr (sizeof(Dest) == 4) return rounding::narrow<Mode>(x);
  else return widen(x);
}

// Clip to the instruction's integer width, then extend to the h register.
template <class Dest, rounding::Mode Mode>
inline uint16_t double_to_short_integer(double value) {
  const uint64_t magnitude = bits<uint64_t>(value) & 0x7fffffffffffffffull;
  if (magnitude > 0x7ff0000000000000ull) {
    // FP64 NaNs set the high bit of the instruction's destination width.
    // They extend as a negative number only for signed destinations.
    constexpr unsigned sentinel = 1u << (sizeof(Dest) * 8 - 1);
    return uint16_t(std::is_signed_v<Dest> ? 0u - sentinel : sentinel);
  }
  return uint16_t(rounding::integer<rounding::F64, Dest, Mode>(value));
}

template <class Dest, class Source, rounding::Mode Mode, bool Flush, bool Saturate, class Reg>
inline Dest convert(Reg reg) {
  Source x = bits<Source>(reg);
  if constexpr (Flush && std::is_same_v<Source, float>) {
    // The FP32 FTZ stage also canonicalizes NaNs before widening.
    x = (bits<uint32_t>(x) & 0x7fffffffu) > 0x7f800000u ? rounding::nan<rounding::F32>() : flush_float(x);
  }
  Dest result = convert_value<Dest, Source, Mode, Flush>(x);
  if constexpr (Saturate && std::is_floating_point_v<Dest>) {
    // Compare positive encodings only. Both signs of NaN and -0 map to +0.
    using F = Layout<Dest>;
    using B = typename F::Bits;
    const B v = bits<B>(result);
    const B infinity = B((1 << F::E) - 1) << F::M;
    const B one = B((1 << (F::E - 1)) - 1) << F::M;
    if (v > infinity) return Dest(0);
    if (v >= one) return Dest(1);
  }
  return result;
}

template <bool Bfloat>
struct Int16FloatResult {
  using Value = uint16_t;
  using Bits = uint16_t;
  static constexpr int M = Bfloat ? 7 : 10;
  static constexpr int E = Bfloat ? 8 : 5;
};

// FP16 saturation clips the integer to [0,1]. Converting either endpoint
// is exact in all four rounding modes.
template <class Source, bool Bfloat, rounding::Mode Mode, bool Saturate>
inline uint16_t int16_to_short(uint16_t word) {
  Source value = bits<Source>(word);
  if constexpr (Saturate) value = value <= 0 ? 0 : 1;
  return rounding::from<Int16FloatResult<Bfloat>, Source, Mode>(value);
}

// FP16 from the low byte of a 16-bit register, extended by the source sign. Every such integer is exact in FP16.
template <class Source>
inline uint16_t byte_to_half(uint16_t word) {
  return int16_to_short<int16_t, false, rounding::rn, false>(uint16_t(int16_t(bits<Source>(uint8_t(word)))));
}

struct ScaledFp4Bfloat {
  using Value = uint16_t;
  using Bits = uint16_t;
  static constexpr int M = 7;
  static constexpr int E = 8;
};

template <bool Relu, bool Satfinite>
inline uint16_t scale_fp4_lane(unsigned code, unsigned scale) {
  constexpr uint8_t twice_value[] = {0, 1, 2, 3, 4, 6, 8, 12};
  if (scale == 255) return 0x7fff;
  const bool negative = (code & 8u) != 0;
  if (Relu && negative) return 0;
  const uint16_t word = rounding::rounded<ScaledFp4Bfloat, rounding::rn>(
      negative, twice_value[code & 7u], int(scale) - 128);
  if (Satfinite && (word & 0x7fff) == 0x7f80) return (word & 0x8000) | 0x7f7f;
  return word;
}

template <bool Relu, bool Satfinite>
inline uint32_t scale_fp4_to_bfloat_pair(uint8_t packed, uint16_t scales) {
  const uint32_t lo = scale_fp4_lane<Relu, Satfinite>(packed & 15u, scales & 255u);
  const uint32_t hi = scale_fp4_lane<Relu, Satfinite>(packed >> 4, scales >> 8);
  return lo | (hi << 16);
}

// GB10 approximate operations. The underlying integer unit consumes raw
// register words. Keep public CUDA math macro names out of this scope.
#pragma push_macro("tanh")
#pragma push_macro("fma")
#pragma push_macro("rsqrt")
#undef tanh
#undef fma
#undef rsqrt

namespace approx {

using U = uint32_t;
using L = uint64_t;
using F = rounding::F32;
using D = rounding::F64;
namespace unit = ::emu::approx_unit;

// Units of 2^-40. The coefficient intervals and the square's discarded
// columns are derived in tests/ptx_approx/fit.cpp. A full square is wrong
// on 165,998 of the 16,777,216 mantissa and exponent-parity combinations.
constexpr unit::Segment kRoot[128] = {
    {1099511660543, 65535, -1012}, {1108068302847, 65029, -988}, {1116559376383, 64534, -964}, {1124986355711, 64051, -944},
    {1133350682623, 63578, -922}, {1141653733375, 63116, -904}, {1149896818687, 62664, -886}, {1158081249279, 62221, -868},
    {1166208237567, 61787, -848}, {1174278963199, 61363, -834}, {1182294605823, 60947, -816}, {1190256279551, 60539, -798},
    {1198165065727, 60139, -782}, {1206021947391, 59748, -770}, {1213828005887, 59363, -752}, {1221584158719, 58987, -740},
    {1229291388927, 58617, -726}, {1236950614015, 58254, -714}, {1244562685951, 57898, -702}, {1252128489471, 57548, -688},
    {1259648843775, 57204, -674}, {1267124568063, 56867, -664}, {1274556448767, 56535, -650}, {1281945239551, 56209, -638},
    {1289291694079, 55889, -630}, {1296596533247, 55574, -618}, {1303860445183, 55264, -608}, {1311084085247, 54960, -598},
    {1318268174335, 54660, -588}, {1325413302271, 54366, -580}, {1332520124415, 54076, -570}, {1339589263359, 53790, -560},
    {1346621243391, 53510, -554}, {1353616752639, 53233, -544}, {1360576249855, 52961, -536}, {1367500357631, 52693, -530},
    {1374389567487, 52429, -522}, {1381244436479, 52168, -510}, {1388065423359, 51912, -504}, {1394853052415, 51660, -498},
    {1401607847935, 51410, -488}, {1408330235903, 51165, -484}, {1415020675071, 50923, -476}, {1421679624191, 50685, -472},
    {1428307542015, 50449, -462}, {1434904821759, 50218, -458}, {1441471922175, 49989, -452}, {1448009269247, 49763, -444},
    {1454517190655, 49541, -442}, {1460996145151, 49321, -434}, {1467446493183, 49104, -428}, {1473868595199, 48890, -422},
    {1480262877183, 48678, -414}, {1486629601279, 48471, -414}, {1492969226239, 48264, -404}, {1499282014207, 48061, -400},
    {1505568325631, 47861, -398}, {1511828520959, 47662, -388}, {1518062895103, 47467, -388}, {1524271775743, 47273, -380},
    {1530455457791, 47082, -376}, {1536614236159, 46894, -374}, {1542748471295, 46707, -368}, {1548858392575, 46523, -364},
    {1554944294911, 92680, -1428}, {1567045222399, 91964, -1394}, {1579053383679, 91266, -1368}, {1590970941439, 90582, -1336},
    {1602799894527, 89914, -1310}, {1614542176255, 89260, -1282}, {1626199654399, 88620, -1252}, {1637774163967, 87994, -1226},
    {1649267474431, 87380, -1198}, {1660681224191, 86780, -1176}, {1672017051647, 86192, -1154}, {1683276562431, 85616, -1134},
    {1694461263871, 85050, -1108}, {1705572597759, 84496, -1088}, {1716612005887, 83952, -1062}, {1727580897279, 83420, -1048},
    {1738480582655, 82896, -1024}, {1749312307199, 82384, -1010}, {1760077414399, 81880, -992}, {1770777083903, 81384, -968},
    {1781412495359, 80898, -952}, {1791984730111, 80422, -940}, {1802495033343, 79952, -918}, {1812944355327, 79492, -906},
    {1823333810175, 79038, -886}, {1833664380927, 78594, -878}, {1843937083391, 78156, -862}, {1854152867839, 77726, -850},
    {1864312684543, 77302, -834}, {1874417451007, 76884, -816}, {1884468019199, 76474, -802}, {1894465273855, 76072, -798},
    {1904410034175, 75674, -782}, {1914303152127, 75282, -766}, {1924145381375, 74898, -758}, {1933937541119, 74518, -744},
    {1943680352255, 74146, -740}, {1953374568447, 73778, -728}, {1963020943359, 73414, -712}, {1972620099583, 73058, -706},
    {1982172790783, 72706, -696}, {1991679705087, 72358, -682}, {2001141399551, 72016, -672}, {2010558595071, 71678, -660},
    {2019931881471, 71346, -654}, {2029261881343, 71018, -646}, {2038549151743, 70694, -634}, {2047794315263, 70376, -632},
    {2056997928959, 70060, -618}, {2066160549887, 69750, -612}, {2075282702335, 69444, -606}, {2084364976127, 69140, -594},
    {2093407797247, 68842, -588}, {2102411755519, 68548, -586}, {2111377309695, 68256, -574}, {2120304951295, 67968, -564},
    {2129195139071, 67686, -564}, {2138048397311, 67404, -550}, {2146865119231, 67128, -546}, {2155645796351, 66854, -538},
    {2164390854655, 66584, -532}, {2173100687359, 66318, -528}, {2181775785983, 66054, -522}, {2190416510975, 65794, -518},
};

template <bool Flush>
inline float root(float x) {
  const U v = bits<U>(x), a = v & 0x7fffffffu;
  if (a == 0 || (Flush && a < 0x800000u)) return bits<float>(v & 0x80000000u);
  if (v > 0x7f800000u) return bits<float>(kNan);
  if (v == 0x7f800000u) return x;
  int e = int(v >> 23) - 127;
  U m = v & 0x7fffffu;
  if (e == -127) {
    const int n = __builtin_clz(m) - 8;
    e = -126 - n;
    m = (m << n) & 0x7fffffu;
  }
  const int odd = e & 1;
  const auto& segment = kRoot[odd * 64 + (m >> 17)];
  const U mantissa = U(unit::value(segment, m & 0x1ffffu) >> 17);
  return bits<float>(U((e - odd) / 2 + 126) * 0x800000u + mantissa);
}

template <bool Cosine, bool Turns>
inline float wave(float x) {
  const U v = bits<U>(x);
  return bits<float>(unit::wave(Turns ? v : unit::turns(v), Cosine ? 1 : 0));
}

inline float hyperbolic(float x) { return bits<float>(unit::tanh(bits<U>(x))); }

inline float times(float x, float y) { return rounding::mul<F, rounding::rn>(x, y); }

inline float power(float x) {
  const U v = bits<U>(x);
  if (v <= 0xc2fc0000u || v > 0xff800000u) return bits<float>(unit::ex2(v));
  // For x below -126 the compiler squares a half exponent.
  const float a = bits<float>(unit::ex2(bits<U>(times(x, 0.5f))));
  return times(a, a);
}

template <bool Flush>
inline float logarithm(float x) {
  const U v = bits<U>(x);
  if (Flush || (v & 0x7f800000u)) return bits<float>(unit::lg2(v));
  const float a = bits<float>(unit::lg2(bits<U>(times(x, 0x1p24f))));
  return rounding::add<F, rounding::rn>(a, -24.0f);
}

inline float reciprocal(float x) {
  const U v = bits<U>(x), a = v & 0x7fffffffu;
  if (a >= 0x00800000u && a <= 0x7e800000u) return bits<float>(unit::rcp(v));
  const float scale = a < 0x00800000u ? 0x1p24f : 0.25f;
  return times(scale, bits<float>(unit::rcp(bits<U>(times(x, scale)))));
}

inline float inverse(float x) {
  const U v = bits<U>(x);
  if (v & 0x7f800000u) return bits<float>(unit::rsqrt(v));
  return times(0x1p12f, bits<float>(unit::rsqrt(bits<U>(times(x, 0x1p24f)))));
}

inline float flush(float x) {
  const U v = bits<U>(x);
  return (v & 0x7f800000u) ? x : bits<float>(v & 0x80000000u);
}

template <bool Flush>
inline float product(float x, float y) {
  if constexpr (!Flush) return times(x, y);
  // Round to the normal significand first. Flushing a previously rounded
  // gradual result would retain an extra interval at the smallest normal.
  const float v = times(x, y);
  const U raw = bits<U>(v);
  if ((raw & 0x7fffffffu) != 0x00800000u) return flush(v);
  auto p = rounding::product(rounding::number<F>(x), rounding::number<F>(y));
  const float twice = rounding::rounded<F, rounding::rn>(p.negative, p.m, p.e + 1);
  return (bits<U>(twice) & 0x7fffffffu) >= 0x01000000u ? v : bits<float>(raw & 0x80000000u);
}

template <bool Full, bool Flush>
inline float quotient(float x, float y) {
  const U a = bits<U>(y) & 0x7fffffffu;
  if constexpr (Flush) {
    x = flush(x);
    y = flush(y);
  }
  if (Full && a > 0x7e800000u && a <= 0x7f800000u) {
    x = product<Flush>(x, 0.25f);
    y = product<Flush>(y, 0.25f);
  } else if (!Flush && a < 0x00800000u) {
    x = times(x, 0x1p24f);
    y = times(y, 0x1p24f);
  }
  return product<Flush>(x, bits<float>(unit::rcp(bits<U>(y))));
}

// RCP64H and RSQ64H take only the high word. Rebase the exponent, use the
// existing FP32 polynomial and cut three more bits. There is no rounding.
template <bool InverseRoot>
inline U upper(U hi) {
  const U a = hi & 0x7fffffffu, sign = hi & 0x80000000u;
  if (a > 0x7ff00000u) return 0x7fffffffu;
  if (a < 0x00100000u) return sign | 0x7ff00000u;
  if (InverseRoot && sign) return 0x7fffffffu;
  if (a == 0x7ff00000u) return sign;
  const int e = int(a >> 20) - 1023;
  const int odd = InverseRoot ? (e & 1) : 0;
  const U norm = ((a & 0xfffffu) << 3) | (U(127 + odd) << 23);
  const U val = InverseRoot ? unit::rsqrt(norm) : unit::rcp(norm);
  const int adjust = InverseRoot ? (e - odd) / 2 : e;
  const U result = (val >> 3) + (U(1023 - 127 - adjust) << 20);
  return (result < 0x100000u || result >= 0x80000000u) ? sign : result | sign;
}

template <bool InverseRoot>
inline double coarse(double x) {
  return bits<double>(L(upper<InverseRoot>(U(bits<L>(x) >> 32))) << 32);
}

inline double refined(double x) {
  const L raw = bits<L>(x), a = raw & 0x7fffffffffffffffull;
  if (!a) return bits<double>(raw | 0x7ff0000000000000ull);
  if (a > 0x7ff0000000000000ull) return bits<double>(raw | 0x0008000000000000ull);
  if (a != raw) return bits<double>(uint64_t(0xfff8000000000000ull));
  if (a == 0x7ff0000000000000ull) return 0.0;
  // CUDA 13.5 refines the high-word seed in this exact order. The first
  // multiplication rounds separately, as does r times the residual.
  const bool small = a < 0x0010000000000000ull;
  if (small) x = rounding::mul<D, rounding::rn>(x, 0x1p54);
  const double r = coarse<true>(x);
  const double sq = rounding::mul<D, rounding::rn>(r, r);
  const double err = rounding::fma<D, rounding::rn>(-sq, x, 1.0);
  const double poly = rounding::fma<D, rounding::rn>(err, 0.375, 0.5);
  const double correction = rounding::mul<D, rounding::rn>(r, err);
  const double y = rounding::fma<D, rounding::rn>(poly, correction, r);
  return small ? rounding::mul<D, rounding::rn>(y, 0x1p27) : y;
}

// Both functions truncate the measured FP32 unit, including a subnormal
// FP16 answer. Overflow of the exponential returns positive infinity.
template <bool Bfloat, bool Tanh>
inline uint16_t half(uint16_t h) {
  const U x = Bfloat ? U(h) << 16 : bits<U>(float_of_half(h));
  const U v = Tanh ? unit::tanh(x) : unit::ex2(x);
  if constexpr (Bfloat) return uint16_t(v >> 16);
  const U sign = (v >> 16) & 0x8000u, e = (v >> 23) & 255u;
  if ((v & 0x7fffffffu) > 0x7f800000u) return 0x7fffu;
  if (e < 103) return uint16_t(sign);
  if (e < 113) return uint16_t(sign | (((v & 0x7fffffu) | 0x800000u) >> (126 - e)));
  if (e >= 143) return uint16_t(sign | 0x7c00u);
  return uint16_t(sign | ((e - 112) << 10) | ((v >> 13) & 1023u));
}

template <bool Bfloat, bool Tanh>
inline U pair(U x) {
  return U(half<Bfloat, Tanh>(uint16_t(x))) | (U(half<Bfloat, Tanh>(uint16_t(x >> 16))) << 16);
}

}  // namespace approx

// abs, neg, copysign and testp on FP32 and FP64 registers, as a GB10 gives them (tests/ptx_sign_class).
// FP32 abs and neg give 0x7fffffff for every NaN; FP64 abs and neg quiet a NaN and keep its sign.
// copysign keeps every bit of the magnitude operand, NaN payloads included. testp.normal holds for zero.
namespace sign {
inline bool nan32(uint32_t x) { return (x & 0x7fffffffu) > 0x7f800000u; }
inline bool nan64(uint64_t x) { return (x & ~(uint64_t(1) << 63)) > 0x7ff0000000000000ull; }
template <bool Ftz>
inline uint32_t flush(uint32_t x) { return Ftz && (x & 0x7f800000u) == 0 ? x & 0x80000000u : x; }
template <bool Ftz>
inline float abs32(float x) {
  const uint32_t u = bits<uint32_t>(x);
  return bits<float>(nan32(u) ? 0x7fffffffu : flush<Ftz>(u) & 0x7fffffffu);
}
template <bool Ftz>
inline float neg32(float x) {
  const uint32_t u = bits<uint32_t>(x);
  return bits<float>(nan32(u) ? 0x7fffffffu : flush<Ftz>(u) ^ 0x80000000u);
}
inline double abs64(double x) {
  const uint64_t u = bits<uint64_t>(x);
  return bits<double>(nan64(u) ? u | uint64_t(1) << 51 : u & ~(uint64_t(1) << 63));
}
inline double neg64(double x) {
  const uint64_t u = bits<uint64_t>(x);
  return bits<double>(nan64(u) ? u | uint64_t(1) << 51 : u ^ uint64_t(1) << 63);
}
// copysign d, a, b: the sign of a with the rest of b.
inline float copy32(float a, float b) { return bits<float>((bits<uint32_t>(b) & 0x7fffffffu) | (bits<uint32_t>(a) & 0x80000000u)); }
inline double copy64(double a, double b) {
  const uint64_t s = uint64_t(1) << 63;
  return bits<double>((bits<uint64_t>(b) & ~s) | (bits<uint64_t>(a) & s));
}
enum Class { finite, infinite, number, notanumber, normal, subnormal };
template <Class C, class T>
inline bool test(T x) {
  using W = std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>;
  constexpr int fraction = sizeof(T) == 4 ? 23 : 52;
  constexpr W top = (W(1) << (sizeof(T) * 8 - 1 - fraction)) - 1;
  const W u = bits<W>(x), e = u >> fraction & top, m = u & ((W(1) << fraction) - 1);
  const bool nan = e == top && m, inf = e == top && !m, sub = e == 0 && m;
  switch (C) {
    case finite: return e != top;
    case infinite: return inf;
    case number: return !nan;
    case notanumber: return nan;
    case normal: return e != top && !sub;
    case subnormal: return sub;
  }
  return false;
}
// abs and neg on FP16 and BF16 (tests/ptx_half_sign): a NaN becomes 0x7fff; .ftz first makes a subnormal a zero of its sign.
template <bool Bfloat, bool Neg, bool Ftz>
inline uint16_t half16(uint16_t x) {
  constexpr uint16_t top = Bfloat ? 0x7f80u : 0x7c00u;
  if ((x & 0x7fffu) > top) return 0x7fffu;
  if (Ftz && (x & top) == 0) x &= 0x8000u;
  return Neg ? uint16_t(x ^ 0x8000u) : uint16_t(x & 0x7fffu);
}
template <bool Bfloat, bool Neg, bool Ftz>
inline uint32_t half16x2(uint32_t x) {
  return half16<Bfloat, Neg, Ftz>(uint16_t(x)) | uint32_t(half16<Bfloat, Neg, Ftz>(uint16_t(x >> 16))) << 16;
}
}  // namespace sign

// FP16 and BF16 add, sub, mul and fma from inline PTX, as a GB10 gives them (tests/ptx_half_arith).
// One exact rounding; every NaN result is 0x7fff. .ftz flushes subnormal inputs, rounds the result with the
// full significand at its own exponent and then flushes it if it is below the first normal. .sat clamps to
// [+0, 1] with NaN and every negative word to +0; .relu makes a negative result +0 and keeps NaN as 0x7fff.
namespace half_arith {
enum Op { add, sub, mul, fma };
struct F16 {
  typedef uint16_t Value;
  typedef uint16_t Bits;
  static constexpr int M = 10, E = 5;
  static constexpr Bits kNan = 0x7fffu;
};
struct BF16 {
  typedef uint16_t Value;
  typedef uint16_t Bits;
  static constexpr int M = 7, E = 8;
  static constexpr Bits kNan = 0x7fffu;
};
// FP16's significand with BF16's exponent range: results below the FP16 range keep all their bits for .ftz.
struct F16Wide {
  typedef uint32_t Value;
  typedef uint32_t Bits;
  static constexpr int M = 10, E = 8;
  static constexpr Bits kNan = 0x7ffffu;
};
template <class F, Op O, rounding::Mode Mode>
inline typename F::Value apply(typename F::Value a, typename F::Value b, typename F::Value c) {
  if constexpr (O == add) return rounding::add<F, Mode>(a, b);
  else if constexpr (O == sub) return rounding::sub<F, Mode>(a, b);
  else if constexpr (O == mul) return rounding::mul<F, Mode>(a, b);
  else return rounding::fma<F, Mode>(a, b, c);
}
inline uint32_t widen(uint16_t w) {
  const uint32_t sign = uint32_t(w >> 15) << 18, field = w >> 10 & 31u, frac = w & 1023u;
  if (field == 0) return sign;  // inputs are flushed already
  return sign | (field == 31 ? 255u : field + 112u) << 10 | frac;
}
inline uint16_t narrow(uint32_t w) {
  const uint16_t sign = uint16_t((w >> 18) << 15);
  const uint32_t field = w >> 10 & 255u, frac = w & 1023u;
  if (field == 255) return frac ? uint16_t(0x7fffu) : uint16_t(sign | 0x7c00u);
  if (field < 113) return sign;              // below the first normal: flushed
  if (field > 142) return uint16_t(sign | 0x7c00u);  // .ftz forms round to nearest, so above the range is infinity
  return uint16_t(sign | (field - 112u) << 10 | frac);
}
template <class F, Op O, rounding::Mode Mode, bool Ftz, bool Sat, bool Relu>
inline uint16_t lane(uint16_t a, uint16_t b, uint16_t c) {
  uint16_t r;
  if constexpr (Ftz) {
    static_assert(sizeof(F) && F::M == 10, "only FP16 has .ftz");
    auto flush = [](uint16_t x) { return (x & 0x7c00u) == 0 ? uint16_t(x & 0x8000u) : x; };
    r = narrow(apply<F16Wide, O, Mode>(widen(flush(a)), widen(flush(b)), widen(flush(c))));
  } else {
    r = apply<F, O, Mode>(a, b, c);
  }
  constexpr uint16_t top = F::M == 10 ? 0x7c00u : 0x7f80u;
  if ((r & 0x7fffu) > top) r = 0x7fffu;
  if constexpr (Sat) r = r > 0x7c00u ? uint16_t(0) : r >= 0x3c00u ? uint16_t(0x3c00u) : r;
  if constexpr (Relu) r = r == 0x7fffu ? r : (r & 0x8000u) ? uint16_t(0) : r;
  return r;
}
template <class F, Op O, rounding::Mode Mode, bool Ftz, bool Sat, bool Relu>
inline uint16_t two(uint16_t a, uint16_t b) { return lane<F, O, Mode, Ftz, Sat, Relu>(a, b, 0); }
template <class F, Op O, rounding::Mode Mode, bool Ftz, bool Sat, bool Relu>
inline uint16_t three(uint16_t a, uint16_t b, uint16_t c) { return lane<F, O, Mode, Ftz, Sat, Relu>(a, b, c); }
template <class F, Op O, rounding::Mode Mode, bool Ftz, bool Sat, bool Relu>
inline uint32_t two_x2(uint32_t a, uint32_t b) {
  return lane<F, O, Mode, Ftz, Sat, Relu>(uint16_t(a), uint16_t(b), 0) |
         uint32_t(lane<F, O, Mode, Ftz, Sat, Relu>(uint16_t(a >> 16), uint16_t(b >> 16), 0)) << 16;
}
template <class F, Op O, rounding::Mode Mode, bool Ftz, bool Sat, bool Relu>
inline uint32_t three_x2(uint32_t a, uint32_t b, uint32_t c) {
  return lane<F, O, Mode, Ftz, Sat, Relu>(uint16_t(a), uint16_t(b), uint16_t(c)) |
         uint32_t(lane<F, O, Mode, Ftz, Sat, Relu>(uint16_t(a >> 16), uint16_t(b >> 16), uint16_t(c >> 16))) << 16;
}
}  // namespace half_arith

#pragma pop_macro("rsqrt")
#pragma pop_macro("fma")
#pragma pop_macro("tanh")

// The cache-policy words of createpolicy, as a GB10 computes them (gpuq 2272 and 2276,
// docs/PTX_CREATEPOLICY.md). ptxas 13.5 lowers the instruction to ordinary arithmetic,
// so the word is a pure function of its operands. No model of L2 residency or of load
// latency: a load or store with a policy only checks the word.
namespace createpolicy {

// Bits 59 to 63 of the word, then the primary (bits 57 and 58) and secondary (bit 56) priority.
constexpr uint32_t fractional_mode = 0x100u, range_mode = 0x180u;
constexpr uint32_t evict_unchanged = 0u, evict_first = 1u, evict_last = 2u, evict_normal = 3u;
constexpr uint32_t hint(uint32_t mode, uint32_t primary, uint32_t secondary) {
  return mode | primary << 5 | secondary << 4;
}

// Fraction: the product with the FP32 constant 15.99 rounded to nearest, its integer part
// (NaN and negatives give 0, values past 32 bits saturate), of which the low 4 bits are kept.
// Every one of the 2^32 inputs of each of the 12 forms matched this on a GB10.
inline uint64_t fractional(uint32_t base, uint32_t fraction_bits) {
  const float product = bits<float>(fraction_bits) * 15.99f;
  uint32_t n = 0;
  if (product >= 4294967296.0f) n = 0xffffffffu;
  else if (product >= 1.0f) n = uint32_t(product);
  return uint64_t(base | (n & 15u)) << 52;
}

// Range: the block size is 2^(12 + c), where c counts the steps that the total reaches. At
// run time ptxas takes ceil(lg2) of the total by MUFU.LG2, so each class begins a few bytes
// past its power of two (all 2^32 totals measured). When ptxas knows the total it takes the
// logarithm itself and the classes begin elsewhere (ptxas 13.5, every total near a step).
constexpr uint32_t run_steps[13] = {0x80001u,    0x100002u,   0x200003u,   0x400006u,  0x80000bu,
                                    0x1000016u,  0x200002bu,  0x4000055u,  0x80000a9u, 0x10000151u,
                                    0x200002a1u, 0x40000541u, 0x80000a81u};
constexpr uint32_t fold_steps[13] = {0x80001u,    0x100001u,   0x200002u,   0x400003u,  0x800006u,
                                     0x100000bu,  0x2000016u,  0x400002cu,  0x8000058u, 0x100000b0u,
                                     0x20000160u, 0x400002c0u, 0x80000580u};
inline uint32_t size_class(const uint32_t (&steps)[13], uint32_t total) {
  uint32_t c = 0;
  for (uint32_t step : steps) c += total >= step;
  return c;
}

// The block start keeps 7 bits; the count is min(end - start, 127) in 64 bits, where the end
// adds the primary size and the block size less one in 32 bits first, as the GB10 does.
// A total of 0 gives the same word in every form. In the 2,568 totals where the two classes
// differ, the word follows the compilation, not the operands: the same literal or register
// total gives the run-time class under ptxas -O0 or nvcc -G, the folded one under -O1, and
// under -O3 it can match neither model in a large kernel (GB10, EMU-PTX-CREATEPOLICY-02).
inline uint64_t range(uint32_t base, uint64_t address, uint32_t primary, uint32_t total) {
  if (total == 0) return 0x1800000000000000ull;
  const uint32_t c = size_class(run_steps, total);
  if (c != size_class(fold_steps, total))
    stop("PTX createpolicy.range: on a GB10 the block size of this total depends on how ptxas compiled it");
  const uint32_t shift = 12u + c;
  const uint64_t start = address >> shift;
  const uint64_t end = (address + uint32_t(primary + (1u << shift) - 1u)) >> shift;
  const uint64_t count = end - start < 127u ? end - start : 127u;
  return uint64_t(base | c) << 52 | (start & 0x7fu) << 44 | count << 37;
}

}  // namespace createpolicy

// A load, store or copy takes only a word that createpolicy makes. A GB10 stops some others
// with an illegal instruction (715) and ignores the rest; the emulator stops all others.
inline void policy(uint64_t value) {
  const uint32_t top = uint32_t(value >> 52);
  const bool fractional = (top >> 7) == 2u && (value << 12) == 0;
  const bool range = (top >> 7) == 3u && (top & 15u) <= 13u && (value & ((uint64_t(1) << 37) - 1)) == 0;
  if (!fractional && !range && value != 0x1800000000000000ull)
    stop("PTX L2::cache_hint: unsupported cache policy");
}

// Device math exposes these CUDA names as macros. The generated PTX
// expressions use the rounding functions and the internal enum instead.
#pragma push_macro("fma")
#pragma push_macro("sqrt")
#undef fma
#undef sqrt
// Only explicit rounding modes are allowed. Keep add and mul separate.
enum class Arithmetic { add, sub, mul, fma, mad, div, rcp, sqrt };

inline void check_nan_order(const char* conflict, double x, double y, double z) {
  // CUDA 13.5 can permute the multiplicands and the addends in machine
  // code. Do not assign a payload based only on PTX source order.
  uint64_t payload = 0;
  const double values[] = {x, y, z};
  for (double v : values) {
    const uint64_t raw = bits<uint64_t>(v);
    if ((raw & 0x7fffffffffffffffull) <= 0x7ff0000000000000ull) continue;
    const uint64_t q = raw | (uint64_t(1) << 51);
    if (payload && payload != q) stop(conflict);
    payload = q;
  }
}

inline float arithmetic_flush(float x) {
  const uint32_t v = bits<uint32_t>(x);
  return bits<float>((v & 0x7f800000u) ? v : v & 0x80000000u);
}

// At the smallest normal, gradual rounding followed by FTZ can keep
// one extra value. Re-evaluate the exact operation scaled by two. This
// makes the spacing just below the threshold 2^-150 in the original
// units. Never multiply a rounded answer by two.
template <Arithmetic Op, rounding::Mode Mode>
inline float arithmetic_ftz(float x, float y, float z, float value) {
  const uint32_t raw = bits<uint32_t>(value);
  if ((raw & 0x7fffffffu) != 0x00800000u) return arithmetic_flush(value);
  using F = rounding::F32;
  float twice;
  if constexpr (Op == Arithmetic::mul || Op == Arithmetic::fma || Op == Arithmetic::mad) {
    auto product = rounding::product(rounding::number<F>(x), rounding::number<F>(y));
    auto addend = rounding::number<F>(z);
    ++product.e;
    ++addend.e;
    twice = rounding::sum<F, Mode>(product, addend);
  } else if constexpr (Op == Arithmetic::div) {
    // At this boundary x is finite, normal and at most 4 in magnitude.
    twice = rounding::div<F, Mode>(bits<float>(bits<uint32_t>(x) + 0x00800000u), y);
  } else if constexpr (Op == Arithmetic::rcp) {
    twice = rounding::div<F, Mode>(2.0f, x);
  } else {
    // Finite FP32 addends are exact multiples of 2^-149. A nonzero
    // square root here cannot be near underflow.
    return value;
  }
  return (bits<uint32_t>(twice) & 0x7fffffffu) >= 0x01000000u ? value : bits<float>(raw & 0x80000000u);
}

template <Arithmetic Op, rounding::Mode Mode, bool Flush, bool Saturate, class T>
inline T arithmetic(const char* conflict, T x, T y = 0, T z = 0) {
  if constexpr (std::is_same_v<T, uint64_t>) {
    const auto lane = [=](unsigned shift) {
      const auto a = bits<float>(uint32_t(x >> shift));
      const auto b = bits<float>(uint32_t(y >> shift));
      const auto c = bits<float>(uint32_t(z >> shift));
      return uint64_t(bits<uint32_t>(arithmetic<Op, Mode, Flush, false>(conflict, a, b, c)));
    };
    return lane(0) | (lane(32) << 32);
  } else {
    using F = std::conditional_t<sizeof(T) == 4, rounding::F32, rounding::F64>;
    if constexpr (std::is_same_v<T, double> &&
                  (Op == Arithmetic::add || Op == Arithmetic::sub || Op == Arithmetic::mul ||
                   Op == Arithmetic::fma || Op == Arithmetic::mad))
      check_nan_order(conflict, x, y, z);
    if constexpr (Flush) {
      x = arithmetic_flush(x);
      y = arithmetic_flush(y);
      z = arithmetic_flush(z);
    }
    T v;
    if constexpr (Op == Arithmetic::add) v = rounding::add<F, Mode>(x, y);
    if constexpr (Op == Arithmetic::sub) v = rounding::sub<F, Mode>(x, y);
    if constexpr (Op == Arithmetic::mul) v = rounding::mul<F, Mode>(x, y);
    if constexpr (Op == Arithmetic::fma || Op == Arithmetic::mad) v = rounding::fma<F, Mode>(x, y, z);
    if constexpr (Op == Arithmetic::div) v = rounding::div<F, Mode>(x, y);
    if constexpr (Op == Arithmetic::rcp) v = rounding::div<F, Mode>(T(1), x);
    if constexpr (Op == Arithmetic::sqrt) v = rounding::sqrt<F, Mode>(x);
    if constexpr (Flush) v = arithmetic_ftz<Op, Mode>(x, y, z, v);
    if constexpr (Saturate) {
      const uint32_t raw = bits<uint32_t>(v);
      if (raw > 0x7f800000u) return 0;
      if (raw >= 0x3f800000u) return 1;
    }
    return v;
  }
}

#pragma pop_macro("sqrt")
#pragma pop_macro("fma")

// Bind explicit CUDA object layout from the launch harness. A virtual host
// pointer by itself does not say whether it denotes an entry parameter, a
// constant or a local allocation. Unknown objects must never default to global.
enum class Space { global, local, constant, parameter, cta, cluster };

class Region {
  static inline thread_local Region* list = nullptr;
  Region* next;
  const Fiber* lane = B.cur;
  const Space space;
  const uint64_t start, size, base;

  static bool overlap(uint64_t a, uint64_t n, uint64_t b, uint64_t m) {
    return a <= b ? b - a < n : a - b < m;
  }

 public:
  // Lifetime must enclose the PTX access. Regions from other suspended lanes
  // are intentionally invisible, even when those lanes use the same address.
  Region(Space s, const void* p, uint64_t n, uint64_t offset = 0)
      : next(list), space(s), start(uintptr_t(p)), size(n), base(s == Space::global ? start : offset) {
    if (!lane || lane->state != RUN || !p || !n || n - 1 > UINT64_MAX - start ||
        n - 1 > UINT64_MAX - base || (s == Space::global && offset) ||
        (s != Space::global && s != Space::constant && s != Space::local && s != Space::parameter))
      stop("inline PTX: invalid address binding");
    if (B.sm && B.sm_cap && overlap(start, size, uintptr_t(B.sm), B.sm_cap))
      stop("inline PTX: binding overlaps shared memory");
    for (auto* r = list; r; r = r->next) {
      if (r->lane != lane) continue;
      if (overlap(r->start, r->size, start, size) ||
          (r->space == space && overlap(r->base, r->size, base, size)))
        stop("inline PTX: ambiguous address bindings");
    }
    list = this;
  }
  Region(const Region&) = delete;
  Region& operator=(const Region&) = delete;
  ~Region() {
    Region** at = &list;
    while (*at && *at != this) at = &(*at)->next;
    if (!*at || lane != B.cur) stop("inline PTX: binding left its lane");
    *at = next;
  }

  // Ordinary globals can still be passed without bindings. Once bound,
  // both space and extent are known. An entry parameter is readable as a
  // global but is never a writable allocation.
  static bool can_access(uint64_t a, unsigned bytes, bool write) {
    if (!bytes) return true;
    if (!a || bytes - 1 > UINT64_MAX - a) return false;
    for (auto* r = list; r; r = r->next) {
      if (r->lane != B.cur || !overlap(r->start, r->size, a, bytes)) continue;
      return (r->space == Space::global || (r->space == Space::parameter && !write)) &&
             r->size >= bytes && a - r->start <= r->size - bytes;
    }
    return true;
  }
  // Generic ld/st may address global, local, shared (within B.sm_size), and
  // read-only constant/parameter regions; writing to constant or parameter
  // memory, crossing a bound Region, or touching shared guard memory fails closed.
  static bool can_generic_access(uint64_t a, unsigned bytes, bool write) {
    if (!bytes) return true;
    if (!a || bytes - 1 > UINT64_MAX - a) return false;
    for (auto* r = list; r; r = r->next) {
      if (r->lane != B.cur || !overlap(r->start, r->size, a, bytes)) continue;
      const bool ok_space =
          r->space == Space::global || r->space == Space::local ||
          ((r->space == Space::constant || r->space == Space::parameter) && !write);
      return ok_space && r->size >= bytes && a - r->start <= r->size - bytes;
    }
    if (B.sm && B.sm_cap && overlap(uintptr_t(B.sm), B.sm_cap, a, bytes)) {
      const uint64_t sm_start = uintptr_t(B.sm);
      return B.sm_size >= bytes && a >= sm_start && a - sm_start <= B.sm_size - bytes;
    }
    return true;
  }
  // Generic/global atom and red may only target global memory (or CTA shared
  // memory when allow_shared is true). Local, constant, parameter, shared-guard,
  // and out-of-bounds Region accesses fail closed.
  static bool can_atomic_access(uint64_t a, unsigned bytes, bool allow_shared) {
    if (!bytes) return true;
    if (!a || bytes - 1 > UINT64_MAX - a) return false;
    for (auto* r = list; r; r = r->next) {
      if (r->lane != B.cur || !overlap(r->start, r->size, a, bytes)) continue;
      return r->space == Space::global && r->size >= bytes && a - r->start <= r->size - bytes;
    }
    if (B.sm && B.sm_cap && overlap(uintptr_t(B.sm), B.sm_cap, a, bytes)) {
      if (!allow_shared) return false;
      const uint64_t sm_start = uintptr_t(B.sm);
      return B.sm_size >= bytes && a >= sm_start && a - sm_start <= B.sm_size - bytes;
    }
    return true;
  }
  static const Region* find(uint64_t addr) {
    for (auto* r = list; r; r = r->next)
      if (r->lane == B.cur && addr - r->start < r->size) return r;
    return nullptr;
  }
  bool has(Space s) const { return s == space || (s == Space::global && space == Space::parameter); }

  bool contains(uint64_t addr, unsigned bytes) const {
    return bytes <= size && addr - start <= size - bytes;
  }

  uint64_t relative(Space s, uint64_t addr, const char* invalid) const {
    if (!has(s)) stop(invalid);
    return s == Space::global ? addr : base + (addr - start);
  }
  static uint64_t generic(Space s, uint64_t addr, const char* invalid, unsigned bytes = 1) {
    for (auto* r = list; r; r = r->next) {
      if (r->lane != B.cur || !r->has(s)) continue;
      const uint64_t delta = addr - (s == Space::global ? r->start : r->base);
      if (delta < r->size && bytes <= r->size - delta) return r->start + delta;
    }
    stop(invalid);
  }
};

enum class Query { test, to_specific, to_generic, map, rank };

// The launch region describes a contiguous device layout, including any
// static prefix. A GB10 reserves the first KiB of each block.
template <Query Q, Space S, bool Generic = false>
static inline uint64_t address(const char* invalid, uint64_t value, uint32_t target = 0) {
  if (!B.cur || B.cur->state != RUN) stop(invalid);
  constexpr bool shared_space = S == Space::cluster || S == Space::cta;
  if constexpr (!shared_space && Q == Query::to_generic)
    return Region::generic(S, value, invalid);
  if constexpr (Q == Query::test || Q == Query::to_specific) {
    if (const auto* region = Region::find(value)) {
      if constexpr (Q == Query::test) return region->has(S);
      return region->relative(S, value, invalid);
    }
  }
  if constexpr (Q == Query::test && (S == Space::local || shared_space)) {
    // CUDA local objects live on the executing lane's stack. These
    // predicates can classify them without a synthetic state-space binding.
    const auto* p = reinterpret_cast<const void*>(value);
    if (in_local(p)) return S == Space::local;
    if (cluster_shared(p, true)) return shared_space;
  }
#ifdef CUDA_EMU_CLUSTER_H
  constexpr uint64_t stride = uint64_t(1) << 24;
  const uint64_t base = shared_start();
  const auto& here = cluster_place();
  const auto pointer = [&](uint32_t rank, uint64_t offset) {
    if (!B.sm || rank >= here.size || offset >= B.sm_size) stop(invalid);
    return uintptr_t(cluster_map(B.sm + offset, rank));
  };
  uint64_t offset;
  uint32_t rank;
  if constexpr (Q == Query::test || Q == Query::to_specific || Generic) {
    const void* p = reinterpret_cast<const void*>(value);
    if (!cluster_shared(p, false)) stop(invalid);
    rank = cluster_rank_of(p);
    offset = uintptr_t(cluster_map(p, here.rank)) - uintptr_t(B.sm);
    if (!B.sm || offset >= B.sm_size || offset >= stride - base) stop(invalid);
    const bool match = S == Space::cluster || (S == Space::cta && rank == here.rank);
    if constexpr (Q == Query::test) return match;
    if (!match) stop(invalid);
  } else {
    // A 32-bit shared address in either form that ld.shared::cluster takes: the GB10 window of a rank, or the lower
    // half of the host address, which __cvta_generic_to_shared gives (CCCL's cuda::ptx passes that word).
    if (value > UINT32_MAX) stop(invalid);
    const uint8_t* const p = ::emu::bulk::window(uint32_t(value), 1, false, invalid);
    rank = cluster_rank_of(p);
    offset = uintptr_t(cluster_map(p, here.rank)) - uintptr_t(B.sm);
    if (rank >= here.size || (S == Space::cta && rank != here.rank) || offset >= B.sm_size || offset >= stride - base)
      stop(invalid);
  }
  if constexpr (Q == Query::rank) return rank;
  if constexpr (Q == Query::map) {
    if (target >= here.size) stop(invalid);
    rank = target;
  }
  if constexpr (Q == Query::to_generic || Generic) return pointer(rank, offset);
  return rank * stride + base + offset;
#else
  (void)target;
  stop(invalid);
#endif
}

inline void prefetch(uint64_t addr) {
  running_lane();
  if (!Region::can_access(addr, 1, false)) stop("prefetch.global: address binding");
  __builtin_prefetch(reinterpret_cast<const void*>(addr));
}

// run_grid is synchronous. The prerequisite is complete at grid entry, and
// the next grid cannot execute yet, even if marked eligible before grid exit.
inline void grid_dependency() {
  running_lane();
  clobber();
}

template <class T, unsigned N>
struct Vector { T v[N]; };

// All cache operators below apply to ordinary, valid, aligned global
// objects. They do not model cache residency. Reject known address-space
// mistakes and check complete ranges without forming out-of-bounds pointers.
inline bool touches(uint64_t addr, unsigned bytes, const void* p, size_t count) {
  const uint64_t base = reinterpret_cast<uintptr_t>(p);
  return base && count && (addr < base ? base - addr < bytes : addr - base < count);
}

template <bool Write>
inline void global_address(uint64_t addr, unsigned bytes) {
  running_lane();
  if (!addr || addr % bytes != 0 || bytes - 1 > UINT64_MAX - addr)
    stop(Write ? "st.global: null or misaligned address" : "ld.global: null or misaligned address");
  if (!Region::can_access(addr, bytes, Write))
    stop(Write ? "st.global: address binding" : "ld.global: address binding");
  if (touches(addr, bytes, B.sm, B.sm_cap))
    stop(Write ? "st.global: shared address" : "ld.global: shared address");
  if constexpr (Write) {
    if (touches(addr, bytes, B.weights, B.weight_bytes)) stop("st.global: store into read-only weights");
  }
}

template <class T, unsigned N, bool Weights>
inline Vector<T, N> load(uint64_t addr) {
  constexpr unsigned bytes = sizeof(T) * N;
  global_address<false>(addr, bytes);
  const void* p = reinterpret_cast<const void*>(addr);
#ifndef CUDA_EMU_CCCL  // CUB loads all its input this way
  if constexpr (Weights) check_weight(p, bytes);
#endif
  Vector<T, N> result;
  memcpy(result.v, p, bytes);
  return result;
}

// Width is the instruction width of a single element in bytes. Widen
// individual values after loading, never the address range itself.
template <unsigned Width>
using Narrow = std::conditional_t<Width == 1, uint8_t, std::conditional_t<Width == 2, uint16_t, uint32_t>>;

template <class Reg, unsigned Width, unsigned N, bool Signed>
inline Vector<Reg, N> read_memory_elements(const void* ptr) {
  Vector<Reg, N> result;
  if constexpr (Width == sizeof(Reg)) {
    memcpy(result.v, ptr, Width * N);
  } else {
    static_assert(std::is_unsigned_v<Reg> && Width < sizeof(Reg));
    Narrow<Width> src[N];
    memcpy(src, ptr, Width * N);
    for (unsigned i = 0; i < N; ++i) {
      const uint64_t v = src[i];
      constexpr uint64_t sign = uint64_t(1) << (8 * Width - 1);
      result.v[i] = Reg(Signed ? (v ^ sign) - sign : v);
    }
  }
  return result;
}

template <class Reg, unsigned Width, unsigned N, bool Weights, bool Signed>
inline Vector<Reg, N> cache_load(uint64_t addr) {
  constexpr unsigned bytes = Width * N;
  global_address<false>(addr, bytes);
  const void* ptr = reinterpret_cast<const void*>(addr);
#ifndef CUDA_EMU_CCCL  // as load(): CUB loads all its input this way, also with the typed and narrow forms
  if constexpr (Weights) check_weight(ptr, bytes);
#endif
  return read_memory_elements<Reg, Width, N, Signed>(ptr);
}

template <class Reg, unsigned Width, unsigned N, bool Signed>
inline Vector<Reg, N> entry_param_load(uint64_t offset) {
  running_lane();
  constexpr unsigned bytes = Width * N;
  if (offset % bytes != 0) stop("ld.param: misaligned address");
  const auto addr = Region::generic(Space::parameter, offset,
                                    "ld.param: address outside an entry parameter binding", bytes);
  return read_memory_elements<Reg, Width, N, Signed>(reinterpret_cast<const void*>(addr));
}

using ::emu::polled;  // in the emulator, one for all its users
template <class Reg, unsigned Width, unsigned N, bool Weights, bool Signed>
inline Vector<Reg, N> ordered_load(uint64_t addr) {
  const auto v = cache_load<Reg, Width, N, Weights, Signed>(addr);
  uint64_t sum = 0;
  for (unsigned i = 0; i < N; ++i) sum = sum * 31 + bits<std::conditional_t<sizeof(Reg) == 8, uint64_t, std::conditional_t<sizeof(Reg) == 4, uint32_t, std::conditional_t<sizeof(Reg) == 2, uint16_t, uint8_t>>>>(v.v[i]);
  polled(addr, sum);
  return v;
}

template <unsigned Width, class Reg, unsigned N>
inline void cache_store(uint64_t addr, const Reg (&v)[N]) {
  global_address<true>(addr, Width * N);
  void* dst = reinterpret_cast<void*>(addr);
  if constexpr (Width == sizeof(Reg)) {
    memcpy(dst, v, sizeof(v));
  } else {
    static_assert(std::is_unsigned_v<Reg> && Width < sizeof(Reg));
    Narrow<Width> low[N];
    for (unsigned i = 0; i < N; ++i) low[i] = Narrow<Width>(v[i]);
    memcpy(dst, low, sizeof(low));
  }
}

namespace displaced_local {
inline uint8_t* resolve(uint64_t addr, unsigned bytes) {
  auto* p = static_cast<uint8_t*>(from_local(addr));
  const auto raw = uintptr_t(p);
  if (raw % bytes) stop("PTX displaced local access is misaligned");
  if (bytes - 1 > UINTPTR_MAX - raw || !in_local(p) ||
      !in_local(reinterpret_cast<const void*>(raw + bytes - 1)))
    stop("PTX displaced local access extends outside the running lane");
  return p;
}

template <bool Volatile, class Dst, class Src>
inline void transfer(Dst* dst, Src* src, unsigned bytes) {
  if constexpr (Volatile) {
    for (unsigned i = 0; i < bytes; ++i) dst[i] = src[i];
  } else {
    memcpy(const_cast<uint8_t*>(dst), const_cast<const uint8_t*>(src), bytes);
  }
}

template <class Reg, unsigned Width, unsigned N, bool Signed, bool Volatile>
inline Vector<Reg, N> load(uint64_t addr) {
  const volatile uint8_t* p = resolve(addr, Width * N);
  Vector<Reg, N> out{};
  using Elem = shared_ldst::Elem<Width>;
  if constexpr (sizeof(Reg) == Width) {
    transfer<Volatile>(reinterpret_cast<uint8_t*>(out.v), p, Width * N);
  } else {
    static_assert(std::is_unsigned_v<Reg> && Width < sizeof(Reg));
    Elem bytes[N];
    transfer<Volatile>(reinterpret_cast<uint8_t*>(bytes), p, Width * N);
    constexpr uint64_t sign = uint64_t(1) << (Width * 8 - 1);
    for (unsigned i = 0; i < N; ++i) {
      const uint64_t v = bytes[i];
      out.v[i] = Reg(Signed ? (v ^ sign) - sign : v);
    }
  }
  return out;
}

template <unsigned Width, bool Volatile, class Reg, unsigned N>
inline void store(uint64_t addr, const Reg (&v)[N]) {
  volatile uint8_t* p = resolve(addr, Width * N);
  if constexpr (sizeof(Reg) == Width) {
    transfer<Volatile>(p, reinterpret_cast<const uint8_t*>(v), Width * N);
  } else {
    static_assert(std::is_unsigned_v<Reg> && Width < sizeof(Reg));
    shared_ldst::Elem<Width> bytes[N];
    for (unsigned i = 0; i < N; ++i) bytes[i] = v[i];
    transfer<Volatile>(p, reinterpret_cast<const uint8_t*>(bytes), Width * N);
  }
}
}  // namespace displaced_local

template <class Reg, unsigned Width, unsigned N, bool Signed>
inline Vector<Reg, N> load_displaced_constant(uint64_t addr) {
  constexpr unsigned bytes = Width * N;
  if (addr % bytes) stop("PTX displaced constant load is misaligned");
  const auto host = Region::generic(Space::constant, addr,
      "PTX displaced constant load outside a constant binding", bytes);
  const auto* p = reinterpret_cast<const uint8_t*>(host);
  Vector<Reg, N> out{};
  if constexpr (sizeof(Reg) == Width) {
    memcpy(out.v, p, bytes);
  } else {
    static_assert(std::is_unsigned_v<Reg> && Width < sizeof(Reg));
    shared_ldst::Elem<Width> raw[N];
    memcpy(raw, p, bytes);
    constexpr uint64_t sign = uint64_t(1) << (Width * 8 - 1);
    for (unsigned i = 0; i < N; ++i) {
      const uint64_t v = raw[i];
      out.v[i] = Reg(Signed ? (v ^ sign) - sign : v);
    }
  }
  return out;
}

// Production callers may still pass the low word of the C++ shared
// conversion. Inline cvta uses the GB10 dynamic window. Reject an
// address that resolves differently under the two representations.
static inline uint8_t* shared(uint32_t addr, uint32_t size,
                              const char* invalid = "cp.async/ldmatrix: address outside the launch's shared memory") {
  const auto variable = [&] {
    uint8_t* const p = variable_at(addr, size);
    if (!p) stop(invalid);
    return p;
  };
  if (!B.sm || size > B.sm_size) return variable();
  const uint32_t first = uint32_t(__cvta_generic_to_shared(B.sm));
  const uint32_t offset = addr - first;
  const size_t last = B.sm_size - size;
#ifdef CUDA_EMU_CLUSTER_H
  const uint32_t device = addr - (cluster_place().rank * (1u << 24) + shared_start());
  if (device <= last) {
    if (offset <= last && offset != device) stop(invalid);
    return B.sm + device;
  }
#endif
  if (offset > last) return variable();
  return B.sm + offset;
}

// Add, min and max on a single integer or on independent packed lanes.
// Compare signed words in unsigned order after reversing the sign bit.
// All additions wrap at the width of one lane, including 64-bit inputs.
enum class LaneOp { add, min, max };

template <int Width, LaneOp Op, bool Signed, bool Relu, class T>
inline T integer_lanes(T a, T b) {
  static_assert(std::is_unsigned_v<T> && sizeof(T) <= sizeof(uint64_t));
  static_assert(Width >= 8 && Width <= 64 && sizeof(T) * 8 % Width == 0);
  constexpr uint64_t mask = UINT64_MAX >> (64 - Width);
  constexpr uint64_t flip = Signed ? uint64_t(1) << (Width - 1) : 0;
  uint64_t result = 0;
  for (unsigned i = 0; i < sizeof(T) * 8; i += Width) {
    const uint64_t x = (uint64_t(a) >> i) & mask, y = (uint64_t(b) >> i) & mask;
    uint64_t z;
    if constexpr (Op == LaneOp::add)
      z = (x + y) & mask;
    else if constexpr (Op == LaneOp::max)
      z = (x ^ flip) < (y ^ flip) ? y : x;
    else
      z = (x ^ flip) < (y ^ flip) ? x : y;
    if (Relu && (z & flip)) z = 0;
    result |= z << i;
  }
  return T(result);
}

enum class AtomicSpace { generic, global, shared };

template <AtomicSpace Space, unsigned Scope, bool Compare>
inline Register128 update128(const char* opcode, uint64_t addr, Register128 value, Register128 next = 0) {
  static_assert(Scope <= 2);
  auto reject = [opcode](const char* reason) {
    char text[144];
    snprintf(text, sizeof(text), "%s: %s", opcode, reason);
    stop(text);
  };
#if defined(CUDA_EMU_ATOMICS) && !defined(CUDA_EMU_SHARED_RACES)
  if (!B.cur || B.cur->state != RUN) reject("outside a running lane");
  if constexpr (Space == AtomicSpace::shared) {
    addr = uintptr_t(shared(uint32_t(addr), sizeof(Register128), opcode));
  }
  if (!Region::can_access(addr, sizeof(Register128), true)) reject("address binding");
  if constexpr (Space == AtomicSpace::global) {
    if (touches(addr, sizeof(Register128), B.sm, B.sm_cap)) reject("shared address");
  }
  constexpr auto scope = Scope == 0 ? atomics::BLOCK : Scope == 1 ? atomics::DEVICE : atomics::SYSTEM;
  auto* p = reinterpret_cast<Register128*>(addr);
  if constexpr (Compare) return atomics::cas<scope>(opcode, p, value, next);
  return atomics::exch<scope>(opcode, p, value);
#else
  (void)addr;
  (void)value;
  (void)next;
#ifdef CUDA_EMU_SHARED_RACES
  reject("128-bit atomics unavailable with race instrumentation");
#else
  reject("requires CUDA_EMU_ATOMICS");
#endif
  __builtin_unreachable();
#endif
}

// Scalar and packed atom.add operations are linearized per component. The
// scheduler may coalesce them, but no wider compare/exchange is promised.
enum class AddKind { f16, bf16, f32 };

template <AddKind Kind>
struct ShortRegister {
  using Bits = uint16_t;
  using Value = uint16_t;
  static constexpr int M = Kind == AddKind::f16 ? 10 : 7, E = 15 - M;
  static constexpr Bits kNan = 0x7fff;
};

template <AddKind Kind>
inline auto atomic_sum(uint32_t a, uint32_t b, bool flush) {
  if constexpr (Kind == AddKind::f32) {
    auto ftz = [flush](uint32_t x) {
      return flush && !(x & 0x7f800000u) ? x & 0x80000000u : x;
    };
    float x = bits<float>(ftz(a)), y = bits<float>(ftz(b));
    return ftz(bits<uint32_t>(rounding::add<rounding::F32, rounding::rn>(x, y)));
  } else {
    return rounding::add<ShortRegister<Kind>, rounding::rn>(uint16_t(a), uint16_t(b));
  }
}

template <AtomicSpace Space, unsigned Scope, AddKind Kind, bool NoFtz, unsigned N, class Reg>
static inline Vector<Reg, N> add_components(const char* opcode, uint64_t addr, Vector<Reg, N> input) {
  using T = std::conditional_t<Kind == AddKind::f32, uint32_t, uint16_t>;
  constexpr unsigned bytes = sizeof(Reg) * N;
  static_assert(Kind == AddKind::f32 || NoFtz);
  static_assert(Scope <= 2 && sizeof(Reg) >= sizeof(T) && bytes <= 16);
  auto reject = [opcode](const char* reason) {
    char text[144];
    snprintf(text, sizeof(text), "%s: %s", opcode, reason);
    stop(text);
  };
#if defined(CUDA_EMU_ATOMICS) && !defined(CUDA_EMU_SHARED_RACES)
  if (!B.cur || B.cur->state != RUN) reject("outside a running lane");
  if constexpr (Space == AtomicSpace::shared) {
    addr = uintptr_t(shared(uint32_t(addr), bytes, opcode));
  }
  if (!addr || addr % bytes || bytes - 1 > UINT64_MAX - addr) reject("unaligned or invalid address");
  if (!Region::can_access(addr, bytes, true)) reject("address binding");
  if (touches(addr, bytes, B.weights, B.weight_bytes)) reject("read-only weights");
  const bool in_block = touches(addr, bytes, B.sm, B.sm_cap);
  if (in_local(reinterpret_cast<const void*>(addr))) reject("local memory");
#ifdef CUDA_EMU_CLUSTER_H
  if (!in_block && cluster_shared(reinterpret_cast<const void*>(addr), false))
    reject("outside this block's registered shared window");
#endif
  if (in_block) {
    if (Space == AtomicSpace::global || N > 1) reject("needs global memory");
    if (B.sm_size < bytes || addr - uintptr_t(B.sm) > B.sm_size - bytes)
      reject("outside the launch shared region");
  }
  // Resolve the complete range before the first update. In particular a
  // vector cannot have a writable first element and a read-only last one.
  constexpr auto scope = Scope == 0 ? atomics::BLOCK : Scope == 1 ? atomics::DEVICE : atomics::SYSTEM;
  Vector<Reg, N> result;
  for (unsigned i = 0; i < bytes; i += sizeof(T)) {
    T arg;
    memcpy(&arg, reinterpret_cast<const uint8_t*>(input.v) + i, sizeof(T));
    auto next = [=](T old) { return atomic_sum<Kind>(old, arg, !in_block && !NoFtz); };
    const T old = atomics::update<scope>(opcode, reinterpret_cast<T*>(addr + i), next);
    memcpy(reinterpret_cast<uint8_t*>(result.v) + i, &old, sizeof(T));
  }
  return result;
#else
  (void)addr;
  (void)input;
#ifdef CUDA_EMU_SHARED_RACES
  reject("floating atomics unavailable with race instrumentation");
#else
  reject("requires CUDA_EMU_ATOMICS");
#endif
  __builtin_unreachable();
#endif
}

template <unsigned N>
inline Vector<uint32_t, N> matrix_load(uint32_t addr) {
  static_assert(N == 2 || N == 4);
  running_lane();
  Vector<uint32_t, N> result;
  if constexpr (N == 2) {
    // The upper half warp participates but supplies no row address.
    ldmatrix_x2(result.v, lane_number() < 16 ? shared(addr, 16) : B.sm);
  } else {
    ldmatrix_x4(result.v, shared(addr, 16));
  }
  return result;
}

// A direct (uint32_t)__cvta_generic_to_shared(ptr) in C++ carries
// its full host address. Decoding the low word alone would lose the
// distinction from a device address, including after a 4 GiB wrap.
struct SharedInput {
  uint32_t word;
  uint64_t host;
};

inline uint8_t* copy_dst(uint32_t addr, uint32_t n) { return shared(addr, n); }
inline uint64_t direct_offset(SharedInput addr, uint64_t base, uint64_t size, uint32_t n,
                              const char* invalid = "cp.async: direct destination outside the launch's shared memory") {
  const uint64_t offset = addr.host - base;
  if (!base || uint32_t(addr.host) != addr.word || n > size || offset > size - n)
    stop(invalid);
  return offset;
}
inline uint8_t* direct(SharedInput addr, uint32_t n, const char* invalid) {
  auto* const p = reinterpret_cast<uint8_t*>(uintptr_t(addr.host));
  if (!in_shared(p) && uint32_t(addr.host) == addr.word && in_variables(p, n)) return p;
  return B.sm + direct_offset(addr, uintptr_t(B.sm), B.sm_size, n, invalid);
}
// With emu::device_shared_addresses the full number is that of a device.
inline SharedInput on_host(SharedInput addr) {
  if (!device_shared()) return addr;
  if (uint32_t(addr.host) != addr.word) stop("a shared address that lost its upper half");
  const uint64_t host = uintptr_t(from_shared(addr.host));
  return {uint32_t(host), host};
}
inline uint8_t* copy_dst(SharedInput addr, uint32_t n) {
  return direct(on_host(addr), n, "cp.async: direct destination outside the launch's shared memory");
}

// Layout v0, current CTA only. The scheduler owns the live object and
// the arrival, wait, race and async-copy bookkeeping. Never expose a
// scheduler state as a hardware token. See docs/PTX_MBARRIER.md.
inline uint64_t* mbar_word(uint32_t addr, const char* op) {
  running_lane();
  auto* p = shared(addr, 8, op);
  check_shared(p, 8, 8, op);
  return reinterpret_cast<uint64_t*>(p);
}
inline uint64_t* mbar_place(SharedInput addr, const char* op) {
  running_lane();
  uint8_t* const p = direct(addr, 8, op);
  check_shared(p, 8, 8, op);
  return reinterpret_cast<uint64_t*>(p);
}
inline uint64_t* mbar_word(SharedInput addr, const char* op) { return mbar_place(on_host(addr), op); }

inline uint64_t* mbar_word(uint64_t addr, const char* op) {
  // A generic address must point into the same shared range.
  return mbar_place(SharedInput{uint32_t(addr), addr}, op);
}

inline uint64_t mbar_arrive(uint64_t* p, uint32_t count, bool drop, bool partial, const char* op) {
  // One scheduler update even when the count exceeds one. A transaction
  // can delay a phase transition after the last ordinary arrival.
  if (!count || count > 0xfffffu) stop(op);
  // The scheduler returns the validated old state without mutating it
  // when both increments are zero. No fiber switch or transaction can
  // intervene. Report an excess with the full instruction spelling, also
  // when the pending field has wrapped to zero with bytes outstanding.
  const auto before = ::emu::bulk::arrive(p, 0, 0, false);
  if (count > (mbarrier_pending(before) & 0xfffffu)) stop(op);
  const auto state = ::emu::bulk::arrive(p, count, 0, drop);
  if (partial && ((*p ^ state) >> 63)) stop(op);
  // A drop must leave at least one expected arrival in the next phase.
  if (drop && !(*p >> 1 & 0xfffffu)) stop(op);
  return state;
}

inline bool mbar_check(uint64_t* p, uint64_t* owner, uint64_t state, bool may_sleep, uint32_t, const char* op) {
  if (p != owner) stop(op);
  // A try_wait time limit is advisory. Let the scheduler make progress
  // and retest, without inventing a measurement of elapsed device time.
  return mbarrier_wait(p, bool(state >> 63), may_sleep);
}

inline bool mbar_parity(uint64_t* p, uint32_t parity, bool may_sleep, uint32_t, const char* op) {
  if (parity > 1) stop(op);
  return mbarrier_wait(p, bool(parity), may_sleep);
}

template <unsigned N, class Dst>
inline void copy(Dst dst, uint64_t src, uint32_t count = N) {
  static_assert(N == 4 || N == 8 || N == 16);
  running_lane();
  if (count > N) stop("cp.async: source size exceeds copy size");
  if (count && !src) stop("cp.async: null source");
  if (!Region::can_access(src, count, false)) stop("cp.async: address binding");
  if (count && touches(src, count, B.sm, B.sm_cap)) stop("cp.async: shared source");
  // The ignore-source form carries no address to validate or dereference.
  copy_async_filled(copy_dst(dst, N), count ? reinterpret_cast<const void*>(src) : nullptr, N, count);
}

// These helpers use the existing masked scheduler rendezvous. No operand
// exchange here is a barrier or a memory fence. Only bar.warp.sync is one.
inline uint32_t lane_id() {
  running_lane();
  return lane_number();
}

inline uint32_t active(const void* site) {
  const uint32_t mask = active_mask(site);
  if (mask != UINT32_MAX) stop("activemask.b32: a divergent active set is not reproducible");
  return mask;
}

template <auto V>
inline constexpr uint32_t immediate() {
  static_assert(std::is_integral_v<decltype(V)> && sizeof(V) <= 8, "PTX: expected an integer immediate");
  if constexpr (std::is_signed_v<decltype(V)>)
    static_assert(int64_t(V) >= INT32_MIN && int64_t(V) <= int64_t(UINT32_MAX), "PTX: immediate outside one word");
  else
    static_assert(uint64_t(V) <= UINT32_MAX, "PTX: immediate outside one word");
  return uint32_t(V);
}

template <bool All, class T>
inline uint32_t matching(uint32_t mask, T value) {
  uint32_t in[1 + sizeof(T) / 4] = {mask};
  memcpy(in + 1, &value, sizeof(value));
  return warp_op(match_warp<All, sizeof(T) / 4>, in, 1 + sizeof(T) / 4).out[0];
}

// The source location must agree before sharing any operand. In particular
// two paths at different vote instructions cannot supply one another's bits.
inline void members(uint32_t mask, const void* site, const char* error) {
  if (!(mask >> lane_id() & 1u)) stop(error);
  const uint32_t here = matching<true>(mask, uintptr_t(site));
  if (!here) stop(error);
  if (here != mask) stop("a lane in the member mask has ended and does not take part");
}

template <Reduce Op>
inline uint32_t reduction(uint32_t mask, uint32_t x) {
  const uint32_t in[] = {mask, x};
  return warp_op(reduce_warp<Op>, in, 2).out[0];
}

enum class Vote { ballot, any, all, uni };

template <Vote Op>
inline uint32_t vote(uint32_t mask, bool p) {
  const uint32_t yes = reduction<Reduce::or_b32>(mask, p ? 1u << lane_id() : 0u);
  if constexpr (Op == Vote::any) return yes != 0;
  if constexpr (Op == Vote::all) return yes == mask;
  if constexpr (Op == Vote::uni) return yes == 0 || yes == mask;
  return yes;
}

enum class Shuffle { idx, up, down, bfly };
struct Exchange { uint32_t word; bool valid; };

template <Shuffle Op>
inline Exchange exchange(uint32_t mask, uint32_t x, uint32_t b, uint32_t c, const char* error) {
  const int lane = int(lane_id()), selector = int(b & 31u);
  const int segment = int(c >> 8 & 31u), base = lane & segment;
  const int limit = base | (int(c & 31u) & ~segment);
  int from;
  if constexpr (Op == Shuffle::idx) from = base | (selector & ~segment);
  if constexpr (Op == Shuffle::up) from = lane - selector;
  if constexpr (Op == Shuffle::down) from = lane + selector;
  if constexpr (Op == Shuffle::bfly) from = lane ^ selector;
  const bool valid = Op == Shuffle::up ? from >= limit : from <= limit;
  if (!valid) from = lane;
  if (!(mask >> from & 1u)) stop(error);
  if (mask == UINT32_MAX) {
    const uint32_t in[] = {x, uint32_t(from)};
    return {warp_op(shuffle_index_warp, in, 2).out[0], valid};
  }
  // With a partial mask first agree which sources to fetch. All members
  // then broadcast each requested word exactly once in the same order.
  uint32_t wanted = reduction<Reduce::or_b32>(mask, 1u << from);
  uint32_t answer = 0;
  while (wanted) {
    const int j = __builtin_ctz(wanted);
    const uint32_t v = reduction<Reduce::or_b32>(mask, lane == j ? x : 0u);
    if (from == j) answer = v;
    wanted &= wanted - 1;
  }
  return {answer, valid};
}

// One object at each translated full-CTA site, private to the host thread
// executing the block. The final arrival publishes the total. No later
// generation can overwrite it until all fibers have consumed this result.
struct BlockReduction {
  uint32_t arrived, id, pending, result;
};

inline uint32_t rendezvous(BlockReduction& state, uint32_t id, uint32_t count,
                           bool predicate, const char* error) {
  running_lane();
  if (id > 15 || count != block_threads() || (state.arrived && state.id != id)) stop(error);
  state.id = id;
  state.pending += predicate;
  if (++state.arrived == count) {
    state.result = state.pending;
    state.pending = state.arrived = 0;
  }
  // Even the opt-in rule for merging distinct __syncthreads() call sites
  // must never collapse independent named PTX barriers.
  block_sync(&state);
  return state.result;
}

inline void commit() {
  running_lane();
  copies_commit();
}

template <auto N>
inline void wait() {
  static_assert(std::is_integral_v<decltype(N)>, "cp.async.wait_group: expected an integer");
  running_lane();
  copies_wait<(N < 0 || N > 63) ? 63 : int(N)>();  // ptxas has 63 for all that is larger, also for a number below 0
}

namespace displaced_generic {
template <bool Write>
inline uint8_t* resolve(uint64_t addr, unsigned bytes) {
  running_lane();
  if (!addr || addr % bytes || bytes - 1 > UINT64_MAX - addr)
    stop("PTX displaced generic access is null or misaligned");
  auto* p = reinterpret_cast<uint8_t*>(addr);
  if (const auto* region = Region::find(addr)) {
    if (!region->contains(addr, bytes)) stop("PTX displaced generic access crosses a binding");
    if (Write && (region->has(Space::constant) || region->has(Space::parameter)))
      stop("PTX displaced generic store to a read-only binding");
    if (bytes == 32 && (!region->has(Space::global) || region->has(Space::parameter)))
      stop("PTX 256-bit displaced generic access requires global memory");
  } else if (addr - uintptr_t(B.sm) < B.sm_size) {
    if (bytes == 32) stop("PTX 256-bit displaced generic access requires global memory");
    if (bytes > B.sm_size - (addr - uintptr_t(B.sm)))
      stop("PTX displaced generic access crosses CTA shared memory");
  } else if (in_local(p) && in_local(reinterpret_cast<const void*>(addr + bytes - 1))) {
    if (bytes == 32) stop("PTX 256-bit displaced generic access requires global memory");
  } else {
    stop("PTX displaced generic access has no known memory provenance");
  }
  if (Write && touches(addr, bytes, B.weights, B.weight_bytes))
    stop("PTX displaced generic store to read-only weights");
  return p;
}

template <bool Write, bool Volatile, unsigned Bytes>
inline void transfer(uint8_t* memory, uint8_t* registers) {
  constexpr unsigned chunk = Bytes == 32 ? 16 : Bytes;
  for (unsigned i = 0; i < Bytes; i += chunk) {
    if constexpr (Write) shared_ldst::raw_write<Volatile>(memory + i, registers + i, chunk);
    else shared_ldst::raw_read<Volatile>(registers + i, memory + i, chunk);
  }
}

template <class Reg, unsigned Width, unsigned N, bool Signed, bool Volatile>
inline Vector<Reg, N> load(uint64_t addr) {
  auto* p = resolve<false>(addr, Width * N);
  Vector<Reg, N> out{};
  if constexpr (sizeof(Reg) == Width) {
    transfer<false, Volatile, Width * N>(p, reinterpret_cast<uint8_t*>(out.v));
  } else {
    static_assert(std::is_unsigned_v<Reg> && Width < sizeof(Reg));
    shared_ldst::Elem<Width> raw[N];
    transfer<false, Volatile, Width * N>(p, reinterpret_cast<uint8_t*>(raw));
    constexpr uint64_t sign = uint64_t(1) << (Width * 8 - 1);
    for (unsigned i = 0; i < N; ++i) {
      const uint64_t v = raw[i];
      out.v[i] = Reg(Signed ? (v ^ sign) - sign : v);
    }
  }
  return out;
}

template <unsigned Width, bool Volatile, class Reg, unsigned N>
inline void store(uint64_t addr, const Reg (&v)[N]) {
  auto* p = resolve<true>(addr, Width * N);
  if constexpr (sizeof(Reg) == Width) {
    uint8_t raw[Width * N];
    memcpy(raw, v, sizeof(raw));
    transfer<true, Volatile, Width * N>(p, raw);
  } else {
    static_assert(std::is_unsigned_v<Reg> && Width < sizeof(Reg));
    shared_ldst::Elem<Width> raw[N];
    for (unsigned i = 0; i < N; ++i) raw[i] = v[i];
    transfer<true, Volatile, Width * N>(p, reinterpret_cast<uint8_t*>(raw));
  }
}
}  // namespace displaced_generic

}  // namespace emu::ptx

#include "ptx_atom_f64.h"

#include "ptx_atom_generic.h"

#include "ptx_generic_ldst.h"

#include "ptx_generic.h"
#include "ptx_const_ld.h"
#include "ptx_mixed.h"
#endif
