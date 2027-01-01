// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 small floating-point conversions. Opt-in, outside API 1.
#ifndef CUDA_EMU_SMALL_FLOAT_H
#define CUDA_EMU_SMALL_FLOAT_H

#include "arith.h"
#include "round_mode.h"
#ifdef CUDA_EMU_CORE_TYPES_ONLY
#include "cuda_core_types.h"
#else
#include "cuda_runtime.h"
#endif
#include "fp16_raw.h"
#include <type_traits>

#ifndef CUDA_EMU_ENABLE_VECTORS
struct alignas(16) double2 { double x, y; };
struct alignas(16) double4 { double x, y, z, w; };
struct alignas(16) double4_16a { double x, y, z, w; };
struct alignas(32) double4_32a { double x, y, z, w; };
static inline double2 make_double2(double x, double y) { return {x, y}; }
static inline double4 make_double4(double x, double y, double z, double w) { return {x, y, z, w}; }
static inline double4_16a make_double4_16a(double x, double y, double z, double w) { return {x, y, z, w}; }
static inline double4_32a make_double4_32a(double x, double y, double z, double w) { return {x, y, z, w}; }
#endif

namespace emu::small_float {

inline cudaRoundMode fp4_fp6_rounding(cudaRoundMode mode) {
  // CUDA 13.5 uses nearest-even for unrecognized FP4 and FP6 rounding codes.
  using RoundBits = std::make_unsigned_t<std::underlying_type_t<cudaRoundMode>>;
  return bits<RoundBits>(mode) > cudaRoundMinInf ? cudaRoundNearest : mode;
}

// The positive codes have no holes or nonfinite values. Every exponent
// boundary is also an integer carry in the packed magnitude.
struct Format {
  unsigned e, m;
  int bias() const { return (1 << (e - 1)) - 1; }
  unsigned sign() const { return 1u << (m + e); }
};

template <unsigned E, unsigned M>
inline uint8_t narrow(uint64_t x, Format f, cudaRoundMode mode) {
  constexpr unsigned max_exp = (1u << E) - 1;
  const unsigned exp = (x >> M) & max_exp;
  const uint64_t unit = uint64_t(1) << M, fraction = x & (unit - 1);
  const unsigned cap = f.sign() - 1;
  const bool neg = x >> (M + E);
  const unsigned sign = neg ? f.sign() : 0;
  if (exp == max_exp) return fraction ? cap : sign | cap;
  if (!exp && !fraction) return sign;
  const int field = int(exp ? exp : 1) - int(max_exp / 2) + f.bias();
  if (field >= (1 << f.e)) return sign | cap;

  // Shift only once, including any extra places lost for a subnormal.
  // Source significands have at most 53 bits. A greater shift still
  // has a nonzero remainder, but cannot make a nearest-even tie.
  const unsigned shift = M - f.m + (field > 0 ? 0 : 1 - field);
  const uint64_t sig = fraction + (exp ? unit : 0);
  const unsigned by = shift > 63 ? 63 : shift;
  unsigned code = (field > 0 ? unsigned(field - 1) << f.m : 0u) + unsigned(sig >> by);
  const uint64_t lost = sig & ((uint64_t(1) << by) - 1), half = uint64_t(1) << (by - 1);
  const bool away = mode == (neg ? cudaRoundMinInf : cudaRoundPosInf);
  if (mode == cudaRoundNearest ? lost > half || (lost == half && (code & 1)) : away && lost) ++code;
  return sign | (code > cap ? cap : code);
}

// All nonzero FP4 and FP6 numbers fit exactly as normal FP16 and BF16.
template <unsigned M>
inline uint16_t expand(unsigned code, Format f) {
  const unsigned sign = code & f.sign() ? 0x8000 : 0;
  const unsigned mag = code & (f.sign() - 1);
  if (!mag) return sign;
  const unsigned field = mag >> f.m, unit = 1u << f.m;
  unsigned sig = (mag & (unit - 1)) + (field ? unit : 0);
  int e = int(field ? field : 1) - f.bias();
  while (sig < unit) { sig <<= 1; --e; }
  return sign | ((e + (M == 10 ? 15 : 127)) << M) | ((sig - unit) << (M - f.m));
}

}  // namespace emu::small_float
#endif
