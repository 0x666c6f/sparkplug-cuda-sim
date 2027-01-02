// SPDX-License-Identifier: Apache-2.0
// CUDA's complex numbers, cuFloatComplex and cuDoubleComplex, with the results of its functions in kernels on a GB10.
//
// nvcc fuses a product with the sum that takes it, as it does by default (-fmad=true), so the last bits hang on which product that is. Here each fused operation is written out:
// a host compiler has no part in the choice. For a program that is compiled with -fmad=false define CUDA_EMU_NO_FMAD before this header. Host code gets the same results, where nvcc leaves its host half to the host compiler. NaNs are those of a GB10 too.
#ifndef CU_COMPLEX_H_
#define CU_COMPLEX_H_

#include "../rounding.h"
#include "vector_functions.h"
#include "vector_types.h"

typedef float2 cuFloatComplex;
typedef double2 cuDoubleComplex;

namespace emu {
namespace complex {
template <class F> struct Real {
  typedef typename F::Value T;
  T v;
  friend Real operator+(Real a, Real b) { return {rounding::add<F, rounding::rn>(a.v, b.v)}; }
  friend Real operator-(Real a, Real b) { return {rounding::sub<F, rounding::rn>(a.v, b.v)}; }
  friend Real operator*(Real a, Real b) { return {rounding::mul<F, rounding::rn>(a.v, b.v)}; }
  friend Real operator/(Real a, Real b) { return {rounding::div<F, rounding::rn>(a.v, b.v)}; }
#ifdef CUDA_EMU_NO_FMAD
  friend Real fused(Real a, Real b, Real c) { return a * b + c; }
#else
  friend Real fused(Real a, Real b, Real c) { return {rounding::fma<F, rounding::rn>(a.v, b.v, c.v)}; }
#endif
  friend Real root(Real a) { return {rounding::sqrt<F, rounding::rn>(a.v)}; }
  Real operator-() const { return v != v ? Real{rounding::passed<F>(v, v, v)} : Real{-v}; }  // the sign of a NaN stays
  Real size() const { return {v < 0 || (v == 0 && __builtin_signbit(v)) ? -v : v}; }
};
template <class F, class C> struct Functions {
  typedef Real<F> R;
  static C made(R x, R y) { return {x.v, y.v}; }
  static C add(C x, C y) { return made(R{x.x} + R{y.x}, R{x.y} + R{y.y}); }
  static C sub(C x, C y) { return made(R{x.x} - R{y.x}, R{x.y} - R{y.y}); }
  static C mul(C x, C y) {
    const R a = {x.x}, b = {x.y}, c = {y.x}, d = {y.y};
    return made(fused(a, c, -(b * d)), fused(b, c, a * d));
  }
  static C fma(C x, C y, C z) {
    const R a = {x.x}, b = {x.y}, c = {y.x}, d = {y.y};
    return made(fused(-b, d, fused(a, c, R{z.x})), fused(b, c, fused(a, d, R{z.y})));
  }
  static C div(C x, C y) {
    const R one = {1}, by = one / (R{y.x}.size() + R{y.y}.size()), a = R{x.x} * by, b = R{x.y} * by, c = R{y.x} * by, d = R{y.y} * by, over = one / fused(c, c, d * d);
    return made(fused(a, c, b * d) * over, fused(b, c, -(a * d)) * over);
  }
  static typename F::Value abs(C x) {
    const R a = R{x.x}.size(), b = R{x.y}.size(), v = a.v > b.v ? a : b, w = a.v > b.v ? b : a, t = w / v, one = {1};
    if (v.v == 0 || v.v == __builtin_inf() || w.v == __builtin_inf()) return (v + w).v;
    return (v * root(fused(t, t, one))).v;
  }
};
typedef Functions<rounding::F32, cuFloatComplex> Single;
typedef Functions<rounding::F64, cuDoubleComplex> Double;
}  // namespace complex
}  // namespace emu

__host__ __device__ static inline float cuCrealf(cuFloatComplex x) { return x.x; }
__host__ __device__ static inline float cuCimagf(cuFloatComplex x) { return x.y; }
__host__ __device__ static inline cuFloatComplex make_cuFloatComplex(float r, float i) { return {r, i}; }
__host__ __device__ static inline cuFloatComplex cuConjf(cuFloatComplex x) { return {x.x, (-emu::complex::Single::R{x.y}).v}; }
__host__ __device__ static inline cuFloatComplex cuCaddf(cuFloatComplex x, cuFloatComplex y) { return emu::complex::Single::add(x, y); }
__host__ __device__ static inline cuFloatComplex cuCsubf(cuFloatComplex x, cuFloatComplex y) { return emu::complex::Single::sub(x, y); }
__host__ __device__ static inline cuFloatComplex cuCmulf(cuFloatComplex x, cuFloatComplex y) { return emu::complex::Single::mul(x, y); }
__host__ __device__ static inline cuFloatComplex cuCdivf(cuFloatComplex x, cuFloatComplex y) { return emu::complex::Single::div(x, y); }
__host__ __device__ static inline float cuCabsf(cuFloatComplex x) { return emu::complex::Single::abs(x); }

__host__ __device__ static inline double cuCreal(cuDoubleComplex x) { return x.x; }
__host__ __device__ static inline double cuCimag(cuDoubleComplex x) { return x.y; }
__host__ __device__ static inline cuDoubleComplex make_cuDoubleComplex(double r, double i) { return {r, i}; }
__host__ __device__ static inline cuDoubleComplex cuConj(cuDoubleComplex x) { return {x.x, (-emu::complex::Double::R{x.y}).v}; }
__host__ __device__ static inline cuDoubleComplex cuCadd(cuDoubleComplex x, cuDoubleComplex y) { return emu::complex::Double::add(x, y); }
__host__ __device__ static inline cuDoubleComplex cuCsub(cuDoubleComplex x, cuDoubleComplex y) { return emu::complex::Double::sub(x, y); }
__host__ __device__ static inline cuDoubleComplex cuCmul(cuDoubleComplex x, cuDoubleComplex y) { return emu::complex::Double::mul(x, y); }
__host__ __device__ static inline cuDoubleComplex cuCdiv(cuDoubleComplex x, cuDoubleComplex y) { return emu::complex::Double::div(x, y); }
__host__ __device__ static inline double cuCabs(cuDoubleComplex x) { return emu::complex::Double::abs(x); }

typedef cuFloatComplex cuComplex;
__host__ __device__ static inline cuComplex make_cuComplex(float x, float y) { return make_cuFloatComplex(x, y); }
__host__ __device__ static inline cuDoubleComplex cuComplexFloatToDouble(cuFloatComplex c) { return {double(c.x), double(c.y)}; }
__host__ __device__ static inline cuFloatComplex cuComplexDoubleToFloat(cuDoubleComplex c) { return {emu::rounding::narrow<emu::rounding::rn>(c.x), emu::rounding::narrow<emu::rounding::rn>(c.y)}; }
__host__ __device__ static inline cuComplex cuCfmaf(cuComplex x, cuComplex y, cuComplex d) { return emu::complex::Single::fma(x, y, d); }
__host__ __device__ static inline cuDoubleComplex cuCfma(cuDoubleComplex x, cuDoubleComplex y, cuDoubleComplex d) { return emu::complex::Double::fma(x, y, d); }

#endif
