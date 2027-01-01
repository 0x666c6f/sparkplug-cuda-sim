// SPDX-License-Identifier: Apache-2.0
// tile_math.h. tileiras calls the functions that nvcc has for threads, and the approximate units (tests/tile_cxx/README.md).
#include "tile_math.h"

#include "ptx_inline.h"
#include "device_math.h"
#undef sin
#undef cos
#undef tan
#undef sinh
#undef cosh
#undef tanh
#undef exp
#undef exp2
#undef log
#undef log2
#undef pow
#undef atan2
#undef rsqrt

namespace emu::tile_math {
namespace {
template <bool Flush>
float one(One f, float x) {
  using Device = device_math::Device<Flush>;
  switch (f) {
    case One::kRootFast: return ptx::approx::root<Flush>(x);
    case One::kInverseRoot: return Device::rsqrt(x);
    case One::kExp: return Device::exp(x);
    case One::kExpFast: return ptx::approx::power(ptx::approx::product<false>(x, 0x1.715476p+0f));
    case One::kExp2: return Device::exp2(x);
    case One::kLog: return Device::log(x);
    case One::kLog2: return Device::log2(x);
    case One::kSin: return Device::sin(x);
    case One::kCos: return Device::cos(x);
    case One::kTan: return Device::tan(x);
    case One::kSinh: return Device::sinh(x);
    case One::kCosh: return Device::cosh(x);
    case One::kTanh: return Device::tanh(x);
    case One::kTanhFast: return bits<float>(approx_unit::tanh(bits<uint32_t>(x)));
  }
  return 0.0f;
}
template <bool Flush>
float two(Two f, float x, float y) {
  using Device = device_math::Device<Flush>;
  switch (f) {
    case Two::kPow: return Device::pow(x, y);
    case Two::kAtan2: return Device::atan2(x, y);
    case Two::kQuotientFast: return ptx::approx::quotient<false, Flush>(x, y);
    case Two::kQuotientFull: return ptx::approx::quotient<true, Flush>(x, y);
  }
  return 0.0f;
}
}  // namespace

float of(One f, float x, bool flush) { return flush ? one<true>(f, x) : one<false>(f, x); }
float of(Two f, float x, float y, bool flush) { return flush ? two<true>(f, x, y) : two<false>(f, x, y); }
float power(float x, int n) { return device_math::Device<false>::powi(x, n); }
}  // namespace emu::tile_math
