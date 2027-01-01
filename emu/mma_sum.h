// SPDX-License-Identifier: Apache-2.0
// One element of a matrix product as a tensor core of a GB10 adds it up. The rules are at the top of mma_sync.cpp, which has the instructions; include/cuda_tile.h takes single elements.
#ifndef CUDA_EMU_MMA_SUM_H
#define CUDA_EMU_MMA_SUM_H

#include <stdint.h>

#include <algorithm>

#include "arith.h"
#include "mma_forms.h"

namespace emu::mma {

constexpr int kNothing = -100000;  // the exponent of a zero, which is never the largest

// m * 2^(e - M), M the bits of its type's mantissa.
struct Factor {
  int32_t m, e;
  enum Kind : uint8_t { finite, infinite, nan } kind;
};
struct Format {
  int e, m, offset;  // bits of exponent and mantissa, and of what lies below them in the element
};
constexpr Format format(Type t, bool nibbles = false) {
  switch (t) {
    case Type::f32: return {8, 23, 0};
    case Type::f16: return {5, 10, 0};
    case Type::bf16: return {8, 7, 0};
    case Type::tf32: return {8, 10, 13};  // the low 13 bits of the register count for nothing
    case Type::e4m3: case Type::ue4m3: return {4, 3, 0};
    case Type::e5m2: return {5, 2, 0};
    case Type::e3m2: return {3, 2, 0};  // in the low 6 bits of a byte
    case Type::e2m3: return {2, 3, 0};
    default: return nibbles ? Format{2, 1, 0} : Format{2, 3, 0};  // e2m1 in the middle of a byte: the chip reads the two bits below it as more mantissa
  }
}
inline Factor factor(Type t, Format f, uint32_t element) {
  const uint32_t code = element >> f.offset, low = code & ((1u << f.m) - 1u), top = (1u << f.e) - 1u, field = code >> f.m & top;
  const int32_t m = int32_t(low | (field ? 1u << f.m : 0u));
  Factor x = {code >> (f.e + f.m) & 1u ? -m : m, int32_t(field ? field : 1u) - int32_t(top >> 1), Factor::finite};
  if (!m) x.e = kNothing;
  if (field == top) {
    if (t == Type::e4m3) x.kind = low == 7u ? Factor::nan : Factor::finite;
    else if (t <= Type::e5m2) x.kind = low ? Factor::nan : Factor::infinite;  // the types of 6 and 4 bits have numbers alone
  }
  return x;
}

struct Sum {
  int64_t value;
  int32_t unit;  // value * 2^unit
};
// The magnitude of value * 2^up, without what is below 2^by.
inline int64_t cut(int64_t value, int up, int32_t by) {
  const int64_t kept = int64_t(uint64_t(value < 0 ? -value : value) << up >> std::min(by, 63));
  return value < 0 ? -kept : kept;
}
inline int highest(uint64_t m) { return 63 - __builtin_clzll(m); }
inline uint32_t to_fp32(Sum s) {  // toward zero, but past FP32 it is infinite
  if (!s.value) return 0;
  const uint32_t sign = s.value < 0 ? 0x80000000u : 0u;
  const uint64_t m = uint64_t(s.value < 0 ? -s.value : s.value);
  const int last = std::max(s.unit + highest(m) - 23, -149), by = last - s.unit;
  if (last + 150 >= 255) return sign | 0x7F800000u;
  const uint32_t kept = by >= 64 ? 0u : by >= 0 ? uint32_t(m >> by) : uint32_t(m << -by);
  return kept ? sign | ((uint32_t(last + 149) << 23) + kept) : 0u;  // the leading bit of a normal number carries into the exponent
}
inline uint32_t to_fp16(Sum s) {  // to nearest even
  if (!s.value) return 0;
  const uint32_t sign = s.value < 0 ? 0x8000u : 0u;
  const uint64_t m = uint64_t(s.value < 0 ? -s.value : s.value);
  const int last = std::max(s.unit + highest(m) - 10, -24), by = last - s.unit;
  if (last + 24 >= 31) return sign | 0x7C00u;
  uint32_t kept = by >= 64 ? 0u : by >= 0 ? uint32_t(m >> by) : uint32_t(m << -by);
  if (by > 0 && by < 64) {
    const uint64_t rest = m & ((uint64_t(1) << by) - 1), half = uint64_t(1) << (by - 1);
    kept += rest > half || (rest == half && (kept & 1u));
  }
  const uint32_t code = (uint32_t(last + 24) << 10) + kept;
  return code ? sign | std::min(code, 0x7C00u) : 0u;
}

// What a NaN or an infinity among the operands leads to.
struct Special {
  bool nan = false, inf[2] = {false, false};
  void addend(const Factor& c) {
    nan |= c.kind == Factor::nan;
    if (c.kind == Factor::infinite) inf[c.m < 0] = true;
  }
  void product(const Factor& a, const Factor& b) {
    if (a.kind == Factor::finite && b.kind == Factor::finite) return;
    if (a.kind == Factor::nan || b.kind == Factor::nan || !a.m || !b.m) nan = true;
    else inf[(a.m < 0) != (b.m < 0)] = true;
  }
  bool any() const { return nan || inf[0] || inf[1]; }
  uint32_t word(bool fp16) const {
    if (nan || (inf[0] && inf[1])) return fp16 ? 0x7FFFu : kNan;
    return fp16 ? (inf[1] ? 0xFC00u : 0x7C00u) : inf[1] ? 0xFF800000u : 0x7F800000u;
  }
};

// C and the products of up to 32 pairs of dense factors of one type, FP16 or BF16, in one instruction. C and the result are FP32, or FP16 if fp16.
template <class A, class B>
inline uint32_t together(Type type, bool fp16, uint32_t c_word, int count, A&& a_word, B&& b_word) {
  constexpr int kKept = 25, kLowest = -133;
  const Format fc = format(fp16 ? Type::f16 : Type::f32), f = format(type);
  const Factor c = factor(fp16 ? Type::f16 : Type::f32, fc, c_word);
  Factor a[32], b[32];
  Special s;
  s.addend(c);
  int32_t top = c.e;
  for (int k = 0; k < count; k++) {
    a[k] = factor(type, f, a_word(k)), b[k] = factor(type, f, b_word(k));
    s.product(a[k], b[k]);
    top = std::max(top, a[k].e + b[k].e);
  }
  if (s.any()) return s.word(fp16);
  if (top < kNothing / 2) return 0;
  top = std::max(top, kLowest);
  int64_t all = cut(c.m, kKept - fc.m, top - c.e);
  for (int k = 0; k < count; k++) all += cut(int64_t(a[k].m) * b[k].m, kKept - 2 * f.m, top - a[k].e - b[k].e);
  return fp16 ? to_fp16({all, top - kKept}) : to_fp32({all, top - kKept});
}

}  // namespace emu::mma

#endif
