// SPDX-License-Identifier: Apache-2.0
// mma_sync.cpp: the matrix products of a GB10, and what loads and stores their operands. The rules are measured, word for word (tests/mma_forms/README.md); PTX leaves them open.
//
//   f16, bf16, tf32 and the types of 8 bits   Each product and C is an addend. top is the largest exponent of those that are not 0, and at least -133. A product has
//                                             the sum of its factors' exponents, and of their scales', as it is: 1.5 * 1.5 has 0. What an addend has below
//                                             2^(top - 25) is cut off, and the rest added exactly. An FP32 D cuts the sum toward zero, an FP16 D rounds it to nearest even.
//   e2m1 of 4 bits                            The same with sums of 16 neighbours in place of products, each exact, with the exponent of their scales. The cut is at
//                                             2^(top - 35) and top at least -139. A sum counts for top if one of its products is not 0.
//   f64                                       C + a0 b0 + a1 b1 ... in this order, each step fused and rounded once.
//   whole numbers, b1                         Exact, then the low 32 bits or the nearest end of them.
//   f16 with m8n8k4                           No instruction of the chip: scalar FP32 steps, as the assembler writes them.
//
// A NaN, 0 times infinity, infinities of both signs and a scale that is a NaN all give the one NaN with every bit of the mantissa set. A result of 0 is +0.
#define CUDA_EMU_NO_KERNEL
#include "mma_sync.h"

#include <algorithm>

#include "mma_sum.h"
#include "rounding.h"

namespace emu::mma {
namespace {

typedef const Call* const* Calls;  // the 32 lanes

// Element i of a lane's operand with `bits` bits each, the first in the low bits.
inline uint64_t element(const void* words, int i, int bits) {
  if (bits == 64) {
    uint64_t v;
    memcpy(&v, static_cast<const char*>(words) + 8 * i, 8);
    return v;
  }
  uint32_t v;
  memcpy(&v, static_cast<const char*>(words) + 4 * (i * bits / 32), 4);
  return bits == 32 ? v : v >> (i * bits % 32) & ((1u << bits) - 1u);
}

// Where the elements are, for all shapes but the four products of m8n8k4: lane 4 g + t has of A row g, or g and g + 8 in turn, and of B column g. Its registers go
// through K in steps of four lanes. Of C and D it has the columns 2 t and 2 t + 1.
template <class Take>
void each_a(const Form& f, Calls lanes, Take&& take) {
  const int bits = f.bits(f.a), unit = bits == 64 ? 64 : 32, per = unit / bits, rows = f.m / 8, registers = f.a_words() * 32 / unit;
  for (int l = 0; l < 32; l++)
    for (int r = 0; r < registers; r++)
      for (int i = 0; i < per; i++) take(l / 4 + 8 * (r % rows), per * (4 * (r / rows) + l % 4) + i, element(lanes[l]->a, per * r + i, bits));
}
template <class Take>
void each_b(const Form& f, Calls lanes, Take&& take) {
  const int bits = f.bits(f.b), unit = bits == 64 ? 64 : 32, per = unit / bits, registers = f.b_words() * 32 / unit;
  for (int l = 0; l < 32; l++)
    for (int r = 0; r < registers; r++)
      for (int i = 0; i < per; i++) take(per * (4 * r + l % 4) + i, l / 4, element(lanes[l]->b, per * r + i, bits));
}
// Every element of C, and D in its place once all of them are known.
template <class Word, class Element>
void each_d(const Form& f, Calls lanes, Element&& of) {
  const int c_bits = f.bits(f.c), d_bits = f.bits(f.d), each = f.m / 4;
  Word d[32][4];
  for (int l = 0; l < 32; l++)
    for (int i = 0; i < each; i++) d[l][i] = Word(of(l / 4 + 8 * (i / 2), 2 * (l % 4) + i % 2, element(lanes[l]->c, i, c_bits)));
  for (int l = 0; l < 32; l++) {
    if (d_bits == 16) {
      uint32_t pairs[2];
      for (int i = 0; i < 2; i++) pairs[i] = uint32_t(d[l][2 * i]) | uint32_t(d[l][2 * i + 1]) << 16;
      memcpy(lanes[l]->d, pairs, 2 * size_t(each));
    } else {
      memcpy(lanes[l]->d, d[l], size_t(each) * sizeof(Word));
    }
  }
}

/* ---- numbers with a point ---------------------------------------------------------------------------------- */

// Which column of A the element j of a packed row stands for. A chunk of 4 columns has 2 elements, one of 8 (types of 4 bits) has 2 pairs, and one of 2 (tf32) has 1.
// The metadata has 4 bits a chunk: of rows g and g + 8 in the halves of a word where an element has 16 bits or more, else in the words of two lanes.
struct Columns {
  uint8_t of[16][64];
};
[[noreturn]] void undefined() { stop("mma.sp: metadata that the PTX ISA leaves undefined"); }
void read_columns(const Form& f, Calls lanes, Columns& out) {
  const bool halves = f.bits(f.a) >= 16, one = f.a == Type::tf32, pairs = f.bits(f.a) == 4;
  const int chunk = one ? 2 : pairs ? 8 : 4, each = chunk / 2, unit = pairs ? 2 : 1, chunks = f.k / chunk, words = halves ? chunks / 4 : chunks / 8;
  // What the assembler puts in order before the instruction. A GB10 itself takes a first index of 0 to 2 and a second of 1 to 3 as they are, and the nearest one for others.
  const bool put_in_order = f.a == Type::f16 || f.d == Type::s32;
  for (int row = 0; row < 16; row++)
    for (int c = 0; c < chunks; c++) {
      const uint32_t selector = lanes[0]->selector;
      const int g = row % 8, high = row / 8;
      const uint32_t lane = halves ? (words == 2 ? 2 * selector + uint32_t(c / 4) : selector) : uint32_t(high) + 2 * (uint32_t(c / 8) + selector);
      const uint32_t code = lanes[4 * g + lane]->metadata >> (halves ? 16 * high + 4 * (c % 4) : 4 * (c % 8)) & 15u;
      if (one) {
        if (code != 4u && code != 14u) undefined();
        out.of[row][c] = uint8_t(2 * c + (code == 14u));
        continue;
      }
      int index[2] = {int(code & 3u), int(code >> 2)}, first = 0;
      if (index[0] == index[1] || (f.sparse == Form::ordered && index[0] > index[1])) undefined();
      if (put_in_order && index[0] > index[1]) std::swap(index[0], index[1]), first = 1;
      index[0] = std::min(index[0], 2);
      index[1] = std::max(index[1], 1);
      for (int i = 0; i < each; i++) out.of[row][each * c + i] = uint8_t(chunk * c + unit * index[(i / unit) ^ first] + i % unit);
    }
}

// The scales of the rows of A and the columns of B: by exponent and mantissa, which is 1 for ue8m0.
struct Scales {
  Factor a[16][4], b[8][4];
};
void read_scales(const Form& f, Calls lanes, Scales& out) {
  const Call& call = *lanes[0];
  const auto scale = [&](uint32_t word, uint32_t byte) -> Factor {
    const uint32_t code = word >> (8 * byte) & 255u;
    if (f.scale == Type::ue8m0) return {1, int32_t(code) - 127, code == 255u ? Factor::nan : Factor::finite};
    Factor x = factor(Type::e4m3, format(Type::e4m3), code & 127u);  // the highest bit counts for nothing
    if (!x.m) x.e = 0;  // a sum that it makes 0 does not count anyway
    return x;
  };
  for (int l = 0; l < 32; l++)
    for (uint32_t i = 0; i < f.scales; i++) {
      if (uint32_t(l % 4 / 2) == call.pick_a.thread) out.a[l / 4 + 8 * (l % 2)][i] = scale(lanes[l]->scale_a, call.pick_a.byte + i);
      if (uint32_t(l % 4) == call.pick_b.thread) out.b[l / 4][i] = scale(lanes[l]->scale_b, call.pick_b.byte + i);
    }
}

void floating(const Form& f, Calls lanes) {
  constexpr int kMost = 64;  // products of an element: 64 of 4 bits, 32 of the others
  const int used = f.sparse == Form::dense ? f.k : f.k / 2;
  Factor a[16][kMost], b[8][128];
  uint32_t odd_a = 0, odd_b = 0;  // the rows of A and columns of B with a NaN or an infinity
  const Format fa = format(f.a, f.nibbles), fb = format(f.b, f.nibbles), fc = format(f.c);
  each_a(f, lanes, [&](int row, int k, uint64_t e) { odd_a |= uint32_t((a[row][k] = factor(f.a, fa, uint32_t(e))).kind != Factor::finite) << row; });
  each_b(f, lanes, [&](int k, int column, uint64_t e) { odd_b |= uint32_t((b[column][k] = factor(f.b, fb, uint32_t(e))).kind != Factor::finite) << column; });
  Columns columns;
  if (f.sparse != Form::dense) read_columns(f, lanes, columns);
  Scales scales;
  if (f.scales) read_scales(f, lanes, scales);
  const bool fp16 = f.d == Type::f16;

  // In lines of their own, so that the compiler can take several products at once.
  int32_t am[16][kMost], ae[16][kMost], bm[8][128], be[8][128];
  const auto line = [&](const Factor& x, int32_t& m, int32_t& e) {
    m = f.nibbles && x.m ? x.m * (1 << x.e) : x.m;  // the numbers of 4 bits as halves: 0, 1, 2, 3, 4, 6, 8, 12
    e = x.e;
  };
  for (int r = 0; r < 16; r++) for (int k = 0; k < used; k++) line(a[r][k], am[r][k], ae[r][k]);
  for (int c = 0; c < 8; c++) for (int k = 0; k < f.k; k++) line(b[c][k], bm[c][k], be[c][k]);

  each_d<uint32_t>(f, lanes, [&](int row, int column, uint64_t word) -> uint32_t {
    const Factor c = factor(f.c, fc, uint32_t(word));
    int32_t gm[kMost], ge[kMost];
    const int32_t *ym = bm[column], *ye = be[column];
    if (f.sparse != Form::dense) {
      for (int k = 0; k < used; k++) gm[k] = ym[columns.of[row][k]], ge[k] = ye[columns.of[row][k]];
      ym = gm, ye = ge;
    }
    bool scale_nan = false;
    for (int i = 0; i < f.scales; i++) scale_nan |= scales.a[row][i].kind != Factor::finite || scales.b[column][i].kind != Factor::finite;
    if (scale_nan || c.kind != Factor::finite || (odd_a >> row & 1u) || (odd_b >> column & 1u)) {
      Special s;
      s.nan = scale_nan;
      s.addend(c);
      for (int k = 0; k < used; k++) s.product(a[row][k], b[column][f.sparse == Form::dense ? k : columns.of[row][k]]);
      if (s.any()) return s.word(fp16);
    }

    if (f.nibbles) {
      constexpr int kCut = 35, kLeast = -139;
      int32_t sum[4] = {}, e[4], top = c.e;
      for (int g = 0; g < 4; g++) {
        int32_t some = 0;
        for (int k = 16 * g; k < 16 * g + 16; k++) {
          const int32_t p = am[row][k] * ym[k];  // in quarters
          sum[g] += p;
          some |= p;
        }
        const int part = (f.sparse == Form::dense ? 16 * g : 32 * g) / (f.k / f.scales);
        const Factor &x = scales.a[row][part], &y = scales.b[column][part];
        sum[g] *= x.m * y.m;
        e[g] = x.e + y.e;
        if (some && x.m && y.m) top = std::max(top, e[g]);
      }
      if (top < kNothing / 2) return 0;
      top = std::max(top, kLeast);
      const int up = kCut - 2 - (f.scale == Type::ue4m3 ? 6 : 0);
      int64_t all = cut(c.m, kCut - 23, top - c.e);
      for (int g = 0; g < 4; g++) if (sum[g]) all += cut(sum[g], up, top - e[g]);
      return to_fp32({all, top - kCut});
    }

    constexpr int kCut = 25, kLeast = -133;
    const int32_t scale = f.scales ? scales.a[row][0].e + scales.b[column][0].e : 0;
    int32_t top = kNothing;
    for (int k = 0; k < used; k++) top = std::max(top, ae[row][k] + ye[k]);
    top = std::max(top + scale, c.e);
    if (top < kNothing / 2) return 0;
    top = std::max(top, kLeast);
    int64_t all = cut(c.m, kCut - fc.m, top - c.e);
    for (int k = 0; k < used; k++) all += cut(int64_t(am[row][k]) * ym[k], kCut - fa.m - fb.m, top - scale - ae[row][k] - ye[k]);
    return fp16 ? to_fp16({all, top - kCut}) : to_fp32({all, top - kCut});
  });
}

template <rounding::Mode MODE>
void doubles(const Form& f, Calls lanes) {
  double a[16][16], b[8][16];
  each_a(f, lanes, [&](int row, int k, uint64_t e) { a[row][k] = bits<double>(e); });
  each_b(f, lanes, [&](int k, int column, uint64_t e) { b[column][k] = bits<double>(e); });
  each_d<uint64_t>(f, lanes, [&](int row, int column, uint64_t c) {
    double s = bits<double>(c);
    for (int k = 0; k < f.k; k++) s = rounding::fma<rounding::F64, MODE>(a[row][k], b[column][k], s);
    return bits<uint64_t>(s);
  });
}

// Four products of 8 x 4 and 4 x 8. The lanes of product q are 4 q + t with the first four rows of A and D and columns of B, and 16 + 4 q + t with the others.
void four_products(const Form& f, Calls lanes) {
  using namespace rounding;
  const bool c_half = f.c == Type::f16, d_half = f.d == Type::f16;
  uint32_t d[32][8];
  for (int q = 0; q < 4; q++) {
    float a[8][4], b[4][8];
    for (int l = 0; l < 8; l++) {
      const int t = l % 4, high = 4 * (l / 4);
      const Call& call = *lanes[4 * q + t + 4 * high];
      for (int i = 0; i < 4; i++) {
        const float x = float_of_half(uint16_t(element(call.a, i, 16))), y = float_of_half(uint16_t(element(call.b, i, 16)));
        (f.a_columns ? a[i + high][t] : a[t + high][i]) = x;
        (f.b_rows ? b[t][i + high] : b[i][t + high]) = y;
      }
    }
    for (int l = 0; l < 8; l++) {
      const int t = l % 4, high = 4 * (l / 4), lane = 4 * q + t + 4 * high;
      // With an FP32 D a lane has 2 x 2 elements of the first four columns and of the last four. With FP16 it has a row. C is in the same places by its own type.
      float c[8][8];
      for (int l2 = 0; l2 < 8; l2++)
        for (int i = 0; i < 8; i++) {
          const int t2 = l2 % 4, high2 = 4 * (l2 / 4);
          const void* from = lanes[4 * q + t2 + 4 * high2]->c;
          if (c_half) c[t2 + high2][i] = float_of_half(uint16_t(element(from, i, 16)));
          else c[(t2 & 1) + (i & 2) + high2][(i & 4) + (t2 & 2) + (i & 1)] = bits<float>(uint32_t(element(from, i, 32)));
        }
      for (int i = 0; i < 8; i++) {
        const int row = d_half ? t + high : (t & 1) + (i & 2) + high, column = d_half ? i : (i & 4) + (t & 2) + (i & 1);
        const auto fused = [&](int k, float s) { return fma<F32, rn>(a[row][k], b[k][column], s); };
        if (d_half) {
          const float low = fused(1, mul<F32, rn>(a[row][0], b[0][column])), up = fused(3, mul<F32, rn>(a[row][2], b[2][column]));
          d[lane][i] = half_rn(add<F32, rn>(add<F32, rn>(c[row][column], low), up));
        } else {
          d[lane][i] = bits<uint32_t>(add<F32, rn>(c[row][column], fused(3, fused(2, fused(1, fused(0, 0.0f))))));
        }
      }
    }
  }
  for (int l = 0; l < 32; l++) {
    uint32_t words[8];
    for (int i = 0; i < 8; i++) words[i] = d[l][i];
    if (d_half) for (int i = 0; i < 4; i++) words[i] = d[l][2 * i] | d[l][2 * i + 1] << 16;
    memcpy(lanes[l]->d, words, d_half ? 16 : 32);
  }
}

/* ---- whole numbers --------------------------------------------------------------------------------------------- */

inline uint32_t whole(const Form& f, int64_t sum) {
  if (f.saturate) sum = std::min<int64_t>(std::max<int64_t>(sum, INT32_MIN), INT32_MAX);
  return uint32_t(uint64_t(sum));
}
void whole_numbers(const Form& f, Calls lanes) {
  const int used = f.sparse == Form::dense ? f.k : f.k / 2;
  int32_t a[16][64], b[8][128];
  const auto number = [](Type t, uint64_t e) { return t == Type::s8 ? int32_t(int8_t(e)) : t == Type::s4 ? int32_t(e ^ 8u) - 8 : int32_t(e); };
  each_a(f, lanes, [&](int row, int k, uint64_t e) { a[row][k] = number(f.a, e); });
  each_b(f, lanes, [&](int k, int column, uint64_t e) { b[column][k] = number(f.b, e); });
  Columns columns;
  if (f.sparse != Form::dense) read_columns(f, lanes, columns);
  each_d<uint32_t>(f, lanes, [&](int row, int column, uint64_t c) {
    int32_t sum = 0;  // at most 64 products of 16 bits
    if (f.sparse == Form::dense) for (int k = 0; k < used; k++) sum += a[row][k] * b[column][k];
    else for (int k = 0; k < used; k++) sum += a[row][k] * b[column][columns.of[row][k]];
    return whole(f, int64_t(int32_t(c)) + sum);
  });
}
void single_bits(const Form& f, Calls lanes) {
  const int words = f.k / 32, rows = f.m / 8;
  uint32_t a[16][8], b[8][8];
  for (int l = 0; l < 32; l++) {
    for (int r = 0; r < f.a_words(); r++) a[l / 4 + 8 * (r % rows)][4 * (r / rows) + l % 4] = uint32_t(element(lanes[l]->a, r, 32));
    for (int r = 0; r < f.b_words(); r++) b[l / 4][4 * r + l % 4] = uint32_t(element(lanes[l]->b, r, 32));
  }
  each_d<uint32_t>(f, lanes, [&](int row, int column, uint64_t c) {
    int64_t sum = int32_t(c);
    for (int k = 0; k < words; k++) sum += __builtin_popcount(f.exclusive ? a[row][k] ^ b[column][k] : a[row][k] & b[column][k]);
    return whole(f, sum);
  });
}

/* ---- the warp ------------------------------------------------------------------------------------------------- */

// All lanes are here, each with the address of its call.
void meet(Lane* const l[32]) {
  const Call* lanes[32];
  for (int i = 0; i < 32; i++) {
    uint64_t p;
    memcpy(&p, l[i]->in, 8);
    lanes[i] = reinterpret_cast<const Call*>(uintptr_t(p));
  }
  const Call& first = *lanes[0];
  const Form f = *first.form;
  for (int i = 1; i < 32; i++) {
    const Call& c = *lanes[i];
    if (*c.form != f) stop("the lanes of a warp are at different instructions");
    if (c.selector != first.selector || c.pick_a.byte != first.pick_a.byte || c.pick_a.thread != first.pick_a.thread || c.pick_b.byte != first.pick_b.byte ||
        c.pick_b.thread != first.pick_b.thread)
      stop("mma: the lanes of a warp disagree on a selector");
  }
  if (f.four()) return four_products(f, lanes);
  if (f.a == Type::f64) return f.round == Form::rn ? doubles<rounding::rn>(f, lanes) : f.round == Form::rz ? doubles<rounding::rz>(f, lanes)
                               : f.round == Form::rm ? doubles<rounding::rd>(f, lanes) : doubles<rounding::ru>(f, lanes);
  if (f.a == Type::b1) return single_bits(f, lanes);
  if (f.d == Type::s32) return whole_numbers(f, lanes);
  floating(f, lanes);
}

}  // namespace

void fragment(const Form& f, uint32_t (*sum)[8], const uint8_t* a, const uint8_t* b, const uint8_t* scale_a, const uint8_t* scale_b) {
  struct Registers { uint32_t a[8], b[4], c[4], d[4]; } r[32] = {};
  Call calls[32];
  const Call* lanes[32];
  const int bits = f.bits(f.a), per = 32 / bits;
  for (int l = 0; l < 32; l++) {
    for (int w = 0; w < f.a_words(); w++) for (int i = 0; i < per; i++) r[l].a[w] |= (a[(l / 4 + 8 * (w % 2)) * f.k + per * (4 * (w / 2) + l % 4) + i] & ((1u << bits) - 1u)) << (bits * i);
    for (int w = 0; w < f.b_words(); w++) for (int i = 0; i < per; i++) r[l].b[w] |= (b[l / 4 * f.k + per * (4 * w + l % 4) + i] & ((1u << bits) - 1u)) << (bits * i);
    for (int i = 0; i < 4; i++) r[l].c[i] = sum[l / 4 + 8 * (i / 2)][2 * (l % 4) + i % 2];
    calls[l] = {&f, r[l].d, r[l].a, r[l].b, r[l].c};
    memcpy(&calls[l].scale_a, scale_a + 4 * (l / 4 + 8 * (l % 2)), 4), memcpy(&calls[l].scale_b, scale_b + 4 * (l / 4), 4);
    lanes[l] = &calls[l];
  }
  floating(f, lanes);
  for (int l = 0; l < 32; l++) for (int i = 0; i < 4; i++) sum[l / 4 + 8 * (i / 2)][2 * (l % 4) + i % 2] = r[l].d[i];
}

void sync(const Call& call) {
  running_lane();
  const Form& f = *call.form;
  if (f.refused) stop(f.refused);
  if (call.sparse != (f.sparse != Form::dense) || call.scaled != (f.scales != 0)) stop("mma: metadata or scales missing, or too many operands");
  const uintptr_t align = f.a == Type::f64 ? 8 : 4;
  for (const void* p : {static_cast<const void*>(call.d), call.a, call.b, call.c})
    if (!p || uintptr_t(p) % align) stop("mma needs aligned nonnull fragments");
  if (f.sparse != Form::dense) {
    const int size = f.bits(f.a), one_word = size >= 32 ? 8 : size == 16 ? 16 : 0, two_words = size >= 32 ? 16 : size == 4 ? 64 : 32;
    if (call.selector >= (f.k == one_word ? 4u : f.k == two_words ? 2u : 1u)) stop("mma.sp: a sparsity selector that the PTX ISA leaves undefined");
  }
  if (f.scales) {
    const uint32_t step = f.scales, last = 4u - step;
    if (call.pick_a.byte % step || call.pick_a.byte > last || call.pick_b.byte % step || call.pick_b.byte > last || call.pick_a.thread > 1u || call.pick_b.thread > 3u)
      stop("mma: a scale selector that the PTX ISA leaves undefined");
  }
  const uint64_t p = uint64_t(uintptr_t(&call));
  uint32_t in[2];
  memcpy(in, &p, 8);
  warp_op(meet, in, 2);
}

}  // namespace emu::mma

/* ---- ldmatrix, stmatrix and movmatrix ---------------------------------------------------------------------------- */

#include "mma_rows.h"

namespace emu::mma {
namespace {

const Rows& same(Lane* const l[32]) {
  const Rows* first = nullptr;
  for (int i = 0; i < 32; i++) {
    uint64_t p;
    memcpy(&p, l[i]->in + 4, 8);
    const Rows* f = reinterpret_cast<const Rows*>(uintptr_t(p));
    if (!first) first = f;
    else if (!(*f == *first)) stop("the lanes of a warp are at different instructions");
  }
  return *first;
}
inline void put(uint32_t* words, int byte, uint32_t v, int size) { memcpy(reinterpret_cast<char*>(words) + byte, &v, size_t(size)); }

// Element i of a row: 8 of 16 bits, or 16 of 8, 6 or 4 bits one behind the other.
uint32_t element(const uint32_t* row, Rows::Kind kind, int i) {
  if (kind == Rows::b16) return uint32_t(mma::element(row, i, 16));
  if (kind == Rows::b8) return uint32_t(mma::element(row, i, 8));
  if (kind == Rows::b6x16_p32) {
    uint64_t two;
    memcpy(&two, row + (i < 8 ? 0 : 1), 8);
    return uint32_t(two >> (6 * i - (i < 8 ? 0 : 32)) & 63u);
  }
  const uint32_t v = uint32_t(mma::element(row, i, 4));
  return kind == Rows::s4 && v > 7u ? v | 0xF0u : v;
}

}  // namespace

void rows_met(Lane* const l[32]) { same(l); }

// Lane 4g + t has two elements of 16 bits, or four of 8, of each matrix: of row g, columns 2t or 4t and on. Transposed: of column g, rows 2t or 4t and on, and with 16
// rows and columns those of column g + 8 in the next register.
void rows_loaded(Lane* const l[32]) {
  const Rows f = same(l);
  const int each = f.kind == Rows::b16 ? 2 : 4, size = 4 / each, lines = f.addresses() / f.count, halves = f.registers() / f.count;
  uint32_t out[32][4] = {};
  for (int i = 0; i < 32; i++)
    for (int matrix = 0; matrix < f.count; matrix++)
      for (int half = 0; half < halves; half++)
        for (int e = 0; e < each; e++) {
          const int across = i / 4 + 8 * half, along = each * (i % 4) + e;
          const uint32_t* row = l[lines * matrix + (f.transposed ? along : across)]->in;
          put(&out[i][halves * matrix + half], size * e, element(row, f.kind, f.transposed ? across : along), size);
        }
  for (int i = 0; i < 32; i++) memcpy(l[i]->out, out[i], 16);
}

// The same places, back into rows. A matrix of 16 x 8 has rows g and g + 8 in a register, as D of a product does, and each of its columns goes to a row in memory.
void rows_stored(Lane* const l[32]) {
  const Rows f = same(l);
  uint32_t out[32][4] = {};
  for (int i = 0; i < 32; i++)
    for (int matrix = 0; matrix < f.count; matrix++)
      for (int e = 0; e < (f.kind == Rows::b16 ? 2 : 4); e++) {
        const int g = i / 4, column = 2 * (i % 4) + e % 2, line = 8 * matrix;
        const uint32_t word = l[i]->in[matrix];
        if (f.kind == Rows::b8) put(out[line + column], g + 8 * (e / 2), word >> (8 * e), 1);
        else if (f.transposed) put(out[line + column], 2 * g, word >> (16 * e), 2);
        else put(out[line + g], 2 * column, word >> (16 * e), 2);
      }
  for (int i = 0; i < 32; i++) memcpy(l[i]->out, out[i], 16);
}

void rows_moved(Lane* const l[32]) {
  same(l);
  uint32_t out[32] = {};
  for (int i = 0; i < 32; i++)
    for (int e = 0; e < 2; e++) put(&out[i], 2 * e, l[4 * (2 * (i % 4) + e) + i / 8]->in[0] >> (16 * (i / 4 % 2)), 2);
  for (int i = 0; i < 32; i++) l[i]->out[0] = out[i];
}

}  // namespace emu::mma

/* ---- the loads and stores of mma.h ------------------------------------------------------------------------------ */

#include "wmma_tile.h"

namespace emu::wmma {
namespace {
void same_place(Lane* const l[32]) {
  for (int i = 1; i < 32; i++) {
    if (l[i]->in[3] != l[0]->in[3]) stop("the lanes of a warp are at different instructions");
    if (memcmp(l[i]->in, l[0]->in, 12)) stop("load_matrix_sync or store_matrix_sync: the lanes of a warp have different addresses or strides");
  }
}
}  // namespace

void meet_memory(const void* p, unsigned ldm, const Tile& tile, bool rows, bool store) {
  running_lane();
  const Steps by = steps(tile, rows);
  if (!p || uintptr_t(p) % unsigned(by.address)) stop("a load or a store of a matrix fragment: a GB10 refuses this address, and CUDA asks for one on 32 bytes");
  if (uint64_t(ldm) * uint64_t(tile.bits()) % (8 * uint64_t(by.stride)))
    stop(by.cut ? "a load or a store of a matrix fragment: a GB10 cuts this stride short, and CUDA asks for steps of 16 bytes"
                : "a load or a store of a matrix fragment: a GB10 refuses this stride, and CUDA asks for steps of 16 bytes");
  const bool along = tile.use == 'c' ? rows : rows == (tile.use == 'a');  // whether what lies side by side goes through N or K
  const int line = along ? (tile.use == 'c' ? tile.n : tile.k) : tile.use == 'c' ? tile.m : tile.lines();
  if (store && ldm < unsigned(line)) stop("store_matrix_sync: a stride shorter than a line");
  const uint64_t a = uint64_t(uintptr_t(p));
  uint32_t in[4] = {uint32_t(a), uint32_t(a >> 32), ldm, uint32_t(store) << 31 | uint32_t(rows) << 30 | uint32_t(tile.use - 'a') << 28 | uint32_t(tile.m) << 21 | uint32_t(tile.n) << 14 | uint32_t(tile.k == 128 ? 0 : tile.k) << 6 | uint32_t(tile.type)};
  warp_op(same_place, in, 4);
}

}  // namespace emu::wmma
