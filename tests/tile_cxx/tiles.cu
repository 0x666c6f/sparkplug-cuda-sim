// SPDX-License-Identifier: Apache-2.0
// Kernels of CUDA Tile C++, for a GB10 with nvcc --enable-tile and for the emulator (README.md).   tiles real|whole|casts|shapes|sums|products|atomics|views|functions|small OUT
#ifndef __CUDACC__
#include <cuda_builtins.h>
#endif
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_tf32.h>
#include <cuda_tile.h>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

namespace ct = cuda::tiles;
constexpr int kTile = 256, kBlocks = 16, kAll = kTile * kBlocks;
template <class T> using Line = ct::tile<T, ct::shape<kTile>>;
template <class T> __tile__ auto line(T* p) { return ct::partition_view(ct::tensor_span(p, ct::extents<unsigned, kAll>{}), ct::shape<kTile>{}); }

/* ---- launches ---- */

#ifdef __CUDACC__
void ok(cudaError_t e) {
  if (e != cudaSuccess) fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)), exit(1);
}
template <class T> struct Gpu {
  T* p;
  size_t n;
  explicit Gpu(size_t n_) : n(n_) { ok(cudaMalloc(&p, n * sizeof(T))), ok(cudaMemset(p, 0xC3, n * sizeof(T))); }
  explicit Gpu(const std::vector<T>& v) : Gpu(v.size()) { ok(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice)); }
  Gpu(const Gpu&) = delete;
  ~Gpu() { ok(cudaFree(p)); }
  std::vector<unsigned char> back() { std::vector<unsigned char> v(n * sizeof(T)); ok(cudaMemcpy(v.data(), p, v.size(), cudaMemcpyDeviceToHost)); return v; }
};
#define LAUNCH(BLOCKS, KERNEL, ...) KERNEL<<<BLOCKS>>>(__VA_ARGS__), ok(cudaGetLastError()), ok(cudaDeviceSynchronize())
#else
template <class T> struct Gpu {
  std::vector<unsigned char> v;
  T* p;
  explicit Gpu(size_t n) : v(n * sizeof(T), 0xC3), p((T*)v.data()) {}
  explicit Gpu(const std::vector<T>& from) : Gpu(from.size()) { memcpy(v.data(), from.data(), v.size()); }
  Gpu(const Gpu&) = delete;
  std::vector<unsigned char> back() { return v; }
};
#define LAUNCH(BLOCKS, KERNEL, ...) emu::run_tiles(BLOCKS, [&] { KERNEL(__VA_ARGS__); })
#endif
FILE* out;
void group(const std::string& name, const std::vector<unsigned char>& bytes) {
  char head[64] = {};
  snprintf(head, sizeof head, "%s %zu", name.c_str(), bytes.size());
  if (fwrite(head, sizeof head, 1, out) != 1 || fwrite(bytes.data(), 1, bytes.size(), out) != bytes.size()) exit(5);
}

/* ---- drawn numbers ---- */

struct Random {
  uint64_t s;
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15u);
    z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9u;
    z = (z ^ z >> 27) * 0x94D049BB133111EBu;
    return z ^ z >> 31;
  }
  unsigned below(unsigned n) { return unsigned((next() >> 32) * n >> 32); }
};
template <class T> constexpr int kMantissa = 0;
template <> constexpr int kMantissa<float> = 23;
template <> constexpr int kMantissa<double> = 52;
template <> constexpr int kMantissa<__half> = 10;
template <> constexpr int kMantissa<__nv_bfloat16> = 7;
template <class T> T with(uint64_t w) { T v; memcpy(&v, &w, sizeof v); return v; }
// `turn`: the special numbers of three vectors meet each other. `alone`: no NaN with payload beside another one, whose order tileiras picks.
template <class T> std::vector<T> numbers(Random& r, int turn) {
  std::vector<T> v(kAll);
  const int width = 8 * sizeof(T), m = kMantissa<T>;
  const uint64_t sign = 1ull << (width - 1), one = m ? 1ull << m : 1, inf = m ? (sign - 1) / one * one : sign - 1, unit = inf / 2 / one * one;
  const std::vector<uint64_t> special = m ? std::vector<uint64_t>{0, 1, one - 1, one, one + 1, unit - 1, unit, unit + 1, unit + one + one / 2, inf - 1, inf, inf + one / 2 + (turn == 0 ? 5 : 0)}
                                          : std::vector<uint64_t>{0, 1, 2, 3, 7, sign - 2, sign - 1, sign / 2, 5, 100, 127, 64};
  for (int i = 0; i < kAll; i++) {
    uint64_t w = r.next();
    const int n = i / (turn == 0 ? 1 : turn == 1 ? 24 : 7) % 24;
    if (i < 1152) w = special[n / 2] | (n % 2 ? sign : 0);
    else if (m) w = r.below(2) ? (w & (sign | (one - 1))) | (unit / one - 2 + r.below(5)) * one : w;
    else if (r.below(2)) w = r.below(300) - 150;
    if (m && turn && (w & (sign - 1)) > inf) w = unit;  // one NaN at a time
    if constexpr (std::is_same_v<T, bool>) v[i] = w >> 3 & 1; else v[i] = with<T>(w);
  }
  return v;
}
template <class T> std::vector<T> divisors(std::vector<T> v) {
  for (T& x : v) if (x == T(0) || x == T(-1)) x = T(3);
  return v;
}

/* ---- one function of three vectors ---- */

template <class F, class A, class B, class C, class R> __tile_global__ void each(const A* __restrict__ a, const B* __restrict__ b, const C* __restrict__ c, R* __restrict__ to) {
  const auto i = ct::bid().x;
  line(to).store(F::of(line(a).load(i), line(b).load(i), line(c).load(i)), i);
}
template <class F, class Out = void, class A, class B, class C> void run(const std::string& name, const std::vector<A>& a, const std::vector<B>& b, const std::vector<C>& c) {
  using R = std::conditional_t<std::is_void_v<Out>, A, Out>;
  Gpu<A> x(a);
  Gpu<B> y(b);
  Gpu<C> z(c);
  Gpu<R> to(kAll);
  LAUNCH(kBlocks, (each<F, A, B, C, R>), x.p, y.p, z.p, to.p);
  group(name, to.back());
}
#define F_(NAME, ...) struct NAME { template <class A, class B, class C> static __tile__ auto of(A a, B b, C c) { (void)a, (void)b, (void)c; return __VA_ARGS__; } }
F_(Plus, a + b); F_(Minus, a - b); F_(Times, a * b); F_(Over, a / b); F_(Fused, ct::fma(a, b, c));
F_(Larger, ct::max(a, b)); F_(Smaller, ct::min(a, b)); F_(LargerNan, ct::max(a, b, ct::propagate_nan_t{})); F_(SmallerNan, ct::min(a, b, ct::propagate_nan_t{}));
F_(Negative, -a); F_(Size, ct::abs(a)); F_(IsNan, ct::isnan(a)); F_(IsInf, ct::isinf(a));
F_(Less, a < b); F_(LessEqual, a <= b); F_(Greater, a > b); F_(GreaterEqual, a >= b); F_(Equal, a == b); F_(Unequal, a != b);
F_(Rest, a % b); F_(Up, ct::ceildiv(a, b)); F_(Down, ct::floordiv(a, b)); F_(High, ct::mulhi(a, b)); F_(Both, a & b); F_(Either, a | b); F_(One, a ^ b); F_(Not, ~a);
F_(Left, a << b); F_(Right, a >> b); F_(Promoted, +a); F_(AndAlso, a && b); F_(OrElse, a || b); F_(NotAt, !a); F_(Picked, ct::select(c, a, b));
F_(BesideNumber, ct::max((a + 3) / 2, 1 - a));
template <class M> struct By {
  F_(Plus, ct::add(a, b, M{})); F_(Minus, ct::sub(a, b, M{})); F_(Times, ct::mul(a, b, M{})); F_(Over, ct::div(a, b, M{})); F_(Fused, ct::fma(a, b, c, M{}));
};
template <class M> struct Flushed {
  using Z = ct::round_subnormals_to_zero_t;
  F_(Plus, ct::add(a, b, M{}, Z{})); F_(Minus, ct::sub(a, b, M{}, Z{})); F_(Times, ct::mul(a, b, M{}, Z{})); F_(Over, ct::div(a, b, M{}, Z{})); F_(Fused, ct::fma(a, b, c, M{}, Z{}));
};
F_(LargerZero, ct::max(a, b, ct::suppress_nan_t{}, ct::round_subnormals_to_zero_t{})); F_(SmallerZero, ct::min(a, b, ct::propagate_nan_t{}, ct::round_subnormals_to_zero_t{}));

template <class T, template <class> class How, class M> void five(const std::string& name, const std::vector<T>& a, const std::vector<T>& b, const std::vector<T>& c) {
  run<typename How<M>::Plus>(name + "/add", a, b, c), run<typename How<M>::Minus>(name + "/sub", a, b, c), run<typename How<M>::Times>(name + "/mul", a, b, c);
  run<typename How<M>::Over>(name + "/div", a, b, c), run<typename How<M>::Fused>(name + "/fma", a, b, c);
}
template <class T> void real(const std::string& name) {
  Random r{sizeof(T) + kMantissa<T>};
  std::vector<T> a = numbers<T>(r, 0), b = numbers<T>(r, 1), c = numbers<T>(r, 2);
  if constexpr (std::is_same_v<T, float>)
    for (int i = 3000; i < 3200; i++) {  // quotients and products beside the smallest normal number, and just below it before they are rounded
      const uint32_t low = i % 3 ? 0x7FFFFFu - i % 5 : r.below(1 << 23), e = 1 + r.below(100);
      a[i] = with<T>(uint64_t(i % 2) << 31 | (e + i / 2 % 2) << 23 | low), b[i] = i < 3100 ? with<T>((e + 127) << 23 | i % 7 / 3) : b[i];
      if (i >= 3100) b[i] = with<T>((128 - (e + i / 2 % 2) - i % 2 + (e < 2 ? 0 : 0)) << 23 | i % 4), c[i] = T(0);
    }
  run<Plus>(name + "/+", a, b, c), run<Minus>(name + "/-", a, b, c), run<Times>(name + "/*", a, b, c), run<Over>(name + "//", a, b, c), run<Fused>(name + "/fma", a, b, c);
  five<T, By, ct::round_ties_to_even_t>(name + "/rn", a, b, c), five<T, By, ct::round_toward_zero_t>(name + "/rz", a, b, c);
  five<T, By, ct::round_toward_negative_t>(name + "/rd", a, b, c), five<T, By, ct::round_toward_positive_t>(name + "/ru", a, b, c);
  if constexpr (std::is_same_v<T, float>) {
    five<T, Flushed, ct::round_ties_to_even_t>(name + "/ftz_rn", a, b, c), five<T, Flushed, ct::round_toward_zero_t>(name + "/ftz_rz", a, b, c);
    five<T, Flushed, ct::round_toward_negative_t>(name + "/ftz_rd", a, b, c), five<T, Flushed, ct::round_toward_positive_t>(name + "/ftz_ru", a, b, c);
    run<LargerZero>(name + "/max_ftz", a, b, c), run<SmallerZero>(name + "/min_nan_ftz", a, b, c);
  }
  run<Larger>(name + "/max", a, b, c), run<Smaller>(name + "/min", a, b, c), run<LargerNan>(name + "/max_nan", a, b, c), run<SmallerNan>(name + "/min_nan", a, b, c);
  run<Negative>(name + "/neg", a, b, c), run<Size>(name + "/abs", a, b, c), run<IsNan, bool>(name + "/isnan", a, b, c), run<IsInf, bool>(name + "/isinf", a, b, c), run<BesideNumber>(name + "/numbers", b, b, c);
  run<Less, bool>(name + "/<", a, b, c), run<LessEqual, bool>(name + "/<=", a, b, c), run<Greater, bool>(name + "/>", a, b, c), run<GreaterEqual, bool>(name + "/>=", a, b, c), run<Equal, bool>(name + "/==", a, b, c), run<Unequal, bool>(name + "/!=", a, b, c);
}
template <class T> void whole(const std::string& name) {
  Random r{sizeof(T) * 2 + std::is_signed_v<T>};
  const std::vector<T> a = numbers<T>(r, 0), b = numbers<T>(r, 1), d = divisors(b);
  std::vector<T> by = b;
  for (T& x : by) x = T(unsigned(x) % (8 * sizeof(T)));
  std::vector<char> which(kAll);
  for (char& x : which) x = r.below(3);
  run<Plus>(name + "/+", a, b, a), run<Minus>(name + "/-", a, b, a), run<Times>(name + "/*", a, b, a), run<Over>(name + "//", a, d, a), run<Rest>(name + "/%", a, d, a), run<Up>(name + "/ceildiv", a, d, a);
  run<Down>(name + "/floordiv", a, d, a), run<High>(name + "/mulhi", a, b, a), run<Larger>(name + "/max", a, b, a), run<Smaller>(name + "/min", a, b, a), run<Both>(name + "/&", a, b, a), run<Either>(name + "/|", a, b, a);
  run<One>(name + "/^", a, b, a), run<Not>(name + "/~", a, b, a), run<Left>(name + "/<<", a, by, a), run<Right>(name + "/>>", a, by, a), run<Negative>(name + "/neg", a, b, a), run<Promoted, decltype(+T())>(name + "/promoted", a, b, a);
  if constexpr (std::is_signed_v<T>) run<Size>(name + "/abs", a, b, a);
  run<Less, bool>(name + "/<", a, b, a), run<LessEqual, bool>(name + "/<=", a, b, a), run<Greater, bool>(name + "/>", a, b, a), run<GreaterEqual, bool>(name + "/>=", a, b, a), run<Equal, bool>(name + "/==", a, b, a), run<Unequal, bool>(name + "/!=", a, b, a);
  run<AndAlso, bool>(name + "/&&", a, b, a), run<OrElse, bool>(name + "/||", a, b, a), run<NotAt, bool>(name + "/!", a, b, a), run<Picked>(name + "/select", a, b, which);
}

/* ---- conversions ---- */

template <class T> struct To { F_(Cast, ct::element_cast<T>(a)); };
template <class T, class M> struct ToBy { F_(Cast, ct::element_cast<T>(a, M{})); };
#define TYPES(X) X(int8_t) X(uint8_t) X(int16_t) X(uint16_t) X(int32_t) X(uint32_t) X(int64_t) X(uint64_t) X(__half) X(__nv_bfloat16) X(float) X(double)
template <class A> void casts(const std::string& name) {
  Random r{99 + sizeof(A)};
  const std::vector<A> a = numbers<A>(r, 0);
#define X(T) run<typename To<T>::Cast, T>(name + " to " #T, a, a, a);
  TYPES(X)
#undef X
  run<typename To<bool>::Cast, bool>(name + " to bool", a, a, a);
  if constexpr (std::is_same_v<A, double>) {
    run<typename ToBy<float, ct::round_toward_zero_t>::Cast, float>(name + " to float rz", a, a, a), run<typename ToBy<float, ct::round_toward_negative_t>::Cast, float>(name + " to float rd", a, a, a);
    run<typename ToBy<float, ct::round_toward_positive_t>::Cast, float>(name + " to float ru", a, a, a);
  }
  if constexpr (kMantissa<A> > 20) run<typename ToBy<__half, ct::round_toward_zero_t>::Cast, __half>(name + " to __half rz", a, a, a), run<typename ToBy<__nv_bfloat16, ct::round_toward_zero_t>::Cast, __nv_bfloat16>(name + " to __nv_bfloat16 rz", a, a, a);
}
template <class A> void saturated(const std::string& name) {
  Random r{7 + sizeof(A)};
  std::vector<A> a = numbers<A>(r, 0);
  for (int i = 0; i < kAll / 2; i++) {  // half of them near the ends of the whole numbers
    const int bits = 7 + r.below(r.below(2) ? 3 : 58);
    const float sign = r.below(2) ? 1 : -1;  // one draw a statement: compilers order those of one expression as they like
    a[2 * i] = A(sign * __builtin_ldexpf(1 + (int(r.below(65)) - 32) * 0x1p-10f, bits));
  }
#define X(T) run<typename ToBy<T, ct::saturate_none_t>::Cast, T>(name + " to " #T " whole", a, a, a), run<typename ToBy<T, ct::saturate_finite_t>::Cast, T>(name + " to " #T " saturated", a, a, a);
  X(int8_t) X(uint8_t) X(int16_t) X(uint16_t) X(int32_t) X(uint32_t) X(int64_t) X(uint64_t)
#undef X
}
template <class A> void flags(const std::vector<bool>& from) {
  std::vector<unsigned char> bytes(from.begin(), from.end());
  Gpu<unsigned char> x(bytes);
  Gpu<A> to(kAll);
  LAUNCH(kBlocks, (each<typename To<A>::Cast, bool, bool, bool, A>), (const bool*)x.p, (const bool*)x.p, (const bool*)x.p, to.p);
  group("bool to " + std::to_string(sizeof(A)) + (kMantissa<A> ? "f" : "i") + std::to_string(kMantissa<A>), to.back());
}

/* ---- shapes, reductions and views of whole numbers ---- */

using S3 = ct::shape<4, 8, 2>;
using Box = ct::tile<int, S3>;
template <class T, class V> __tile__ void put(int* to, int& at, V v) {  // the elements one after the other
  constexpr unsigned n = ct::tile_size_v<V>;
  ct::partition_view(ct::tensor_span(to + at, ct::extents<unsigned, n>{}), ct::shape<n>{}).store(ct::reshape<ct::shape<n>>(ct::element_cast<int>(v)), 0);
  at += n;
}
#define PUT(...) put<int>(to, at, __VA_ARGS__)
__tile_global__ void shapes(const int* __restrict__ from, int* __restrict__ to) {
  using namespace ct::literals;
  int at = 0;
  const auto cube = ct::tensor_span(from, ct::extents<unsigned, 4, 8, 2>{});
  const Box x = ct::partition_view(cube, S3{}).load(0, 0, 0);
  PUT(ct::transpose(x)), PUT(ct::reshape<ct::shape<2, 32>>(x)), PUT(ct::broadcast<ct::shape<2, 4, 8, 2>>(x));
  PUT(ct::cat<0>(x, x + 1)), PUT(ct::cat<1>(x, x + 1)), PUT(ct::cat(x, x + 1, 2_ic));
  PUT(ct::extract(x, ct::shape<2, 2, 1>{}, 1, 3, 0)), PUT(ct::extract(x, ct::shape<4, 1, 2>{}, 0, 5, 0));
  PUT(ct::insert(x, ct::full<ct::tile<int, ct::shape<2, 4, 1>>>(-7), 1, 1, 1));
  PUT(ct::iota<Box>()), PUT(ct::ones<Box>() + ct::zeros<Box>()), PUT(ct::tile{{1, 2, 3, 4}}), PUT(ct::tile{{{1, 2}, {3, 4}}});
  PUT(ct::reduce_max<0>(x)), PUT(ct::reduce_max<1>(x)), PUT(ct::reduce_max(x, 2_ic)), PUT(ct::reduce_min<0>(x)), PUT(ct::reduce_min<1>(x)), PUT(ct::sum<0>(x)), PUT(ct::sum<1>(x)), PUT(ct::sum<2>(x)), PUT(ct::prod<1>(x));
  PUT(ct::reduce_bitand<1>(x)), PUT(ct::reduce_bitor<0>(x)), PUT(ct::reduce_bitxor<2>(x)), PUT(ct::all_of<2>(x)), PUT(ct::any_of<1>(x > 100));
  PUT(x + ct::extract(x, ct::shape<4, 1, 2>{}, 0, 0, 0)), PUT(x * ct::reshape<ct::shape<8, 1>>(ct::iota<ct::tile<int, ct::shape<8>>>())), PUT(ct::extract(x, ct::shape<1, 8, 1>{}, 0, 0, 0) - ct::extract(x, ct::shape<4, 1, 2>{}, 0, 0, 0));
  PUT(5 - x), PUT(x << 3), PUT(x % 7 == ct::zeros<ct::tile<int, ct::shape<1>>>());
  // Views: parts of tensors, over their ends too, by rows, by columns and with strides.
  const auto plane = ct::tensor_span(from, ct::extents(13u, 21u));
  const auto cut = ct::partition_view(plane, ct::shape<4, 8>{});
  for (int i = 0; i < 4; i++) PUT(cut.load_masked(i, 2)), PUT(cut.load_masked(ct::view_padding_zero_t{}, i, -1));
  PUT(cut.load(2, 1));
  PUT(ct::partition_view(ct::tensor_span(from, ct::extents(8u, 16u), ct::layout_left{}), ct::shape<4, 8>{}).load(1, 1));
  using Steps = ct::strides<unsigned, 40, 2>;
  PUT(ct::partition_view(ct::tensor_span(from, typename ct::layout_strided<Steps>::template mapping<ct::extents<unsigned, 8, 16>>(ct::extents<unsigned, 8, 16>{}, Steps{})), ct::shape<4, 8>{}).load(1, 0));
  PUT(ct::partition_view(ct::tensor_span(from + 3, ct::extents(4_ic, 16_ic)), ct::shape<2, 8>{}).load(1, 1));
  const auto pointers = from + ct::iota<ct::tile<int, ct::shape<16>>>() * 5;
  PUT(ct::load(pointers)), PUT(ct::load_masked(pointers, ct::iota<ct::tile<int, ct::shape<16>>>() % 3 == 0, -9)), PUT((pointers + 4) - pointers), PUT(pointers == nullptr);
  const auto target = ct::partition_view(ct::tensor_span(to + at, ct::extents(6u, 20u)), ct::shape<4, 8>{});
  const auto part = ct::extract(ct::reshape<ct::shape<4, 16>>(x), ct::shape<4, 8>{}, 0, 1);
  target.store(part, 0, 0), target.store_masked(part + 1000, 1, 2), at += 120;
  ct::store(to + at + ct::iota<ct::tile<int, ct::shape<8>>>() * 3, ct::iota<ct::tile<int, ct::shape<8>>>());
  ct::store_masked(to + at + 1 + ct::iota<ct::tile<int, ct::shape<8>>>() * 3, ct::iota<ct::tile<int, ct::shape<8>>>() + 50, ct::iota<ct::tile<int, ct::shape<8>>>() > 4);
}
template <class T, ct::view_padding P> __tile_global__ void padded(const T* __restrict__ from, T* __restrict__ to) {
  const auto cut = ct::partition_view(ct::tensor_span(from, ct::extents(kTile - 60u)), ct::shape<64>{});
  const auto put = ct::partition_view(ct::tensor_span(to, ct::extents<unsigned, 128>{}), ct::shape<64>{});
  put.store(cut.template load_masked<P>(3), 0), put.store(cut.load_masked(ct::view_padding_constant<P>{}, 9), 1);
}
__tile_global__ void places(unsigned* to) {
  const auto b = ct::bid();
  const auto n = ct::num_blocks();
  const auto one = [](unsigned v) { return ct::full<ct::tile<unsigned, ct::shape<1>>>(v); };
  const auto t = ct::cat<0>(ct::cat<0>(ct::cat<0>(one(b.x), one(b.y)), ct::cat<0>(one(b.z), one(n.x))), ct::cat<0>(ct::cat<0>(one(n.y), one(n.z)), ct::cat<0>(one(7), one(8))));
  ct::partition_view(ct::tensor_span(to, ct::extents<unsigned, 24 * 8>{}), ct::shape<8>{}).store(t, b.x + 4 * b.y + 12 * b.z);
}
template <class T, ct::view_padding... P> void paddings(const std::string& name) {
  Random r{7};
  Gpu<T> from(numbers<T>(r, 0));
  int n = 0;
  (([&] {
     Gpu<T> to(128);
     LAUNCH(1, (padded<T, P>), from.p, to.p);
     group("padding " + name + " " + std::to_string(n++), to.back());
   }()), ...);
}

/* ---- sums, products, scans and extremes along a tile of one dimension ---- */

template <class F, int N, class A, class R> __tile_global__ void along(const A* __restrict__ from, R* __restrict__ to) {
  const auto i = ct::bid().x;
  const auto r = F::of(ct::partition_view(ct::tensor_span(from, ct::extents<unsigned, kAll>{}), ct::shape<N>{}).load(i));
  constexpr unsigned n = ct::tile_size_v<std::remove_cv_t<decltype(r)>>;
  ct::partition_view(ct::tensor_span(to, ct::extents<unsigned, kAll / N * n>{}), ct::shape<n>{}).store(r, i);
}
#define A_(NAME, KEPT, ...) struct NAME { static constexpr bool kept = KEPT; template <class A> static __tile__ auto of(A a) { return __VA_ARGS__; } }
A_(Sum, false, ct::sum<0>(a)); A_(Product, false, ct::prod<0>(a)); A_(Largest, false, ct::reduce_max<0>(a)); A_(Smallest, false, ct::reduce_min<0>(a));
A_(LargestAt, false, ct::max_element<0>(a)); A_(SmallestAt, false, ct::min_element<0>(a));
A_(Sums, true, ct::partial_sum<0>(a)); A_(Products, true, ct::partial_prod<0>(a));
A_(SumsBack, true, ct::partial_sum(a, ct::integral_constant<0>{}, ct::scan_backward_t{})); A_(ProductsBack, true, ct::partial_prod(a, ct::integral_constant<0>{}, ct::scan_backward_t{}));
A_(LargestNan, false, ct::reduce_max(a, ct::integral_constant<0>{}, ct::propagate_nan_t{})); A_(SmallestNan, false, ct::reduce_min(a, ct::integral_constant<0>{}, ct::propagate_nan_t{}));
template <class... M> struct SumBy {
  A_(Sum, false, ct::sum(a, ct::integral_constant<0>{}, M{}...)); A_(Product, false, ct::prod(a, ct::integral_constant<0>{}, M{}...));
  A_(Sums, true, ct::partial_sum(a, ct::integral_constant<0>{}, M{}...)); A_(Products, true, ct::partial_prod(a, ct::integral_constant<0>{}, M{}...));
};
using Flush = ct::round_subnormals_to_zero_t;
A_(LargestZero, false, ct::reduce_max(a, ct::integral_constant<0>{}, ct::suppress_nan_t{}, Flush{})); A_(SmallestZero, false, ct::reduce_min(a, ct::integral_constant<0>{}, ct::propagate_nan_t{}, Flush{}));
A_(SumsBackBy, true, ct::partial_sum(a, ct::integral_constant<0>{}, ct::round_toward_zero_t{}, ct::subnormals_rounding_mode_constant<ct::default_subnormals_rounding_mode()>{}, ct::scan_backward_t{}));

// The first tiles of 1,024 have numbers of like size, then numbers that cancel, of all sizes, and special ones: one in 16, −0 alone, NaNs, infinities. The last ones have few values.
template <class T> std::vector<T> column(bool product) {
  Random r{sizeof(T) * 3 + kMantissa<T> + product};
  std::vector<T> v(kAll);
  const int m = kMantissa<T>;
  const uint64_t sign = 1ull << (8 * sizeof(T) - 1), one = m ? 1ull << m : 1, inf = m ? (sign - 1) / one * one : 0, unit = inf / 2 / one * one;
  for (int i = 0; i < kAll; i++) {
    uint64_t w = r.next();
    const int at = i % 1024, kind = i / 1024;
    if (!m) w = kind == 3 ? r.below(5) : w;
    else if (kind == 0) w = (w & (one - 1)) | (product ? unit - at % 2 * one : (unit + r.below(6) * one) | (w & sign));
    else if (kind == 1) w = at < 512 ? (w & (sign | (one - 1))) | (product ? unit + (int(r.below(5)) - 2) * one : r.below(3) * one) : (w & (sign | (one - 1))) | (product ? unit + (r.below(2) ? 9 : -9) * one : inf - (1 + r.below(2)) * one);
    else if (kind == 2) {
      w = (w & (sign | (one - 1))) | unit;
      if (at < 64) w = sign;
      else if (at < 128) w = at == 70 ? inf + 9 : at == 99 ? inf : w;
      else if (at < 192) w = at == 130 ? inf : at == 190 ? inf | sign : w;
      else if (at < 256) w = at % 2 ? sign : 0;
      else if (at < 512) w = at == 300 ? inf | sign : w;
      else if (at == 900 && m < 52) w = inf + one / 2 + 3;  // tileiras picks between two NaNs of FP64
    } else w = r.below(16) ? unit + r.below(4) * one / 4 : r.below(2) ? unit | sign : 0;
    v[i] = with<T>(w);
  }
  return v;
}
template <class F, int N, class T> void run_along(const std::string& name, const std::vector<T>& v) {
  using R = std::conditional_t<std::is_same_v<F, LargestAt> || std::is_same_v<F, SmallestAt>, unsigned, T>;
  Gpu<T> from(v);
  Gpu<R> to(F::kept ? kAll : kAll / N);
  LAUNCH(kAll / N, (along<F, N, T, R>), from.p, to.p);
  group(name + "/" + std::to_string(N), to.back());
}
// Along each dimension of a tile of three, with numbers whose sums are exact: the order does not show.
template <class T> __tile_global__ void cube(const T* __restrict__ from, T* __restrict__ to) {
  using S = ct::shape<8, 16, 4>;
  const auto i = ct::bid().x;
  const auto x = ct::partition_view(ct::tensor_span(from, ct::extents<unsigned, 8 * 8, 16, 4>{}), S{}).load(i, 0, 0);
  unsigned at = 0;
  const auto keep = [&](auto v) {
    constexpr unsigned n = ct::tile_size_v<decltype(v)>;
    auto view = ct::partition_view(ct::tensor_span(to + at * 8, ct::extents<unsigned, n * 8>{}), ct::shape<n>{});
    view.store(ct::reshape<ct::shape<n>>(ct::element_cast<T>(v)), i), at += n;
  };
  keep(ct::sum<0>(x)), keep(ct::sum<1>(x)), keep(ct::sum<2>(x)), keep(ct::prod<2>(x)), keep(ct::partial_sum<0>(x)), keep(ct::partial_sum<1>(x)), keep(ct::partial_sum(x, ct::integral_constant<2>{}, ct::scan_backward_t{}));
  keep(ct::reduce_max<0>(x)), keep(ct::reduce_min<1>(x)), keep(ct::max_element<0>(x)), keep(ct::max_element<1>(x)), keep(ct::min_element<2>(x));
}
template <class T> void cubes(const std::string& name) {
  Random r{11};
  std::vector<T> v(8 * 512);
  for (T& x : v) x = T(float(int(r.below(9)) - 4));
  constexpr unsigned kKept = 64 + 32 + 128 * 2 + 512 * 3 + 64 + 32 + 64 + 32 + 128;
  Gpu<T> from(v), to(8 * kKept);
  LAUNCH(8, (cube<T>), from.p, to.p);
  group(name + "/cube", to.back());
}
template <class T, int N> void lengths(const std::string& name, const std::vector<T>& v, const std::vector<T>& w) {
  run_along<Largest, N>(name + "/max", v), run_along<Smallest, N>(name + "/min", v), run_along<LargestAt, N>(name + "/max_element", v), run_along<SmallestAt, N>(name + "/min_element", v);
  run_along<Sum, N>(name + "/sum", v), run_along<Product, N>(name + "/prod", w), run_along<Sums, N>(name + "/sums", v), run_along<Products, N>(name + "/prods", w);
  run_along<SumsBack, N>(name + "/sums_back", v), run_along<ProductsBack, N>(name + "/prods_back", w);
}
template <class M, class T> void sums_by(const std::string& name, const std::vector<T>& v, const std::vector<T>& w) {
  run_along<typename M::Sum, 64>(name + "/sum", v), run_along<typename M::Product, 64>(name + "/prod", w), run_along<typename M::Sums, 64>(name + "/sums", v), run_along<typename M::Products, 64>(name + "/prods", w);
}
template <class T> void sums(const std::string& name) {
  const std::vector<T> v = column<T>(false), w = column<T>(true);
  lengths<T, 2>(name, v, w), lengths<T, 16>(name, v, w), lengths<T, 32>(name, v, w), lengths<T, 128>(name, v, w), lengths<T, 1024>(name, v, w);
  if constexpr (sizeof(T) > 1) cubes<T>(name);
  if constexpr (kMantissa<T> != 0) {
    run_along<LargestNan, 64>(name + "/max_nan", v), run_along<SmallestNan, 64>(name + "/min_nan", v), run_along<SumsBackBy, 64>(name + "/rz/sums_back", v);
    sums_by<SumBy<ct::round_ties_to_even_t>>(name + "/rn", v, w), sums_by<SumBy<ct::round_toward_zero_t>>(name + "/rz", v, w);
    sums_by<SumBy<ct::round_toward_negative_t>>(name + "/rd", v, w), sums_by<SumBy<ct::round_toward_positive_t>>(name + "/ru", v, w);
  }
  if constexpr (std::is_same_v<T, float>) {
    sums_by<SumBy<ct::round_ties_to_even_t, Flush>>(name + "/ftz_rn", v, w), sums_by<SumBy<ct::round_toward_positive_t, Flush>>(name + "/ftz_ru", v, w);
    run_along<LargestZero, 64>(name + "/max_ftz", v), run_along<SmallestZero, 64>(name + "/min_nan_ftz", v);
  }
}

/* ---- products of matrices ---- */

// WAY 0: matmul. 1: mma. 2: mma of tiles that come from flat ones, by way of an addition, and a transposed result. 3: matmul and mma of one pair of tiles in one kernel.
template <int WAY, int B, int M, int N, int K, class E, class C, class R> __tile_global__ void multiplied(const E* __restrict__ a, const E* __restrict__ b, const C* __restrict__ c, R* __restrict__ to) {
  const auto i = ct::bid().x;
  const auto flat = [&](auto* p, auto n) { return ct::partition_view(ct::tensor_span(p, ct::extents<unsigned, kBlocks * decltype(n)::value>{}), ct::shape<decltype(n)::value>{}); };
  const auto load = [&](auto* p, auto shape, auto n) { return ct::reshape<decltype(shape)>(flat(p, n).load(i)); };
  using All = ct::integral_constant<B * M * N>;
  const auto x = load(a, std::conditional_t<B == 1, ct::shape<M, K>, ct::shape<B, M, K>>{}, ct::integral_constant<B * M * K>{});
  const auto y = load(b, std::conditional_t<B == 1, ct::shape<K, N>, ct::shape<B, K, N>>{}, ct::integral_constant<B * K * N>{});
  using D = std::conditional_t<B == 1, ct::shape<M, N>, ct::shape<B, M, N>>;
  if constexpr (WAY == 0) flat(to, All{}).store(ct::reshape<ct::shape<All::value>>(ct::matmul(x, y)), i);
  if constexpr (WAY == 1) flat(to, All{}).store(ct::reshape<ct::shape<All::value>>(ct::mma(x, y, load(c, D{}, All{}))), i);
  if constexpr (WAY == 2) {
    const auto z = ct::partition_view(ct::tensor_span(c, ct::extents<unsigned, kBlocks * M, N>{}), ct::shape<M, N>{}).load(i, 0);
    ct::partition_view(ct::tensor_span(to, ct::extents<unsigned, kBlocks * N, M>{}), ct::shape<N, M>{}).store(ct::transpose(ct::mma(x * E(2.f), y * E(.5f), z)), i, 0);
  }
  if constexpr (WAY == 3) flat(to, All{}).store(ct::reshape<ct::shape<All::value>>(ct::mma(x, y, ct::element_cast<C>(ct::matmul(x, y)))), i);
}
// Numbers of like size, then of all sizes, then special ones.
template <class T> std::vector<T> matrix(Random& r, int blocks, int each, bool factor) {
  std::vector<T> v(size_t(blocks) * each);
  constexpr int m = kMantissa<T>;
  const uint64_t sign = 1ull << (8 * sizeof(T) - 1), one = m ? 1ull << m : 1, inf = m ? (sign - 1) / one * one : 0, unit = inf / 2 / one * one;
  for (size_t i = 0; i < v.size(); i++) {
    uint64_t w = r.next();
    const int block = int(i / each);
    if (m) {
      const uint64_t low = w & (sign | (one - 1));
      if (block < 4) w = low | (unit + (r.below(3 * unsigned(block) + 1)) * one);
      else if (block < 7) w = r.below(4) ? low | (unit + (int(r.below(9)) - 4 - (block == 6 ? int(unit / one) / 2 : 0)) * one) : low & sign;
      else if (block < 9) w = low | (r.below(2) ? unit : r.below(3) * one);
      else if (block < 11) w = low | (unit / one + r.below(unsigned(unit / one) / 2)) * one;
      else if (block < 13) w = r.below(factor ? 400 : 60) ? low | unit : r.below(3) == 0 ? inf + 1 + r.below(unsigned(one - 1 > 1000 ? 1000 : one - 1)) : inf | (w & sign);
      else if (block < 14) w = w & sign;
      else if (block < 15) w = r.below(3) ? w & sign : low | unit;
      if ((w & (sign - 1)) >= inf && (block < 11 || block > 12)) w = low | unit;
      if (sizeof(T) == 8 && (w & (sign - 1)) > inf) w = inf;  // tileiras picks between two NaNs of FP64
    } else if (sizeof(T) == 4 && block > 5) {  // beside the ends of 32 bits
      w = r.below(2) ? sign : sign - 1;
      const uint64_t past = uint64_t(r.below(400000)) - 200000;
      w += block > 11 ? past : 0;
    }
    else if (block > 12) w = block % 2 ? sign : sign - 1;
    v[i] = with<T>(w);
  }
  return v;
}
template <class E, class C, int M, int N, int K, int B = 1> void product(const std::string& name) {
  using R = ct::tile_element_t<ct::matmul_result_t<ct::tile<E, ct::shape<4, 4>>, ct::tile<E, ct::shape<4, 4>>>>;
  Random r{uint64_t(M * 10000 + N * 100 + K)};
  Gpu<E> a(matrix<E>(r, kBlocks, B * M * K, true)), b(matrix<E>(r, kBlocks, B * K * N, true));
  Gpu<C> c(matrix<C>(r, kBlocks, B * M * N, false)), to(size_t(kBlocks) * B * M * N);
  Gpu<R> plain(size_t(kBlocks) * B * M * N);
  const std::string shape = name + "/" + (B > 1 ? std::to_string(B) + "x" : "") + std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K);
  LAUNCH(kBlocks, (multiplied<0, B, M, N, K, E, C, R>), a.p, b.p, c.p, plain.p);
  group(shape + "/matmul", plain.back());
  LAUNCH(kBlocks, (multiplied<1, B, M, N, K, E, C, C>), a.p, b.p, c.p, to.p);
  group(shape + "/mma", to.back());
  if constexpr (B == 1 && kMantissa<E> != 0) {
    LAUNCH(kBlocks, (multiplied<2, B, M, N, K, E, C, C>), a.p, b.p, c.p, to.p);
    group(shape + "/turned", to.back());
    LAUNCH(kBlocks, (multiplied<3, B, M, N, K, E, C, C>), a.p, b.p, c.p, to.p);
    group(shape + "/both", to.back());
  }
}
template <class E, class C> void products(const std::string& name) {
  product<E, C, 1, 4, 16>(name), product<E, C, 4, 4, 4>(name), product<E, C, 8, 8, 16>(name), product<E, C, 8, 16, 8>(name), product<E, C, 16, 8, 32>(name), product<E, C, 16, 16, 16>(name), product<E, C, 32, 8, 8>(name);
  product<E, C, 8, 32, 16>(name), product<E, C, 8, 64, 16>(name), product<E, C, 128, 4, 16>(name), product<E, C, 64, 8, 32>(name), product<E, C, 32, 16, 4>(name), product<E, C, 16, 32, 8>(name);
  if constexpr (!std::is_same_v<E, float>) product<E, C, 4, 128, 16>(name), product<E, C, 32, 32, 64>(name);  // here tileiras takes other steps for FP32, by how the tiles were loaded
  product<E, C, 32, 32, 32>(name), product<E, C, 64, 64, 16>(name), product<E, C, 128, 2, 16>(name), product<E, C, 32, 16, 128>(name);
  product<E, C, 4, 4, 8, 4>(name), product<E, C, 16, 8, 16, 4>(name), product<E, C, 16, 16, 16, 2>(name), product<E, C, 16, 16, 8, 8>(name), product<E, C, 32, 32, 16, 2>(name);
}

/* ---- atomics on tiles of pointers: each block has 64 places of its own ---- */

constexpr int kPlaces = 64;
template <class F, class T> __tile_global__ void changed(T* memory, const T* __restrict__ values, T* __restrict__ before) {
  const auto i = ct::bid().x;
  using Where = ct::tile<int, ct::shape<kPlaces>>;
  const auto one = [](auto* p) { return ct::partition_view(ct::tensor_span(p, ct::extents<unsigned, kAll>{}), ct::shape<kPlaces>{}); };
  const Where n = ct::iota<Where>();
  const auto at = memory + (int(i) * kPlaces + ((n * 5 + 3) & 63));
  const auto v = one(values).load(i);
  one(before).store(F::of(at, v, n), i);
}
using Relaxed = ct::memory_order_relaxed_t;
using Ordered = ct::memory_order_acq_rel_t;
using Device = ct::thread_scope_device_t;
#define C_(NAME, ...) struct NAME { template <class P, class V, class N> static __tile__ auto of(P p, V v, N n) { (void)v; const auto odd = (n & 3) != 1; (void)odd; return __VA_ARGS__; } }
#define TWO(NAME, F) C_(NAME, ct::atomic_##F(p, v, Relaxed{}, Device{})); C_(NAME##Some, ct::select(odd, ct::atomic_##F##_masked(p, v, odd, Ordered{}), v))
TWO(Added, add); TWO(Taken, sub); TWO(Put, xchg); TWO(Anded, and); TWO(Ored, or); TWO(Xored, xor); TWO(Raised, max); TWO(Lowered, min);
C_(Exchanged, [&] { const auto now = ct::load(p); return ct::atomic_compare_exchange(p, ct::select(n % 3 == 0, now, ct::select(n % 3 == 1, -now, v)), v, Relaxed{}); }());
C_(ExchangedSome, ct::select(odd, ct::atomic_compare_exchange_masked(p, ct::load(p), v, odd, Ordered{}, Device{}), v));
C_(Loaded, ct::atomic_load(p, ct::memory_order_acquire_t{}));
C_(LoadedSome, ct::atomic_load_masked(p, odd, v, ct::memory_order_acquire_t{}, Device{}));
C_(Stored, [&] { ct::atomic_store(p, v, ct::memory_order_release_t{}); return v; }());
C_(StoredSome, [&] { ct::atomic_store_masked(p, v, odd, Relaxed{}); return v; }());
template <class F, class T> void change(const std::string& name) {
  Random r{sizeof(T) * 5 + kMantissa<T>};
  std::vector<T> memory = numbers<T>(r, 0);
  Gpu<T> to(memory), values(numbers<T>(r, 1)), before(kAll);
  LAUNCH(kAll / kPlaces, (changed<F, T>), to.p, values.p, before.p);
  group(name + " before", before.back()), group(name + " after", to.back());
}
#define CHANGE(F, NAME) change<F, T>(name + NAME), change<F##Some, T>(name + NAME "_masked")
template <class T> void atomics(const std::string& name) {
  CHANGE(Added, "/add"), CHANGE(Taken, "/sub");
  if constexpr (sizeof(T) >= 4) CHANGE(Put, "/xchg"), CHANGE(Exchanged, "/cas"), CHANGE(Loaded, "/load"), CHANGE(Stored, "/store");
  if constexpr (kMantissa<T> == 0) CHANGE(Anded, "/and"), CHANGE(Ored, "/or"), CHANGE(Xored, "/xor"), CHANGE(Raised, "/max"), CHANGE(Lowered, "/min");
}

/* ---- views with strides of their own and with places from a tile, and atomics of many blocks on one tensor ---- */

template <class T> __tile_global__ void looked(const T* from, T* to, const int* places) {
  using namespace ct::literals;
  const auto b = ct::bid().x;
  const auto table = ct::tensor_span(from, ct::extents<unsigned, ct::dynamic_extent, 10>{13u});
  unsigned at = 0;
  const auto keep = [&](auto v) {
    constexpr unsigned n = ct::tile_size_v<decltype(v)>;
    ct::partition_view(ct::tensor_span(to + b * 1024 + at, ct::extents<unsigned, n>{}), ct::shape<n>{}).store(ct::reshape<ct::shape<n>>(v), 0), at += n;
  };
  const ct::strided_view steps(table, ct::shape<4, 4>{}, ct::strides<unsigned, 3, 2>{});
  keep(steps.load(b % 3, b % 4)), keep(steps.load_masked(b, b + 1)), keep(steps.load_masked(ct::view_padding_zero_t{}, 3, 4));
  keep(steps.template atomic_load<ct::memory_order::acquire>(1, b % 4)), keep(steps.atomic_load_masked(ct::view_padding_zero_t{}, Relaxed{}, Device{}, 4, b));
  const auto chosen = ct::partition_view(ct::tensor_span(places, ct::extents<unsigned, 64>{}), ct::shape<8>{}).load(b);
  const auto wide = ct::element_cast<unsigned>(chosen);
  const ct::gather_scatter_view rows(table, ct::shape<8, 4>{}, 0_ic);
  const ct::gather_scatter_view columns(table, ct::shape<4, 8>{}, 1_ic);
  keep(rows.load(wide % 13u, b % 7)), keep(columns.load(b, wide % 10u)), keep(rows.load_masked(wide, b + 4)), keep(columns.load_masked(b + 8, wide));
  // Shapes
  const auto x = ct::partition_view(ct::tensor_span(from, ct::extents<unsigned, 64>{}), ct::shape<64>{}).load(0);
  const auto box = ct::reshape<ct::shape<4, 8, 2>>(x);
  keep(ct::permute(box, ct::dimension_map<2, 0, 1>{})), keep(ct::permute<ct::dimension_map<1, 0, 2>>(box));
  T sum = 0;
  for (int k : ct::irange(1, 20, 3)) sum = sum * T(3) + T(k);
  for (unsigned k : ct::irange(4u, 9u)) sum = sum * T(3) + T(k);
  const ct::irange<int> none(5, 5), some(-7, 12, 4);
  keep(ct::full<ct::tile<T, ct::shape<2>>>(sum + T(none.size() + 10 * some.size() + 100 * none.empty() + some.lower_bound() + some.upper_bound() + some.step())));
}
template <class T> __tile_global__ void spread(const T* from, T* to, const int* places) {
  using namespace ct::literals;
  const auto b = ct::bid().x;  // each block has a table of its own
  const auto table = ct::tensor_span(to + b * 130, ct::extents<unsigned, 13, 10>{});
  const auto x = ct::partition_view(ct::tensor_span(from, ct::extents<unsigned, 512>{}), ct::shape<32>{}).load(b);
  const auto four = ct::extract(ct::reshape<ct::shape<8, 4>>(x), ct::shape<4, 4>{}, 0, 0);
  const ct::strided_view steps(table, ct::shape<4, 4>{}, ct::strides<unsigned, 3, 2>{});
  const auto places_of = ct::element_cast<unsigned>(ct::partition_view(ct::tensor_span(places, ct::extents<unsigned, 64>{}), ct::shape<8>{}).load(b));
  const ct::gather_scatter_view rows(table, ct::shape<8, 4>{}, 0_ic);
  const ct::gather_scatter_view columns(table, ct::shape<4, 8>{}, 1_ic);
  if (b == 0) steps.store(four, 1, 3);
  if (b == 1) steps.store_masked(four, 3, 2);
  if (b == 2) steps.template atomic_store<ct::memory_order::release>(four, 1, 0);
  if (b == 3) steps.atomic_store_masked(four, Relaxed{}, 2, 4);
  if (b == 4) rows.store(ct::reshape<ct::shape<8, 4>>(x), places_of, 5);
  if (b == 5) columns.store(ct::reshape<ct::shape<4, 8>>(x), 2, places_of);
  if (b == 6) rows.store_masked(ct::reshape<ct::shape<8, 4>>(x), places_of + 5u, 8);
  if (b == 7) columns.store_masked(ct::reshape<ct::shape<4, 8>>(x), 11, places_of + 5u);
}
// 64 blocks at once on one table of 12 x 12, with whole numbers or sums that are exact.
template <class T, int OP> __tile_global__ void crowd(const T* from, T* to) {
  const auto b = ct::bid().x;
  const auto x = ct::partition_view(ct::tensor_span(from, ct::extents<unsigned, 64 * 4, 4>{}), ct::shape<4, 4>{}).load(b, 0);
  const auto table = ct::tensor_span(to, ct::extents<unsigned, 12, 12>{});
  const ct::partition_view parts(table, ct::shape<4, 4>{});
  const ct::strided_view steps(table, ct::shape<4, 4>{}, ct::strides<unsigned, 2, 3>{});
  const auto far = (ct::iota<ct::tile<int, ct::shape<4, 4>>>() * 9 + int(b)) % 144;
#define ON(NAME) parts.atomic_##NAME(x, Relaxed{}, Device{}, b % 3, b / 3 % 3), steps.atomic_##NAME##_masked(x, Relaxed{}, Device{}, b % 5, b / 5 % 5), ct::atomic_##NAME(&to[0] + far, x, Relaxed{}, Device{})
  if constexpr (OP == 0) ON(add);
  if constexpr (OP == 1) ON(sub);
  if constexpr (OP == 2) ON(and);
  if constexpr (OP == 3) ON(or);
  if constexpr (OP == 4) ON(xor);
  if constexpr (OP == 5) ON(max);
  if constexpr (OP == 6) ON(min);
}
template <class T, int OP> void crowded(const std::string& name) {
  Random r{31 + OP};
  std::vector<T> v(1024), w(144);
  for (T& x : v) x = kMantissa<T> ? T(float(int(r.below(5)) - 2)) : T(OP < 2 || OP > 4 ? r.next() : OP == 2 ? ~(1ull << r.below(64)) : 1ull << r.below(64));
  for (T& x : w) x = kMantissa<T> ? T(float(int(r.below(9)) - 4)) : T(r.next());
  Gpu<T> from(v), to(w);
  LAUNCH(64, (crowd<T, OP>), from.p, to.p);
  group(name + "/crowd " + std::to_string(OP), to.back());
}
template <class T> void views(const std::string& name) {
  Random r{17};
  std::vector<T> v(512);
  for (T& x : v) { const int n = int(r.below(200)) - 90; x = std::is_unsigned_v<T> && n < 0 ? T(0) : T(float(n)); }  // C++ has no unsigned number for one below 0, and hosts differ
  std::vector<int> places(64);
  for (int b = 0; b < 8; b++) for (int k = 0; k < 8; k++) places[8 * b + k] = (k * (b % 2 ? 3 : 5) + b) % 8 + (b == 3 ? 4 : 0);
  Gpu<T> from(v), to(8 * 1024), tables(8 * 130);
  Gpu<int> where(places);
  LAUNCH(8, (looked<T>), from.p, to.p, where.p);
  group(name + "/looked", to.back());
  LAUNCH(8, (spread<T>), from.p, tables.p, where.p);
  group(name + "/spread", tables.back());
  crowded<T, 0>(name), crowded<T, 1>(name);
  if constexpr (kMantissa<T> == 0) crowded<T, 2>(name), crowded<T, 3>(name), crowded<T, 4>(name), crowded<T, 5>(name), crowded<T, 6>(name);
}
// What an assumption says holds here: the numbers stay as they are. And elements that come together or part, bit by bit.
__tile_global__ void assumed(const int* from, int* to) {
  using namespace ct::literals;
  int at = 0;
  const auto x = ct::partition_view(ct::tensor_span(from, ct::extents<unsigned, 64>{}), ct::shape<64>{}).load(0);
  const auto n = ct::iota<ct::tile<int, ct::shape<8, 8>>>();
  PUT(ct::assume_bounded(n, 0_ic, 63_ic)), PUT(ct::assume_bounded_above<100>(n)), PUT(ct::assume_bounded_below<-1>(n)), PUT(ct::assume_divisible<4>(n * 4)), PUT(ct::assume_blocked(n / 8, ct::shape<1, 8>{}));
  PUT(ct::load(ct::assume_aligned<4>(from + n))), PUT(ct::assume_divisible_strided<8, 8, 1>(n)), PUT(ct::load(ct::assume_aligned_strided<4, 8, 1>(from + n)));
  const auto bytes = ct::repack<unsigned char, 0>(x);
  PUT(bytes), PUT(ct::repack<short, 0>(bytes)), PUT(ct::repack<int, 0>(bytes)), PUT(ct::repack<int, 1>(ct::reshape<ct::shape<2, 128>>(bytes))), PUT(ct::repack<unsigned char, 0>(ct::reshape<ct::shape<16, 4>>(x)));
  PUT(ct::element_bitcast<int>(ct::repack<float, 0>(ct::repack<unsigned long long, 0>(x))));
}

/* ---- functions of <math.h> ---- */

F_(Sine, ct::sin(a)); F_(Cosine, ct::cos(a)); F_(Tangent, ct::tan(a)); F_(HyperbolicSine, ct::sinh(a)); F_(HyperbolicCosine, ct::cosh(a)); F_(HyperbolicTangent, ct::tanh(a)); F_(Exponential, ct::exp(a)); F_(PowerOfTwo, ct::exp2(a));
F_(Logarithm, ct::log(a)); F_(LogarithmOfTwo, ct::log2(a)); F_(Root, ct::sqrt(a)); F_(InverseRoot, ct::rsqrt(a)); F_(Above, ct::ceil(a)); F_(Below, ct::floor(a)); F_(Power, ct::pow(a, b)); F_(Angle, ct::atan2(a, b)); F_(WholePower, ct::powi(a, c));
F_(FastTangent, ct::tanh(a, ct::round_approximate_t{})); F_(FastExponential, ct::exp(a, ct::round_approximate_t{})); F_(FlushedPowerOfTwo, ct::exp2(a, Flush{})); F_(FlushedInverseRoot, ct::rsqrt(a, Flush{}));
template <class... M> struct RootBy { F_(Root, ct::sqrt(a, M{}...)); F_(Over, ct::div(a, b, M{}...)); };
template <class T> void functions(const std::string& name) {
  Random r{sizeof(T) * 7 + kMantissa<T>};
  std::vector<std::vector<T>> x, y;
  std::vector<int> n(kAll);
  for (int k = 0; k < (sizeof(T) == 2 ? 17 : 8); k++) {
    x.push_back(numbers<T>(r, 0)), y.push_back(numbers<T>(r, 1 + k % 2));
    if (sizeof(T) == 2 && k < 16) for (int i = 0; i < kAll; i++) x[k][i] = with<T>(k * kAll + i);
    if (k > 3 && k < 8 && sizeof(T) > 2) for (int i = 0; i < kAll; i++) x[k][i] = T(float(int(r.below(1 << 24)) - (k < 7 ? 1 << 23 : 0)) * (k == 4 ? 0x1p-23f : k == 5 ? 0x1p-19f : k == 6 ? 0x1p-13f : 0x1p-16f));
  }
  for (int& v : n) v = r.below(4) ? int(r.below(40)) - 20 : r.below(2) ? int(r.next()) : int(r.below(3000)) - 1500;
#define FN(HOW, NAME) for (size_t k = 0; k < x.size(); k++) run<HOW>(name + NAME + std::to_string(k), x[k], y[k], n);
  FN(Root, "/sqrt") FN(Above, "/ceil") FN(Below, "/floor") FN(RootBy<ct::round_toward_zero_t>::Root, "/sqrt_rz") FN(RootBy<ct::round_toward_negative_t>::Root, "/sqrt_rd") FN(RootBy<ct::round_toward_positive_t>::Root, "/sqrt_ru")
  if constexpr (!std::is_same_v<T, double>) {
    FN(Sine, "/sin") FN(Cosine, "/cos") FN(Tangent, "/tan") FN(HyperbolicSine, "/sinh") FN(HyperbolicCosine, "/cosh") FN(HyperbolicTangent, "/tanh") FN(Exponential, "/exp") FN(PowerOfTwo, "/exp2") FN(Logarithm, "/log") FN(LogarithmOfTwo, "/log2")
    FN(InverseRoot, "/rsqrt") FN(Power, "/pow") FN(Angle, "/atan2") FN(WholePower, "/powi")
  }
  if constexpr (std::is_same_v<T, float>) {
    using Fast = ct::round_approximate_t;
    using Full = ct::round_full_t;
    using FastFlushed = RootBy<Fast, Flush>;
    using FullFlushed = RootBy<Full, Flush>;
    using NearFlushed = RootBy<ct::round_ties_to_even_t, Flush>;
    FN(FastTangent, "/tanh_fast") FN(FastExponential, "/exp_fast") FN(FlushedPowerOfTwo, "/exp2_ftz") FN(FlushedInverseRoot, "/rsqrt_ftz") FN(RootBy<Fast>::Root, "/sqrt_fast") FN(FastFlushed::Root, "/sqrt_fast_ftz")
    FN(NearFlushed::Root, "/sqrt_ftz") FN(RootBy<Fast>::Over, "/div_fast") FN(FastFlushed::Over, "/div_fast_ftz") FN(RootBy<Full>::Over, "/div_full") FN(FullFlushed::Over, "/div_full_ftz")
  }
}

/* ---- FP8, FP4 and TF32: conversions, and products ---- */

template <class E> constexpr bool kSmall = false;
template <> constexpr bool kSmall<__nv_fp8_e4m3> = true;
template <> constexpr bool kSmall<__nv_fp8_e8m0> = true;
template <> constexpr bool kSmall<__nv_fp4_e2m1> = true;
template <> constexpr bool kSmall<__nv_tf32> = true;
#define SMALL(X) X(__nv_fp8_e4m3) X(__nv_fp8_e8m0) X(__nv_fp4_e2m1) X(__nv_tf32)
// All codes of 8 and 16 bits, 32,768 numbers of the others: dense, on the ties of FP8 and FP4, and words.
template <class T> std::vector<std::vector<T>> codes() {
  Random r{41 + sizeof(T)};
  std::vector<std::vector<T>> v(sizeof(T) == 1 ? 1 : sizeof(T) == 2 ? 16 : 8, std::vector<T>(kAll));
  for (size_t k = 0; k < v.size(); k++)
    for (int i = 0; i < kAll; i++) {
      uint64_t w = k * kAll + i;
      if (sizeof(T) > 2) {
        w = r.next();
        const int kind = r.below(4);
        if (kMantissa<T> || std::is_same_v<T, __nv_tf32>) {
          float x = (kind == 1 ? float(int(r.below(1 << 24)) - (1 << 23)) * 0x1p-21f : kind == 2 ? float(int(r.below(1 << 24)) - (1 << 23)) * 0x1p-7f : float(2 * r.below(16) + 17) * 0x1p-5f);
          if (kind == 3) x *= with<float>((120 + r.below(16)) << 23);
          const double y = x;
          if (kind) std::is_same_v<T, double> ? memcpy(&w, &y, 8) : (w = 0, memcpy(&w, &x, 4));
        } else if (kind) w = kind == 1 ? uint64_t(int64_t(r.below(600)) - 300) : kind == 2 ? r.below(1 << 20) : w >> r.below(64);
      }
      v[k][i] = with<T>(w);
    }
  return v;
}
template <class A, class B, class M = void> void shorter(const std::string& name) {
  if constexpr (!std::is_same_v<A, B>) {
    const auto v = codes<A>();
    for (size_t k = 0; k < v.size(); k++)
      if constexpr (std::is_void_v<M>) run<typename To<B>::Cast, B>(name + " " + std::to_string(k), v[k], v[k], v[k]); else run<typename ToBy<B, M>::Cast, B>(name + " " + std::to_string(k), v[k], v[k], v[k]);
  }
}
template <class E> std::vector<E> factors(Random& r, size_t n, int each) {
  std::vector<E> v(n);
  for (size_t i = 0; i < n; i++) {
    uint64_t w = r.next();
    const int kind = int(i / each) % 8;
    if (std::is_same_v<E, __nv_fp8_e4m3>) w = kind == 7 ? w : (w & 0x87) | (7 - kind + r.below(2 * kind + 1)) << 3;
    if (std::is_same_v<E, __nv_fp8_e8m0>) w = kind == 7 && r.below(50) == 0 ? 255 : 127 - 6 * kind + r.below(12 * kind + 1);
    if (std::is_same_v<E, __nv_fp4_e2m1>) w &= 15;
    if (std::is_same_v<E, __nv_tf32>) w = kind == 7 && r.below(30) == 0 ? w | 0x7F800000 : (w & 0x807FFFFF) | (127 - 3 * kind + r.below(6 * kind + 1)) << 23;
    v[i] = with<E>(w);
  }
  return v;
}
template <class E, class C, int M, int N, int K> void small_product(const std::string& name) {
  using R = ct::tile_element_t<ct::matmul_result_t<ct::tile<E, ct::shape<4, 4>>, ct::tile<E, ct::shape<4, 4>>>>;
  Random r{uint64_t(M * 10000 + N * 100 + K)};
  Gpu<E> a(factors<E>(r, kBlocks * M * K, M * K)), b(factors<E>(r, kBlocks * N * K, N * K));
  Gpu<C> c(matrix<C>(r, kBlocks, M * N, false)), to(size_t(kBlocks) * M * N);
  Gpu<R> plain(size_t(kBlocks) * M * N);
  const std::string shape = name + "/" + std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K);
  LAUNCH(kBlocks, (multiplied<0, 1, M, N, K, E, C, R>), a.p, b.p, c.p, plain.p);
  group(shape + "/matmul", plain.back());
  LAUNCH(kBlocks, (multiplied<1, 1, M, N, K, E, C, C>), a.p, b.p, c.p, to.p);
  group(shape + "/mma", to.back());
}
template <int B, int M, int N, int K, int V, class E, class S> __tile_global__ void rescaled(const E* __restrict__ a, const S* __restrict__ x, const E* __restrict__ b, const S* __restrict__ y, const float* __restrict__ c, float* __restrict__ to) {
  const auto i = ct::bid().x;
  const auto load = [&](auto* p, auto rows, auto columns) {
    constexpr int R = decltype(rows)::value, C = decltype(columns)::value;
    return ct::partition_view(ct::tensor_span(p, ct::extents<unsigned, kBlocks * B, R, C>{}), ct::shape<B, R, C>{}).load(i, 0, 0);
  };
  using m = ct::integral_constant<M>;
  using n = ct::integral_constant<N>;
  using k = ct::integral_constant<K>;
  using g = ct::integral_constant<K / V>;
  ct::partition_view(ct::tensor_span(to, ct::extents<unsigned, kBlocks * B, M, N>{}), ct::shape<B, M, N>{}).store(ct::scaled_mma(load(a, m{}, k{}), load(x, m{}, g{}), load(b, k{}, n{}), load(y, g{}, n{}), load(c, m{}, n{})), i, 0, 0);
}
template <class E, class S, int V, int M, int N, int K, int B = 1> void scaled_product(const std::string& name) {
  Random r{uint64_t(M * 10000 + N * 100 + K + V)};
  Gpu<E> a(factors<E>(r, kBlocks * B * M * K, B * M * K)), b(factors<E>(r, kBlocks * B * N * K, B * N * K));
  Gpu<S> x(factors<S>(r, kBlocks * B * M * K / V, B * M * K / V)), y(factors<S>(r, kBlocks * B * N * K / V, B * N * K / V));
  Gpu<float> c(matrix<float>(r, kBlocks, B * M * N, false)), to(size_t(kBlocks) * B * M * N);
  LAUNCH(kBlocks, (rescaled<B, M, N, K, V, E, S>), a.p, x.p, b.p, y.p, c.p, to.p);
  group(name + "/" + (B > 1 ? std::to_string(B) + "x" : "") + std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K), to.back());
}
template <class E, class S, int V> void scaled_products(const std::string& name) {
  scaled_product<E, S, V, 8, 8, 32>(name), scaled_product<E, S, V, 16, 16, 64>(name), scaled_product<E, S, V, 32, 16, 32>(name), scaled_product<E, S, V, 8, 64, 64>(name), scaled_product<E, S, V, 32, 16, 64>(name);
  scaled_product<E, S, V, 64, 8, 128>(name), scaled_product<E, S, V, 32, 32, 64>(name), scaled_product<E, S, V, 16, 16, 64, 2>(name), scaled_product<E, S, V, 16, 8, 64, 2>(name);
}
template <class E, class C> void small_products(const std::string& name) {
  small_product<E, C, 8, 8, 16>(name), small_product<E, C, 16, 16, 32>(name), small_product<E, C, 32, 8, 32>(name), small_product<E, C, 16, 32, 16>(name), small_product<E, C, 32, 16, 8>(name), small_product<E, C, 64, 8, 4>(name);
  small_product<E, C, 32, 32, 64>(name), small_product<E, C, 32, 16, 128>(name), small_product<E, C, 8, 64, 16>(name);
}
template <class A> void from_small(const std::string& name) {
#define X(T) shorter<A, T>(name + " to " #T);
  SMALL(X) TYPES(X) X(bool)
#undef X
}
template <class A> void to_small(const std::string& name) {
#define X(T) shorter<A, T>(name + " to " #T);
  SMALL(X)
#undef X
}
template <class T, ct::view_padding... P> void small_paddings(const std::string& name) {
  std::vector<T> v(kAll);
  for (int i = 0; i < kAll; i++) v[i] = with<T>(sizeof(T) > 1 ? i << 13 : i % 256);
  Gpu<T> from(v);
  int n = 0;
  (([&] {
     Gpu<T> to(128);
     LAUNCH(1, (padded<T, P>), from.p, to.p);
     group("padding " + name + " " + std::to_string(n++), to.back());
   }()), ...);
}

/* ---- padded layouts, and elements of less than a byte ---- */

template <class T> __tile__ void put_bytes(unsigned char* to, int& at, T v) {  // up to 8 bits an element, one behind the other
  constexpr unsigned n = ct::tile_size_v<T>;
  ct::partition_view(ct::tensor_span(to + at, ct::extents<unsigned, n>{}), ct::shape<n>{}).store(ct::reshape<ct::shape<n>>(v), 0);
  at += n;
}
#define PUTB(...) put_bytes(to, at, __VA_ARGS__)
__tile_global__ void bits(const unsigned char* __restrict__ from, const __nv_fp4_e2m1* __restrict__ codes, unsigned char* __restrict__ to) {
  int at = 0;
  const auto bytes = ct::partition_view(ct::tensor_span(from, ct::extents<unsigned, 8, 16>{}), ct::shape<8, 16>{}).load(0, 0);
  const auto e = ct::partition_view(ct::tensor_span(codes, ct::extents<unsigned, 8, 16>{}), ct::shape<8, 16>{}).load(0, 0);
  const auto flags = bytes < static_cast<unsigned char>(77);
  const auto byte = [](auto x) { return ct::element_cast<unsigned char>(x); };
  const auto code = [](auto x) { return ct::element_bitcast<unsigned char>(ct::element_cast<__nv_fp8_e4m3>(x)); };
  PUTB(ct::repack<unsigned char, 1>(flags)), PUTB(ct::repack<unsigned char, 0>(flags));
  PUTB(ct::repack<unsigned char, 1>(ct::repack<unsigned short, 1>(flags))), PUTB(ct::repack<unsigned char, 0>(ct::repack<int, 0>(ct::reshape<ct::shape<32, 4>>(flags))));
  PUTB(ct::repack<unsigned char, 0>(ct::repack<unsigned long long, 0>(ct::reshape<ct::shape<128>>(flags))));
  PUTB(byte(ct::repack<bool, 1>(bytes))), PUTB(byte(ct::repack<bool, 0>(bytes))), PUTB(byte(ct::repack<bool, 0>(ct::repack<int, 0>(bytes)))), PUTB(byte(ct::repack<bool, 1>(flags)));
  PUTB(ct::repack<unsigned char, 1>(e)), PUTB(ct::repack<unsigned char, 0>(e)), PUTB(ct::repack<unsigned char, 0>(ct::repack<int, 0>(e))), PUTB(byte(ct::repack<bool, 1>(e)));
  PUTB(code(ct::repack<__nv_fp4_e2m1, 1>(bytes))), PUTB(code(ct::repack<__nv_fp4_e2m1, 0>(bytes))), PUTB(code(ct::repack<__nv_fp4_e2m1, 0>(ct::reshape<ct::shape<32, 4>>(flags)))), PUTB(code(ct::repack<__nv_fp4_e2m1, 1>(e)));
  PUTB(ct::element_bitcast<unsigned char>(ct::element_bitcast<__nv_fp8_e4m3>(bytes))), PUTB(code(ct::element_bitcast<__nv_fp4_e2m1>(e))), PUTB(byte(ct::element_bitcast<bool>(flags)));
  const auto odd = ct::element_bitcast<bool>(bytes & static_cast<unsigned char>(1));
  PUTB(byte(odd)), PUTB(ct::element_bitcast<unsigned char>(flags)), PUTB(ct::element_bitcast<unsigned char>(odd)), PUTB(ct::repack<unsigned char, 1>(odd)), PUTB(byte(!odd)), PUTB(ct::select(odd, bytes, ct::zeros<decltype(bytes)>()));
}
constexpr int kBits = 16 + 16 + 16 + 16 + 16 + 1024 + 1024 + 1024 + 128 + 64 + 64 + 64 + 512 + 256 + 256 + 32 + 128 + 128 + 128 + 128 + 3 * 128 + 16 + 2 * 128;
template <class M> __tile__ void around(const int* from, int* to, M m) {  // tiles inside and over the edge out of one layout and into the same
  const auto x = ct::partition_view(ct::tensor_span(from, m), ct::shape<2, 4>{});
  const auto y = ct::partition_view(ct::tensor_span(to, m), ct::shape<2, 4>{});
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 2; j++) y.store_masked(x.load_masked(2 - i, 1 - j) * 3 + i, i, j);
}
template <int WAY> __tile_global__ void layouts(const int* __restrict__ from, int* __restrict__ to, int n) {
  using E = ct::extents<unsigned, 5, 7>;
  using namespace ct::literals;
  if constexpr (WAY == 0) around(from, to, ct::layout_right_padded_mapping(E{}, 16_ic));
  if constexpr (WAY == 1) around(from, to, ct::layout_right_padded_mapping(E{}, n));
  if constexpr (WAY == 2) around(from, to, ct::layout_left_padded_mapping(E{}, 8_ic));
  if constexpr (WAY == 3) around(from, to, ct::layout_left_padded_mapping(ct::extents(5, 7_ic), n));
  if constexpr (WAY == 4) around(from, to, typename ct::layout_right_padded<4>::template mapping<E>(E{}, 4));
  if constexpr (WAY == 5) around(from, to, ct::layout_left_padded<ct::dynamic_extent>::mapping<E>(E{}, n + 1));
}
template <int... W> void in_layouts(std::integer_sequence<int, W...>) {
  std::vector<int> v(512);
  Random r{12};
  for (int& x : v) x = int(r.below(10000));
  Gpu<int> from(v);
  (([&] {
     Gpu<int> to(512);
     LAUNCH(1, layouts<W>, from.p, to.p, 3);
     group("layout " + std::to_string(W), to.back());
   }()), ...);
}

int main(int argc, char** argv) {
  if (argc != 3 || !(out = fopen(argv[2], "wb"))) return 2;
#ifndef __CUDACC__
  alignas(128) static unsigned char region[4096];
  emu::shared_region(region, sizeof region);
#endif
  const std::string part = argv[1];
  // The emulator compiles one part at a time.
#if !defined(PART) || PART == 0
  if (part == "real") return real<float>("f32"), real<double>("f64"), real<__half>("f16"), real<__nv_bfloat16>("bf16"), fclose(out) ? 5 : 0;
#endif
#if !defined(PART) || PART == 1
  if (part == "whole") {
#define X(T) if constexpr (kMantissa<T> == 0) whole<T>(#T);
    X(int8_t) X(uint8_t) X(int16_t) X(uint16_t) X(int32_t) X(uint32_t) X(int64_t) X(uint64_t)
#undef X
    return fclose(out) ? 5 : 0;
  }
#endif
#if !defined(PART) || PART == 2
  if (part == "casts") {
#define X(T) casts<T>(#T);
    TYPES(X)
#undef X
    saturated<__half>("__half"), saturated<__nv_bfloat16>("__nv_bfloat16"), saturated<float>("float"), saturated<double>("double");
    std::vector<bool> b(kAll);
    for (int i = 0; i < kAll; i++) b[i] = i * 7 / 3 & 1;
#define X(T) flags<T>(b);
    TYPES(X)
#undef X
    return fclose(out) ? 5 : 0;
  }
#endif
#if !defined(PART) || PART == 3
  if (part == "shapes") {
    std::vector<int> v(2048);
    Random r{3};
    for (int& x : v) x = int(r.below(400)) - 100;
    Gpu<int> from(v), to(4096);
    LAUNCH(1, shapes, from.p, to.p);
    group("shapes", to.back());
    Gpu<unsigned> where(24 * 8);
    LAUNCH(dim3(4, 3, 2), places, where.p);
    group("bid", where.back());
    using enum ct::view_padding;
    paddings<float, zero, negative_zero, positive_inf, negative_inf, nan>("f32"), paddings<double, zero, negative_zero, positive_inf, negative_inf, nan>("f64");
    paddings<__half, zero, negative_zero, positive_inf, negative_inf, nan>("f16"), paddings<__nv_bfloat16, zero, negative_zero, positive_inf, negative_inf, nan>("bf16"), paddings<int64_t, zero>("s64");
    return fclose(out) ? 5 : 0;
  }
#endif
#if !defined(PART) || PART == 4
  if (part == "sums") return sums<float>("f32"), sums<double>("f64"), sums<__half>("f16"), sums<__nv_bfloat16>("bf16"), sums<int>("s32"), sums<uint8_t>("u8"), sums<int64_t>("s64"), fclose(out) ? 5 : 0;
#endif
#if !defined(PART) || PART == 5
  if (part == "products") {
    products<float, float>("f32"), products<double, double>("f64"), products<__half, __half>("f16"), products<__half, float>("f16 to f32"), products<__nv_bfloat16, float>("bf16");
    products<int8_t, int>("s8"), products<uint8_t, int>("u8");
    return fclose(out) ? 5 : 0;
  }
#endif
#if !defined(PART) || PART == 6
  if (part == "atomics") {
    atomics<int>("s32"), atomics<unsigned>("u32"), atomics<long long>("s64"), atomics<unsigned long long>("u64"), atomics<float>("f32"), atomics<double>("f64"), atomics<__half>("f16"), atomics<__nv_bfloat16>("bf16");
    return fclose(out) ? 5 : 0;
  }
#endif
#if !defined(PART) || PART == 7
  if (part == "views") {
    views<int>("s32"), views<unsigned>("u32"), views<long long>("s64"), views<unsigned long long>("u64"), views<float>("f32"), views<double>("f64"), views<__half>("f16"), views<__nv_bfloat16>("bf16");
    std::vector<int> v(64);
    Random r{23};
    for (int& x : v) x = int(r.next());
    Gpu<int> from(v), to(4096);
    LAUNCH(1, assumed, from.p, to.p);
    group("assumed", to.back());
    return fclose(out) ? 5 : 0;
  }
#endif
#if !defined(PART) || PART == 8
  if (part == "functions") return functions<float>("f32"), functions<double>("f64"), functions<__half>("f16"), functions<__nv_bfloat16>("bf16"), fclose(out) ? 5 : 0;
#endif
#if !defined(PART) || PART == 9
  if (part == "small") {
#define X(T) from_small<T>(#T);
    SMALL(X)
#undef X
#define X(T) to_small<T>(#T);
    TYPES(X)
#undef X
    using Zero = ct::round_toward_zero_t;
    using Up = ct::round_toward_positive_t;
    using Away = ct::round_ties_to_away_t;
    shorter<float, __nv_fp8_e8m0, Zero>("float to e8m0 rz"), shorter<float, __nv_fp8_e8m0, Up>("float to e8m0 ru"), shorter<double, __nv_fp8_e8m0, Zero>("double to e8m0 rz"), shorter<__nv_bfloat16, __nv_fp8_e8m0, Zero>("bf16 to e8m0 rz");
    shorter<float, __nv_tf32, Zero>("float to tf32 rz"), shorter<float, __nv_tf32, Away>("float to tf32 rna"), shorter<double, __nv_tf32, Zero>("double to tf32 rz");
    using enum ct::view_padding;
    small_paddings<__nv_fp8_e4m3, zero, negative_zero, nan>("e4m3"), small_paddings<__nv_fp8_e8m0, nan>("e8m0"), small_paddings<__nv_fp4_e2m1, zero>("e2m1"), small_paddings<__nv_tf32, zero, negative_zero, positive_inf, negative_inf, nan>("tf32");
    small_products<__nv_fp8_e4m3, __half>("e4m3 to f16"), small_products<__nv_fp8_e4m3, float>("e4m3 to f32"), small_products<__nv_tf32, float>("tf32");
    scaled_products<__nv_fp8_e4m3, __nv_fp8_e8m0, 32>("e4m3 by e8m0"), scaled_products<__nv_fp4_e2m1, __nv_fp8_e8m0, 32>("e2m1 by e8m0 of 32"), scaled_products<__nv_fp4_e2m1, __nv_fp8_e8m0, 16>("e2m1 by e8m0 of 16");
    scaled_products<__nv_fp4_e2m1, __nv_fp8_e4m3, 16>("e2m1 by e4m3");
    return fclose(out) ? 5 : 0;
  }
#endif
#if !defined(PART) || PART == 10
  if (part == "layouts") {
    std::vector<unsigned char> v(128);
    std::vector<__nv_fp4_e2m1> e(128);
    Random r{5};
    for (int i = 0; i < 128; i++) v[i] = r.below(256), e[i] = with<__nv_fp4_e2m1>(r.below(16));
    Gpu<unsigned char> from(v), to(kBits);
    Gpu<__nv_fp4_e2m1> codes(e);
    LAUNCH(1, bits, from.p, codes.p, to.p);
    group("bits", to.back());
    in_layouts(std::make_integer_sequence<int, 6>{});
    return fclose(out) ? 5 : 0;
  }
#endif
  return 3;
}
