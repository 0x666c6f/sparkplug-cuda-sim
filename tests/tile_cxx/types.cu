// SPDX-License-Identifier: Apache-2.0
// Which types and shapes go together, and what comes out. The answers of CUDA's own header are in types.txt, and this file prints those of the header that it is compiled with.
#ifndef __CUDACC__
#include <cuda_builtins.h>
#endif
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_tf32.h>
#include <cuda_tile.h>
#include <cstdint>
#include <cstdio>
#include <type_traits>
#include <utility>
namespace ct = cuda::tiles;

template <class T> constexpr const char* kName = "?";
#define TYPES(X) X(bool) X(char) X(signed char) X(unsigned char) X(short) X(unsigned short) X(int) X(unsigned int) X(long) X(unsigned long) X(long long) X(unsigned long long) X(__half) X(__nv_bfloat16) X(__nv_fp8_e4m3) X(__nv_fp8_e8m0) X(__nv_fp4_e2m1) X(__nv_tf32) X(float) X(double)
#define X(T) template <> constexpr const char* kName<T> = #T;
TYPES(X)
#undef X
template <class E> using Four = ct::tile<E, ct::shape<4>>;
template <class T> void element() { printf("%s%s", kName<ct::tile_element_t<T>>, ct::scalar<T> ? "" : "[]"); }

template <class A, class B> void pair() {
  using TA = Four<A>;
  using TB = Four<B>;
  printf("%s, %s:", kName<A>, kName<B>);
  if constexpr (ct::arithmetic_tile_convertible<TA, TB>) printf(" "), element<ct::arithmetic_tile_conversion_t<TA, TB>>(); else printf(" -");
  if constexpr (ct::arithmetic_tile_convertible<TA, B>) printf(" "), element<ct::arithmetic_tile_conversion_t<TA, B>>(); else printf(" -");
  if constexpr (ct::arithmetic_tile_convertible<A, B>) printf(" "), element<ct::arithmetic_tile_conversion_t<A, B>>(); else printf(" -");
  if constexpr (ct::arithmetic_tile_comparable<TA, TB>) printf(" "), element<ct::arithmetic_tile_comparison_t<TA, TB>>(); else printf(" -");
  if constexpr (ct::arithmetic_tile_comparable<TA, B>) printf(" "), element<ct::arithmetic_tile_comparison_t<TA, B>>(); else printf(" -");
  printf(" %d%d%d%d\n", ct::tile_convertible_to<TA, TB>, ct::non_narrowing_tile_convertible_to<TA, TB>, std::is_convertible_v<TA, TB>, ct::non_narrowing_scalar_convertible_to<A, B>);
}
template <class A> void row() {
#define X(B) pair<A, B>();
  TYPES(X)
#undef X
}
template <class S> void show() {
  printf("<");
  for (size_t i = 0; i < S::rank(); ++i) printf("%s%zu", i ? "," : "", S::static_extent(i));
  printf(">");
}
template <class S, class T> void shapes() {
  show<S>(), show<T>();
  printf(" %d %d %d ", ct::shape_broadcast_compatible<S, T>, ct::shape_broadcastable_to<S, T>, ct::extractable_from<S, ct::tile<int, T>>);
  if constexpr (ct::shape_broadcast_compatible<S, T>) show<ct::shape_broadcast_t<S, T>>();
  puts("");
}
template <class S> void against() {
  shapes<S, ct::shape<>>(), shapes<S, ct::shape<1>>(), shapes<S, ct::shape<8>>(), shapes<S, ct::shape<4, 8>>(), shapes<S, ct::shape<4, 1>>(), shapes<S, ct::shape<2, 4, 8>>(), shapes<S, ct::shape<2, 1, 8>>(), shapes<S, ct::shape<8, 8, 8, 8>>();
}
// Whether element_bitcast and repack take a tile of A to B, and how long a line of 8 then is. With what rounding element_cast does.
template <class T, class B, ct::rounding_mode M> void by() { printf("%d", requires(T x) { ct::element_cast<B>(x, ct::rounding_mode_constant<M>{}); }); }
template <class A, class B> void words() {
  using T = ct::tile<A, ct::shape<4, 8>>;
  constexpr bool same = requires(T x) { ct::element_bitcast<B>(x); };
  printf(" %d", same);
  if constexpr (requires(T x) { ct::repack<B, 1>(x); }) show<ct::tile_shape_t<decltype(ct::repack<B, 1>(std::declval<T>()))>>();
  using enum ct::rounding_mode;
  by<T, B, round_ties_to_even>(), by<T, B, round_toward_zero>(), by<T, B, round_toward_negative>(), by<T, B, round_toward_positive>(), by<T, B, round_ties_to_away>(), by<T, B, round_approximate>(), by<T, B, round_full>();
  printf("%d", requires(T x) { ct::element_cast<B>(x, ct::saturate_finite_t{}); });
}
template <class A> void turned() {
  printf("%s:", kName<A>);
#define X(B) words<A, B>();
  TYPES(X)
#undef X
  printf(" | %d%d%d%d\n", ct::restricted_floating_point_tile<Four<A>>, ct::restricted_floating_point_scalar<A>, ct::basic_floating_point_scalar<A>, ct::storeable_tensor_span<ct::tensor_span<const A, ct::extents<int, 4>>>);
}
template <class M> void laid(M m) {
  printf("%d%d", ct::layout_mapping<M>, ct::tensor_span_like<decltype(ct::tensor_span((int*)nullptr, m))>);
  for (unsigned i = 0; i < M::extents_type::rank(); ++i) printf(" %zd %u", ptrdiff_t(M::static_stride(i)), unsigned(m.stride(i)));
  puts("");
}
int main() {
#define X(A) row<A>();
  TYPES(X)
#undef X
#define X(A) turned<A>();
  TYPES(X)
#undef X
  against<ct::shape<>>(), against<ct::shape<1>>(), against<ct::shape<8>>(), against<ct::shape<4>>(), against<ct::shape<4, 8>>(), against<ct::shape<4, 1>>(), against<ct::shape<1, 8>>(), against<ct::shape<2, 4, 8>>(), against<ct::shape<1, 1, 1, 1>>();
  printf("%d%d%d%d%d\n", ct::tile_shape<ct::shape<3>>, ct::tile_shape<ct::shape<4096, 4096>>, ct::tile_shape<ct::shape<4096, 8192>>, ct::tile_shape<ct::extents<int, 4>>, ct::tile_shape<ct::shape<>>);
  using namespace ct::literals;
  const auto e = ct::extents(3_ic, 5u, 7);
  laid(ct::layout_right_mapping(e)), laid(ct::layout_left_mapping(e)), laid(ct::layout_right_padded_mapping(e, 4_ic)), laid(ct::layout_right_padded_mapping(e, 4)), laid(ct::layout_left_padded_mapping(e, 4_ic));
  laid(ct::layout_left_padded_mapping(e, 5)), laid(ct::layout_right_padded_mapping(ct::extents<int, 3, 5>{}, 4_ic)), laid(ct::layout_left_padded_mapping(ct::extents<int, 3>{}, 8)), laid(typename ct::layout_right_padded<8>::mapping<ct::extents<unsigned, 8, 16>>({}, 8));
  printf("%d%d%d\n", ct::accessor_policy<ct::default_accessor<int>>, ct::accessor_policy<int>, ct::storeable_tensor_span<ct::tensor_span<int, ct::extents<int, 4>>>);
  printf("%zu %zu %zu %d %u %u %u\n", e.rank(), e.rank_dynamic(), e.static_extent(0), e.static_extent(1) == ct::dynamic_extent, e.extent(0), e.extent(1), e.extent(2));
  const ct::layout_left::mapping<std::remove_cv_t<decltype(e)>> left(e);
  const ct::layout_right::mapping<std::remove_cv_t<decltype(e)>> right(e);
  for (int i = 0; i < 3; i++) printf("%u %u %zd %zd\n", left.stride(i), right.stride(i), ptrdiff_t(left.static_stride(i)), ptrdiff_t(right.static_stride(i)));
  printf("%d %d %d %d\n", (12_ic / 5_ic)(), (7_ic << 2_ic)(), (-3_ic)(), (~3_ic)());
  printf("%d %d\n", std::is_same_v<ct::tile_transpose_t<ct::tile<int, ct::shape<2, 4, 8>>>, ct::tile<int, ct::shape<4, 2, 8>>>, std::is_same_v<ct::reduction_result_t<ct::tile<int, ct::shape<2, 4, 8>>, 1>, ct::tile<int, ct::shape<2, 1, 8>>>);
}
