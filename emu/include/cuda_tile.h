// SPDX-License-Identifier: Apache-2.0
// In place of the toolkit's cuda_tile.h: CUDA Tile C++, kernels that work on whole tiles. Outside API 1. C++20.
// Launch with emu::run_tiles. docs/TILE_CXX.md says what is there, and tests/tile_cxx has the evidence. Each operator rounds: a product and a sum
// in one expression are not fused, which tileiras does. Write fma where the bits matter.
#ifndef __CUDA_TILE__
#define __CUDA_TILE__
#ifndef __cpp_concepts
#error "cuda_tile.h needs C++20: compile with -std=c++20"
#endif
#if !defined(CUDA_EMU_ENABLE_HALF_CLASSES) && !defined(CUDA_EMU_NVCC)  // __half would be a plain struct, and __half(1.5f) in C++20 the number with the word 1
#error "cuda_tile.h needs CUDA's FP16 classes: define CUDA_EMU_ENABLE_HALF_CLASSES for the whole build"
#endif

#include <array>
#include <concepts>
#include <stddef.h>
#include <stdint.h>
#include <limits>
#include <memory>
#include <tuple>
#include <type_traits>
#include <utility>

#include "../atomics.h"
#include "../half.h"
#include "../mma_sum.h"
#include "../mma_sync.h"
#include "../rounding.h"
#include "../tile_math.h"
#include "cuda_bf16.h"
#include "cuda_fp4.h"
#include "cuda_fp8.h"
#include "cuda_tf32.h"

#ifndef __tile__
#define __tile__
#define __tile_global__
#define __tile_builtin__
#endif
#define __applicable_tile_hints__(...)

namespace cuda::tiles {
using std::size_t;
using std::ptrdiff_t;
template <class T, class U> concept same_as = std::is_same_v<T, U>;
template <class T> concept integral = std::is_integral_v<std::remove_cv_t<T>>;

/* ---- numbers that are types ---- */

template <integral auto Value>
struct integral_constant {
  using type = integral_constant;
  using value_type = decltype(Value);
  static constexpr value_type value = Value;
  constexpr operator value_type() const noexcept { return Value; }
  constexpr value_type operator()() const noexcept { return Value; }
};
namespace detail {
template <char... Digits> consteval auto literal() {
  unsigned long long v = 0;
  for (const char c : {Digits...})
    if (c != '\'') v = v * 10 + unsigned(c - '0');
  return v;
}
}  // namespace detail
namespace literals {
template <char... Digits> constexpr auto operator""_ic() noexcept {
  constexpr unsigned long long v = detail::literal<Digits...>();
  if constexpr (v <= std::numeric_limits<int>::max()) return integral_constant<int(v)>{};
  else if constexpr (v <= std::numeric_limits<long>::max()) return integral_constant<long(v)>{};
  else return integral_constant<(long long)(v)>{};
}
}  // namespace literals
#define CUDA_EMU_TILE_CONSTANT(OP) \
  template <auto X, auto Y> constexpr integral_constant<(X OP Y)> operator OP(integral_constant<X>, integral_constant<Y>) noexcept { return {}; }
CUDA_EMU_TILE_CONSTANT(+) CUDA_EMU_TILE_CONSTANT(-) CUDA_EMU_TILE_CONSTANT(*) CUDA_EMU_TILE_CONSTANT(/) CUDA_EMU_TILE_CONSTANT(%)
CUDA_EMU_TILE_CONSTANT(&) CUDA_EMU_TILE_CONSTANT(|) CUDA_EMU_TILE_CONSTANT(^) CUDA_EMU_TILE_CONSTANT(<<) CUDA_EMU_TILE_CONSTANT(>>)
#undef CUDA_EMU_TILE_CONSTANT
template <auto X> constexpr integral_constant<~X> operator~(integral_constant<X>) noexcept { return {}; }
template <auto X> constexpr integral_constant<+X> operator+(integral_constant<X>) noexcept { return {}; }
template <auto X> constexpr integral_constant<-X> operator-(integral_constant<X>) noexcept { return {}; }

/* ---- extents, strides and offsets: each number in the type or in the object ---- */

enum __dynamic_extent_type : size_t { dynamic_extent = static_cast<size_t>(-1) };
enum __dynamic_stride_type : size_t { dynamic_stride = static_cast<size_t>(-1) };
enum __dynamic_offset_type : ptrdiff_t { dynamic_offset = std::numeric_limits<ptrdiff_t>::min() };
namespace detail {
template <class Index, class Each, Each Dynamic, Each... Values>
class Numbers {
 protected:
  static constexpr size_t kRank = sizeof...(Values), kOpen = (size_t(Values == Dynamic) + ... + 0);
  static constexpr Each fixed(size_t i) noexcept {
    const Each all[] = {Values..., Each()};
    return all[i];
  }
  Index open[kOpen ? kOpen : 1] = {};
  constexpr Numbers() = default;
  template <class... Given>
  constexpr explicit Numbers(std::in_place_t, Given... given) noexcept {
    const Index all[] = {Index(given)..., Index()};
    if constexpr (sizeof...(Given) == kOpen) {
      for (size_t i = 0; i < kOpen; ++i) open[i] = all[i];
    } else {
      for (size_t i = 0, n = 0; i < kRank; ++i)
        if (fixed(i) == Dynamic) open[n++] = all[i];
    }
  }
  constexpr Index number(size_t i) const noexcept {
    if (fixed(i) != Dynamic) return Index(fixed(i));
    size_t n = 0;
    for (size_t k = 0; k < i; ++k) n += fixed(k) == Dynamic;
    return open[n];
  }
};
template <class Index, size_t Rank, size_t Open, class... Given>
concept given = (std::is_convertible_v<Given, Index> && ...) && sizeof...(Given) != 0 && (sizeof...(Given) == Open || sizeof...(Given) == Rank);
template <class T, auto Dynamic> inline constexpr auto fixed_or = Dynamic;
template <integral auto V, auto Dynamic> inline constexpr auto fixed_or<integral_constant<V>, Dynamic> = decltype(Dynamic)(V);
template <size_t V> struct same_size;
}  // namespace detail
#define CUDA_EMU_TILE_NUMBERS(NAME, ONE, EACH, DYNAMIC, INDEX)                                                                                  \
  template <integral Index, EACH... Values>                                                                                                      \
  struct NAME : private detail::Numbers<Index, EACH, DYNAMIC, Values...> {                                                                       \
   private:                                                                                                                                      \
    using Base = detail::Numbers<Index, EACH, DYNAMIC, Values...>;                                                                               \
                                                                                                                                                 \
   public:                                                                                                                                       \
    using ONE##_type = Index;                                                                                                                    \
    using rank_type = size_t;                                                                                                                    \
    static constexpr rank_type rank() noexcept { return Base::kRank; }                                                                           \
    static constexpr rank_type rank_dynamic() noexcept { return Base::kOpen; }                                                                   \
    static constexpr EACH static_##INDEX(rank_type i) noexcept { return Base::fixed(i); }                                                        \
    constexpr Index INDEX(rank_type i) const noexcept { return Base::number(i); }                                                                \
    constexpr NAME() = default;                                                                                                                  \
    template <class... Given>                                                                                                                    \
      requires detail::given<Index, sizeof...(Values), Base::kOpen, Given...>                                                                    \
    constexpr explicit NAME(Given... given) noexcept : Base(std::in_place, given...) {}                                                          \
  };
CUDA_EMU_TILE_NUMBERS(extents, index, size_t, dynamic_extent, extent)
CUDA_EMU_TILE_NUMBERS(strides, stride, size_t, dynamic_stride, stride)
CUDA_EMU_TILE_NUMBERS(offsets, offset, ptrdiff_t, dynamic_offset, offset)
#undef CUDA_EMU_TILE_NUMBERS
template <class... T> extents(T...) -> extents<uint32_t, size_t(detail::fixed_or<std::remove_cv_t<T>, dynamic_extent>)...>;
template <class... T> strides(T...) -> strides<uint32_t, size_t(detail::fixed_or<std::remove_cv_t<T>, dynamic_stride>)...>;
template <class... T> offsets(T...) -> offsets<int32_t, ptrdiff_t(detail::fixed_or<std::remove_cv_t<T>, dynamic_offset>)...>;
namespace detail {
template <class T> inline constexpr bool is_extents = false;
template <class I, size_t... E> inline constexpr bool is_extents<extents<I, E...>> = true;
template <class T> inline constexpr bool is_strides = false;
template <class I, size_t... E> inline constexpr bool is_strides<strides<I, E...>> = true;
template <class T> inline constexpr bool is_offsets = false;
template <class I, ptrdiff_t... E> inline constexpr bool is_offsets<offsets<I, E...>> = true;
}  // namespace detail
template <class T> concept extents_like = detail::is_extents<std::remove_cv_t<T>>;
template <class T> concept strides_like = detail::is_strides<std::remove_cv_t<T>>;
template <class T> concept offsets_like = detail::is_offsets<std::remove_cv_t<T>>;
template <class T> concept shape_like = extents_like<T> && std::remove_cv_t<T>::rank_dynamic() == 0;
#define CUDA_EMU_TILE_EQUAL(LIKE, NAME)                              \
  template <LIKE L, LIKE R>                                          \
  constexpr bool operator==(const L& l, const R& r) noexcept {       \
    if (L::rank() != R::rank()) return false;                        \
    for (size_t i = 0; i < L::rank(); ++i)                           \
      if (l.NAME(i) != r.NAME(i)) return false;                      \
    return true;                                                     \
  }
CUDA_EMU_TILE_EQUAL(extents_like, extent) CUDA_EMU_TILE_EQUAL(strides_like, stride) CUDA_EMU_TILE_EQUAL(offsets_like, offset)
#undef CUDA_EMU_TILE_EQUAL

template <size_t... N> using shape = extents<uint32_t, N...>;
namespace detail {
template <class S> consteval size_t size() {
  size_t n = 1;
  for (size_t i = 0; i < S::rank(); ++i) n *= S::static_extent(i);
  return n;
}
template <class S> consteval bool fits_a_tile() {
  if (!std::is_same_v<typename S::index_type, uint32_t>) return false;
  size_t n = 1;
  for (size_t i = 0; i < S::rank(); ++i) {
    const size_t e = S::static_extent(i);
    if (!e || e & (e - 1) || e > 16777216) return false;
    n *= e;
    if (n > 16777216) return false;
  }
  return true;
}
template <class T, class U> consteval bool same_shape() {
  if (T::rank() != U::rank()) return false;
  for (size_t i = 0; i < T::rank(); ++i)
    if (T::static_extent(i) != U::static_extent(i)) return false;
  return true;
}
// The extents of the smaller rank stand at the end.
template <class S> consteval size_t from_end(size_t i) { return i < S::rank() ? S::static_extent(S::rank() - 1 - i) : 1; }
template <class T, class U> consteval bool meets() {
  for (size_t i = 0; i < T::rank() && i < U::rank(); ++i)
    if (from_end<T>(i) != from_end<U>(i) && from_end<T>(i) != 1 && from_end<U>(i) != 1) return false;
  return true;
}
template <class T, class U> consteval bool grows_to() {
  if (T::rank() > U::rank()) return false;
  for (size_t i = 0; i < T::rank(); ++i)
    if (from_end<T>(i) != from_end<U>(i) && from_end<T>(i) != 1) return false;
  return true;
}
template <class T, class U, class I = std::make_index_sequence<(T::rank() > U::rank() ? T::rank() : U::rank())>> struct Common;
template <class T, class U, size_t... I>
struct Common<T, U, std::index_sequence<I...>> {
  static consteval size_t extent(size_t i) { return from_end<T>(i) == 1 ? from_end<U>(i) : from_end<T>(i); }
  using type = shape<extent(sizeof...(I) - 1 - I)...>;
};
}  // namespace detail
template <class T, class U> concept same_shape = shape_like<T> && shape_like<U> && detail::same_shape<std::remove_cv_t<T>, std::remove_cv_t<U>>();
template <shape_like T> inline constexpr size_t shape_size_v = detail::size<std::remove_cv_t<T>>();
template <class T> concept tile_shape = shape_like<T> && detail::fits_a_tile<std::remove_cv_t<T>>();
template <class T, class U> concept shape_broadcast_compatible = shape_like<T> && shape_like<U> && detail::meets<T, U>();
template <class T, class U> concept shape_broadcastable_to = shape_like<T> && shape_like<U> && detail::grows_to<T, U>();
template <shape_like T, shape_like U> requires shape_broadcast_compatible<T, U> using shape_broadcast_t = typename detail::Common<T, U>::type;

/* ---- what may be in a tile. __nv_fp8_e5m2 is not there yet, and __nv_fp8_ue5m3 is not on a GB10 ---- */

namespace detail {
template <class T> inline constexpr bool whole = std::is_integral_v<T> && sizeof(T) <= 8;
template <class T> struct Real { static constexpr bool there = false; static constexpr int wide = -1; };
template <> struct Real<float> : emu::rounding::F32 { static constexpr bool there = true; static constexpr int wide = 1; };
template <> struct Real<double> : emu::rounding::F64 { static constexpr bool there = true; static constexpr int wide = 2; };
template <> struct Real<__half> : emu::half_detail::Format<__half> { static constexpr bool there = true; static constexpr int wide = 0; };
template <> struct Real<__nv_bfloat16> : emu::half_detail::Format<__nv_bfloat16> { static constexpr bool there = true; static constexpr int wide = 0; };
template <class T> inline constexpr bool real = Real<T>::there;
// Floating point types by what each holds of the others: rank<T>, or −1. The ones that are not `real` can be moved, converted and multiplied, not added.
enum Rank { e2m1, e4m3, e8m0, half, bfloat, tf32, single, twice };
template <class T> inline constexpr int rank = -1;
template <> inline constexpr int rank<__nv_fp4_e2m1> = e2m1;
template <> inline constexpr int rank<__nv_fp8_e4m3> = e4m3;
template <> inline constexpr int rank<__nv_fp8_e8m0> = e8m0;
template <> inline constexpr int rank<__half> = half;
template <> inline constexpr int rank<__nv_bfloat16> = bfloat;
template <> inline constexpr int rank<__nv_tf32> = tf32;
template <> inline constexpr int rank<float> = single;
template <> inline constexpr int rank<double> = twice;
template <class T> inline constexpr bool floating = rank<T> >= 0;
template <class T> inline constexpr bool small = floating<T> && !real<T>;
constexpr bool holds_all_of(int to, int from) {
  if (to <= from) return false;
  return from <= e4m3 ? to != e8m0 : from == e8m0 ? to >= bfloat : from == half ? to >= tf32 : true;
}
template <class T> inline constexpr size_t width = std::is_same_v<T, bool> ? 1 : std::is_same_v<T, __nv_fp4_e2m1> ? 4 : std::is_same_v<T, __nv_tf32> ? 19 : 8 * sizeof(T);  // bits
template <class A, class B> inline constexpr bool as_wide = (std::is_same_v<A, bool> ? 8 : width<A>) == (std::is_same_v<B, bool> ? 8 : width<B>);
template <class T> inline constexpr bool number = whole<T> || floating<T>;
template <class T> inline constexpr bool pointer = false;
template <class T> inline constexpr bool pointer<T*> = number<std::remove_cv_t<T>> || std::is_void_v<T>;
template <class T> inline constexpr bool element = number<T> || pointer<T>;
}  // namespace detail
template <class E, class S> requires detail::element<E> && tile_shape<S> class tile;
namespace detail {
template <class T> struct Parts { using Element = T; using Shape = shape<>; static constexpr bool like = element<T>, scalar = element<T>; };
template <class E, class S> struct Parts<tile<E, S>> { using Element = E; using Shape = S; static constexpr bool like = true, scalar = false; };
template <class T> using Element = typename Parts<std::remove_cv_t<T>>::Element;
template <class T> using Shape = typename Parts<std::remove_cv_t<T>>::Shape;
}  // namespace detail
template <class T> concept tile_like = detail::Parts<std::remove_cv_t<T>>::like;
template <class T> concept pointer_tile = tile_like<T> && detail::pointer<detail::Element<T>>;
template <class T> concept numeric_tile = tile_like<T> && detail::number<detail::Element<T>>;
template <class T> concept arithmetic_tile = numeric_tile<T> && (!detail::small<detail::Element<T>>);
template <class T> concept floating_point_tile = numeric_tile<T> && detail::floating<detail::Element<T>>;
template <class T> concept restricted_floating_point_tile = numeric_tile<T> && detail::small<detail::Element<T>>;
template <class T> concept basic_floating_point_tile = numeric_tile<T> && detail::real<detail::Element<T>>;
template <class T> concept integral_tile = numeric_tile<T> && detail::whole<detail::Element<T>>;
template <class T> concept scalar = tile_like<T> && detail::Parts<std::remove_cv_t<T>>::scalar;
template <class T> concept integral_scalar = integral_tile<T> && scalar<T>;
template <class T> concept floating_point_scalar = floating_point_tile<T> && scalar<T>;
template <class T> concept restricted_floating_point_scalar = floating_point_scalar<T> && !detail::real<detail::Element<T>>;
template <class T> concept basic_floating_point_scalar = basic_floating_point_tile<T> && scalar<T>;
template <class T> concept arithmetic_scalar = arithmetic_tile<T> && scalar<T>;
template <class T> concept numeric_scalar = numeric_tile<T> && scalar<T>;
template <class T> concept pointer_scalar = pointer_tile<T> && scalar<T>;
template <tile_like T> using tile_element_t = detail::Element<T>;
template <tile_like T> using tile_shape_t = detail::Shape<T>;
template <tile_like T> inline constexpr size_t tile_rank_v = tile_shape_t<T>::rank();
template <tile_like T> inline constexpr size_t tile_size_v = shape_size_v<tile_shape_t<T>>;
template <class T, class U> concept broadcastable_to = tile_like<T> && tile_shape<U> && shape_broadcastable_to<tile_shape_t<T>, std::remove_cv_t<U>>;
template <class T, class U>
concept broadcast_compatible = tile_like<T> && tile_like<U> && shape_broadcast_compatible<tile_shape_t<T>, tile_shape_t<U>> && tile_shape<shape_broadcast_t<tile_shape_t<T>, tile_shape_t<U>>>;

/* ---- which types turn into which, and the type of two together ---- */

namespace detail {
template <class T, class U>
struct Both {  // whole numbers as C++ has them, but nothing becomes an int first. A whole number becomes the floating point number beside it
  static consteval auto pick() {
    if constexpr (std::is_same_v<T, U>) return std::type_identity<T>{};
    else if constexpr (real<T> && real<U>) { if constexpr (Real<T>::wide >= Real<U>::wide) return std::type_identity<T>{}; else return std::type_identity<U>{}; }
    else if constexpr (real<T>) return std::type_identity<T>{};
    else if constexpr (real<U>) return std::type_identity<U>{};
    else if constexpr (sizeof(T) < 4 || sizeof(U) < 4) {
      if constexpr (std::is_same_v<T, bool>) return std::type_identity<U>{};
      else if constexpr (std::is_same_v<U, bool>) return std::type_identity<T>{};
      else if constexpr (sizeof(T) != sizeof(U)) {  // the wider one; if only that one has a sign, it holds the other
        return std::type_identity<std::conditional_t<(sizeof(T) > sizeof(U)), T, U>>{};
      } else if constexpr (std::is_signed_v<T> != std::is_signed_v<U>) return std::type_identity<std::conditional_t<std::is_signed_v<T>, U, T>>{};
      else return std::type_identity<std::conditional_t<std::is_same_v<T, char>, U, T>>{};
    } else return std::type_identity<decltype(T() + U())>{};
  }
  using type = typename decltype(pick())::type;
};
template <class From, class To> concept without_loss = requires(From v) { To{v}; };
template <class From, class To>
inline constexpr bool narrows = floating<From> && whole<To> ? true
                              : floating<From> && floating<To> ? !std::is_same_v<From, To> && !holds_all_of(rank<To>, rank<From>)
                              : whole<From> && floating<To> ? true
                              : pointer<From> ? std::is_same_v<To, bool>
                              : !without_loss<From, To>;
template <class From, class To> inline constexpr bool loses = narrows<From, To> && !(whole<From> && floating<To>);
template <class From, class To>
inline constexpr bool turns_into = (number<From> && number<To>) || (pointer<From> && std::is_same_v<To, bool>) || (pointer<From> && pointer<To> && std::is_convertible_v<From, To>);
template <class T, class E> struct With { using type = tile<E, Shape<T>>; };
template <class T, class E> requires(Parts<T>::scalar) struct With<T, E> { using type = E; };
template <class T, class U, class E> struct Joint { using type = tile<E, shape_broadcast_t<Shape<T>, Shape<U>>>; };
template <class T, class U, class E> requires(Parts<T>::scalar && Parts<U>::scalar) struct Joint<T, U, E> { using type = E; };
// A number beside a tile takes the type of the tile.
template <class T, class U> struct Result { using type = typename Joint<T, U, typename Both<Element<T>, Element<U>>::type>::type; };
template <class T, class U> requires(!Parts<T>::scalar && Parts<U>::scalar) struct Result<T, U> { using type = typename Joint<T, U, Element<T>>::type; };
template <class T, class U> requires(Parts<T>::scalar && !Parts<U>::scalar) struct Result<T, U> { using type = typename Joint<T, U, Element<U>>::type; };
template <class T, class U> inline constexpr bool ordered = !(real<T> && real<U> && !std::is_same_v<T, U> && Real<T>::wide == Real<U>::wide);
template <class T, class U, class R> inline constexpr bool keeps = ordered<Element<T>, Element<U>> && !loses<Element<T>, Element<R>> && !loses<Element<U>, Element<R>>;
template <class T, class U> struct Compared { using type = typename Joint<T, U, typename Both<Element<T>, Element<U>>::type>::type; };
}  // namespace detail
template <class T, class U> concept scalar_convertible_to = scalar<T> && scalar<U> && detail::turns_into<std::remove_cv_t<T>, std::remove_cv_t<U>>;
template <class T, class U> concept non_narrowing_scalar_convertible_to = scalar_convertible_to<T, U> && !detail::narrows<std::remove_cv_t<T>, std::remove_cv_t<U>>;
template <class T, class U> concept pointer_comparable = pointer_scalar<T> && pointer_scalar<U> && requires { T{} == U{}; };
template <tile_like T, scalar E> using tile_with_element_t = typename detail::With<std::remove_cv_t<T>, std::remove_cv_t<E>>::type;
template <tile_like T, tile_like U, scalar E> requires broadcast_compatible<T, U> using mutual_broadcast_t = typename detail::Joint<std::remove_cv_t<T>, std::remove_cv_t<U>, std::remove_cv_t<E>>::type;
template <class T, class U>
concept arithmetic_tile_convertible = arithmetic_tile<T> && arithmetic_tile<U> && broadcast_compatible<T, U> && detail::keeps<T, U, typename detail::Result<std::remove_cv_t<T>, std::remove_cv_t<U>>::type>;
template <class T, class U>
concept arithmetic_tile_comparable = arithmetic_tile<T> && arithmetic_tile<U> && broadcast_compatible<T, U> && detail::keeps<T, U, typename detail::Compared<std::remove_cv_t<T>, std::remove_cv_t<U>>::type>;
template <arithmetic_tile T, arithmetic_tile U> requires arithmetic_tile_convertible<T, U> using arithmetic_tile_conversion_t = typename detail::Result<std::remove_cv_t<T>, std::remove_cv_t<U>>::type;
template <arithmetic_tile T, arithmetic_tile U> requires arithmetic_tile_comparable<T, U> using arithmetic_tile_comparison_t = typename detail::Compared<std::remove_cv_t<T>, std::remove_cv_t<U>>::type;
template <class T, class U> concept tile_convertible_to = tile_like<T> && tile_like<U> && scalar_convertible_to<tile_element_t<T>, tile_element_t<U>> && same_shape<tile_shape_t<T>, tile_shape_t<U>>;
template <class T, class U> concept non_narrowing_tile_convertible_to = tile_convertible_to<T, U> && non_narrowing_scalar_convertible_to<tile_element_t<T>, tile_element_t<U>>;
template <class T> concept bool_tile_convertible = tile_like<T> && scalar_convertible_to<tile_element_t<T>, bool>;
template <class T> concept loadable_tile = pointer_tile<T> && scalar<std::remove_pointer_t<tile_element_t<T>>> && !std::is_volatile_v<std::remove_pointer_t<tile_element_t<T>>>;
template <class T> concept storeable_tile = loadable_tile<T> && !std::is_const_v<std::remove_pointer_t<tile_element_t<T>>>;
template <loadable_tile T> using tile_load_t = tile_with_element_t<T, std::remove_cv_t<std::remove_pointer_t<tile_element_t<T>>>>;

/* ---- modes, each as a value and as a type ---- */

#define CUDA_EMU_TILE_MODE(NAME, LAST)                                       \
  template <NAME Value> requires(Value <= NAME::LAST)                        \
  struct NAME##_constant {                                                   \
    using type = NAME##_constant;                                            \
    using value_type = NAME;                                                 \
    static constexpr NAME value = Value;                                     \
    constexpr operator NAME() const noexcept { return Value; }               \
    constexpr NAME operator()() const noexcept { return Value; }             \
  };
enum class rounding_mode : unsigned char { round_ties_to_even, round_toward_zero, round_toward_negative, round_toward_positive, round_approximate, round_full, round_ties_to_away };
CUDA_EMU_TILE_MODE(rounding_mode, round_ties_to_away)
constexpr rounding_mode default_rounding_mode() noexcept { return rounding_mode::round_ties_to_even; }
using round_ties_to_even_t = rounding_mode_constant<rounding_mode::round_ties_to_even>;
using round_toward_zero_t = rounding_mode_constant<rounding_mode::round_toward_zero>;
using round_toward_negative_t = rounding_mode_constant<rounding_mode::round_toward_negative>;
using round_toward_positive_t = rounding_mode_constant<rounding_mode::round_toward_positive>;
using round_approximate_t = rounding_mode_constant<rounding_mode::round_approximate>;
using round_full_t = rounding_mode_constant<rounding_mode::round_full>;
using round_ties_to_away_t = rounding_mode_constant<rounding_mode::round_ties_to_away>;
using default_rounding_mode_t = rounding_mode_constant<default_rounding_mode()>;
enum class subnormals_rounding_mode : unsigned char { preserve_subnormals, round_subnormals_to_zero };
CUDA_EMU_TILE_MODE(subnormals_rounding_mode, round_subnormals_to_zero)
constexpr subnormals_rounding_mode default_subnormals_rounding_mode() noexcept { return subnormals_rounding_mode::preserve_subnormals; }
using preserve_subnormals_t = subnormals_rounding_mode_constant<subnormals_rounding_mode::preserve_subnormals>;
using round_subnormals_to_zero_t = subnormals_rounding_mode_constant<subnormals_rounding_mode::round_subnormals_to_zero>;
using default_subnormals_rounding_mode_t = subnormals_rounding_mode_constant<default_subnormals_rounding_mode()>;
enum class saturation_mode : unsigned char { saturate_none, saturate_finite };
CUDA_EMU_TILE_MODE(saturation_mode, saturate_finite)
using saturate_none_t = saturation_mode_constant<saturation_mode::saturate_none>;
using saturate_finite_t = saturation_mode_constant<saturation_mode::saturate_finite>;
enum class nan_propagation_mode : unsigned char { suppress_nan, propagate_nan };
CUDA_EMU_TILE_MODE(nan_propagation_mode, propagate_nan)
constexpr nan_propagation_mode default_nan_propagation_mode() noexcept { return nan_propagation_mode::suppress_nan; }
using suppress_nan_t = nan_propagation_mode_constant<nan_propagation_mode::suppress_nan>;
using propagate_nan_t = nan_propagation_mode_constant<nan_propagation_mode::propagate_nan>;
using default_nan_propagation_mode_t = nan_propagation_mode_constant<default_nan_propagation_mode()>;
enum class view_padding : unsigned char { zero, negative_zero, positive_inf, negative_inf, nan };
CUDA_EMU_TILE_MODE(view_padding, nan)
constexpr view_padding default_view_padding() noexcept { return view_padding::zero; }
using view_padding_zero_t = view_padding_constant<view_padding::zero>;
using view_padding_negative_zero_t = view_padding_constant<view_padding::negative_zero>;
using view_padding_positive_inf_t = view_padding_constant<view_padding::positive_inf>;
using view_padding_negative_inf_t = view_padding_constant<view_padding::negative_inf>;
using view_padding_nan_t = view_padding_constant<view_padding::nan>;
using default_view_padding_t = view_padding_constant<default_view_padding()>;
enum class memory_order : unsigned char { relaxed, acquire, release, acq_rel };
CUDA_EMU_TILE_MODE(memory_order, acq_rel)
using memory_order_relaxed_t = memory_order_constant<memory_order::relaxed>;
using memory_order_acquire_t = memory_order_constant<memory_order::acquire>;
using memory_order_release_t = memory_order_constant<memory_order::release>;
using memory_order_acq_rel_t = memory_order_constant<memory_order::acq_rel>;
template <memory_order O> concept read_memory_order = O == memory_order::relaxed || O == memory_order::acquire;
template <memory_order O> concept write_memory_order = O == memory_order::relaxed || O == memory_order::release;
enum class thread_scope : unsigned char { system, device, block };
CUDA_EMU_TILE_MODE(thread_scope, block)
constexpr thread_scope default_thread_scope() noexcept { return thread_scope::system; }
using thread_scope_system_t = thread_scope_constant<thread_scope::system>;
using thread_scope_device_t = thread_scope_constant<thread_scope::device>;
using thread_scope_block_t = thread_scope_constant<thread_scope::block>;
using default_thread_scope_t = thread_scope_constant<default_thread_scope()>;
enum class scan_direction : unsigned char { forward = 0, backward = 1 };
CUDA_EMU_TILE_MODE(scan_direction, backward)
using scan_forward_t = scan_direction_constant<scan_direction::forward>;
using scan_backward_t = scan_direction_constant<scan_direction::backward>;
#undef CUDA_EMU_TILE_MODE
namespace detail {
template <rounding_mode M> inline constexpr bool exact = M <= rounding_mode::round_toward_positive;
template <rounding_mode M> inline constexpr emu::rounding::Mode toward = M == rounding_mode::round_toward_zero ? emu::rounding::rz : M == rounding_mode::round_toward_negative ? emu::rounding::rd
                                                                       : M == rounding_mode::round_toward_positive ? emu::rounding::ru : emu::rounding::rn;
template <rounding_mode M, class T> inline constexpr bool rounds = exact<M> && real<Element<T>>;
template <subnormals_rounding_mode S, class T> inline constexpr bool flushes = S == subnormals_rounding_mode::preserve_subnormals ? real<Element<T>> : std::is_same_v<Element<T>, float>;
}  // namespace detail

/* ---- the tile: elements row by row ---- */

namespace detail {
struct Access;
template <size_t Rank> struct Index { std::array<uint32_t, Rank> at; };
template <class S> constexpr Index<S::rank()> place(size_t flat) {
  Index<S::rank()> p{};
  for (size_t i = S::rank(); i-- > 0;) p.at[i] = uint32_t(flat % S::static_extent(i)), flat /= S::static_extent(i);
  return p;
}
// Where the element of a tile of shape From is that stands behind element `flat` of one of shape To.
template <class From, class To> constexpr size_t behind(size_t flat) {
  if constexpr (same_shape<From, To>()) return flat;
  else {
    const auto p = place<To>(flat);
    size_t at = 0;
    for (size_t i = 0; i < From::rank(); ++i) at = at * From::static_extent(i) + (From::static_extent(i) == 1 ? 0 : p.at[To::rank() - From::rank() + i]);
    return at;
  }
}
template <class To, class From, rounding_mode M = rounding_mode::round_ties_to_even> To converted(From);
// N elements: here, or on the heap where they would fill the small stack that the emulator gives a kernel.
template <class E, size_t N, bool Here = N * sizeof(E) <= 256> struct Room {
  static constexpr bool kHere = true;
  E e[N];
  constexpr E* at() noexcept { return e; }
  constexpr const E* at() const noexcept { return e; }
};
template <class E, size_t N> struct Room<E, N, false> {
  static constexpr bool kHere = false;
  std::unique_ptr<E[]> e{new E[N]};
  Room() = default;
  Room(const Room& o) { *this = o; }  // also for a move: the other tile keeps its numbers
  Room& operator=(const Room& o) {
    if (!e) e.reset(new E[N]);
    for (size_t i = 0; i < N; ++i) e[i] = o.e[i];
    return *this;
  }
  E* at() noexcept { return e.get(); }
  const E* at() const noexcept { return e.get(); }
};
}  // namespace detail

template <class E, class S>
  requires detail::element<E> && tile_shape<S>
class alignas(alignof(E)) tile final {
  using Room = detail::Room<E, shape_size_v<S>>;
  Room of;
  friend struct detail::Access;
  template <class T> constexpr void fill(const T& values, size_t& n) {
    if constexpr (std::is_array_v<T>) for (const auto& v : values) fill(v, n);
    else of.at()[n++] = static_cast<E>(values);
  }

 public:
  using element_type = E;
  using shape_type = S;
  using rank_type = typename S::rank_type;
  using index_type = typename S::index_type;
  tile() = default;
#define CUDA_EMU_TILE_VALUES(RANK, EXTENTS, DIMENSIONS, SAME)                                                                       \
  template <scalar T, EXTENTS>                                                                                                      \
    requires(S::rank() == RANK && (SAME)) && scalar_convertible_to<T, E> && (!detail::pointer<E>) && Room::kHere                    \
  consteval explicit(!non_narrowing_scalar_convertible_to<T, E>) tile(const T(&values) DIMENSIONS) noexcept : of{} {                \
    size_t n = 0;                                                                                                                   \
    fill(values, n);                                                                                                                \
  }                                                                                                                                 \
  template <scalar T, EXTENTS>                                                                                                      \
    requires(S::rank() == RANK && (SAME)) && scalar_convertible_to<T, E> && (!detail::pointer<E>) && (!Room::kHere)                 \
  explicit(!non_narrowing_scalar_convertible_to<T, E>) tile(const T(&values) DIMENSIONS) noexcept {                                 \
    size_t n = 0;                                                                                                                   \
    fill(values, n);                                                                                                                \
  }
#define CUDA_EMU_TILE_LIST(...) __VA_ARGS__
  CUDA_EMU_TILE_VALUES(1, CUDA_EMU_TILE_LIST(size_t A), [A], A == S::static_extent(0))
  CUDA_EMU_TILE_VALUES(2, CUDA_EMU_TILE_LIST(size_t A, size_t B), [A][B], A == S::static_extent(0) && B == S::static_extent(1))
  CUDA_EMU_TILE_VALUES(3, CUDA_EMU_TILE_LIST(size_t A, size_t B, size_t C), [A][B][C], A == S::static_extent(0) && B == S::static_extent(1) && C == S::static_extent(2))
  CUDA_EMU_TILE_VALUES(4, CUDA_EMU_TILE_LIST(size_t A, size_t B, size_t C, size_t D), [A][B][C][D],
                       A == S::static_extent(0) && B == S::static_extent(1) && C == S::static_extent(2) && D == S::static_extent(3))
  CUDA_EMU_TILE_VALUES(5, CUDA_EMU_TILE_LIST(size_t A, size_t B, size_t C, size_t D, size_t F), [A][B][C][D][F],
                       A == S::static_extent(0) && B == S::static_extent(1) && C == S::static_extent(2) && D == S::static_extent(3) && F == S::static_extent(4))
#undef CUDA_EMU_TILE_VALUES
#undef CUDA_EMU_TILE_LIST
  template <tile_like T>
    requires tile_convertible_to<T, tile>
  explicit(!non_narrowing_tile_convertible_to<T, tile>) tile(T x) noexcept;
  template <scalar T>
    requires(shape_size_v<S> == 1) && scalar_convertible_to<E, T>
  explicit operator T() noexcept { return detail::converted<T>(of.at()[0]); }
};
template <scalar E> tile(E) -> tile<std::remove_cv_t<E>, shape<>>;
template <class E, size_t A> tile(const E (&)[A]) -> tile<std::remove_cv_t<E>, shape<A>>;
template <class E, size_t A, size_t B> tile(const E (&)[A][B]) -> tile<std::remove_cv_t<E>, shape<A, B>>;
template <class E, size_t A, size_t B, size_t C> tile(const E (&)[A][B][C]) -> tile<std::remove_cv_t<E>, shape<A, B, C>>;
template <class E, size_t A, size_t B, size_t C, size_t D> tile(const E (&)[A][B][C][D]) -> tile<std::remove_cv_t<E>, shape<A, B, C, D>>;
template <class E, size_t A, size_t B, size_t C, size_t D, size_t F> tile(const E (&)[A][B][C][D][F]) -> tile<std::remove_cv_t<E>, shape<A, B, C, D, F>>;

/* ---- one element at a time ---- */

namespace detail {
template <class E> using Unsigned = std::make_unsigned_t<std::conditional_t<std::is_same_v<E, bool>, unsigned char, E>>;
struct Access {
  template <class T> static constexpr auto* all(T& x) {
    if constexpr (Parts<std::remove_cv_t<T>>::scalar) return &x;
    else return x.of.at();
  }
};
// A tile of type R from f(i) for each of its elements.
template <class T, class F> inline std::remove_cv_t<T> made(F f) {
  using R = std::remove_cv_t<T>;
  R r;
  auto* const to = Access::all(r);
  for (size_t i = 0; i < size<Shape<R>>(); ++i) to[i] = f(i);
  return r;
}
template <class To, class T> inline auto element_at(const T& x, size_t flat) { return Access::all(x)[behind<Shape<T>, To>(flat)]; }

template <class E> inline bool is_nan(E v) {
  using F = Real<E>;
  const auto w = emu::bits<typename F::Bits>(v);
  return typename F::Bits(w & ((typename F::Bits(1) << (F::M + F::E)) - 1)) > typename F::Bits(typename F::Bits((1 << F::E) - 1) << F::M);
}
template <class E> inline E with_sign(E v, bool flip) {  // of −x and |x|
  using F = Real<E>;
  using B = typename F::Bits;
  if (is_nan(v)) return emu::rounding::add<F, emu::rounding::rn>(v, emu::rounding::special<F>(true, false));
  const B sign = B(B(1) << (F::M + F::E));
  return emu::bits<E>(B(flip ? emu::bits<B>(v) ^ sign : emu::bits<B>(v) & B(~sign)));
}
inline float flushed(float v) { return v == 0.0f || (emu::bits<uint32_t>(v) & 0x7F800000u) ? v : emu::bits<float>(emu::bits<uint32_t>(v) & 0x80000000u); }
template <subnormals_rounding_mode S, class E> inline E flush(E v) {
  if constexpr (S == subnormals_rounding_mode::round_subnormals_to_zero) return flushed(v);
  else return v;
}
// FP32 with a longer exponent, in the bits of an integer.
struct Long32 {
  typedef uint64_t Value, Bits;
  static constexpr int M = 23, E = 11;
  static constexpr Bits kNan = 0x7FFull << 23 | 1;
  static Value from(float v) {
    const emu::rounding::Number n = emu::rounding::number<Real<float>>(v);
    return n.kind == emu::rounding::Number::finite ? emu::rounding::rounded<Long32, emu::rounding::rn>(n.negative, n.m, n.e) : n.kind == emu::rounding::Number::nan ? kNan : emu::rounding::special<Long32>(n.negative, true);
  }
};
// f(format, numbers…), and 0 for what is below the normal numbers after it is rounded to 24 bits, as if the exponent went on.
template <subnormals_rounding_mode S, class F, class... E> inline auto rounded_by(F f, E... v) {
  using One = std::tuple_element_t<0, std::tuple<E...>>;
  const One r = f(std::type_identity<Real<One>>{}, v...);
  if constexpr (S == subnormals_rounding_mode::round_subnormals_to_zero) {
    const uint32_t w = emu::bits<uint32_t>(r);
    if ((w & 0x7FFFFFFFu) <= 0x00800000u && (f(std::type_identity<Long32>{}, Long32::from(v)...) >> 23 & 0x7FF) < 1023 - 126) return emu::bits<float>(w & 0x80000000u);
  }
  return r;
}
// To a type that is not `real`. A NaN of FP64 loses its sign, and those of e8m0 have none.
template <class To, rounding_mode M, class From> inline To shortened(From v) {
  if constexpr (small<From> && !std::is_same_v<From, __nv_tf32>) return shortened<To, M>(float(v));
  else if constexpr (std::is_same_v<From, __nv_tf32>) return shortened<To, M>(float(v));
  else if constexpr (std::is_same_v<To, __nv_fp8_e8m0> && real<From> && M == rounding_mode::round_toward_zero) {
    const uint8_t w = std::is_same_v<From, double> ? __nv_cvt_double_to_e8m0(converted<double>(v), __NV_SATFINITE, cudaRoundZero) : __nv_cvt_float_to_e8m0(converted<float>(v), __NV_SATFINITE, cudaRoundZero);
    return emu::bits<To>(w);
  } else if constexpr (std::is_same_v<To, __nv_tf32> && real<From> && M != rounding_mode::round_ties_to_even) {
    if constexpr (std::is_same_v<From, double>) return emu::bits<To>(emu::tf32::word<emu::rounding::rz, emu::rounding::F64>(v));
    const uint32_t w = emu::bits<uint32_t>(converted<float>(v));
    if (M == rounding_mode::round_ties_to_away) return emu::bits<To>((w + (is_nan(v) ? 0u : 0x1000u)) & ~0x1FFFu);  // a NaN stays the one it is
    return emu::bits<To>(emu::tf32::word<emu::rounding::rz, emu::rounding::F32>(emu::bits<float>(w)));
  } else if constexpr (std::is_same_v<From, double>) return is_nan(v) ? To(__builtin_nanf("")) : To(v);
  else if constexpr (std::is_same_v<From, bool> || (whole<From> && sizeof(From) == 1)) return To(short(v));
  else return To(v);
}
template <class To, class From, rounding_mode M> inline To converted(From v) {
  if constexpr (std::is_same_v<To, From>) return v;
  else if constexpr (small<To>) return shortened<To, M>(v);
  else if constexpr (small<From>) {
    if constexpr (std::is_same_v<To, double> && !std::is_same_v<From, __nv_tf32>) {
      if (std::is_same_v<From, __nv_fp8_e4m3> && is_nan(float(v))) return emu::bits<double>(0x7FFFFC0000000000ull);
      return converted<double>(converted<__nv_bfloat16>(v));
    }
    else if constexpr (std::is_same_v<To, float> || std::is_same_v<To, __half> || std::is_same_v<To, __nv_bfloat16>) {
      if constexpr (std::is_same_v<From, __nv_tf32>) return converted<To, float, M>(float(v));
      else return To(v);
    } else return converted<To, float, M>(float(v));
  } else if constexpr (pointer<From>) { if constexpr (std::is_same_v<To, bool>) return v != nullptr; else return To(v); }
  else if constexpr (std::is_same_v<To, bool>) {
    if constexpr (real<From>) return is_nan(v) || (emu::rounding::number<Real<From>>(v).kind != emu::rounding::Number::finite) || emu::rounding::number<Real<From>>(v).m != 0;
    else return v != From(0);
  } else if constexpr (whole<From> && whole<To>) return To(v);
  else if constexpr (whole<From>) {
    using Wide = unsigned long long;
    const bool negative = v < From(0);
    return emu::rounding::rounded<Real<To>, toward<M>>(false, 0, 0), v == From(0) ? emu::rounding::special<Real<To>>(false, false) : emu::rounding::rounded<Real<To>, toward<M>>(negative, negative ? Wide(0) - Wide(v) : Wide(v), 0);
  } else if constexpr (whole<To> && sizeof(To) == 1) {  // by way of 16 bits, whose upper part is lost
    return To(converted<std::conditional_t<std::is_signed_v<To>, int16_t, uint16_t>>(v));
  } else if constexpr (whole<To>) {  // toward zero, to the nearest number there is. A NaN gives 0, but the top bit alone where one of the two has 64 bits
    const emu::rounding::Number n = emu::rounding::number<Real<From>>(v);
    if (n.kind == emu::rounding::Number::nan) return sizeof(From) == 8 || sizeof(To) == 8 ? To(Unsigned<To>(1) << (8 * sizeof(To) - 1)) : To(0);
    const To most = std::numeric_limits<To>::max(), least = std::numeric_limits<To>::min();
    if (n.kind == emu::rounding::Number::infinite || (n.m && emu::rounding::width(n.m) + n.e > 64)) return n.negative ? least : most;
    const emu::rounding::Wide m = n.e >= 0 ? n.m << n.e : n.e < -127 ? 0 : n.m >> -n.e;
    if (n.negative) return m > emu::rounding::Wide(0) - emu::rounding::Wide(__int128(least)) ? least : To(-__int128(m));
    return m > emu::rounding::Wide(most) ? most : To(m);
  } else {
    const emu::rounding::Number n = emu::rounding::number<Real<From>>(v);
    if constexpr (Real<To>::wide == 0 && Real<From>::wide == 0) return converted<To, float, M>(converted<float>(v));
    else if constexpr (Real<To>::wide == 0 && M == rounding_mode::round_toward_zero) return is_nan(v) ? emu::bits<To>(Real<To>::kNan) : emu::half_detail::narrow<Real<To>, Real<From>, emu::rounding::rz>(v);
    else if constexpr (Real<To>::wide == 0) return emu::half_detail::narrow<Real<To>, Real<From>, toward<M>>(v);
    else if (n.kind == emu::rounding::Number::nan) {
      using F = Real<To>;
      using B = typename F::Bits;
      if constexpr (std::is_same_v<From, __nv_bfloat16> && sizeof(To) == 4) return emu::bits<To>(uint32_t(emu::bits<uint16_t>(v)) << 16);
      else if constexpr (sizeof(From) == 8) return emu::bits<To>(uint32_t(n.negative) << 31 | 0x7FC00000u | uint32_t(emu::bits<uint64_t>(v) >> 29 & 0x3FFFFFu));
      else if constexpr (sizeof(To) == 4) return emu::rounding::nan<F>();
      else return emu::bits<To>(B(B(n.negative) << 63 | B(0x7FF8) << 48 | B(emu::bits<typename Real<From>::Bits>(v) & ((1ull << Real<From>::M) - 1)) << (52 - Real<From>::M)));
    } else if (n.kind == emu::rounding::Number::infinite) return emu::rounding::special<Real<To>>(n.negative, true);
    else return emu::rounding::rounded<Real<To>, toward<M>>(n.negative, n.m, n.e);
  }
}

[[noreturn]] inline void by_zero() { emu::stop("a tile divided by a whole number 0: CUDA leaves it open"); }
struct Add {
  template <class F, emu::rounding::Mode M> static typename F::Value in(typename F::Value a, typename F::Value b) { return emu::rounding::add<F, M>(a, b); }
  template <class E> static E of(E a, E b) {
    if constexpr (real<E>) return in<Real<E>, emu::rounding::rn>(a, b);
    else return E(Unsigned<E>(a) + Unsigned<E>(b));
  }
};
struct Sub {
  template <class F, emu::rounding::Mode M> static typename F::Value in(typename F::Value a, typename F::Value b) { return emu::rounding::sub<F, M>(a, b); }
  template <class E> static E of(E a, E b) {
    if constexpr (real<E>) return in<Real<E>, emu::rounding::rn>(a, b);
    else return E(Unsigned<E>(a) - Unsigned<E>(b));
  }
};
struct Mul {
  template <class F, emu::rounding::Mode M> static typename F::Value in(typename F::Value a, typename F::Value b) { return emu::rounding::mul<F, M>(a, b); }
  template <class E> static E of(E a, E b) {
    if constexpr (real<E>) return in<Real<E>, emu::rounding::rn>(a, b);
    else return E((unsigned long long)(a) * (unsigned long long)(b));
  }
};
struct Div {
  template <class F, emu::rounding::Mode M> static typename F::Value in(typename F::Value a, typename F::Value b) { return emu::rounding::div<F, M>(a, b); }
  template <class E> static E of(E a, E b) {
    if constexpr (real<E>) return in<Real<E>, emu::rounding::rn>(a, b);
    else {
      if (b == E(0)) by_zero();
      if constexpr (std::is_signed_v<E>) { if (b == E(-1)) return E(Unsigned<E>(0) - Unsigned<E>(a)); }
      return E(a / b);
    }
  }
};
struct Rest {
  template <class E> static E of(E a, E b) {
    if (b == E(0)) by_zero();
    if constexpr (std::is_signed_v<E>) { if (b == E(-1)) return E(0); }
    return E(a % b);
  }
};
template <bool Up> struct Divided {
  template <class E> static E of(E a, E b) {
    const E q = Div::of(a, b), r = Rest::of(a, b);
    const bool positive = (r < E(0)) == (b < E(0));
    return r != E(0) && positive == Up ? E(Up ? q + 1 : q - 1) : q;
  }
};
struct High {  // of the numbers without their sign, for types with one too: so a GB10 has it
  template <class E> static E of(E a, E b) { return E((unsigned __int128)(Unsigned<E>(a)) * Unsigned<E>(b) >> 8 * sizeof(E)); }
};
template <bool Larger, bool Spread = false> struct Extreme {  // −0 is less than +0
  template <class E> static E of(E a, E b) {
    if constexpr (real<E>) {
      const bool x = is_nan(a), y = is_nan(b);
      if (x || y) {
        if constexpr (Spread) return sizeof(E) == 8 ? emu::bits<E>(typename Real<E>::Bits(0x7FF8000000000000ull)) : emu::bits<E>(Real<E>::kNan);
        return x && y ? with_sign(b, false) : x ? b : a;
      }
      using B = typename Real<E>::Bits;
      const auto order = [](E v) { const auto w = std::make_signed_t<B>(emu::bits<B>(v)); return w < 0 ? std::make_signed_t<B>(~w | std::make_signed_t<B>(B(1) << (8 * sizeof(B) - 1))) : w; };
      return (order(a) < order(b)) == Larger ? b : a;
    } else return (a < b) == Larger ? b : a;
  }
};
struct And { template <class E> static E of(E a, E b) { return E(a & b); } };
struct Or { template <class E> static E of(E a, E b) { return E(a | b); } };
struct Xor { template <class E> static E of(E a, E b) { return E(a ^ b); } };

template <class Op, class R, class L, class T> inline R both(const L& a, const T& b) {
  using E = Element<R>;
  return made<R>([&](size_t i) { return Op::of(converted<E>(element_at<Shape<R>>(a, i)), converted<E>(element_at<Shape<R>>(b, i))); });
}
template <class Op, rounding_mode M, subnormals_rounding_mode S, class R, class L, class T> inline R both_by(const L& a, const T& b) {
  using E = Element<R>;
  return made<R>([&](size_t i) { return rounded_by<S>([](auto format, auto x, auto y) { return Op::template in<typename decltype(format)::type, toward<M>>(x, y); }, flush<S>(converted<E>(element_at<Shape<R>>(a, i))), flush<S>(converted<E>(element_at<Shape<R>>(b, i)))); });
}
template <class C, class F, class L, class T> inline mutual_broadcast_t<L, T, bool> compared(const L& a, const T& b, F f) {
  using R = mutual_broadcast_t<L, T, bool>;
  using E = Element<C>;
  return made<R>([&](size_t i) { return f(converted<E>(element_at<Shape<R>>(a, i)), converted<E>(element_at<Shape<R>>(b, i))); });
}
// −1, 0 or 1, and 2 if one of the two is a NaN.
template <class E> inline int order(E a, E b) {
  if constexpr (real<E>) {
    if (is_nan(a) || is_nan(b)) return 2;
    if constexpr (sizeof(E) == 2) return order(converted<float>(a), converted<float>(b));
  }
  if constexpr (sizeof(E) != 2 || !real<E>) return a < b ? -1 : a > b;
}
}  // namespace detail

template <class E, class S>
  requires detail::element<E> && tile_shape<S>
template <tile_like T>
  requires tile_convertible_to<T, tile<E, S>>
inline tile<E, S>::tile(T x) noexcept {
  for (size_t i = 0; i < shape_size_v<S>; ++i) of.at()[i] = detail::converted<E>(detail::Access::all(x)[i]);
}

/* ---- operators ---- */

#define CUDA_EMU_TILE_BINARY(OP, NAME, HOW)                                                                                        \
  template <arithmetic_tile L, arithmetic_tile R> requires arithmetic_tile_convertible<L, R>                                       \
  inline arithmetic_tile_conversion_t<L, R> operator OP(L a, R b) noexcept { return detail::both<detail::HOW, arithmetic_tile_conversion_t<L, R>>(a, b); } \
  template <arithmetic_tile L, arithmetic_tile R> requires arithmetic_tile_convertible<L, R>                                       \
  inline arithmetic_tile_conversion_t<L, R> NAME(L a, R b) noexcept { return a OP b; }                                             \
  template <rounding_mode M = default_rounding_mode(), subnormals_rounding_mode S = default_subnormals_rounding_mode(), arithmetic_tile L, arithmetic_tile R> \
    requires arithmetic_tile_convertible<L, R> && detail::rounds<M, arithmetic_tile_conversion_t<L, R>> && detail::flushes<S, arithmetic_tile_conversion_t<L, R>> \
  inline arithmetic_tile_conversion_t<L, R> NAME(L a, R b, rounding_mode_constant<M>, subnormals_rounding_mode_constant<S> = {}) noexcept { \
    return detail::both_by<detail::HOW, M, S, arithmetic_tile_conversion_t<L, R>>(a, b);                                           \
  }
CUDA_EMU_TILE_BINARY(+, add, Add) CUDA_EMU_TILE_BINARY(-, sub, Sub) CUDA_EMU_TILE_BINARY(*, mul, Mul) CUDA_EMU_TILE_BINARY(/, div, Div)
#undef CUDA_EMU_TILE_BINARY
#define CUDA_EMU_TILE_WHOLE(NAME, HOW)                                                             \
  template <integral_tile L, integral_tile R> requires arithmetic_tile_convertible<L, R>           \
  inline arithmetic_tile_conversion_t<L, R> NAME(L a, R b) noexcept { return detail::both<detail::HOW, arithmetic_tile_conversion_t<L, R>>(a, b); }
CUDA_EMU_TILE_WHOLE(operator%, Rest) CUDA_EMU_TILE_WHOLE(remainder, Rest) CUDA_EMU_TILE_WHOLE(ceildiv, Divided<true>) CUDA_EMU_TILE_WHOLE(floordiv, Divided<false>)
CUDA_EMU_TILE_WHOLE(mulhi, High) CUDA_EMU_TILE_WHOLE(operator&, And) CUDA_EMU_TILE_WHOLE(operator|, Or) CUDA_EMU_TILE_WHOLE(operator^, Xor)
#undef CUDA_EMU_TILE_WHOLE
#define CUDA_EMU_TILE_COMPARE(OP, HOLDS)                                                                                  \
  template <arithmetic_tile L, arithmetic_tile R> requires arithmetic_tile_comparable<L, R>                               \
  inline mutual_broadcast_t<L, R, bool> operator OP(L a, R b) noexcept {                                                  \
    return detail::compared<arithmetic_tile_comparison_t<L, R>>(a, b, [](auto x, auto y) { const int o = detail::order(x, y); return HOLDS; }); \
  }                                                                                                                       \
  template <pointer_tile L, pointer_tile R> requires broadcast_compatible<L, R> && pointer_comparable<tile_element_t<L>, tile_element_t<R>> \
  inline mutual_broadcast_t<L, R, bool> operator OP(L a, R b) noexcept {                                                  \
    using T = mutual_broadcast_t<L, R, bool>;                                                                             \
    return detail::made<T>([&](size_t i) { return detail::element_at<detail::Shape<T>>(a, i) OP detail::element_at<detail::Shape<T>>(b, i); }); \
  }
CUDA_EMU_TILE_COMPARE(<, o == -1) CUDA_EMU_TILE_COMPARE(<=, o == -1 || o == 0) CUDA_EMU_TILE_COMPARE(>, o == 1) CUDA_EMU_TILE_COMPARE(>=, o == 1 || o == 0)
CUDA_EMU_TILE_COMPARE(==, o == 0) CUDA_EMU_TILE_COMPARE(!=, o != 0)
#undef CUDA_EMU_TILE_COMPARE
template <pointer_tile T> inline tile_with_element_t<T, bool> operator==(T x, std::nullptr_t) noexcept { return x == tile_element_t<T>{nullptr}; }
template <pointer_tile T> inline tile_with_element_t<T, bool> operator!=(T x, std::nullptr_t) noexcept { return x != tile_element_t<T>{nullptr}; }
// The count of a shift past the width gives 0, or the sign for a number that has one.
#define CUDA_EMU_TILE_SHIFT(OP, EXPRESSION)                                                                    \
  template <integral_tile L, integral_tile R> requires broadcast_compatible<L, R>                              \
  inline mutual_broadcast_t<L, R, tile_element_t<L>> operator OP(L a, R b) noexcept {                          \
    using T = mutual_broadcast_t<L, R, tile_element_t<L>>;                                                     \
    using E = tile_element_t<L>;                                                                               \
    return detail::made<T>([&](size_t i) {                                                                     \
      const E x = detail::element_at<detail::Shape<T>>(a, i);                                                  \
      const auto by = (unsigned long long)(detail::element_at<detail::Shape<T>>(b, i));                        \
      if (by >= 8 * sizeof(E)) emu::stop("a tile shifted by its width or more, or by less than 0: CUDA leaves it open"); \
      return E(EXPRESSION);                                                                                    \
    });                                                                                                        \
  }
CUDA_EMU_TILE_SHIFT(<<, detail::Unsigned<E>(x) << by) CUDA_EMU_TILE_SHIFT(>>, x >> by)
#undef CUDA_EMU_TILE_SHIFT
template <arithmetic_tile T> inline auto operator+(T x) noexcept {
  if constexpr (integral_tile<T>) {
    using R = tile_with_element_t<T, decltype(+tile_element_t<T>())>;
    return detail::made<R>([&](size_t i) { return tile_element_t<R>(detail::Access::all(x)[i]); });
  } else return x;
}
template <pointer_tile T> inline T operator+(T x) noexcept { return x; }
template <arithmetic_tile T> inline T operator-(T x) noexcept {
  using E = tile_element_t<T>;
  return detail::made<T>([&](size_t i) {
    const E v = detail::Access::all(x)[i];
    if constexpr (detail::real<E>) return detail::with_sign(v, true);
    else return E(detail::Unsigned<E>(0) - detail::Unsigned<E>(v));
  });
}
template <integral_tile T> inline T operator~(T x) noexcept { return detail::made<T>([&](size_t i) { return tile_element_t<T>(~detail::Access::all(x)[i]); }); }
template <bool_tile_convertible L, bool_tile_convertible R> requires broadcast_compatible<L, R>
inline mutual_broadcast_t<L, R, bool> operator&&(L a, R b) noexcept { return detail::both<detail::And, mutual_broadcast_t<L, R, bool>>(a, b); }
template <bool_tile_convertible L, bool_tile_convertible R> requires broadcast_compatible<L, R>
inline mutual_broadcast_t<L, R, bool> operator||(L a, R b) noexcept { return detail::both<detail::Or, mutual_broadcast_t<L, R, bool>>(a, b); }
template <bool_tile_convertible T> inline tile_with_element_t<T, bool> operator!(T x) noexcept {
  return detail::made<tile_with_element_t<T, bool>>([&](size_t i) { return !detail::converted<bool>(detail::Access::all(x)[i]); });
}
// Pointers count elements.
template <pointer_tile L, integral_tile R> requires broadcast_compatible<L, R> && (!std::is_void_v<std::remove_pointer_t<tile_element_t<L>>>)
inline mutual_broadcast_t<L, R, tile_element_t<L>> operator+(L a, R b) noexcept {
  using T = mutual_broadcast_t<L, R, tile_element_t<L>>;
  return detail::made<T>([&](size_t i) { return detail::element_at<detail::Shape<T>>(a, i) + ptrdiff_t(detail::element_at<detail::Shape<T>>(b, i)); });
}
template <integral_tile L, pointer_tile R> requires broadcast_compatible<L, R> && (!std::is_void_v<std::remove_pointer_t<tile_element_t<R>>>)
inline mutual_broadcast_t<L, R, tile_element_t<R>> operator+(L a, R b) noexcept { return b + a; }
template <pointer_tile L, integral_tile R> requires broadcast_compatible<L, R> && (!std::is_void_v<std::remove_pointer_t<tile_element_t<L>>>)
inline mutual_broadcast_t<L, R, tile_element_t<L>> operator-(L a, R b) noexcept {
  using T = mutual_broadcast_t<L, R, tile_element_t<L>>;
  return detail::made<T>([&](size_t i) { return detail::element_at<detail::Shape<T>>(a, i) - ptrdiff_t(detail::element_at<detail::Shape<T>>(b, i)); });
}
template <pointer_tile L, pointer_tile R> requires broadcast_compatible<L, R> && pointer_comparable<tile_element_t<L>, tile_element_t<R>> && (!std::is_void_v<std::remove_pointer_t<tile_element_t<L>>>)
inline mutual_broadcast_t<L, R, ptrdiff_t> operator-(L a, R b) noexcept {
  using T = mutual_broadcast_t<L, R, ptrdiff_t>;
  return detail::made<T>([&](size_t i) { return detail::element_at<detail::Shape<T>>(a, i) - detail::element_at<detail::Shape<T>>(b, i); });
}

/* ---- functions of elements ---- */

#define CUDA_EMU_TILE_EXTREME(NAME, LARGER)                                                                                                                                                            \
  template <arithmetic_tile L, arithmetic_tile R> requires arithmetic_tile_convertible<L, R>                                                                                                           \
  inline arithmetic_tile_conversion_t<L, R> NAME(L a, R b) noexcept { return detail::both<detail::Extreme<LARGER>, arithmetic_tile_conversion_t<L, R>>(a, b); }                                         \
  template <nan_propagation_mode N = default_nan_propagation_mode(), subnormals_rounding_mode S = default_subnormals_rounding_mode(), arithmetic_tile L, arithmetic_tile R>                             \
    requires arithmetic_tile_convertible<L, R> && basic_floating_point_tile<arithmetic_tile_conversion_t<L, R>> && detail::flushes<S, arithmetic_tile_conversion_t<L, R>>                               \
  inline arithmetic_tile_conversion_t<L, R> NAME(L a, R b, nan_propagation_mode_constant<N>, subnormals_rounding_mode_constant<S> = {}) noexcept {                                                     \
    using T = arithmetic_tile_conversion_t<L, R>;                                                                                                                                                      \
    using E = tile_element_t<T>;                                                                                                                                                                       \
    return detail::made<T>([&](size_t i) {                                                                                                                                                             \
      return detail::Extreme<LARGER, N == nan_propagation_mode::propagate_nan>::of(detail::flush<S>(detail::converted<E>(detail::element_at<detail::Shape<T>>(a, i))),                                  \
                                                                                   detail::flush<S>(detail::converted<E>(detail::element_at<detail::Shape<T>>(b, i))));                                 \
    });                                                                                                                                                                                                \
  }
CUDA_EMU_TILE_EXTREME(max, true) CUDA_EMU_TILE_EXTREME(min, false)
#undef CUDA_EMU_TILE_EXTREME
template <rounding_mode M = default_rounding_mode(), subnormals_rounding_mode S = default_subnormals_rounding_mode(), arithmetic_tile L, arithmetic_tile R, basic_floating_point_tile A>
  requires broadcastable_to<L, tile_shape_t<A>> && broadcastable_to<R, tile_shape_t<A>> && non_narrowing_scalar_convertible_to<tile_element_t<L>, tile_element_t<A>> &&
           non_narrowing_scalar_convertible_to<tile_element_t<R>, tile_element_t<A>> && detail::rounds<M, A> && detail::flushes<S, A>
inline A fma(L a, R b, A c, rounding_mode_constant<M> = {}, subnormals_rounding_mode_constant<S> = {}) noexcept {
  using E = tile_element_t<A>;
  return detail::made<A>([&](size_t i) {
    const auto of = [&](const auto& x) { return detail::flush<S>(detail::converted<E>(detail::element_at<detail::Shape<A>>(x, i))); };
    return detail::rounded_by<S>([](auto format, auto x, auto y, auto z) { return emu::rounding::fma<typename decltype(format)::type, detail::toward<M>>(x, y, z); }, of(a), of(b), of(c));
  });
}
template <arithmetic_tile T> inline T abs(T x) noexcept {
  using E = tile_element_t<T>;
  return detail::made<T>([&](size_t i) {
    const E v = detail::Access::all(x)[i];
    if constexpr (detail::real<E>) return detail::with_sign(v, false);
    else return v < E(0) ? E(detail::Unsigned<E>(0) - detail::Unsigned<E>(v)) : v;
  });
}
template <floating_point_tile T> inline tile_with_element_t<T, bool> isnan(T x) noexcept { return detail::made<tile_with_element_t<T, bool>>([&](size_t i) { return detail::is_nan(detail::Access::all(x)[i]); }); }
template <floating_point_tile T> inline tile_with_element_t<T, bool> isinf(T x) noexcept {
  return detail::made<tile_with_element_t<T, bool>>([&](size_t i) { return emu::rounding::number<detail::Real<tile_element_t<T>>>(detail::Access::all(x)[i]).kind == emu::rounding::Number::infinite; });
}
template <tile_like T, bool_tile_convertible C> requires broadcastable_to<C, tile_shape_t<T>>
inline T select(C condition, T a, T b) noexcept {
  return detail::made<T>([&](size_t i) { return detail::converted<bool>(detail::element_at<detail::Shape<T>>(condition, i)) ? detail::Access::all(a)[i] : detail::Access::all(b)[i]; });
}
template <tile_like T> inline T full(tile_element_t<T> v) noexcept { return detail::made<T>([&](size_t) { return v; }); }
template <numeric_tile T> requires(!std::is_same_v<tile_element_t<T>, __nv_fp8_e8m0>) inline T zeros() noexcept { return full<T>(detail::converted<tile_element_t<T>>(0)); }
template <numeric_tile T> inline T ones() noexcept { return full<T>(detail::converted<tile_element_t<T>>(1)); }
template <integral_tile T> requires((tile_size_v<T> - 1) <= std::numeric_limits<tile_element_t<T>>::max())
inline T iota() noexcept { return detail::made<T>([](size_t i) { return tile_element_t<T>(i); }); }
template <scalar E, tile_like T> requires tile_convertible_to<T, tile_with_element_t<T, E>>
inline tile_with_element_t<T, E> element_cast(T x) noexcept {
  return detail::made<tile_with_element_t<T, E>>([&](size_t i) { return detail::converted<std::remove_cv_t<E>>(detail::Access::all(x)[i]); });
}
namespace detail {
template <class To, class From, rounding_mode M> consteval bool casts_by() {
  using enum rounding_mode;
  if (std::is_same_v<To, __nv_fp8_e4m3> || std::is_same_v<To, __nv_fp4_e2m1>) return M == round_ties_to_even;
  if (std::is_same_v<To, __nv_fp8_e8m0>) return M == round_toward_zero || M == round_toward_positive;
  if (std::is_same_v<From, float> && std::is_same_v<To, __nv_tf32>) return M == round_ties_to_even || M == round_toward_zero || M == round_ties_to_away;
  if (!narrows<From, To>) return exact<M> || M == round_ties_to_away;
  return exact<M> && (M <= round_toward_zero || std::is_same_v<To, float>);
}
}  // namespace detail
template <scalar E, floating_point_tile T, class..., rounding_mode M>
  requires floating_point_scalar<E> && (detail::casts_by<std::remove_cv_t<E>, tile_element_t<T>, M>())
inline tile_with_element_t<T, E> element_cast(T x, rounding_mode_constant<M>) noexcept {
  return detail::made<tile_with_element_t<T, E>>([&](size_t i) { return detail::converted<std::remove_cv_t<E>, tile_element_t<T>, M>(detail::Access::all(x)[i]); });
}
// To whole numbers. With saturate_finite those of 8 bits end at their own limits, and a NaN gives 0.
template <scalar E, floating_point_tile T, class..., saturation_mode S> requires(detail::whole<std::remove_cv_t<E>> && detail::real<tile_element_t<T>>)
inline tile_with_element_t<T, E> element_cast(T x, saturation_mode_constant<S>) noexcept {
  using To = std::remove_cv_t<E>;
  return detail::made<tile_with_element_t<T, E>>([&](size_t i) {
    const auto v = detail::Access::all(x)[i];
    if (S == saturation_mode::saturate_finite && detail::is_nan(v)) return To(0);
    if constexpr (sizeof(To) == 1 && S == saturation_mode::saturate_finite) {
      const int w = detail::converted<int>(v), most = std::numeric_limits<To>::max(), least = std::numeric_limits<To>::min();
      return To(w > most ? most : w < least ? least : w);
    } else return detail::converted<To>(v);
  });
}
template <scalar E, tile_like T> requires(detail::as_wide<std::remove_cv_t<E>, tile_element_t<T>>)
inline tile_with_element_t<T, E> element_bitcast(T x) noexcept {
  return detail::made<tile_with_element_t<T, E>>([&](size_t i) {
    if constexpr (std::is_same_v<std::remove_cv_t<E>, bool>) {
      const auto w = emu::bits<unsigned char>(detail::Access::all(x)[i]);
      if (w > 1) emu::stop("element_bitcast to bool of a byte that is neither 0 nor 1: a GB10 then has a bool that is true for some uses and false for others");
      return w == 1;
    } else {
      std::remove_cv_t<E> v;
      memcpy(&v, &detail::Access::all(x)[i], sizeof v);
      return v;
    }
  });
}

/* ---- shapes ---- */

template <tile_shape S, tile_like T> requires(tile_size_v<T> == shape_size_v<S>)
inline tile<tile_element_t<T>, std::remove_cv_t<S>> reshape(T x, S = {}) noexcept {
  return detail::made<tile<tile_element_t<T>, std::remove_cv_t<S>>>([&](size_t i) { return detail::Access::all(x)[i]; });
}
template <tile_shape S, tile_like T> requires broadcastable_to<T, S>
inline tile<tile_element_t<T>, S> broadcast(T x, S = {}) noexcept { return detail::made<tile<tile_element_t<T>, S>>([&](size_t i) { return detail::element_at<S>(x, i); }); }
namespace detail {
template <class T> struct Flipped { using type = T; };
template <class E, size_t A, size_t B, size_t... More> struct Flipped<tile<E, shape<A, B, More...>>> { using type = tile<E, shape<B, A, More...>>; };
template <class S> constexpr size_t flat(const Index<S::rank()>& p) {
  size_t at = 0;
  for (size_t i = 0; i < S::rank(); ++i) at = at * S::static_extent(i) + p.at[i];
  return at;
}
template <class S, size_t D, size_t N, class I = std::make_index_sequence<S::rank()>> struct Replaced;
template <class S, size_t D, size_t N, size_t... I> struct Replaced<S, D, N, std::index_sequence<I...>> { using type = shape<(I == D ? N : S::static_extent(I))...>; };
}  // namespace detail
template <tile_like T> using tile_transpose_t = typename detail::Flipped<std::remove_cv_t<T>>::type;
template <tile_like T> inline tile_transpose_t<T> transpose(T x) noexcept {  // the first two dimensions
  if constexpr (tile_rank_v<T> < 2) return x;
  else return detail::made<tile_transpose_t<T>>([&](size_t i) {
    auto p = detail::place<tile_shape_t<tile_transpose_t<T>>>(i);
    std::swap(p.at[0], p.at[1]);
    return detail::Access::all(x)[detail::flat<tile_shape_t<T>>(p)];
  });
}
template <class T, class U, size_t D>
concept concatenation_compatible = tile_like<T> && std::is_same_v<std::remove_cv_t<T>, std::remove_cv_t<U>> && (D < tile_rank_v<T>) && tile_shape<typename detail::Replaced<tile_shape_t<T>, D, 2 * tile_shape_t<T>::static_extent(D)>::type>;
template <tile_like T, tile_like U, size_t D> requires concatenation_compatible<T, U, D>
using concatenation_t = tile<tile_element_t<T>, typename detail::Replaced<tile_shape_t<T>, D, 2 * tile_shape_t<T>::static_extent(D)>::type>;
template <integral auto D, tile_like T, tile_like U> requires(D >= 0) && concatenation_compatible<T, U, size_t(D)>
inline concatenation_t<T, U, size_t(D)> cat(T a, U b, integral_constant<D> = {}) noexcept {
  using S = tile_shape_t<T>;
  return detail::made<concatenation_t<T, U, size_t(D)>>([&](size_t i) {
    auto p = detail::place<tile_shape_t<concatenation_t<T, U, size_t(D)>>>(i);
    const bool second = p.at[D] >= S::static_extent(D);
    if (second) p.at[D] -= uint32_t(S::static_extent(D));
    return detail::Access::all(second ? b : a)[detail::flat<S>(p)];
  });
}
namespace detail {
template <class S, class T> consteval bool divides() {
  if (S::rank() != T::rank()) return false;
  for (size_t i = 0; i < S::rank(); ++i)
    if (T::static_extent(i) % S::static_extent(i)) return false;
  return true;
}
// Element i of part `at` of a tile. Parts lie side by side, and `at` counts them.
template <class S, class T, class... I> inline size_t inside(size_t i, I... at) {
  const size_t part[] = {size_t(at)..., 0};
  auto p = place<S>(i);
  for (size_t d = 0; d < S::rank(); ++d) {
    if (part[d] >= T::static_extent(d) / S::static_extent(d)) emu::stop("extract or insert of a part that the tile does not have");
    p.at[d] += uint32_t(part[d] * S::static_extent(d));
  }
  return flat<T>(p);
}
}  // namespace detail
template <class S, class T> concept extractable_from = tile_shape<S> && tile_like<T> && detail::divides<std::remove_cv_t<S>, tile_shape_t<T>>();
template <tile_shape S, tile_like T, class... I> requires extractable_from<S, T> && (sizeof...(I) == S::rank()) && (std::is_convertible_v<I, size_t> && ...)
inline tile<tile_element_t<T>, S> extract(T x, S, I... at) noexcept {
  return detail::made<tile<tile_element_t<T>, S>>([&](size_t i) { return detail::Access::all(x)[detail::inside<S, tile_shape_t<T>>(i, size_t(at)...)]; });
}
template <tile_like Part, tile_like T, class... I>
  requires extractable_from<tile_shape_t<Part>, T> && (sizeof...(I) == tile_rank_v<Part>) && (std::is_convertible_v<I, size_t> && ...) && non_narrowing_scalar_convertible_to<tile_element_t<Part>, tile_element_t<T>>
[[nodiscard]] inline T insert(T x, Part part, I... at) noexcept {
  for (size_t i = 0; i < tile_size_v<Part>; ++i) detail::Access::all(x)[detail::inside<tile_shape_t<Part>, tile_shape_t<T>>(i, size_t(at)...)] = detail::converted<tile_element_t<T>>(detail::Access::all(part)[i]);
  return x;
}

namespace detail {
template <size_t... I> consteval bool permutes() {
  const size_t all[] = {I..., 0};
  for (size_t v = 0; v < sizeof...(I); ++v) {
    size_t n = 0;
    for (size_t k = 0; k < sizeof...(I); ++k) n += all[k] == v;
    if (n != 1) return false;
  }
  return true;
}
}  // namespace detail
template <size_t... I> requires(detail::permutes<I...>())
struct dimension_map {
  constexpr dimension_map() noexcept = default;
  template <class... T> requires(sizeof...(T) > 0) constexpr explicit dimension_map(T...) noexcept {}
  static constexpr size_t rank() noexcept { return sizeof...(I); }
  static constexpr size_t mapping(size_t n) noexcept {
    const size_t all[] = {I..., 0};
    return all[n];
  }
};
template <auto... V> dimension_map(integral_constant<V>...) -> dimension_map<size_t{V}...>;
namespace detail {
template <class T> inline constexpr bool is_map = false;
template <size_t... I> inline constexpr bool is_map<dimension_map<I...>> = true;
template <class T, class Map> struct Permuted { using type = T; };
template <class E, class S, size_t... I> struct Permuted<tile<E, S>, dimension_map<I...>> { using type = tile<E, shape<S::static_extent(I)...>>; };
template <class E, size_t D, class T> inline constexpr size_t repacked = Shape<T>::static_extent(D) * width<Element<T>> / width<E>;
template <class E, size_t D, class T> consteval bool repacks() {
  if constexpr (D >= Shape<T>::rank()) return false;
  else if constexpr (std::is_same_v<E, Element<T>>) return true;
  else return Shape<T>::static_extent(D) * width<Element<T>> % width<E> == 0 && Shape<T>::static_extent(D) * width<Element<T>> % 8 == 0 && fits_a_tile<typename Replaced<Shape<T>, D, repacked<E, D, T>>::type>();
}
}  // namespace detail
template <tile_like T, class Map> requires detail::is_map<std::remove_cv_t<Map>> && (tile_rank_v<T> == Map::rank())
using tile_permutation_t = typename detail::Permuted<std::remove_cv_t<T>, std::remove_cv_t<Map>>::type;
template <class Map, tile_like T> requires detail::is_map<std::remove_cv_t<Map>> && (Map::rank() == tile_rank_v<T>)
inline tile_permutation_t<T, Map> permute(T x, Map = {}) noexcept {
  using R = tile_permutation_t<T, Map>;
  return detail::made<R>([&](size_t i) {
    const auto to = detail::place<detail::Shape<R>>(i);
    auto from = to;
    for (size_t d = 0; d < Map::rank(); ++d) from.at[Map::mapping(d)] = to.at[d];
    return detail::Access::all(x)[detail::flat<detail::Shape<T>>(from)];
  });
}
// The bits of neighbours along D, the first one lowest, in elements of another size. A bool has one bit, and __nv_fp4_e2m1 four.
template <scalar E, integral auto D, tile_like T> requires(D >= 0) && (detail::repacks<std::remove_cv_t<E>, size_t(D), T>())
inline auto repack(T x, integral_constant<D> = {}) noexcept {
  using From = tile_element_t<T>;
  using To = std::remove_cv_t<E>;
  if constexpr (std::is_same_v<From, To>) return x;
  else {
    using R = tile<To, typename detail::Replaced<tile_shape_t<T>, size_t(D), detail::repacked<To, size_t(D), T>>::type>;
    constexpr size_t from = detail::width<From>, to = detail::width<To>, once = from < to ? from : to;
    return detail::made<R>([&](size_t i) {
      const auto place = detail::place<detail::Shape<R>>(i);
      uint64_t bits = 0;
      for (size_t b = 0; b < to; b += once) {
        const size_t at = place.at[size_t(D)] * to + b;
        auto p = place;
        p.at[size_t(D)] = at / from;
        uint64_t v = 0;
        memcpy(&v, &detail::Access::all(x)[detail::flat<detail::Shape<T>>(p)], sizeof(From));
        v = v >> at % from & ~uint64_t(0) >> (64 - once);
        bits |= v << b;
      }
      To v;
      memcpy(&v, &bits, sizeof v);
      return v;
    });
  }
}

/* ---- what a kernel promises to the compiler. Here a promise that does not hold stops ---- */

namespace detail {
template <class T, class F> inline T holds(const T& x, const char* what, F f) {
  for (size_t i = 0; i < size<Shape<T>>(); ++i)
    if (!f(i, Access::all(x)[i])) emu::stop(what);
  return x;
}
template <class E> consteval bool in_range(__int128 v) { return v >= __int128(std::numeric_limits<E>::min()) && v <= __int128(std::numeric_limits<E>::max()); }
template <auto V> inline constexpr bool power = V > 0 && !((unsigned long long)(V) & ((unsigned long long)(V) - 1));
template <class E> inline __int128 value(E v) { if constexpr (std::is_pointer_v<E>) return uintptr_t(v); else return v; }
}  // namespace detail
template <integral auto Lo, integral auto Hi, integral_tile T>
  requires(!std::is_same_v<tile_element_t<T>, bool>) && (__int128(Lo) <= __int128(Hi)) && (detail::in_range<tile_element_t<T>>(Lo)) && (detail::in_range<std::make_signed_t<tile_element_t<T>>>(Hi))
[[nodiscard]] inline T assume_bounded(T x, integral_constant<Lo> = {}, integral_constant<Hi> = {}) noexcept {
  return detail::holds(x, "assume_bounded: a number outside of the bounds", [](size_t, auto v) { return __int128(v) >= __int128(Lo) && __int128(v) <= __int128(Hi); });
}
template <integral auto Hi, integral_tile T> requires(!std::is_same_v<tile_element_t<T>, bool>) && (detail::in_range<tile_element_t<T>>(Hi)) && (detail::in_range<std::make_signed_t<tile_element_t<T>>>(Hi))
[[nodiscard]] inline T assume_bounded_above(T x, integral_constant<Hi> = {}) noexcept { return detail::holds(x, "assume_bounded_above: a number above the bound", [](size_t, auto v) { return __int128(v) <= __int128(Hi); }); }
template <integral auto Lo, integral_tile T> requires(!std::is_same_v<tile_element_t<T>, bool>) && std::is_signed_v<tile_element_t<T>> && (detail::in_range<tile_element_t<T>>(Lo))
[[nodiscard]] inline T assume_bounded_below(T x, integral_constant<Lo> = {}) noexcept { return detail::holds(x, "assume_bounded_below: a number below the bound", [](size_t, auto v) { return __int128(v) >= __int128(Lo); }); }
template <integral auto N, integral_tile T> requires detail::power<N>
[[nodiscard]] inline T assume_divisible(T x, integral_constant<N> = {}) noexcept { return detail::holds(x, "assume_divisible: a number that is not a multiple", [](size_t, auto v) { return __int128(v) % __int128(N) == 0; }); }
template <integral auto N, pointer_tile T> requires detail::power<N>
[[nodiscard]] inline T assume_aligned(T x, integral_constant<N> = {}) noexcept { return detail::holds(x, "assume_aligned: an address that is not a multiple", [](size_t, auto v) { return uintptr_t(v) % uintptr_t(N) == 0; }); }
namespace detail {
// Along D each number is the one before it and one more, in steps of Stride that start at a multiple of N.
template <auto N, auto Stride, auto D, class T> inline T strided(const T& x, const char* what, __int128 unit) {
  return holds(x, what, [&](size_t i, auto v) {
    auto p = place<Shape<T>>(i);
    const size_t k = p.at[size_t(D)] % size_t(Stride);
    p.at[size_t(D)] -= k;
    const __int128 first = value(Access::all(x)[flat<Shape<T>>(p)]);
    return first % __int128(N) == 0 && value(v) == first + __int128(k) * unit;
  });
}
}  // namespace detail
template <integral auto N, integral auto Stride, integral auto D, integral_tile T> requires detail::power<N> && (Stride > 0) && (D >= 0) && (size_t(D) < tile_rank_v<T>) && std::is_signed_v<tile_element_t<T>>
[[nodiscard]] inline T assume_divisible_strided(T x, integral_constant<N> = {}, integral_constant<Stride> = {}, integral_constant<D> = {}) noexcept {
  return detail::strided<N, Stride, D>(x, "assume_divisible_strided: numbers that do not start at a multiple and go up by 1", 1);
}
template <integral auto N, integral auto Stride, integral auto D, pointer_tile T> requires detail::power<N> && (Stride > 0) && (D >= 0) && (size_t(D) < tile_rank_v<T>)
[[nodiscard]] inline T assume_aligned_strided(T x, integral_constant<N> = {}, integral_constant<Stride> = {}, integral_constant<D> = {}) noexcept {
  using E = std::remove_pointer_t<tile_element_t<T>>;
  constexpr size_t unit = sizeof(std::conditional_t<std::is_void_v<E>, char, E>);
  return detail::strided<N, Stride, D>(x, "assume_aligned_strided: addresses that do not start at a multiple and go up by an element", unit);
}
template <shape_like S, tile_like T> requires(S::rank() == tile_rank_v<T>) && (shape_size_v<S> != 0) && (pointer_tile<T> || integral_tile<T>)
[[nodiscard]] inline T assume_blocked(T x, S = {}) noexcept {
  return detail::holds(x, "assume_blocked: a block with different numbers", [&](size_t i, auto v) {
    auto p = detail::place<detail::Shape<T>>(i);
    for (size_t d = 0; d < S::rank(); ++d) p.at[d] -= p.at[d] % S::static_extent(d);
    return v == detail::Access::all(x)[detail::flat<detail::Shape<T>>(p)];
  });
}

/* ---- reductions along a dimension, which then has an extent of 1, and scans ---- */

template <tile_like T, size_t D> requires(D < tile_rank_v<T>) using reduction_result_t = tile<tile_element_t<T>, typename detail::Replaced<tile_shape_t<T>, D, 1>::type>;
namespace detail {
// The order in which a GB10 adds up a tile of one dimension: rows of 128 one after the other, then the halves of each 32, of each 16 and so on, then what is 64 and 32 apart.
// tileiras takes another order where the numbers lie in another way, and the bits of a rounded sum can then differ.
template <uint32_t N, class E, class Op> inline E folded(E* v, Op op) {
  const auto halve = [&](uint32_t bit) {
    if (bit < N)
      for (uint32_t i = 0; i < N && i < 128; ++i)
        if (!(i & bit)) v[i] = op(v[i], v[i | bit]);
  };
  for (uint32_t i = 128; i < N; ++i) v[i % 128] = op(v[i % 128], v[i]);
  for (uint32_t bit = 16; bit; bit /= 2) halve(bit);
  halve(64), halve(32);
  return v[0];
}
// A scan: within 32 places by distances of 1, 2, 4, 8 and 16, and from one 32 to the next.
template <uint32_t N, bool Back, class E, class Op> inline void scanned(E* v, Op op) {
  const auto at = [&](uint32_t i) -> E& { return v[Back ? N - 1 - i : i]; };
  for (uint32_t block = 0; block < N; block += 32) {
    const uint32_t n = N - block < 32 ? N - block : 32;
    for (uint32_t d = 1; d < n; d *= 2)
      for (uint32_t i = n; i-- > d;) at(block + i) = op(at(block + i - d), at(block + i));
    if (block)
      for (uint32_t i = 0; i < n; ++i) at(block + i) = op(at(block + i), at(block - 1));
  }
}
template <size_t D, class T, class Op> inline reduction_result_t<T, D> reduced(const T& x, Op op) {
  using R = reduction_result_t<T, D>;
  constexpr uint32_t n = Shape<T>::static_extent(D);
  return made<R>([&](size_t i) {
    auto p = place<Shape<R>>(i);
    Element<T> v[n];
    for (uint32_t k = 0; k < n; ++k) p.at[D] = k, v[k] = Access::all(x)[flat<Shape<T>>(p)];
    return folded<n>(v, op);
  });
}
// f(a line along D, the same line of the result), for each line.
template <size_t D, class T, class F> inline T by_line(const T& x, F f) {
  constexpr uint32_t n = Shape<T>::static_extent(D);
  using One = typename Replaced<Shape<T>, D, 1>::type;
  T r;
  for (size_t i = 0; i < size<One>(); ++i) {
    auto p = place<One>(i);
    Element<T> v[n];
    for (uint32_t k = 0; k < n; ++k) p.at[D] = k, v[k] = Access::all(x)[flat<Shape<T>>(p)];
    f(v);
    for (uint32_t k = 0; k < n; ++k) p.at[D] = k, Access::all(r)[flat<Shape<T>>(p)] = v[k];
  }
  return r;
}
}  // namespace detail
#define CUDA_EMU_TILE_REDUCE(NAME, KIND, HOW)                                                     \
  template <integral auto D, KIND T> requires(D >= 0) && (size_t(D) < tile_rank_v<T>)             \
  inline reduction_result_t<T, size_t(D)> NAME(T x, integral_constant<D> = {}) noexcept { return detail::reduced<size_t(D)>(x, [](auto a, auto b) { return detail::HOW::of(a, b); }); }
CUDA_EMU_TILE_REDUCE(reduce_bitand, integral_tile, And) CUDA_EMU_TILE_REDUCE(reduce_bitor, integral_tile, Or) CUDA_EMU_TILE_REDUCE(reduce_bitxor, integral_tile, Xor)
CUDA_EMU_TILE_REDUCE(reduce_max, arithmetic_tile, Extreme<true>) CUDA_EMU_TILE_REDUCE(reduce_min, arithmetic_tile, Extreme<false>)
CUDA_EMU_TILE_REDUCE(sum, arithmetic_tile, Add) CUDA_EMU_TILE_REDUCE(prod, arithmetic_tile, Mul)
#undef CUDA_EMU_TILE_REDUCE
template <integral auto D, bool_tile_convertible T> requires(D >= 0) && (size_t(D) < tile_rank_v<T>)
inline reduction_result_t<tile_with_element_t<T, bool>, size_t(D)> all_of(T x, integral_constant<D> = {}) noexcept { return detail::reduced<size_t(D)>(element_cast<bool>(x), [](bool a, bool b) { return a && b; }); }
template <integral auto D, bool_tile_convertible T> requires(D >= 0) && (size_t(D) < tile_rank_v<T>)
inline reduction_result_t<tile_with_element_t<T, bool>, size_t(D)> any_of(T x, integral_constant<D> = {}) noexcept { return detail::reduced<size_t(D)>(element_cast<bool>(x), [](bool a, bool b) { return a || b; }); }

#define CUDA_EMU_TILE_REDUCE_EXTREME(NAME, LARGER)                                                                                                                              \
  template <integral auto D, nan_propagation_mode N = default_nan_propagation_mode(), subnormals_rounding_mode S = default_subnormals_rounding_mode(), arithmetic_tile T>        \
    requires(D >= 0) && (size_t(D) < tile_rank_v<T>) && basic_floating_point_tile<T> && detail::flushes<S, T>                                                                     \
  inline reduction_result_t<T, size_t(D)> NAME(T x, integral_constant<D>, nan_propagation_mode_constant<N>, subnormals_rounding_mode_constant<S> = {}) noexcept {                 \
    return detail::reduced<size_t(D)>(x, [](auto a, auto b) { return detail::Extreme<LARGER, N == nan_propagation_mode::propagate_nan>::of(detail::flush<S>(a), detail::flush<S>(b)); }); \
  }
CUDA_EMU_TILE_REDUCE_EXTREME(reduce_max, true) CUDA_EMU_TILE_REDUCE_EXTREME(reduce_min, false)
#undef CUDA_EMU_TILE_REDUCE_EXTREME
namespace detail {
template <bool Larger, class E> inline bool beats(E a, E b) {
  if constexpr (real<E>) if (is_nan(b)) return !is_nan(a);
  return order(a, b) == (Larger ? 1 : -1);
}
template <class Op, rounding_mode M, subnormals_rounding_mode S> struct Rounded {
  template <class E> E operator()(E a, E b) const {
    return rounded_by<S>([](auto format, auto x, auto y) { return Op::template in<typename decltype(format)::type, toward<M>>(x, y); }, flush<S>(a), flush<S>(b));
  }
};
}  // namespace detail
#define CUDA_EMU_TILE_SCAN(REDUCE, SCAN, HOW)                                                                                                                                    \
  template <integral auto D, rounding_mode M = default_rounding_mode(), subnormals_rounding_mode S = default_subnormals_rounding_mode(), arithmetic_tile T>                      \
    requires(D >= 0) && (size_t(D) < tile_rank_v<T>) && detail::rounds<M, T> && detail::flushes<S, T>                                                                            \
  inline reduction_result_t<T, size_t(D)> REDUCE(T x, integral_constant<D>, rounding_mode_constant<M>, subnormals_rounding_mode_constant<S> = {}) noexcept {                     \
    return detail::reduced<size_t(D)>(x, detail::Rounded<detail::HOW, M, S>());                                                                                                  \
  }                                                                                                                                                                              \
  template <integral auto D, scan_direction W = scan_direction::forward, arithmetic_tile T> requires(D >= 0) && (size_t(D) < tile_rank_v<T>)                                     \
  inline T SCAN(T x, integral_constant<D> = {}, scan_direction_constant<W> = {}) noexcept {                                                                                      \
    return detail::by_line<size_t(D)>(x, [](auto& v) { detail::scanned<std::extent_v<std::remove_reference_t<decltype(v)>>, W == scan_direction::backward>(v, [](auto a, auto b) { return detail::HOW::of(a, b); }); }); \
  }                                                                                                                                                                              \
  template <integral auto D, rounding_mode M = default_rounding_mode(), subnormals_rounding_mode S = default_subnormals_rounding_mode(), scan_direction W = scan_direction::forward, arithmetic_tile T> \
    requires(D >= 0) && (size_t(D) < tile_rank_v<T>) && detail::rounds<M, T> && detail::flushes<S, T>                                                                            \
  inline T SCAN(T x, integral_constant<D>, rounding_mode_constant<M>, subnormals_rounding_mode_constant<S> = {}, scan_direction_constant<W> = {}) noexcept {                     \
    return detail::by_line<size_t(D)>(x, [](auto& v) { detail::scanned<std::extent_v<std::remove_reference_t<decltype(v)>>, W == scan_direction::backward>(v, detail::Rounded<detail::HOW, M, S>()); }); \
  }
CUDA_EMU_TILE_SCAN(sum, partial_sum, Add) CUDA_EMU_TILE_SCAN(prod, partial_prod, Mul)
#undef CUDA_EMU_TILE_SCAN
// The first place of the largest or smallest number. A NaN is not one.
#define CUDA_EMU_TILE_PLACE(NAME, LARGER)                                                                                                       \
  template <integral auto D, arithmetic_tile T> requires(D >= 0) && (size_t(D) < tile_rank_v<T>)                                                \
  inline reduction_result_t<tile_with_element_t<T, typename T::index_type>, size_t(D)> NAME(T x, integral_constant<D> = {}) noexcept {          \
    using R = reduction_result_t<tile_with_element_t<T, typename T::index_type>, size_t(D)>;                                                    \
    return detail::made<R>([&](size_t i) {                                                                                                      \
      auto p = detail::place<detail::Shape<R>>(i);                                                                                              \
      const auto number = [&](uint32_t k) { return p.at[size_t(D)] = k, detail::Access::all(x)[detail::flat<detail::Shape<T>>(p)]; };           \
      uint32_t best = 0;                                                                                                                        \
      for (uint32_t k = 1; k < detail::Shape<T>::static_extent(size_t(D)); ++k)                                                                 \
        if (detail::beats<LARGER>(number(k), number(best))) best = k;                                                             \
      return typename T::index_type(best);                                                                                                      \
    });                                                                                                                                         \
  }
CUDA_EMU_TILE_PLACE(max_element, true) CUDA_EMU_TILE_PLACE(min_element, false)
#undef CUDA_EMU_TILE_PLACE

/* ---- functions of <math.h>: what a GB10 gives. FP16 and BF16 go by way of FP32. Of FP64 there are roots and whole numbers only ---- */

namespace detail {
template <class T> inline constexpr bool short_real = real<Element<T>> && !std::is_same_v<Element<T>, double>;
template <class T, class F> inline T by_float(const T& x, F f) {
  using E = Element<T>;
  return made<T>([&](size_t i) { return converted<E>(f(converted<float>(Access::all(x)[i]))); });
}
template <rounding_mode M> inline constexpr bool unit = M == rounding_mode::round_full || M == rounding_mode::round_approximate;
}  // namespace detail
#define CUDA_EMU_TILE_FUNCTION(NAME, WHICH) \
  template <basic_floating_point_tile T> requires detail::short_real<T> inline T NAME(T x) noexcept { return detail::by_float(x, [](float v) { return emu::tile_math::of(emu::tile_math::One::WHICH, v); }); }
CUDA_EMU_TILE_FUNCTION(sin, kSin) CUDA_EMU_TILE_FUNCTION(cos, kCos) CUDA_EMU_TILE_FUNCTION(tan, kTan) CUDA_EMU_TILE_FUNCTION(sinh, kSinh) CUDA_EMU_TILE_FUNCTION(cosh, kCosh)
CUDA_EMU_TILE_FUNCTION(log, kLog) CUDA_EMU_TILE_FUNCTION(log2, kLog2)
#undef CUDA_EMU_TILE_FUNCTION
#define CUDA_EMU_TILE_FUNCTION(NAME, WHICH, FAST)                                                                                                                                              \
  template <rounding_mode M = rounding_mode::round_full, basic_floating_point_tile T> requires detail::short_real<T> && (M == rounding_mode::round_full || (M == rounding_mode::round_approximate && std::is_same_v<tile_element_t<T>, float>)) \
  inline T NAME(T x, rounding_mode_constant<M> = {}) noexcept { return detail::by_float(x, [](float v) { return emu::tile_math::of(M == rounding_mode::round_full ? emu::tile_math::One::WHICH : emu::tile_math::One::FAST, v); }); }
CUDA_EMU_TILE_FUNCTION(exp, kExp, kExpFast) CUDA_EMU_TILE_FUNCTION(tanh, kTanh, kTanhFast)
#undef CUDA_EMU_TILE_FUNCTION
#define CUDA_EMU_TILE_FUNCTION(NAME, WHICH)                                                                                                                                                    \
  template <subnormals_rounding_mode S = default_subnormals_rounding_mode(), basic_floating_point_tile T> requires detail::short_real<T> && detail::flushes<S, T>                              \
  inline T NAME(T x, subnormals_rounding_mode_constant<S> = {}) noexcept {                                                                                                                     \
    return detail::by_float(x, [](float v) { return emu::tile_math::of(emu::tile_math::One::WHICH, v, S == subnormals_rounding_mode::round_subnormals_to_zero); });                            \
  }
CUDA_EMU_TILE_FUNCTION(exp2, kExp2) CUDA_EMU_TILE_FUNCTION(rsqrt, kInverseRoot)
#undef CUDA_EMU_TILE_FUNCTION
template <rounding_mode M = default_rounding_mode(), subnormals_rounding_mode S = default_subnormals_rounding_mode(), basic_floating_point_tile T>
  requires(detail::exact<M> || (M == rounding_mode::round_approximate && std::is_same_v<tile_element_t<T>, float>)) && detail::flushes<S, T>
inline T sqrt(T x, rounding_mode_constant<M> = {}, subnormals_rounding_mode_constant<S> = {}) noexcept {
  return detail::made<T>([&](size_t i) {
    const auto v = detail::Access::all(x)[i];
    if constexpr (M == rounding_mode::round_approximate) return emu::tile_math::of(emu::tile_math::One::kRootFast, v, S == subnormals_rounding_mode::round_subnormals_to_zero);
    else return detail::rounded_by<S>([](auto format, auto w) { return emu::rounding::sqrt<typename decltype(format)::type, detail::toward<M>>(w); }, detail::flush<S>(v));
  });
}
namespace detail {
template <bool Up, class E> inline E to_whole(E v) {
  using F = Real<E>;
  using B = typename F::Bits;
  const B w = emu::bits<B>(v), sign = B(w & B(B(1) << (F::M + F::E)));
  if (is_nan(v)) return with_sign(v, false);
  const int e = int(B(w << 1) >> (F::M + 1)) - ((1 << (F::E - 1)) - 1);
  if (e >= F::M) return v;
  const bool negative = sign != 0;
  if (e < 0) return B(w << 1) == 0 || negative == Up ? emu::bits<E>(sign) : emu::bits<E>(B(sign | B((B(1) << (F::E - 1)) - 1) << F::M));
  const B below = B((B(1) << (F::M - e)) - 1);
  return !(w & below) ? v : emu::bits<E>(B((negative == Up ? w : B(w + below)) & B(~below)));
}
}  // namespace detail
template <basic_floating_point_tile T> inline T ceil(T x) noexcept { return detail::made<T>([&](size_t i) { return detail::to_whole<true>(detail::Access::all(x)[i]); }); }
template <basic_floating_point_tile T> inline T floor(T x) noexcept { return detail::made<T>([&](size_t i) { return detail::to_whole<false>(detail::Access::all(x)[i]); }); }
namespace detail {
template <class R, class L, class T, class F> inline R two_by_float(const L& a, const T& b, F f) {
  using E = Element<R>;
  return made<R>([&](size_t i) { return converted<E>(f(converted<float>(converted<E>(element_at<Shape<R>>(a, i))), converted<float>(converted<E>(element_at<Shape<R>>(b, i))))); });
}
}  // namespace detail
template <basic_floating_point_tile L, arithmetic_tile R> requires arithmetic_tile_convertible<L, R> && detail::short_real<arithmetic_tile_conversion_t<L, R>>
inline arithmetic_tile_conversion_t<L, R> pow(L base, R exponent) noexcept {
  return detail::two_by_float<arithmetic_tile_conversion_t<L, R>>(base, exponent, [](float x, float y) { return emu::tile_math::of(emu::tile_math::Two::kPow, x, y); });
}
template <arithmetic_tile L, arithmetic_tile R> requires arithmetic_tile_convertible<L, R> && detail::short_real<arithmetic_tile_conversion_t<L, R>>
inline arithmetic_tile_conversion_t<L, R> atan2(L y, R x) noexcept {
  return detail::two_by_float<arithmetic_tile_conversion_t<L, R>>(y, x, [](float v, float w) { return emu::tile_math::of(emu::tile_math::Two::kAtan2, v, w); });
}
template <basic_floating_point_tile L, integral_tile R>
  requires broadcast_compatible<L, R> && detail::short_real<L> && ((std::is_signed_v<tile_element_t<R>> && sizeof(tile_element_t<R>) <= 4) || std::is_same_v<tile_element_t<R>, bool>)
inline mutual_broadcast_t<L, R, tile_element_t<L>> powi(L base, R exponent) noexcept {
  using T = mutual_broadcast_t<L, R, tile_element_t<L>>;
  using S = detail::Shape<T>;
  return detail::made<T>([&](size_t i) { return detail::converted<tile_element_t<T>>(emu::tile_math::power(detail::converted<float>(detail::element_at<S>(base, i)), int(detail::element_at<S>(exponent, i)))); });
}
// A quotient by way of the approximate reciprocal.
template <rounding_mode M, subnormals_rounding_mode S = default_subnormals_rounding_mode(), arithmetic_tile L, arithmetic_tile R>
  requires arithmetic_tile_convertible<L, R> && detail::unit<M> && std::is_same_v<tile_element_t<arithmetic_tile_conversion_t<L, R>>, float>
inline arithmetic_tile_conversion_t<L, R> div(L a, R b, rounding_mode_constant<M>, subnormals_rounding_mode_constant<S> = {}) noexcept {
  return detail::two_by_float<arithmetic_tile_conversion_t<L, R>>(a, b, [](float x, float y) {
    return emu::tile_math::of(M == rounding_mode::round_full ? emu::tile_math::Two::kQuotientFull : emu::tile_math::Two::kQuotientFast, x, y, S == subnormals_rounding_mode::round_subnormals_to_zero);
  });
}

/* ---- products of matrices ---- */

namespace detail {
template <class T, size_t D> inline constexpr size_t extent_v = Shape<T>::static_extent(D);
template <class E> struct Product { using type = int32_t; };
template <> struct Product<__half> { using type = __half; };
template <> struct Product<__nv_bfloat16> { using type = float; };
template <> struct Product<__nv_fp8_e4m3> { using type = __half; };
template <> struct Product<__nv_tf32> { using type = float; };
template <> struct Product<float> { using type = float; };
template <> struct Product<double> { using type = double; };
template <class E> inline constexpr bool eight = whole<E> && sizeof(E) == 1 && !std::is_same_v<E, bool>;
template <class E, class C> consteval bool adds_to() {
  if (eight<E>) return whole<C> && std::is_signed_v<C> && sizeof(C) == 4;
  if (std::is_same_v<E, __half> || std::is_same_v<E, __nv_fp8_e4m3>) return std::is_same_v<C, __half> || std::is_same_v<C, float>;
  if (std::is_same_v<E, double>) return std::is_same_v<C, double>;
  return (real<E> || std::is_same_v<E, __nv_tf32>) && std::is_same_v<C, float>;
}
template <class L, class R> struct ProductShape { using type = shape<extent_v<L, 0>, extent_v<R, 1>>; };
template <class L, class R> requires(Shape<L>::rank() == 3)
struct ProductShape<L, R> { using type = shape<(extent_v<L, 0> > extent_v<R, 0> ? extent_v<L, 0> : extent_v<R, 0>), extent_v<L, 1>, extent_v<R, 2>>; };
template <class L, class R> consteval bool fits_together();
template <class L, class R> consteval bool multiplies() {
  using E = Element<L>;
  if (!((eight<E> && eight<Element<R>>) || ((real<E> || std::is_same_v<E, __nv_fp8_e4m3> || std::is_same_v<E, __nv_tf32>) && std::is_same_v<E, Element<R>>))) return false;
  return fits_together<L, R>();
}
template <class L, class R> consteval bool fits_together() {
  constexpr size_t rank = Shape<L>::rank();
  if constexpr (rank != Shape<R>::rank() || (rank != 2 && rank != 3)) return false;
  else if constexpr (extent_v<L, rank - 1> != extent_v<R, rank - 2>) return false;
  else if constexpr (rank == 3 && extent_v<L, 0> != 1 && extent_v<R, 0> != 1 && extent_v<L, 0> != extent_v<R, 0>) return false;
  else return fits_a_tile<typename ProductShape<L, R>::type>();
}
template <class L, class R, class C> consteval bool fits_onto();
template <class L, class R, class C> consteval bool multiplies_onto() {
  if constexpr (!multiplies<L, R>()) return false;
  else return fits_onto<L, R, C>() && adds_to<Element<L>, Element<C>>();
}
template <class L, class R, class C> consteval bool fits_onto() {
  constexpr size_t rank = Shape<L>::rank();
  if constexpr (!fits_together<L, R>()) return false;
  else if constexpr (rank != Shape<C>::rank()) return false;
  else if constexpr (extent_v<L, rank - 2> != extent_v<C, rank - 2> || extent_v<R, rank - 1> != extent_v<C, rank - 1>) return false;
  else if constexpr (rank == 3 && ((extent_v<L, 0> != 1 && extent_v<L, 0> != extent_v<C, 0>) || (extent_v<R, 0> != 1 && extent_v<R, 0> != extent_v<C, 0>))) return false;
  else return true;
}
}  // namespace detail
template <class L, class R> concept matmul_compatible = numeric_tile<L> && numeric_tile<R> && detail::multiplies<L, R>();
template <class L, class R, class C> concept mma_compatible = numeric_tile<L> && numeric_tile<R> && numeric_tile<C> && detail::multiplies_onto<L, R, C>();
template <numeric_tile L, numeric_tile R> requires matmul_compatible<L, R>
using matmul_result_t = tile<typename detail::Product<tile_element_t<L>>::type, typename detail::ProductShape<L, R>::type>;
namespace detail {
// tileiras takes tensor cores for a product that gives four warps a fragment each, of 8 x 8 for FP64 and 16 x 8 for the shorter types. FP32 has none.
template <class E> consteval bool on_cores(size_t batch, size_t m, size_t n, size_t depth) {
  if (std::is_same_v<E, float>) return false;
  const size_t rows = sizeof(E) == 8 ? 8 : 16, products = sizeof(E) == 8 || std::is_same_v<E, __nv_tf32> ? 4 : whole<E> ? 16 : 8;
  return m % rows == 0 && n % 8 == 0 && depth % products == 0 && batch * m * n >= 4 * rows * 8;
}
// C + A B, as a GB10 has it (tests/tile_cxx/README.md).
//   Tensor cores: starts with C. FP16 and BF16 take 16 products at once, FP8 32 and TF32 8, whole numbers 32 or 16 and end at the limits of 32 bits, FP64 one after the other, each fused.
//   Else: one product after the other, each fused, in FP32 or FP64. C comes last. Of BF16 every second product is rounded first, which shows where it leaves the range of FP32, if the result
//   has fewer than 512 elements. Whole numbers wrap.
template <class T, bool Onto, class L, class R> inline T multiplied(const L& a, const R& b, const T& c) {
  using E = Element<L>;
  using To = Element<T>;
  constexpr size_t rank = Shape<L>::rank(), m = extent_v<L, rank - 2>, n = extent_v<R, rank - 1>, depth = extent_v<L, rank - 1>;
  constexpr size_t batch = size<Shape<T>>() / (m * n);
  T d;
  for (size_t at = 0; at < batch * m * n; ++at) {
    const size_t q = at / (m * n), i = at / n % m, j = at % n;
    // TF32 with 4 products an element: tileiras of 13.5 gives the lower 8 rows of a fragment the factors of the upper 8, in each layout, and so these sums are not A B
    const size_t row = std::is_same_v<E, __nv_tf32> && depth == 4 && on_cores<E>(batch, m, n, depth) ? i & ~size_t(8) : i;
    const auto* const x = Access::all(a) + (rank == 3 && size<Shape<L>>() == m * depth ? 0 : q) * m * depth + row * depth;
    const auto* const y = Access::all(b) + (rank == 3 && size<Shape<R>>() == depth * n ? 0 : q) * depth * n + j;
    const To start = Onto ? Access::all(c)[at] : To();
    To& to = Access::all(d)[at];
    if constexpr (whole<E>) {
      constexpr bool cores = on_cores<E>(batch, m, n, depth);
      constexpr size_t step = !cores ? depth : depth % 32 ? 16 : 32;
      int64_t s = start;
      for (size_t k = 0; k < depth; ++k) {
        s += int32_t(x[k]) * int32_t(y[k * n]);
        if (cores && (k + 1) % step == 0) s = s > INT32_MAX ? INT32_MAX : s < INT32_MIN ? INT32_MIN : s;
      }
      to = To(uint32_t(s));
    } else if constexpr (sizeof(E) < 8 && on_cores<E>(batch, m, n, depth)) {
      constexpr bool half = std::is_same_v<To, __half>;
      using Word = typename Real<To>::Bits;
      uint32_t s = emu::bits<Word>(start);
      using Code = std::conditional_t<sizeof(E) == 4, uint32_t, std::conditional_t<sizeof(E) == 2, uint16_t, uint8_t>>;
      constexpr emu::mma::Type type = std::is_same_v<E, __half> ? emu::mma::Type::f16 : std::is_same_v<E, __nv_bfloat16> ? emu::mma::Type::bf16 : std::is_same_v<E, __nv_tf32> ? emu::mma::Type::tf32 : emu::mma::Type::e4m3;
      constexpr size_t most = 32 / sizeof(E), step = depth < most ? depth : most;
      for (size_t k = 0; k < depth; k += step)
        s = emu::mma::together(type, half, s, int(step), [&](int z) { return uint32_t(emu::bits<Code>(x[k + z])); }, [&](int z) { return uint32_t(emu::bits<Code>(y[(k + z) * n])); });
      to = emu::bits<To>(Word(s));
    } else {
      using Wide = std::conditional_t<sizeof(E) == 8, double, float>;
      const bool first = Onto && sizeof(E) == 8 && on_cores<E>(batch, m, n, depth);
      Wide s = first ? converted<Wide>(start) : Wide(0);
      for (size_t k = 0; k < depth; ++k) {
        const Wide u = converted<Wide>(x[k]), v = converted<Wide>(y[k * n]);
        if (sizeof(E) == 2 && batch * m * n < 512 && k % 2 == 0) s = emu::rounding::add<Real<Wide>, emu::rounding::rn>(s, emu::rounding::mul<Real<Wide>, emu::rounding::rn>(u, v));
        else s = emu::rounding::fma<Real<Wide>, emu::rounding::rn>(u, v, s);
      }
      if (Onto && !first) s = emu::rounding::add<Real<Wide>, emu::rounding::rn>(s, converted<Wide>(start));
      to = converted<To>(s);
    }
  }
  return d;
}
}  // namespace detail
template <numeric_tile L, numeric_tile R> requires matmul_compatible<L, R>
inline matmul_result_t<L, R> matmul(L a, R b) noexcept { using T = matmul_result_t<L, R>; return detail::multiplied<T, false>(a, b, T()); }
template <numeric_tile L, numeric_tile R, numeric_tile C> requires mma_compatible<L, R, C>
inline C mma(L a, R b, C c) noexcept { return detail::multiplied<C, true>(a, b, c); }

// Factors of 8 or 4 bits in groups of V along K, each group of a row of A and of a column of B with a scale.
namespace detail {
template <class L, class X, class R, class Y, class C> consteval bool scales() {
  constexpr size_t rank = Shape<L>::rank();
  if constexpr (Shape<X>::rank() != rank || Shape<Y>::rank() != rank || (rank != 2 && rank != 3)) return false;
  else if constexpr (!fits_onto<L, R, C>()) return false;
  else {
    using E = Element<L>;
    using S = Element<X>;
    constexpr size_t depth = extent_v<L, rank - 1>, groups = extent_v<X, rank - 1>, v = depth / groups;
    if (!std::is_same_v<E, Element<R>> || !std::is_same_v<S, Element<Y>> || !std::is_same_v<Element<C>, float> || depth % groups) return false;
    if (extent_v<X, rank - 2> != extent_v<L, rank - 2> || extent_v<Y, rank - 1> != extent_v<R, rank - 1> || extent_v<Y, rank - 2> != groups) return false;
    if constexpr (rank == 3) if ((extent_v<X, 0> != 1 && extent_v<X, 0> != extent_v<C, 0>) || (extent_v<Y, 0> != 1 && extent_v<Y, 0> != extent_v<C, 0>)) return false;
    if (std::is_same_v<E, __nv_fp8_e4m3>) return std::is_same_v<S, __nv_fp8_e8m0> && v == 32;
    return std::is_same_v<E, __nv_fp4_e2m1> && ((std::is_same_v<S, __nv_fp8_e8m0> && (v == 16 || v == 32)) || (std::is_same_v<S, __nv_fp8_e4m3> && v == 16));
  }
}
}  // namespace detail
template <numeric_tile L, numeric_tile X, numeric_tile R, numeric_tile Y, numeric_tile C> requires(detail::scales<L, X, R, Y, C>())
inline C scaled_mma(L a, X scale_a, R b, Y scale_b, C c) noexcept {
  using E = tile_element_t<L>;
  using S = tile_element_t<X>;
  constexpr size_t rank = tile_rank_v<L>, m = detail::extent_v<L, rank - 2>, n = detail::extent_v<R, rank - 1>, depth = detail::extent_v<L, rank - 1>, groups = detail::extent_v<X, rank - 1>, v = depth / groups;
  constexpr size_t batch = tile_size_v<C> / (m * n), once = std::is_same_v<E, __nv_fp4_e2m1> ? 64 : 32;
  C d;
  for (size_t q = 0; q < batch; ++q) {
    const auto part = [&](const auto& x, size_t each) { return detail::Access::all(x) + (tile_size_v<std::remove_cvref_t<decltype(x)>> == each ? 0 : q * each); };
    const E *const x = part(a, m * depth), *const y = part(b, depth * n);
    const S *const p = part(scale_a, m * groups), *const r = part(scale_b, groups * n);
    const float* const start = detail::Access::all(c) + q * m * n;
    float* const to = detail::Access::all(d) + q * m * n;
    if constexpr (m % 16 == 0 && n % 8 == 0 && depth % once == 0 && batch * m * n >= 512) {
      constexpr emu::mma::Form form = std::is_same_v<E, __nv_fp8_e4m3>   ? emu::mma::form("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0")
                                      : std::is_same_v<S, __nv_fp8_e4m3> ? emu::mma::form("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3")
                                      : v == 16                          ? emu::mma::form("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue8m0")
                                                                         : emu::mma::form("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0");
      static_assert(!form.refused);
      const auto code = [](auto e) { return emu::bits<uint8_t>(e); };
      for (size_t i = 0; i < m; i += 16)
        for (size_t j = 0; j < n; j += 8) {
          uint32_t sum[16][8];
          for (int row = 0; row < 16; ++row) for (int column = 0; column < 8; ++column) sum[row][column] = emu::bits<uint32_t>(start[(i + row) * n + j + column]);
          for (size_t k = 0; k < depth; k += once) {
            uint8_t left[16 * once], right[8 * once], up[16 * 4], down[8 * 4];
            for (size_t row = 0; row < 16; ++row) for (size_t z = 0; z < once; ++z) left[row * once + z] = code(x[(i + row) * depth + k + z]);
            for (size_t column = 0; column < 8; ++column) for (size_t z = 0; z < once; ++z) right[column * once + z] = code(y[(k + z) * n + j + column]);
            for (size_t g = 0; g < once / v; ++g) {
              for (size_t row = 0; row < 16; ++row) up[4 * row + g] = code(p[(i + row) * groups + k / v + g]);
              for (size_t column = 0; column < 8; ++column) down[4 * column + g] = code(r[(k / v + g) * n + j + column]);
            }
            emu::mma::fragment(form, sum, left, right, up, down);
          }
          for (int row = 0; row < 16; ++row) for (int column = 0; column < 8; ++column) to[(i + row) * n + j + column] = emu::bits<float>(sum[row][column]);
        }
    } else {
      for (size_t i = 0; i < m; ++i)
        for (size_t j = 0; j < n; ++j) {
          float s = 0;
          for (size_t k = 0; k < depth; ++k) {
            const float scale = emu::rounding::mul<detail::Real<float>, emu::rounding::rn>(detail::converted<float>(p[i * groups + k / v]), detail::converted<float>(r[k / v * n + j]));
            s = emu::rounding::fma<detail::Real<float>, emu::rounding::rn>(emu::rounding::mul<detail::Real<float>, emu::rounding::rn>(detail::converted<float>(x[i * depth + k]), scale), detail::converted<float>(y[k * n + j]), s);
          }
          to[i * n + j] = emu::rounding::add<detail::Real<float>, emu::rounding::rn>(s, start[i * n + j]);
        }
    }
  }
  return d;
}

/* ---- the block, and memory ---- */

inline uint3 bid() noexcept { return emu::running_lane(), emu::B.idx; }
inline dim3 num_blocks() noexcept { return emu::running_lane(), emu::B.grid; }

namespace detail {
template <class E> inline void reachable(const E* p) {
  if (!p) emu::stop("a tile in memory at a null address");
  if (uintptr_t(p) % alignof(E)) emu::stop("a tile in memory that is not aligned to its elements");
}
}  // namespace detail
template <loadable_tile T> inline tile_load_t<T> load(T from) noexcept {
  return detail::made<tile_load_t<T>>([&](size_t i) { return detail::reachable(detail::Access::all(from)[i]), *detail::Access::all(from)[i]; });
}
template <loadable_tile T, bool_tile_convertible M, tile_like P>
  requires broadcastable_to<M, tile_shape_t<T>> && broadcastable_to<P, tile_shape_t<T>> && non_narrowing_scalar_convertible_to<tile_element_t<P>, tile_element_t<tile_load_t<T>>>
inline tile_load_t<T> load_masked(T from, M mask, P padding) noexcept {
  using S = detail::Shape<T>;
  return detail::made<tile_load_t<T>>([&](size_t i) {
    if (!detail::converted<bool>(detail::element_at<S>(mask, i))) return detail::converted<tile_element_t<tile_load_t<T>>>(detail::element_at<S>(padding, i));
    return detail::reachable(detail::Access::all(from)[i]), *detail::Access::all(from)[i];
  });
}
template <storeable_tile T, non_narrowing_tile_convertible_to<tile_load_t<T>> V> inline void store(T to, V values) noexcept {
  for (size_t i = 0; i < tile_size_v<T>; ++i) detail::reachable(detail::Access::all(to)[i]), *detail::Access::all(to)[i] = detail::converted<tile_element_t<tile_load_t<T>>>(detail::Access::all(values)[i]);
}
template <storeable_tile T, non_narrowing_tile_convertible_to<tile_load_t<T>> V, bool_tile_convertible M> requires broadcastable_to<M, tile_shape_t<T>>
inline void store_masked(T to, V values, M mask) noexcept {
  for (size_t i = 0; i < tile_size_v<T>; ++i)
    if (detail::converted<bool>(detail::element_at<detail::Shape<T>>(mask, i))) detail::reachable(detail::Access::all(to)[i]), *detail::Access::all(to)[i] = detail::converted<tile_element_t<tile_load_t<T>>>(detail::Access::all(values)[i]);
}

template <memory_order O, thread_scope W = default_thread_scope(), loadable_tile T> requires read_memory_order<O>
inline tile_load_t<T> atomic_load(T from, memory_order_constant<O> = {}, thread_scope_constant<W> = {}) noexcept { return load(from); }
template <memory_order O, thread_scope W = default_thread_scope(), loadable_tile T, bool_tile_convertible M, tile_like P>
  requires read_memory_order<O> && broadcastable_to<M, tile_shape_t<T>> && broadcastable_to<P, tile_shape_t<T>> && non_narrowing_scalar_convertible_to<tile_element_t<P>, tile_element_t<tile_load_t<T>>>
inline tile_load_t<T> atomic_load_masked(T from, M mask, P padding, memory_order_constant<O> = {}, thread_scope_constant<W> = {}) noexcept { return load_masked(from, mask, padding); }
template <memory_order O, thread_scope W = default_thread_scope(), storeable_tile T, non_narrowing_tile_convertible_to<tile_load_t<T>> V> requires write_memory_order<O>
inline void atomic_store(T to, V values, memory_order_constant<O> = {}, thread_scope_constant<W> = {}) noexcept { store(to, values); }
template <memory_order O, thread_scope W = default_thread_scope(), storeable_tile T, non_narrowing_tile_convertible_to<tile_load_t<T>> V, bool_tile_convertible M> requires write_memory_order<O> && broadcastable_to<M, tile_shape_t<T>>
inline void atomic_store_masked(T to, V values, M mask, memory_order_constant<O> = {}, thread_scope_constant<W> = {}) noexcept { store_masked(to, values, mask); }
namespace detail {
template <class E> inline constexpr bool wide = whole<E> && sizeof(E) >= 4;
template <class E> inline constexpr bool swaps = wide<E> || std::is_same_v<E, float> || std::is_same_v<E, double>;
template <class E> inline constexpr bool adds = wide<E> || real<E>;
constexpr emu::atomics::Scope in(thread_scope w) { return w == thread_scope::block ? emu::atomics::BLOCK : w == thread_scope::device ? emu::atomics::DEVICE : emu::atomics::SYSTEM; }
// One element at a time, each an atomic access of its own.
#define CUDA_EMU_TILE_CHANGE(NAME, FITS, EXPRESSION)                                                                         \
  struct NAME {                                                                                                              \
    template <class E> static constexpr bool fits = FITS<E>;                                                                 \
    template <thread_scope W, class E> static E of(E* p, E v) {                                                              \
      return emu::atomics::update<in(W)>("an atomic function of tiles", p, [&](E old) { return EXPRESSION; });               \
    }                                                                                                                        \
  };
CUDA_EMU_TILE_CHANGE(ChangeAnd, wide, E(old & v)) CUDA_EMU_TILE_CHANGE(ChangeOr, wide, E(old | v)) CUDA_EMU_TILE_CHANGE(ChangeXor, wide, E(old ^ v))
CUDA_EMU_TILE_CHANGE(ChangeMax, wide, v > old ? v : old) CUDA_EMU_TILE_CHANGE(ChangeMin, wide, v < old ? v : old) CUDA_EMU_TILE_CHANGE(ChangePut, swaps, v)
template <class E> inline E changed_sum(const E* p, E old, E v) {
  if constexpr (sizeof(E) == 2) return Add::of(old, v);
  else return emu::atomics::sum(emu::cluster_shared(p, false), old, v);
}
template <class E> inline E negative(E v) { if constexpr (real<E>) return with_sign(v, true); else return E(Unsigned<E>(0) - Unsigned<E>(v)); }
CUDA_EMU_TILE_CHANGE(ChangeAdd, adds, changed_sum(p, old, v)) CUDA_EMU_TILE_CHANGE(ChangeSub, adds, changed_sum(p, old, negative(v)))
#undef CUDA_EMU_TILE_CHANGE
}  // namespace detail
// Without the mask an element gives 0, which CUDA leaves open.
#define CUDA_EMU_TILE_ATOMIC(NAME, HOW)                                                                                                                                                        \
  template <memory_order O, thread_scope W = default_thread_scope(), storeable_tile T, non_narrowing_tile_convertible_to<tile_load_t<T>> V, bool_tile_convertible M>                           \
    requires(detail::HOW::template fits<tile_element_t<tile_load_t<T>>>) && broadcastable_to<M, tile_shape_t<T>>                                                                               \
  inline tile_load_t<T> NAME##_masked(T to, V values, M mask, memory_order_constant<O> = {}, thread_scope_constant<W> = {}) noexcept {                                                         \
    using E = tile_element_t<tile_load_t<T>>;                                                                                                                                                  \
    return detail::made<tile_load_t<T>>([&](size_t i) {                                                                                                                                        \
      if (!detail::converted<bool>(detail::element_at<detail::Shape<T>>(mask, i))) return E();                                                                                                 \
      return detail::HOW::template of<W, E>(detail::Access::all(to)[i], detail::converted<E>(detail::Access::all(values)[i]));                                                                 \
    });                                                                                                                                                                                        \
  }                                                                                                                                                                                            \
  template <memory_order O, thread_scope W = default_thread_scope(), storeable_tile T, non_narrowing_tile_convertible_to<tile_load_t<T>> V>                                                    \
    requires(detail::HOW::template fits<tile_element_t<tile_load_t<T>>>)                                                                                                                       \
  inline tile_load_t<T> NAME(T to, V values, memory_order_constant<O> = {}, thread_scope_constant<W> = {}) noexcept { return NAME##_masked<O, W>(to, values, true); }
CUDA_EMU_TILE_ATOMIC(atomic_and, ChangeAnd) CUDA_EMU_TILE_ATOMIC(atomic_or, ChangeOr) CUDA_EMU_TILE_ATOMIC(atomic_xor, ChangeXor) CUDA_EMU_TILE_ATOMIC(atomic_max, ChangeMax)
CUDA_EMU_TILE_ATOMIC(atomic_min, ChangeMin) CUDA_EMU_TILE_ATOMIC(atomic_add, ChangeAdd) CUDA_EMU_TILE_ATOMIC(atomic_sub, ChangeSub) CUDA_EMU_TILE_ATOMIC(atomic_xchg, ChangePut)
#undef CUDA_EMU_TILE_ATOMIC
template <memory_order O, thread_scope W = default_thread_scope(), storeable_tile T, non_narrowing_tile_convertible_to<tile_load_t<T>> C, non_narrowing_tile_convertible_to<tile_load_t<T>> V, bool_tile_convertible M>
  requires(detail::swaps<tile_element_t<tile_load_t<T>>>) && broadcastable_to<M, tile_shape_t<T>>
inline tile_load_t<T> atomic_compare_exchange_masked(T to, C compare, V values, M mask, memory_order_constant<O> = {}, thread_scope_constant<W> = {}) noexcept {
  using E = tile_element_t<tile_load_t<T>>;
  return detail::made<tile_load_t<T>>([&](size_t i) {
    if (!detail::converted<bool>(detail::element_at<detail::Shape<T>>(mask, i))) return E();
    return emu::atomics::cas<detail::in(W)>("atomic_compare_exchange of tiles", detail::Access::all(to)[i], detail::converted<E>(detail::Access::all(compare)[i]), detail::converted<E>(detail::Access::all(values)[i]));
  });
}
template <memory_order O, thread_scope W = default_thread_scope(), storeable_tile T, non_narrowing_tile_convertible_to<tile_load_t<T>> C, non_narrowing_tile_convertible_to<tile_load_t<T>> V>
  requires(detail::swaps<tile_element_t<tile_load_t<T>>>)
inline tile_load_t<T> atomic_compare_exchange(T to, C compare, V values, memory_order_constant<O> = {}, thread_scope_constant<W> = {}) noexcept { return atomic_compare_exchange_masked<O, W>(to, compare, values, true); }

/* ---- where the elements of a tensor are: strides count elements ---- */

namespace detail {
template <class E, class Layout, bool Right>
struct Mapping : private E {
  using extents_type = E;
  using rank_type = typename E::rank_type;
  using index_type = typename E::index_type;
  using layout_type = Layout;
  constexpr explicit Mapping(const E& e) noexcept : E(e) {}
  static constexpr bool is_always_strided() noexcept { return true; }
  static constexpr size_t static_stride(rank_type d) noexcept {
    size_t n = 1;
    for (size_t i = Right ? d + 1 : 0; i < (Right ? E::rank() : d); ++i) {
      if (E::static_extent(i) == dynamic_extent) return dynamic_stride;
      n *= E::static_extent(i);
    }
    return n;
  }
  constexpr index_type stride(rank_type d) const noexcept {
    index_type n = 1;
    for (size_t i = Right ? d + 1 : 0; i < (Right ? E::rank() : d); ++i) n *= extents().extent(i);
    return n;
  }
  constexpr const E& extents() const noexcept { return *this; }
};
}  // namespace detail
template <extents_like E> struct layout_right_mapping;
template <extents_like E> struct layout_left_mapping;
struct layout_right { template <extents_like E> using mapping = layout_right_mapping<std::remove_cv_t<E>>; };
struct layout_left { template <extents_like E> using mapping = layout_left_mapping<std::remove_cv_t<E>>; };
template <extents_like E> struct layout_right_mapping : detail::Mapping<E, layout_right, true> { using detail::Mapping<E, layout_right, true>::Mapping; };
template <extents_like E> struct layout_left_mapping : detail::Mapping<E, layout_left, false> { using detail::Mapping<E, layout_left, false>::Mapping; };
template <extents_like E> layout_right_mapping(const E&) -> layout_right_mapping<E>;
template <extents_like E> layout_left_mapping(const E&) -> layout_left_mapping<E>;
namespace detail {
// The dimension that is contiguous takes the next multiple of N places, for the strides only.
template <class E, class Layout, bool Right, size_t N>
class Padded : private E {
 public:
  using extents_type = E;
  using rank_type = typename E::rank_type;
  using index_type = typename E::index_type;
  using layout_type = Layout;
  template <class T> requires std::is_convertible_v<T, index_type>
  explicit Padded(const E& e, T n) noexcept : E(e), multiple(N == dynamic_extent ? index_type(n) : index_type(N)) {}
  static constexpr bool is_always_strided() noexcept { return true; }
  static constexpr size_t static_stride(rank_type d) noexcept {
    size_t n = 1;
    for (size_t i = Right ? d + 1 : 0; i < (Right ? E::rank() : d); ++i) {
      if (E::static_extent(i) == dynamic_extent || (i == at && N == dynamic_extent)) return dynamic_stride;
      n *= i == at ? rounded_up(E::static_extent(i), N) : E::static_extent(i);
    }
    return n;
  }
  index_type stride(rank_type d) const noexcept {
    index_type n = 1;
    for (size_t i = Right ? d + 1 : 0; i < (Right ? E::rank() : d); ++i) n *= i == at ? rounded_up(extents().extent(i), multiple) : extents().extent(i);
    return n;
  }
  const E& extents() const noexcept { return *this; }

 private:
  template <class T> static constexpr T rounded_up(T n, T to) noexcept { return T((T(n - 1) / to + 1) * to); }
  static constexpr size_t at = Right ? E::rank() - 1 : 0;
  index_type multiple;
};
}  // namespace detail
template <extents_like E, size_t N> struct layout_right_padded_mapping;
template <size_t N> struct layout_right_padded { template <extents_like E> using mapping = layout_right_padded_mapping<std::remove_cv_t<E>, N>; };
template <extents_like E, size_t N> struct layout_right_padded_mapping : detail::Padded<E, layout_right_padded<N>, true, N> { using detail::Padded<E, layout_right_padded<N>, true, N>::Padded; };
template <extents_like E, class T> layout_right_padded_mapping(const E&, T) -> layout_right_padded_mapping<E, size_t(detail::fixed_or<std::remove_cv_t<T>, dynamic_extent>)>;
template <extents_like E, size_t N> struct layout_left_padded_mapping;
template <size_t N> struct layout_left_padded { template <extents_like E> using mapping = layout_left_padded_mapping<std::remove_cv_t<E>, N>; };
template <extents_like E, size_t N> struct layout_left_padded_mapping : detail::Padded<E, layout_left_padded<N>, false, N> { using detail::Padded<E, layout_left_padded<N>, false, N>::Padded; };
template <extents_like E, class T> layout_left_padded_mapping(const E&, T) -> layout_left_padded_mapping<E, size_t(detail::fixed_or<std::remove_cv_t<T>, dynamic_extent>)>;
template <class St> requires(extents_like<St> || strides_like<St>) struct layout_strided;
template <extents_like E, class St> requires(extents_like<St> || strides_like<St>) && (E::rank() == St::rank())
class layout_strided_mapping {
  E e;
  St s;

 public:
  using extents_type = E;
  using rank_type = typename E::rank_type;
  using index_type = typename E::index_type;
  using layout_type = layout_strided<St>;
  constexpr layout_strided_mapping(const E& extents, const St& strides) noexcept : e(extents), s(strides) {}
  static constexpr bool is_always_strided() noexcept { return true; }
  static constexpr size_t static_stride(rank_type d) noexcept { if constexpr (strides_like<St>) return St::static_stride(d); else return St::static_extent(d); }
  constexpr index_type stride(rank_type d) const noexcept { if constexpr (strides_like<St>) return s.stride(d); else return s.extent(d); }
  constexpr const E& extents() const noexcept { return e; }
};
template <class St> requires(extents_like<St> || strides_like<St>) struct layout_strided { template <extents_like E> using mapping = layout_strided_mapping<std::remove_cv_t<E>, St>; };
template <class E>
struct default_accessor {
  using element_type = E;
  using reference = E&;
  using data_handle_type = E*;
  using offset_policy = default_accessor;
};

template <class T> inline constexpr bool enable_contiguous_accessor_policy = false;
template <class E> inline constexpr bool enable_contiguous_accessor_policy<default_accessor<E>> = true;
template <class T> concept accessor_policy = std::is_copy_constructible_v<T> && enable_contiguous_accessor_policy<T> && scalar<typename T::element_type> && std::is_same_v<typename T::data_handle_type, typename T::element_type*> &&
                                             std::is_same_v<typename T::reference, typename T::element_type&>;
template <class T> concept layout_mapping = std::is_copy_constructible_v<T> && extents_like<typename T::extents_type> && std::is_same_v<typename T::rank_type, typename T::extents_type::rank_type> &&
                                            std::is_same_v<typename T::index_type, typename T::extents_type::index_type> &&
                                            std::is_same_v<typename T::layout_type::template mapping<typename T::extents_type>, std::remove_cv_t<T>> && requires(const T& m, typename T::rank_type d) {
                                              { T::is_always_strided() } -> std::same_as<bool>;
                                              { T::static_stride(d) } -> std::same_as<size_t>;
                                              { m.stride(d) } -> std::same_as<typename T::index_type>;
                                              { m.extents() } -> std::same_as<const typename T::extents_type&>;
                                            };
template <scalar E, extents_like Ex, class Layout = layout_right, accessor_policy Accessor = default_accessor<E>>
  requires(layout_mapping<typename Layout::template mapping<Ex>> && std::is_same_v<E, typename Accessor::element_type>)
class tensor_span : private Layout::template mapping<Ex>, private Accessor {
 public:
  using element_type = E;
  using value_type = std::remove_cv_t<E>;
  using layout_type = Layout;
  using mapping_type = typename Layout::template mapping<Ex>;
  using extents_type = typename mapping_type::extents_type;
  using index_type = typename extents_type::index_type;
  using rank_type = typename extents_type::rank_type;
  using accessor_type = Accessor;
  using data_handle_type = typename Accessor::data_handle_type;
  using reference = typename Accessor::reference;
  constexpr tensor_span(data_handle_type p, const mapping_type& m, const accessor_type& a = {}) noexcept : mapping_type(m), Accessor(a), handle(p) {}
  constexpr tensor_span(data_handle_type p, const extents_type& e, const layout_type& = {}, const accessor_type& a = {}) noexcept
    requires std::is_constructible_v<mapping_type, const extents_type&>
      : mapping_type(e), Accessor(a), handle(p) {}
  constexpr const extents_type& extents() const noexcept { return mapping_type::extents(); }
  constexpr index_type extent(rank_type i) const noexcept { return extents().extent(i); }
  static constexpr size_t static_extent(rank_type i) noexcept { return extents_type::static_extent(i); }
  static constexpr rank_type rank() noexcept { return extents_type::rank(); }
  static constexpr rank_type rank_dynamic() noexcept { return extents_type::rank_dynamic(); }
  constexpr const mapping_type& mapping() const noexcept { return *this; }
  constexpr const accessor_type& accessor() const noexcept { return *this; }
  constexpr auto data_handle() const noexcept { return handle; }

 private:
  data_handle_type handle;
};
template <class T, class M, class A = default_accessor<T>> requires(!extents_like<M>)
tensor_span(T*, const M&, const A& = {}) -> tensor_span<T, typename M::extents_type, typename M::layout_type, A>;
template <class T, extents_like E, class L = layout_right, class A = default_accessor<T>> tensor_span(T*, const E&, const L& = {}, const A& = {}) -> tensor_span<T, E, L, A>;
namespace detail {
template <class T> inline constexpr bool is_span = false;
template <class E, class X, class L, class A> inline constexpr bool is_span<tensor_span<E, X, L, A>> = true;
template <view_padding P, class E> inline E padding() {
  if constexpr (std::is_same_v<E, __nv_tf32>) return emu::bits<E>(emu::bits<uint32_t>(padding<P, float>()) >> 13);  // its upper 19 bits, at the lower end of the word
  else if constexpr (small<E>) return converted<E>(padding<P, float>());
  else if constexpr (real<E>) {
    using F = Real<E>;
    if constexpr (P == view_padding::nan) return emu::bits<E>(typename F::Bits(emu::bits<typename F::Bits>(emu::rounding::special<F>(false, true)) | typename F::Bits(1) << (F::M - 1)));
    else return emu::rounding::special<F>(P == view_padding::negative_zero || P == view_padding::negative_inf, P == view_padding::positive_inf || P == view_padding::negative_inf);
  } else return E();
}
template <view_padding P, class T> inline constexpr bool pads = std::is_same_v<Element<T>, __nv_fp8_e8m0> ? P == view_padding::nan : std::is_same_v<Element<T>, __nv_fp4_e2m1> ? P == view_padding::zero
                              : std::is_same_v<Element<T>, __nv_fp8_e4m3> ? P == view_padding::zero || P == view_padding::negative_zero || P == view_padding::nan : P == view_padding::zero || floating<Element<T>>;
}  // namespace detail
template <class T> concept tensor_span_like = detail::is_span<std::remove_cv_t<T>>;
template <class T> concept storeable_tensor_span = tensor_span_like<T> && !std::is_const_v<typename T::element_type> && !std::is_volatile_v<typename T::element_type>;

// Tiles of a tensor, by a View that says which element of the tensor belongs to element i of a tile: coordinates(i, where, index…). What is outside of the tensor stops, but not
// with _masked.
namespace detail {
template <class T, class... More> struct First { using type = T; };
template <class View, class Span, class TileShape>
class Tiles {
 public:
  using span_type = Span;
  using index_type = typename Span::index_type;
  using rank_type = typename Span::rank_type;
  using element_type = typename Span::element_type;
  using value_type = typename Span::value_type;
  using view_shape_type = TileShape;
  using view_tile_type = tile<value_type, TileShape>;
  constexpr const Span& span() const noexcept { return of; }

#define CUDA_EMU_TILE_AT (sizeof...(I) == TileShape::rank()) && (View::template takes<I...>())
#define CUDA_EMU_TILE_GIVES non_narrowing_tile_convertible_to<V, view_tile_type> && (!std::is_const_v<element_type>)
  template <class... I> requires CUDA_EMU_TILE_AT
  view_tile_type load(I... at) const noexcept { return read<false, view_padding::zero>(at...); }
  template <view_padding P = default_view_padding(), class... I> requires CUDA_EMU_TILE_AT && pads<P, view_tile_type>
  view_tile_type load_masked(I... at) const noexcept { return read<true, P>(at...); }
  template <view_padding P = default_view_padding(), class... I> requires CUDA_EMU_TILE_AT && pads<P, view_tile_type>
  view_tile_type load_masked(view_padding_constant<P>, I... at) const noexcept { return read<true, P>(at...); }
  template <tile_like V, class... I> requires CUDA_EMU_TILE_AT && CUDA_EMU_TILE_GIVES
  void store(V x, I... at) const noexcept { write<false>(x, at...); }
  template <tile_like V, class... I> requires CUDA_EMU_TILE_AT && CUDA_EMU_TILE_GIVES
  void store_masked(V x, I... at) const noexcept { write<true>(x, at...); }

  template <memory_order O, thread_scope W = default_thread_scope(), class... I> requires CUDA_EMU_TILE_AT && read_memory_order<O>
  view_tile_type atomic_load(I... at) const noexcept { return read<false, view_padding::zero>(at...); }
  template <memory_order O, thread_scope W = default_thread_scope(), class... I> requires CUDA_EMU_TILE_AT && read_memory_order<O>
  view_tile_type atomic_load(memory_order_constant<O>, I... at) const noexcept { return read<false, view_padding::zero>(at...); }
  template <memory_order O, thread_scope W = default_thread_scope(), class... I> requires CUDA_EMU_TILE_AT && read_memory_order<O>
  view_tile_type atomic_load(memory_order_constant<O>, thread_scope_constant<W>, I... at) const noexcept { return read<false, view_padding::zero>(at...); }
  template <view_padding P = default_view_padding(), memory_order O, thread_scope W = default_thread_scope(), class... I> requires CUDA_EMU_TILE_AT && read_memory_order<O> && pads<P, view_tile_type>
  view_tile_type atomic_load_masked(I... at) const noexcept { return read<true, P>(at...); }
  template <view_padding P = default_view_padding(), memory_order O, thread_scope W = default_thread_scope(), class... I> requires CUDA_EMU_TILE_AT && read_memory_order<O> && pads<P, view_tile_type>
  view_tile_type atomic_load_masked(view_padding_constant<P>, I... at) const noexcept { return read<true, P>(at...); }
  template <view_padding P = default_view_padding(), memory_order O, thread_scope W = default_thread_scope(), class... I> requires CUDA_EMU_TILE_AT && read_memory_order<O> && pads<P, view_tile_type>
  view_tile_type atomic_load_masked(view_padding_constant<P>, memory_order_constant<O>, I... at) const noexcept { return read<true, P>(at...); }
  template <view_padding P = default_view_padding(), memory_order O, thread_scope W = default_thread_scope(), class... I> requires CUDA_EMU_TILE_AT && read_memory_order<O> && pads<P, view_tile_type>
  view_tile_type atomic_load_masked(view_padding_constant<P>, memory_order_constant<O>, thread_scope_constant<W>, I... at) const noexcept { return read<true, P>(at...); }
#define CUDA_EMU_TILE_STORE(NAME, MASKED)                                                                                                                                                      \
  template <memory_order O, thread_scope W = default_thread_scope(), tile_like V, class... I> requires CUDA_EMU_TILE_AT && CUDA_EMU_TILE_GIVES && write_memory_order<O>                       \
  void NAME(V x, I... at) const noexcept { write<MASKED>(x, at...); }                                                                                                                          \
  template <memory_order O, thread_scope W = default_thread_scope(), tile_like V, class... I> requires CUDA_EMU_TILE_AT && CUDA_EMU_TILE_GIVES && write_memory_order<O>                       \
  void NAME(V x, memory_order_constant<O>, I... at) const noexcept { write<MASKED>(x, at...); }                                                                                                \
  template <memory_order O, thread_scope W = default_thread_scope(), tile_like V, class... I> requires CUDA_EMU_TILE_AT && CUDA_EMU_TILE_GIVES && write_memory_order<O>                       \
  void NAME(V x, memory_order_constant<O>, thread_scope_constant<W>, I... at) const noexcept { write<MASKED>(x, at...); }
  CUDA_EMU_TILE_STORE(atomic_store, false) CUDA_EMU_TILE_STORE(atomic_store_masked, true)
#undef CUDA_EMU_TILE_STORE

 protected:
  constexpr explicit Tiles(Span s) noexcept : of(s) {}
  Span of;
  // f(i, address) for each element, with a null address for one outside.
  template <bool Masked, class F, class... I> void each(const char* outside, F f, const I&... at) const {
    emu::running_lane();
    for (size_t i = 0; i < size<TileShape>(); ++i) {
      __int128 where[TileShape::rank() + 1] = {}, offset = 0;
      static_cast<const View*>(this)->coordinates(i, where, at...);
      bool there = true;
      for (size_t d = 0; d < TileShape::rank(); ++d) {
        there &= where[d] >= 0 && where[d] < __int128(of.extent(d));
        offset += where[d] * __int128(of.mapping().stride(d));
      }
      if (!there && !Masked) emu::stop(outside);
      element_type* const p = there ? of.data_handle() + ptrdiff_t(offset) : nullptr;
      if (there) reachable(p);
      f(i, p);
    }
  }
  template <bool Masked, view_padding P, class... I> view_tile_type read(const I&... at) const {
    view_tile_type r;
    each<Masked>("a tile that is not wholly in its tensor: use load_masked", [&](size_t i, const element_type* p) { Access::all(r)[i] = p ? *p : padding<P, value_type>(); }, at...);
    return r;
  }
  template <bool Masked, class V, class... I> void write(const V& x, const I&... at) const {
    each<Masked>("a tile that is not wholly in its tensor: use store_masked", [&](size_t i, element_type* p) { if (p) *p = converted<value_type>(Access::all(x)[i]); }, at...);
  }
};
// With the atomics that change the tensor, which gather_scatter_view does not have.
template <class View, class Span, class TileShape>
class ChangingTiles : public Tiles<View, Span, TileShape> {
  using Base = Tiles<View, Span, TileShape>;

 public:
  using typename Base::element_type;
  using typename Base::value_type;
  using typename Base::view_tile_type;
#define CUDA_EMU_TILE_CHANGES(NAME, HOW)                                                                                                                                                       \
  template <memory_order O, thread_scope W, tile_like V, class... I>                                                                                                                           \
    requires CUDA_EMU_TILE_AT && CUDA_EMU_TILE_GIVES && (O == memory_order::relaxed) && (W != thread_scope::system) && (HOW::template fits<value_type>)                                      \
  void NAME(V x, memory_order_constant<O>, thread_scope_constant<W>, I... at) const noexcept { change<false, HOW, W>(x, at...); }                                                              \
  template <memory_order O, thread_scope W, tile_like V, class... I>                                                                                                                           \
    requires CUDA_EMU_TILE_AT && CUDA_EMU_TILE_GIVES && (O == memory_order::relaxed) && (W != thread_scope::system) && (HOW::template fits<value_type>)                                      \
  void NAME##_masked(V x, memory_order_constant<O>, thread_scope_constant<W>, I... at) const noexcept { change<true, HOW, W>(x, at...); }
  CUDA_EMU_TILE_CHANGES(atomic_and, ChangeAnd) CUDA_EMU_TILE_CHANGES(atomic_or, ChangeOr) CUDA_EMU_TILE_CHANGES(atomic_xor, ChangeXor) CUDA_EMU_TILE_CHANGES(atomic_max, ChangeMax)
  CUDA_EMU_TILE_CHANGES(atomic_min, ChangeMin) CUDA_EMU_TILE_CHANGES(atomic_add, ChangeAdd) CUDA_EMU_TILE_CHANGES(atomic_sub, ChangeSub)
#undef CUDA_EMU_TILE_CHANGES
#undef CUDA_EMU_TILE_AT
#undef CUDA_EMU_TILE_GIVES

 protected:
  using Base::Base;
  template <bool Masked, class How, thread_scope W, class V, class... I> void change(const V& x, const I&... at) const {
    this->template each<Masked>("a tile that is not wholly in its tensor: use the function with _masked", [&](size_t i, element_type* p) { if (p) How::template of<W, value_type>(p, converted<value_type>(Access::all(x)[i])); }, at...);
  }
};
template <class S> consteval bool steps_ahead() {
  for (size_t i = 0; i < S::rank(); ++i)
    if (S::static_stride(i) == dynamic_stride || S::static_stride(i) == 0) return false;
  return true;
}
template <class O> consteval bool starts_at_0() {
  for (size_t i = 0; i < O::rank(); ++i)
    if (O::static_offset(i) != 0) return false;
  return true;
}
template <class I> struct NoOffsets;
template <size_t... I> struct NoOffsets<std::index_sequence<I...>> { using type = offsets<int32_t, ptrdiff_t(I * 0)...>; };
template <size_t N> using no_offsets = typename NoOffsets<std::make_index_sequence<N>>::type;
}  // namespace detail

// A tensor cut into tiles. An index counts tiles.
template <tensor_span_like Span, tile_shape TileShape> requires(Span::rank() == TileShape::rank())
class partition_view : public detail::ChangingTiles<partition_view<Span, TileShape>, Span, TileShape> {
  using Base = detail::ChangingTiles<partition_view, Span, TileShape>;
  template <class, class, class> friend class detail::Tiles;
  template <class... I> static constexpr bool takes() { return (scalar_convertible_to<I, typename Span::index_type> && ...); }
  template <class... I> void coordinates(size_t i, __int128* where, const I&... index) const {
    const __int128 at[] = {__int128(index)..., 0};
    const auto p = detail::place<TileShape>(i);
    for (size_t d = 0; d < TileShape::rank(); ++d) where[d] = at[d] * __int128(TileShape::static_extent(d)) + p.at[d];
  }
  template <class, class, class> friend class detail::ChangingTiles;

 public:
  constexpr partition_view(Span s, TileShape) noexcept : Base(s) {}
};
// The same with a step of its own from one tile to the next: tiles overlap, or leave a part out.
template <tensor_span_like Span, tile_shape TileShape, strides_like Steps, offsets_like Offsets = detail::no_offsets<TileShape::rank()>>
  requires(Span::rank() == TileShape::rank()) && (Steps::rank() == TileShape::rank()) && (Offsets::rank() == TileShape::rank()) && std::is_same_v<typename Steps::stride_type, typename Span::index_type> &&
          (detail::steps_ahead<Steps>()) && (detail::starts_at_0<Offsets>())
class strided_view : public detail::ChangingTiles<strided_view<Span, TileShape, Steps, Offsets>, Span, TileShape> {
  using Base = detail::ChangingTiles<strided_view, Span, TileShape>;
  template <class, class, class> friend class detail::Tiles;
  template <class, class, class> friend class detail::ChangingTiles;
  template <class... I> static constexpr bool takes() { return (scalar_convertible_to<I, typename Span::index_type> && ...); }
  template <class... I> void coordinates(size_t i, __int128* where, const I&... index) const {
    const __int128 at[] = {__int128(index)..., 0};
    const auto p = detail::place<TileShape>(i);
    for (size_t d = 0; d < TileShape::rank(); ++d) where[d] = at[d] * __int128(Steps::static_stride(d)) + p.at[d];
  }

 public:
  constexpr strided_view(Span s, TileShape, Steps, Offsets = {}) noexcept : Base(s) {}
};
template <class A, class B, class C, class D = detail::no_offsets<B::rank()>> strided_view(A, B, C, D = {}) -> strided_view<A, B, C, D>;
// The places along dimension D come from a tile. The other indices count elements.
template <tensor_span_like Span, tile_shape TileShape, size_t D> requires(Span::rank() == TileShape::rank()) && (D < TileShape::rank())
class gather_scatter_view : public detail::Tiles<gather_scatter_view<Span, TileShape, D>, Span, TileShape> {
  using Base = detail::Tiles<gather_scatter_view, Span, TileShape>;
  template <class, class, class> friend class detail::Tiles;
  using Places = tile<typename Span::index_type, shape<TileShape::static_extent(D)>>;
  template <class... I> static constexpr bool takes() {
    size_t d = 0;
    return ((d++ == D ? tile_convertible_to<I, Places> : scalar_convertible_to<I, typename Span::index_type>) && ...);
  }
  template <class... I> void coordinates(size_t i, __int128* where, const I&... index) const {
    const auto p = detail::place<TileShape>(i);
    size_t d = 0;
    const auto one = [&](const auto& x) {
      if constexpr (detail::Parts<std::remove_cvref_t<decltype(x)>>::scalar) where[d] = __int128(x) + p.at[d];
      else where[d] = __int128(detail::Access::all(x)[p.at[D]]);
      ++d;
    };
    (one(index), ...);
  }

 public:
  template <class T> requires std::is_convertible_v<T, size_t> constexpr gather_scatter_view(Span s, TileShape, T) noexcept : Base(s) {}
};
template <class A, class B, integral auto D> gather_scatter_view(A, B, integral_constant<D>) -> gather_scatter_view<A, B, size_t(D)>;

/* ---- numbers in a row for a loop, from lower up to but without upper ---- */

template <integral T> struct irange_iterator {
  using difference_type = int64_t;
  using value_type = T;
  constexpr irange_iterator() noexcept = default;
  constexpr irange_iterator(T at, T step) noexcept : now(at), by(step) {}
  constexpr T operator*() const noexcept { return now; }
  constexpr irange_iterator& operator++() noexcept { return now += by, *this; }
  constexpr irange_iterator operator++(int) noexcept {
    const irange_iterator old = *this;
    return ++*this, old;
  }
  constexpr bool operator==(const irange_iterator& o) const noexcept { return now == o.now; }
  constexpr bool operator==(T end) const noexcept { return now >= end; }

 private:
  T now, by;
};
template <integral T> struct irange {
  using iterator = irange_iterator<T>;
  using const_iterator = irange_iterator<T>;
  constexpr irange(T lower, T upper, T step = 1) noexcept : lo(lower), hi(upper), by(step) {
    if (!(step > 0)) emu::stop("cuda::tiles::irange with a step that is not above 0");
    if (upper > std::numeric_limits<T>::max() - step + 1) emu::stop("cuda::tiles::irange that goes past the end of its type");
  }
  constexpr iterator begin() const noexcept { return {lo, by}; }
  constexpr T end() const noexcept { return hi; }
  constexpr bool empty() const noexcept { return lo >= hi; }
  constexpr T size() const noexcept { return empty() ? T(0) : T((__int128(hi) - __int128(lo) - 1) / by + 1); }
  constexpr T lower_bound() const noexcept { return lo; }
  constexpr T upper_bound() const noexcept { return hi; }
  constexpr T step() const noexcept { return by; }

 private:
  T lo, hi, by;
};
template <class A, class B> irange(A, B) -> irange<arithmetic_tile_conversion_t<A, B>>;
template <class A, class B, class C> irange(A, B, C) -> irange<arithmetic_tile_conversion_t<arithmetic_tile_conversion_t<A, B>, C>>;
}  // namespace cuda::tiles

namespace emu {
/* Runs a tile kernel, kernel<<<grid>>>(…): `body` once for each block. A launch here has whole warps, so one lane does the work of the block. */
template <class Body>
inline void run_tiles(dim3 grid, Body body) {
  run_grid(grid, 32, 0, [&] { if (B.cur->tid.x == 0) body(); });
}
}  // namespace emu
#endif
