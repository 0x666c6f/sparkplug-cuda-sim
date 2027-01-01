#ifndef CUDA_EMULATOR_BUILTINS_H
#define CUDA_EMULATOR_BUILTINS_H

#include "cuda_emu.h"
#include "surface_indirect_functions.h"

/* nvcc has this in every device compilation, and code under `#ifdef __CUDA_ARCH__` would be left out without a word. A GB10's, unless the build gives another one. */
#ifndef __CUDA_ARCH__
#define __CUDA_ARCH__ 1210
#endif

/* ---- the names device code uses ------------------------------------------------------------------------------ */

#define threadIdx (emu::B.cur->tid)
#define blockIdx (emu::B.idx)
#define gridDim (emu::B.grid)
#define blockDim (emu::B.dims)
/* Each expansion has a variable of its own, and its address is the same for all threads. */
#define __syncthreads()        \
  ([] {                        \
    static char here;          \
    emu::block_barrier(&here); \
  }())
#ifdef CUDA_EMU_ENABLE_SYNCTHREADS_OR
// One site per expansion, one block at a time per host thread. Only the last
// arrival publishes. It cannot publish again until every fiber read this vote.
#define __syncthreads_or(predicate)                                        \
  ([](int p) CUDA_EMU_UNSEEN -> int {                                      \
    static thread_local uint32_t arrived = 0;                              \
    static thread_local int pending = 0, result = 0;                       \
    if (!emu::B.cur || emu::B.cur->state != emu::RUN)                      \
      emu::stop("__syncthreads_or outside a running block");               \
    pending |= (p != 0);                                                   \
    if (++arrived == emu::block_threads()) {                               \
      result = pending;                                                    \
      pending = 0;                                                         \
      arrived = 0;                                                         \
    }                                                                      \
    emu::block_sync(&result);                                              \
    return result;                                                         \
  }((predicate)))
#endif
#if defined(CUDA_EMU_ENABLE_SYNCTHREADS_COUNT) || defined(CUDA_EMU_ENABLE_SYNCTHREADS_AND)
// As for OR: one state per expansion, so per operation and place in the source. `pending` is
// the number of threads so far whose predicate is not zero. The last arrival publishes and
// clears. The scheduler refuses other sites, missing threads and other generations.
#define CUDA_EMU_BLOCK_VOTE(name, predicate, published)                    \
  ([](int p) CUDA_EMU_UNSEEN -> int {                                      \
    static thread_local uint32_t arrived = 0;                              \
    static thread_local int pending = 0, result = 0;                       \
    if (!emu::B.cur || emu::B.cur->state != emu::RUN)                      \
      emu::stop(name " outside a running block");                          \
    pending += (p != 0);                                                   \
    if (++arrived == emu::block_threads()) {                               \
      result = (published);                                                \
      arrived = pending = 0;                                               \
    }                                                                      \
    emu::block_sync(&result);                                              \
    return result;                                                         \
  }((predicate)))
#endif
#ifdef CUDA_EMU_ENABLE_SYNCTHREADS_COUNT
#define __syncthreads_count(predicate) CUDA_EMU_BLOCK_VOTE("__syncthreads_count", (predicate), pending)
#endif
#ifdef CUDA_EMU_ENABLE_SYNCTHREADS_AND
#define __syncthreads_and(predicate) CUDA_EMU_BLOCK_VOTE("__syncthreads_and", (predicate), pending == int(emu::block_threads()))
#endif
#ifdef CUDA_EMU_ENABLE_SYNCTHREADS_NAMES
// The old names in sm_20_intrinsics.h, which take a bool. Macros too, so that each place in the source stays one of its own.
#if !defined(CUDA_EMU_ENABLE_SYNCTHREADS_COUNT) || !defined(CUDA_EMU_ENABLE_SYNCTHREADS_AND) || !defined(CUDA_EMU_ENABLE_SYNCTHREADS_OR)
#error "CUDA_EMU_ENABLE_SYNCTHREADS_NAMES needs CUDA_EMU_ENABLE_SYNCTHREADS_COUNT, _AND and _OR"
#endif
#define syncthreads_count(pred) __syncthreads_count((bool)(pred))
#define syncthreads_and(pred) ((bool)__syncthreads_and((bool)(pred)))
#define syncthreads_or(pred) ((bool)__syncthreads_or((bool)(pred)))
#endif
/* A named rendezvous is a source site plus its exact mask. Nonparticipants
 * must not execute it; distinct disjoint masks may rendezvous independently. */
#define __syncwarp(...)                                    \
  ([](uint32_t m = 0xFFFFFFFFu) {                           \
    static char here;                                      \
    emu::warp_barrier(&here, m);                            \
  }(__VA_ARGS__))
/* The operand, and a width if it is not 32. */
#define __shfl_xor_sync(mask, v, ...) emu::shuffle<0>((mask), (v), __VA_ARGS__)
#define __shfl_up_sync(mask, v, ...) emu::shuffle<1>((mask), (v), __VA_ARGS__)
namespace emu {
/* A vote of the lanes of a mask, which all name the same ones. Those that have ended are left out. No order of memory. */
template <Vote OP>
inline uint32_t vote_part(uint32_t mask, uint32_t yes) {
  if (!B.cur || B.cur->state != RUN) stop("a vote outside a running lane");
  if (!(mask >> lane_number() & 1u)) stop("the mask of a vote does not have the calling lane");
  const uint32_t in[2] = {mask, yes};
  return warp_op(vote_part_warp<OP>, in, 2).out[0];
}
}  // namespace emu
#ifdef CUDA_EMU_ENABLE_BALLOT_INT
/* The predicate as CUDA declares it, so 0.5f is 0 and gives no bit. Outside API 1. The exchange is the same one: a warp can meet at
 * ballots of files with the switch and without it. */
#define CUDA_EMU_BALLOT_INT
static inline uint32_t __ballot_sync(uint32_t mask, int p) {
  if (mask != 0xFFFFFFFFu) return emu::vote_part<emu::Vote::ballot>(mask, p != 0);
  const uint32_t in = p != 0;
  return emu::warp_op(emu::ballot_warp, &in, 1).out[0];
}
#else
static inline uint32_t __ballot_sync(uint32_t mask, bool p) {
  if (mask != 0xFFFFFFFFu) return emu::vote_part<emu::Vote::ballot>(mask, p);
  const uint32_t in = p;
  return emu::warp_op(emu::ballot_warp, &in, 1).out[0];
}
#endif

#if defined(CUDA_EMU_ENABLE_ANY_SYNC) || defined(CUDA_EMU_ENABLE_ALL_SYNC)
namespace emu {
/* No order of memory, like the ballot. Each vote has an exchange function of its own:
 * by it the scheduler tells lanes that are at different ones, also where the answers would be the same. */
template <bool ALL>
inline int warp_vote(uint32_t mask, int predicate) {
  if (!B.cur || B.cur->state != RUN) stop(ALL ? "__all_sync outside a running lane" : "__any_sync outside a running lane");
  if (mask != 0xFFFFFFFFu) return int(vote_part<ALL ? Vote::all : Vote::any>(mask, predicate != 0));
  const uint32_t in = predicate != 0;
  return int(warp_op(vote_warp<ALL>, &in, 1).out[0]);
}
}  // namespace emu
#endif
#ifdef CUDA_EMU_ENABLE_ANY_SYNC
static inline int __any_sync(uint32_t mask, int predicate) { return emu::warp_vote<false>(mask, predicate); }
#endif
#ifdef CUDA_EMU_ENABLE_ALL_SYNC
static inline int __all_sync(uint32_t mask, int predicate) { return emu::warp_vote<true>(mask, predicate); }
#endif
#ifdef CUDA_EMU_ENABLE_UNI_SYNC
static inline int __uni_sync(uint32_t mask, int predicate) { return int(emu::vote_part<emu::Vote::uni>(mask, predicate != 0)); }
#endif

#ifdef CUDA_EMU_ENABLE_NAMED_BARRIERS
static inline void __barrier_sync(unsigned id) { emu::named_barrier(id); }
static inline void __barrier_sync_count(unsigned id, unsigned cnt) { emu::named_barrier_count(id, cnt); }
#endif
#ifdef CUDA_EMU_ENABLE_CLUSTER
#include "cluster.h"
#endif
#ifdef CUDA_EMU_ENABLE_ACTIVEMASK
#define __activemask()              \
  ([] {                              \
    static char here;                \
    return emu::active_mask(&here);  \
  }())
#endif
#ifdef CUDA_EMU_ENABLE_MATCH_SYNC
namespace emu {
/* By the bits of the value, so 0.0f and -0.0f are two, and a NaN is the same as one with its bits. Over the lanes of the mask alone, and no order of memory. */
template <bool ALL, class T>
inline uint32_t match(uint32_t mask, T value) {
  if (!B.cur || B.cur->state != RUN) stop("a match outside a running lane");
  static_assert(sizeof(T) == 4 || sizeof(T) == 8, "a match takes 32 or 64 bits");
  if (!(mask >> lane_number() & 1u)) stop("the mask of a match does not have the calling lane");
  uint32_t in[1 + sizeof(T) / 4] = {mask};
  memcpy(in + 1, &value, sizeof value);
  return warp_op(match_warp<ALL, sizeof(T) / 4>, in, 1 + sizeof(T) / 4).out[0];
}
}  // namespace emu
#define CUDA_EMU_MATCH(T)                                                                                               \
  static inline unsigned __match_any_sync(unsigned mask, T value) { return emu::match<false>(mask, value); }             \
  static inline unsigned __match_all_sync(unsigned mask, T value, int* pred) {                                           \
    const unsigned all = emu::match<true>(mask, value);                                                                  \
    *pred = all != 0;                                                                                                    \
    return all;                                                                                                          \
  }
CUDA_EMU_MATCH(unsigned)
CUDA_EMU_MATCH(int)
CUDA_EMU_MATCH(unsigned long)
CUDA_EMU_MATCH(long)
CUDA_EMU_MATCH(unsigned long long)
CUDA_EMU_MATCH(long long)
CUDA_EMU_MATCH(float)
CUDA_EMU_MATCH(double)
#undef CUDA_EMU_MATCH
#endif
#ifdef CUDA_EMU_ENABLE_ADDRESS_SPACES
/* Constant memory and __grid_constant__ parameters are there for a file that went through tools/constant_memory.py. Without it no address is in one. */
static inline unsigned __isShared(const void* p) { return emu::in_block(p); }
static inline unsigned __isLocal(const void* p) { return emu::in_local(p) && !emu::in_parameter(p); }
static inline unsigned __isConstant(const void* p) { return emu::in_constant(p); }
static inline unsigned __isGridConstant(const void* p) { return emu::in_parameter(p); }
static inline unsigned __isGlobal(const void* p) { return emu::in_parameter(p) || (!emu::in_local(p) && !emu::in_block(p) && !emu::in_constant(p)); }
static inline size_t __cvta_generic_to_global(const void* p) { return emu::to_global(p); }
static inline size_t __cvta_generic_to_local(const void* p) { return emu::to_local(p); }
static inline size_t __cvta_generic_to_constant(const void* p) { return emu::to_constant(p); }
static inline size_t __cvta_generic_to_grid_constant(const void* p) { return emu::to_parameter(p); }
static inline void* __cvta_constant_to_generic(size_t rawbits) { return emu::from_constant(rawbits); }
static inline void* __cvta_grid_constant_to_generic(size_t rawbits) { return emu::from_parameter(rawbits); }
static inline void* __cvta_global_to_generic(size_t rawbits) { return emu::from_global(rawbits); }
static inline void* __cvta_shared_to_generic(size_t rawbits) { return emu::from_shared(rawbits); }
static inline void* __cvta_local_to_generic(size_t rawbits) { return emu::from_local(rawbits); }
#endif
#ifdef CUDA_EMU_ENABLE_CLOCK
/* The time of no device: it goes up, and that is all. clock() is a macro because the C library has a function of that name. */
#include <time.h>
static inline long long clock64() { return (long long)emu::clock_cycles(); }
#define clock() ((clock_t)(int)emu::clock_cycles())
static inline void __nanosleep(unsigned nanoseconds) { emu::sleep_lane(nanoseconds); }
#endif
#ifdef CUDA_EMU_ENABLE_MEMCPY_ASYNC
/* cp.async of sm_80_rt.h: src_size bytes from the source, and zeros behind them. As in CUDA, each calls a function of the same name with _impl, which a
 * program may also declare extern and call: so those have external linkage (inline, one definition in every file). */
inline void __nv_memcpy_async_shared_global_4_impl(void* dst, const void* src, unsigned src_size) { emu::copy_async_filled(dst, src, 4, src_size); }
inline void __nv_memcpy_async_shared_global_8_impl(void* dst, const void* src, unsigned src_size) { emu::copy_async_filled(dst, src, 8, src_size); }
inline void __nv_memcpy_async_shared_global_16_impl(void* dst, const void* src, unsigned src_size) { emu::copy_async_filled(dst, src, 16, src_size); }
static inline void __nv_memcpy_async_shared_global_4(void* dst, const void* src, const unsigned src_size) { __nv_memcpy_async_shared_global_4_impl(dst, src, src_size); }
static inline void __nv_memcpy_async_shared_global_8(void* dst, const void* src, const unsigned src_size) { __nv_memcpy_async_shared_global_8_impl(dst, src, src_size); }
static inline void __nv_memcpy_async_shared_global_16(void* dst, const void* src, const unsigned src_size) { __nv_memcpy_async_shared_global_16_impl(dst, src, src_size); }
/* Advice for the L2 cache, which the emulator does not have. */
inline void* __nv_associate_access_property_impl(const void* ptr, unsigned long long) { return const_cast<void*>(ptr); }
static inline void* __nv_associate_access_property(const void* ptr, unsigned long long property) { return __nv_associate_access_property_impl(ptr, property); }
#endif
#ifdef CUDA_EMU_ENABLE_CACHE_HINTS
#define CUDA_EMU_CACHE_HINTS
#include "cache_hints.h"
#endif
#ifdef CUDA_EMU_ENABLE_REDUCE_SYNC
namespace emu {
/* Over the lanes of the mask alone, unlike the exchanges above, so the groups of a warp can each have one. No order of memory. */
template <Reduce OP>
inline uint32_t reduce(uint32_t mask, uint32_t value) {
  if (!B.cur || B.cur->state != RUN) stop("a reduction outside a running lane");
  if (!(mask >> lane_number() & 1u)) stop("the mask of a reduction does not have the calling lane");
  const uint32_t in[2] = {mask, value};
  return warp_op(reduce_warp<OP>, in, 2).out[0];
}
}  // namespace emu
static inline unsigned __reduce_add_sync(unsigned mask, unsigned value) { return emu::reduce<emu::Reduce::add_u32>(mask, value); }
static inline unsigned __reduce_min_sync(unsigned mask, unsigned value) { return emu::reduce<emu::Reduce::min_u32>(mask, value); }
static inline unsigned __reduce_max_sync(unsigned mask, unsigned value) { return emu::reduce<emu::Reduce::max_u32>(mask, value); }
static inline int __reduce_add_sync(unsigned mask, int value) { return int(emu::reduce<emu::Reduce::add_s32>(mask, uint32_t(value))); }
static inline int __reduce_min_sync(unsigned mask, int value) { return int(emu::reduce<emu::Reduce::min_s32>(mask, uint32_t(value))); }
static inline int __reduce_max_sync(unsigned mask, int value) { return int(emu::reduce<emu::Reduce::max_s32>(mask, uint32_t(value))); }
static inline unsigned __reduce_and_sync(unsigned mask, unsigned value) { return emu::reduce<emu::Reduce::and_b32>(mask, value); }
static inline unsigned __reduce_or_sync(unsigned mask, unsigned value) { return emu::reduce<emu::Reduce::or_b32>(mask, value); }
static inline unsigned __reduce_xor_sync(unsigned mask, unsigned value) { return emu::reduce<emu::Reduce::xor_b32>(mask, value); }
#endif

namespace emu {

/* 32-bit leading-zero count (`clz.b32`); 0 gives 32 without UB.
 * Kept in `emu::` by default so translation units with a local `__clz` do not
 * collide. Define `CUDA_EMU_ENABLE_CLZ` before including `cuda_builtins.h` to
 * opt into `uint32_t __clz(uint32_t)`. */
inline constexpr uint32_t clz(uint32_t v) noexcept {
  if (v == 0u) return 32u;
  uint32_t n = 0u;
  if ((v & 0xFFFF0000u) == 0u) {
    n += 16u;
    v <<= 16;
  }
  if ((v & 0xFF000000u) == 0u) {
    n += 8u;
    v <<= 8;
  }
  if ((v & 0xF0000000u) == 0u) {
    n += 4u;
    v <<= 4;
  }
  if ((v & 0xC0000000u) == 0u) {
    n += 2u;
    v <<= 2;
  }
  if ((v & 0x80000000u) == 0u) {
    n += 1u;
  }
  return n;
}

}  // namespace emu

// One fiber runs through the whole update. No warp rendezvous or device fence.
#if defined(CUDA_EMU_ATOMIC_ADD_U32) && !defined(CUDA_EMU_ATOMICS)
template <class T>
static uint32_t atomicAdd(uint32_t*, T) = delete;

static inline uint32_t atomicAdd(uint32_t* word, uint32_t increment) {
  const auto& b = emu::B;
  if (!b.cur) emu::stop("atomicAdd outside a running fiber");
  const auto address = reinterpret_cast<uintptr_t>(word);
  if (!word || address % alignof(uint32_t)) emu::stop("atomicAdd needs an aligned word");
  const auto offset = address - reinterpret_cast<uintptr_t>(b.sm);
  if (offset < b.sm_cap && offset + sizeof(*word) > b.sm_size) emu::stop("atomicAdd outside launch shared memory");
  const auto weights = reinterpret_cast<uintptr_t>(b.weights);
  if (b.weight_bytes && (address - weights < b.weight_bytes || weights - address < sizeof(*word)))
    emu::stop("atomicAdd to read-only weights");
  return __atomic_fetch_add(word, increment, __ATOMIC_RELAXED);
}
#endif

#if defined(CUDA_EMU_ATOMIC_OR_U32) && !defined(CUDA_EMU_ATOMICS)
template <class T>
static uint32_t atomicOr(uint32_t*, T) = delete;

static inline uint32_t atomicOr(uint32_t* word, uint32_t mask) {
  const auto& b = emu::B;
  if (!b.cur) emu::stop("atomicOr outside a running fiber");
  const auto address = reinterpret_cast<uintptr_t>(word);
  if (!word || address % alignof(uint32_t)) emu::stop("atomicOr needs an aligned word");
  const auto offset = address - reinterpret_cast<uintptr_t>(b.sm);
  if (offset < b.sm_cap && offset + sizeof(*word) > b.sm_size) emu::stop("atomicOr outside launch shared memory");
  const auto weights = reinterpret_cast<uintptr_t>(b.weights);
  if (b.weight_bytes && (address - weights < b.weight_bytes || weights - address < sizeof(*word)))
    emu::stop("atomicOr to read-only weights");
  return __atomic_fetch_or(word, mask, __ATOMIC_RELAXED);
}
#endif

#if defined(CUDA_EMU_ATOMIC_AND_U32) && !defined(CUDA_EMU_ATOMICS)
template <class T>
static uint32_t atomicAnd(uint32_t*, T) = delete;

static inline uint32_t atomicAnd(uint32_t* word, uint32_t mask) {
  const auto& b = emu::B;
  if (!b.cur) emu::stop("atomicAnd outside a running fiber");
  const auto address = reinterpret_cast<uintptr_t>(word);
  if (!word || address % alignof(uint32_t)) emu::stop("atomicAnd needs an aligned word");
  const auto offset = address - reinterpret_cast<uintptr_t>(b.sm);
  if (offset < b.sm_cap && offset + sizeof(*word) > b.sm_size) emu::stop("atomicAnd outside launch shared memory");
  const auto weights = reinterpret_cast<uintptr_t>(b.weights);
  if (b.weight_bytes && (address - weights < b.weight_bytes || weights - address < sizeof(*word)))
    emu::stop("atomicAnd to read-only weights");
  return __atomic_fetch_and(word, mask, __ATOMIC_RELAXED);
}
#endif

#if defined(CUDA_EMU_ATOMIC_MAX_U32) && !defined(CUDA_EMU_ATOMICS)
template <class T>
static uint32_t atomicMax(uint32_t*, T) = delete;

static inline uint32_t atomicMax(uint32_t* word, uint32_t value) {
  const auto& b = emu::B;
  if (!b.cur || b.cur->state != emu::RUN) emu::stop("atomicMax outside a running fiber");
  const auto address = reinterpret_cast<uintptr_t>(word);
  if (!word || address % alignof(uint32_t)) emu::stop("atomicMax needs an aligned word");
  const auto offset = address - reinterpret_cast<uintptr_t>(b.sm);
  if (offset < b.sm_cap && offset + sizeof(*word) > b.sm_size) emu::stop("atomicMax outside launch shared memory");
  const auto weights = reinterpret_cast<uintptr_t>(b.weights);
  if (b.weight_bytes && (address - weights < b.weight_bytes || weights - address < sizeof(*word)))
    emu::stop("atomicMax to read-only weights");

  uint32_t old = __atomic_load_n(word, __ATOMIC_RELAXED);
  for (;;) {
    const uint32_t next = value > old ? value : old;
    if (__atomic_compare_exchange_n(word, &old, next, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) return old;
  }
}
#endif

#if defined(CUDA_EMU_ATOMIC_XOR_U32) || defined(CUDA_EMU_ATOMIC_XOR_U64) || defined(CUDA_EMU_ATOMIC_ADD_U64)
namespace emu {
// What an atomic below refuses, with the words for each: no running lane, a bad address, the end of the shared memory, registered weights.
template <class T>
static inline void atomic_word(const T* word, const char* lane, const char* aligned, const char* shared, const char* read_only) {
  const auto& b = B;
  if (!b.cur || b.cur->state != RUN) stop(lane);
  const auto address = reinterpret_cast<uintptr_t>(word);
  if (!word || address % sizeof(T)) stop(aligned);
  const auto offset = address - reinterpret_cast<uintptr_t>(b.sm);
  if (offset < b.sm_cap && offset + sizeof(T) > b.sm_size) stop(shared);
  const auto weights = reinterpret_cast<uintptr_t>(b.weights);
  if (b.weight_bytes && (address - weights < b.weight_bytes || weights - address < sizeof(T))) stop(read_only);
}
}  // namespace emu
#endif

#if defined(CUDA_EMU_ATOMIC_XOR_U32) && !defined(CUDA_EMU_ATOMICS)
template <class T>
static uint32_t atomicXor(uint32_t*, T) = delete;

static inline uint32_t atomicXor(uint32_t* word, uint32_t mask) {
  emu::atomic_word(word, "atomicXor outside a running fiber", "atomicXor needs an aligned word", "atomicXor outside launch shared memory",
                   "atomicXor to read-only weights");
  return __atomic_fetch_xor(word, mask, __ATOMIC_RELAXED);
}
#endif

#if defined(CUDA_EMU_ATOMIC_XOR_U64) && !defined(CUDA_EMU_ATOMICS)
template <class T>
static unsigned long long atomicXor(unsigned long long*, T) = delete;

static inline unsigned long long atomicXor(unsigned long long* word, unsigned long long mask) {
  emu::atomic_word(word, "atomicXor outside a running fiber", "atomicXor needs an aligned word", "atomicXor outside launch shared memory",
                   "atomicXor to read-only weights");
  return __atomic_fetch_xor(word, mask, __ATOMIC_RELAXED);
}
#endif

#if defined(CUDA_EMU_ATOMIC_ADD_U64) && !defined(CUDA_EMU_ATOMICS)
template <class T>
static unsigned long long atomicAdd(unsigned long long*, T) = delete;

static inline unsigned long long atomicAdd(unsigned long long* word, unsigned long long increment) {
  emu::atomic_word(word, "atomicAdd outside a running fiber", "atomicAdd needs an aligned word", "atomicAdd outside launch shared memory",
                   "atomicAdd to read-only weights");
  return __atomic_fetch_add(word, increment, __ATOMIC_RELAXED);
}
#endif

// All atomic functions of CUDA's headers on integers, float and double, with the conversions of their arguments. The switches above then add nothing.
#ifdef CUDA_EMU_ATOMICS
#include "atomics.h"
#include "nv_atomics.h"
#endif

#ifdef CUDA_EMU_THREADFENCE
static inline void __threadfence_block() { emu::fence(false); }
static inline void __threadfence() { emu::fence(); }
static inline void __threadfence_system() { emu::fence(); }
#endif

#if defined(CUDA_EMU_ENABLE_DDIV_RN) || defined(CUDA_EMU_ENABLE_DOUBLE_RN) || defined(CUDA_EMU_ENABLE_DSUB_RN)
namespace emu {
// The binary64 NaN that a GB10 gives: the first of the two words that is one, made quiet, or the one below if neither is, as for zero by zero.
inline double nan64(uint64_t first, uint64_t second) {
  const auto is = [](uint64_t w) { return (w & ~(1ull << 63)) > 0x7ff0000000000000ull; };
  return bits<double>(is(first) ? first | 1ull << 51 : is(second) ? second | 1ull << 51 : uint64_t{0xfff8000000000000ull});
}
}  // namespace emu
#endif

#ifdef CUDA_EMU_ENABLE_DDIV_RN
// Binary64 division. Zero by zero is a quiet NaN, not a stop: a kernel can divide before it checks a total.
static inline double __ddiv_rn(double a, double b) {
  static_assert(sizeof(double) == 8 && FLT_RADIX == 2 && DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024 && DBL_MIN_EXP == -1021,
                "binary64 required");
  constexpr uint64_t sign = 1ull << 63, hidden = 1ull << 52, inf = 0x7ff0000000000000ull;
  uint64_t x = emu::bits<uint64_t>(a), y = emu::bits<uint64_t>(b);
  const uint64_t polarity = (x ^ y) & sign;
  x &= ~sign;
  y &= ~sign;
  if (x > inf || y > inf || (x == 0 && y == 0) || (x == inf && y == inf))
    return emu::nan64(emu::bits<uint64_t>(a), emu::bits<uint64_t>(b));
  if (x == inf || y == 0) return emu::bits<double>(polarity | inf);
  if (x == 0 || y == inf) return emu::bits<double>(polarity);

  // Finite, nonzero. Normalize to 53 bits and return the exponent with the same bias for both operands.
  const auto normalize = [](uint64_t& v) {
    const int field = int(v >> 52);
    if (field) {
      v = (v & (hidden - 1)) | hidden;
      return field;
    }
    const int shift = __builtin_clzll(v) - 11;
    v <<= shift;
    return 1 - shift;
  };
  int exponent = normalize(x) - normalize(y);
  if (x < y) {
    x <<= 1;
    --exponent;
  }
  // 1 <= x/y < 2. At exponent -1075 only equality is exactly halfway to the least subnormal.
  if (exponent > 1023) return emu::bits<double>(polarity | inf);
  if (exponent < -1074) return emu::bits<double>(polarity | uint64_t(exponent == -1075 && x > y));

  // Divide at the final spacing, including gradual underflow. The numerator needs at most 54 + 52 bits.
  const int shift = exponent < -1022 ? exponent + 1074 : 52;
  const auto numerator = static_cast<unsigned __int128>(x) << shift;
  uint64_t q = uint64_t(numerator / y);
  const uint64_t twice = 2 * uint64_t(numerator % y);
  if (twice > y || (twice == y && (q & 1))) ++q;
  // Adding the significand includes its hidden bit and propagates any carry into the exponent.
  const uint64_t base = uint64_t(exponent + 1074 - shift) << 52;
  return emu::bits<double>(polarity | (base + q));
}
#endif

// Keep the two roundings distinct even in a multiply followed by an add.
#ifdef CUDA_EMU_ENABLE_DOUBLE_RN
namespace emu::double_rn {
static_assert(sizeof(double) == 8 && FLT_RADIX == 2 && DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024 && DBL_MIN_EXP == -1021,
              "binary64 required");
using Wide = unsigned __int128;
constexpr uint64_t sign = 1ull << 63;
constexpr uint64_t hidden = 1ull << 52;
constexpr uint64_t inf = 0x7ff0000000000000ull;

// Magnitude is mantissa * 2^scale. Subnormals use the smallest normal's scale.
struct Parts {
  uint64_t mantissa;
  int scale;
};

inline Parts unpack(uint64_t magnitude) {  // of a finite number
  const int field = int(magnitude >> 52);
  return {(magnitude & (hidden - 1)) | (field ? hidden : 0), field ? field - 1075 : -1074};
}

// Round once, directly at the subnormal spacing if necessary. The exact integer has at most 107 bits.
inline double pack(uint64_t polarity, Wide value, int scale) {
  if (!value) return bits<double>(polarity);
  const uint64_t hi = uint64_t(value >> 64);
  const int top = hi ? 127 - __builtin_clzll(hi) : 63 - __builtin_clzll(uint64_t(value));
  int shift = top - 52;
  if (scale + shift < -1074) shift = -1074 - scale;
  if (shift >= 128) return bits<double>(polarity);

  Wide kept;
  if (shift > 0) {
    kept = value >> shift;
    const Wide tail = value - (kept << shift);
    const Wide half = Wide(1) << (shift - 1);
    if (tail > half || (tail == half && (kept & 1))) ++kept;
  } else {
    kept = value << -shift;
  }
  if (scale + shift > 971) return bits<double>(polarity | inf);
  // Including the hidden bit adds one to the biased exponent for normals and propagates a rounding carry.
  const uint64_t biased = uint64_t(scale + shift + 1074) << 52;
  return bits<double>(polarity | (biased + uint64_t(kept)));
}
}  // namespace emu::double_rn

static inline double __dmul_rn(double a, double b) {
  using namespace emu::double_rn;
  const uint64_t x = emu::bits<uint64_t>(a), y = emu::bits<uint64_t>(b);
  const uint64_t mx = x & ~sign, my = y & ~sign;
  if (mx >= inf || my >= inf) {
    if (mx > inf || my > inf || !mx || !my) return emu::nan64(y, x);  // infinity by zero too
    return emu::bits<double>(((x ^ y) & sign) | inf);
  }
  const Parts p = unpack(mx), q = unpack(my);
  return pack((x ^ y) & sign, Wide(p.mantissa) * q.mantissa, p.scale + q.scale);
}

static inline double __dadd_rn(double a, double b) {
  using namespace emu::double_rn;
  uint64_t x = emu::bits<uint64_t>(a), y = emu::bits<uint64_t>(b);
  if ((x & ~sign) >= inf || (y & ~sign) >= inf) {
    if ((x & ~sign) > inf || (y & ~sign) > inf || (x ^ y) == sign) return emu::nan64(y, x);  // opposite infinities too
    return (x & ~sign) == inf ? a : b;
  }
  if ((x & ~sign) < (y & ~sign)) std::swap(x, y);
  const Parts p = unpack(x & ~sign), q = unpack(y & ~sign);
  if (!p.mantissa) return emu::bits<double>(x & y);  // Only -0 plus -0 gives -0.
  const int gap = p.scale - q.scale;
  // Beyond 54 places the smaller term is strictly below even the half-step just below a power of two.
  if (gap > 54) return emu::bits<double>(x);
  const Wide big = Wide(p.mantissa) << gap;
  const Wide sum = ((x ^ y) & sign) ? big - q.mantissa : big + q.mantissa;
  return pack(sum ? x & sign : 0, sum, q.scale);
}
#endif

#ifdef CUDA_EMU_ENABLE_CLZ
static inline constexpr uint32_t __clz(uint32_t v) noexcept { return emu::clz(v); }
#endif

// The integer's 32 bits as an FP32 value, not its value converted.
#ifdef CUDA_EMU_INT_AS_FLOAT
static inline float __int_as_float(int v) { return emu::bits<float>(v); }
#endif

// Copy object representations even for signaling NaNs. Extract and join the
// words numerically so the high argument is always bits 63 through 32.
#ifdef CUDA_EMU_FLOAT_BITS
static_assert(sizeof(int) == 4 && sizeof(long long) == 8 && sizeof(float) == 4 && sizeof(double) == 8 &&
              FLT_RADIX == 2 && FLT_MANT_DIG == 24 && DBL_MANT_DIG == 53, "FP32 and FP64 required");
static inline int __float_as_int(float x) { return emu::bits<int>(x); }
static inline long long __double_as_longlong(double x) { return emu::bits<long long>(x); }
static inline int __double2hiint(double x) { return emu::bits<int>(uint32_t(emu::bits<uint64_t>(x) >> 32)); }
static inline int __double2loint(double x) { return emu::bits<int>(uint32_t(emu::bits<uint64_t>(x))); }
static inline double __hiloint2double(int hi, int lo) {
  return emu::bits<double>((uint64_t(uint32_t(hi)) << 32) | uint32_t(lo));
}
#endif

#ifdef CUDA_EMU_SATURATEF
// All negative encodings and both signs of NaN go to positive zero.
// Compare positive encodings as integers to retain subnormals.
static inline float __saturatef(float x) {
  const uint32_t u = emu::bits<uint32_t>(x);
  if (u > 0x7f800000u) return 0.0f;
  return u >= 0x3f800000u ? 1.0f : x;
}
#endif

#ifdef CUDA_EMU_LONGLONG_AS_DOUBLE
static inline double __longlong_as_double(long long v) {
  static_assert(sizeof(long long) == 8 && sizeof(double) == 8 && FLT_RADIX == 2 &&
                DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024 && DBL_MIN_EXP == -1021,
                "__longlong_as_double requires 64-bit long long and binary64");
  return emu::bits<double>(v);
}
#endif

#ifdef CUDA_EMU_ENABLE_DSUB_RN
// Exact binary64 subtraction, independent of host rounding and of the optional double add and multiply.
static inline double __dsub_rn(double x, double y) {
  static_assert(sizeof(double) == 8 && FLT_RADIX == 2 && DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024 && DBL_MIN_EXP == -1021,
                "binary64 required");
  using Wide = unsigned __int128;
  constexpr uint64_t sign = 1ull << 63, hidden = 1ull << 52, inf = 0x7ff0000000000000ull;

  // Order the two terms of x + (-y) by magnitude. The larger one supplies the result sign.
  uint64_t a = emu::bits<uint64_t>(x), b = emu::bits<uint64_t>(y) ^ sign;
  if ((a & ~sign) < (b & ~sign)) std::swap(a, b);
  const uint64_t ma = a & ~sign, mb = b & ~sign;
  const bool cancel = ((a ^ b) & sign) != 0;
  if (ma > inf || (ma == inf && mb == inf && cancel)) return emu::nan64(emu::bits<uint64_t>(y), emu::bits<uint64_t>(x));
  if (ma == inf) return emu::bits<double>(a);
  if (!ma) return emu::bits<double>(a & b);  // Only -0 minus +0 gives -0.
  if (!mb) return emu::bits<double>(a);
  if (ma == mb && cancel) return 0.0;

  // Subnormals have the spacing of exponent field 1, without the hidden bit.
  const int ea = ma < hidden ? 1 : int(ma >> 52);
  const int eb = mb < hidden ? 1 : int(mb >> 52);
  const int gap = ea - eb;
  // Even just below a power of two, a gap above 54 is strictly short of the midpoint.
  if (gap > 54) return emu::bits<double>(a);
  const Wide big = Wide((ma & (hidden - 1)) | (ma >= hidden ? hidden : 0)) << gap;
  const Wide small = (mb & (hidden - 1)) | (mb >= hidden ? hidden : 0);
  const Wide v = cancel ? big - small : big + small;

  // Nonzero, at most 107 bits. Cancellation can normalize left only as far as the subnormal spacing.
  const uint64_t hi = uint64_t(v >> 64);
  const int top = hi ? 127 - __builtin_clzll(hi) : 63 - __builtin_clzll(uint64_t(v));
  int shift = top - 52;
  if (eb + shift < 1) shift = 1 - eb;
  uint64_t kept;
  if (shift > 0) {
    kept = uint64_t(v >> shift);
    const Wide remainder = v - (Wide(kept) << shift);
    const Wide half = Wide(1) << (shift - 1);
    if (remainder > half || (remainder == half && (kept & 1))) ++kept;
  } else {
    kept = uint64_t(v << -shift);
  }
  // The hidden bit supplies one exponent unit. A carry can also round the largest finite value to infinity.
  const uint64_t magnitude = eb + shift >= 2047 ? inf : (uint64_t(eb + shift - 1) << 52) + kept;
  return emu::bits<double>((a & sign) | magnitude);
}
#endif

// A device ends the kernel here and reports an error; the process stops instead.
#ifdef CUDA_EMU_TRAP
[[noreturn]] static inline void __trap() { emu::stop("the kernel called __trap"); }
#endif

// CUDA's names for a debugger and a profiler, as a GB10 has them when neither is there.
#ifdef CUDA_EMU_DEBUG_NAMES
// The same instruction as __trap.
[[noreturn]] static inline void __brkpt() { emu::stop("the kernel called __brkpt, and there is no debugger"); }
// Nobody counts the events 0 to 15, and a program cannot tell that they happened. The device ends the kernel at any other.
static inline void __prof_trigger(int event) {
  if (event < 0 || event > 15) emu::stop("the kernel called __prof_trigger with an event outside 0 to 15");
}
// Hardware counters, whose values nothing here could give. A call does not compile, and the compiler says why; GCC before 12 only that they are deleted.
#if defined(__has_attribute)
#if __has_attribute(unavailable)
#define CUDA_EMU_NO_COUNTER __attribute__((unavailable("cuda_emu: there are no hardware performance counters to read")))
#endif
#endif
#ifdef CUDA_EMU_NO_COUNTER
CUDA_EMU_NO_COUNTER unsigned int __pm0(void);
CUDA_EMU_NO_COUNTER unsigned int __pm1(void);
CUDA_EMU_NO_COUNTER unsigned int __pm2(void);
CUDA_EMU_NO_COUNTER unsigned int __pm3(void);
#undef CUDA_EMU_NO_COUNTER
#else
unsigned int __pm0(void) = delete;
unsigned int __pm1(void) = delete;
unsigned int __pm2(void) = delete;
unsigned int __pm3(void) = delete;
#endif
#endif

// The qualifier of CUDA. A macro of this name breaks a C++ library header that is read after it and has __attribute__((__noinline__)):
// include those first. The ones that cuda_emu.h needs are above.
#ifdef CUDA_EMU_NOINLINE
#define __noinline__ __attribute__((noinline))
#endif

#endif

/* Outside the include guard: without this, a switch that comes too late would leave the bool without a word. */
#if defined(CUDA_EMU_ENABLE_BALLOT_INT) && !defined(CUDA_EMU_BALLOT_INT)
#error "define CUDA_EMU_ENABLE_BALLOT_INT before the first include of cuda_builtins.h"
#endif
