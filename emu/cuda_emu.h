/* cuda_emu.h — enough of CUDA to run supported kernel source on the CPU.
 *
 * CPU test aid; requires neither a GPU nor the CUDA runtime.
 *
 * A grid runs block by block. A block's threads are fibers; one runs until it reaches a barrier, or an
 * instruction that its whole warp executes together (shuffle, ldmatrix, mma), hands in its operands
 * and yields. Between two barriers the warps run one after the other, in an order drawn anew each time,
 * so that a read of another warp's data without a barrier finds old data in one of the orders. A
 * cp.async leaves a pattern at its destination until the thread waits for it. Shared memory starts as
 * a pattern, and a pattern behind the launch's size must be intact at the end of every block.
 *
 * It stops the process, with a message, on: a warp instruction not all 32 lanes take part in, lanes at
 * different instructions, a barrier only some threads reach, threads at different barriers, shared addresses
 * out of bounds or not aligned as the instruction asks, an __ldg of anything but the call's weights. It does
 * not model time, L2 or the memory order of the device. */
#ifndef CUDA_EMU_H
#define CUDA_EMU_H

#include <math.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ucontext.h>

#include <functional>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef CUDA_EMU_CORE_TYPES_ONLY
#include <cuda_core_types.h> /* dim3, uint2 and the like, and the qualifiers, without the host's runtime API */
#else
#include <cuda_runtime.h> /* include/cuda_runtime.h, not the toolkit's: dim3, uint2 and the like, and the qualifiers */
#endif

#include "arith.h"
#include "fdiv_rn.h"
#include "tensor_sum.h"

// Opt in per translation unit. Some callers already supply the CUDA spelling. CUDA_EMU_ENABLE_VECTORS has these three and all others.
#if defined(CUDA_EMU_MAKE_UINT4) && !defined(CUDA_EMU_ENABLE_VECTORS)
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
#endif
#if defined(CUDA_EMU_MAKE_FLOAT4) && !defined(CUDA_EMU_ENABLE_VECTORS)
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
#endif

// Define CUDA_EMU_SHORT2 before the first include. In the packed word
// x occupies bits 0..15 and y bits 16..31, both signed two's-complement.
#if defined(CUDA_EMU_SHORT2) && !defined(CUDA_EMU_ENABLE_VECTORS)
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ && sizeof(short) == 2 && __SHRT_MAX__ == 32767,
              "short2 requires little-endian 16-bit shorts");
struct alignas(4) short2 { short x, y; };
static_assert(sizeof(short2) == 4 && alignof(short2) == 4);
static inline short2 make_short2(short x, short y) { return {x, y}; }
#endif

/* ---- scalar intrinsics ---------------------------------------------------------------- */

static inline float __uint_as_float(uint32_t v) { return emu::bits<float>(v); }
static inline uint32_t __float_as_uint(float f) { return emu::bits<uint32_t>(f); }
static inline float __fmul_rn(float a, float b) { return emu::mul_rn(a, b); }
static inline float __fadd_rn(float a, float b) { return emu::add_rn(a, b); }
static inline float __fmaf_rn(float a, float b, float c) { return emu::fma_rn(a, b, c); }
static inline int __float2int_rn(float x) { return emu::int_rn(x); }
namespace emu {
/* The call's weights, which no kernel writes: all that may be loaded with `.nc` (check_weight). */
void weights(const void* base, size_t bytes);
void check_weight(const void* p, size_t bytes);
[[noreturn]] void stop(const char* what);

/* The types that CUDA's `__ldg` and its loads and stores with a cache hint take: integers, float and double, the 16-bit numbers, and their vectors of two and four up to 16 bytes, but none of
 * `long`. By their members, as a file has only the vectors that it asks for. */
template <class T, class = void> struct loadable : std::bool_constant<std::is_arithmetic_v<T> && !std::is_same_v<T, bool> && sizeof(T) <= 8> {};
template <class T> struct loadable<T, std::void_t<decltype(T::code)>> : std::bool_constant<sizeof(T) == 2> {};
template <class T> struct loadable<T, std::void_t<decltype(T::x), decltype(T::y)>>
    : std::bool_constant<loadable<decltype(T::x)>::value && !std::is_same_v<decltype(T::x), long> && !std::is_same_v<decltype(T::x), unsigned long> && sizeof(T) <= 16 &&
                         (sizeof(T) == 2 * sizeof(T::x) || sizeof(T) == 4 * sizeof(T::x))> {};
template <class T>
inline constexpr bool vector_weight = std::is_class_v<T> && loadable<T>::value;
/* All that __ldg asks of an address, and the first thing it does. It reads nothing there, so a test can ask it about any address. */
template <class T>
__forceinline__ void check_load(const T* p) {
  check_weight(p, sizeof(T));
  // CUDA requires the absolute address of a vector to be a multiple of its size.
  // In particular, host uint2 and float2 may have only four-byte alignment.
  if constexpr (vector_weight<std::remove_cv_t<T>>)
    if (reinterpret_cast<uintptr_t>(p) % sizeof(T)) stop("__ldg: misaligned vector weight");
}
}  // namespace emu

// No vector of one, three or more than 16 bytes, nothing of a file's own, and no volatile memory.
template <class T>
static inline std::enable_if_t<emu::loadable<std::remove_cv_t<T>>::value && !std::is_volatile_v<T>, T> __ldg(const T* p) {
  emu::check_load<T>(p);
  if constexpr (emu::vector_weight<std::remove_cv_t<T>>) {
    std::remove_cv_t<T> value;
    memcpy(static_cast<void*>(&value), p, sizeof value);
    return value;
  } else {
    return *p;
  }
}
namespace emu {
bool device_shared();
uint64_t to_shared(const void* p);
}  // namespace emu
static inline uint64_t __cvta_generic_to_shared(const void* p) { if (emu::device_shared()) return emu::to_shared(p); return (uint64_t)(uintptr_t)p; }
static inline uint32_t __byte_perm(uint32_t x, uint32_t y, uint32_t s) {
  const uint64_t v = ((uint64_t)y << 32) | x;
  uint32_t r = 0;
  for (int i = 0; i < 4; i++) r |= (uint32_t)((v >> (8u * ((s >> (4 * i)) & 7u))) & 255u) << (8 * i);
  return r;
}
// As in CUDA, whose narrowest are for int, the answer for two bool, char or short is an int.
template <class T>
static inline std::conditional_t<std::is_integral_v<T> && sizeof(T) < sizeof(int), int, T> min(T a, T b) {
  return b < a ? b : a;
}
template <class T>
static inline std::conditional_t<std::is_integral_v<T> && sizeof(T) < sizeof(int), int, T> max(T a, T b) {
  return a < b ? b : a;
}
namespace emu {
// Two whole numbers of different types that are the same after promotion, or but for the sign: CUDA has a min for these. The type of both is then the unsigned one, if either is.
template <class A, class B, bool = std::is_integral_v<A> && std::is_integral_v<B> && !std::is_same_v<A, B>> struct MinOf {};
template <class A, class B> struct MinOf<A, B, true> : std::enable_if<std::is_same_v<std::make_unsigned_t<decltype(+A())>, std::make_unsigned_t<decltype(+B())>>, decltype(A() + B())> {};
template <> struct MinOf<uint32_t, uint64_t, true> { typedef uint32_t type; };  // API 1 has this one, CUDA does not
}  // namespace emu
// No plain function for these: it would take a float and a double too, by conversion.
template <class A, class B>
static inline typename emu::MinOf<A, B>::type min(A a, B b) {
  using T = decltype(a + b);
  return typename emu::MinOf<A, B>::type(T(b) < T(a) ? T(b) : T(a));
}
static inline int __popc(uint32_t v) { return __builtin_popcount(v); }

namespace emu {
[[noreturn]] inline void no_instruction() { stop("an instruction the emulator does not have"); }
}  // namespace emu

/* ---- the block ----------------------------------------------------------------------------------------- */

namespace emu {

/* An instruction of a whole warp: each lane's operands, and room for its results. */
struct Lane {
  uint32_t in[16];
  uint32_t out[4];
};
typedef void (*WarpFn)(Lane* const lanes[32]);

struct Copy {
  void* dst;
  const void* src;
  uint32_t bytes, group;
};

/* A function of these headers that uses a thread-local variable of its own. To the race check any other one is a `__shared__` variable of the kernel. */
#define CUDA_EMU_UNSEEN __attribute__((no_sanitize("thread")))
/* The same for a thread-local variable of the emulator: the race check leaves this section out. */
#define CUDA_EMU_OWN __attribute__((section("emu_own")))
enum State { RUN, WARP, BLOCK, DONE, LOOK }; /* LOOK: it saw that it has to wait, and looks again when others had a turn */

struct Fiber {
  jmp_buf at;
  ucontext_t start;
  std::unique_ptr<char[]> stack;
  bool started = false;
  State state = DONE;
  uint3 tid;
  WarpFn fn = nullptr;
  Lane lane;
  std::vector<Copy> copies;
  uint32_t group = 0; /* cp.async groups committed so far */
  const void* barrier = nullptr; /* the block barrier it waits at: one address for each in the source */
};

struct Block {
  void* unused_fibers[sizeof(std::vector<std::unique_ptr<Fiber>>) / sizeof(void*)] = {}; /* they keep the layout of ABI 2 */
  Fiber* cur = nullptr;
  jmp_buf scheduler = {};
  void* unused_body[sizeof(std::function<void()>) / sizeof(void*)] = {};
  dim3 grid, dims;
  uint3 idx = {};
  uint64_t rng = 0x9E3779B97F4A7C15ull;
  /* The launch's shared memory. */
  uint8_t* sm = nullptr;
  size_t sm_cap = 0, sm_size = 0;
  const uint8_t* weights = nullptr;
  size_t weight_bytes = 0;
};
/* A thread's B has these values from the start, and nothing sets them later: with -fno-extern-tls-init a caller's first
 * use of B runs no initializer, and one that ran at the library's first use would replace a seed set before it. */
static_assert((Block(), true) && std::is_trivially_destructible<Block>::value, "B must need no code at the start or end of a thread");
extern thread_local Block B;
/* The threads of a block, and where one is among them: x first, then y, then z. 32 that follow each other are a warp, and the last one can have fewer. */
inline bool too_large(dim3 block) { return block.x > 1024u || block.y > 1024u || block.z > 64u || uint64_t(block.x) * block.y * block.z > 1024u; }
/* Always inline: the race check calls them, and without optimization the link may take the copy of a kernel file, which calls the race check. */
[[gnu::always_inline]] inline uint32_t block_threads() { return B.dims.x * B.dims.y * B.dims.z; }
[[gnu::always_inline]] inline uint32_t thread_number(const Fiber& f) { return f.tid.x + B.dims.x * (f.tid.y + B.dims.y * f.tid.z); }
inline uint32_t lane_number() { return thread_number(*B.cur) % 32u; }

/* Where `extern __shared__` arrays of the kernel file live. */
void shared_region(void* base, size_t capacity);
void run_grid(dim3 grid, dim3 dims, size_t smem, std::function<void()> body);
/* Opt-in, outside API 1, for the later launches of this host thread: up to `blocks` blocks of a grid are there at once and take turns, so that one can wait for a
 * word that another writes. 0 or 1 is the default, one block after the other. Each of these blocks has a host thread of its own, and one of them runs at a time.
 * So each has its own `__shared__` variables and block votes. ready() runs once on each of these host threads before the first block. It must give the thread a
 * shared region of its own by shared_region(), and set what else the kernel reads of the host thread, such as p1::emu_rounding. The launch stops when `limit`
 * turns go by and no block ends. */
void blocks_together(uint32_t blocks, std::function<void()> ready = {}, uint64_t limit = 1000000);
/* A cooperative launch, outside API 1: all blocks of the grid are there together and can meet at the barrier below. It needs blocks_together() for as many blocks as the grid
 * has, or stops before the first one runs. Only this launch is one, and the next run_grid() is not. */
void run_cooperative_grid(dim3 grid, dim3 dims, size_t smem, std::function<void()> body);
/* Whether the running launch is one. The barrier stops in another, before the lane does anything else. */
bool cooperative();
/* The barrier of all threads of a cooperative grid, in two parts or in one. Each part is also a barrier of the block, as in CUDA's cooperative_groups: barrier 0. What is before
 * the arrival of a thread is before what any thread does behind its wait. grid_wait() takes what grid_arrive() gave. */
uint64_t grid_arrive();
void grid_wait(uint64_t arrival);
void grid_sync();
/* Grids this thread has started: every launch, by whatever name the source calls it, ends in run_grid. Who keeps a log by
 * wrapping the names of launches compares its length with this one, and sees a name that was not wrapped. */
uint64_t launch_count();
/* Whether a grid of this thread is running, also where the scheduler has no current lane. Another launch then stops. Outside API 1. */
bool launching();
void yield(State s);
/* Every __threadfence. It changes no value: one lane runs at a time, and a store is seen at once. The race check follows what it orders: with
 * other blocks too, or in the block alone. Outside API 1. */
void fence(bool other_blocks = true);
/* The next atomic access of the running lane holds inside its block alone, for the race check. Outside API 1. */
void block_atomic();
/* Whether an address is in the shared memory of a block of the running cluster, or of the running block. cluster.h has CUDA's names for it. */
bool cluster_shared(const void* p, bool own_block_only);
/* An atomic that is none of the compiler's, in two steps, between which no other lane runs. The first gives the old bytes. The second tells the race check of n accesses in a row, each to an
 * object of its own, and writes the new bytes, or none for null. Outside API 1. */
void atomic_old(const void* word, void* old, size_t bytes);
void atomic_new(void* word, const void* value, size_t element, size_t n, bool in_block);
/* The same for nv_atomics.h, whose functions have an order and a scope: 0 the block, 1 the cluster, 2 all. atomic_scope is for the next atomic of the compiler's. A `store` has not read the word.
 * The fence can be an acquire or a release alone. Outside API 1. */
void ordered_fence(uint32_t scope, bool acquire, bool release);
void atomic_scope(uint32_t scope);
void atomic_put(void* word, const void* value, size_t bytes, uint32_t scope, int order, bool store);
/* The scheduler owns generation/participant state outside the public ABI layout. */
void block_sync(const void* barrier);    // of a block vote: every thread at the same place in the source
void block_barrier(const void* barrier); // of __syncthreads(): the same, but for one_block_barrier()
/* Opt-in, outside API 1, for the later launches of this host thread: warps that wait at different __syncthreads() of the source meet, as a device has one barrier for a block.
 * The lanes of a warp must still be at the same one, and a block vote meets only itself. */
void one_block_barrier(bool on);
void warp_barrier(const void* site, uint32_t mask);
/* Read only, outside API 1, and kept outside the layout of Fiber: the site of the last __syncwarp that a lane of the calling warp has passed in this block, which is
 * where the scheduler let its group go on, or null if it has passed none. A site is the place of that __syncwarp in the source,
 * one object for each, so it does not depend on how the host compiler lays out the code. The calling lane must be running;
 * `lane` is a lane of its warp (0 to 31). */
const void* last_warp_sync_site();
const void* last_warp_sync_site(uint32_t lane);
/* The mask of that __syncwarp, as the lanes of the warp it named, or 0 if the lane has passed none. */
uint32_t last_warp_sync_mask();
uint32_t last_warp_sync_mask(uint32_t lane);
/* The 16 barriers of a block, by number and not by place in the source: for all warps that have not ended, or for as many as `threads` are. Barrier 0 is that of __syncthreads(). Outside API 1. */
void named_barrier(uint32_t id);
void named_barrier_count(uint32_t id, uint32_t threads);

/* The running lane waits for what another lane, block or copy does, and looks again when others had a turn. A launch stops when all that its lanes do is look. Outside API 1. */
void look_again();
/* A lane that loads the same words again and again, and finds the same there, waits for another one: after 33 equal answers the next lane gets its turn. A wait that
 * takes a hundred thousand turns is one for something that never comes, and stops. Inline PTX loads and the __nv_atomic functions both use it. Outside API 1. */
void polled(uint64_t address, uint64_t value);
/* A clock that no device has: it goes up at each look at it, and when a lane looks again. Outside API 1. */
uint64_t clock_cycles();
uint64_t grid_id();
void sleep_lane(uint32_t nanoseconds);

/* mbarrier.*.shared.b64, outside API 1. A state is what a GB10 gives: the parity of the phase in bit 63, and below it 2^20 less the arrivals that are missing.
 * Layout v1 has a report of each phase besides, which only instructions write that the emulator does not have: it is always 0. It counts up to 511 arrivals. */
void mbarrier_init(uint64_t* word, uint32_t count, uint32_t layout = 0);
void mbarrier_inval(uint64_t* word);
uint64_t mbarrier_arrive(uint64_t* word, bool drop);
enum class Touch { all, arrival, wait }; /* what an instruction does to the word, for the race check: `all` sets it up or makes it invalid */
bool mbarrier_wait(uint64_t* word, bool parity, bool sleep); /* test_wait, or try_wait, which gives others a turn before it says no */
constexpr uint32_t mbarrier_pending(uint64_t state) { return 0x100000u - uint32_t(state >> 43 & 0xFFFFFu); }
/* cp.async.mbarrier.arrive.shared.b64: one more arrival, which comes when all copies are there that the lane has issued so far. They come when a lane waits for them, and not before. */
void copies_arrive_on(uint64_t* word);

/* p … p + n lies in the `__shared__` variables of this block that have a size of their own. The race check stops here: it knows copies, barriers and matrix rows in the memory of the launch only. */
bool in_variables(const void* p, size_t n);
/* p … p + n lies in the block's shared memory, at a multiple of `align`. */
inline void check_shared(const void* p, size_t n, size_t align, const char* what) {
  const uint8_t* q = (const uint8_t*)p;
  if (q < B.sm || q + n > B.sm + B.sm_size) {
    if (uintptr_t(q) & (align - 1) || !in_variables(q, n)) stop(what);
  } else if ((uintptr_t)(q - B.sm) & (align - 1)) stop(what);
}

/* The bytes from here on in a `__shared__` variable of this block with a size of its own, or null. If they begin in one and end behind it, it stops. LOW: by the low 32 bits of the address. */
uint8_t* in_variable(uint64_t address, size_t n, bool low = false);
/* For instructions that take such a variable as well as the memory of the launch. */
inline void check_block(const void* p, size_t n, size_t align, const char* what) {
  const uintptr_t at = uintptr_t(p) - uintptr_t(B.sm);
  if (at < B.sm_cap || !in_variable(uintptr_t(p), n) || (uintptr_t(p) & (align - 1))) check_shared(p, n, align, what);
}

/* In which memory an address is: that of the block, that of a lane, whose variables are on its stack, or else global memory. */
inline bool in_shared(const void* p) { return uintptr_t(p) - uintptr_t(B.sm) < B.sm_cap; }
bool in_local(const void* p);   // of any lane of this host thread, as a device answers: a pointer that another lane handed over is local too
bool own_local(const void* p);  // of the running lane, the only one that can use it
/* Also a `__shared__` variable with a size of its own, which is not in the region of the launch. */
bool in_block(const void* p);
/* The place in the `__shared__` variables of a block of the cluster with these low 32 bits, or with this number of a device. Null if there is none. Without a rank it is the lane's own block. */
uint8_t* variable_at(uint32_t number, size_t bytes, uint32_t rank = UINT32_MAX);
/* From the number that __cvta_generic_to_… gave back to the pointer. It can also be the low 32 bits of it. A number of another block, unless it is one of the cluster, or of another
 * lane stops, as does one of another memory. */
void* from_shared(uint64_t number);
void* from_local(uint64_t number);
void* from_global(uint64_t number);
uint64_t to_local(const void* p);
uint64_t to_global(const void* p);  // with device_shared_addresses() an address in another memory stops here already
/* Constant memory and `__grid_constant__` parameters: tools/constant_memory.py makes these objects, one behind each variable, and one at the start of each kernel for its parameters, in their order.
 * What none of them named is neither. As on a GB10 the numbers count from the first variable of a file, and from the first parameter of the kernel. A second file comes behind the first one. Outside API 1. */
struct ConstantVariable {
  ConstantVariable(const void* variable, size_t bytes, size_t align, uint32_t place, uint32_t all);  // place: which one of `all` in its file it is in the memory
};
struct Parameter {
  const void* place;
  size_t bytes, align;
  bool grid_constant;
};
class Parameters {
 public:
  Parameters(std::initializer_list<Parameter> all);
  ~Parameters();
  Parameters(const Parameters&) = delete;
  struct Known;

 private:
  Known* known;
};
bool in_constant(const void* p);
bool in_parameter(const void* p);  // also in the copy of another lane. It is on a stack, but in_local() stays as it is
uint64_t to_constant(const void* p);
void* from_constant(uint64_t number);
uint64_t to_parameter(const void* p);
void* from_parameter(uint64_t number);
/* Opt-in, outside API 1, for the later launches of this host thread: the number of a place in shared memory is that of a GB10 and not the host's address. It is rank * 2^24 + 1024 + the
 * place, the same in every block, and only such a number leads back. The launch memory begins `variables` bytes behind the 1024: what the kernel's `__shared__` variables take, with
 * the padding, which only its compiler knows. A kernel without any needs nothing else. */
void device_shared_addresses(bool on, uint32_t variables = 0);
/* A `__shared__` variable of the running kernel, for device_shared_addresses(): each lane says it at the start, for one after the other as they stand in the source. The number of a variable that was
 * not said stops, and so does that of the place right behind one. Without the switch this does nothing. */
void shared_variable(const void* variable, size_t bytes, size_t align);
/* Whether the switch is on, and where the launch memory begins in the window of a block: 1024 without it. */
bool device_shared();
uint32_t shared_start();

/* Opt-in checks for warp-private, word-written scratch. Instrument every access to the region.
 * A byte or halfword load consumes the word containing it. These calls never yield. */
void scratch_access(const void* address, size_t width, bool store);
inline void scratch_store(uint32_t* p, uint32_t v) {
  scratch_access(p, 4, true);
  memcpy(p, &v, 4);
}
template <class T>
inline T scratch_load(const T* p) {
  static_assert(std::is_same_v<T, uint8_t> || std::is_same_v<T, uint16_t> || std::is_same_v<T, uint32_t>);
  scratch_access(p, sizeof(T), false);
  T v;
  memcpy(&v, p, sizeof v);
  return v;
}

/* What an instruction that reads operands through pointers asks before that. */
inline void running_lane() { if (!B.cur || B.cur->state != RUN) stop("a warp instruction outside a running lane"); }
/* The lanes of a warp meet: each gives n words, and fn runs once with all of them. Only for a running lane. In a callback of the scheduler
 * B.cur is a suspended one, and this would write over what is saved of it. Whoever reads operands before this call must ask first. */
inline Lane& warp_op(WarpFn fn, const uint32_t* in, uint32_t n) {
  if (!B.cur || B.cur->state != RUN) stop("a warp instruction outside a running lane");
  Fiber* f = B.cur;
  if (n) memcpy(f->lane.in, in, 4 * n);
  f->fn = fn;
  yield(WARP);
  return B.cur->lane;
}

/* The opt-in check of shared_races.h. A file compiled for it needs the library that has it, and tries it at program start with
 * a store of its own, before constructors with a higher priority number or none. Every other file with this header, except those
 * without a kernel, leaves a mark. A launch stops if a store was not made yet or did not arrive, or if the program has the check
 * and a mark. */
#ifdef CUDA_EMU_SHARED_RACES
#ifndef __SANITIZE_THREAD__
#error "the race check needs the compile options of cuda_emulator::races"
#endif
void races_expect(const volatile char* p);
void races_arrived();
[[gnu::used, gnu::section("emu_checked")]] static volatile char races_file = 0;
[[gnu::constructor(101)]] static void races_try() {
  races_expect(&races_file);
  races_file = 1;
  races_arrived();
}
#elif !defined(CUDA_EMU_NO_KERNEL)
[[gnu::used, gnu::section("emu_unchecked")]] static const char races_file = 0;
#endif
/* A store by the running thread. Null in a program without the check. */
__attribute__((weak)) void races_store(const void* p, size_t n);

inline void copy_async(void* dst, const void* src, uint32_t bytes) {
  check_block(dst, bytes, bytes, "cp.async: the destination is outside shared memory or not aligned");
  if ((uintptr_t)src & (bytes - 1)) stop("cp.async: the source is not aligned");
  if (races_store) races_store(dst, bytes);
  memset(dst, 0xA5, bytes);
  B.cur->copies.push_back({dst, src, bytes, B.cur->group});
}
/* The same with fewer bytes of the source, and zeros behind them. They come as a copy of their own. */
void copy_async_filled(void* dst, const void* src, uint32_t bytes, uint32_t from_source);
inline void copies_commit() { B.cur->group++; }
template <int N>
inline void copies_wait() {
  Fiber* f = B.cur;
  size_t keep = 0;
  for (const Copy& c : f->copies) {
    if (c.group + N < f->group) {
      if (races_store) races_store(c.dst, c.bytes);
      memcpy(c.dst, c.src, c.bytes);
    } else {
      f->copies[keep++] = c;
    }
  }
  f->copies.resize(keep);
}

/* The exchanges of the shuffles, the votes and the row load. They are in the library, so that each has one address in a program and its shared libraries. By that address
 * the scheduler tells what a lane is at, and whose rows the race check reads. An inline copy in a shared library with hidden names would have one of its own. */
template <int KIND> /* 0 xor, 1 up */
void shuffle_warp(Lane* const l[32]);
void shuffle_index_warp(Lane* const l[32]);
void shuffle_down_warp(Lane* const l[32]);
/* The same over the lanes of a mask, or of parts of a warp: in[0] the mask, then the operand, the width and the word of the lane. The scheduler has them meet as the reductions below. */
enum class Way { index, up, down, exclusive };
template <Way WAY>
void shuffle_part_warp(Lane* const l[32]);
void ballot_warp(Lane* const l[32]);
template <bool ALL> /* any or all */
void vote_warp(Lane* const l[32]);
/* The same votes over the lanes of a mask, in the way of the reductions below, and uni: all of them or none. */
enum class Vote { any, all, uni, ballot };
template <Vote OP>
void vote_part_warp(Lane* const l[32]);
void ldmatrix_warp(Lane* const l[32]);
void ldmatrix_x2_warp(Lane* const l[32]);
/* __activemask(): the lanes of a warp that wait at this place in the source when no lane of the warp can do anything else. */
void active_warp(Lane* const l[32]);
uint32_t active_mask(const void* site);
/* redux.sync over the lanes of a mask, which are what l has: null for any other. The scheduler has them meet when all of them are here with that mask. */
enum class Reduce { add_u32, add_s32, min_u32, min_s32, max_u32, max_s32, and_b32, or_b32, xor_b32 };
template <Reduce OP>
void reduce_warp(Lane* const l[32]);
/* match.any.sync and match.all.sync in the same way: the lanes of the mask that have the bits of this one, or the mask if all have the same bits, and 0 if not. */
template <bool ALL, uint32_t WORDS>
void match_warp(Lane* const l[32]);
/* The old, unlabelled marker is retained so stale direct callers fail closed.
 * The current builtin uses the distinct marker and records its site/mask/generation. */
inline void sync_warp(Lane* const[32]) { stop("unlabelled __syncwarp; rebuild with the current emulator headers"); }
inline void sync_warp_site(Lane* const[32]) { stop("__syncwarp requires a scheduler rendezvous"); }

/* shfl.sync over a part of a warp. Each lane has its own operand, of which the low five bits count. A lane that has ended or is not in the mask gives no word: who reads one stops. */
template <Way WAY, class T>
inline T shuffle_part(uint32_t mask, T v, uint32_t operand, uint32_t width) {
  static_assert(sizeof(T) <= 8);
  if (!B.cur || B.cur->state != RUN) stop("a shuffle outside a running lane");
  if (!(mask >> lane_number() & 1u)) stop("the mask of a shuffle does not have the calling lane");
  if (!width || width > 32u || (width & (width - 1u))) stop("the width of a shuffle is no power of two up to 32");
  uint32_t words[2] = {}, in[4] = {mask, operand, width};
  memcpy(words, &v, sizeof v);
  for (uint32_t k = 0; 4u * k < sizeof(T); ++k) {  // 64 bits go in two shuffles, as on a device
    in[3] = words[k];
    words[k] = warp_op(shuffle_part_warp<WAY>, in, 4).out[0];
  }
  memcpy(static_cast<void*>(&v), words, sizeof v);
  return v;
}
/* CUDA's own classes for the pairs of FP16 and BF16 (fp16_class.h), which are not trivially copyable, there neither. */
template <class T, class = void>
inline constexpr bool pair_class = false;
template <class T>
inline constexpr bool pair_class<T, std::void_t<typename T::cuda_emu_pair>> = std::is_same_v<T, typename T::cuda_emu_pair>;

/* A number of 16 bits or a pair of them, which have headers of their own. */
template <class T>
inline constexpr bool short_class = std::is_class_v<T> && (std::is_trivially_copyable_v<T> || pair_class<T>) && (sizeof(T) == 2 || sizeof(T) == 4);
template <class T>
inline constexpr bool shuffled_type = short_class<T> || (std::is_enum_v<T> && sizeof(T) == 4) || (std::is_arithmetic_v<T> && (sizeof(T) == 4 || sizeof(T) == 8));

/* As shfl.sync, both take the low five bits of the operand of each lane. */
template <int KIND, class T>
inline T shuffle(uint32_t mask, T v, uint32_t o, uint32_t width = 32) {
  static_assert(shuffled_type<T>, "shuffles of 32 or 64 bits, FP16 and BF16");
  if (sizeof(T) > 4 || mask != 0xFFFFFFFFu || width != 32u) return shuffle_part<KIND == 0 ? Way::exclusive : Way::up>(mask, v, o, width);
  uint32_t in[2] = {};
  memcpy(in, &v, sizeof v);
  in[1] = o;
  T r;
  memcpy(static_cast<void*>(&r), warp_op(shuffle_warp<KIND>, in, 2).out, sizeof r);
  return r;
}

/* Each lane names the lane it reads, modulo the width. */
template <class T>
inline T shuffle_index(uint32_t mask, T v, uint32_t from, uint32_t width = 32) {
  static_assert(shuffled_type<T>, "shuffles of 32 or 64 bits, FP16 and BF16");
  if (sizeof(T) > 4 || mask != 0xFFFFFFFFu || width != 32u) return shuffle_part<Way::index>(mask, v, from, width);
  uint32_t in[2] = {};
  memcpy(in, &v, sizeof v);
  in[1] = from;
  T r;
  memcpy(static_cast<void*>(&r), warp_op(shuffle_index_warp, in, 2).out, sizeof r);
  return r;
}

/* shfl.sync.down.b32: lane i takes the value of lane i + o, or keeps its own where that is past the last lane. Each lane has its own o, modulo 32. */
template <class T>
inline T shuffle_down(uint32_t mask, T v, uint32_t o, int width) {
  constexpr bool listed = std::is_same_v<T, int> || std::is_same_v<T, uint32_t> || std::is_same_v<T, float> || std::is_same_v<T, long> || std::is_same_v<T, unsigned long> ||
                          std::is_same_v<T, long long> || std::is_same_v<T, unsigned long long> || std::is_same_v<T, double>;
  static_assert(listed || short_class<T>, "__shfl_down_sync does not take this type");
  if (mask != 0xFFFFFFFFu || width != 32) return shuffle_part<Way::down>(mask, v, o, uint32_t(width));
  // 64 bits go in two shuffles, as on a device.
  uint32_t words[2] = {}, in[2];
  memcpy(words, &v, sizeof v);
  for (uint32_t k = 0; 4u * k < sizeof(T); ++k) {
    in[0] = words[k];
    in[1] = o;
    memcpy(&words[k], warp_op(shuffle_down_warp, in, 2).out, 4);
  }
  T r;
  memcpy(static_cast<void*>(&r), words, sizeof r);
  return r;
}

/* cp.async and ldmatrix.sync.aligned.m8n8.x4.shared.b16: lanes 8r … 8r + 7 give the addresses of the eight
 * 16-byte rows of matrix r; quad g gets of each matrix word t of row g. */
inline void ldmatrix_x4(uint32_t r[4], const void* p) {
  /* Check before yielding, while the current fiber is the lane supplying this row. */
  check_block(p, 16, 16, "ldmatrix: a row is outside shared memory or not aligned");
  const uint64_t a = (uint64_t)(uintptr_t)p;
  uint32_t in[2];
  memcpy(in, &a, 8);
  memcpy(r, warp_op(ldmatrix_warp, in, 2).out, 16);
}
/* The same with .x2: two matrices, whose rows lanes 0 to 15 give. The address of another lane is not looked at. */
inline void ldmatrix_x2(uint32_t r[2], const void* p) {
  running_lane();
  if (lane_number() < 16u) check_block(p, 16, 16, "ldmatrix: a row is outside shared memory or not aligned");
  const uint64_t a = (uint64_t)(uintptr_t)p;
  uint32_t in[2];
  memcpy(in, &a, 8);
  memcpy(r, warp_op(ldmatrix_x2_warp, in, 2).out, 8);
}

/* mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32, by the fragment maps of WEIGHT_FORMAT.md §6.2. The sum is that of
 * a GB10 (tensor_sum.h): it is neither the exact one nor rounded to nearest. E and M are the bits of the factors' exponent
 * and mantissa; the BF16 form is in mma_gb10.h. */
template <int E, int M>
void mma_k16_warp(Lane* const l[32]) {
  tensor::Factor a[16][16], b[8][16];
  bool finite = true;
  const auto take = [&](uint32_t word, uint32_t e) {
    const tensor::Factor f = tensor::factor<E, M>(word >> (16 * (e % 2)) & 0xFFFFu);
    finite &= f.kind == tensor::Factor::finite;
    return f;
  };
  for (uint32_t t = 0; t < 32; t++) {
    const uint32_t *in = l[t]->in, q = 2 * (t % 4);
    for (uint32_t e = 0; e < 8; e++) a[t / 4 + 8 * (e / 2 % 2)][q + e % 2 + 8 * (e / 4)] = take(in[4 + e / 2], e);
    for (uint32_t e = 0; e < 4; e++) b[t / 4][8 * (e / 2) + q + e % 2] = take(in[8 + e / 2], e);
  }
  for (uint32_t t = 0; t < 32; t++) {
    for (uint32_t e = 0; e < 4; e++) {
      const tensor::Factor *x = a[t / 4 + 8 * (e / 2)], *y = b[2 * (t % 4) + e % 2];
      const uint32_t c = l[t]->in[e];
      const bool numbers = finite && (c & 0x7F800000u) != 0x7F800000u;
      l[t]->out[e] = bits<uint32_t>(numbers ? tensor::add<M, 16>(bits<float>(c), x, y, 0) : tensor::add_any<M, 16>(bits<float>(c), x, y, 0));
    }
  }
}
/* The two that the emulator has are in the library, for the reason at the exchanges above. Any other E and M are the caller's own. */
extern template void mma_k16_warp<5, 10>(Lane* const l[32]);
extern template void mma_k16_warp<8, 7>(Lane* const l[32]);
template <int E, int M>
void mma_k16(float c[4], const uint32_t a[4], const uint32_t b[2]) {
  running_lane();
  uint32_t in[10];
  memcpy(in, c, 16);
  memcpy(in + 4, a, 16);
  memcpy(in + 8, b, 8);
  memcpy(c, warp_op(mma_k16_warp<E, M>, in, 10).out, 16);
}
inline void mma_fp16(float c[4], const uint32_t a[4], const uint32_t b[2]) { mma_k16<5, 10>(c, a, b); }

}  // namespace emu

/* Opt-in, as a kernel's host file may bring its own: define CUDA_EMU_SHFL_SYNC before the first include. */
#ifdef CUDA_EMU_SHFL_SYNC
template <class T>
static inline T __shfl_sync(uint32_t mask, T v, uint32_t from, uint32_t width = 32) {
  return emu::shuffle_index(mask, v, from, width);
}
#endif

/* Opt-in in the same way, by a switch of its own. */
#ifdef CUDA_EMU_SHFL_DOWN_SYNC
template <class T>
static inline T __shfl_down_sync(uint32_t mask, T v, uint32_t delta, int width = 32) {
  return emu::shuffle_down(mask, v, delta, width);
}
#endif

#endif
