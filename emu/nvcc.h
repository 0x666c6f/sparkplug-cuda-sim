// SPDX-License-Identifier: Apache-2.0
// What nvcc gives to a .cu file before its first line: cuda_runtime.h with every device function that needs no header. For source that stays as it is:
//   g++ -include nvcc.h ...
// Opt-in, outside API 1. With it, the headers in include/ have all that CUDA's own have here. docs/CUDA_SCOPE.md says what still differs.
#ifndef CUDA_EMULATOR_NVCC_H
#define CUDA_EMULATOR_NVCC_H

#if defined(CUDA_EMULATOR_BUILTINS_H) || defined(CUDA_EMU_CUDA_RUNTIME_H)
#error "nvcc.h must come before every other header of the emulator"
#endif

// It has __attribute__((__noinline__)), which does not compile behind the macro __noinline__. So has <memory>, which comes with cuda_emu.h.
#include <string>

// As nvcc 13.5 sets them for a file of its own. __CUDA_ARCH__ is in cuda_builtins.h.
#ifndef __CUDACC__
#define __CUDACC__
#define __NVCC__
#define __CUDACC_VER_MAJOR__ 13
#define __CUDACC_VER_MINOR__ 5
#endif

#define CUDA_EMU_NVCC  // for the headers in include/

#define CUDA_EMU_ATOMICS
#define CUDA_EMU_ENABLE_ACTIVEMASK
#define CUDA_EMU_ENABLE_ADDRESS_SPACES
#define CUDA_EMU_ENABLE_ALL_SYNC
#define CUDA_EMU_ENABLE_ANY_SYNC
#define CUDA_EMU_ENABLE_BALLOT_INT
#define CUDA_EMU_ENABLE_CACHE_HINTS
#define CUDA_EMU_ENABLE_CLUSTER
#define CUDA_EMU_ENABLE_CLZ
#define CUDA_EMU_ENABLE_DDIV_RN
#define CUDA_EMU_ENABLE_DOUBLE_RN
#define CUDA_EMU_ENABLE_DSUB_RN
#define CUDA_EMU_ENABLE_MATCH_SYNC
#define CUDA_EMU_ENABLE_NAMED_BARRIERS
#define CUDA_EMU_ENABLE_REDUCE_SYNC
#define CUDA_EMU_ENABLE_SYNCTHREADS_AND
#define CUDA_EMU_ENABLE_SYNCTHREADS_COUNT
#define CUDA_EMU_ENABLE_SYNCTHREADS_NAMES
#define CUDA_EMU_ENABLE_SYNCTHREADS_OR
#define CUDA_EMU_ENABLE_UNI_SYNC
#define CUDA_EMU_ENABLE_VECTORS
#define CUDA_EMU_FLOAT_BITS
#define CUDA_EMU_INT_AS_FLOAT
#define CUDA_EMU_LONGLONG_AS_DOUBLE
#define CUDA_EMU_NOINLINE
#define CUDA_EMU_SATURATEF
#define CUDA_EMU_THREADFENCE
#define CUDA_EMU_TRAP

// cuda_runtime.h comes with the first of these, and rounding.h with the second.
#include "cuda_builtins.h"
#include "fast_math.h"
#include "fp32_pairs.h"
#include "fsub_rn.h"
#include "integer.h"
#include "sqrt_bf16_rn.h"

// Names of objects as in CUDA, and not macros, so that `config.gridDim = 4` compiles. Each host thread has blocks of its own, so each has its own references.
#undef gridDim
#undef blockDim
#undef blockIdx
[[maybe_unused]] static thread_local const auto& gridDim = emu::B.grid;
[[maybe_unused]] static thread_local const auto& blockDim = emu::B.dims;
[[maybe_unused]] static thread_local const auto& blockIdx = emu::B.idx;

// The shuffles as functions with CUDA's own types and its default width, and not as the macros of cuda_builtins.h: a value of 8 or 16 bits becomes an int.
// A value of 64 bits goes in two shuffles, as on a device. Those for FP16 and BF16 come with cuda_fp16.h and cuda_bf16.h, from fp16_family.h.
#undef __shfl_xor_sync
#undef __shfl_up_sync
#define CUDA_EMU_SHUFFLES(T)                                                                                                                               \
  static inline T __shfl_sync(uint32_t mask, T v, int lane, int width = 32) { return emu::shuffle_index(mask, v, uint32_t(lane), uint32_t(width)); }       \
  static inline T __shfl_xor_sync(uint32_t mask, T v, int lanes, int width = 32) { return emu::shuffle<0>(mask, v, uint32_t(lanes), uint32_t(width)); }     \
  static inline T __shfl_up_sync(uint32_t mask, T v, uint32_t delta, int width = 32) { return emu::shuffle<1>(mask, v, delta, uint32_t(width)); }           \
  static inline T __shfl_down_sync(uint32_t mask, T v, uint32_t delta, int width = 32) { return emu::shuffle_down(mask, v, delta, width); }
CUDA_EMU_SHUFFLES(int)
CUDA_EMU_SHUFFLES(unsigned int)
CUDA_EMU_SHUFFLES(long)
CUDA_EMU_SHUFFLES(unsigned long)
CUDA_EMU_SHUFFLES(long long)
CUDA_EMU_SHUFFLES(unsigned long long)
CUDA_EMU_SHUFFLES(float)
CUDA_EMU_SHUFFLES(double)

// Keep the libc declaration visible before redirecting later assert calls.
extern "C" [[noreturn]] void __assert_fail(const char*, const char*, unsigned int, const char*) noexcept;

namespace emu {
extern "C" [[gnu::weak, noreturn]] void device_assert(const char*, const char*, unsigned int, const char*) noexcept;

extern "C" [[noreturn]] inline void dispatch_assert(const char* assertion, const char* file, unsigned int line,
                                                    const char* function) noexcept {
  // Header-only users may link without the emulator runtime.
  if (device_assert) device_assert(assertion, file, line, function);
  ::__assert_fail(assertion, file, line, function);
}
}

// CCCL can redeclare __assert_fail under NDEBUG, so redirect the name itself.
#undef __assert_fail
#define __assert_fail emu::dispatch_assert

#endif
