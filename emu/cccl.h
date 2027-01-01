// SPDX-License-Identifier: Apache-2.0
// CUB, Thrust and libcu++ of a CUDA toolkit as device code: their own headers, with the kernels they launch on the emulator.
//   g++ -include nvcc.h -include cccl.h -Iemu -Iemu/include -isystem $CUDA/include/cccl ... then tools/inline_ptx.py, as for other inline PTX
// Opt-in, outside API 1. docs/CCCL.md says what runs. One pass of the compiler makes host and device code, as with nvc++: `if target` asks where the caller runs.
#ifndef CUDA_EMULATOR_CCCL_H
#define CUDA_EMULATOR_CCCL_H

#ifndef CUDA_EMU_NVCC
#error "cccl.h comes behind nvcc.h"
#endif
#ifdef CUDA_EMU_NV_TARGET_H
#error "cccl.h comes before every header of CCCL"
#endif
#define CUDA_EMU_CCCL
#if !defined(CUDA_EMU_ENABLE_TEXTURES) || !defined(CUDA_EMU_ENABLE_HALF_CLASSES)
#error "the headers of CUB and Thrust name CUDA's textures and its class __half: build all files with -DCUDA_EMU_ENABLE_TEXTURES -DCUDA_EMU_ENABLE_HALF_CLASSES"
#endif

// Types without a class of CUDA's shape here. The half types have another name for their word, which CCCL asks for.
#define CCCL_DISABLE_FP16_SUPPORT
#define CCCL_DISABLE_BF16_SUPPORT
#define CCCL_DISABLE_NVFP8_SUPPORT
#define CCCL_DISABLE_NVFP6_SUPPORT
#define CCCL_DISABLE_NVFP4_SUPPORT
#define CCCL_DISABLE_FLOAT128_SUPPORT
#ifndef CCCL_ENABLE_EXPERIMENTAL_HOST_ATOMICS_128B  // host and device are one here, so the host's part of a cuda::atomic of 16 bytes is compiled too. It needs -latomic
#define CCCL_ENABLE_EXPERIMENTAL_HOST_ATOMICS_128B
#endif

#define __CUDA_ARCH_LIST__ 1210
#define NV_TARGET_SM_INTEGER_LIST 121
#define NV_TARGET_MINIMUM_SM_INTEGER 121
#define NV_TARGET_MINIMUM_SM_SELECTOR nv::target::sm_121
#define __builtin_current_device_sm() 121

#include "approx_unit.h"
#include "cuda_runtime.h"
#include "half.h"
#include "cuda_bf16.h"
#include "device_names.h"  // what CUB, Thrust and libcu++ ask about the device and a kernel. Kernels with many registers have fewer blocks at once
#include "runtime_state.h"
// A __constant__ variable is constant memory only through the marks of tools/constant_memory.py: without them is_address_from and __isConstant would
// answer as for global memory, which no GB10 does. So in a CCCL build without -DCUDA_EMU_MARK_CONSTANTS it does not compile (docs/CCCL.md has the steps).
#ifndef CUDA_EMU_MARK_CONSTANTS
#undef __constant__
#define __constant__ _Pragma("GCC error \"__constant__ in a CCCL build: preprocess with -DCUDA_EMU_MARK_CONSTANTS and run tools/constant_memory.py, as docs/CCCL.md does\"")
#endif

namespace emu::cccl {
inline uint32_t members(uint32_t mask = UINT32_MAX) { return mask; }
inline bool in_kernel() { return B.cur && B.cur->state == RUN; }
}  // namespace emu::cccl

/* More of cudaMemPoolAttr, which libcu++ hands to the driver. */
constexpr cudaMemPoolAttr cudaMemPoolAttrExportHandleTypes = cudaMemPoolAttr(0xA), cudaMemPoolAttrLocationId = cudaMemPoolAttr(0xB), cudaMemPoolAttrLocationType = cudaMemPoolAttr(0xC),
                          cudaMemPoolAttrMaxPoolSize = cudaMemPoolAttr(0xD), cudaMemPoolAttrHwDecompressEnabled = cudaMemPoolAttr(0xE);
#ifndef CUDA_EMU_ENABLE_CLOCK
inline void __nanosleep(unsigned nanoseconds) { emu::sleep_lane(nanoseconds); }
#endif
/* libcu++ calls these as `::__syncwarp()`, so each begins with a name. A variable for each place of the source is still what the threads meet at. */
#undef __syncthreads
#undef __syncwarp
#undef __activemask
#define CUDA_EMU_CCCL_HERE [] { static char here; return static_cast<const void*>(&here); }()
#define __syncthreads() emu::block_barrier(CUDA_EMU_CCCL_HERE)
#define __syncwarp(...) emu::warp_barrier(CUDA_EMU_CCCL_HERE, emu::cccl::members(__VA_ARGS__))
#define __activemask() emu::active_mask(CUDA_EMU_CCCL_HERE)
#ifndef CUDA_EMU_ENABLE_MEMCPY_ASYNC
inline void* __nv_associate_access_property(const void* p, unsigned long long) { return const_cast<void*>(p); }  // advice for the L2 cache, which is not here
#endif
/* The GB10's bits of this one come with the functions of double. libcu++ only has to find the name. */
[[noreturn]] inline double rsqrt(double) { emu::stop("rsqrt(double) behind cccl.h"); }
/* As nvcc has it: the approximate unit, and for a subnormal number 2^12 times the answer for 2^24 times it. */
inline float rsqrtf(float x) {
  const auto unit = [](float v) { return emu::bits<float>(emu::approx_unit::inverse_root(emu::bits<uint32_t>(v))); };
  return emu::bits<uint32_t>(x) >> 23 & 255 ? unit(x) : unit(x * 0x1p24f) * 0x1p12f;
}
/* What CCCL calls where a device is older than an sm_121. nvcc drops those branches, and nvlink complains if one is left. In one pass they stay, and no kernel gets there. */
#define CUDA_EMU_CCCL_OLDER(name) extern "C" [[gnu::weak]] void name() { emu::stop(#name); }
CUDA_EMU_CCCL_OLDER(__atomic_cas_128b_unsupported_before_SM_90)
CUDA_EMU_CCCL_OLDER(__atomic_exchange_128b_unsupported_before_SM_90)
CUDA_EMU_CCCL_OLDER(__atomic_ldst_128b_unsupported_before_SM_70)
CUDA_EMU_CCCL_OLDER(__atomic_try_wait_unsupported_before_SM_70__)
CUDA_EMU_CCCL_OLDER(__createpolicy_is_not_supported_before_SM_80)
CUDA_EMU_CCCL_OLDER(__cuda__match_all_sync_is_not_supported_before_SM_70__)
CUDA_EMU_CCCL_OLDER(__cuda__match_any_sync_is_not_supported_before_SM_70__)
CUDA_EMU_CCCL_OLDER(__cuda_ptx_barrier_arrive_tx_is_not_supported_before_SM_90__)
CUDA_EMU_CCCL_OLDER(__cuda_ptx_barrier_expect_tx_is_not_supported_before_SM_90__)
CUDA_EMU_CCCL_OLDER(__cuda_ptx_cp_async_bulk_shared_global_is_not_supported_before_SM_90__)
CUDA_EMU_CCCL_OLDER(__cuda_ptx_cp_async_shared_global_is_not_supported_before_SM_80__)
CUDA_EMU_CCCL_OLDER(__cuda_ptx_memcpy_async_tx_is_not_supported_before_SM_90__)
CUDA_EMU_CCCL_OLDER(__cuda_ptx_pragma_enable_smem_spilling_is_not_supported_before_SM_75__)
#undef CUDA_EMU_CCCL_OLDER
/* A launch is over before the next one of its thread starts, so there is nothing to wait for. */
inline void cudaGridDependencySynchronize() {
  if (!emu::cccl::in_kernel()) emu::stop("cudaGridDependencySynchronize outside a kernel");
}
inline void cudaTriggerProgrammaticLaunchCompletion() {
  if (!emu::cccl::in_kernel()) emu::stop("cudaTriggerProgrammaticLaunchCompletion outside a kernel");
}

// Last: the marker of the translation. From here on `asm` is PTX.
#include "ptx_traps.h"

#endif
