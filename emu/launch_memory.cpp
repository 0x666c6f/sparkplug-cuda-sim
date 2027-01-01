// SPDX-License-Identifier: Apache-2.0
/* The shared memory of a launch for kernels that name it as `extern __shared__ T s[];`. The flags of tools/shared_memory.py make each such name this memory, and
 * cuda_emu_names_launch_memory the function below, which is how a launch knows. Each host thread has its own, as it runs one block at a time. */
#define CUDA_EMU_NO_KERNEL
#include "cuda_emu.h"
#include "block_occupancy.h"
#include "launch_ex.h"
#include "runtime_state.h"
#include <algorithm>
#include <cuda.h>
#include <new>

#undef cudaLaunchKernel
#include <vector>

extern "C" {
[[gnu::weak]] void* cuda_emu_names_launch_memory(size_t* bytes);
extern thread_local unsigned char cuda_emu_launch_memory[];
alignas(128) thread_local unsigned char cuda_emu_launch_memory[101376 + 4096];  // the most that a block of the device may have, and the guard behind it

void* cuda_emu_launch_memory_here(size_t* bytes) {
  *bytes = sizeof(cuda_emu_launch_memory);
  return cuda_emu_launch_memory;
}
}

namespace {

struct LaunchConfiguration {
  dim3 grid;
  dim3 block;
  size_t shared;
  cudaStream_t stream;
};

thread_local std::vector<LaunchConfiguration> launch_configurations;

}  // namespace

extern "C" unsigned CUDARTAPI __cudaPushCallConfiguration(
    dim3 grid, dim3 block, size_t shared, CUstream_st* stream) {
  try {
    launch_configurations.push_back({grid, block, shared, stream});
  } catch (const std::bad_alloc&) {
    return cudaErrorMemoryAllocation;
  }
  return cudaSuccess;
}

extern "C" cudaError_t CUDARTAPI __cudaPopCallConfiguration(
    dim3* grid, dim3* block, size_t* shared, void* stream) {
  if (launch_configurations.empty()) return cudaErrorMissingConfiguration;
  if (!grid || !block || !shared || !stream) return cudaErrorInvalidValue;

  const auto config = launch_configurations.back();
  launch_configurations.pop_back();
  *grid = config.grid;
  *block = config.block;
  *shared = config.shared;
  *static_cast<cudaStream_t*>(stream) = config.stream;
  return cudaSuccess;
}

namespace emu {

thread_local BasicLaunchBinding* BasicLaunchBinding::current_ = nullptr;

BasicLaunchBinding::BasicLaunchBinding(const void* kernel, Invoke invoke)
    : kernel_(kernel), invoke_(invoke), previous_(current_) {
  current_ = this;
}

BasicLaunchBinding::~BasicLaunchBinding() { current_ = previous_; }

BasicLaunchBinding::Invoke BasicLaunchBinding::find(const void* kernel) {
  for (auto* binding = current_; binding; binding = binding->previous_)
    if (binding->kernel_ == kernel) return binding->invoke_;
  return nullptr;
}

thread_local CooperativeLaunchBinding* CooperativeLaunchBinding::current_ = nullptr;

CooperativeLaunchBinding::CooperativeLaunchBinding(const void* kernel, Invoke invoke)
    : kernel_(kernel), invoke_(invoke), previous_(current_) {
  current_ = this;
}

CooperativeLaunchBinding::~CooperativeLaunchBinding() { current_ = previous_; }

CooperativeLaunchBinding::Invoke CooperativeLaunchBinding::find(const void* kernel) {
  for (auto* binding = current_; binding; binding = binding->previous_)
    if (binding->kernel_ == kernel) return binding->invoke_;
  return nullptr;
}

}  // namespace emu

namespace {

// Default dynamic-memory and dimension limits from the GB10 launch validator.
// Bound each block factor before multiplying so the product fits unsigned int.
bool valid_basic_launch(dim3 grid, dim3 block, size_t shared) {
  return grid.x && grid.y && grid.z &&
         grid.x <= 0x7fffffffu && grid.y <= 65535 && grid.z <= 65535 &&
         block.x && block.y && block.z &&
         block.x <= 1024 && block.y <= 1024 && block.z <= 64 &&
         block.x * block.y * block.z <= 1024 && shared <= 49152;
}

cudaError_t launch_basic(const void* func, dim3 grid, dim3 block, void** args,
                        size_t shared, cudaStream_t stream) {
  using emu::rt::record_error;
  if (emu::launching() || emu::rt::in_host_callback())
    return record_error(cudaErrorNotPermitted);
  if (!valid_basic_launch(grid, block, shared))
    return record_error(cudaErrorInvalidValue);
  if (stream && stream != cudaStreamLegacy && stream != cudaStreamPerThread) {
    const auto status = emu::rt::validate_stream(stream);
    return record_error(status == cudaSuccess ? cudaErrorNotSupported : status);
  }
  if (const cudaError_t broken = emu::rt::device_assert_error()) return record_error(broken);  // after a failed assert (GPU gate 2659)
  const auto invoke = func ? emu::BasicLaunchBinding::find(func) : nullptr;
  if (!invoke) return record_error(cudaErrorInvalidDeviceFunction);
  // The compiler's shared-memory adapter supplies this region when present.
  // Supply the same backing for standalone host consumers without the adapter.
  if (!cuda_emu_names_launch_memory && !emu::B.sm) {
    size_t capacity = 0;
    void* memory = cuda_emu_launch_memory_here(&capacity);
    emu::shared_region(memory, capacity);
  }
  if (!cuda_emu_names_launch_memory && emu::B.sm_cap < shared + 4096)
    return record_error(cudaErrorNotSupported);
  return record_error(invoke(func, grid, block, shared, args));
}

}  // namespace

extern "C" cudaError_t CUDARTAPI cudaLaunchKernel(
    const void* func, dim3 grid, dim3 block, void** args, size_t shared, cudaStream_t stream) {
  return launch_basic(func, grid, block, args, shared, stream);
}

extern "C" cudaError_t CUDARTAPI cudaLaunchKernel_ptsz(
    const void* func, dim3 grid, dim3 block, void** args, size_t shared, cudaStream_t stream) {
  return launch_basic(func, grid, block, args, shared, stream ? stream : cudaStreamPerThread);
}

/* The cluster occupancy queries by CUDA's C names, for a kernel as `const void*`: the answers of emu::cluster_occupancy (launch_ex.h,
 * GPU gate 2367). A null configuration stops, where a GB10 crashes. */
extern "C" cudaError_t CUDARTAPI cudaOccupancyMaxPotentialClusterSize(int* clusterSize, const void* func, const cudaLaunchConfig_t* launchConfig) {
  return emu::cluster_occupancy(func, launchConfig, clusterSize, false);
}

extern "C" cudaError_t CUDARTAPI cudaOccupancyMaxActiveClusters(int* numClusters, const void* func, const cudaLaunchConfig_t* launchConfig) {
  return emu::cluster_occupancy(func, launchConfig, numClusters, true);
}

extern "C" cudaError_t CUDARTAPI cudaFuncGetName(const char** name, const void* func) {
  using emu::rt::record_error;
  if (emu::launching() || emu::rt::in_host_callback())
    return record_error(cudaErrorNotPermitted);
  if (!name) return record_error(cudaErrorInvalidValue);

  const auto kernel = static_cast<cudaKernel_t>(const_cast<void*>(func));
  CUlibrary library = nullptr;
  // Host-entry handles without library metadata have no recorded CUDA name.
  if (cuKernelGetLibrary(&library, kernel) != CUDA_SUCCESS || !library)
    return record_error(cudaErrorInvalidDeviceFunction);
  if (cuKernelGetName(name, kernel) != CUDA_SUCCESS)
    return record_error(cudaErrorInvalidDeviceFunction);
  return cudaSuccess;
}

/* A cooperative launch as a GB10 checks it (GPU gate 2359, tests/cooperative_launch_installed). An empty or too large block or grid gives
 * cudaErrorInvalidValue. A grid larger than the blocks that fit on the 48 processors at once, also none for too much shared memory, gives
 * cudaErrorCooperativeLaunchTooLarge. A kernel profiled by emu::EmptyKernelOccupancyBinding has the count of a few-register kernel; another has a
 * count only up to one block for each processor. The emulator runs at most 256 blocks side by side (emu::blocks_together), so a larger grid that
 * a GB10 would run, and a grid above 48 blocks of a kernel without a profile, fail closed with cudaErrorNotSupported. It sets blocks_together
 * for this launch and the default again after it. */
extern "C" cudaError_t CUDARTAPI cudaLaunchCooperativeKernel(
    const void* func, dim3 grid, dim3 block, void** args, size_t shared, cudaStream_t stream) {
  using emu::rt::record_error;
  if (emu::launching() || emu::rt::in_host_callback()) return record_error(cudaErrorNotPermitted);
  if (!func) return record_error(cudaErrorInvalidDeviceFunction);
  const auto invoke = emu::CooperativeLaunchBinding::find(func);
  if (!invoke) return record_error(emu::BasicLaunchBinding::find(func) ? cudaErrorNotSupported : cudaErrorInvalidResourceHandle);
  if (!grid.x || !grid.y || !grid.z || !block.x || !block.y || !block.z || emu::too_large(block) || grid.x > 0x7fffffffu ||
      grid.y > 65535u || grid.z > 65535u)
    return record_error(cudaErrorInvalidValue);
  if (stream && stream != cudaStreamLegacy && stream != cudaStreamPerThread) {
    const auto status = emu::rt::validate_stream(stream);
    return record_error(status == cudaSuccess ? cudaErrorNotSupported : status);
  }
  constexpr uint64_t processors = 48;
  const uint64_t blocks = uint64_t(grid.x) * grid.y * grid.z;
  const int threads = int(block.x * block.y * block.z), warps = (threads + 31) / 32;
  const size_t need = 1024 + (shared + 127) / 128 * 128;
  int per = shared > 49152 ? 0 : std::min({24, 48 / warps, int(102400 / need)});
  if (!emu::EmptyKernelOccupancyBinding::contains(func) && per > 1) {
    if (blocks > processors) return record_error(cudaErrorNotSupported);  // its count of registers is not known here
    per = 1;
  }
  if (blocks > uint64_t(per) * processors) return record_error(cudaErrorCooperativeLaunchTooLarge);
  if (blocks > 256) return record_error(cudaErrorNotSupported);
  if (!cuda_emu_names_launch_memory && !emu::B.sm) {
    size_t capacity = 0;
    void* memory = cuda_emu_launch_memory_here(&capacity);
    emu::shared_region(memory, capacity);
  }
  emu::blocks_together(uint32_t(blocks), [] {
    size_t capacity = 0;
    void* memory = cuda_emu_launch_memory_here(&capacity);
    emu::shared_region(memory, capacity);
  });
  const auto status = invoke(func, grid, block, shared, args);
  emu::blocks_together(0);
  return record_error(status);
}
