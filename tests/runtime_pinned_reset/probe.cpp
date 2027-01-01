// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstdio>
#include <initializer_list>

int main(int argc, char**) {
  if (cuInit(0) != CUDA_SUCCESS || cudaSetDevice(0) != cudaSuccess) return 1;
  CUcontext primary = nullptr;
  if (cuDevicePrimaryCtxRetain(&primary, 0) != CUDA_SUCCESS) return 1;
  void* pinned = nullptr;
  void* portable = nullptr;
  void* driver = nullptr;
  if (cudaHostAlloc(&pinned, 4096, cudaHostAllocMapped) != cudaSuccess ||
      cudaHostAlloc(&portable, 4096, cudaHostAllocPortable) != cudaSuccess ||
      cuMemHostAlloc(&driver, 4096, 0) != CUDA_SUCCESS) return 1;
  for (const unsigned int flags : {0u, 1u, ~0u}) {
    for (void* input : {pinned, static_cast<void*>(nullptr)}) {
      void* output = &primary;
      const auto status = cudaHostGetDevicePointer(&output, input, flags);
      std::printf("map %u %d: %d %d %d\n", flags, input != nullptr, int(status),
                  output == nullptr, output == &primary);
    }
  }

  const std::uintptr_t addresses[] = {
      reinterpret_cast<std::uintptr_t>(pinned), reinterpret_cast<std::uintptr_t>(portable),
      reinterpret_cast<std::uintptr_t>(driver)};
  if (argc == 1) {
    const auto status = cudaDeviceReset();
    std::printf("runtime reset: %d\n", int(status));
  } else {
    const auto status = cuDevicePrimaryCtxReset(0);
    std::printf("driver reset: %d\n", int(status));
  }
  for (const auto address : addresses) {
    cudaPointerAttributes attrs{};
    const auto status = cudaPointerGetAttributes(&attrs, reinterpret_cast<void*>(address));
    std::printf("attributes: %d %d %d\n", int(status), int(attrs.type), attrs.device);
  }
  return 0;
}
