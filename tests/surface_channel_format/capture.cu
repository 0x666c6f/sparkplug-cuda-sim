// SPDX-License-Identifier: Apache-2.0
// GB10 capture behind emu::Surface's channel format: for each format, whether a CUDA array for surface loads and
// stores is made, what cudaGetChannelDesc says that array has, and whether a surface object is made over it.
// nvcc -std=c++17 -arch=sm_121a capture.cu, one run, one line per format.
#include <cuda_runtime.h>

#include <cstdio>

#include "formats.inc"

int main() {
  int index = 0;
  for (const Bits& b : kBits) {
    for (cudaChannelFormatKind kind : kKinds) {
      cudaChannelFormatDesc want{b.x, b.y, b.z, b.w, kind};
      cudaArray_t array = nullptr;
      const cudaError_t made = cudaMallocArray(&array, &want, 4, 0, cudaArraySurfaceLoadStore);
      cudaGetLastError();
      cudaChannelFormatDesc got{-1, -1, -1, -1, cudaChannelFormatKindNone};
      cudaError_t asked = cudaErrorUnknown, bound = cudaErrorUnknown;
      if (made == cudaSuccess) {
        asked = cudaGetChannelDesc(&got, array);
        cudaResourceDesc resource{};
        resource.resType = cudaResourceTypeArray;
        resource.res.array.array = array;
        cudaSurfaceObject_t surface = 0;
        bound = cudaCreateSurfaceObject(&surface, &resource);
        if (bound == cudaSuccess) cudaDestroySurfaceObject(surface);
        cudaFreeArray(array);
      }
      cudaGetLastError();
      std::printf("case=%d bits=%d,%d,%d,%d kind=%d malloc=%d desc=%d got=%d,%d,%d,%d,%d surface=%d\n", index++, b.x, b.y, b.z, b.w,
                  int(kind), int(made), int(asked), got.x, got.y, got.z, got.w, int(got.f), int(bound));
    }
  }
  return 0;
}
