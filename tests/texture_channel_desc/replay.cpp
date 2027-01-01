// channel.cu on the emulator. Its lines, or those of a fault:
//   replay null: a null array is cudaErrorInvalidValue, as a null desc is
// and what stops, where a GB10 reads whatever is behind the handle (handles.txt):
//   replay freed (an array freed with cudaFreeArray), replay level-freed (a level of a mipmapped array that is freed),
//   replay device (memory of cudaMalloc), replay mipmapped (a mipmapped array)
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_runtime.h>
#include <last_error.h> // cudaGetLastError, which the installed C API does not export yet

#include <string>

static std::string wrong;
static cudaError_t get(cudaChannelFormatDesc* desc, cudaArray_const_t array) {
  if (wrong == "null" && !array) return cudaGetChannelDesc(nullptr, array); // cudaErrorInvalidValue, and its last error
  return cudaGetChannelDesc(desc, array);
}
#define GET_CHANNEL_DESC get
#define main fixture_main
#include "channel.cu"
#undef main

static int stops() {
  const cudaChannelFormatDesc f4 = cudaCreateChannelDesc<float4>();
  cudaChannelFormatDesc d;
  cudaArray_t a = nullptr;
  cudaMipmappedArray_t m = nullptr;
  if (wrong == "freed") {
    cudaMallocArray(&a, &f4, 8, 8);
    cudaFreeArray(a);
  } else if (wrong == "level-freed" || wrong == "mipmapped") {
    cudaMallocMipmappedArray(&m, &f4, make_cudaExtent(16, 16, 0), 3, 0);
    cudaGetMipmappedArrayLevel(&a, m, 1);
    if (wrong == "mipmapped") a = reinterpret_cast<cudaArray_t>(m);
    else cudaFreeMipmappedArray(m);
  } else {
    void* p = nullptr;
    cudaMalloc(&p, 4096);
    a = static_cast<cudaArray_t>(p);
  }
  cudaGetChannelDesc(&d, a);
  return 0; // not reached
}

int main(int argc, char** argv) {
  wrong = argc > 1 ? argv[1] : "";
  return wrong == "freed" || wrong == "level-freed" || wrong == "device" || wrong == "mipmapped" ? stops() : fixture_main();
}
