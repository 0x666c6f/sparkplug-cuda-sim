// channels.cu on the emulator, with the public headers of an installed one.
//   replay 1: one channel for two, and two for one.
//   replay odd: an odd maxAnisotropy under 16 is rounded up, not down.   replay cap: a maxAnisotropy from 16 on is 15
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_runtime.h>

#include "cuda_emu.h"
#include "cuda_builtins.h"

#include <string>

static struct Region {
  alignas(64) char bytes[65536 + 4096];
  Region() { emu::shared_region(bytes, sizeof bytes); }
} region;

template <class... A>
struct Launch {
  void (*kernel)(A...);
  int n;
  void operator()(A... a) const {
    emu::run_grid(dim3(uint32_t(n + 255) / 256), dim3(256), 0, [&] { kernel(a...); });
  }
};
template <class... A>
Launch<A...> launch(void (*kernel)(A...), int n) { return {kernel, n}; }
#define LAUNCH(call, n) launch(call, n)

static bool other_count = false;
#define MADE(channels) (!other_count || channels > 2 ? channels : 3 - channels)
static std::string limit_fault;
static cudaError_t create(cudaTextureObject_t* object, const cudaResourceDesc* resource, const cudaTextureDesc* given, const cudaResourceViewDesc* view) {
  cudaTextureDesc d = *given;
  if (limit_fault == "odd" && d.maxAnisotropy < 16 && d.maxAnisotropy % 2) d.maxAnisotropy += 1;
  if (limit_fault == "cap" && d.maxAnisotropy >= 16) d.maxAnisotropy = 15;
  return cudaCreateTextureObject(object, resource, &d, view);
}
#define cudaCreateTextureObject create
#include "channels.cu"

int main(int argc, char** argv) {
  other_count = argc > 1 && atoi(argv[1]) == 1;
  limit_fault = argc > 1 ? argv[1] : "";
  return channels_read(argc > 2 ? atoi(argv[2]) : -1);
}
