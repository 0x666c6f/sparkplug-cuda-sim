// emu::Surface with a channel format, for one format of formats.inc per run (a format a GB10 refuses stops the run).
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "api.h"
#include "cuda_builtins.h"
#include "surface.h"
#include "texture_types.h"

#include "../formats.inc"

int main(int argc, char** argv) {
  emu::require_build();
  alignas(128) static thread_local unsigned char guard[4096];
  emu::shared_region(guard, sizeof guard);
  alignas(16) static unsigned char storage[4 * 16];
  if (argc == 2 && !strcmp(argv[1], "legacy")) {
    emu::Surface plain(cudaSurfaceType1D, storage, sizeof storage, 4, 4);
    emu::surface::format(plain.object());  // stops: made with an element size alone
    return 0;
  }
  if (argc != 2) return 2;
  const int index = atoi(argv[1]);
  const int kinds = int(sizeof kKinds / sizeof kKinds[0]);
  if (index < 0 || index >= int(sizeof kBits / sizeof kBits[0]) * kinds) return 2;
  const Bits& b = kBits[index / kinds];
  const cudaChannelFormatDesc want{b.x, b.y, b.z, b.w, kKinds[index % kinds]};
  emu::Surface binding(want, cudaSurfaceType1D, storage, sizeof storage, 4);
  const cudaChannelFormatDesc got = emu::surface::format(binding.object());
  // The element is as wide as the format: an access of that many bytes at the last element goes through.
  const int bytes = (b.x + b.y + b.z + b.w) / 8;
  unsigned char value[16] = {};
  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x == 0) emu::surface::transfer(binding.object(), cudaSurfaceType1D, 3 * bytes, 0, 0, cudaBoundaryModeTrap, value, bytes, false);
  });
  std::printf("case=%d got=%d,%d,%d,%d,%d bytes=%d\n", index, got.x, got.y, got.z, got.w, int(got.f), bytes);
  return 0;
}
