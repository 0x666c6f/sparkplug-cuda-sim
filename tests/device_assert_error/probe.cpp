// SPDX-License-Identifier: Apache-2.0
// A failing device assertion is a launch error, not a host abort. The probe
// checks the errors after device and stream synchronization, with a second
// block and with blocks that wait at a grid barrier, which a failed assert
// must cancel. An emulator check of the ways its scheduler runs blocks; the
// GB10 record is program.cu.
#include <cuda_runtime.h>
#include <launch_ex.h>
#include <last_error.h>
#include <cassert>
#include <cstdio>

#ifdef PASSING
#define ASSERTION(expression) assert(true)
#else
#define ASSERTION(expression) assert(expression)
#endif

namespace {
alignas(16) thread_local unsigned char shared[4096];
void ready() { emu::shared_region(shared, sizeof shared); }

void basic() { ASSERTION(emu::B.idx.x != 0); }
void multi() {
  if (emu::B.idx.x == 1) ASSERTION(emu::B.idx.x != 1);
}
void grid() {
  if (emu::B.idx.x == 1) ASSERTION(emu::B.idx.x != 1);
  emu::grid_sync();
}

void report(const char* name, cudaError_t launch, bool stream = false) {
  // Do not put runtime calls in one printf argument list: their evaluation
  // order is not a source of assertion metadata on x86.
  const cudaError_t peek = cudaPeekAtLastError();
  const cudaError_t sync = stream ? cudaStreamSynchronize(nullptr) : cudaDeviceSynchronize();
  const cudaError_t get = cudaGetLastError();
  const cudaError_t after = cudaPeekAtLastError();
  std::printf("%s launch=%d peek=%d sync=%d get=%d after=%d\n",
              name, int(launch), int(peek), int(sync), int(get), int(after));
  // A failed assert breaks the device until a reset, as on a GB10 (GPU gate 2663): give the next case a fresh one.
  const cudaError_t reset = cudaDeviceReset();
  if (reset != cudaSuccess) std::printf("%s reset=%d\n", name, int(reset));
}
}  // namespace

int main() {
  report("basic", cudaLaunchKernel(&basic, dim3(1), dim3(1), nullptr));
  report("stream", cudaLaunchKernel(&basic, dim3(1), dim3(1), nullptr), true);

  emu::blocks_together(2, ready, 1000);
  emu::run_grid(dim3(2), dim3(1), 0, [] { multi(); });
  emu::blocks_together(1);
  report("multi", cudaSuccess);

  emu::blocks_together(2, ready, 1000);
  emu::run_cooperative_grid(dim3(2), dim3(1), 0, [] { grid(); });
  emu::blocks_together(1);
  report("grid", cudaSuccess);
  return 0;
}
