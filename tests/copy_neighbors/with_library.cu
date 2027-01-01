// SPDX-License-Identifier: Apache-2.0
// Runs the kernel of library.cu. The argument: whether one copy goes over the end of its array.
#include <stdint.h>
#include <stdio.h>
extern "C" void library_kernel(const uint4* from, uint32_t* out, int over);
alignas(128) static thread_local unsigned char room[4096];
int main(int argc, char**) {
  static uint4 from[64];
  static uint32_t out[64];
  for (int i = 0; i < 64; ++i) from[i] = make_uint4(i, 1000 + i, 0, 0);
  emu::shared_region(room, sizeof room);
  emu::run_grid(1, 64, 0, [&] { library_kernel(from, out, argc > 1); });
  for (int i = 0; i < 64; ++i)
    if (out[i] != 1000u + (i ^ 33)) return 1;
  return puts("right") < 0;
}
