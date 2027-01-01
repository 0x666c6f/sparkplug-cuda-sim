// SPDX-License-Identifier: Apache-2.0
#include <device_names.h>
#include <cstdio>
#include <cstring>

static void small(int*) {}

int main(int argc, char** argv) {
  const bool wrong_size = argc == 2 && std::strcmp(argv[1], "--wrong-size") == 0;
  if (argc != 1 && !wrong_size) return 2;
  const int step = wrong_size ? 10 : 100;
  constexpr int limit = 300;
  int block = -5;
  int grid = -5;
  const auto status = cudaOccupancyMaxPotentialBlockSizeVariableSMem(
      &grid, &block, small,
      [step](dim3 size) -> size_t { return size_t(size.x) * size.y * size.z * step; },
      limit);
  std::printf("variable %d %d: %d %d, error %d\n", step, limit, block, grid,
              static_cast<int>(status));
}
