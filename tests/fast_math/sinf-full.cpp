// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "device_math.h"

int main(int argc, char** argv) {
  if (argc != 2 || !argv[1][0]) return 2;
  char* end = nullptr;
  const unsigned long chunk = std::strtoul(argv[1], &end, 10);
  if (*end || chunk >= 256) return 2;

  constexpr uint32_t words = 1u << 24;
  const uint32_t first = uint32_t(chunk) << 24;
  std::vector<uint32_t> out(words);
  for (uint32_t i = 0; i < words; ++i) {
    out[i] = emu::bits<uint32_t>(sinf(emu::bits<float>(first + i)));
  }
  return std::fwrite(out.data(), sizeof(uint32_t), out.size(), stdout) == out.size() ? 0 : 1;
}
