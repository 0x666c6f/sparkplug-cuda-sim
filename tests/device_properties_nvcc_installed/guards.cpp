// SPDX-License-Identifier: Apache-2.0
#include <cstddef>
#include <cstring>

struct GuardedProperties {
  unsigned char before[16];
  cudaDeviceProp property;
  unsigned char after[16];
};

static_assert(offsetof(GuardedProperties, property) == sizeof(GuardedProperties::before));
static_assert(offsetof(GuardedProperties, after) == sizeof(GuardedProperties::before) + sizeof(cudaDeviceProp));

int check_guards(const GuardedProperties& guarded, unsigned char fill) {
  for (const auto byte : guarded.before)
    if (byte != fill) return 4;
  for (const auto byte : guarded.after)
    if (byte != fill) return 5;
  return 0;
}

int main(int argc, char** argv) {
  const bool write_before = argc == 2 && std::strcmp(argv[1], "--write-before") == 0;
  const bool write_after = argc == 2 && std::strcmp(argv[1], "--write-after") == 0;
  if (argc != 1 && !write_before && !write_after) return 2;

  const unsigned char fills[] = {0x55, 0xAA};
  const int devices[] = {0, -1, 1, 2147483647};
  for (const auto fill : fills) {
    for (const int device : devices) {
      GuardedProperties guarded;
      std::memset(&guarded, fill, sizeof guarded);
      const auto expected = device == 0 ? cudaSuccess : cudaErrorInvalidDevice;
      if (cudaGetDeviceProperties(&guarded.property, device) != expected) return 3;
      if (device == -1 && write_before) guarded.before[15] ^= 1;
      if (device == -1 && write_after) guarded.after[0] ^= 1;
      if (const int status = check_guards(guarded, fill)) return status;
    }
  }
}
