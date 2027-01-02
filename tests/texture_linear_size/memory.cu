// Texture objects over linear memory with sizeInBytes from 0 to past 2^28 texels, also sizes that are not whole texels, with one, two and four channels of bytes: made and read. See ../texture/memory_cases.cuh for the lines.
#include "../texture/memory_cases.cuh"

static void cases() {
  for (int channels : {1, 2, 4}) {
    const size_t t = channels, most = t << 28;
    for (size_t size : {(size_t)0, (size_t)1, (size_t)2, (size_t)3, (size_t)4, (size_t)5, (size_t)7, (size_t)8, (size_t)9, (size_t)15, (size_t)16, (size_t)17, (size_t)31, (size_t)32,
                        (size_t)33, (size_t)64, most - t, most, most + t, most * 2, (size_t)1 << 40}) {
      char name[48];
      snprintf(name, sizeof name, "size%zu/%d", size, channels);
      linear(name, channels, 0, size);
    }
  }
}
