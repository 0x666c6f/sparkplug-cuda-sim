// Texture objects over pitched memory with widths and heights of 0, 1 and more, up to and past 131,072 by 65,000 texels and a pitch of 2,097,120 bytes, with one and four channels of bytes: made and read. See ../texture/memory_cases.cuh for the lines.
#include "../texture/memory_cases.cuh"

static void cases() {
  for (int channels : {1, 4})
    for (size_t pitch : {32, 64})
      for (size_t width : {0, 1, 2, 7, 8, 9, 16, 17, 31, 32, 33, 64, 65})
        for (size_t height : {0, 1, 2, 4, 1000}) {
          char name[48];
          snprintf(name, sizeof name, "pitch%zu/%zux%zu/%d", pitch, width, height, channels);
          pitched(name, channels, 0, pitch, width, height);
        }
  const size_t limits[][3] = {{131072, 1, 131072}, {131073, 1, 131104}, {1, 65000, 32}, {1, 65001, 32}, {1, 1, 2097120}, {1, 1, 2097152}, {524280, 1, 2097120}};
  for (const auto& l : limits) {
    char name[48];
    snprintf(name, sizeof name, "pitch%zu/%zux%zu/1", l[2], l[0], l[1]);
    pitched(name, 1, 0, l[2], l[0], l[1]);
  }
}
