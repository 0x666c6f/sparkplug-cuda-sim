// Texture objects over pitched memory at the edges of the pitch: 0, pitches below 32, not a multiple of 32, below and above the width of a row,
// and at and past 2,097,120 bytes, with widths and heights of 0, 1 and more, one and four channels of bytes, read with tex2D, tex1D and
// tex1Dfetch. See ../texture/memory_cases.cuh for the lines.
#include "../texture/memory_cases.cuh"

static void cases() {
  for (int channels : {1, 4})
    for (size_t pitch : {0, 1, 16, 31, 32, 33, 48, 96, 128})
      for (size_t width : {0, 1, 8, 33})
        for (size_t height : {0, 1, 4}) {
          char name[48];
          snprintf(name, sizeof name, "pitch%zu/%zux%zu/%d", pitch, width, height, channels);
          pitched(name, channels, 0, pitch, width, height);
        }
  for (int read : {FETCH, T1D, T2DLOD, GATHER})
    for (size_t pitch : {0, 32})
      for (size_t width : {0, 8}) {
        char name[48];
        snprintf(name, sizeof name, "pitch%zu/%zux4/1", pitch, width);
        pitched(name, 1, 0, pitch, width, 4, read);
      }
  const size_t limits[][3] = {{1, 1, 2097120}, {1, 1, 2097152}, {1, 1, 2097184}, {131072, 1, 0}, {131073, 1, 0}, {1, 65000, 0}, {1, 65001, 0}, {524280, 1, 0}};
  for (const auto& l : limits) {
    char name[48];
    snprintf(name, sizeof name, "pitch%zu/%zux%zu/1", l[2], l[0], l[1]);
    pitched(name, 1, 0, l[2], l[0], l[1]);
  }
}
