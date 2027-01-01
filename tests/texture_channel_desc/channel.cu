// channel.cu: what cudaGetChannelDesc gives for CUDA arrays of every plain format (signed, unsigned and float, 8, 16 and 32 bits, 1, 2 and 4
// channels), of each kind of array (1D, 2D, 3D, layered, cubemap, surface, gather), for the levels of mipmapped arrays, and its errors: a null
// desc, a null array and both null (an array freed already, which a GB10 answers with 709, is not asked here). A line has its number, its name and what the call answers; the output is filled
// with 0x5a first. This makes gb10.txt.
#include <cuda_runtime.h>
#include <stdio.h>
#include <string.h>

#ifndef GET_CHANNEL_DESC // replay.cpp changes it for a fault
#define GET_CHANNEL_DESC cudaGetChannelDesc
#endif

static int line = 0;
static void ask(const char* what, cudaArray_const_t a) {
  cudaChannelFormatDesc d;
  memset(&d, 0x5a, sizeof d);
  const int e = (int)GET_CHANNEL_DESC(&d, a);
  printf("%d %s %d %d,%d,%d,%d,%d last %d\n", line++, what, e, d.x, d.y, d.z, d.w, (int)d.f, (int)cudaGetLastError());
}
int main() {
  cudaFree(0);
  const cudaChannelFormatKind kinds[] = {cudaChannelFormatKindSigned, cudaChannelFormatKindUnsigned, cudaChannelFormatKindFloat};
  for (cudaChannelFormatKind k : kinds)
    for (int bits : {8, 16, 32})
      for (int n : {1, 2, 4}) {
        const cudaChannelFormatDesc c = cudaCreateChannelDesc(bits, n > 1 ? bits : 0, n > 2 ? bits : 0, n > 2 ? bits : 0, k);
        cudaArray_t a = nullptr;
        char what[64];
        snprintf(what, sizeof what, "kind%d_%dx%d", (int)k, bits, n);
        const int e = (int)cudaMallocArray(&a, &c, 16, 4);
        if (e) {
          printf("%d %s malloc %d last %d\n", line++, what, e, (int)cudaGetLastError());
          continue;
        }
        ask(what, a);
        cudaFreeArray(a);
      }
  const cudaChannelFormatDesc f4 = cudaCreateChannelDesc<float4>(), h2 = cudaCreateChannelDesc(16, 16, 0, 0, cudaChannelFormatKindFloat);
  struct Shape {
    const char* name;
    cudaExtent e;
    unsigned flags;
  } shapes[] = {{"1d", {64, 0, 0}, 0},
                {"2d", {64, 32, 0}, 0},
                {"3d", {16, 8, 4}, 0},
                {"layered1d", {64, 0, 3}, cudaArrayLayered},
                {"layered2d", {16, 16, 3}, cudaArrayLayered},
                {"cubemap", {16, 16, 6}, cudaArrayCubemap},
                {"cubemap_layered", {16, 16, 12}, cudaArrayCubemap | cudaArrayLayered},
                {"surface", {16, 16, 0}, cudaArraySurfaceLoadStore},
                {"gather", {16, 16, 0}, cudaArrayTextureGather}};
  for (const Shape& s : shapes)
    for (int h = 0; h < 2; h++) {
      cudaArray_t a = nullptr;
      char what[64];
      snprintf(what, sizeof what, "%s_%s", s.name, h ? "half2" : "float4");
      const int e = (int)cudaMalloc3DArray(&a, h ? &h2 : &f4, s.e, s.flags);
      if (e) {
        printf("%d %s malloc %d last %d\n", line++, what, e, (int)cudaGetLastError());
        continue;
      }
      ask(what, a);
      cudaFreeArray(a);
    }
  // levels of mipmapped arrays
  for (int h = 0; h < 2; h++) {
    cudaMipmappedArray_t m = nullptr;
    cudaMallocMipmappedArray(&m, h ? &h2 : &f4, make_cudaExtent(32, 32, 0), 3, 0);
    for (unsigned l = 0; l < 3; l++) {
      cudaArray_t a = nullptr;
      cudaGetMipmappedArrayLevel(&a, m, l);
      char what[64];
      snprintf(what, sizeof what, "mipmap_%s_level%u", h ? "half2" : "float4", l);
      ask(what, a);
    }
    cudaFreeMipmappedArray(m);
  }
  // errors
  cudaArray_t a = nullptr;
  cudaMallocArray(&a, &f4, 8, 8);
  {  // the call, then the last error: as two arguments of printf their order would be the compiler's
    const int e = (int)GET_CHANNEL_DESC(nullptr, a), last = (int)cudaGetLastError();
    printf("%d null_desc %d last %d\n", line++, e, last);
  }
  ask("null_array", nullptr);
  {  // the call, then the last error: as two arguments of printf their order would be the compiler's
    const int e = (int)GET_CHANNEL_DESC(nullptr, nullptr), last = (int)cudaGetLastError();
    printf("%d both_null %d last %d\n", line++, e, last);
  }
  cudaFreeArray(a);
  printf("%d end\n", line++);
  return 0;
}
