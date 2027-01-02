// tld4_cases.cuh: tld4.{r,g,b,a} of a GB10 as inline PTX over layers of planes (.a2d), cubemaps (.cube) and layers of cubemaps (.acube), of six
// formats, in each read mode, filter and address mode that the shape takes, with and without seamlessCubemap. A line has its number, the case and the
// digest of 2,048 reads for each component; then the words of reads 0, 300 and 1,000 of the red one. Texels are bytes (i * 37 + 11) mod 256 of each
// layer and face in turn. Places of .a2d go from -2 texels past the edges on a grid of 0.3125 x 0.625 texels, at layers -2 to 5 of 4; directions of
// cubemaps sweep each face from -1 to 1 by 1/8 in both directions, at layers -1 to 2 of 2. The file that includes it defines SHAPE as 0, 1 or 2.
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __CUDACC__
#define LAUNCH(call, n) call<<<(n) / 128, 128>>>
#define TLD4_A2D(C) "tld4." #C ".a2d.v4.u32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %8}];"
#define TLD4_CUBE(C) "tld4." #C ".cube.v4.u32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %8}];"
#define TLD4_ACUBE(C) "tld4." #C ".acube.v4.u32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %8}];"
#define ONE_LAYERS(TEXT) asm volatile(TEXT : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(t), "r"(layer), "f"(p.x), "f"(p.y), "f"(p.z))
#define ONE_CUBE(TEXT) asm volatile(TEXT : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(t), "f"(p.x), "f"(p.y), "f"(p.z), "f"(0.0f))
__device__ uint4 tld4(cudaTextureObject_t t, int component, float4 p) {
  uint4 v;
  const int layer = (int)p.w;
#if SHAPE == 0 // the layer, x, y and a fourth that is not used
  switch (component) {
    case 0: asm volatile(TLD4_A2D(r) : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(t), "r"(layer), "f"(p.x), "f"(p.y), "f"(0.0f)); break;
    case 1: asm volatile(TLD4_A2D(g) : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(t), "r"(layer), "f"(p.x), "f"(p.y), "f"(0.0f)); break;
    case 2: asm volatile(TLD4_A2D(b) : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(t), "r"(layer), "f"(p.x), "f"(p.y), "f"(0.0f)); break;
    default: asm volatile(TLD4_A2D(a) : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(t), "r"(layer), "f"(p.x), "f"(p.y), "f"(0.0f));
  }
#elif SHAPE == 1
  switch (component) {
    case 0: ONE_CUBE(TLD4_CUBE(r)); break;
    case 1: ONE_CUBE(TLD4_CUBE(g)); break;
    case 2: ONE_CUBE(TLD4_CUBE(b)); break;
    default: ONE_CUBE(TLD4_CUBE(a));
  }
#else
  switch (component) {
    case 0: ONE_LAYERS(TLD4_ACUBE(r)); break;
    case 1: ONE_LAYERS(TLD4_ACUBE(g)); break;
    case 2: ONE_LAYERS(TLD4_ACUBE(b)); break;
    default: ONE_LAYERS(TLD4_ACUBE(a));
  }
#endif
  return v;
}
#else
uint4 tld4(cudaTextureObject_t t, int component, float4 p); // replay.cpp: the same read of the emulator
#endif
#ifndef PLACE_OF
#define PLACE_OF(i) (i) // replay.cpp may move the places
#endif

constexpr int kReads = 2048;
__global__ void gather_all(cudaTextureObject_t t, int component, const float4* at, uint4* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= kReads) return;
  out[i] = tld4(t, component, at[PLACE_OF(i) % kReads]);
}

static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  printf("%s: error %d\n", what, (int)e);
  exit(3);
}
static unsigned long long digest(const void* bytes, size_t n) {
  unsigned long long h = 0xcbf29ce484222325ull; // FNV-1a
  for (size_t i = 0; i < n; i++) h = (h ^ ((const unsigned char*)bytes)[i]) * 0x100000001b3ull;
  return h;
}

int main() {
  static unsigned char texels[1 << 16];
  for (int i = 0; i < (1 << 16); i++) texels[i] = (unsigned char)(i * 37 + 11);
  float4* at = nullptr;
  uint4* out = nullptr;
  ok(cudaMalloc(&at, kReads * sizeof(float4)), "cudaMalloc");
  ok(cudaMalloc(&out, kReads * sizeof(uint4)), "cudaMalloc");
  struct Format {
    int x, y, z, w;
    cudaChannelFormatKind kind;
  } formats[] = {{8, 8, 8, 8, cudaChannelFormatKindUnsigned}, {32, 0, 0, 0, cudaChannelFormatKindFloat}, {16, 16, 0, 0, cudaChannelFormatKindSigned},
                 {32, 32, 32, 32, cudaChannelFormatKindUnsigned}, {16, 0, 0, 0, cudaChannelFormatKindFloat}, {8, 8, 0, 0, cudaChannelFormatKindSigned}};
  int line = 0;
  for (const Format& f : formats)
    for (int mode = 0; mode < 6; mode++) {
      // mode: bit 0 normalized floats where the format has them and border (of planes) or seamless (of cubemaps), bit 1 linear filtering, 4 and 5 wrap and mirror (of planes)
      const cudaChannelFormatDesc c = cudaCreateChannelDesc(f.x, f.y, f.z, f.w, f.kind);
      const int width = SHAPE ? 4 : 5, height = SHAPE ? 4 : 3, depth = SHAPE == 0 ? 4 : SHAPE == 1 ? 6 : 12;
      cudaArray_t a;
      ok(cudaMalloc3DArray(&a, &c, make_cudaExtent(width, height, depth), SHAPE == 0 ? cudaArrayLayered : SHAPE == 1 ? cudaArrayCubemap : cudaArrayCubemap | cudaArrayLayered), "cudaMalloc3DArray");
      const size_t texel = (f.x + f.y + f.z + f.w) / 8;
      cudaMemcpy3DParms p;
      memset(&p, 0, sizeof p);
      p.srcPtr = make_cudaPitchedPtr(texels, width * texel, width * texel, height);
      p.dstArray = a, p.extent = make_cudaExtent(width, height, depth), p.kind = cudaMemcpyHostToDevice;
      ok(cudaMemcpy3D(&p), "cudaMemcpy3D");
      cudaResourceDesc r;
      memset(&r, 0, sizeof r);
      r.resType = cudaResourceTypeArray, r.res.array.array = a;
      cudaTextureDesc t;
      memset(&t, 0, sizeof t);
      const bool number = f.kind == cudaChannelFormatKindFloat;
      t.readMode = (mode & 1) && !number && f.x < 32 ? cudaReadModeNormalizedFloat : cudaReadModeElementType;
      t.filterMode = (mode & 2) && (number || t.readMode) ? cudaFilterModeLinear : cudaFilterModePoint;
      t.normalizedCoords = mode >= 4 || SHAPE > 0;
      const cudaTextureAddressMode m = mode == 4 ? cudaAddressModeWrap : mode == 5 ? cudaAddressModeMirror : mode == 1 ? cudaAddressModeBorder : cudaAddressModeClamp;
      t.addressMode[0] = t.addressMode[1] = t.addressMode[2] = SHAPE ? cudaAddressModeClamp : m;
      t.borderColor[0] = 0.25f, t.borderColor[1] = -2.0f, t.borderColor[2] = 7.0f, t.borderColor[3] = 1.0f;
      t.seamlessCubemap = SHAPE && (mode & 1);
      cudaTextureObject_t o;
      ok(cudaCreateTextureObject(&o, &r, &t, nullptr), "cudaCreateTextureObject");
      static float4 places[kReads];
      for (int i = 0; i < kReads; i++) {
        if (SHAPE == 0) {
          float x = (i % 32) * 0.3125f - 2.0f, y = (i / 32 % 8) * 0.625f - 2.0f;
          if (t.normalizedCoords) x /= width, y /= height;
          places[i] = make_float4(x, y, 0, (float)(i / 256 - 2));
        } else {
          const int face = i % 6, axis = face / 2;
          const float u = (i / 6 % 17) * 0.125f - 1.0f, v = (i / 102 % 17) * 0.125f - 1.0f;
          float d[3];
          d[axis] = face % 2 ? -1.0f : 1.0f, d[(axis + 1) % 3] = u, d[(axis + 2) % 3] = v;
          places[i] = make_float4(d[0], d[1], d[2], (float)(SHAPE == 2 ? (i * 7) % 4 - 1 : 0));
        }
      }
      ok(cudaMemcpy(at, places, sizeof places, cudaMemcpyHostToDevice), "cudaMemcpy");
      printf("%d %d,%d,%d,%d,%d mode%d filter%d read%d", line++, f.x, f.y, f.z, f.w, (int)f.kind, mode, (int)t.filterMode, (int)t.readMode);
      static uint4 words[kReads], red[kReads];
      for (int component = 0; component < 4; component++) {
        LAUNCH(gather_all, kReads)(o, component, at, out);
        ok(cudaDeviceSynchronize(), "gather_all");
        ok(cudaMemcpy(words, out, sizeof words, cudaMemcpyDeviceToHost), "cudaMemcpy");
        if (!component) memcpy(red, words, sizeof red);
        printf(" %016llx", digest(words, sizeof words));
      }
      for (int i : {0, 300, 1000}) printf(" %08x %08x %08x %08x", red[i].x, red[i].y, red[i].z, red[i].w);
      printf("\n");
      ok(cudaDestroyTextureObject(o), "cudaDestroyTextureObject");
      ok(cudaFreeArray(a), "cudaFreeArray");
    }
  return 0;
}
