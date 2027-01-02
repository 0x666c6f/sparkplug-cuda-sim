// memory_cases.cuh: texture objects over linear memory, pitched memory and CUDA arrays at the edges of what cudaCreateTextureObject takes, and read with every read function. For each case:
// its number, its name, what cudaCreateTextureObject answers, and when it makes the object the first words of uint4 reads at 40 places, one after the other: texels -3 to 36 for tex1Dfetch,
// coordinates from -3 steps by one step for the others (X_STEP, 0.75 texels unless the folder says), on a row and a layer of the middle (Y_AT, Z_AT, layer 1; a cubemap reads +x across a face).
// Then the digest of the four words of all reads.
// Texels are bytes (i * 37 + 11) mod 256 of a buffer of the device, so a word names the texel it came from. The file that includes it defines cases().
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#ifdef __CUDACC__
#define LAUNCH(call, n) call<<<((n) + 63) / 64, 64>>>
#endif
#ifndef X_STEP
#define X_STEP 0.75f // coordinates in texels; a folder may read normalized ones with linear filtering
#define Y_AT 1.5f
#define Z_AT 0.5f
#endif
#ifndef PLACE_OF
#define PLACE_OF(i) (i) // replay.cpp may move the places
#endif

enum Read { FETCH, T1D, T1DLOD, T1DGRAD, T2D, T2DLOD, T2DGRAD, T3D, T3DLOD, T3DGRAD, T1DL, T1DLLOD, T1DLGRAD, T2DL, T2DLLOD, T2DLGRAD, CUBE, CUBELOD, CUBEGRAD, CUBEL, CUBELLOD, CUBELGRAD,
            GATHER, READS };
static const char* const kReadNames[] = {"tex1Dfetch", "tex1D", "tex1DLod", "tex1DGrad", "tex2D", "tex2DLod", "tex2DGrad", "tex3D", "tex3DLod", "tex3DGrad", "tex1DLayered",
                                         "tex1DLayeredLod", "tex1DLayeredGrad", "tex2DLayered", "tex2DLayeredLod", "tex2DLayeredGrad", "texCubemap", "texCubemapLod",
                                         "texCubemapGrad", "texCubemapLayered", "texCubemapLayeredLod", "texCubemapLayeredGrad", "tex2Dgather"};
constexpr int kPlaces = 40;
constexpr size_t kBuffer = (size_t)1 << 21;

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
__global__ void read_all(cudaTextureObject_t t, uint4* out, int read, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int at = PLACE_OF(i);
  const float x = (at - 3) * X_STEP, y = Y_AT, z = Z_AT, c = (at - 20) * 0.0625f;
  const float2 d1 = make_float2(X_STEP, 0.0f), d2 = make_float2(0.0f, X_STEP);
  const float4 d3 = make_float4(X_STEP, 0.0f, 0.0f, 0.0f), d4 = make_float4(0.0f, X_STEP, 0.0f, 0.0f);
  uint4 v;
  switch (read) {
    case FETCH: v = tex1Dfetch<uint4>(t, at - 3); break;
    case T1D: v = tex1D<uint4>(t, x); break;
    case T1DLOD: v = tex1DLod<uint4>(t, x, 0.0f); break;
    case T1DGRAD: v = tex1DGrad<uint4>(t, x, X_STEP, 0.0f); break;
    case T2D: v = tex2D<uint4>(t, x, y); break;
    case T2DLOD: v = tex2DLod<uint4>(t, x, y, 0.0f); break;
    case T2DGRAD: v = tex2DGrad<uint4>(t, x, y, d1, d2); break;
    case T3D: v = tex3D<uint4>(t, x, y, z); break;
    case T3DLOD: v = tex3DLod<uint4>(t, x, y, z, 0.0f); break;
    case T3DGRAD: v = tex3DGrad<uint4>(t, x, y, z, d3, d4); break;
    case T1DL: v = tex1DLayered<uint4>(t, x, 1); break;
    case T1DLLOD: v = tex1DLayeredLod<uint4>(t, x, 1, 0.0f); break;
    case T1DLGRAD: v = tex1DLayeredGrad<uint4>(t, x, 1, X_STEP, 0.0f); break;
    case T2DL: v = tex2DLayered<uint4>(t, x, y, 1); break;
    case T2DLLOD: v = tex2DLayeredLod<uint4>(t, x, y, 1, 0.0f); break;
    case T2DLGRAD: v = tex2DLayeredGrad<uint4>(t, x, y, 1, d1, d2); break;
    case CUBE: v = texCubemap<uint4>(t, 1.0f, c, 0.25f); break;
    case CUBELOD: v = texCubemapLod<uint4>(t, 1.0f, c, 0.25f, 0.0f); break;
    case CUBEGRAD: v = texCubemapGrad<uint4>(t, 1.0f, c, 0.25f, d3, d4); break;
    case CUBEL: v = texCubemapLayered<uint4>(t, 1.0f, c, 0.25f, 1); break;
    case CUBELLOD: v = texCubemapLayeredLod<uint4>(t, 1.0f, c, 0.25f, 1, 0.0f); break;
    case CUBELGRAD: v = texCubemapLayeredGrad<uint4>(t, 1.0f, c, 0.25f, 1, d3, d4); break;
    default: v = tex2Dgather<uint4>(t, x, y);
  }
  out[i] = v;
}

static unsigned char* g_buffer = nullptr;
static uint4* g_out = nullptr;
static int g_number = 0;
static void setup() {
  if (g_buffer) return;
  std::vector<unsigned char> bytes(kBuffer);
  for (size_t i = 0; i < kBuffer; i++) bytes[i] = (unsigned char)(i * 37 + 11);
  ok(cudaMalloc((void**)&g_buffer, kBuffer), "cudaMalloc");
  ok(cudaMemcpy(g_buffer, bytes.data(), kBuffer, cudaMemcpyHostToDevice), "cudaMemcpy");
  ok(cudaMalloc((void**)&g_out, kPlaces * sizeof(uint4)), "cudaMalloc");
}
// Makes the object, reads it with `read` and prints the line.
static void made(const char* name, const cudaResourceDesc& r, int read) {
  const int number = g_number++;
  cudaTextureDesc t;
  memset(&t, 0, sizeof t);
  for (int i = 0; i < 3; i++) t.addressMode[i] = cudaAddressModeClamp;
  t.readMode = cudaReadModeElementType;
#ifdef DESCRIPTION
  DESCRIPTION(t);
#endif
  printf("%d %s/%s", number, name, kReadNames[read]);
  cudaTextureObject_t object = 0;
  const cudaError_t e = cudaCreateTextureObject(&object, &r, &t, 0);
  if (e != cudaSuccess) {
    printf(" error %d\n", (int)e); // not a sticky error
    return;
  }
  LAUNCH(read_all, kPlaces)(object, g_out, read, kPlaces);
  ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
  std::vector<uint4> got(kPlaces);
  ok(cudaMemcpy(got.data(), g_out, got.size() * sizeof(uint4), cudaMemcpyDeviceToHost), "cudaMemcpy");
  printf(" made");
  for (const uint4& v : got) printf(" %x", v.x);
  printf(" %016llx\n", digest(got.data(), got.size() * sizeof(uint4)));
  ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
}
static cudaChannelFormatDesc bytes_of(int channels) { return cudaCreateChannelDesc(8, channels > 1 ? 8 : 0, channels > 2 ? 8 : 0, channels > 2 ? 8 : 0, cudaChannelFormatKindUnsigned); }
static void linear(const char* name, int channels, size_t offset, size_t size, int read = FETCH) {
  setup();
  cudaResourceDesc r;
  memset(&r, 0, sizeof r);
  r.resType = cudaResourceTypeLinear, r.res.linear.devPtr = g_buffer + offset, r.res.linear.desc = bytes_of(channels), r.res.linear.sizeInBytes = size;
  made(name, r, read);
}
static void pitched(const char* name, int channels, size_t offset, size_t pitch, size_t width, size_t height, int read = T2D) {
  setup();
  cudaResourceDesc r;
  memset(&r, 0, sizeof r);
  r.resType = cudaResourceTypePitch2D, r.res.pitch2D.devPtr = g_buffer + offset, r.res.pitch2D.desc = bytes_of(channels);
  r.res.pitch2D.width = width, r.res.pitch2D.height = height, r.res.pitch2D.pitchInBytes = pitch;
  made(name, r, read);
}
// A CUDA array of 8 by 4 (by 3) texels of four bytes, filled from the buffer.
static void array(const char* name, unsigned flags, int height, int depth, int read) {
  setup();
  const cudaChannelFormatDesc c = bytes_of(4);
  cudaArray_t a = nullptr;
  ok(cudaMalloc3DArray(&a, &c, make_cudaExtent(8, height, depth), flags), "cudaMalloc3DArray");
  cudaMemcpy3DParms p;
  memset(&p, 0, sizeof p);
  p.srcPtr = make_cudaPitchedPtr(g_buffer, 32, 8, height ? height : 1);
  p.dstArray = a, p.extent = make_cudaExtent(8, height ? height : 1, depth ? depth : 1), p.kind = cudaMemcpyDeviceToDevice;
  ok(cudaMemcpy3D(&p), "cudaMemcpy3D");
  cudaResourceDesc r;
  memset(&r, 0, sizeof r);
  r.resType = cudaResourceTypeArray, r.res.array.array = a;
  made(name, r, read);
  ok(cudaFreeArray(a), "cudaFreeArray");
}
static void cases();
int capture() {
  cases();
  return 0;
}
#ifdef __CUDACC__
int main() { return capture(); }
#endif
