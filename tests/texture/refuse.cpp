// refuse WHAT: a read or a call that the emulator does not have stops with its name; a call that CUDA refuses gives its error.
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_runtime.h>

#include <string>

#include "cuda_emu.h"
#include "cuda_builtins.h"
#include "runtime_state.h"

static cudaArray_t array(cudaExtent e, unsigned flags, cudaChannelFormatDesc f) {
  cudaArray_t a = nullptr;
  if (cudaMalloc3DArray(&a, &f, e, flags)) exit(3);
  return a;
}
static cudaTextureObject_t object(cudaArray_t a, cudaTextureDesc t = {}) {
  cudaResourceDesc r = {};
  r.resType = cudaResourceTypeArray, r.res.array.array = a;
  cudaTextureObject_t o = 0;
  if (cudaCreateTextureObject(&o, &r, &t, nullptr)) exit(4);
  return o;
}
int main(int argc, char** argv) {
  const std::string what = argc > 1 ? argv[1] : "";
  const cudaChannelFormatDesc f = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindFloat);
  cudaTextureDesc t = {};
  if (what == "dead") {
    const cudaTextureObject_t o = object(array({4, 4, 0}, 0, f));
    if (cudaDestroyTextureObject(o)) return 5;
    tex2D<float>(o, 1, 1);
  }
  if (what == "shape") tex3D<float>(object(array({4, 4, 0}, 0, f)), 1, 1, 1);
  // tex2D of layers of planes reads layer 0, as on a GB10 (tests/texture_read_shapes/layers.txt); tex1DLayered of them gives 0 there, and stops here
  if (what == "layers") tex1DLayered<float>(object(array({4, 4, 3}, cudaArrayLayered, f)), 1, 0);
  if (what == "cube") tex2DLayered<float>(object(array({4, 4, 6}, cudaArrayCubemap, f)), 1, 1, 0);
  if (what == "view_wide") { // the array counts, not the first level of the view
    cudaResourceDesc r = {};
    r.resType = cudaResourceTypeMipmappedArray, t.maxAnisotropy = 4, t.normalizedCoords = 1, t.maxMipmapLevelClamp = 9;
    const cudaChannelFormatDesc four = cudaCreateChannelDesc(32, 32, 32, 32, cudaChannelFormatKindFloat);
    cudaResourceViewDesc v = {};
    v.format = cudaResViewFormatFloat4, v.height = 1, v.firstMipmapLevel = v.lastMipmapLevel = 1;
    for (const int width : {8192, 8194}) { // the first one is there
      if (cudaMallocMipmappedArray(&r.res.mipmap.mipmap, &four, {size_t(width), 1, 0}, 2)) return 3;
      cudaTextureObject_t o;
      v.width = width;
      if (cudaCreateTextureObject(&o, &r, &t, &v)) return 4;
      tex2DGrad<float4>(o, 0.5f, 0.5f, {0.1f, 0}, {0, 0.1f});
      if (width == 8192) fputs("read\n", stderr);
    }
  }
  if (what == "view_layers" || what == "view_blocks") {
    cudaResourceDesc r = {};
    r.resType = cudaResourceTypeArray, r.res.array.array = array({4, 4, 3}, cudaArrayLayered, f);
    cudaResourceViewDesc v = {};
    v.format = what == "view_blocks" ? cudaResViewFormatUnsignedBlockCompressed1 : cudaResViewFormatFloat1, v.width = v.height = 4, v.depth = 3, v.lastLayer = 3;
    cudaTextureObject_t o = 0;
    return cudaCreateTextureObject(&o, &r, &t, &v) ? 5 : 6;
  }
  if (what == "aniso_cube") {
    t.maxAnisotropy = 2, t.normalizedCoords = 1;
    texCubemapGrad<float>(object(array({4, 4, 6}, cudaArrayCubemap, f), t), 0.5f, 0.5f, 1, {0.1f, 0, 0, 0}, {0, 0.1f, 0, 0});
  }
  if (what == "aniso_line") {
    t.maxAnisotropy = ~0u, t.normalizedCoords = 1; // the largest, not a negative one
    tex1DGrad<float>(object(array({4, 0, 0}, 0, f), t), 0.5f, 0.1f, 0);
  }
  if (what == "aniso") {
    cudaResourceDesc r = {};
    r.resType = cudaResourceTypeMipmappedArray, t.maxAnisotropy = 4, t.normalizedCoords = 1;
    if (cudaMallocMipmappedArray(&r.res.mipmap.mipmap, &f, {8, 8, 0}, 4)) return 3;
    cudaTextureObject_t o;
    if (cudaCreateTextureObject(&o, &r, &t, nullptr)) return 4;
    tex2DGrad<float>(o, 0.5f, 0.5f, {1e-40f, 0}, {0, 0.1f}); // no such derivative was compared
  }
  if (what != "calls") return 9;

  /* What the calls answer. */
  std::string formats;
  auto format = [&](cudaChannelFormatDesc q) { formats += std::to_string(q.x) + "," + std::to_string(q.y) + "," + std::to_string(q.z) + "," + std::to_string(q.w) + (q.f == 0 ? "s " : q.f == 1 ? "u " : q.f == 2 ? "f " : "- "); };
#define FORMATS(T, V) format(cudaCreateChannelDesc<T>()), format(cudaCreateChannelDesc<V##1>()), format(cudaCreateChannelDesc<V##2>()), format(cudaCreateChannelDesc<V##4>());
  FORMATS(signed char, char) FORMATS(unsigned char, uchar) FORMATS(short, short) FORMATS(unsigned short, ushort) FORMATS(int, int) FORMATS(unsigned, uint) FORMATS(float, float)
  format(cudaCreateChannelDescHalf()), format(cudaCreateChannelDescHalf1()), format(cudaCreateChannelDescHalf2()), format(cudaCreateChannelDescHalf4()), format(cudaCreateChannelDesc<double>());
  if (formats != // of the toolkit's channel_descriptor.h
      "8,0,0,0s 8,0,0,0s 8,8,0,0s 8,8,8,8s 8,0,0,0u 8,0,0,0u 8,8,0,0u 8,8,8,8u 16,0,0,0s 16,0,0,0s 16,16,0,0s 16,16,16,16s 16,0,0,0u 16,0,0,0u 16,16,0,0u 16,16,16,16u "
      "32,0,0,0s 32,0,0,0s 32,32,0,0s 32,32,32,32s 32,0,0,0u 32,0,0,0u 32,32,0,0u 32,32,32,32u 32,0,0,0f 32,0,0,0f 32,32,0,0f 32,32,32,32f "
      "16,0,0,0f 16,0,0,0f 16,16,0,0f 16,16,16,16f 0,0,0,0- ")
    return printf("formats: %s\n", formats.c_str()), 1;
  cudaArray_t a = nullptr;
  const cudaChannelFormatDesc three = cudaCreateChannelDesc(32, 32, 32, 0, cudaChannelFormatKindFloat);
#define WANT(x) \
  if (!(x)) return printf("line %d: %s\n", __LINE__, #x), 1;
  WANT(cudaMallocArray(&a, &three, 4) == cudaErrorInvalidChannelDescriptor);
  WANT(cudaMallocArray(&a, &f, 0) == cudaErrorInvalidValue);
  WANT(cudaMallocArray(nullptr, &f, 4) == cudaErrorInvalidValue);
  WANT(cudaMallocArray(&a, &f, 5, 3) == cudaSuccess);
  cudaExtent e;
  cudaChannelFormatDesc d;
  unsigned flags = 9;
  WANT(cudaArrayGetInfo(&d, &e, &flags, a) == cudaSuccess && e.width == 5 && e.height == 3 && e.depth == 0 && d.x == 32 && d.f == cudaChannelFormatKindFloat && flags == 0);
  /* A part of the array, in and out again. */
  float in[2][3] = {{1, 2, 3}, {4, 5, 6}}, out[3][5];
  cudaMemcpy3DParms p = {};
  p.srcPtr = make_cudaPitchedPtr(in, sizeof in[0], 3, 2), p.dstArray = a, p.dstPos = {2, 1, 0}, p.extent = {3, 2, 1}, p.kind = cudaMemcpyHostToDevice;
  WANT(cudaMemcpy3D(&p) == cudaSuccess);
  p.dstPos = {3, 1, 0};
  WANT(cudaMemcpy3D(&p) == cudaErrorInvalidValue); // over the edge
  WANT(emu::rt::take_last_error() == cudaErrorInvalidValue && emu::rt::peek_last_error() == cudaSuccess);
  p = {};
  p.srcArray = a, p.dstPtr = make_cudaPitchedPtr(out, sizeof out[0], 5, 3), p.extent = {5, 3, 1}, p.kind = cudaMemcpyDeviceToHost;
  WANT(cudaMemcpy3D(&p) == cudaSuccess);
  for (int y = 0; y < 3; y++)
    for (int x = 0; x < 5; x++) WANT(out[y][x] == (x >= 2 && y >= 1 ? in[y - 1][x - 2] : 0));
  const cudaTextureObject_t o = object(a);
  cudaResourceDesc r;
  WANT(cudaGetTextureObjectResourceDesc(&r, o) == cudaSuccess && r.resType == cudaResourceTypeArray && r.res.array.array == a);
  t.addressMode[1] = cudaAddressModeBorder;
  WANT(cudaGetTextureObjectTextureDesc(&t, o) == cudaSuccess && t.addressMode[1] == cudaAddressModeWrap);
  cudaResourceViewDesc v;
  WANT(cudaGetTextureObjectResourceViewDesc(&v, o) == cudaSuccess && v.format == cudaResViewFormatNone && v.width == 0 && v.lastLayer == 0); // CUDA leaves v unset
  WANT(cudaGetTextureObjectResourceViewDesc(&v, o + 99) == cudaErrorInvalidValue);
  WANT(tex2D<float>(o, 2.5f, 1.5f) == 1 && tex2D<float1>(o, 4.0f, 2.0f).x == 6);
  WANT(cudaDestroyTextureObject(o) == cudaSuccess);
  WANT(cudaGetTextureObjectTextureDesc(&t, o) == cudaErrorInvalidValue && emu::rt::take_last_error() == cudaErrorInvalidValue);
  WANT(cudaFreeArray(a) == cudaSuccess);
  cudaMipmappedArray_t m = nullptr;
  WANT(cudaMallocMipmappedArray(&m, &f, {8, 3, 0}, 99) == cudaSuccess);
  WANT(cudaGetMipmappedArrayLevel(&a, m, 3) == cudaSuccess && cudaArrayGetInfo(nullptr, &e, nullptr, a) == cudaSuccess && e.width == 1 && e.height == 1);
  WANT(cudaFreeArray(a) == cudaErrorInvalidValue && cudaGetMipmappedArrayLevel(&a, m, 4) == cudaErrorInvalidValue);
  WANT(cudaFreeMipmappedArray(m) == cudaSuccess);
  puts("texture calls passed");
  return 0;
}
