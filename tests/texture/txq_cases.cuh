// txq_cases.cuh: the txq queries that a GB10 runs, as inline PTX: QUERY of the texture (txq.QUERY.b32) and of the levels -1 to 6 and 100
// (txq.level.QUERY.b32), over textures of every resource: lines, planes, volumes, layers, cubemaps, levels, views, linear and pitched memory.
// A line has its number, the resource and the answers. The other attributes of txq (channel_data_type, channel_order, normalized_coords,
// array_size, num_mipmap_levels, num_samples, memory_layout, filter_mode, addr_mode_*) make a GB10 refuse the launch with
// cudaErrorSymbolNotFound: they are not here. The file that includes it defines QUERY as width, height or depth.
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TXQ_TEXT(q) #q
#define TXQ_NAME(q) TXQ_TEXT(q)
#ifdef __CUDACC__
#define LAUNCH(call) call<<<1, 1>>>
#define PLAIN_TXQ(q) "txq." TXQ_NAME(q) ".b32 %0, [%1];"
#define LEVEL_TXQ(q) "txq.level." TXQ_NAME(q) ".b32 %0, [%1], %2;"
__device__ unsigned query(cudaTextureObject_t t) {
  unsigned v;
  asm volatile(PLAIN_TXQ(QUERY) : "=r"(v) : "l"(t));
  return v;
}
__device__ unsigned query_level(cudaTextureObject_t t, int level) {
  unsigned v;
  asm volatile(LEVEL_TXQ(QUERY) : "=r"(v) : "l"(t), "r"(level));
  return v;
}
#else
unsigned query(cudaTextureObject_t t);                  // replay.cpp: the same queries of the emulator
unsigned query_level(cudaTextureObject_t t, int level);
#endif

constexpr int kAnswers = 10; // the query, then the levels -1 to 6 and 100
__global__ void ask(cudaTextureObject_t t, unsigned* out) {
  out[0] = query(t);
  for (int i = 1; i < kAnswers; i++) out[i] = query_level(t, i == kAnswers - 1 ? 100 : i - 2);
}

static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  printf("%s: error %d\n", what, (int)e);
  exit(3);
}
static unsigned* g_out = nullptr;
static int g_line = 0;
static void answers(const char* name, const cudaResourceDesc& r, const cudaTextureDesc& t, const cudaResourceViewDesc* view = nullptr) {
  cudaTextureObject_t o;
  ok(cudaCreateTextureObject(&o, &r, &t, view), name);
  ok(cudaMemset(g_out, 0xff, kAnswers * sizeof(unsigned)), "cudaMemset");
  LAUNCH(ask)(o, g_out);
  ok(cudaDeviceSynchronize(), "ask");
  unsigned v[kAnswers];
  ok(cudaMemcpy(v, g_out, sizeof v, cudaMemcpyDeviceToHost), "cudaMemcpy");
  printf("%d %s %s", g_line++, TXQ_NAME(QUERY), name);
  for (unsigned a : v) printf(" %u", a);
  printf("\n");
  ok(cudaDestroyTextureObject(o), "cudaDestroyTextureObject");
}

int main() {
  ok(cudaMalloc(&g_out, kAnswers * sizeof(unsigned)), "cudaMalloc");
  void* memory = nullptr;
  ok(cudaMalloc(&memory, 1 << 20), "cudaMalloc");
  const cudaChannelFormatDesc formats[] = {cudaCreateChannelDesc(8, 0, 0, 0, cudaChannelFormatKindUnsigned), cudaCreateChannelDesc(16, 16, 0, 0, cudaChannelFormatKindFloat),
                                           cudaCreateChannelDesc(32, 32, 32, 32, cudaChannelFormatKindSigned)};
  for (const cudaChannelFormatDesc& c : formats) {
    cudaTextureDesc t;
    memset(&t, 0, sizeof t);
    t.normalizedCoords = 1;
    struct Array {
      const char* name;
      cudaExtent extent;
      unsigned flags;
    } arrays[] = {{"line37", {37, 0, 0}, 0},          {"line1", {1, 0, 0}, 0},
                  {"plane37x9", {37, 9, 0}, 0},       {"plane1x1", {1, 1, 0}, 0},
                  {"plane65536x3", {65536, 3, 0}, 0}, {"volume7x5x3", {7, 5, 3}, 0},
                  {"line-layers37x6", {37, 0, 6}, cudaArrayLayered},  {"plane-layers7x5x4", {7, 5, 4}, cudaArrayLayered},
                  {"cube8", {8, 8, 6}, cudaArrayCubemap},             {"cube-layers8x2", {8, 8, 12}, cudaArrayCubemap | cudaArrayLayered},
                  {"gather9x4", {9, 4, 0}, cudaArrayTextureGather}};
    for (const Array& a : arrays) {
      cudaArray_t array;
      ok(cudaMalloc3DArray(&array, &c, a.extent, a.flags), a.name);
      cudaResourceDesc r;
      memset(&r, 0, sizeof r);
      r.resType = cudaResourceTypeArray, r.res.array.array = array;
      char name[64];
      snprintf(name, sizeof name, "%s/%d", a.name, c.x + c.y + c.z + c.w);
      answers(name, r, t);
      ok(cudaFreeArray(array), "cudaFreeArray");
    }
    struct Levels {
      const char* name;
      cudaExtent extent;
      unsigned flags, levels;
    } mipmaps[] = {{"levels37x9/4", {37, 9, 0}, 0, 4},  {"levels37x9/all", {37, 9, 0}, 0, 0}, {"levels64/7", {64, 0, 0}, 0, 7},
                   {"levels-volume9x5x17/5", {9, 5, 17}, 0, 5}, {"levels-layers16x8x3/3", {16, 8, 3}, cudaArrayLayered, 3},
                   {"levels-cube16/5", {16, 16, 6}, cudaArrayCubemap, 5}};
    for (const Levels& m : mipmaps) {
      cudaMipmappedArray_t mipmap;
      ok(cudaMallocMipmappedArray(&mipmap, &c, m.extent, m.levels, m.flags), m.name);
      cudaResourceDesc r;
      memset(&r, 0, sizeof r);
      r.resType = cudaResourceTypeMipmappedArray, r.res.mipmap.mipmap = mipmap;
      char name[64];
      snprintf(name, sizeof name, "%s/%d", m.name, c.x + c.y + c.z + c.w);
      answers(name, r, t);
      if (!m.flags && m.extent.height && !m.extent.depth) { // a view of the levels 1 to 2
        cudaResourceViewDesc v;
        memset(&v, 0, sizeof v);
        const int bits = c.x + c.y + c.z + c.w;
        v.format = bits == 8 ? cudaResViewFormatUnsignedChar1 : bits == 32 ? cudaResViewFormatHalf2 : cudaResViewFormatSignedInt4;
        v.width = m.extent.width, v.height = m.extent.height, v.firstMipmapLevel = 1, v.lastMipmapLevel = 2;
        snprintf(name, sizeof name, "%s/%d/view1-2", m.name, bits);
        answers(name, r, t, &v);
      }
      ok(cudaFreeMipmappedArray(mipmap), "cudaFreeMipmappedArray");
    }
    const int bytes = (c.x + c.y + c.z + c.w) / 8;
    cudaResourceDesc r;
    memset(&r, 0, sizeof r);
    t.normalizedCoords = 0;
    for (size_t size : {(size_t)1000, (size_t)4096, (size_t)1 << 20}) {
      r.resType = cudaResourceTypeLinear, r.res.linear.devPtr = memory, r.res.linear.desc = c, r.res.linear.sizeInBytes = size;
      char name[64];
      snprintf(name, sizeof name, "linear%zu/%d", size, bytes * 8);
      answers(name, r, t);
    }
    for (int width : {7, 64}) {
      memset(&r, 0, sizeof r);
      r.resType = cudaResourceTypePitch2D, r.res.pitch2D.devPtr = memory, r.res.pitch2D.desc = c;
      r.res.pitch2D.width = width, r.res.pitch2D.height = 5, r.res.pitch2D.pitchInBytes = 1024;
      char name[64];
      snprintf(name, sizeof name, "pitch%dx5/%d", width, bytes * 8);
      answers(name, r, t);
    }
  }
  return 0;
}
