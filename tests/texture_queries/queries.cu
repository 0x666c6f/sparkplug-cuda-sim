// queries.cu: what the PTX queries txq.width, .height, .depth and txq.level.width, .height, .depth for levels 0 to 4 answer on a GB10 for
// texture objects over every kind of array, mipmapped arrays, linear and pitched memory, in many formats, filters, address modes and read
// modes, and what istypep.texref, .samplerref and .surfref answer for texture objects and other values. The other txq
// queries of a texture object make a kernel that a GB10 does not launch (see README.md). A line has its number, the object and the answers.
// This makes gb10.txt.
#include <cuda_runtime.h>
#include <stdio.h>
#include <string.h>

#include <vector>

#define QUERIES 3
#define LEVELS 5
#ifdef __CUDACC__
#define LAUNCH(kernel, n) kernel<<<1, (n)>>>
#define Q(name, t) ({ unsigned v_; asm volatile("txq." #name ".b32 %0, [%1];" : "=r"(v_) : "l"(t)); v_; })
#define QL(name, t, l) ({ unsigned v_; asm volatile("txq.level." #name ".b32 %0, [%1], %2;" : "=r"(v_) : "l"(t), "r"(l)); v_; })
#define ISTYPE(kind, t) ({ unsigned v_; asm volatile("{ .reg .pred p; istypep." #kind " p, %1; selp.u32 %0, 1, 0, p; }" : "=r"(v_) : "l"(t)); v_; })
#endif

__global__ void query(unsigned long long t, unsigned* out) {
  if (threadIdx.x) return;
  out[0] = Q(width, t), out[1] = Q(height, t), out[2] = Q(depth, t);
  for (int l = 0; l < LEVELS; l++) out[QUERIES + 3 * l] = QL(width, t, l), out[QUERIES + 3 * l + 1] = QL(height, t, l), out[QUERIES + 3 * l + 2] = QL(depth, t, l);
}
__global__ void types(unsigned long long t, unsigned* out) {
  if (threadIdx.x) return;
  out[0] = ISTYPE(texref, t), out[1] = ISTYPE(samplerref, t), out[2] = ISTYPE(surfref, t);
}

static int line = 0;
static unsigned* g_out = nullptr;
static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  printf("%s: error %d\n", what, (int)e);
  exit(3);
}
static void ask(const char* what, cudaTextureObject_t t) {
  const int n = QUERIES + 3 * LEVELS;
  ok(cudaMemset(g_out, 0x5a, n * 4), "cudaMemset");
  LAUNCH(query, 1)(t, g_out);
  ok(cudaDeviceSynchronize(), "query");
  std::vector<unsigned> v(n);
  ok(cudaMemcpy(v.data(), g_out, n * 4, cudaMemcpyDeviceToHost), "cudaMemcpy");
  printf("%d %s", line++, what);
  for (unsigned x : v) printf(" %x", x);
  printf("\n");
}
static void kind(const char* what, unsigned long long t) {
  ok(cudaMemset(g_out, 0x5a, 12), "cudaMemset");
  LAUNCH(types, 1)(t, g_out);
  ok(cudaDeviceSynchronize(), "types");
  unsigned v[3];
  ok(cudaMemcpy(v, g_out, 12, cudaMemcpyDeviceToHost), "cudaMemcpy");
  printf("%d istypep/%s %u %u %u\n", line++, what, v[0], v[1], v[2]);
}
static cudaTextureObject_t make(const cudaResourceDesc& r, cudaTextureFilterMode f, cudaTextureAddressMode m0, cudaTextureAddressMode m1,
                                cudaTextureAddressMode m2, int normalized, cudaTextureReadMode read) {
  cudaTextureDesc t;
  memset(&t, 0, sizeof t);
  t.addressMode[0] = m0, t.addressMode[1] = m1, t.addressMode[2] = m2, t.filterMode = f, t.normalizedCoords = normalized, t.readMode = read;
  cudaTextureObject_t o = 0;
  ok(cudaCreateTextureObject(&o, &r, &t, nullptr), "cudaCreateTextureObject");
  return o;
}
int main() {
  ok(cudaMalloc((void**)&g_out, 256), "cudaMalloc");
  // formats of 1, 2 and 4 channels of every kind, as a 2D array, with the element and the normalized read where there is one
  struct Format {
    const char* name;
    cudaChannelFormatDesc d;
    bool number;
  } formats[] = {{"u8", cudaCreateChannelDesc<unsigned char>(), false}, {"s8x2", cudaCreateChannelDesc<char2>(), false},
                 {"u8x4", cudaCreateChannelDesc<uchar4>(), false},   {"u16", cudaCreateChannelDesc<unsigned short>(), false},
                 {"s16x4", cudaCreateChannelDesc<short4>(), false},  {"u32x2", cudaCreateChannelDesc<uint2>(), true},
                 {"s32", cudaCreateChannelDesc<int>(), true},       {"f16", cudaCreateChannelDescHalf(), true},
                 {"f16x4", cudaCreateChannelDescHalf4(), true},     {"f32", cudaCreateChannelDesc<float>(), true},
                 {"f32x2", cudaCreateChannelDesc<float2>(), true},  {"f32x4", cudaCreateChannelDesc<float4>(), true}};
  for (const Format& f : formats) {
    cudaArray_t a = nullptr;
    ok(cudaMallocArray(&a, &f.d, 37, 11), "cudaMallocArray");
    cudaResourceDesc r;
    memset(&r, 0, sizeof r);
    r.resType = cudaResourceTypeArray, r.res.array.array = a;
    for (int read = 0; read < (f.number ? 1 : 2); read++) {
      char what[96];
      snprintf(what, sizeof what, "2d/%s/%s", f.name, read ? "normalized" : "element");
      const cudaTextureObject_t o = make(r, cudaFilterModePoint, cudaAddressModeClamp, cudaAddressModeClamp, cudaAddressModeClamp, 0, cudaTextureReadMode(read));
      ask(what, o);
      ok(cudaDestroyTextureObject(o), "destroy");
    }
    ok(cudaFreeArray(a), "cudaFreeArray");
  }
  // filters, address modes and normalized coordinates over one array of floats
  {
    cudaArray_t a = nullptr;
    const cudaChannelFormatDesc d = cudaCreateChannelDesc<float>();
    ok(cudaMallocArray(&a, &d, 16, 8), "cudaMallocArray");
    cudaResourceDesc r;
    memset(&r, 0, sizeof r);
    r.resType = cudaResourceTypeArray, r.res.array.array = a;
    const cudaTextureAddressMode modes[] = {cudaAddressModeWrap, cudaAddressModeClamp, cudaAddressModeMirror, cudaAddressModeBorder};
    for (int f = 0; f < 2; f++)
      for (int norm = 0; norm < 2; norm++)
        for (int m = 0; m < 4; m++) {
          char what[96];
          snprintf(what, sizeof what, "modes/filter%d/norm%d/mode%d", f, norm, m);
          const cudaTextureObject_t o = make(r, cudaTextureFilterMode(f), modes[m], modes[(m + 1) % 4], modes[(m + 2) % 4], norm, cudaReadModeElementType);
          ask(what, o);
          ok(cudaDestroyTextureObject(o), "destroy");
        }
    ok(cudaFreeArray(a), "cudaFreeArray");
  }
  // every kind of array
  struct Shape {
    const char* name;
    cudaExtent e;
    unsigned flags;
  } shapes[] = {{"1d", {100, 0, 0}, 0},           {"2d", {37, 11, 0}, 0},
                {"3d", {9, 7, 5}, 0},             {"layered1d", {100, 0, 6}, cudaArrayLayered},
                {"layered2d", {16, 8, 5}, cudaArrayLayered}, {"cubemap", {8, 8, 6}, cudaArrayCubemap},
                {"cubemap_layered", {8, 8, 18}, cudaArrayCubemap | cudaArrayLayered}, {"gather", {16, 8, 0}, cudaArrayTextureGather},
                {"surface", {16, 8, 0}, cudaArraySurfaceLoadStore}};
  const cudaChannelFormatDesc h2 = cudaCreateChannelDesc(16, 16, 0, 0, cudaChannelFormatKindFloat);
  for (const Shape& s : shapes) {
    cudaArray_t a = nullptr;
    ok(cudaMalloc3DArray(&a, &h2, s.e, s.flags), "cudaMalloc3DArray");
    cudaResourceDesc r;
    memset(&r, 0, sizeof r);
    r.resType = cudaResourceTypeArray, r.res.array.array = a;
    for (int norm = 0; norm < 2; norm++) {
      char what[96];
      snprintf(what, sizeof what, "shape/%s/norm%d", s.name, norm);
      const cudaTextureObject_t o = make(r, cudaFilterModeLinear, cudaAddressModeClamp, cudaAddressModeWrap, cudaAddressModeBorder, norm, cudaReadModeElementType);
      ask(what, o);
      ok(cudaDestroyTextureObject(o), "destroy");
    }
    ok(cudaFreeArray(a), "cudaFreeArray");
  }
  // mipmapped arrays
  struct Mip {
    const char* name;
    cudaExtent e;
    unsigned flags, levels;
  } mips[] = {{"2d_l3", {64, 32, 0}, 0, 3}, {"2d_full", {64, 32, 0}, 0, 20}, {"1d_l4", {100, 0, 0}, 0, 4}, {"3d_l3", {16, 8, 4}, 0, 3},
              {"layered2d_l2", {16, 16, 3}, cudaArrayLayered, 2}, {"cube_l3", {16, 16, 6}, cudaArrayCubemap, 3}, {"2d_odd", {37, 11, 0}, 0, 20}};
  for (const Mip& m : mips) {
    cudaMipmappedArray_t mm = nullptr;
    ok(cudaMallocMipmappedArray(&mm, &h2, m.e, m.levels, m.flags), "cudaMallocMipmappedArray");
    cudaResourceDesc r;
    memset(&r, 0, sizeof r);
    r.resType = cudaResourceTypeMipmappedArray, r.res.mipmap.mipmap = mm;
    char what[96];
    snprintf(what, sizeof what, "mipmap/%s", m.name);
    const cudaTextureObject_t o = make(r, cudaFilterModeLinear, cudaAddressModeMirror, cudaAddressModeClamp, cudaAddressModeWrap, 1, cudaReadModeElementType);
    ask(what, o);
    ok(cudaDestroyTextureObject(o), "destroy");
    ok(cudaFreeMipmappedArray(mm), "cudaFreeMipmappedArray");
  }
  // linear and pitched memory
  void* mem = nullptr;
  ok(cudaMalloc(&mem, 1 << 16), "cudaMalloc");
  for (int k = 0; k < 4; k++) {
    cudaResourceDesc r;
    memset(&r, 0, sizeof r);
    const cudaChannelFormatDesc d = k % 2 ? cudaCreateChannelDesc<float4>() : cudaCreateChannelDesc<unsigned char>();
    if (k < 2) r.resType = cudaResourceTypeLinear, r.res.linear.devPtr = mem, r.res.linear.desc = d, r.res.linear.sizeInBytes = 4000;
    else r.resType = cudaResourceTypePitch2D, r.res.pitch2D.devPtr = mem, r.res.pitch2D.desc = d, r.res.pitch2D.width = 20, r.res.pitch2D.height = 9, r.res.pitch2D.pitchInBytes = 512;
    char what[96];
    snprintf(what, sizeof what, "%s/%s", k < 2 ? "linear" : "pitch2d", k % 2 ? "f32x4" : "u8");
    const cudaTextureObject_t o = make(r, cudaFilterModePoint, cudaAddressModeClamp, cudaAddressModeClamp, cudaAddressModeClamp, 0, cudaReadModeElementType);
    ask(what, o);
    kind(what, o);
    ok(cudaDestroyTextureObject(o), "destroy");
  }
  // istypep of other handles
  {
    cudaArray_t a = nullptr;
    const cudaChannelFormatDesc d = cudaCreateChannelDesc<float>();
    ok(cudaMallocArray(&a, &d, 16, 8), "cudaMallocArray");
    cudaResourceDesc r;
    memset(&r, 0, sizeof r);
    r.resType = cudaResourceTypeArray, r.res.array.array = a;
    const cudaTextureObject_t o = make(r, cudaFilterModePoint, cudaAddressModeClamp, cudaAddressModeClamp, cudaAddressModeClamp, 0, cudaReadModeElementType);
    kind("texture_object", o);
    const unsigned long long values[] = {0, 1, 2, 0xff, 0x100, 0xffffffffull, 0x100000000ull, 0x1000000000000000ull, 0x2000000000000000ull,
                                         0x4000000000000000ull, 0x8000000000000000ull, 0x6000000000000000ull, 0xa000000000000000ull,
                                         0x7fffffffffffffffull, ~0ull, ~1ull, 0xdfffffffffffffffull, 0xbfffffffffffffffull};
    for (unsigned long long v : values) {
      char what[64];
      snprintf(what, sizeof what, "value/%016llx", v);
      kind(what, v);
    }
    kind("texture_object_with_bit_61", o | 1ull << 61);
    ok(cudaDestroyTextureObject(o), "destroy");
    ok(cudaFreeArray(a), "cudaFreeArray");
  }
  printf("%d end\n", line++);
  return 0;
}
