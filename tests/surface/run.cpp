#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>
#ifndef __CUDACC__
#ifndef CUDA_EMU_ENABLE_VECTORS
#define CUDA_EMU_SHORT2
#endif
#include "api.h"
#include "cuda_builtins.h"
#endif
#include "access.cu"

#ifdef __CUDACC__
static void check(cudaError_t error) {
  if (error != cudaSuccess) {
    fprintf(stderr, "CUDA error %d: %s\n", int(error), cudaGetErrorString(error));
    exit(1);
  }
}
#endif

struct Shape { int kind, height, depth; };
constexpr Shape shapes[] = {
    {cudaSurfaceType1D, 1, 1}, {cudaSurfaceType2D, 3, 1}, {cudaSurfaceType3D, 3, 3},
    {cudaSurfaceType1DLayered, 1, 3}, {cudaSurfaceType2DLayered, 3, 3},
    {cudaSurfaceTypeCubemap, 3, 6}, {cudaSurfaceTypeCubemapLayered, 3, 12}};

static void dump(const void *p, size_t bytes) {
  if (fwrite(p, 1, bytes, stdout) != bytes) exit(1);
}

template<class T>
void exercise(Shape shape, const char *fault) {
  const int k = shape.kind, h = shape.height, d = shape.depth, step = sizeof(T);
  constexpr int w = 3;
  const int bytes = w*h*d*step;
  std::vector<unsigned char> data(bytes);
  T pair[2]{};
#ifdef __CUDACC__
  cudaArray_t a;
  unsigned flags = cudaArraySurfaceLoadStore;
  if (k == cudaSurfaceType1DLayered || k == cudaSurfaceType2DLayered || k == cudaSurfaceTypeCubemapLayered)
    flags |= cudaArrayLayered;
  if (k == cudaSurfaceTypeCubemap || k == cudaSurfaceTypeCubemapLayered) flags |= cudaArrayCubemap;
  auto desc = cudaCreateChannelDesc(step == 1 ? 8 : step == 2 ? 16 : 32, step >= 8 ? 32 : 0,
                                    step == 16 ? 32 : 0, step == 16 ? 32 : 0, cudaChannelFormatKindUnsigned);
  check(cudaMalloc3DArray(&a, &desc, make_cudaExtent(w, h == 1 ? 0 : h, d == 1 ? 0 : d), flags));
  cudaResourceDesc resource{};
  resource.resType = cudaResourceTypeArray;
  resource.res.array.array = a;
  cudaSurfaceObject_t s;
  check(cudaCreateSurfaceObject(&s, &resource));
  T *out;
  check(cudaMalloc(&out, sizeof pair));
#else
  emu::Surface binding(k, data.data(), data.size(), step, w, h, d);
  cudaSurfaceObject_t s = binding.object();
  T *out = pair;
#endif
  auto issue = [&](auto modeTag, Point p, bool write, T value) {
    constexpr cudaSurfaceBoundaryMode mode = decltype(modeTag)::value;
#ifdef __CUDACC__
    if (write) store<T, mode><<<1,1>>>(k, s, p, value);
    else load<T, mode><<<1,1>>>(k, s, p, out);
    check(cudaGetLastError());
    auto error = cudaDeviceSynchronize();
    if (fault && error == cudaErrorIllegalAddress) {
      fprintf(stderr, "surface boundary trap (700)\n");
      exit(70);
    }
    check(error);
#else
    emu::run_grid(1, 32, 0, [&] {
      if (threadIdx.x != 0) return;
      if (write) store<T, mode>(k, s, p, value);
      else load<T, mode>(k, s, p, out);
    });
#endif
  };
  using Trap = std::integral_constant<cudaSurfaceBoundaryMode, cudaBoundaryModeTrap>;
  using Clamp = std::integral_constant<cudaSurfaceBoundaryMode, cudaBoundaryModeClamp>;
  using Zero = std::integral_constant<cudaSurfaceBoundaryMode, cudaBoundaryModeZero>;
  if (fault) {
    Point p{step, 1, 1};
    if (fault[1] == 'x') p.x = -step;
    if (fault[1] == 'y') p.y = h;
    if (fault[1] == 'z') p.z = d;
    issue(Trap{}, p, fault[0] == 'w', T{});
    return;
  }
  // Transfer identical raw bits, including both signed zeros, infinities, subnormals and NaNs.
  unsigned serial = 37;
  auto next = [&] {
    const unsigned words[] = {0, 0x80000000, 1, 0x807fffff, 0x7f800000, 0xff800000, 0x7fc12345, 0xff812345};
    unsigned bits[4];
    for (int i = 0; i*4 < step; ++i, ++serial)
      bits[i] = step >= 4 && serial < 8 ? words[serial] : (serial+1)*0x9e3779b9u;
    T value;
    memcpy(&value, bits, sizeof value);
    return value;
  };
  auto sample = [&](auto mode, Point p) {
    T value = next();
    dump(&p, sizeof p);
    dump(&value, step);
    for (bool writeFirst : {false, true}) {
      if (writeFirst) issue(mode, p, true, value);
      issue(mode, p, false, T{});
#ifdef __CUDACC__
      check(cudaMemcpy(pair, out, sizeof pair, cudaMemcpyDeviceToHost));
#endif
      dump(pair, sizeof pair);
    }
#ifdef __CUDACC__
    cudaMemcpy3DParms copy{};
    copy.srcArray = a;
    copy.dstPtr = make_cudaPitchedPtr(data.data(), w*step, w*step, h);
    copy.extent = make_cudaExtent(w, h, d);
    copy.kind = cudaMemcpyDeviceToHost;
    check(cudaMemcpy3D(&copy));
#endif
    dump(data.data(), bytes);
  };
  // Initialize the whole resource before its first snapshot.
  for (int z = 0; z < d; ++z)
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) issue(Trap{}, {x*step,y,z}, true, next());
  serial = 0;
  for (int z = 0; z < d; ++z)
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) sample(Trap{}, {x*step,y,z});
  auto boundary = [&](Point p) {
    sample(Zero{}, p);
    sample(Clamp{}, p);
  };
  for (int x : {-9, -1, 0, w-1, w, w+7}) boundary({x*step,h-1,d-1});
  boundary({INT_MIN,h-1,d-1});
  boundary({INT_MAX-step+1,h-1,d-1});
  if (h > 1) for (int y : {INT_MIN,-7,-1,h,h+5,INT_MAX}) boundary({step,y,d-1});
  if (d > 1) for (int z : {INT_MIN,-65536,-8,-1,d,d+6,2048,4096,8192,16384,32768,65535,65536,65537,INT_MAX}) boundary({step,0,z});
  boundary({w*step,-1,d});
#ifdef __CUDACC__
  check(cudaFree(out));
  check(cudaDestroySurfaceObject(s));
  check(cudaFreeArray(a));
#endif
}

#ifndef __CUDACC__
static void reject(const char *test) {
  unsigned data[2]{};
  if (!strcmp(test, "extent")) emu::Surface tooBig(cudaSurfaceType3D, data, sizeof data, 16, INT_MAX, INT_MAX, INT_MAX);
  if (!strcmp(test, "cube")) emu::Surface cube(cudaSurfaceTypeCubemap, data, sizeof data, 4, 1, 1, 5);
  cudaSurfaceObject_t old;
  {
    emu::Surface first(cudaSurfaceType1D, data, sizeof data, 4, 2);
    old = first.object();
  }
  emu::Surface second(cudaSurfaceType1D, data, sizeof data, 4, 2);
  auto s = second.object();
  emu::Surface texels(cudaSurfaceType1D, data, sizeof data, 1, 8);  // 16 bytes at once fault on a GB10 there
  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x != 0) return;
    if (!strcmp(test, "expired")) surf1Dwrite(1u, old, 0);
    if (!strcmp(test, "null")) surf1Dread<unsigned>(nullptr, s, 0);
    if (!strcmp(test, "geometry")) surf2Dwrite(1u, s, 0, 0);
    if (!strcmp(test, "misaligned")) surf1Dwrite(1u, s, 1);
    if (!strcmp(test, "width")) {
      unsigned char wide[16];
      emu::surface::transfer(texels.object(), cudaSurfaceType1D, 0, 0, 0, cudaBoundaryModeTrap, wide, sizeof wide, false);
    }
    if (!strcmp(test, "default")) surf1Dread<unsigned>(s, 8);
    if (!strcmp(test, "mode")) surf1Dwrite(1u, s, 0, static_cast<cudaSurfaceBoundaryMode>(3));
  });
}
#endif

int main(int argc, char **argv) {
#ifndef __CUDACC__
  emu::require_build();
  alignas(128) static thread_local unsigned char guard[4096];
  emu::shared_region(guard, sizeof guard);
  if (argc == 3 && !strcmp(argv[1], "reject")) { reject(argv[2]); return 0; }
#endif
  if (argc < 2 || argc > 3) return 2;
  if (strlen(argv[1]) != 1 || argv[1][0] < '0' || argv[1][0] > '6') return 2;
  Shape shape = shapes[argv[1][0] - '0'];
#if defined(CUDA_EMU_ENABLE_VECTORS) || defined(__CUDACC__)
  if (argc == 3 && !strcmp(argv[2], "vectors")) {
    exercise<char1>(shape, nullptr);
    exercise<uchar1>(shape, nullptr);
    exercise<short1>(shape, nullptr);
    exercise<ushort1>(shape, nullptr);
    exercise<int1>(shape, nullptr);
    exercise<uint1>(shape, nullptr);
    exercise<longlong1>(shape, nullptr);
    exercise<ulonglong1>(shape, nullptr);
    exercise<float1>(shape, nullptr);
    exercise<char2>(shape, nullptr);
    exercise<uchar2>(shape, nullptr);
    exercise<ushort2>(shape, nullptr);
    exercise<int2>(shape, nullptr);
    exercise<longlong2>(shape, nullptr);
    exercise<ulonglong2>(shape, nullptr);
    exercise<char4>(shape, nullptr);
    exercise<uchar4>(shape, nullptr);
    exercise<short4>(shape, nullptr);
    exercise<ushort4>(shape, nullptr);
    exercise<int4>(shape, nullptr);
    return 0;
  }
#endif
  if (argc == 3 && (strlen(argv[2]) != 2 || !strchr("rw", argv[2][0]) || !strchr("xyz", argv[2][1]))) return 2;
  if (argc == 3) { exercise<unsigned>(shape, argv[2]); return 0; }
  exercise<unsigned>(shape, nullptr);
  exercise<unsigned char>(shape, nullptr);
  exercise<unsigned short>(shape, nullptr);
  exercise<float>(shape, nullptr);
  exercise<uint2>(shape, nullptr);
  exercise<float4>(shape, nullptr);
  exercise<char>(shape, nullptr);
  exercise<signed char>(shape, nullptr);
  exercise<short>(shape, nullptr);
  exercise<int>(shape, nullptr);
  exercise<long long>(shape, nullptr);
  exercise<unsigned long long>(shape, nullptr);
  exercise<short2>(shape, nullptr);
  exercise<float2>(shape, nullptr);
  exercise<uint4>(shape, nullptr);
}
