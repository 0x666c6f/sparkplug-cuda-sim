// Shared by capture.cu (nvcc, sm_121a) and consumer/consumer.cpp (emulator). Unchanged CUDA source.
#pragma once
#include <cstdint>

constexpr int kWidth = 3;
constexpr int kHeight = 3;
constexpr int kDepth = 6;
constexpr int kCells = kWidth * kHeight * kDepth;
constexpr int kStep = int(sizeof(uint32_t));
constexpr int kEdgeX = 4;
constexpr int kEdgeY = 0;
constexpr int kEdgeZ = 1;
constexpr int kProbes = 3;
constexpr int kProbeX[kProbes] = {4, 4, 4};
constexpr int kProbeY[kProbes] = {-1, -2, -2147483648};
constexpr int kProbeZ[kProbes] = {1, 1, 1};
constexpr uint32_t kSeedTag = 0xF6210000u;
constexpr uint32_t kStoreTag = 0xAE210000u;

__host__ __device__ constexpr uint32_t seed_word(int x, int y, int z) {
  return kSeedTag | (uint32_t(z) << 12) | (uint32_t(y) << 8) | uint32_t(x);
}
// Probe index -1 is the legal edge probe.
__host__ __device__ constexpr uint32_t store_word(int probe) { return kStoreTag | uint32_t(probe + 1); }

__global__ void seed_kernel(cudaSurfaceObject_t s) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  for (int z = 0; z < kDepth; ++z)
    for (int y = 0; y < kHeight; ++y)
      for (int x = 0; x < kWidth; ++x) surfCubemapwrite(seed_word(x, y, z), s, x * kStep, y, z, cudaBoundaryModeTrap);
}

// form 0: both read forms, 1: pointer-out only, 2: value-return only.
template <cudaSurfaceBoundaryMode mode>
__global__ void read_kernel(cudaSurfaceObject_t s, int x, int y, int z, int form, uint32_t* out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  if (form != 2) {
    uint32_t v = 0xDEADBEEFu;
    surfCubemapread(&v, s, x, y, z, mode);
    out[0] = v;
  }
  if (form != 1) out[1] = surfCubemapread<uint32_t>(s, x, y, z, mode);
}

template <cudaSurfaceBoundaryMode mode>
__global__ void write_kernel(cudaSurfaceObject_t s, int x, int y, int z, uint32_t value) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  surfCubemapwrite(value, s, x, y, z, mode);
}
