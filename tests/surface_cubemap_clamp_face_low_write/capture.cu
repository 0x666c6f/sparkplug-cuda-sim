// GB10 capture for Cubemap Clamp-mode negative-face writes. Compile unchanged: nvcc -std=c++17 -arch=sm_121a capture.cu
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "probe.cuh"

namespace {

constexpr bool kRead = false;
cudaArray_t g_array = nullptr;
cudaSurfaceObject_t g_surf = 0;
uint32_t* g_out = nullptr;

void sync_or_exit() {
  cudaError_t err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    std::printf(" cuda_err=%d\n", int(err));
    std::exit(err == cudaErrorIllegalAddress ? 70 : 1);
  }
}

void launch_seed() {
  seed_kernel<<<1, 32>>>(g_surf);
  sync_or_exit();
}

template <cudaSurfaceBoundaryMode mode>
void launch_read(int x, int y, int z, int form, uint32_t* out) {
  cudaMemcpy(g_out, out, 2 * sizeof(uint32_t), cudaMemcpyHostToDevice);
  read_kernel<mode><<<1, 32>>>(g_surf, x, y, z, form, g_out);
  sync_or_exit();
  cudaMemcpy(out, g_out, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost);
}

template <cudaSurfaceBoundaryMode mode>
void launch_write(int x, int y, int z, uint32_t value) {
  write_kernel<mode><<<1, 32>>>(g_surf, x, y, z, value);
  sync_or_exit();
}

void read_back(uint32_t* words) {
  cudaMemcpy3DParms copy{};
  copy.srcArray = g_array;
  copy.dstPtr = make_cudaPitchedPtr(words, kWidth * sizeof(uint32_t), kWidth, kHeight);
  copy.extent = make_cudaExtent(kWidth, kHeight, kDepth);
  copy.kind = cudaMemcpyDeviceToHost;
  if (cudaMemcpy3D(&copy) != cudaSuccess) std::exit(17);
}

void trap_once(int probe, int form) {
  if (kRead) {
    read_kernel<cudaBoundaryModeTrap><<<1, 32>>>(g_surf, kProbeX[probe], kProbeY[probe], kProbeZ[probe], form, g_out);
  } else {
    write_kernel<cudaBoundaryModeTrap><<<1, 32>>>(g_surf, kProbeX[probe], kProbeY[probe], kProbeZ[probe], store_word(probe));
  }
  sync_or_exit();
}

static const char* probe_name(int probe) {
  static const char* names[] = {"e", "p0", "p1", "p2"};
  return names[probe + 1];
}

static int probe_x(int probe) { return probe < 0 ? kEdgeX : kProbeX[probe]; }
static int probe_y(int probe) { return probe < 0 ? kEdgeY : kProbeY[probe]; }
static int probe_z(int probe) { return probe < 0 ? kEdgeZ : kProbeZ[probe]; }

template <cudaSurfaceBoundaryMode mode>
static void probe_once(int probe, int form) {
  const int x = probe_x(probe), y = probe_y(probe), z = probe_z(probe);
  std::printf(" %s_x=%d %s_y=%d %s_face=%d", probe_name(probe), x, probe_name(probe), y, probe_name(probe), z);
  if (kRead) {
    uint32_t out[2] = {0xDEADBEEFu, 0xDEADBEEFu};
    launch_read<mode>(x, y, z, form, out);
    std::printf(" %s_ptr=%08x %s_val=%08x", probe_name(probe), out[0], probe_name(probe), out[1]);
  } else {
    launch_seed();
    launch_write<mode>(x, y, z, store_word(probe));
    uint32_t words[kCells];
    read_back(words);
    std::printf(" %s_payload=", probe_name(probe));
    for (int i = 0; i < kCells; ++i) std::printf("%s%08x", i ? "," : "", words[i]);
  }
}

template <cudaSurfaceBoundaryMode mode>
static void sweep(const char* name) {
  std::printf("case=%s cuda_err=0 dims=%dx%dx%d", name, kWidth, kHeight, kDepth);
  for (int probe = -1; probe < kProbes; ++probe) probe_once<mode>(probe, 0);
}

static int dispatch(const char* c) {
  launch_seed();
  if (!std::strcmp(c, "zero") || !std::strcmp(c, "corrupt_guard")) sweep<cudaBoundaryModeZero>(c);
  else if (!std::strcmp(c, "clamp")) sweep<cudaBoundaryModeClamp>(c);
  else if (!std::strcmp(c, "trap_edge")) {
    std::printf("case=%s cuda_err=0 dims=%dx%dx%d", c, kWidth, kHeight, kDepth);
    probe_once<cudaBoundaryModeTrap>(-1, 0);
  } else if (!std::strncmp(c, "trap_", 5) && c[5] >= '0' && c[5] < '0' + kProbes) {
    const int probe = c[5] - '0';
    int form = 0;
    if (!std::strcmp(c + 6, "_ptr")) form = 1;
    else if (!std::strcmp(c + 6, "_val")) form = 2;
    else if (c[6]) return 2;
    if (kRead != (form != 0)) return 2;
    std::printf("case=%s", c);
    std::fflush(stdout);
    trap_once(probe, form);
    std::printf(" cuda_err=0");
  } else return 2;
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  cudaChannelFormatDesc desc = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindUnsigned);
  if (cudaMalloc3DArray(&g_array, &desc, make_cudaExtent(kWidth, kHeight, kDepth),
                        cudaArrayCubemap | cudaArraySurfaceLoadStore) != cudaSuccess)
    return 10;
  cudaResourceDesc res{};
  res.resType = cudaResourceTypeArray;
  res.res.array.array = g_array;
  if (cudaCreateSurfaceObject(&g_surf, &res) != cudaSuccess) return 11;
  if (cudaMalloc(&g_out, 2 * sizeof(uint32_t)) != cudaSuccess) return 12;
  const int rc = dispatch(argv[1]);
  if (rc) return rc;
  uint32_t words[kCells];
  read_back(words);
  std::printf(" final=");
  for (int i = 0; i < kCells; ++i) std::printf("%s%08x", i ? "," : "", words[i]);
  std::printf("\n");
  cudaFree(g_out);
  cudaDestroySurfaceObject(g_surf);
  cudaFreeArray(g_array);
  return 0;
}
