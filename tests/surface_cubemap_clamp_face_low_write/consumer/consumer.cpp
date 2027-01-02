// Emulator replay for Cubemap Clamp-mode negative-face writes. Runs the same kernels as capture.cu.
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "api.h"
#include "cuda_builtins.h"
#include <cuda_runtime.h>

#include "../probe.cuh"

namespace {

constexpr bool kRead = false;
constexpr int kGuardBytes = 16;
constexpr uint8_t kPrefixByte = 0x93u;
constexpr uint8_t kSuffixByte = 0x53u;

struct Guarded {
  alignas(16) std::array<uint8_t, kGuardBytes> prefix{};
  alignas(16) std::array<uint32_t, kCells> payload{};
  alignas(16) std::array<uint8_t, kGuardBytes> suffix{};
  Guarded() {
    prefix.fill(kPrefixByte);
    suffix.fill(kSuffixByte);
  }
  bool intact() const {
    for (uint8_t b : prefix) if (b != kPrefixByte) return false;
    for (uint8_t b : suffix) if (b != kSuffixByte) return false;
    return true;
  }
};

Guarded g_buf;
cudaSurfaceObject_t g_surf = 0;

void launch_seed() {
  emu::run_grid(1, 32, 0, [&] { seed_kernel(g_surf); });
}

template <cudaSurfaceBoundaryMode mode>
void launch_read(int x, int y, int z, int form, uint32_t* out) {
  emu::run_grid(1, 32, 0, [&] { read_kernel<mode>(g_surf, x, y, z, form, out); });
}

template <cudaSurfaceBoundaryMode mode>
void launch_write(int x, int y, int z, uint32_t value) {
  emu::run_grid(1, 32, 0, [&] { write_kernel<mode>(g_surf, x, y, z, value); });
}

void read_back(uint32_t* words) { std::memcpy(words, g_buf.payload.data(), sizeof g_buf.payload); }

void trap_once(int probe, int form) {
  uint32_t out[2] = {0xDEADBEEFu, 0xDEADBEEFu};
  emu::run_grid(1, 32, 0, [&] {
    if (kRead) read_kernel<cudaBoundaryModeTrap>(g_surf, kProbeX[probe], kProbeY[probe], kProbeZ[probe], form, out);
    else write_kernel<cudaBoundaryModeTrap>(g_surf, kProbeX[probe], kProbeY[probe], kProbeZ[probe], store_word(probe));
  });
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
  emu::require_build();
  alignas(128) static thread_local unsigned char guard[4096];
  emu::shared_region(guard, sizeof guard);
  if (argc != 2) return 2;
  emu::Surface binding(cudaSurfaceTypeCubemap, g_buf.payload.data(), sizeof g_buf.payload, kStep, kWidth, kHeight, kDepth);
  g_surf = binding.object();
  const int rc = dispatch(argv[1]);
  if (rc) return rc;
  if (!std::strcmp(argv[1], "corrupt_guard")) g_buf.prefix[kGuardBytes - 1] ^= 0x01u;
  if (!g_buf.intact()) {
    std::fflush(stdout);
    std::fprintf(stderr, "guard byte corruption detected\n");
    return 4;
  }
  std::printf(" final=");
  for (int i = 0; i < kCells; ++i) std::printf("%s%08x", i ? "," : "", g_buf.payload[i]);
  std::printf(" guards_intact=1\n");
  return 0;
}
