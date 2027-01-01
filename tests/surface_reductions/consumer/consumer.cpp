// emu::surface::reduce over the same forms and probes as capture.cu, printed in its format. Without arguments every
// probe that does not trap; "FORM PROBE" runs one alone (a trap stops the run).
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "api.h"
#include "cuda_builtins.h"
#include "surface.h"

#include "../probes.inc"

namespace {
const int kKinds[] = {0, cudaSurfaceType1D, cudaSurfaceType2D, cudaSurfaceType3D};

void one(int f, int p) {
  const Form& form = kForms[f];
  Probe list[6];
  probes(form.geometry, list);
  const Probe& probe = list[p];
  const int bytes = form.bits / 8, n = cells(form.geometry);
  const int h = form.geometry >= 2 ? kHeight : 1, d = form.geometry >= 3 ? kDepth : 1;
  alignas(16) unsigned char raw[16 * 8];
  for (int i = 0; i < n; ++i) {
    const unsigned long long v = seed(form.bits, i);
    std::memcpy(raw + i * bytes, &v, bytes);
  }
  emu::Surface binding(kKinds[form.geometry], raw, sizeof raw, bytes, kWidth, h, d);
  std::printf("form=%s probe=%s", form.name, probe.name);
  std::fflush(stdout);
  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x == 0)
      emu::surface::reduce(binding.object(), kKinds[form.geometry], probe.x * bytes, probe.y, probe.z,
                           static_cast<cudaSurfaceBoundaryMode>(form.mode), static_cast<emu::surface::Reduction>(form.op),
                           form.is_signed != 0, probe.operand, size_t(bytes));
  });
  std::printf(" cuda_err=0 array=");
  for (int i = 0; i < n; ++i) {
    unsigned long long v = 0;
    std::memcpy(&v, raw + i * bytes, bytes);
    std::printf(bytes == 8 ? "%s%016llx" : "%s%08llx", i ? "," : "", v);
  }
  std::printf("\n");
}
}  // namespace

int main(int argc, char** argv) {
  emu::require_build();
  alignas(128) static thread_local unsigned char guard[4096];
  emu::shared_region(guard, sizeof guard);
  const int forms = int(sizeof kForms / sizeof kForms[0]);
  if (argc == 3) { one(std::atoi(argv[1]), std::atoi(argv[2])); return 0; }
  if (argc != 1) return 2;
  for (int f = 0; f < forms; ++f) {
    Probe list[6];
    const int n = probes(kForms[f].geometry, list);
    for (int p = 0; p < n; ++p)
      if (kForms[f].mode != cudaBoundaryModeTrap || p < 2) one(f, p);
      else std::printf("trap form=%d probe=%d\n", f, p);
  }
  return 0;
}
