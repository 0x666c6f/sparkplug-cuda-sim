// The forms of forms.inc through the emulator's surface engine, as tools/inline_ptx.py lowers a suld.b or sust.b:
// one transfer of all the bytes of its registers at x, y and z, in its mode. A cache operator changes nothing there.
// Prints what capture.cu prints, and runs the same way:
//   consumer E        the forms capture.cu runs with "E", then every form wider than E that the emulator takes
//   consumer E FORM   one form on texels of E bytes (16 bytes on 1-byte texels stop)
//   consumer trap FORM  form FORM on 16-byte texels at place 1 (a .trap one stops)
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "api.h"
#include "cuda_builtins.h"
#include "surface.h"

#include "../places.h"

namespace {
struct Form { int op; const char* cache; int geometry, n, bits, mode; const char* name; };
const Form kForms[] = {
#define X(op, cache, g, n, bits, mode, name) {op, cache, g, n, bits, mode, name},
#include "../forms.inc"
#undef X
};
constexpr int kCount = int(sizeof kForms / sizeof kForms[0]);
const cudaSurfaceBoundaryMode kModes[] = {cudaBoundaryModeTrap, cudaBoundaryModeClamp, cudaBoundaryModeZero};

void run(int element, int f, bool trap) {
  const Form& F = kForms[f];
  const Geometry& G = kGeometries[F.geometry];
  const int size = F.n * F.bits / 8;
  alignas(16) static unsigned char host[kBytes];
  emu::Surface binding(G.kind, host, sizeof host, element, kRow / element, G.height, G.depth);
  for (int p = 0; p < kPlaces; p++) {
    Place at;
    if (!place(G, p, size, at)) continue;
    if (trap ? p != 1 : F.mode == 0 && p != 0) continue;
    fill(host, G);
    unsigned char value[16];
    for (int i = 0; i < 16; i++) value[i] = (unsigned char)(0x81 + 0x1b * i);
    std::printf("e=%d %s place=%d", element, F.name, p);
    std::fflush(stdout);
    emu::run_grid(1, 1, 0, [&] {
      emu::surface::transfer(binding.object(), G.kind, at.x, at.y, at.z, kModes[F.mode], value, size_t(size), F.op == 1);
    });
    if (F.op == 0) {
      std::printf(" read=");
      for (int i = 0; i < size; i++) std::printf("%02x", value[i]);
    } else {
      std::printf(" array=%016llx", fnv(host, G));
    }
    std::printf("\n");
  }
}
}  // namespace

int main(int argc, char** argv) {
  emu::require_build();
  alignas(128) static thread_local unsigned char guard[4096];
  emu::shared_region(guard, sizeof guard);
  const bool trap = argc == 3 && !std::strcmp(argv[1], "trap");
  const int element = trap ? 16 : argc >= 2 ? std::atoi(argv[1]) : 0;
  if (!element_ok(element) || argc > 3) return 2;
  if (argc == 3) {
    const int f = std::atoi(argv[2]);
    if (f < 0 || f >= kCount) return 2;
    run(element, f, trap);
    return 0;
  }
  for (int f = 0; f < kCount; f++)
    if (in_batch(element, kForms[f].n * kForms[f].bits / 8, kForms[f].cache[0])) run(element, f, false);
  for (int f = 0; f < kCount; f++) {
    const int size = kForms[f].n * kForms[f].bits / 8;
    if (!kForms[f].cache[0] && size > element && !(size == 16 && element == 1)) run(element, f, false);
  }
  return 0;
}
