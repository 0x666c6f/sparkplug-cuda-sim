// SPDX-License-Identifier: Apache-2.0
// The forms of gb10/ (Emu Surface's GB10 evidence of the cache operators, EMU-SURF-CACHE-OP-GB10-EVIDENCE-01) through tools/inline_ptx.py,
// on emu::Surface bindings of 16-byte texels with the fill and places of gb10/places.h. It prints the records of gb10/probe.cu, for
// gb10/compare.py. cases.inc is the `run` kernel that gb10/gen.py writes into capture.cu.   replay BYTES: the forms of BYTES-byte accesses
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

#include "api.h"
#include "cuda_builtins.h"
#include "places.h"
#include "ptx_traps.h"

struct Form { int op; const char* cache; int geometry, n, bits, mode; const char* name; };
static const Form kForms[] = {
#define X(op, cache, g, n, bits, mode, name) {op, cache, g, n, bits, mode, name},
#include "forms.inc"
#undef X
};

__global__ void run(int form, cudaSurfaceObject_t s, int x, int y, int z, unsigned char* io) {
  switch (form) {
#include "cases.inc"
  }
}

int main(int argc, char** argv) {
  const int only = argc > 1 ? atoi(argv[1]) : 16, element = 16, width = kRow / element;
  alignas(128) static unsigned char region[4096];
  emu::shared_region(region, sizeof region);
  unsigned char host[kBytes], io[16];
  for (int f = 0; f < int(sizeof kForms / sizeof kForms[0]); f++) {
    const Form& F = kForms[f];
    const Geometry& G = kGeometries[F.geometry];
    const int size = F.n * F.bits / 8;
    if (size != only) continue;
    for (int p = 0; p < kPlaces; p++) {
      Place at;
      if (!place(G, p, size, at)) continue;
      if (F.mode == 0 && p != 0) continue;  // outside in .trap: probe.cu runs those alone
      fill(host, G);
      emu::Surface surface(G.kind, host, size_t(bytes_of(G)), element, width, G.height, G.depth);
      for (int i = 0; i < 16; i++) io[i] = (unsigned char)(0x81 + 0x1b * i);
      const cudaSurfaceObject_t s = surface.object();
      emu::run_grid(1, 1, 0, [&] { run(f, s, at.x, at.y, at.z, io); });
      if (F.op == 0) {
        printf("e=%d %s place=%d read=", element, F.name, p);
        for (int i = 0; i < size; i++) printf("%02x", io[i]);
      } else {
        printf("e=%d %s place=%d array=%016llx", element, F.name, p, fnv(host, G));
      }
      printf("\n");
    }
  }
  return 0;
}
