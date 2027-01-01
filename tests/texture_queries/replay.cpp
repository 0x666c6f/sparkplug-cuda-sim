// queries.cu on the emulator: txq and istypep through emu::texture_size and emu::handle_is (the PTX translator does not lower them yet), and
// the launch that stands for <<<>>>. Its lines, or those of a fault:
//   replay field: txq.height gives the depth and txq.depth the height
//   replay bits: istypep.texref looks at bit 62 and .samplerref at bit 61
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_runtime.h>

#include <string>

#include "cuda_builtins.h"
#include "cuda_emu.h"
#include "texture.h"

static struct Region {
  alignas(64) char bytes[65536 + 4096];
  Region() { emu::shared_region(bytes, sizeof bytes); }
} region;
template <class... A>
struct Launch {
  void (*kernel)(A...);
  int n;
  void operator()(A... a) const {
    emu::run_grid(dim3(1), dim3(uint32_t(n)), 0, [&] { kernel(a...); });
  }
};
template <class... A>
Launch<A...> launch(void (*kernel)(A...), int n) { return {kernel, n}; }
#define LAUNCH(call, n) launch(call, n)

static std::string wrong;
enum { side_width, side_height, side_depth };
enum { kind_texref, kind_samplerref, kind_surfref };
static unsigned size_of(unsigned long long t, int axis, unsigned level) {
  if (wrong == "field" && axis) axis = 3 - axis;
  return emu::texture_size(t, axis, level);
}
static unsigned kind_of(unsigned long long t, int kind) {
  if (wrong == "bits" && kind < 2) kind = 1 - kind;
  return emu::handle_is(t, kind);
}
#define Q(name, t) size_of(t, side_##name, 0)
#define QL(name, t, l) size_of(t, side_##name, l)
#define ISTYPE(kind, t) kind_of(t, kind_##kind)
#define main fixture_main
#include "queries.cu"
#undef main

int main(int argc, char** argv) {
  wrong = argc > 1 ? argv[1] : "";
  return fixture_main();
}
