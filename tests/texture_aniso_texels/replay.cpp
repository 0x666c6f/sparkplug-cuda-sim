// texels.cu on the emulator, with the public headers of an installed one.
//   replay normalized: normalizedCoords = 1 for 0.   replay one: one sample
//   replay odd: an odd limit under 16 is rounded up, not down.   replay cap: a limit from 16 on is 15
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_runtime.h>

#include <string>

#include "cuda_emu.h"
#include "cuda_builtins.h"

static struct Region {
  alignas(64) char bytes[65536 + 4096];
  Region() { emu::shared_region(bytes, sizeof bytes); }
} region;

template <class... A>
struct Launch {
  void (*kernel)(A...);
  int n;
  void operator()(A... a) const {
    emu::run_grid(dim3(uint32_t(n + 255) / 256), dim3(256), 0, [&] { kernel(a...); });
  }
};
template <class... A>
Launch<A...> launch(void (*kernel)(A...), int n) { return {kernel, n}; }
#define LAUNCH(call, n) launch(call, n)
static std::string wrong;
#define NORMALIZED(n) (wrong == "normalized" && !(n) ? 1 : n)
static unsigned limit_of(unsigned limit) {
  if (wrong == "one") return 1;
  if (wrong == "odd" && limit < 16 && limit % 2) return limit + 1;
  if (wrong == "cap" && limit >= 16) return 15;
  return limit;
}
#define LIMIT_OF(limit) limit_of(limit)
#include "texels.cu"

int main(int argc, char** argv) {
  wrong = argc > 1 ? argv[1] : "";
  return capture(-1);
}
