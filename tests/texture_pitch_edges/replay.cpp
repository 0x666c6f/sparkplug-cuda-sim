// memory.cu on the emulator, with the public headers of an installed one. Its lines, or those of a fault:
//   replay move: every place one further
//   replay refused: a pitch of 0 is refused, as the emulator did before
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
    emu::run_grid(dim3(uint32_t(n + 63) / 64), dim3(64), 0, [&] { kernel(a...); });
  }
};
template <class... A>
Launch<A...> launch(void (*kernel)(A...), int n) { return {kernel, n}; }
#define LAUNCH(call, n) launch(call, n)
static std::string wrong;
#define PLACE_OF(i) (wrong == "move" ? (i) + 1 : (i))
static cudaError_t create(cudaTextureObject_t* object, const cudaResourceDesc* r, const cudaTextureDesc* t, const cudaResourceViewDesc* v) {
  if (wrong == "refused" && r->resType == cudaResourceTypePitch2D && !r->res.pitch2D.pitchInBytes) return cudaErrorInvalidValue;
  return cudaCreateTextureObject(object, r, t, v);
}
#define cudaCreateTextureObject create
#include "memory.cu"

int main(int argc, char** argv) {
  wrong = argc > 1 ? argv[1] : "";
  return capture();
}
