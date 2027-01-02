// txq.cu on the emulator: each txq is one call of emu::query_texture. Its lines, or those of a fault:
//   replay level: the answer of the next level
//   replay halved: a level is the first one halved, without the least of 1
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_runtime.h>

#include <string>

#include "cuda_emu.h"
#include "cuda_builtins.h"
#include "texture.h"

static struct Region {
  alignas(64) char bytes[65536 + 4096];
  Region() { emu::shared_region(bytes, sizeof bytes); }
} region;

template <class... A>
struct Launch {
  void (*kernel)(A...);
  dim3 grid, block;
  void operator()(A... a) const {
    emu::run_grid(grid, block, 0, [&] { kernel(a...); });
  }
};
template <class... A>
Launch<A...> launch(void (*kernel)(A...)) { return {kernel, dim3(1), dim3(1)}; }
#define LAUNCH(call) launch(call)
static std::string wrong;
#define main fixture_main
#include "txq.cu"
#undef main

int main(int argc, char** argv) {
  wrong = argc > 1 ? argv[1] : "";
  return fixture_main();
}

#define TXQ_WHAT_width emu::TextureQuery::Width
#define TXQ_WHAT_height emu::TextureQuery::Height
#define TXQ_WHAT_depth emu::TextureQuery::Depth
#define TXQ_WHAT2(q) TXQ_WHAT_##q
#define TXQ_WHAT(q) TXQ_WHAT2(q)
unsigned query_level(cudaTextureObject_t t, int level) {
  if (wrong == "level") level++;
  if (wrong == "halved" && level > 0) return emu::query_texture(t, TXQ_WHAT(QUERY), 0) >> level; // halved without the least of 1
  return emu::query_texture(t, TXQ_WHAT(QUERY), level);
}
unsigned query(cudaTextureObject_t t) { return query_level(t, 0); }
