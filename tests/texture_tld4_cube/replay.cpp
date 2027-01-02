// tld4.cu on the emulator: each tld4 is one call of emu::read_texture. Its lines, or those of a fault:
//   replay move: every place one further
//   replay component: the next component
//   replay layer: the next layer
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
Launch<A...> launch(void (*kernel)(A...), int n) { return {kernel, dim3(uint32_t(n) / 128), dim3(128)}; }
#define LAUNCH(call, n) launch(call, n)
static std::string wrong;
#define PLACE_OF(i) (wrong == "move" ? (i) + 1 : (i))
#define main fixture_main
#include "tld4.cu"
#undef main

int main(int argc, char** argv) {
  wrong = argc > 1 ? argv[1] : "";
  return fixture_main();
}

uint4 tld4(cudaTextureObject_t t, int component, float4 p) {
  emu::TextureRead r;
  r.shape = SHAPE == 0 ? emu::Shape::LayeredGather : SHAPE == 1 ? emu::Shape::CubeGather : emu::Shape::LayeredCubeGather;
  r.at[0] = p.x, r.at[1] = p.y, r.at[2] = SHAPE ? p.z : 0.0f;
  r.layer = (int)p.w;
  r.component = wrong == "component" ? (component + 1) % 4 : component;
  if (wrong == "layer") r.layer++;
  const emu::Texel x = emu::read_texture(t, r);
  return make_uint4(x.word[0], x.word[1], x.word[2], x.word[3]);
}
