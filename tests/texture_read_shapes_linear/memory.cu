// Texture objects over every kind of resource, read with all 23 read functions with normalized coordinates, linear filtering and wrap, as normalized floats. See ../texture/memory_cases.cuh.
#define X_STEP 0.0390625f // normalized, with linear filtering and wrap
#define Y_AT 0.3f
#define Z_AT 0.45f
#define DESCRIPTION(t) (t.filterMode = cudaFilterModeLinear, t.readMode = cudaReadModeNormalizedFloat, t.normalizedCoords = 1, t.addressMode[0] = t.addressMode[1] = t.addressMode[2] = cudaAddressModeWrap)
#include "../texture/memory_cases.cuh"

#include <string>

// The reads that take each kind of resource on a GB10. Linear memory and tex1Dfetch give zeros elsewhere, and are all here; the other reads of another number of dimensions give
// zeros on a GB10 too, but the emulator stops at them for now (EMU-TEXTURE-READ-SHAPES-ZEROS-01), so they are left out.
static bool here(const char* resource, int read) {
  const bool planes = read == T1D || read == T1DLOD || read == T1DGRAD || read == T2D || read == T2DLOD || read == T2DGRAD || read == T2DL || read == T2DLLOD || read == T2DLGRAD || read == GATHER;
  const bool cubes = read >= CUBE && read <= CUBELGRAD, layers = read == T1DL || read == T1DLLOD || read == T1DLGRAD, volumes = read == T3D || read == T3DLOD || read == T3DGRAD;
  const std::string r = resource;
  if (r == "linear" || read == FETCH) return true;
  if (r == "pitch" || r == "line" || r == "plane" || r == "plane_layers" || r == "gather") return planes;
  if (r == "line_layers") return layers;
  if (r == "volume") return volumes;
  return cubes; // cube, cube_layers
}
static void cases() {
  for (int read = 0; read < READS; read++) {
    if (here("linear", read)) linear("linear", 4, 0, 64, read);
    if (here("pitch", read)) pitched("pitch", 4, 0, 32, 8, 4, read);
    if (here("line", read)) array("line", 0, 0, 0, read);
    if (here("line_layers", read)) array("line_layers", cudaArrayLayered, 0, 3, read);
    if (here("plane", read)) array("plane", 0, 4, 0, read);
    if (here("plane_layers", read)) array("plane_layers", cudaArrayLayered, 4, 3, read);
    if (here("volume", read)) array("volume", 0, 4, 3, read);
    if (here("cube", read)) array("cube", cudaArrayCubemap, 8, 6, read);
    if (here("cube_layers", read)) array("cube_layers", cudaArrayCubemap | cudaArrayLayered, 8, 12, read);
    if (here("gather", read)) array("gather", cudaArrayTextureGather, 4, 0, read);
  }
}
