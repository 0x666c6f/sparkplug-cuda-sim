#include "surface.h"

#include <algorithm>
#include <mutex>
#include <unordered_map>

#include "cuda_emu.h"
#include "texture_types.h"

namespace emu {
namespace {
struct View {
  unsigned char* data;
  int kind, element, width, height, depth;
  bool has_format;  // false for a binding made with an element size alone
  cudaChannelFormatDesc format;
};

struct Bindings {
  std::mutex mutex;
  cudaSurfaceObject_t next = 1;
  std::unordered_map<cudaSurfaceObject_t, View> views;
};

Bindings& bindings() {
  static Bindings table;
  return table;
}

bool shape_ok(int kind, int w, int h, int d) {
  if (w <= 0 || h <= 0 || d <= 0) return false;
  switch (kind) {
    case cudaSurfaceType1D: return h == 1 && d == 1;
    case cudaSurfaceType2D: return d == 1;
    case cudaSurfaceType3D: return true;
    case cudaSurfaceType1DLayered: return h == 1;
    case cudaSurfaceType2DLayered: return true;
    case cudaSurfaceTypeCubemap: return w == h && d == 6;
    case cudaSurfaceTypeCubemapLayered: return w == h && d % 6 == 0;
    default: return false;
  }
}
}  // namespace

Surface::Surface(int kind, void* data, size_t capacity, int element, int w, int h, int d) {
  if (!data || !shape_ok(kind, w, h, d)) stop("invalid surface shape or storage");
  if (element != 1 && element != 2 && element != 4 && element != 8 && element != 16)
    stop("unsupported surface element size");
  // Divide before multiplying so an overflowing extent cannot pass this check.
  if (capacity / element / w / h < size_t(d)) stop("surface storage too small");
  auto& table = bindings();
  std::lock_guard<std::mutex> lock(table.mutex);
  if (!table.next) stop("surface handles exhausted");
  id_ = table.next++;
  table.views.emplace(id_, View{static_cast<unsigned char*>(data), kind, element, w, h, d});
}

Surface::~Surface() {
  auto& table = bindings();
  std::lock_guard<std::mutex> lock(table.mutex);
  table.views.erase(id_);
}

void surface::extent(cudaSurfaceObject_t object, unsigned& width, unsigned& height, unsigned& depth) {
  running_lane();
  auto& table = bindings();
  std::lock_guard<std::mutex> lock(table.mutex);
  auto it = table.views.find(object);
  if (it == table.views.end()) stop("invalid or expired surface object");
  const View& v = it->second;
  width = unsigned(v.width);
  switch (v.kind) {
    case cudaSurfaceType1D: height = 0, depth = 0; break;
    case cudaSurfaceType2D: height = unsigned(v.height), depth = 0; break;
    case cudaSurfaceType1DLayered: height = unsigned(v.depth), depth = 0; break;
    default: height = unsigned(v.height), depth = unsigned(v.depth); break;  // 3D, 2D layered and both cubemaps
  }
}

void surface::transfer(cudaSurfaceObject_t object, int kind, int x, int y, int z, cudaSurfaceBoundaryMode mode,
                       void* value, size_t bytes, bool write) {
  running_lane();
  if (!value) stop("null surface read destination");
  if (mode != cudaBoundaryModeZero && mode != cudaBoundaryModeClamp && mode != cudaBoundaryModeTrap)
    stop("unknown surface boundary mode");
  auto& table = bindings();
  std::lock_guard<std::mutex> lock(table.mutex);
  auto it = table.views.find(object);
  if (it == table.views.end()) stop("invalid or expired surface object");
  const View& v = it->second;
  if (kind != v.kind) stop("surface geometry mismatch");
  if (bytes != size_t(v.element)) stop("surface access size differs from element size");
  if (x % v.element) stop("misaligned surface byte offset");
  x /= v.element;
  // GB10 uses an unsigned 16-bit array index for layers and faces, before applying the boundary mode.
  if (kind != cudaSurfaceType3D) z = uint16_t(z);
  if (x < 0 || x >= v.width || y < 0 || y >= v.height || z < 0 || z >= v.depth) {
    if (mode == cudaBoundaryModeTrap) stop("surface boundary trap");
    if (mode == cudaBoundaryModeZero) {
      if (!write) memset(value, 0, bytes);
      return;
    }
    x = std::clamp(x, 0, v.width - 1);
    y = std::clamp(y, 0, v.height - 1);
    z = std::clamp(z, 0, v.depth - 1);
  }
  auto* address = v.data + ((size_t(z) * v.height + y) * v.width + x) * bytes;
  if (write) memcpy(address, value, bytes);
  else memcpy(value, address, bytes);
}
namespace {
// What cudaMallocArray with cudaArraySurfaceLoadStore takes on a GB10 (tests/surface_channel_format): 1, 2 or 4
// channels of one width, filled from x, of 8, 16 or 32 bits; signed or unsigned, and float from 16 bits on.
int format_bytes(const cudaChannelFormatDesc& f) {
  const int bits[4] = {f.x, f.y, f.z, f.w};
  int channels = 0;
  while (channels < 4 && bits[channels] != 0) ++channels;
  for (int i = channels; i < 4; ++i)
    if (bits[i] != 0) stop("invalid channel format for a surface");
  for (int i = 1; i < channels; ++i)
    if (bits[i] != f.x) stop("invalid channel format for a surface");
  const bool width_ok = f.x == 8 || f.x == 16 || f.x == 32;
  const bool kind_ok = f.f == cudaChannelFormatKindSigned || f.f == cudaChannelFormatKindUnsigned ||
                       (f.f == cudaChannelFormatKindFloat && f.x >= 16);
  if ((channels != 1 && channels != 2 && channels != 4) || !width_ok || !kind_ok) stop("invalid channel format for a surface");
  return channels * f.x / 8;
}
}  // namespace

Surface::Surface(const cudaChannelFormatDesc& format, int kind, void* data, size_t capacity, int w, int h, int d)
    : Surface(kind, data, capacity, format_bytes(format), w, h, d) {
  auto& table = bindings();
  std::lock_guard<std::mutex> lock(table.mutex);
  View& v = table.views.at(id_);
  v.has_format = true;
  v.format = format;
}

cudaChannelFormatDesc surface::format(cudaSurfaceObject_t object) {
  auto& table = bindings();
  std::lock_guard<std::mutex> lock(table.mutex);
  auto it = table.views.find(object);
  if (it == table.views.end()) stop("invalid or expired surface object");
  if (!it->second.has_format) stop("surface binding has no channel format");
  return it->second.format;
}
}  // namespace emu
