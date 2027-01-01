#include "surface.h"

#include <algorithm>
#include <mutex>
#include <unordered_map>

#include "cuda_emu.h"

namespace emu {
namespace {
struct View {
  unsigned char* data;
  int kind, element, width, height, depth;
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
  // On a GB10 an access of 1 to 16 bytes, narrower or wider than a texel, moves the bytes at byte x of the row: the
  // bounds are the bytes of the row, and Clamp takes the last whole access of it. 16 bytes on 1-byte texels fault there
  // (700 or 716) or read zeros, and rows that are no whole number of accesses were not measured: both stop.
  if (bytes != 1 && bytes != 2 && bytes != 4 && bytes != 8 && bytes != 16) stop("unsupported surface access size");
  if (bytes == 16 && v.element == 1) stop("surface access of 16 bytes on 1-byte texels");
  const int row = v.width * v.element;
  if (row % int(bytes)) stop("surface row is not a whole number of accesses");
  if (x % int(bytes)) stop("misaligned surface byte offset");
  // GB10 uses an unsigned 16-bit array index for layers and faces, before applying the boundary mode.
  if (kind != cudaSurfaceType3D) z = uint16_t(z);
  if (x < 0 || x > row - int(bytes) || y < 0 || y >= v.height || z < 0 || z >= v.depth) {
    if (mode == cudaBoundaryModeTrap) stop("surface boundary trap");
    if (mode == cudaBoundaryModeZero) {
      if (!write) memset(value, 0, bytes);
      return;
    }
    x = std::clamp(x, 0, row - int(bytes));
    y = std::clamp(y, 0, v.height - 1);
    z = std::clamp(z, 0, v.depth - 1);
  }
  auto* address = v.data + (size_t(z) * v.height + y) * row + x;
  if (write) memcpy(address, value, bytes);
  else memcpy(value, address, bytes);
}
}  // namespace emu
