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

template <class T>
T reduced(T old, T operand, surface::Reduction op) {
  switch (op) {
    case surface::kReduceAdd: return T(old + operand);  // the unsigned type wraps; T is signed only for min and max
    case surface::kReduceMin: return operand < old ? operand : old;
    case surface::kReduceMax: return operand > old ? operand : old;
    case surface::kReduceAnd: return T(old & operand);
    case surface::kReduceOr: return T(old | operand);
  }
  stop("unknown surface reduction");
}

template <class U, class S>
void reduce_at(unsigned char* address, surface::Reduction op, bool is_signed, unsigned long long operand) {
  U old;
  memcpy(&old, address, sizeof old);
  U result;
  if (is_signed && (op == surface::kReduceMin || op == surface::kReduceMax)) {
    S s_old, s_operand;
    const U u_operand = U(operand);
    memcpy(&s_old, &old, sizeof old);
    memcpy(&s_operand, &u_operand, sizeof u_operand);
    const S s = reduced<S>(s_old, s_operand, op);
    memcpy(&result, &s, sizeof result);
  } else {
    result = reduced<U>(old, U(operand), op);
  }
  memcpy(address, &result, sizeof result);
}
}  // namespace

void surface::reduce(cudaSurfaceObject_t object, int kind, int x, int y, int z, cudaSurfaceBoundaryMode mode, Reduction op,
                     bool is_signed, unsigned long long operand, size_t bytes) {
  running_lane();
  if (op < kReduceAdd || op > kReduceOr) stop("unknown surface reduction");
  if (mode != cudaBoundaryModeZero && mode != cudaBoundaryModeClamp && mode != cudaBoundaryModeTrap)
    stop("unknown surface boundary mode");
  if (bytes != 4 && bytes != 8) stop("surface reductions are 32 or 64 bits wide");
  if (bytes == 8 && (op == kReduceAnd || op == kReduceOr)) stop("64-bit surface and/or is not an sm_121a form");
  if (bytes == 4 && is_signed && op == kReduceAdd) is_signed = false;  // .s32 add is the same bits as .u32 add
  auto& table = bindings();
  std::lock_guard<std::mutex> lock(table.mutex);  // one reduction at a time: atomic against every surface access
  auto it = table.views.find(object);
  if (it == table.views.end()) stop("invalid or expired surface object");
  const View& v = it->second;
  if (kind != v.kind) stop("surface geometry mismatch");
  if (bytes != size_t(v.element)) stop("surface access size differs from element size");
  if (x % v.element) stop("misaligned surface byte offset");
  x /= v.element;
  if (x < 0 || x >= v.width || y < 0 || y >= v.height || z < 0 || z >= v.depth) {
    if (mode == cudaBoundaryModeTrap) stop("surface boundary trap");
    if (mode == cudaBoundaryModeZero) return;
    x = std::clamp(x, 0, v.width - 1);
    y = std::clamp(y, 0, v.height - 1);
    z = std::clamp(z, 0, v.depth - 1);
  }
  unsigned char* address = v.data + ((size_t(z) * v.height + y) * v.width + x) * bytes;
  if (bytes == 4) reduce_at<uint32_t, int32_t>(address, op, is_signed, operand);
  else reduce_at<uint64_t, int64_t>(address, op, is_signed, operand);
}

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
}  // namespace emu
