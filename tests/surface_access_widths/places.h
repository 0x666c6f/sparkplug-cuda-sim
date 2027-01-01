// What capture.cu and the emulator consumer share: the geometries, the element sizes, the places each form runs at and the bytes.
#ifndef SURFACE_ACCESS_WIDTHS_PLACES_H
#define SURFACE_ACCESS_WIDTHS_PLACES_H
struct Geometry { int kind, height, depth; bool layered, has_y, has_z; };
// cudaSurfaceType1D, 2D, 3D, 1DLayered, 2DLayered
static const Geometry kGeometries[5] = {{0x01, 1, 1, false, false, false}, {0x02, 3, 1, false, true, false}, {0x03, 3, 2, false, true, true},
                                        {0xF1, 1, 2, true, false, true},   {0xF2, 3, 2, true, true, true}};
// Every row has 64 bytes: 64 / element texels. An array of 8-bit, 16-bit, 32-bit, 2 x 32-bit or 4 x 32-bit unsigned texels.
constexpr int kRow = 64, kBytes = kRow * 3 * 2, kPlaces = 5;
inline bool element_ok(int e) { return e == 1 || e == 2 || e == 4 || e == 8 || e == 16; }
struct Place { int x, y, z; };
// 0 inside, 1 the first byte after the row, 2 one access before the row, 3 the row after the last, 4 the layer or slice after the last
inline bool place(const Geometry& g, int p, int size, Place& at) {
  at = {size, g.has_y ? 1 : 0, g.has_z ? 1 : 0};
  if (p == 1) at.x = kRow;
  if (p == 2) at.x = -size;
  if (p == 3) { if (!g.has_y) return false; at.y = g.height; }
  if (p == 4) { if (!g.has_z) return false; at.z = g.depth; }
  return true;
}
inline int bytes_of(const Geometry& g) { return kRow * g.height * g.depth; }
inline void fill(unsigned char* bytes, const Geometry& g) {
  for (int i = 0; i < bytes_of(g); i++) bytes[i] = (unsigned char)(i * 7 + 3);
}
inline unsigned long long fnv(const unsigned char* bytes, const Geometry& g) {
  unsigned long long h = 0xcbf29ce484222325ull;
  for (int i = 0; i < bytes_of(g); i++) h = (h ^ bytes[i]) * 0x100000001b3ull;
  return h;
}
// Which runs a form belongs to. "capture E" runs every plain form no wider than E bytes, and the forms with a cache
// operator too when E is 16; a wider form runs alone ("capture E FORM"), as a fault there would end the context.
inline bool in_batch(int element, int size, bool cached) { return size <= element && (!cached || element == 16); }
#endif
