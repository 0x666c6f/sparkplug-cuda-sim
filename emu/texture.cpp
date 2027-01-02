/* texture.cpp — CUDA arrays, texture objects and what a read of one gives. */
#include "texture.h"

#include <math.h>
#include <string.h>

#include <algorithm>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "approx_unit.h"
#include "arith.h"
#include "runtime_state.h"

namespace emu {
[[noreturn]] void stop(const char* what);
}

/* Texels that are 0 at first. The system gives a page of them when it is written, so a large array takes only what is used. */
struct ArrayBytes {
  std::unique_ptr<unsigned char, void (*)(void*)> at{nullptr, free};
  bool reserve(size_t bytes) {
    at.reset(static_cast<unsigned char*>(calloc(bytes, 1)));
    return bool(at);
  }
  unsigned char* data() const { return at.get(); }
};
struct cudaArray {
  cudaChannelFormatDesc desc;
  cudaExtent extent; // as the call gave it: a height of 0 is a 1D array
  unsigned flags;
  uint32_t channels, bits;
  ArrayBytes bytes;
  bool of_mipmap = false;

  size_t texel() const { return channels * (bits / 8); }
  uint32_t width() const { return uint32_t(extent.width); }
  uint32_t height() const { return uint32_t(std::max<size_t>(extent.height, 1)); }
  uint32_t depth() const { return uint32_t(std::max<size_t>(extent.depth, 1)); }
};
struct cudaMipmappedArray {
  std::vector<std::unique_ptr<cudaArray>> levels;
};

namespace emu {
namespace {

/* ---- formats ------------------------------------------------------------------------------------------- */

enum class Class { F32, F16, Unorm, Snorm, Raw, RawSigned };

struct Format {
  uint32_t channels = 0, bits = 0;
  Class kind = Class::Raw;
  bool packed = false; // 10, 10, 10 and 2 bits of a word
};
/* The bits of channel c of a texel. */
uint32_t width_of(const Format& f, uint32_t c) { return f.packed ? (c < 3 ? 10 : 2) : f.bits; }
bool format_of(const cudaChannelFormatDesc& d, uint32_t* channels, uint32_t* bits) {
  const int n[4] = {d.x, d.y, d.z, d.w};
  *channels = 0;
  while (*channels < 4 && n[*channels] > 0) ++*channels;
  for (uint32_t i = *channels; i < 4; i++)
    if (n[i]) return false;
  for (uint32_t i = 1; i < *channels; i++)
    if (n[i] != n[0]) return false;
  *bits = uint32_t(n[0]);
  if (*channels == 0 || *channels == 3 || (n[0] != 8 && n[0] != 16 && n[0] != 32)) return false;
  return d.f == cudaChannelFormatKindFloat ? n[0] != 8 : d.f == cudaChannelFormatKindSigned || d.f == cudaChannelFormatKindUnsigned;
}
/* The kinds of CUDA beyond integers and floats. Each takes only the channels that cudaCreateChannelDesc<kind>() gives it; others are no format.
 *  Normalized: 8 or 16 bits, signed or not, 1, 2 or 4 channels: read as normalized floats, and only from arrays.
 *  Packed:     10, 10, 10 and 2 bits of a word: read as floats in element mode, from any memory.
 *  Compressed: blocks of BC1 to BC7. BC6H is read as half floats, the others as normalized floats.
 *  Video:      NV12 and the packed, semi-planar and planar ones: no texture reads them, nor any array. */
enum class Family { None, Plain, Normalized, Packed, Compressed, Video };
Family family_of(const cudaChannelFormatDesc& d, uint32_t* channels, uint32_t* bits, bool* sign) {
  *sign = d.f == cudaChannelFormatKindSigned;
  if (unsigned(d.f) <= cudaChannelFormatKindFloat) return format_of(d, channels, bits) ? Family::Plain : Family::None;
  const int f = int(d.f);
  cudaChannelFormatDesc own = {0, 0, 0, 0, d.f};
  Family family = Family::None;
  if (f >= cudaChannelFormatKindUnsignedNormalized8X1 && f <= cudaChannelFormatKindSignedNormalized16X4) {
    const int i = (f - cudaChannelFormatKindUnsignedNormalized8X1) % 6, b = i < 3 ? 8 : 16, n = 1 << (i % 3);
    own = {b, n > 1 ? b : 0, n > 2 ? b : 0, n > 2 ? b : 0, d.f};
    *channels = uint32_t(n), *bits = uint32_t(b), *sign = f >= cudaChannelFormatKindSignedNormalized8X1, family = Family::Normalized;
  } else if (f == cudaChannelFormatKindUnsignedNormalized1010102) {
    own = {10, 10, 10, 2, d.f};
    *channels = 1, *bits = 32, family = Family::Packed; // as a word in memory
  } else if (f >= cudaChannelFormatKindUnsignedBlockCompressed1 && f <= cudaChannelFormatKindUnsignedBlockCompressed7SRGB) {
    static const int kChannels[] = {4, 4, 4, 4, 4, 4, 1, 1, 2, 2, 3, 3, 4, 4};
    const int n = kChannels[f - cudaChannelFormatKindUnsignedBlockCompressed1], b = n == 3 ? 16 : 8;
    own = {b, n > 1 ? b : 0, n > 2 ? b : 0, n > 3 ? b : 0, d.f};
    family = Family::Compressed;
  } else if (f == cudaChannelFormatKindNV12 || (f >= cudaChannelFormatKindUnsigned8Packed422 && f <= cudaChannelFormatKindUnsigned16Planar444)) {
    const int b = f >= cudaChannelFormatKindUnsigned8SemiPlanar420 && f % 2 ? 16 : 8;
    own = {b, b, b, f == cudaChannelFormatKindUnsigned8Packed422 || f == cudaChannelFormatKindUnsigned8Packed444 ? b : 0, d.f};
    family = Family::Video;
  }
  return own.x == d.x && own.y == d.y && own.z == d.z && own.w == d.w ? family : Family::None;
}

/* ---- the objects --------------------------------------------------------------------------------------- */

struct Level {
  const unsigned char* bytes;
  uint32_t width, height, depth;
  size_t row, slice;
  int digits = 21, deep_digits = 21; // that a normalised coordinate keeps after the point: in x and y, and in the depth
};
struct Texture {
  cudaResourceDesc resource;
  cudaTextureDesc desc;
  cudaResourceViewDesc view = {}; // zeros without one
  Format format;
  unsigned flags = 0;
  bool line = false, volume = false; // an array without a height, an array with a depth that is no layers
  bool plain = false;                // a line or a plane without layers, levels and gather: only these may have a side over 32,768
  bool several = false;              // an array with more than one mipmap level, also where a view has only one of them
  std::vector<Level> levels;
  Level whole = {};    // the first level of the array, also where a view starts at a later one: derivatives count in its texels
  int32_t skipped = 0; // the levels before the first one of the view, in 1/256
  uint32_t border[4]; // in the bits of the format
};
std::mutex lock;
std::unordered_map<cudaTextureObject_t, std::shared_ptr<const Texture>> objects;
cudaTextureObject_t next_object = 1;

std::shared_ptr<const Texture> find(cudaTextureObject_t object) {
  const std::lock_guard<std::mutex> hold(lock);
  const auto it = objects.find(object);
  return it == objects.end() ? nullptr : it->second;
}

/* ---- from a number to the bits of a texel, for borders --------------------------------------------------- */

uint32_t half_toward_zero(float f) {
  const uint32_t u = bits<uint32_t>(f), sign = u >> 16 & 0x8000u, a = u & 0x7FFFFFFFu;
  if (a > 0x7F800000u) return sign | 0x7E00u;
  if (a == 0x7F800000u) return sign | 0x7C00u;
  if (a >= 0x47800000u) return sign | 0x7BFFu;
  if (a >= 0x38800000u) return sign | ((a - 0x38000000u) >> 13);
  const uint32_t e = a >> 23;
  return e < 102 ? sign : sign | (((a & 0x7FFFFFu) | 0x800000u) >> (126 - e));
}
uint32_t srgb_code(float v) { // the nearest
  const double x = v != v ? 0 : std::min(std::max(double(v), 0.0), 1.0);
  return uint32_t(floor((x <= 0.0031308 ? x * 12.92 : 1.055 * pow(x, 1 / 2.4) - 0.055) * 255 + 0.5));
}
uint32_t border_bits(const Format& f, float v) {
  const uint32_t u = bits<uint32_t>(v), mask = f.bits == 32 ? ~0u : (1u << f.bits) - 1;
  if (f.kind == Class::F16) return half_toward_zero(v);
  if (f.kind == Class::Unorm || f.kind == Class::Snorm) {
    // |v|·(2^n - 1) as |v|·2^n, cut to sixteenths, less |v|; then to the nearest whole number, a tie down
    const double low = f.kind == Class::Unorm ? 0 : -1, one = f.kind == Class::Unorm ? mask + 1.0 : (mask >> 1) + 1.0;
    const double x = v != v ? 0 : std::min(std::max(double(v), low), 1.0), a = fabs(x);
    const int32_t whole = int32_t(ceil(floor(a * one * 16) / 16 - a - 0.5));
    return uint32_t(x < 0 ? -whole : whole) & mask;
  }
  return u & mask;
}

/* ---- where a coordinate lands ---------------------------------------------------------------------------- */

constexpr int32_t kBorder = -1;
struct Axis {
  int32_t at[2];   // the two texels, or kBorder
  uint32_t weight; // of the second, in 1/256
};
int32_t texel_index(int64_t i, int64_t n, cudaTextureAddressMode mode) {
  switch (mode) {
    case cudaAddressModeWrap: return int32_t((i % n + n) % n);
    case cudaAddressModeMirror: {
      const int64_t j = (i % (2 * n) + 2 * n) % (2 * n);
      return int32_t(j < n ? j : 2 * n - 1 - j);
    }
    case cudaAddressModeBorder: return i < 0 || i >= n ? kBorder : int32_t(i);
    default: return int32_t(std::min(std::max<int64_t>(i, 0), n - 1));
  }
}
/* The two texels around a place, which is in units of 2^-fraction texels from the left edge of the first one. */
int64_t floor_div(int64_t a, int bits) { return a >> bits; }
struct Place {
  int64_t i;  // the first texel, maybe outside
  uint32_t k; // the weight of the one after it, in 1/256
};
Place place_of(int64_t q, int fraction, bool linear) {
  if (!linear) return {floor_div(q, fraction), 0};
  const int64_t t = floor_div(q * 256 - (int64_t(128) << fraction) + (int64_t(1) << (fraction - 1)), fraction);
  return {floor_div(t, 8), uint32_t(t & 255)};
}
Axis axis_of(Place p, uint32_t n, cudaTextureAddressMode mode) {
  if (mode == cudaAddressModeClamp && (p.i < 0 || p.i >= int64_t(n) - 1)) p.k = 0; // both are the texel at the edge
  return {{texel_index(p.i, n, mode), texel_index(p.i + 1, n, mode)}, p.k};
}
/* A normalised coordinate on a side of n texels, in units of 2^-digits texels. It is first cut down to that many bits after the point. */
int64_t on_line(double x, uint32_t n, cudaTextureAddressMode mode, int digits) {
  double v = x != x || fabs(x) < 0x1p-126 ? 0 : x;
  if (mode == cudaAddressModeWrap || mode == cudaAddressModeMirror) v = isinf(x) ? 0 : fmod(v, 2.0);
  return int64_t(floor(ldexp(std::min(std::max(v, -16.0), 16.0), digits))) * n;
}
/* A coordinate in texels, in units of 2^-digits. */
int64_t in_units(double x, int digits) {
  const double v = x != x || fabs(x) < 0x1p-126 ? 0 : std::min(std::max(x, -0x1p20), 0x1p20);
  return int64_t(floor(ldexp(v, digits)));
}
/* Without a filter only the whole part of x counts. An offset moves the texels of this level, before the address mode. */
Axis place(double x, uint32_t n, cudaTextureAddressMode mode, bool normalized, bool linear, int digits, int32_t offset) {
  const auto axis_of = [offset](Place p, uint32_t n, cudaTextureAddressMode mode) { return emu::axis_of({p.i + offset, p.k}, n, mode); };
  if (normalized) return axis_of(place_of(on_line(x, n, mode, digits), digits, linear), n, mode);
  const double v = x != x || fabs(x) < 0x1p-126 ? 0 : std::min(std::max(x, -0x1p20), 0x1p20);
  if (!linear) return axis_of({int64_t(floor(v)), 0}, n, mode);
  const int64_t t = int64_t(floor(v * 256 - 127.5));
  return axis_of({floor_div(t, 8), uint32_t(t & 255)}, n, mode);
}

/* ---- blending -------------------------------------------------------------------------------------------- */

struct Sample {
  const Level* level;
  int32_t x, y, z; // kBorder in one of them: the border
  uint32_t weight; // in 1/256
  bool there;      // a weight of zero may be a rounded one: a NaN or an infinity shows all the same, and a number makes a negative zero positive
};
/* A read with several samples has weights in 1/1024, two digits more than others. Then a group is a sample. */
constexpr int kDigits = 8, kDigitsOfMany = 10;
/* Four texels that are blended together; the sums of two and more groups are added after that. */
struct Group {
  Sample at[4];
  int missing = -1; // at a corner of a seamless cubemap: the texel that no face has
};

/* The colors of four channels, or the first of one or two. */
bool srgb(const Texture& t, uint32_t c) { return t.desc.sRGB && (c == 0 || (c < 3 && t.format.channels == 4)) && t.format.bits == 8 && t.format.kind == Class::Unorm; }
uint32_t raw_channel(const Texture& t, const Sample& s, uint32_t c) {
  if (s.x == kBorder || s.y == kBorder || s.z == kBorder) return t.border[c];
  const unsigned char* texel = s.level->bytes + s.z * s.level->slice + s.y * s.level->row;
  uint32_t v = 0;
  if (t.format.packed) { // widened to 16 bits by repeating them, as the border is kept
    memcpy(&v, texel + s.x * size_t(4), 4);
    v = v >> (10 * c) & ((1u << width_of(t.format, c)) - 1);
    return c < 3 ? v << 6 | v >> 4 : v * 0x5555u;
  }
  const size_t size = t.format.bits / 8;
  memcpy(&v, texel + (s.x * size_t(t.format.channels) + c) * size, size);
  return v;
}
uint32_t half_to_float_bits(uint32_t h) {
  const uint32_t sign = (h & 0x8000u) << 16, e = h >> 10 & 31u, m = h & 1023u;
  if (e == 31) return sign | 0x7F800000u | m << 13;
  if (e) return sign | (e + 112) << 23 | m << 13;
  return sign | bits<uint32_t>(float(m) * 0x1p-24f);
}
/* What a sRGB code gives: the curve with seven bits after the leading one, as the texture unit has it. */
uint32_t linear_from_srgb(uint32_t code);
/* The last codes below some powers of two are stored with the exponent of the next one. It shows when a filter cuts the others to it. */
int below_a_binade(uint32_t code) {
  static constexpr struct { uint8_t first, last; } k[] = {{32, 33}, {48, 49}, {64, 70}, {96, 98}, {136, 136}, {184, 187}, {248, 254}};
  for (const auto& run : k)
    if (code >= run.first && code <= run.last) return 1;
  return 0;
}

uint32_t point_value(const Texture& t, uint32_t raw, uint32_t c) {
  const uint32_t n = t.format.bits;
  // Of 10, 10, 10 and 2 bits the first three are cut back to 10 bits, also those of the border; the last is read in 16 bits.
  if (t.format.packed) return bits<uint32_t>(float(c < 3 ? (raw >> 6) / 1023.0 : raw / 65535.0));
  if (srgb(t, c)) return linear_from_srgb(raw);
  switch (t.format.kind) {
    case Class::F16: return half_to_float_bits(raw);
    case Class::Unorm: return bits<uint32_t>(float(raw / double((1u << n) - 1)));
    case Class::Snorm: {
      const int32_t s = int32_t(raw << (32 - n)) >> (32 - n), top = (1 << (n - 1)) - 1;
      return bits<uint32_t>(float(std::max(s, -top) / double(top)));
    }
    case Class::RawSigned: return uint32_t(int32_t(raw << (32 - n)) >> (32 - n));
    default: return raw;
  }
}

/* v·2^e to `digits` bits, a tie away from zero, no bit below 2^lowest. */
struct Rounded {
  uint64_t m;
  int e;
};
Rounded round_away(uint64_t v, int e, int digits, int lowest) {
  const int width = v ? 64 - __builtin_clzll(v) : 0;
  const int cut = std::max(width - digits, lowest - e);
  if (cut > 0) {
    v = cut > 62 ? 0 : (v + (uint64_t(1) << (cut - 1))) >> cut;
    e += cut;
  }
  return {v, e};
}
/* The blend of floating-point texels. In each group the texels with a weight are cut, toward zero, four bits below the last bit of the
 * one with the largest exponent. The sums of a group are exact, and the result is rounded once: to FP32, or to 11 digits for
 * FP16 and sRGB texels. */
uint32_t blend_float(const Texture& t, const std::vector<Group>& groups, uint32_t c, int digits) {
  const bool half = t.format.kind == Class::F16, curve = srgb(t, c);
  const int guard = curve ? 0 : 4, bias = curve ? 134 : half ? 137 : 150; // the biased exponent of a texel whose last digit is 1
  bool nan = false, plus = false, minus = false, negative = true;
  constexpr int none = -10000;
  constexpr size_t kMost = 32; // 16 samples in each of two levels
  if (groups.size() > kMost) stop("a texture read with more samples than there are");
  int64_t sum[kMost] = {};
  int exponent[kMost];
  std::fill(exponent, exponent + kMost, none);
  for (size_t n = 0; n < groups.size(); n++) {
    const Group& g = groups[n];
    int64_t m[4];
    int e[4], top = none;
    for (int i = 0; i < 4; i++) {
      m[i] = 0, e[i] = none;
      if (!g.at[i].there) continue;
      uint32_t raw = raw_channel(t, g.at[i], c);
      if (curve) {
        const int next = below_a_binade(raw);
        raw = linear_from_srgb(raw);
        if (!raw || !g.at[i].weight) continue;
        m[i] = (int64_t(raw >> 16 & 0x7Fu) | 0x80) >> next, e[i] = int(raw >> 23) - bias + next;
        top = std::max(top, e[i]);
        continue;
      }
      const uint32_t exp = half ? raw >> 10 & 31u : raw >> 23 & 255u;
      const uint32_t frac = half ? raw & 1023u : raw & 0x7FFFFFu, sign = half ? raw >> 15 : raw >> 31;
      negative &= sign;
      if (exp == (half ? 31u : 255u)) {
        (frac ? nan : sign ? minus : plus) = true;
        continue;
      }
      if (!g.at[i].weight) {
        if (exp || (half && frac)) negative = false; // a number times zero is a positive zero
        continue;
      }
      if (!exp && (!half || !frac)) continue; // FP32 has no subnormals here
      m[i] = half ? (exp ? frac | 1024u : frac) : frac | 0x800000u;
      if (sign) m[i] = -m[i];
      e[i] = half ? (exp ? int(exp) : 1) - 25 : int(exp) - 150;
      top = std::max(top, e[i]);
    }
    if (top == none) continue;
    int64_t s = 0;
    for (int i = 0; i < 4; i++) {
      if (!m[i]) continue;
      const int cut = top - guard - e[i];
      const int64_t a = cut <= 0 ? (m[i] < 0 ? -m[i] : m[i]) << -cut : cut > 62 ? 0 : (m[i] < 0 ? -m[i] : m[i]) >> cut;
      s += (m[i] < 0 ? -a : a) * g.at[i].weight;
    }
    sum[n] = s, exponent[n] = top - guard - digits;
  }
  if (nan || (plus && minus)) return half ? 0x7FFFE000u : 0x7FFFFFFFu;
  if (plus || minus) return plus ? 0x7F800000u : 0xFF800000u;
  /* The groups are added in digits of base 16, two at a time: the two planes of a volume, then those of the next level. The last digit kept is 35
   * bits below the first power of 16 at or below the largest texel so far (of its biased exponent), and what is shifted to it is rounded down, as
   * two's complement is. A group that cancels to zero counts with its largest texel all the same.
   * Several samples of texels of up to four bytes are added four at a time, but not across levels. Of sRGB texels no digit under 2^-22 is kept then. */
  const auto shifted = [](int64_t v, int down) { return down >= 0 ? v >> std::min(down, 63) : v * (int64_t(1) << -down); };
  int64_t total = 0;
  int unit = none;
  const bool fours = t.format.channels * t.format.bits <= 32 && digits == kDigitsOfMany;
  for (size_t first = 0, end; first < groups.size(); first = end) {
    end = std::min<size_t>(first + (fours ? 4 : 2), groups.size());
    while (fours && groups[end - 1].at[0].level != groups[first].at[0].level) end--;
    int next = unit;
    for (size_t i = first; i < end; i++)
      if (exponent[i] != none) next = std::max(next, ((exponent[i] + guard + digits + bias) & ~3) - 127 - (curve ? 15 : half ? 22 : 35));
    if (fours && curve) next = std::max(next, -22);
    total = shifted(total, next - unit), unit = next;
    for (size_t i = first; i < end; i++)
      if (exponent[i] != none) total += shifted(sum[i], unit - exponent[i]);
  }
  if (total == 0) return negative && !curve ? 0x80000000u : 0;
  const uint32_t sign = total < 0 ? 0x80000000u : 0;
  const Rounded r = round_away(uint64_t(total < 0 ? -total : total), unit, half || curve ? 11 : 24, half || curve ? -24 : -149);
  const double v = ldexp(double(r.m), r.e);
  if (half && v >= 65536.0) return sign | 0x7F800000u;
  if (!half && v < 0x1p-126) return sign;
  return sign | bits<uint32_t>(float(v)); // over the largest number: infinity
}
bool whole_number(const Texture& t) { return t.format.kind == Class::Raw || t.format.kind == Class::RawSigned; }
/* Normalised integers are blended as they are. The sum has the digits of the weights more: rounded to 16 bits, a tie up, it is the result. Eight-bit
 * texels are widened to 16 bits, the unsigned ones before the blend and the signed ones after it. */
uint32_t blend_fixed(const Texture& t, const std::vector<Group>& groups, uint32_t c, int digits) {
  int64_t sum = 0;
  const uint32_t n = t.format.bits;
  const bool sign = t.format.kind == Class::Snorm || t.format.kind == Class::RawSigned, whole = whole_number(t);
  for (const Group& g : groups)
    for (const Sample& s : g.at) {
      if (!s.weight) continue;
      const uint32_t raw = raw_channel(t, s, c);
      if (t.format.packed) { // 16 bits already
        sum += int64_t(s.weight) * int64_t(raw);
        continue;
      }
      sum += int64_t(s.weight) * (sign ? int64_t(int32_t(raw << (32 - n)) >> (32 - n)) : int64_t(n == 8 && !whole ? raw * 257 : raw));
    }
  if (whole) return uint32_t((sum + (n == 32 ? 0 : 128)) >> 8); // between two mipmap levels
  if (sign && n == 8)
    sum = (sum * 129 + (sum >> (digits + 4)) * (1 << (digits - 4)) + (1 << (digits - 2))) >> (digits - 1);
  else
    sum = (sum + (1 << (digits - 1))) >> digits;
  const double top = sign ? 32767 : 65535;
  return bits<uint32_t>(float(std::max(double(sum), -top) / top));
}

uint32_t blend(const Texture& t, const std::vector<Group>& groups, uint32_t c, int digits = kDigits) {
  return t.format.kind == Class::F32 || t.format.kind == Class::F16 || srgb(t, c) ? blend_float(t, groups, c, digits) : blend_fixed(t, groups, c, digits);
}

/* The four weights of a group with the share `whole` of 256, x inside y. The products are rounded so that the parts keep their sum. */
void share(uint32_t whole, uint32_t kx, uint32_t ky, uint32_t out[4]) {
  const uint32_t x1 = (whole * kx + 128) >> 8, x0 = whole - x1;
  const uint32_t y1 = (x1 * ky + 128) >> 8, y0 = (x0 * ky + 127) >> 8;
  out[0] = x0 - y0, out[1] = x1 - y1, out[2] = y0, out[3] = y1;
}
Group plane(const Level& l, const Axis& x, const Axis& y, int32_t z, uint32_t whole) {
  uint32_t w[4];
  share(whole, x.weight, y.weight, w);
  Group g;
  for (int i = 0; i < 4; i++) g.at[i] = {&l, x.at[i & 1], y.at[i >> 1], z, w[i], whole && (!(i & 1) || x.weight) && (!(i >> 1) || y.weight)};
  return g;
}

} // namespace

#include "texture_tables.inc"

/* ---- a read ------------------------------------------------------------------------------------------------ */

namespace {

/* ---- cubemaps ------------------------------------------------------------------------------------------------ */

/* A direction on the cube: divided by its largest part the way the compiled function does it, with the approximate reciprocal of the GB10. */
struct OnCube {
  int face;    // +x, -x, +y, -y, +z, -z
  float s, t;  // the place on the face, from -1 to 1
  float at[3]; // the direction with a largest part of 1
};
OnCube on_cube(const float at[3]) {
  const auto larger = [](float a, float b) { return a != a ? b : b != b || a > b ? a : b; };
  const float r = bits<float>(approx_unit::rcp(bits<uint32_t>(larger(fabsf(at[2]), larger(fabsf(at[0]), fabsf(at[1]))))));
  float v[3], a[3];
  for (int i = 0; i < 3; i++) {
    v[i] = at[i] * r;
    if (fabsf(v[i]) < 0x1p-126f) v[i] = 0;
    a[i] = v[i] != v[i] ? -1 : fabsf(v[i]); // NaN is below all others here, and 0 as a place
    if (v[i] != v[i]) v[i] = 0;
  }
  const float x = v[0], y = v[1], z = v[2];
  if (a[2] >= a[0] && a[2] >= a[1]) return z < 0 ? OnCube{5, -x, -y, {x, y, z}} : OnCube{4, x, -y, {x, y, z}};
  if (a[1] >= a[0]) return y < 0 ? OnCube{3, x, -z, {x, y, z}} : OnCube{2, x, z, {x, y, z}};
  return x < 0 ? OnCube{1, z, -y, {x, y, z}} : OnCube{0, -z, -y, {x, y, z}};
}
/* (s + 1) / 2 of the way over a side of a level, cut as a normalised coordinate is, in units of 2^-digits texels. */
int64_t along_side(float s, const Level& l) {
  const double v = std::min(std::max(double(s), -16.0), 16.0);
  return (int64_t(floor(ldexp(v, l.digits - 1))) + (int64_t(1) << (l.digits - 1))) * l.width;
}
Place on_side(float s, const Level& l, bool linear) { return place_of(along_side(s, l), l.digits, linear); }
/* The texel at x, y of a face, which may lie beyond one edge: then it is on the next face, which lies flat beside this one. */
struct FaceTexel {
  int32_t face, x, y;
};
FaceTexel over_edge(int face, int32_t x, int32_t y, int32_t n) {
  if (x >= 0 && x < n && y >= 0 && y < n) return {face, x, y};
  const int32_t s = std::min(std::max(2 * x + 1 - n, -n), n), t = std::min(std::max(2 * y + 1 - n, -n), n); // -n and n are the edges
  const int32_t past = std::max({-1 - x, x - n, -1 - y, y - n}), in = n - 1 - 2 * past; // the middle of a row of the next face: the last, or one further in
  int32_t v[3];
  switch (face) {
    case 0: v[0] = in, v[1] = -t, v[2] = -s; break;
    case 1: v[0] = -in, v[1] = -t, v[2] = s; break;
    case 2: v[0] = s, v[1] = in, v[2] = t; break;
    case 3: v[0] = s, v[1] = -in, v[2] = -t; break;
    case 4: v[0] = s, v[1] = -t, v[2] = in; break;
    default: v[0] = -s, v[1] = -t, v[2] = -in;
  }
  const int d = abs(v[0]) == n ? 0 : abs(v[1]) == n ? 1 : 2;
  const int next = 2 * d + (v[d] < 0);
  int32_t a, b;
  switch (next) {
    case 0: a = -v[2], b = -v[1]; break;
    case 1: a = v[2], b = -v[1]; break;
    case 2: a = v[0], b = v[2]; break;
    case 3: a = v[0], b = -v[2]; break;
    case 4: a = v[0], b = -v[1]; break;
    default: a = -v[0], b = -v[1];
  }
  return {next, (a + n - 1) / 2, (b + n - 1) / 2};
}
/* Four texels across the edges of a cube. At a corner only three faces meet: the weight of the missing texel goes to the others in three equal parts,
 * and what is left over by one to the opposite texel, by two to the other two. A NaN or an infinity in one of these three shows, whatever its weight.
 * One of several samples may be further out. If it has a texel in a corner, it is first moved back until it is beside it; at the end of a side it then
 * has a weight of 255/256. */
Group seamless_plane(const Level& l, Place x, Place y, int face, int32_t layer, uint32_t whole) {
  const int32_t n = int32_t(l.width);
  const auto out = [n](int64_t v) { return v < 0 || v >= n; };
  if ((out(x.i) || out(x.i + 1)) && (out(y.i) || out(y.i + 1)))
    for (Place* const p : {&x, &y}) {
      if (p->i < -1) *p = {-1, 0};
      if (p->i >= n) *p = {n - 1, 255};
    }
  for (Place* const p : {&x, &y}) { // the next face ends too, and what is beyond it is its last texel
    if (p->i < -n) *p = {-n, 0};
    if (p->i >= 2 * n - 1) *p = {2 * n - 1, 0};
  }
  uint32_t w[4];
  share(whole, x.k, y.k, w);
  Group g;
  int missing = -1;
  for (int i = 0; i < 4; i++) {
    const int32_t a = int32_t(x.i) + (i & 1), b = int32_t(y.i) + (i >> 1);
    const bool there = whole && (!(i & 1) || x.k) && (!(i >> 1) || y.k);
    if (out(a) && out(b)) {
      missing = i;
      g.at[i] = {&l, 0, 0, 0, 0, false};
      continue;
    }
    const FaceTexel at = over_edge(face, a, b, n);
    g.at[i] = {&l, at.x, at.y, layer * 6 + at.face, w[i], there};
  }
  g.missing = missing;
  if (missing >= 0) {
    const uint32_t beside = (w[missing] + 1) / 3;
    for (int i = 0; i < 4; i++)
      if (i != missing) g.at[i].weight += i == 3 - missing ? w[missing] - 2 * beside : beside, g.at[i].there = whole > 0;
  }
  return g;
}

/* ---- which mipmap level -------------------------------------------------------------------------------------- */

/* The unit works with ten digits. x·2^-u to a whole number, the rest cut or rounded; `unit` is 2^-digits of the leading bit of `of`. */
double unit(double of, int digits) { return of > 0 ? ldexp(1.0, ilogb(of) - digits) : 1.0; }
double cut_to(double x, double u) { return floor(x / u) * u; }
double round_to(double x, double u) { return floor(x / u + 0.5) * u; }
double cut10(double x) { return cut_to(x, unit(x, 9)); }

/* |a + b| as the unit adds: the smaller one is cut one digit below the last of the larger one, and the sum is cut. */
double sum_of(double a, double b, int digits) {
  const double large = std::max(fabs(a), fabs(b)), small = cut_to(std::min(fabs(a), fabs(b)), unit(large, digits));
  const double sum = (a < 0) == (b < 0) ? large + small : large - small;
  return cut_to(sum, unit(sum, digits - 1));
}
double sum10(double a, double b) { return sum_of(a, b, 10); }
double move24(double to, double from) {
  if (isinf(to) || isinf(from)) return to == from ? 0 : isinf(to) ? to : -from;
  return to < from ? -sum_of(to, -from, 24) : sum_of(to, -from, 24);
}
/* Ten digits times ten digits. The multiplier leaves out what is below an eighth of the last place of a, row by row, and adds seven eighths before
 * it cuts the product to ten digits. */
double times10(double a, double b) {
  if (a == 0 || b == 0) return 0;
  const int ea = ilogb(a) - 9, eb = ilogb(b) - 9;
  const uint32_t m = uint32_t(ldexp(fabs(a), -ea)), n = uint32_t(ldexp(fabs(b), -eb));
  uint32_t eighths = 7;
  for (int i = 0; i < 10; i++)
    if (n >> i & 1u) eighths += m << i >> 6;
  const double p = cut10(ldexp(eighths, ea + eb + 9 - 3));
  return (a < 0) != (b < 0) ? -p : p;
}
/* A derivative in texels of a side. */
double scaled10(double d, uint32_t side) {
  const double a = d != d || fabs(d) < 0x1p-126 ? 0 : std::min(fabs(d), 0x1p100);
  return times10(d < 0 ? -a : a, side);
}
/* A length: the largest part, 11/32 of the middle one and 1/4 of the smallest. */
struct Vector {
  double at[3];
};
void sort_parts(double v[3]) { // the largest first
  if (v[0] < v[1]) std::swap(v[0], v[1]);
  if (v[1] < v[2]) std::swap(v[1], v[2]);
  if (v[0] < v[1]) std::swap(v[0], v[1]);
}
double length10(const Vector& of) {
  double v[3] = {fabs(of.at[0]), fabs(of.at[1]), fabs(of.at[2])};
  sort_parts(v);
  const double middle = round_to(v[1] * 11 / 32, unit(v[1], 11));
  return v[0] + middle + cut_to(v[2] / 4, unit(middle, 9));
}
/* 11/16 of the length of a + b or a - b. */
double both10(const Vector& a, const Vector& b, int sign) {
  double v[3];
  for (int i = 0; i < 3; i++) v[i] = sum10(a.at[i], sign * b.at[i]);
  sort_parts(v);
  const double large = cut10(round_to(v[0] * 11 / 16, unit(v[0], 10))), middle = round_to(v[1] * 121 / 512, unit(v[1], 12));
  return large + middle + cut_to(round_to(v[2] * 11 / 64, unit(v[2], 12)), unit(middle, 9));
}
/* 256 log2, by the table of the levels. */
constexpr int32_t kNoLevel = -(1 << 24), kLastLevel = 1 << 24;
int32_t in_levels(double v) {
  if (!(v > 0)) return kNoLevel;
  const int e = ilogb(v);
  return e * 256 + kLog2[int(ldexp(v, 8 - e)) - 256];
}
/* The level for two derivatives in texels, in 1/256: the longest of both and, on one plane, of 11/16 of their sum and of their difference. */
int32_t level_of(const Vector& a, const Vector& b, bool one_plane = true) {
  double longest = std::max(length10(a), length10(b));
  if (one_plane) longest = std::max({longest, both10(a, b, 1), both10(a, b, -1)});
  return in_levels(longest);
}
/* tex3DGrad and the gradients of cubemaps are no instruction: the driver reads at at, at + dx and at + dy, and the unit takes the
 * differences of these three places. So a derivative has the rounding of the sum in it. */
void three_places(const TextureRead& r, float at[3][3]) {
  for (int i = 0; i < 3; i++) at[0][i] = r.at[i], at[1][i] = r.at[i] + r.dx[i], at[2][i] = r.at[i] + r.dy[i];
}
int32_t level_in_volume(const Level& l, const TextureRead& r) {
  const uint32_t side[3] = {l.width, l.height, l.depth};
  float at[3][3];
  three_places(r, at);
  Vector d[2];
  for (int i = 0; i < 3; i++) {
    for (auto& place : at) {
      if (fabsf(place[i]) >= 0x1p97f) return kLastLevel;
      if (place[i] != place[i]) place[i] = 0;
    }
    for (int k = 0; k < 2; k++) d[k].at[i] = scaled10(move24(at[k + 1][i], at[0][i]), side[i]);
  }
  return level_of(d[0], d[1]);
}
/* The three places are on faces. The next face lies flat beside the first one, and the move is summed from the part up to the edge and
 * the part after it. The opposite face is a whole cube away, and that is the third part of the move. */
int32_t level_on_cube(const Level& l, const TextureRead& r) {
  float at[3][3];
  three_places(r, at);
  const OnCube from = on_cube(at[0]);
  const int d = from.face / 2, sign = from.face & 1 ? -1 : 1;
  Vector move[2];
  bool one_face = true;
  for (int k = 0; k < 2; k++) {
    const OnCube to = on_cube(at[k + 1]);
    const int e = to.face / 2, beyond = to.face & 1 ? -1 : 1;
    int part = 0;
    for (int i = 0; i < 3; i++) {
      if (i == d) continue;
      const double first = move24(i == e && e != d ? beyond : to.at[i], from.at[i]);
      const double second = i == e && e != d ? beyond * move24(1, sign * to.at[d]) : 0;
      const double a = scaled10(first / 2, l.width), b = scaled10(second / 2, l.width);
      move[k].at[part++] = second == 0 ? a : first + second < 0 ? -sum10(a, b) : sum10(a, b);
    }
    move[k].at[2] = e == d && to.face != from.face ? l.width : 0;
    one_face &= to.face == from.face;
  }
  return level_of(move[0], move[1], one_face);
}
int32_t in_256ths(float level) { // cut toward zero; NaN is 0
  if (level != level) return 0;
  return int32_t(std::min(std::max(level, -65536.0f), 65536.0f) * 256.0f);
}
/* A level with the bias of the texture object, in 1/256. With maxAnisotropy from 2 on and a linear filter between levels, CUDA makes the
 * step from one level to the next steeper (3/2, 7/4 or 2 times), unless disableTrilinearOptimization is set. The step stays centred
 * between the levels: its start is taken off the bias before that is cut to 1/256, for either filter. What is over 15 or under -15 then is 15 or -15, and a NaN is 15. A
 * read that names no level has none of this. */
int32_t biased(const cudaTextureDesc& d, int32_t level) {
  const float bias = d.mipmapLevelBias != d.mipmapLevelBias ? 16 : d.mipmapLevelBias;
  const auto capped = [](float v) { return in_256ths(std::min(std::max(v, -15.0f), 15.0f)); };
  if (d.maxAnisotropy < 2 || d.disableTrilinearOptimization) return level + capped(bias);
  const int kind = d.maxAnisotropy < 4 ? 0 : d.maxAnisotropy < 8 ? 1 : 2;
  const float start[] = {1.0f / 6, 3.0f / 14, 0.25f};
  const int first[] = {42, 54, 64}, quarters[] = {6, 7, 8};
  const int32_t at = level + capped(bias - start[kind]) + first[kind];
  if (d.mipmapFilterMode != cudaFilterModeLinear) return at;
  return (at & ~255) + std::min(std::max(quarters[kind] * ((at & 255) - first[kind]) >> 2, 0), 256);
}

/* The lowest and the highest level of the texture object. If they are the wrong way round, the lowest counts. A NaN is over all levels. */
int32_t limited(const cudaTextureDesc& d, int32_t level) {
  const auto limit = [](float v) { return in_256ths(v != v ? 16 : v); };
  return std::max(std::min(level, limit(d.maxMipmapLevelClamp)), limit(d.minMipmapLevelClamp));
}

/* ---- the texels of a read ------------------------------------------------------------------------------------ */

/* Coordinates that are not normalised do not wrap. */
cudaTextureAddressMode mode_of(const Texture& t, int d) {
  const cudaTextureAddressMode m = t.desc.addressMode[d];
  return t.desc.normalizedCoords || t.flags & cudaArrayCubemap || m == cudaAddressModeBorder ? m : cudaAddressModeClamp;
}
/* An array with more than one level takes normalised coordinates only, whatever the description says. */
bool normalized(const Texture& t) { return t.desc.normalizedCoords || t.several || t.flags & cudaArrayCubemap; }
int32_t layer_of(int32_t layer, uint32_t layers) { return int32_t(std::min(uint32_t(layer), layers - 1)); }

/* The texels that a read takes from one level, with the share `whole` of 256 between them. */
void groups_of(const Texture& t, uint32_t level, const TextureRead& r, uint32_t whole, bool linear, std::vector<Group>* out) {
  const Level& l = t.levels[level];
  const bool norm = normalized(t);
  // A line is the row y = 0 of a plane, and an offset to the left also moves it to y = -1, where a border shows.
  const int32_t offset[3] = {r.offset[0], r.shape == Shape::D1 ? -(r.offset[0] < 0) : r.offset[1], r.offset[2]};
  const auto axis = [&](int d, uint32_t n, float v) { return place(v, n, mode_of(t, d), norm, linear, d == 2 ? l.deep_digits : l.digits, offset[d]); };
  const auto flat = [&](float y, int32_t z) {
    out->push_back(plane(l, axis(0, l.width, r.at[0]), axis(1, l.height, y), z, whole));
  };
  switch (r.shape) {
    case Shape::D1: return flat(0, 0);
    case Shape::D2: return flat(r.at[1], 0);
    case Shape::Layered1: // without a second side; D1 is a read of D2 at y = 0, which a border can reach
      out->push_back(plane(l, axis(0, l.width, r.at[0]), {{0, 0}, 0}, layer_of(r.layer, l.depth), whole));
      return;
    case Shape::Layered2: return flat(r.at[1], layer_of(r.layer, l.depth));
    case Shape::D3: {
      const Axis x = axis(0, l.width, r.at[0]), y = axis(1, l.height, r.at[1]), z = axis(2, l.depth, r.at[2]);
      const uint32_t far = (whole * z.weight + 127) >> 8;
      out->push_back(plane(l, x, y, z.at[0], whole - far));
      out->push_back(plane(l, x, y, z.at[1], far));
      return;
    }
    case Shape::Cube:
    case Shape::LayeredCube: {
      const OnCube c = on_cube(r.at);
      const int32_t layer = r.shape == Shape::Cube ? 0 : layer_of(r.layer, l.depth / 6);
      const Place x = on_side(c.s, l, linear), y = on_side(c.t, l, linear);
      if (linear && t.desc.seamlessCubemap) out->push_back(seamless_plane(l, x, y, c.face, layer, whole));
      else { // without a filter, seamless is to stay on the face
        const bool stay = t.desc.seamlessCubemap;
        const Axis across = axis_of(x, l.width, stay ? cudaAddressModeClamp : mode_of(t, 0)), down = axis_of(y, l.width, stay ? cudaAddressModeClamp : mode_of(t, 1));
        out->push_back(plane(l, across, down, layer * 6 + c.face, whole));
      }
      return;
    }
    default: stop("this kind of texture read is not there");
  }
}

/* ---- several samples ------------------------------------------------------------------------------------------ */

/* A gradient read with maxAnisotropy over 1 takes a row of samples along the longer side of its footprint, at the level of the shorter one.
 * tests/texture/README.md has what was measured. */
namespace several {

/* What a GB10 was compared for. All else stops. */
bool there(const Texture& t, const TextureRead& r) {
  const bool cube = r.shape == Shape::Cube || r.shape == Shape::LayeredCube;
  if ((!cube && r.shape != Shape::D2 && r.shape != Shape::Layered2) || t.line || (!t.desc.normalizedCoords && (cube || t.view.format))) return false;
  for (int i = 0; i < (cube ? 3 : 0); i++)
    if (t.desc.addressMode[i] != cudaAddressModeClamp) return false;
  if (whole_number(t) || (t.desc.sRGB && !srgb(t, 0))) return false;
  if (t.whole.width > 8192 || t.whole.height > 8192) return false; // the array, not the view
  for (int i = 0; i < (cube ? 3 : 2); i++)
    for (const float d : {r.dx[i], r.dy[i]})
      if (d != 0 && !isnormal(d)) return false;
  return true;
}

/* 256 log2 of the limits 2, 4, 6, 8, 10, 12 and 16, cut to sixteenths of a level. */
int32_t limit_level(unsigned limit) {
  static const int32_t of[] = {256, 512, 656, 768, 848, 912, 912, 1024};
  return of[std::min(limit, 16u) / 2 - 1];
}
/* The step from sample to sample, one texel long, in 1/64 on each axis. Its direction is that of the longest of the two derivatives and of 11/16 of
 * their sum and difference, compared in ten digits. If two are alike, the first counts of: a, the sum, b, the difference. The larger part has four
 * digits and the smaller one the same step; both are taken in the middle of their step. */
struct Direction {
  int32_t at[2] = {0, 0};
};
Direction direction_of(const Vector& a, const Vector& b) {
  const auto both = [](const Vector& v, const Vector& w, int sign) {
    Vector of = {};
    for (int i = 0; i < 2; i++) {
      const double sum = sum10(v.at[i], sign * w.at[i]);
      of.at[i] = sum > 0 ? copysign(cut10(round_to(sum * 11 / 16, unit(sum, 10))), v.at[i] + sign * w.at[i]) : 0;
    }
    return of;
  };
  const double la = cut10(length10(a)), lb = cut10(length10(b)), sum = cut10(both10(a, b, 1)), most10 = std::max({la, lb, sum, cut10(both10(a, b, -1))});
  const Vector longest = la == most10 ? a : sum == most10 ? both(a, b, 1) : lb == most10 ? b : lb >= la ? both(b, a, -1) : both(a, b, -1);
  const int large = fabs(longest.at[1]) > fabs(longest.at[0]);
  const double most = fabs(longest.at[large]), least = fabs(longest.at[1 - large]);
  Direction to;
  if (!(most > 0)) return to;
  const double step = unit(most, 3), x = floor(most / step) + 0.5, y = least >= step / 4 ? floor(least / step) + 0.5 : 0, one = sqrt(x * x + y * y);
  to.at[large] = int32_t(copysign(floor(x / one * 64 + 0.5), longest.at[large]));
  to.at[1 - large] = int32_t(copysign(floor(y / one * 64 + 0.5), longest.at[1 - large]));
  return to;
}
/* 2^(-part/256) of 256, rounded: part is 0 to 255. */
int32_t power_down(int32_t part) { return int32_t(floor(exp2(-part / 256.0) * 256 + 0.5)); }

/* The samples in one level: the place of the first one from the middle and the distance to the next, in 1/128 of a texel, and the weights of all,
 * in units of 1, 2 or 4 in 1,024. */
struct Row {
  int count = 1;
  int32_t first[2] = {0, 0}, apart[2] = {0, 0};
  uint32_t weight[16], unit = 4;
};
/* `ratio` is the 256 log2 of length / width, `share` the part of the level in 256ths. `beyond`, in 1/256, is how far the level of the read is past
 * this one: the footprint is that much longer in texels of this level, and so are the steps, to 1/64. */
Row row_of(int32_t ratio, const Direction& to, uint32_t share, uint32_t beyond) {
  Row row;
  const int32_t stretch = int32_t(floor(exp2(beyond / 256.0) * 64 + 0.25));
  uint32_t inner = 1024, outer = 1024;
  if (ratio > 0 && ratio <= 256) { // two halves, 1 - 1/ratio texels from the middle, to the nearest 1/128, a half up. That is stretched
    row.count = 2, row.unit = 2, inner = outer = 512;
    const int32_t part = 256 - (ratio == 256 ? 128 : power_down(ratio));
    for (int i = 0; i < 2; i++) {
      const int32_t away = ((to.at[i] * part + 64) >> 7) * stretch >> 6;
      row.first[i] = -away, row.apart[i] = 2 * away;
    }
  } else if (ratio > 256) { // 1/ratio each, one texel apart: as many as it takes. The outer two share the rest
    inner = uint32_t(power_down(ratio & 255)) * 4 >> (ratio >> 8);
    for (row.count = 4; row.count * inner < 1024;) row.count += 2;
    outer = (1024 - (row.count - 2) * inner) / 2, row.unit = inner > 256 ? 2 : 1;
    for (int i = 0; i < 2; i++) {
      const int32_t step = to.at[i] * stretch >> 6;
      row.first[i] = -step * (row.count - 1), row.apart[i] = 2 * step;
    }
  }
  const uint32_t all = 1024 / row.unit * share >> 8;
  if (row.count == 1) row.weight[0] = all;
  else if (share == 256)
    for (int n = 0; n < row.count; n++) row.weight[n] = (n == 0 || n == row.count - 1 ? outer : inner) / row.unit;
  else // From the middle outward the sums are rounded, a tie down in the first half and up in the second. The outer ones have the rest of a half.
    for (int half = 0; half < 2; half++) {
      const int middle = row.count / 2 - 1 + half, way = half ? 1 : -1;
      uint32_t sum = 0;
      for (int k = 0; k < row.count / 2 - 1; k++) {
        const uint32_t next = ((k + 1) * (inner / row.unit) * share + 127 + half) >> 8;
        row.weight[middle + way * k] = next - sum, sum = next;
      }
      row.weight[half ? row.count - 1 : 0] = all / 2 - sum;
    }
  return row;
}
/* Where the footprint of a read is, and how long. */
struct Footprint {
  int32_t ratio = 0, level; // 256 log2 of length / width, and the level for one sample or many
  Direction to;
};
/* On a plane, from the two derivatives in texels of the first level. The width is the area over the length, or the length where that is less. The area
 * ends at the last number of ten digits under 2^32. The ratio counts from a width of one texel on. */
Footprint footprint_of(const Vector& a, const Vector& b, unsigned most) {
  const double square = sum10(times10(a.at[0], b.at[1]), -times10(a.at[1], b.at[0]));
  const int32_t length = level_of(a, b), area = in_levels(std::min(square, 0x1p32 - 0x1p22));
  const int32_t width = length == kNoLevel || area == kNoLevel ? kNoLevel : std::min(area - length, length), limit = limit_level(most);
  Footprint f;
  f.ratio = std::min(length - std::max(width, 0), limit), f.level = length == kNoLevel ? length : std::max(width, length - limit), f.to = direction_of(a, b);
  return f;
}
/* On a cube: the driver reads at at, at + dx and at + dy. On one face these three make a plane. Else there is one sample. */
Footprint footprint_on_cube(const Level& l, const TextureRead& r, unsigned most) {
  float at[3][3];
  three_places(r, at);
  const OnCube from = on_cube(at[0]), one = on_cube(at[1]), two = on_cube(at[2]);
  if (one.face != from.face || two.face != from.face) {
    Footprint f;
    f.level = level_on_cube(l, r);
    return f;
  }
  const auto move = [&](const OnCube& c) { return Vector{{scaled10(move24(c.s, from.s) / 2, l.width), scaled10(move24(c.t, from.t) / 2, l.width), 0}}; };
  return footprint_of(move(one), move(two), most);
}
/* All samples of a read, a group each: those of its level, then those of the next one, which have a row of their own in its larger texels. A row on
 * a cube stays at the edges of its face, or with a seamless filter goes on over the next face. */
void groups_of(const Texture& t, const TextureRead& r, std::vector<Group>* out) {
  const Level &l = t.levels[0], &whole = t.whole;
  const bool cube = r.shape == Shape::Cube || r.shape == Shape::LayeredCube, shares = normalized(t);
  const uint32_t wide = shares ? whole.width : 1, high = shares ? whole.height : 1; // that the derivatives are shares of
  const Footprint f = cube ? footprint_on_cube(whole, r, t.desc.maxAnisotropy)
                           : footprint_of({{scaled10(r.dx[0], wide), scaled10(r.dx[1], high), 0}}, {{scaled10(r.dy[0], wide), scaled10(r.dy[1], high), 0}}, t.desc.maxAnisotropy);
  const int32_t at = std::min(std::max(limited(t.desc, biased(t.desc, f.level) - t.skipped), 0), int32_t(t.levels.size() - 1) * 256);
  const bool between = t.desc.mipmapFilterMode == cudaFilterModeLinear, linear = t.desc.filterMode == cudaFilterModeLinear;
  const uint32_t next = between ? uint32_t(at) & 255u : 0;
  const OnCube c = cube ? on_cube(r.at) : OnCube{};
  const int32_t layer = r.shape == Shape::LayeredCube ? layer_of(r.layer, l.depth / 6) : r.shape == Shape::Layered2 ? layer_of(r.layer, l.depth) : 0;
  for (int i = 0; i < (next ? 2 : 1); i++) {
    const Level& of = t.levels[(between ? at >> 8 : (at + 128) >> 8) + i];
    const Row row = i ? row_of(f.ratio ? f.ratio + int32_t(next) - 256 : 0, f.to, next, 0) : row_of(f.ratio, f.to, 256 - next, next);
    const uint32_t side[2] = {of.width, of.height};
    int64_t middle[2];
    for (int d = 0; d < 2; d++) middle[d] = cube ? along_side(d ? c.t : c.s, of) : !shares ? in_units(r.at[d], of.digits) : on_line(r.at[d], side[d], mode_of(t, d), of.digits);
    for (int n = 0; n < row.count; n++) {
      Place on[2];
      for (int d = 0; d < 2; d++) {
        on[d] = place_of(middle[d] + int64_t(row.first[d] + n * row.apart[d]) * (int64_t(1) << (of.digits - 7)), of.digits, linear);
      }
      const bool over = cube && linear && t.desc.seamlessCubemap;
      Group g = over ? seamless_plane(of, on[0], on[1], c.face, layer, row.weight[n])
                     : plane(of, axis_of(on[0], side[0], mode_of(t, 0)), axis_of(on[1], side[1], mode_of(t, 1)), cube ? layer * 6 + c.face : layer, row.weight[n]);
      for (Sample& s : g.at) s.weight *= row.unit;
      out->push_back(g);
    }
  }
}
} // namespace several

/* One texel by whole coordinates: no filter, no address mode, and no bias or limits of the levels. Without a level it is one of the first level, and all
 * outside is 0. With a level what is outside gives the nearest texel and layer, and only a level that is not there gives 0. */
Texel whole_texel(const Texture& t, const TextureRead& r) {
  Texel out = {{0, 0, 0, 0}, true};
  const bool nearest = r.detail == Detail::Level, line = r.shape == Shape::Layered1, layered = line || r.shape == Shape::Layered2;
  if (nearest && !(r.level >= 0 && r.level < float(t.levels.size()))) return out;
  const Level& l = t.levels[nearest ? size_t(r.level) : 0];
  const int64_t side[3] = {l.width, line ? 1 : l.height, l.depth};
  int64_t at[3] = {int64_t(r.texel[0]) + r.offset[0], line ? 0 : int64_t(r.texel[1]) + r.offset[1], 0};
  if (r.shape == Shape::D3) at[2] = int64_t(r.texel[2]) + r.offset[2];
  if (layered) at[2] = nearest ? layer_of(r.layer, l.depth) : r.layer;
  for (int i = 0; i < 3; i++) {
    if (nearest) at[i] = std::min(std::max<int64_t>(at[i], 0), side[i] - 1);
    if (at[i] < 0 || at[i] >= side[i]) return out;
  }
  for (uint32_t c = 0; c < t.format.channels; c++) out.word[c] = point_value(t, raw_channel(t, {&l, int32_t(at[0]), int32_t(at[1]), int32_t(at[2]), 256, true}, c), c);
  return out;
}
} // namespace

Texel read_texture(cudaTextureObject_t object, const TextureRead& r) {
  const std::shared_ptr<const Texture> found = find(object);
  if (!found) stop("a read of a texture object that does not live");
  const Texture& t = *found;
  Texel out = {{0, 0, 0, 0}, true};
  const uint32_t channels = t.format.channels;
  const bool memory = t.resource.resType == cudaResourceTypeLinear, moved = r.offset[0] || r.offset[1] || r.offset[2];
  if (moved) {
    if (memory || r.shape == Shape::Fetch || r.shape == Shape::Cube || r.shape == Shape::LayeredCube) stop("a texture offset on linear memory or a cubemap is not there");
    for (const int32_t offset : r.offset)
      if (offset < -8 || offset > 7) stop("a texture offset outside -8 to 7 is not there");
  }
  if ((moved || r.whole) && !memory && t.view.format) stop("a texture offset or whole coordinates through a resource view are not there");
  if (memory && r.whole && r.shape == Shape::D1 && r.detail == Detail::Base) { // the same as tex1Dfetch
    TextureRead fetch = r;
    fetch.shape = Shape::Fetch, fetch.layer = r.texel[0], fetch.whole = false;
    return read_texture(object, fetch);
  }
  if (memory != (r.shape == Shape::Fetch)) return out;
  if (memory) {
    const Level& l = t.levels[0];
    if (uint32_t(r.layer) >= l.width) return out;
    for (uint32_t c = 0; c < channels; c++) out.word[c] = point_value(t, raw_channel(t, {&l, r.layer, 0, 0, 256, true}, c), c);
    return out;
  }
  const bool linear = t.desc.filterMode == cudaFilterModeLinear;
  const bool cube = t.flags & cudaArrayCubemap, layered = t.flags & cudaArrayLayered, one_line = t.line;
  // tld4 of layers and cubemaps reads the four texels of the filter of a read of that shape
  const Shape as = r.shape == Shape::LayeredGather ? Shape::Layered2 : r.shape == Shape::CubeGather ? Shape::Cube : r.shape == Shape::LayeredCubeGather ? Shape::LayeredCube : r.shape;
  const bool fits = as == Shape::Cube || as == Shape::LayeredCube ? cube && layered == (as == Shape::LayeredCube) : cube ? false : as == Shape::D3 ? t.volume : as == Shape::Layered1 ? layered && one_line : as == Shape::Layered2 ? layered && !one_line : !layered && !t.volume;
  if (!fits) stop("a texture read with another number of dimensions than its array");
  if (r.whole) {
    if (as != r.shape) stop("an offset or whole coordinates in tld4 of layers or of a cubemap are not there");
    if (cube || r.shape == Shape::Gather) stop("whole coordinates for a cubemap or tex2Dgather are not there");
    if (r.shape == Shape::D1) return out; // these are for linear memory alone
    if (r.detail != Detail::Gradient) return whole_texel(t, r);
    TextureRead bare = r; // with derivatives the bits of the numbers are coordinates in FP32
    for (int i = 0; i < 3; i++) bare.at[i] = bits<float>(uint32_t(r.texel[i]));
    bare.whole = false;
    return read_texture(object, bare);
  }
  if (as != r.shape) {
    if (moved || r.whole) stop("an offset or whole coordinates in tld4 of layers or of a cubemap are not there");
    if (r.component < 0 || r.component > 3) stop("a tld4 component other than r, g, b and a");
    TextureRead read = r;
    read.shape = as;
    std::vector<Group> groups;
    groups_of(t, 0, read, 256, true, &groups); // the first level, of the view if there is one
    const int order[4] = {2, 3, 1, 0};       // (0, 1), (1, 1), (1, 0) and (0, 0) of the four
    const uint32_t c = uint32_t(r.component);
    const Group& g = groups[0];
    for (int i = 0; i < 4 && c < channels; i++) {
      if (order[i] == g.missing) { // the blend of the other three: 85/256 of each beside it and 86/256 of the one across
        Group rest;
        for (int k = 0; k < 4; k++) {
          rest.at[k] = g.at[k];
          rest.at[k].weight = k == g.missing ? 0 : k == 3 - g.missing ? 86 : 85, rest.at[k].there = k != g.missing;
        }
        out.word[i] = blend(t, {rest}, c);
        continue;
      }
      Sample one = g.at[order[i]];
      one.weight = 256, one.there = true;
      out.word[i] = whole_number(t) ? point_value(t, raw_channel(t, one, c), c) : blend(t, {{{one, {}, {}, {}}}}, c);
    }
    return out;
  }
  if (r.shape == Shape::Gather) {
    if (one_line) stop("tex2Dgather of anything but a 2D array is not there");
    if (moved && t.levels.size() > 1) stop("a texture offset in tex2Dgather of several mipmap levels is not there");
    const Level& l = t.levels[0]; // of the view if there is one: neither the bias nor the limits count
    const Axis x = place(r.at[0], l.width, mode_of(t, 0), normalized(t), true, l.digits, r.offset[0]);
    const Axis y = place(r.at[1], l.height, mode_of(t, 1), normalized(t), true, l.digits, r.offset[1]);
    const int order[4][2] = {{0, 1}, {1, 1}, {1, 0}, {0, 0}};
    const uint32_t c = uint32_t(r.layer);
    for (int i = 0; i < 4 && c < channels; i++) {
      const Sample one = {&l, x.at[order[i][0]], y.at[order[i][1]], 0, 256, true};
      out.word[i] = whole_number(t) ? point_value(t, raw_channel(t, one, c), c) : blend(t, {{{one, {}, {}, {}}}}, c); // as a filter gives it
    }
    return out;
  }
  // Such a read takes several samples, also without mipmap levels.
  if (r.detail == Detail::Gradient && t.desc.maxAnisotropy > 1 && r.shape != Shape::D3 && r.shape != Shape::Layered1) {
    if (moved || !several::there(t, r)) stop("a gradient read with maxAnisotropy over 1 is not there");
    std::vector<Group> samples;
    several::groups_of(t, r, &samples);
    for (uint32_t c = 0; c < channels; c++) out.word[c] = blend(t, samples, c, kDigitsOfMany);
    return out;
  }
  uint32_t level = 0, next = 0; // and the share of the next one
  // One of the filters is on: the texel goes through the blend, also alone. So it does with maxAnisotropy over 1, but not in a volume.
  bool filter = linear || (t.desc.maxAnisotropy > 1 && r.shape != Shape::D3 && !whole_number(t));
  if (t.resource.resType == cudaResourceTypeMipmappedArray) {
    int32_t at = 0;
    if (r.detail == Detail::Level) at = in_256ths(r.level);
    if (r.detail == Detail::Gradient) {
      const Level& l = t.whole;
      if (r.shape == Shape::D3) at = level_in_volume(l, r);
      else if (cube) at = level_on_cube(l, r);
      else at = level_of({{scaled10(r.dx[0], l.width), scaled10(r.dx[1], l.height), 0}}, {{scaled10(r.dy[0], l.width), scaled10(r.dy[1], l.height), 0}});
    }
    if (r.detail != Detail::Base) at = biased(t.desc, at);
    if (r.detail == Detail::Gradient) at -= t.skipped;
    at = limited(t.desc, at);
    at = std::min(std::max(at, 0), int32_t(t.levels.size() - 1) * 256);
    if (t.desc.mipmapFilterMode == cudaFilterModeLinear) level = uint32_t(at) >> 8, next = uint32_t(at) & 255u, filter = next || !whole_number(t);
    else level = uint32_t(at + 128) >> 8;
  }
  std::vector<Group> groups; // two for a volume, and as many again for a second level
  groups_of(t, level, r, 256 - next, linear, &groups);
  if (next) groups_of(t, level + 1, r, next, linear, &groups);
  for (uint32_t c = 0; c < channels; c++) {
    if (!filter) out.word[c] = point_value(t, raw_channel(t, groups[0].at[0], c), c);
    else out.word[c] = blend(t, groups, c);
  }
  return out;
}

uint32_t query_texture(cudaTextureObject_t object, TextureQuery what, int32_t level) {
  const std::shared_ptr<const Texture> found = find(object);
  if (!found) stop("a txq of a texture object that does not live");
  const Texture& t = *found;
  if (level < 0 || size_t(level) >= t.levels.size()) return 0;
  const Level& l = t.levels[size_t(level)];
  const bool memory = t.resource.resType == cudaResourceTypeLinear, pitched = t.resource.resType == cudaResourceTypePitch2D;
  const bool layered = t.flags & cudaArrayLayered, cube = t.flags & cudaArrayCubemap;
  switch (what) {
    case TextureQuery::Width: return l.width;
    case TextureQuery::Height:
      if (memory) return 0;
      return t.line && layered ? l.depth : l.height;
    default:
      if (memory || pitched || t.line) return 0;
      if (cube) return layered ? l.depth / 6 : 0;
      return layered || t.volume ? l.depth : 0;
  }
}

} // namespace emu

/* ---- the calls ---------------------------------------------------------------------------------------------- */

using namespace emu;

namespace {
/* The depth of a volume has 22 digits over 2,300 texels, and 23 over 16,384. The other two sides have the same digits: by the longer one 22 over 8,192, and 23
 * over 16,384, or over 65,536 for a plain line or plane, but no less than the depth. So a GB10 has it; layers do not count. */
void set_digits(Level* l, bool volume, bool plain) {
  const uint32_t longer = std::max(l->width, l->height), depth = volume ? l->depth : 1;
  l->deep_digits = depth > 16384 ? 23 : depth > 2300 ? 22 : 21;
  l->digits = std::max(longer > (plain ? 65536u : 16384u) ? 23 : longer > 8192 ? 22 : 21, l->deep_digits);
}
/* The largest arrays of a GB10. It takes any two sides together, but a volume that is deeper than 16,384 may be 8,192 wide and high at most. */
bool too_large(cudaExtent e, unsigned flags, bool mipmap) {
  const auto over = [&](size_t width, size_t height, size_t depth) { return e.width > width || e.height > height || e.depth > depth; };
  const bool surface = flags & cudaArraySurfaceLoadStore;
  if (flags & cudaArrayCubemap) return over(32768, 32768, 2046);
  if (flags & cudaArrayLayered) return over(32768, 32768, 2048);
  if (e.depth) return over(16384, 16384, 16384) && (surface || over(8192, 8192, 32768));
  if (mipmap || flags & cudaArrayTextureGather || (!e.height && surface)) return over(32768, 32768, 0);
  return over(131072, 65536, 0);
}
cudaError_t make_array(std::unique_ptr<cudaArray>* out, const cudaChannelFormatDesc* desc, cudaExtent e, unsigned flags, bool mipmap) {
  auto a = std::make_unique<cudaArray>();
  bool sign;
  const Family family = desc ? family_of(*desc, &a->channels, &a->bits, &sign) : Family::None;
  if (family == Family::None) return cudaErrorInvalidChannelDescriptor;
  if (family == Family::Video) return cudaErrorInvalidValue;                                 // as a GB10
  if (family == Family::Compressed) stop("a CUDA array of compressed blocks (BC1 to BC7) is not there"); // a GB10 has them
  const bool layered = flags & cudaArrayLayered, cube = flags & cudaArrayCubemap;
  if (flags & ~unsigned(cudaArrayLayered | cudaArrayCubemap | cudaArraySurfaceLoadStore | cudaArrayTextureGather)) return cudaErrorInvalidValue;
  if (!e.width || (layered && !e.depth) || (!layered && !cube && e.depth && !e.height)) return cudaErrorInvalidValue;
  if (cube && (e.width != e.height || (layered ? e.depth % 6 || !e.depth : e.depth != 6))) return cudaErrorInvalidValue;
  if ((flags & cudaArrayTextureGather) && (!e.height || e.depth)) return cudaErrorInvalidValue;
  if (too_large(e, flags, mipmap)) return cudaErrorInvalidValue;
  a->desc = *desc, a->extent = e, a->flags = flags;
  if (!a->bytes.reserve(a->texel() * a->width() * a->height() * a->depth())) return cudaErrorMemoryAllocation;
  *out = std::move(a);
  return cudaSuccess;
}
/* A resource view: another format of the same size, and a part of the levels and layers. CUDA wants the size of the whole array and first
 * before last. It also takes levels and layers that are not there: such a level is the last one of the array, and such a layer is other memory, so
 * it stops here. The first layer of a layered cubemap is counted in faces, and the number of layers in cubes. */
cudaError_t narrow(Texture* t, const cudaResourceViewDesc& v, bool* number, bool* sign) {
  const cudaArray& a = t->resource.resType == cudaResourceTypeArray ? *t->resource.res.array.array : *t->resource.res.mipmap.mipmap->levels[0];
  const bool layered = t->flags & cudaArrayLayered, cube = t->flags & cudaArrayCubemap;
  const uint32_t code = uint32_t(v.format);
  if (code >= cudaResViewFormatUnsignedBlockCompressed1 && code <= cudaResViewFormatUnsignedBlockCompressed7) stop("a resource view of compressed blocks is not there");
  if (!code || code > cudaResViewFormatFloat4) return cudaErrorInvalidValue;
  if (v.width != a.extent.width || v.height != a.extent.height || v.depth != a.extent.depth) return cudaErrorInvalidValue;
  if (v.firstMipmapLevel > v.lastMipmapLevel || (t->resource.resType == cudaResourceTypeArray && v.lastMipmapLevel)) return cudaErrorInvalidValue;
  if (v.firstLayer > v.lastLayer || (!layered && v.lastLayer)) return cudaErrorInvalidValue;
  const uint32_t type = (code - 1) / 3, channels = 1u << (code - 1) % 3; // u8 s8 u16 s16 u32 s32 f16 f32
  const uint32_t bits = type == 6 ? 16 : type == 7 ? 32 : 8u << type / 2;
  if (channels * bits != t->format.channels * t->format.bits) return cudaErrorInvalidValue;
  const uint32_t faces = cube ? 6 : 1;
  if (layered && uint64_t(v.firstLayer) + (uint64_t(v.lastLayer) - v.firstLayer + 1) * faces > a.depth()) stop("a resource view of layers that the array does not have");
  t->format.channels = channels, t->format.bits = bits, *number = type >= 6, *sign = type < 6 && type % 2;
  const size_t end = t->levels.size() - 1, first = std::min<size_t>(v.firstMipmapLevel, end), last = std::min<size_t>(v.lastMipmapLevel, end);
  t->skipped = int32_t(first) * 256;
  t->levels = std::vector<Level>(t->levels.begin() + first, t->levels.begin() + last + 1);
  if (layered)
    for (Level& l : t->levels) l.bytes += v.firstLayer * l.slice, l.depth = (v.lastLayer - v.firstLayer + 1) * faces;
  t->view = v;
  memset(t->view.reserved, 0, sizeof t->view.reserved); // as CUDA gives it back
  return cudaSuccess;
}
} // namespace

/* One side of a copy: an array, or memory with a pitch. With an array on one side, the places of both are in texels, also that in x of the
 * memory: so a GB10 has it, where the text of cuda_runtime_api.h has bytes. */
cudaError_t emu::copy_with_arrays(const cudaMemcpy3DParms* p) {
  if (!p->srcArray == !p->srcPtr.ptr || !p->dstArray == !p->dstPtr.ptr) return cudaErrorInvalidValue;
  if (p->srcArray && p->dstArray && p->srcArray->texel() != p->dstArray->texel()) return cudaErrorInvalidValue;
  const cudaArray& array = p->srcArray ? *p->srcArray : *p->dstArray;
  const size_t unit = array.texel(), row = p->extent.width * unit;
  struct Side {
    unsigned char* at;
    size_t pitch, slice;
  };
  const auto side = [&](cudaArray_t a, cudaPitchedPtr m, const cudaPos& o, Side* s) {
    if (a) {
      if (o.x > a->width() || p->extent.width > a->width() - o.x || o.y > a->height() || p->extent.height > a->height() - o.y ||
          o.z > a->depth() || p->extent.depth > a->depth() - o.z)
        return cudaErrorInvalidValue;
      s->pitch = a->width() * a->texel(), s->slice = s->pitch * a->height();
      s->at = a->bytes.data() + o.z * s->slice + o.y * s->pitch + o.x * unit;
      return cudaSuccess;
    }
    // One row needs no pitch, and one slice no number of rows: a 0 is then what the place and the extent take. Less than the extent has an error of its own.
    const bool rows = p->extent.height > 1 || p->extent.depth > 1, slices = p->extent.depth > 1;
    if ((rows && m.pitch < p->extent.width) || (slices && m.ysize < p->extent.height)) return cudaErrorInvalidPitchValue;
    if ((m.pitch && m.pitch < o.x * unit + row) || (m.ysize && m.ysize < o.y + p->extent.height)) return cudaErrorInvalidValue;
    if (!m.pitch) m.pitch = o.x * unit + row;
    if (!m.ysize) m.ysize = o.y + p->extent.height;
    s->pitch = m.pitch, s->slice = m.pitch * m.ysize;
    s->at = static_cast<unsigned char*>(m.ptr) + o.z * s->slice + o.y * s->pitch + o.x * unit;
    // CUDA takes the layers of a 1D array from memory of the device row by row, whatever ysize says. The first one is where ysize has it.
    if (!array.extent.height && array.flags & cudaArrayLayered && p->kind == cudaMemcpyDeviceToDevice) s->slice = m.pitch;
    return cudaSuccess;
  };
  Side from, to;
  if (const cudaError_t e = side(p->srcArray, p->srcPtr, p->srcPos, &from)) return e;
  if (const cudaError_t e = side(p->dstArray, p->dstPtr, p->dstPos, &to)) return e;
  for (size_t z = 0; z < p->extent.depth; z++)
    for (size_t y = 0; y < p->extent.height; y++) memmove(to.at + z * to.slice + y * to.pitch, from.at + z * from.slice + y * from.pitch, row);
  return cudaSuccess;
}

static cudaError_t fail(cudaError_t e) { return emu::rt::record_error(e); } // for cudaGetLastError

extern "C" {

cudaChannelFormatDesc cudaCreateChannelDesc(int x, int y, int z, int w, enum cudaChannelFormatKind f) { return {x, y, z, w, f}; }

cudaError_t cudaMalloc3DArray(cudaArray_t* array, const cudaChannelFormatDesc* desc, cudaExtent extent, unsigned int flags) {
  if (!array) return fail(cudaErrorInvalidValue);
  std::unique_ptr<cudaArray> a;
  const cudaError_t e = make_array(&a, desc, extent, flags, false);
  if (!e) *array = a.release();
  return fail(e);
}
cudaError_t cudaMallocArray(cudaArray_t* array, const cudaChannelFormatDesc* desc, size_t width, size_t height, unsigned int flags) {
  return cudaMalloc3DArray(array, desc, {width, height, 0}, flags);
}
cudaError_t cudaFreeArray(cudaArray_t array) {
  if (array && array->of_mipmap) return fail(cudaErrorInvalidValue);
  delete array;
  return cudaSuccess;
}
cudaError_t cudaMallocMipmappedArray(cudaMipmappedArray_t* out, const cudaChannelFormatDesc* desc, cudaExtent e, unsigned int levels,
                                     unsigned int flags) {
  if (!out) return fail(cudaErrorInvalidValue);
  const bool stack = flags & (cudaArrayLayered | cudaArrayCubemap);
  unsigned most = 1;
  for (size_t side = std::max({e.width, e.height, stack ? size_t(0) : e.depth}); side > 1; side >>= 1) most++;
  auto m = std::make_unique<cudaMipmappedArray>();
  const auto half = [](size_t n, unsigned l) { return n ? std::max<size_t>(n >> l, 1) : 0; };
  for (unsigned l = 0; l < std::min(std::max(levels, 1u), most); l++) {
    std::unique_ptr<cudaArray> a;
    if (const cudaError_t r = make_array(&a, desc, {half(e.width, l), half(e.height, l), stack ? e.depth : half(e.depth, l)}, flags, true)) return fail(r);
    a->of_mipmap = true;
    m->levels.push_back(std::move(a));
  }
  *out = m.release();
  return cudaSuccess;
}
cudaError_t cudaGetMipmappedArrayLevel(cudaArray_t* out, cudaMipmappedArray_const_t m, unsigned int level) {
  if (!out || !m || level >= m->levels.size()) return fail(cudaErrorInvalidValue);
  *out = m->levels[level].get();
  return cudaSuccess;
}
cudaError_t cudaFreeMipmappedArray(cudaMipmappedArray_t m) {
  delete m;
  return cudaSuccess;
}
cudaError_t cudaArrayGetInfo(cudaChannelFormatDesc* desc, cudaExtent* extent, unsigned int* flags, cudaArray_t a) {
  if (!a) return fail(cudaErrorInvalidValue);
  if (desc) *desc = a->desc;
  if (extent) *extent = a->extent;
  if (flags) *flags = a->flags;
  return cudaSuccess;
}

cudaError_t cudaCreateTextureObject(cudaTextureObject_t* object, const cudaResourceDesc* resource, const cudaTextureDesc* d,
                                    const cudaResourceViewDesc* view) {
  // In the order of a GB10: the resource, the texture, the object, the type, the handle; the flags are not looked at.
  if (!resource) return fail(cudaErrorInvalidValue);
  if (!d) return fail(cudaErrorInvalidResourceHandle);
  if (!object || unsigned(resource->resType) > cudaResourceTypePitch2D) return fail(cudaErrorInvalidValue);
  if ((resource->resType == cudaResourceTypeArray && !resource->res.array.array) || (resource->resType == cudaResourceTypeMipmappedArray && !resource->res.mipmap.mipmap))
    return fail(cudaErrorInvalidResourceHandle);
  auto t = std::make_shared<Texture>();
  t->desc = *d;
  t->desc.normalizedCoords = d->normalizedCoords != 0; // so CUDA gives it back
  // CUDA gives back the fields of the type, and zeros for the rest of the union and the flags.
  memset(&t->resource, 0, sizeof t->resource);
  t->resource.resType = resource->resType;
  switch (resource->resType) {
    case cudaResourceTypeArray: t->resource.res.array.array = resource->res.array.array; break;
    case cudaResourceTypeMipmappedArray: t->resource.res.mipmap.mipmap = resource->res.mipmap.mipmap; break;
    case cudaResourceTypeLinear: { // field by field: the padding of the struct is zeros too
      auto& l = t->resource.res.linear;
      l.devPtr = resource->res.linear.devPtr, l.desc = resource->res.linear.desc, l.sizeInBytes = resource->res.linear.sizeInBytes;
      break;
    }
    default: {
      auto& l = t->resource.res.pitch2D;
      const auto& r = resource->res.pitch2D;
      l.devPtr = r.devPtr, l.desc = r.desc, l.width = r.width, l.height = r.height, l.pitchInBytes = r.pitchInBytes;
    }
  }
  for (const auto mode : d->addressMode)
    if (unsigned(mode) > cudaAddressModeBorder) return fail(cudaErrorInvalidValue);
  if (unsigned(d->filterMode) > cudaFilterModeLinear || unsigned(d->mipmapFilterMode) > cudaFilterModeLinear || unsigned(d->readMode) > cudaReadModeNormalizedFloat)
    return fail(cudaErrorInvalidValue);
  cudaChannelFormatDesc f;
  const auto add = [&](const cudaArray& a) {
    const size_t row = a.texel() * a.width();
    t->levels.push_back({a.bytes.data(), a.width(), a.height(), a.depth(), row, row * a.height()});
  };
  const auto whole = [&](const cudaArray& a) {
    f = a.desc, t->flags = a.flags, t->line = !a.extent.height;
    t->volume = a.extent.depth && !(a.flags & (cudaArrayLayered | cudaArrayCubemap));
  };
  const bool memory = resource->resType == cudaResourceTypeLinear || resource->resType == cudaResourceTypePitch2D;
  switch (resource->resType) {
    case cudaResourceTypeArray:
      whole(*resource->res.array.array);
      t->plain = !t->volume && !(t->flags & (cudaArrayLayered | cudaArrayCubemap | cudaArrayTextureGather));
      add(*resource->res.array.array);
      break;
    case cudaResourceTypeMipmappedArray:
      whole(*resource->res.mipmap.mipmap->levels[0]);
      for (const auto& a : resource->res.mipmap.mipmap->levels) add(*a);
      t->several = t->levels.size() > 1;
      break;
    case cudaResourceTypeLinear: f = resource->res.linear.desc; break;
    default: f = resource->res.pitch2D.desc;
  }
  Format& m = t->format;
  bool sign;
  const Family family = family_of(f, &m.channels, &m.bits, &sign);
  const bool elements = d->readMode == cudaReadModeElementType;
  /* What a GB10 answers for the kinds beyond integers and floats, whatever else the texture has. Arrays of video formats and of compressed
   * blocks are not made (see make_array). */
  switch (family) {
    case Family::None: return fail(cudaErrorInvalidChannelDescriptor);
    case Family::Normalized:
      if (elements) return fail(cudaErrorInvalidNormSetting);
      if (memory) return fail(cudaErrorInvalidValue);
      break;
    case Family::Packed:
      if (!elements) return fail(cudaErrorInvalidNormSetting);
      break;
    case Family::Compressed:
      if (f.f == cudaChannelFormatKindUnsignedBlockCompressed6H || f.f == cudaChannelFormatKindSignedBlockCompressed6H)
        return fail(elements ? cudaErrorInvalidValue : cudaErrorInvalidNormSetting);
      return fail(elements ? cudaErrorInvalidNormSetting : cudaErrorInvalidValue);
    case Family::Video:
      return fail(elements || f.f == cudaChannelFormatKindNV12 ? cudaErrorInvalidValue : cudaErrorInvalidNormSetting);
    default: break;
  }
  const size_t texel = m.channels * (m.bits / 8);
  if (family == Family::Packed) m.channels = 4, m.packed = true;
  if (resource->resType == cudaResourceTypeLinear) {
    const auto& l = resource->res.linear;
    if (!l.devPtr) return fail(cudaErrorInvalidValue);
    t->levels.push_back({static_cast<const unsigned char*>(l.devPtr), uint32_t(l.sizeInBytes / texel), 1, 1, l.sizeInBytes, l.sizeInBytes});
  } else if (resource->resType == cudaResourceTypePitch2D) {
    const auto& l = resource->res.pitch2D;
    if (!l.devPtr || !l.width || !l.height || l.pitchInBytes < l.width * texel || l.pitchInBytes % 32) return fail(cudaErrorInvalidValue);
    if (l.width > 131072 || l.height > 65000 || l.pitchInBytes > 2097120) return fail(cudaErrorInvalidValue);
    t->plain = true;
    t->levels.push_back({static_cast<const unsigned char*>(l.devPtr), uint32_t(l.width), uint32_t(l.height), 1, l.pitchInBytes, l.pitchInBytes * l.height});
  }
  const bool number = f.f == cudaChannelFormatKindFloat || m.packed;
  const bool words = !number && m.bits == 32;
  if (d->filterMode == cudaFilterModeLinear && !number && (elements || words)) return fail(cudaErrorInvalidFilterSetting);
  if (!elements && (number || words)) return fail(cudaErrorInvalidNormSetting);
  bool as_number = number, as_sign = sign;
  t->whole = t->levels[0];
  if (d->seamlessCubemap && !(t->flags & cudaArrayCubemap)) return fail(cudaErrorInvalidValue); // also of plain memory
  if (view && !memory) { // CUDA does not look at a view of plain memory
    if (view->format == cudaResViewFormatNone) { // a GB10 sets the object to zero for this one
      *object = 0;
      return fail(cudaErrorInvalidValue);
    }
    if (m.packed) stop("a resource view of an array of 10, 10, 10 and 2 bits is not there");
    const cudaError_t e = narrow(t.get(), *view, &as_number, &as_sign);
    if (e) return fail(e);
  }
  /* Through a view, words of 32 bits are whole numbers in every read mode, and smaller ones are fractions unless the array has whole numbers that small. */
  m.kind = m.packed ? Class::Unorm
           : as_number ? (m.bits == 16 ? Class::F16 : Class::F32)
           : m.bits < 32 && (!elements || number || words) ? (as_sign ? Class::Snorm : Class::Unorm)
           : as_sign ? Class::RawSigned : Class::Raw;
  for (Level& l : t->levels) set_digits(&l, t->volume, t->plain);
  for (int c = 0; c < 4; c++) {
    Format channel = m;
    if (m.packed) channel.bits = 16, channel.packed = false; // a border of 10, 10, 10 and 2 bits is kept in 16 bits each
    t->border[c] = srgb(*t, uint32_t(c)) ? srgb_code(d->borderColor[c]) : border_bits(channel, d->borderColor[c]);
  }
  const std::lock_guard<std::mutex> hold(lock);
  *object = next_object++;
  objects.emplace(*object, std::move(t));
  return cudaSuccess;
}
cudaError_t cudaDestroyTextureObject(cudaTextureObject_t object) { // a GB10 answers success for any number
  const std::lock_guard<std::mutex> hold(lock);
  objects.erase(object);
  return cudaSuccess;
}
cudaError_t cudaGetTextureObjectResourceDesc(cudaResourceDesc* resource, cudaTextureObject_t object) {
  const auto t = find(object);
  if (!t || !resource) return fail(cudaErrorInvalidValue);
  *resource = t->resource;
  return cudaSuccess;
}
cudaError_t cudaGetTextureObjectResourceViewDesc(cudaResourceViewDesc* view, cudaTextureObject_t object) {
  const auto t = find(object);
  if (!t) return fail(cudaErrorInvalidValue);
  if (view) *view = t->view; // a GB10 takes a null pointer and gives nothing back
  return cudaSuccess;
}
cudaError_t cudaGetTextureObjectTextureDesc(cudaTextureDesc* texture, cudaTextureObject_t object) {
  if (!texture) return fail(cudaErrorInvalidResourceHandle); // as a GB10, before the object
  const auto t = find(object);
  if (!t) return fail(cudaErrorInvalidValue);
  *texture = t->desc;
  return cudaSuccess;
}
}
