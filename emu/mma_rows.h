// SPDX-License-Identifier: Apache-2.0
// ldmatrix, stmatrix and movmatrix by their PTX names, with the registers and bytes that a GB10 (sm_121a) gives (tests/mma_rows/README.md).
// Opt in by including this header; outside API 1.
//
//   CUDA_EMU_LDMATRIX("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8", r, p);     // uint32_t r[4], and p of this lane
//   CUDA_EMU_STMATRIX("stmatrix.sync.aligned.m8n8.x4.shared.b16", p, r);
//   CUDA_EMU_MOVMATRIX("movmatrix.sync.aligned.m8n8.trans.b16", d, a);              // uint32_t &d, a
//
// A name that the PTX ISA does not have, or a GB10 does not take, does not compile. rows(name) with ldmatrix(), stmatrix() and movmatrix() does the same at run time.
#ifndef CUDA_EMU_MMA_ROWS_H
#define CUDA_EMU_MMA_ROWS_H

#include "cuda_emu.h"
#include "mma_forms.h"

namespace emu::mma {

// Where the lanes of a warp meet, in the library: first with nothing but the instruction, then with a row or the registers of each.
void rows_met(Lane* const l[32]);
void rows_loaded(Lane* const l[32]);
void rows_stored(Lane* const l[32]);
void rows_moved(Lane* const l[32]);

namespace rows_detail {
inline const uint32_t* meet(WarpFn fn, const Rows& f, const uint32_t (&words)[4]) {
  uint32_t in[6];
  memcpy(in, words, 16);
  const uint64_t p = uint64_t(uintptr_t(&f));
  memcpy(in + 4, &p, 8);
  return warp_op(fn, in, 6).out;
}
// Whether this lane gives the address of a row. The addresses of the others are not looked at.
inline bool gives_a_row(const Rows& f, Rows::What what, const void* p) {
  running_lane();
  if (f.refused) stop(f.refused);
  if (f.what != what) stop("ldmatrix, stmatrix and movmatrix by the name of another instruction");
  if (lane_number() >= uint32_t(f.addresses())) return false;
  check_block(p, size_t(f.bytes()), size_t(f.bytes()), what == Rows::load ? "ldmatrix: a row is outside shared memory or not aligned" : "stmatrix: a row is outside shared memory or not aligned");
  return true;
}
}  // namespace rows_detail

// The lane that gives an address reads or writes the row here, in the caller's code, where a race check sees it.
inline void ldmatrix(const Rows& f, uint32_t* r, const void* p) {
  const bool mine = rows_detail::gives_a_row(f, Rows::load, p);
  uint32_t row[4] = {};
  rows_detail::meet(rows_met, f, row);
  if (mine) memcpy(row, p, size_t(f.bytes()));
  const uint32_t* out = rows_detail::meet(rows_loaded, f, row);
  for (int i = 0; i < f.registers(); i++) r[i] = out[i];
}
inline void stmatrix(const Rows& f, void* p, const uint32_t* r) {
  const bool mine = rows_detail::gives_a_row(f, Rows::store, p);
  uint32_t words[4] = {};
  for (int i = 0; i < f.registers(); i++) words[i] = r[i];
  const uint32_t* out = rows_detail::meet(rows_stored, f, words);
  if (mine) memcpy(p, out, 16);
}
inline void movmatrix(const Rows& f, uint32_t& d, uint32_t a) {
  rows_detail::gives_a_row(f, Rows::move, nullptr);
  const uint32_t words[4] = {a};
  d = rows_detail::meet(rows_moved, f, words)[0];
}

}  // namespace emu::mma

#define CUDA_EMU_ROWS_FORM(NAME)                                             \
  static constexpr ::emu::mma::Rows cuda_emu_form = ::emu::mma::rows(NAME);  \
  static_assert(cuda_emu_form.refused == nullptr, NAME " is no such instruction of a GB10")
#define CUDA_EMU_LDMATRIX(NAME, R, P)                       \
  do {                                                      \
    CUDA_EMU_ROWS_FORM(NAME);                               \
    ::emu::mma::ldmatrix(cuda_emu_form, R, P);              \
  } while (0)
#define CUDA_EMU_STMATRIX(NAME, P, R)                       \
  do {                                                      \
    CUDA_EMU_ROWS_FORM(NAME);                               \
    ::emu::mma::stmatrix(cuda_emu_form, P, R);              \
  } while (0)
#define CUDA_EMU_MOVMATRIX(NAME, D, A)                      \
  do {                                                      \
    CUDA_EMU_ROWS_FORM(NAME);                               \
    ::emu::mma::movmatrix(cuda_emu_form, D, A);             \
  } while (0)

#endif
