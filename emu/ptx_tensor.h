// SPDX-License-Identifier: Apache-2.0
// What tools/inline_ptx.py calls for the matrix products and row instructions of PTX (mma_sync.h, mma_rows.h). Not for use by hand.
#ifndef CUDA_EMU_PTX_TENSOR_H
#define CUDA_EMU_PTX_TENSOR_H

#include "mma_rows.h"
#include "mma_sync.h"

namespace emu::ptx {

// Whether the asm statement gave as many registers as the instruction has.
template <class T, size_t D, size_t A, size_t B, size_t C>
constexpr bool fits(const mma::Form& f, const T (&)[D], const T (&)[A], const T (&)[B], const T (&)[C]) {
  constexpr int words = sizeof(T) / 4;
  return !f.refused && f.d_words() == int(D) * words && f.a_words() == int(A) * words && f.b_words() == int(B) * words && f.c_words() == int(C) * words;
}

// The row of a lane. Only the first lanes of a warp give one, and what the others have in the register does not count.
inline void* row(const mma::Rows& f, uint32_t address) {
  running_lane();
  if (lane_number() >= uint32_t(f.addresses())) return nullptr;
  const uint32_t offset = address - uint32_t(uintptr_t(B.sm));
  if (B.sm && offset < B.sm_size) return B.sm + offset;
  if (uint8_t* const variable = in_variable(address, 1, true)) return variable;  // one with a size of its own, known to the race check
  void* const p = variable_at(address, 1);
  if (!p) stop("ldmatrix or stmatrix: an address outside the launch's shared memory");
  return p;
}
inline void* row(const mma::Rows&, uint64_t address) { return reinterpret_cast<void*>(uintptr_t(address)); }

}  // namespace emu::ptx

#endif
