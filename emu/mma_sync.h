// SPDX-License-Identifier: Apache-2.0
// Every matrix product that a GB10 (sm_121a) has for registers, by its PTX name, with the words that a GB10 gives (tests/mma_forms/README.md).
// Opt in by including this header; outside API 1.
//
//   CUDA_EMU_MMA("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32", d, a, b, c);
//   CUDA_EMU_MMA("mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32", d, a, b, c, metadata, 1);
//   CUDA_EMU_MMA("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0",
//                d, a, b, c, scale_a, {0, 1}, scale_b, {2, 3});
//
// The operands stand in the order of PTX. Each of d, a, b and c points to the registers of the running lane, 32 bits or a double each, and D may be C's place.
// A name that the PTX ISA does not have, or a GB10 does not take, does not compile. form(name) with sync() does the same at run time, and stops there.
#ifndef CUDA_EMU_MMA_SYNC_H
#define CUDA_EMU_MMA_SYNC_H

#include "cuda_emu.h"
#include "mma_forms.h"

namespace emu::mma {

// {byte-id, thread-id}: which byte of whose scale word is the first scale.
struct Pick {
  uint32_t byte, thread;
};

// One lane's call.
struct Call {
  const Form* form;
  void* d;
  const void *a, *b, *c;
  uint32_t metadata = 0, selector = 0;  // operands e and f of mma.sp
  uint32_t scale_a = 0;
  Pick pick_a = {0, 0};
  uint32_t scale_b = 0;
  Pick pick_b = {0, 0};
  bool sparse = false, scaled = false;  // which operands the caller gave
};
void sync(const Call& call);
// D = C + A B of a whole fragment of m16n8 with block scales, without lanes: C and D in rows, A in rows of k codes and B in columns of k codes, and up to 4 scales for each.
void fragment(const Form& f, uint32_t (*sum)[8], const uint8_t* a, const uint8_t* b, const uint8_t* scale_a, const uint8_t* scale_b);

inline void sync(const Form& f, void* d, const void* a, const void* b, const void* c) { sync(Call{&f, d, a, b, c}); }
inline void sync(const Form& f, void* d, const void* a, const void* b, const void* c, uint32_t metadata, uint32_t selector) {
  Call call{&f, d, a, b, c, metadata, selector};
  call.sparse = true;
  sync(call);
}
inline void sync(const Form& f, void* d, const void* a, const void* b, const void* c, uint32_t scale_a, Pick pick_a, uint32_t scale_b, Pick pick_b) {
  Call call{&f, d, a, b, c, 0, 0, scale_a, pick_a, scale_b, pick_b};
  call.scaled = true;
  sync(call);
}
inline void sync(const Form& f, void* d, const void* a, const void* b, const void* c, uint32_t metadata, uint32_t selector, uint32_t scale_a, Pick pick_a,
                 uint32_t scale_b, Pick pick_b) {
  Call call{&f, d, a, b, c, metadata, selector, scale_a, pick_a, scale_b, pick_b};
  call.sparse = call.scaled = true;
  sync(call);
}

}  // namespace emu::mma

#define CUDA_EMU_MMA(NAME, ...)                                                        \
  do {                                                                                 \
    static constexpr ::emu::mma::Form cuda_emu_form = ::emu::mma::form(NAME);          \
    static_assert(cuda_emu_form.refused == nullptr, NAME " is not a matrix product of a GB10"); \
    ::emu::mma::sync(cuda_emu_form, __VA_ARGS__);                                      \
  } while (0)

#endif
