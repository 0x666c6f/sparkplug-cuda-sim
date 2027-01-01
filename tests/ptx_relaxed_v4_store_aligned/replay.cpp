// SPDX-License-Identifier: Apache-2.0
#include "cuda_builtins.h"
#include "ptx_traps.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

struct alignas(16) Journal {
  unsigned char window[64];
  unsigned phase;
  unsigned global;
  unsigned residue;
};

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const unsigned offset = std::strtoul(argv[1], nullptr, 10);
  if (offset != 16 && offset != 32) return 2;
  const int fd = open(argv[2], O_RDWR);
  if (fd < 0) return 2;
  void* const backing = mmap(nullptr, sizeof(Journal), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  close(fd);
  if (backing == MAP_FAILED) return 2;
  auto* const journal = static_cast<Journal*>(backing);
  alignas(128) static unsigned char shared[8192];
  emu::shared_region(shared, sizeof shared);
  emu::run_grid(1, 1, 0, [&] {
    auto* const dst = journal->window + offset;
    journal->global = !emu::in_shared(dst) && !emu::in_local(dst);
    journal->residue = reinterpret_cast<uintptr_t>(dst) & 15;
    journal->phase = 1;
    asm volatile("st.relaxed.gpu.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(dst), "r"(1u), "r"(0x7ff00000u), "r"(0u), "r"(0x80000000u) : "memory");
    journal->phase = 2;
  });
  return munmap(backing, sizeof(Journal)) != 0;
}
