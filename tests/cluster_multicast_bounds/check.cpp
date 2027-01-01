// SPDX-License-Identifier: Apache-2.0
// Standalone CPU boundary fixture for __cluster_map_shared_multicast and emu::cluster_multicast_target:
// empty masks, single-block (specified & unspecified) clusters, portable 2D/3D peer-mapped dynamic & static
// shared memory, non-portable 12-block mask/rank limits, fabricated & sm_size=0 address rejections, host-side
// rejection, multi-schedule byte delivery, and a 1-bit wrong-mask fault control.
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"

#include <signal.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>

namespace {
#define T threadIdx.x
#define RANK __clusterRelativeBlockRank()
#define SIZE __clusterSizeInBlocks()
#define META __cluster_barrier_arrive(), __cluster_barrier_wait()

constexpr uint32_t kDynamicBase = 0x400u;
constexpr uint32_t kLibraryStride = 1u << 20;
constexpr uint32_t kBlockStride = 1u << 24;
constexpr size_t kLogicalBytes = 256u;
constexpr size_t kBackingBytes = 8192u;
constexpr size_t kStaticBytes = 73u;

alignas(128) thread_local uint8_t dyn_backing[kBackingBytes];
__shared__ uint8_t static_buf[kStaticBytes];

void region() {
  emu::shared_region(dyn_backing, sizeof dyn_backing);
  (void)static_buf[0];
}

int cases = 0, failures = 0;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "ASSERT FAIL: %s\n", msg);
    _exit(1);
  }
}

void check_ok(const char* label, const std::function<void()>& fn) {
  ++cases;
  int pipefd[2];
  if (pipe(pipefd) != 0) _exit(2);
  std::fflush(nullptr);
  const pid_t pid = fork();
  if (pid < 0) _exit(2);
  if (pid == 0) {
    prctl(PR_SET_DUMPABLE, 0);
    alarm(15);
    dup2(pipefd[1], 2);
    close(pipefd[0]);
    close(pipefd[1]);
    fn();
    _exit(0);
  }
  close(pipefd[1]);
  std::string err;
  char buf[512];
  for (ssize_t n; (n = read(pipefd[0], buf, sizeof buf)) > 0;) err.append(buf, size_t(n));
  close(pipefd[0]);
  int status = 0;
  if (waitpid(pid, &status, 0) != pid) _exit(2);
  const bool ok = WIFEXITED(status) && WEXITSTATUS(status) == 0 && err.empty();
  if (!ok) {
    ++failures;
    std::printf("WRONG %s: status=0x%x stderr=%s\n", label, unsigned(status), err.c_str());
  }
}

void check_abort(const char* label, const char* want_prefix, const std::function<void()>& fn) {
  ++cases;
  int pipefd[2];
  if (pipe(pipefd) != 0) _exit(2);
  std::fflush(nullptr);
  const pid_t pid = fork();
  if (pid < 0) _exit(2);
  if (pid == 0) {
    prctl(PR_SET_DUMPABLE, 0);
    alarm(15);
    dup2(pipefd[1], 2);
    close(pipefd[0]);
    close(pipefd[1]);
    fn();
    _exit(0);
  }
  close(pipefd[1]);
  std::string err;
  char buf[512];
  for (ssize_t n; (n = read(pipefd[0], buf, sizeof buf)) > 0;) err.append(buf, size_t(n));
  close(pipefd[0]);
  int status = 0;
  if (waitpid(pid, &status, 0) != pid) _exit(2);
  const bool aborted = WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
  const std::string full = std::string("cuda_emu: ") + want_prefix;
  if (!aborted || err.rfind(full, 0) != 0) {
    ++failures;
    std::printf("WRONG %s: aborted=%d want=%s got=%s\n", label, int(aborted), want_prefix, err.c_str());
  }
}

void launch(dim3 grid, dim3 cluster, size_t smem_bytes, const std::function<void()>& body, bool non_portable = false) {
  const uint32_t csize = (cluster.x || cluster.y || cluster.z) ? cluster.x * cluster.y * cluster.z : 1u;
  if (csize > 1u) emu::blocks_together(csize, region);
  else emu::blocks_together(1u);
  emu::run_grid(grid, dim3(32, 1, 1), cluster, smem_bytes, body, non_portable);
}

uint32_t run_delivery_launch(const char* block_order, const char* warp_order, uint32_t send_mask) {
  setenv("CUDA_EMU_BLOCK_ORDER", block_order, 1);
  setenv("CUDA_EMU_WARP_ORDER", warp_order, 1);
  constexpr uint32_t kRanks = 8u;
  constexpr uint32_t kPayload = 16u;
  constexpr uint8_t kSentinel = 0xC3u;
  uint8_t observed[kRanks][kPayload] = {};
  launch(dim3(2, 2, 2), dim3(2, 2, 2), kLogicalBytes, [&] {
    if (T < kPayload) dyn_backing[32u + T] = kSentinel;
    META;
    if (RANK == 0u && T == 0u) {
      const uint2 mc = __cluster_map_shared_multicast(dyn_backing + 32u, send_mask);
      for (uint32_t r = 0; r < SIZE; ++r) {
        uint8_t* const dst = static_cast<uint8_t*>(emu::cluster_multicast_target(mc, r));
        if ((send_mask >> r) & 1u) {
          require(dst != nullptr, "included rank returned null");
          for (uint32_t i = 0; i < kPayload; ++i) dst[i] = uint8_t(0x40u + i);
        } else {
          require(dst == nullptr, "excluded rank returned non-null");
        }
      }
    }
    META;
    if (T < kPayload) observed[RANK][T] = dyn_backing[32u + T];
    META;
  });
  uint32_t mismatches = 0;
  constexpr uint32_t kExpectedMask = 0x5Au;  // ranks {1, 3, 4, 6}
  for (uint32_t r = 0; r < kRanks; ++r) {
    const bool expect_written = ((kExpectedMask >> r) & 1u) != 0u;
    for (uint32_t i = 0; i < kPayload; ++i) {
      const uint8_t want = expect_written ? uint8_t(0x40u + i) : kSentinel;
      if (observed[r][i] != want) ++mismatches;
    }
  }
  return mismatches;
}
}  // namespace

int main() {
  region();
  const char kNoBlock[] = "a multicast to a block that the cluster does not have";
  const char kNotAddr[] = "not an address of __cluster_map_shared_multicast";
  const char kHost[] = "a cluster function outside a running lane";

  // 1. Single-block clusters (both specified 1x1x1 and unspecified 0x0x0):
  //    empty mask (0) -> nullptr, mask 1 -> exact own address & dynamic encoding, dynamic + static first/last bytes.
  for (bool specified : {false, true}) {
    const char* name = specified ? "single-block specified 1x1x1 dynamic+static multicast"
                                 : "single-block unspecified 0x0x0 dynamic+static multicast";
    check_ok(name, [specified] {
      const dim3 cluster = specified ? dim3(1, 1, 1) : dim3(0, 0, 0);
      launch(dim3(2, 1, 1), cluster, kLogicalBytes, [specified] {
        if (T != 0u) return;
        require(__clusterDimIsSpecified() == uint32_t(specified), "specified flag mismatch");
        require(SIZE == 1u && RANK == 0u, "single-block size/rank mismatch");
        for (size_t off : {size_t(0), kLogicalBytes - 1u}) {
          uint8_t* const p = dyn_backing + off;
          const uint2 m0 = __cluster_map_shared_multicast(p, 0u);
          require(m0.x == kDynamicBase + uint32_t(off) && m0.y == 0u, "single-block dynamic empty-mask encoding");
          require(emu::cluster_multicast_target(m0, 0u) == nullptr, "single-block empty mask must return null");
          const uint2 m1 = __cluster_map_shared_multicast(p, 1u);
          require(m1.x == kDynamicBase + uint32_t(off) && m1.y == 1u, "single-block dynamic mask-1 encoding");
          require(emu::cluster_multicast_target(m1, 0u) == p, "single-block dynamic mask-1 target");
        }
        for (size_t off : {size_t(0), kStaticBytes - 1u}) {
          uint8_t* const sp = static_buf + off;
          const uint2 s0 = __cluster_map_shared_multicast(sp, 0u);
          require((s0.x / kBlockStride) == 0u && ((s0.x % kBlockStride) / kLibraryStride) >= 1u && s0.y == 0u,
                  "single-block static empty-mask encoding");
          require(emu::cluster_multicast_target(s0, 0u) == nullptr, "single-block static empty mask must return null");
          const uint2 s1 = __cluster_map_shared_multicast(sp, 1u);
          require(emu::cluster_multicast_target(s1, 0u) == sp, "single-block static mask-1 target");
        }
      });
    });
  }

  // 2. Single-block boundary rejections: mask bit 1 (mask=2) and rank=1 must abort.
  check_abort("single-block mask=2 rejected", kNoBlock, [] {
    launch(dim3(1, 1, 1), dim3(1, 1, 1), kLogicalBytes, [] {
      if (T == 0u) (void)emu::cluster_multicast_target(__cluster_map_shared_multicast(dyn_backing, 2u), 0u);
    });
  });
  check_abort("single-block rank=1 rejected", kNoBlock, [] {
    launch(dim3(1, 1, 1), dim3(0, 0, 0), kLogicalBytes, [] {
      if (T == 0u) (void)emu::cluster_multicast_target(__cluster_map_shared_multicast(dyn_backing, 1u), 1u);
    });
  });

  // 3. Portable 2D cluster (2x2x1, SIZE=4): peer-mapped dynamic + static multicast, empty/sparse/full masks.
  check_ok("portable 2x2x1 peer-mapped dynamic+static multicast and empty/sparse/full masks", [] {
    launch(dim3(2, 2, 1), dim3(2, 2, 1), kLogicalBytes, [] {
      if (T == 0u) {
        dyn_backing[0] = uint8_t(0x20u + RANK);
        dyn_backing[kLogicalBytes - 1u] = uint8_t(0x60u + RANK);
        static_buf[0] = uint8_t(0x80u + RANK);
        static_buf[kStaticBytes - 1u] = uint8_t(0xB0u + RANK);
      }
      META;
      if (T == 0u) {
        const uint32_t peer = (RANK + 1u) % SIZE;
        const uint32_t masks[] = {0u, 1u << RANK, 0x5u, 0xAu, 0xFu};
        for (size_t off : {size_t(0), kLogicalBytes - 1u}) {
          uint8_t* const peer_dyn = static_cast<uint8_t*>(__cluster_map_shared_rank(dyn_backing + off, peer));
          for (uint32_t mask : masks) {
            const uint2 mc = __cluster_map_shared_multicast(peer_dyn, mask);
            require(mc.x == peer * kBlockStride + kDynamicBase + uint32_t(off) && mc.y == mask, "peer dynamic encoding");
            for (uint32_t r = 0; r < SIZE; ++r) {
              uint8_t* const got = static_cast<uint8_t*>(emu::cluster_multicast_target(mc, r));
              if ((mask >> r) & 1u) {
                uint8_t* const want = static_cast<uint8_t*>(__cluster_map_shared_rank(dyn_backing + off, r));
                require(got == want, "peer dynamic target pointer mismatch");
                const uint8_t want_val = off == 0 ? uint8_t(0x20u + r) : uint8_t(0x60u + r);
                require(*got == want_val, "peer dynamic target byte mismatch");
              } else {
                require(got == nullptr, "peer dynamic excluded rank not null");
              }
            }
          }
        }
        for (size_t off : {size_t(0), kStaticBytes - 1u}) {
          uint8_t* const peer_st = static_cast<uint8_t*>(__cluster_map_shared_rank(static_buf + off, peer));
          for (uint32_t mask : masks) {
            const uint2 mc = __cluster_map_shared_multicast(peer_st, mask);
            require(mc.x / kBlockStride == peer && ((mc.x % kBlockStride) / kLibraryStride) >= 1u && mc.y == mask,
                    "peer static encoding");
            for (uint32_t r = 0; r < SIZE; ++r) {
              uint8_t* const got = static_cast<uint8_t*>(emu::cluster_multicast_target(mc, r));
              if ((mask >> r) & 1u) {
                uint8_t* const want = static_cast<uint8_t*>(__cluster_map_shared_rank(static_buf + off, r));
                require(got == want, "peer static target pointer mismatch");
                const uint8_t want_val = off == 0 ? uint8_t(0x80u + r) : uint8_t(0xB0u + r);
                require(*got == want_val, "peer static target byte mismatch");
              } else {
                require(got == nullptr, "peer static excluded rank not null");
              }
            }
          }
        }
      }
      META;
    });
  });

  // 4. Non-portable 12-block cluster (3x4x1, SIZE=12): 12-bit mask boundaries (0, 1<<11, 0xFFF) accepted;
  //    bit 12 (0x1000), MSB (0x80000000), and rank=12 rejected.
  check_ok("non-portable 12-block cluster valid masks 0, 1<<11, 0xFFF across all 12 ranks", [] {
    launch(dim3(3, 4, 1), dim3(3, 4, 1), kLogicalBytes, [] {
      if (T == 0u) dyn_backing[kLogicalBytes - 1u] = uint8_t(0xD0u + RANK);
      META;
      if (RANK == 0u && T == 0u) {
        const uint32_t masks[] = {0u, 1u << 11, 0xFFFu};
        for (uint32_t mask : masks) {
          const uint2 mc = __cluster_map_shared_multicast(dyn_backing + (kLogicalBytes - 1u), mask);
          for (uint32_t r = 0; r < 12u; ++r) {
            uint8_t* const got = static_cast<uint8_t*>(emu::cluster_multicast_target(mc, r));
            if ((mask >> r) & 1u) {
              uint8_t* const want = static_cast<uint8_t*>(__cluster_map_shared_rank(dyn_backing + (kLogicalBytes - 1u), r));
              require(got == want && *got == uint8_t(0xD0u + r), "12-block target mismatch");
            } else {
              require(got == nullptr, "12-block excluded rank not null");
            }
          }
        }
      }
      META;
    }, true);
  });
  check_abort("non-portable 12-block mask bit 12 (0x1000) rejected", kNoBlock, [] {
    launch(dim3(3, 4, 1), dim3(3, 4, 1), kLogicalBytes, [] {
      if (RANK == 0u && T == 0u) (void)emu::cluster_multicast_target(__cluster_map_shared_multicast(dyn_backing, 0x1000u), 0u);
      META;
    }, true);
  });
  check_abort("non-portable 12-block MSB mask (0x80000000) rejected", kNoBlock, [] {
    launch(dim3(3, 4, 1), dim3(3, 4, 1), kLogicalBytes, [] {
      if (RANK == 0u && T == 0u) (void)emu::cluster_multicast_target(__cluster_map_shared_multicast(dyn_backing, 0x80000000u), 0u);
      META;
    }, true);
  });
  check_abort("non-portable 12-block rank=12 rejected", kNoBlock, [] {
    launch(dim3(3, 4, 1), dim3(3, 4, 1), kLogicalBytes, [] {
      if (RANK == 0u && T == 0u) (void)emu::cluster_multicast_target(__cluster_map_shared_multicast(dyn_backing, 0xFFFu), 12u);
      META;
    }, true);
  });

  // 5. Fabricated / out-of-range encoded multicast addresses and sm_size == 0 boundary.
  check_abort("fabricated to.x with encoded rank == SIZE rejected", kNotAddr, [] {
    launch(dim3(2, 1, 1), dim3(2, 1, 1), kLogicalBytes, [] {
      if (RANK == 0u && T == 0u) (void)emu::cluster_multicast_target(make_uint2(2u * kBlockStride + kDynamicBase, 1u), 0u);
      META;
    });
  });
  check_abort("fabricated to.x with offset 0x3FF (< kDynamicBase) rejected", kNotAddr, [] {
    launch(dim3(2, 1, 1), dim3(2, 1, 1), kLogicalBytes, [] {
      if (RANK == 0u && T == 0u) (void)emu::cluster_multicast_target(make_uint2(kDynamicBase - 1u, 1u), 0u);
      META;
    });
  });
  check_abort("fabricated to.x with offset 0x400 + sm_size rejected", kNotAddr, [] {
    launch(dim3(2, 1, 1), dim3(2, 1, 1), kLogicalBytes, [] {
      if (RANK == 0u && T == 0u) (void)emu::cluster_multicast_target(make_uint2(kDynamicBase + uint32_t(kLogicalBytes), 1u), 0u);
      META;
    });
  });
  check_abort("sm_size == 0 rejects dynamic multicast target {0x400, 1}", kNotAddr, [] {
    launch(dim3(2, 1, 1), dim3(2, 1, 1), 0u, [] {
      if (RANK == 0u && T == 0u) (void)emu::cluster_multicast_target(make_uint2(kDynamicBase, 1u), 0u);
      META;
    });
  });
  check_ok("sm_size == 0 still accepts static __shared__ multicast", [] {
    launch(dim3(2, 1, 1), dim3(2, 1, 1), 0u, [] {
      if (T == 0u) static_buf[kStaticBytes - 1u] = uint8_t(0x90u + RANK);
      META;
      if (T == 0u) {
        const uint2 mc = __cluster_map_shared_multicast(static_buf + (kStaticBytes - 1u), 3u);
        for (uint32_t r = 0; r < 2u; ++r) {
          uint8_t* const dst = static_cast<uint8_t*>(emu::cluster_multicast_target(mc, r));
          require(dst == static_cast<uint8_t*>(__cluster_map_shared_rank(static_buf + (kStaticBytes - 1u), r)), "smem=0 static target");
          require(*dst == uint8_t(0x90u + r), "smem=0 static value");
        }
      }
      META;
    });
  });

  // 6. Host-side cluster_multicast_target rejection.
  check_abort("host-side cluster_multicast_target rejected", kHost, [] {
    (void)emu::cluster_multicast_target(make_uint2(kDynamicBase, 1u), 0u);
  });

  // 7. Multi-schedule multicast byte delivery on 2x2x2 (SIZE=8) + 1-bit wrong-mask fault control.
  struct Schedule {
    const char* name;
    const char* block_order;
    const char* warp_order;
  };
  const Schedule schedules[] = {
      {"2x2x2 delivery ascending/legacy", "ascending", "legacy"},
      {"2x2x2 delivery descending/ascending", "descending", "ascending"},
      {"2x2x2 delivery seeded:7/descending", "seeded:7", "descending"},
      {"2x2x2 delivery seeded:11/interleaved:6", "seeded:11", "interleaved:6"},
  };
  for (const Schedule& s : schedules) {
    check_ok(s.name, [s] {
      const uint32_t mismatches = run_delivery_launch(s.block_order, s.warp_order, 0x5Au);
      require(mismatches == 0u, "multicast delivery mismatch");
    });
  }
  check_ok("wrong-mask 1-bit fault control detects 16 corrupted bytes", [] {
    const uint32_t mismatches = run_delivery_launch("ascending", "legacy", 0x5Au ^ (1u << 2));
    require(mismatches == 16u, "expected exactly 16 mismatched bytes on rank 2");
  });

  if (failures) {
    std::printf("FAILED %d/%d cases\n", failures, cases);
    return 1;
  }
  std::printf("OK: %d/%d cluster multicast boundary cases passed (CPU-only; wrong-mask control: 16 corrupted bytes detected)\n", cases, cases);
  return 0;
}
