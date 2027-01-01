// SPDX-License-Identifier: Apache-2.0
// Emulator replay of GB10 job 4032 (probe.cu): ctaMask-1 multicast in explicit 1x1x1 clusters.
// Both GB10 repetitions must agree; the emulator must match them bit for bit under 4 schedules;
// a wrong-target control (slot 24 instead of 16) must differ in exactly 64 words.
#define CUDA_EMU_ENABLE_CLUSTER
#define CUDA_EMU_ATOMIC_ADD_U32
#define CUDA_EMU_THREADFENCE
#include "cuda_builtins.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

namespace {
constexpr uint32_t kBlocks = 4u;
constexpr uint32_t kSmemBytes = 256u;
constexpr uint32_t kSmemWords = 64u;
constexpr uint32_t kFirst = 4u;
constexpr uint32_t kDump = kSmemWords - kFirst;
constexpr uint32_t kPayload = 8u;
constexpr uint32_t kSlot = 16u;
constexpr uint32_t kWrongSlot = 24u;
constexpr uint32_t kEncodeWords = 9u;

alignas(128) thread_local uint32_t smem[2048];
void region() { emu::shared_region(smem, sizeof smem); }

uint32_t guard_word(uint32_t b, uint32_t w) { return 0xC5000000u | (b << 16) | w; }
uint32_t payload_word(uint32_t b, uint32_t i) { return 0x5A000000u | (b << 16) | (0x1100u * (i + 1u)) | i; }

void launch(const std::function<void()>& body) {
  emu::blocks_together(1u, region);
  emu::run_grid(dim3(kBlocks), dim3(32u), dim3(1u, 1u, 1u), kSmemBytes, body);
}

std::vector<uint32_t> emu_encode() {
  std::vector<uint32_t> out(kBlocks * kEncodeWords, 0u);
  launch([&] {
    if (threadIdx.x != 0u) return;
    uint8_t* const base = reinterpret_cast<uint8_t*>(smem);
    uint32_t* const o = out.data() + blockIdx.x * kEncodeWords;
    const uint32_t offs[3] = {0u, 32u, kSmemBytes - 1u};
    for (int i = 0; i < 3; ++i) {
      const uint2 m = __cluster_map_shared_multicast(base + offs[i], 1u);
      o[2 * i] = m.x;
      o[2 * i + 1] = m.y;
    }
    o[6] = __clusterSizeInBlocks();
    o[7] = __clusterRelativeBlockRank();
    o[8] = __cluster_map_shared_multicast(smem, 1u).x;  // shared-window address of smem[0]
  });
  return out;
}

std::vector<uint32_t> emu_deliver(uint32_t slot) {
  std::vector<uint32_t> out(kBlocks * kDump, 0u);
  std::vector<uint32_t> payload(kBlocks * kPayload);
  for (uint32_t b = 0; b < kBlocks; ++b)
    for (uint32_t i = 0; i < kPayload; ++i) payload[b * kPayload + i] = payload_word(b, i);
  launch([&] {
    const uint32_t b = blockIdx.x;
    if (threadIdx.x == 0u) {
      for (uint32_t w = kFirst; w < kSmemWords; ++w) smem[w] = guard_word(b, w);
      smem[0] = kPayload * sizeof(uint32_t);  // expect_tx bytes
    }
    __cluster_barrier_arrive();
    __cluster_barrier_wait();
    if (threadIdx.x == 5u) {
      const uint2 a = __cluster_map_shared_multicast(smem + slot, 1u);
      const uint2 m = __cluster_map_shared_multicast(smem, 1u);
      void* const dst = emu::cluster_multicast_target(a, 0u);
      void* const bar = emu::cluster_multicast_target(m, 0u);
      if (!dst || !bar || emu::cluster_multicast_target(make_uint2(a.x, 0u), 0u) != nullptr) {
        std::fprintf(stderr, "mask-1 target resolution failed\n");
        std::abort();
      }
      std::memcpy(dst, payload.data() + b * kPayload, kPayload * sizeof(uint32_t));
      __threadfence_cluster();
      atomicAdd(static_cast<uint32_t*>(bar), uint32_t(-int32_t(kPayload * sizeof(uint32_t))));
    }
    __syncwarp();  // as in tests/cluster_multicast_2x2x1_probe: the emulator switches lanes only at sync points
    if (threadIdx.x == 0u) {
      while (*(volatile uint32_t*)smem) __threadfence_cluster();
      __threadfence_cluster();
    }
    __syncthreads();
    __cluster_barrier_arrive();
    __cluster_barrier_wait();
    if (threadIdx.x == 0u)
      for (uint32_t i = 0; i < kDump; ++i) out[b * kDump + i] = smem[kFirst + i];
  });
  return out;
}

struct Case {
  std::string name;
  int rep = -1, launch = -1, sync = -1;
  std::vector<uint32_t> words;
};

std::vector<Case> load(const char* path) {
  std::ifstream in(path);
  if (!in) {
    std::fprintf(stderr, "cannot open %s\n", path);
    std::exit(1);
  }
  std::vector<Case> out;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream ss(line);
    std::string tag, name, rtok, ltok, stok, ctok;
    if (!(ss >> tag >> name >> rtok >> ltok >> stok >> ctok) || tag != "case" || rtok.rfind("rep=", 0) ||
        ltok.rfind("launch=", 0) || stok.rfind("sync=", 0) || ctok.rfind("count=", 0)) {
      std::fprintf(stderr, "bad line in %s\n", path);
      std::exit(1);
    }
    Case c;
    c.name = name;
    c.rep = std::stoi(rtok.substr(4));
    c.launch = std::stoi(ltok.substr(7));
    c.sync = std::stoi(stok.substr(5));
    const size_t count = std::stoull(ctok.substr(6));
    uint32_t w = 0;
    while (ss >> std::hex >> w) c.words.push_back(w);
    if (c.words.size() != count) {
      std::fprintf(stderr, "word count mismatch for %s\n", name.c_str());
      std::exit(1);
    }
    out.push_back(std::move(c));
  }
  return out;
}

size_t diff(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
  if (a.size() != b.size()) return a.size() + b.size();
  size_t d = 0;
  for (size_t i = 0; i < a.size(); ++i) d += a[i] != b[i];
  return d;
}
}  // namespace

int main(int argc, char** argv) {
  region();
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s gb10-4032.txt\n", argv[0]);
    return 2;
  }
  const std::vector<Case> g = load(argv[1]);
  const char* const names[4] = {"encode_1x1x1_mask1", "deliver_1x1x1_mask1", "encode_1x1x1_mask1",
                                "deliver_1x1x1_mask1"};
  const size_t sizes[4] = {kBlocks * kEncodeWords, kBlocks * kDump, kBlocks * kEncodeWords, kBlocks * kDump};
  if (g.size() != 4u) {
    std::fprintf(stderr, "expected 4 GB10 cases, got %zu\n", g.size());
    return 1;
  }
  for (size_t i = 0; i < 4u; ++i) {
    if (g[i].name != names[i] || g[i].rep != int(i / 2u) || g[i].launch != 0 || g[i].sync != 0 ||
        g[i].words.size() != sizes[i]) {
      std::fprintf(stderr, "GB10 case %zu malformed\n", i);
      return 1;
    }
  }
  if (diff(g[0].words, g[2].words) || diff(g[1].words, g[3].words)) {
    std::fprintf(stderr, "GB10 repetitions disagree\n");
    return 1;
  }
  const char* const sched[4][2] = {
      {"ascending", "legacy"}, {"descending", "ascending"}, {"seeded:7", "descending"}, {"seeded:11", "interleaved:6"}};
  for (const auto& s : sched) {
    setenv("CUDA_EMU_BLOCK_ORDER", s[0], 1);
    setenv("CUDA_EMU_WARP_ORDER", s[1], 1);
    const size_t de = diff(emu_encode(), g[0].words), dd = diff(emu_deliver(kSlot), g[1].words);
    if (de || dd) {
      std::fprintf(stderr, "GB10 mismatch (%s/%s): encode %zu, deliver %zu words\n", s[0], s[1], de, dd);
      return 1;
    }
  }
  setenv("CUDA_EMU_BLOCK_ORDER", "ascending", 1);
  setenv("CUDA_EMU_WARP_ORDER", "legacy", 1);
  const size_t wrong = diff(emu_deliver(kWrongSlot), g[1].words);
  if (wrong != 64u) {
    std::fprintf(stderr, "wrong-target control: expected 64 differing words, got %zu\n", wrong);
    return 1;
  }
  std::printf(
      "OK: 1x1x1 mask-1 multicast matches GB10 job 4032 (2 repetitions, 4 schedules, %zu words); "
      "wrong-target control caught 64 words\n",
      sizes[0] + sizes[1]);
  return 0;
}
