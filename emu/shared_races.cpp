/* Opt-in byte race detection for dynamic shared memory and explicitly registered global memory.
 * Vector clocks model program order and the actual participants of block/warp barriers. Host scheduling of blocks
 * is NOT a grid memory fence; shuffles, ballots, ldmatrix, mma and relaxed atomics do not synchronize other bytes.
 * Fences do, with a word between them: docs/CUDA_SCOPE.md. */
#include "shared_races.h"

#include <algorithm>
#include <array>
#include <bitset>
#include <link.h>
#include <map>
#include <unordered_map>
#include <unordered_set>

#define CUDA_EMU_NO_KERNEL
#include "cuda_emu.h"

/* The marks of the files that were not compiled for the check, what the trial stores of the others write, and a
 * function of the compiler's own runtime. */
extern "C" __attribute__((weak, visibility("hidden"))) const char __start_emu_unchecked[], __stop_emu_unchecked[];
extern "C" __attribute__((weak, visibility("hidden"))) const volatile char __start_emu_checked[], __stop_emu_checked[];
extern "C" __attribute__((weak, visibility("hidden"))) const char __start_emu_own[], __stop_emu_own[];  // the image of what CUDA_EMU_OWN marks
extern "C" __attribute__((weak, visibility("hidden"))) void (*const __start_emu_names[])(), (*const __stop_emu_names[])();
extern "C" __attribute__((weak)) void __tsan_acquire(void*);

namespace emu {
namespace {

enum Kind { READ, WRITE, ATOMIC_READ, ATOMIC_WRITE, COPY, VOLATILE_READ }; // COPY: a cp.async reads its source
bool atomic(Kind k) { return k == ATOMIC_READ || k == ATOMIC_WRITE; }
/* Accesses to one object that do not race with each other, whatever orders them. A volatile store counts as a plain one. */
bool strong(Kind k) { return atomic(k) || k == VOLATILE_READ; }
bool writes(Kind k) { return k == WRITE || k == ATOMIC_WRITE; }
struct Access {
  uint64_t when, block; // per-lane logical time, unique CTA instance in this launch
  uint32_t thread;
  uint3 idx;
  Kind kind;
  bool row;
  uintptr_t code, base;
  size_t size;
  bool own_block = false; // an atomic whose name ends in _block: it holds between the lanes of a block alone
  uint64_t turn = 0; // of an ATOMIC_WRITE: how many atomics the word has had, with this one
  uintptr_t tied = 0; // of a cp.async that an mbarrier tracks: the name of its lane, and `turn` is how often that lane has tied copies to one
  bool store = false; // an ATOMIC_WRITE that does not read the word
  bool own_cluster = false; // an atomic that holds between the blocks of a cluster alone
  uint64_t cluster = 0;     // of its block
};
using Record = std::shared_ptr<const Access>;

// One memory event is shared across every byte that it touches. Keep an inline read/atomic record for the common
// single-actor case; allocate an overflow list only for genuinely independent readers/atomics.
struct Byte {
  Record write, first;
  std::vector<Record> more;
  // What saves a look at each of them:
  uint32_t full : 30;    // keep() leaves a long `more` as it is until it has this size
  uint32_t updated : 1;  // an atomic is among them. If not, a read does not conflict with any
  uint32_t mixed : 1;    // not all are strong accesses to one object. If they are, another such access does not conflict with any
  uint32_t phase = 0;    // the low bits of State::phase at the last access. In shared memory a block barrier orders all accesses of a phase before
  Byte() : full(0), updated(0), mixed(0) {}
};
constexpr size_t kPageBytes = 256;
constexpr uint64_t kSeveral = UINT64_MAX;
struct Page {
  std::array<Byte, kPageBytes> bytes;
  uint64_t block = 0, phase = 0; // the CTA of all writes in this launch, 0 if there is none, or kSeveral, and the phase of the last one
};
struct GlobalRegion {
  uintptr_t base;
  size_t size;
  std::unordered_map<size_t, std::unique_ptr<Page>> pages;
};

/* Where the sources of the cp.async in flight are: bounds, and one bit for each 16-byte line, folded to 4096 bits. It may name more
 * places and never fewer, so a store outside needs no look at the copies. */
struct Sources {
  static constexpr size_t kLines = 4096;
  uintptr_t low = UINTPTR_MAX, high = 0; // first and last byte
  std::bitset<kLines> lines;
  static size_t bit(uintptr_t line) { return (line ^ line / kLines) % kLines; }
  void clear() { *this = Sources{}; }
  void add(const Copy& c) {
    if (!c.bytes) return;
    const uintptr_t first = (uintptr_t)c.src, last = first + std::min<uintptr_t>(c.bytes - 1u, UINTPTR_MAX - first);
    low = std::min(low, first);
    high = std::max(high, last);
    if (last / 16u - first / 16u >= kLines) lines.set();
    else for (uintptr_t i = first / 16u; i <= last / 16u; ++i) lines.set(bit(i));
  }
  bool may_have(uintptr_t first, size_t n) const { // the caller has checked that first + n does not overflow
    const uintptr_t last = first + (n - 1u);
    if (last < low || first > high) return false;
    if (last / 16u - first / 16u >= 64u) return true; // a long store: look at the copies
    for (uintptr_t i = first / 16u; i <= last / 16u; ++i)
      if (lines.test(bit(i))) return true;
    return false;
  }
};

/* Fences. __threadfence is a fence.sc of PTX, and any two of those whose scopes name each other's lane have an order. Take a fence F, a write W of a word that F
 * is before, a read R of that word that gets W's value or that of a later atomic on it, and a fence G that R is before. "Before" is the order of the lane and of
 * the barriers. If G came first, R would be before W and could not see it. So F came first, and all before F is before all behind G.
 * An atomic that a read has seen is also before all that the read is before, without a fence, but it brings nothing else along.
 * A Clock tells for each block which events of its lanes are known, and for each word how many of its atomics were seen.
 *
 * Release and acquire are those of C++. A release brings all that is before it to who acquires its value, or that of an atomic which updated it since: a store that is no
 * release ends that. A relaxed read has it for the next fence of its lane, and what is before a fence goes with every write behind it, for an acquire too. */
using Times = std::shared_ptr<const std::vector<uint64_t>>;
struct Known {
  std::map<uint64_t, Times> blocks;
  std::map<uintptr_t, uint64_t> seen;
};
using Clock = std::shared_ptr<const Known>;
struct Fences {
  Clock past;                 // what is before the lane now, of the blocks before this one, and the atomics it has seen
  std::vector<std::pair<uintptr_t, uint64_t>> recent;  // atomics seen that are not in `past` yet, each word once: a copy for each would be slow
  // What is before a fence that is before the lane now: any fence, those that other blocks of the cluster take part in, and those that all blocks do.
  Clock block, cluster, grid;
  Clock got_block, got_cluster, got_grid;  // the same of the writes that the lane has seen, for its next fence
};
/* What a write of this word brings to its reader. */
struct Word {
  size_t size;
  std::vector<std::pair<uint64_t, Clock>> block;    // for each block that still runs and has updated it
  std::vector<std::pair<uint64_t, Clock>> cluster;  // for each cluster with a block that has
  Clock grid;
  uint64_t turns = 0;
  // What the value that it has now brings to an acquire: to any, and of fences with a smaller scope to those in the last writer's block or cluster.
  Clock released, in_block, in_cluster;
  uint64_t by_block = 0, by_cluster = 0;    // who released all of `released`, 0 if there were several
  uint64_t last_block = 0, last_cluster = 0;
};
/* What all blocks of a launch have together. Those of emu::blocks_together have a host thread each, but one runs at a time, and the turn that one hands on orders
 * what the host threads do here. So this needs no lock. */
struct Launch {
  std::vector<GlobalRegion> regions;
  uint64_t blocks = 0, checked = 0, global_checked = 0;
  bool fences = false;  // a lane has passed a fence
  bool words_used = false;  // there was a fence or an atomic. Before that what the lanes know through fences is not looked at
  std::unordered_map<uintptr_t, Word> words;  // by address
  std::unordered_set<uint64_t> running;       // the blocks that have not ended, and perhaps some that have
  std::map<std::pair<uint64_t, uint64_t>, Clock> barriers;  // by cluster and generation of its barrier: what is before the arrivals
  std::unordered_set<uint64_t> fenced;        // blocks with a fence or a cluster barrier: only their events can be known in another block
};
/* What a block has. */
struct State {
  Launch own;
  Launch* all = &own;  // on the host thread of one of several blocks: that of the launch
  std::vector<Byte> bytes;
  // The 4-byte words of shared memory where a cp.async may be in flight: perhaps more, never fewer. A block has at most 101376 bytes.
  std::bitset<101376 / 4> landing;
  bool into_variables = false;  // the same for `__shared__` variables: a copy into one was issued in this block
  // The lanes that issued a cp.async in this block, each once. One without a copy in flight leaves the list when it is next read.
  std::vector<const Fiber*> copying;
  std::vector<uint8_t> listed; // by thread: whether it is in `copying`
  Sources sources; // of these copies, except perhaps the last one of `issuing`
  const Fiber* issuing = nullptr; // races_store() runs just before emu::copy_async() queues the copy
  bool waited = false; // a copy may have left a queue since `sources` was made
  // Full block/warp barriers have a compact exact representation (one local epoch per lane, plus its snapshots).
  // Allocate dense vector clocks only in a CTA phase that actually uses a partial mask.
  std::vector<uint64_t> local, block_clock, warp_clock, clocks, joined;
  bool dense = false;
  uint32_t threads = 0;
  uint64_t block = 0;
  uint64_t phase = 0; // goes up at each block barrier
  bool in_check = false;
  bool own_block = false;  // the next atomic is one of a block
  bool own_cluster = false;  // or of a cluster
  std::vector<Fences> lanes;
  uint64_t cluster = 0;       // which one, and no other of the launch has this number
  const std::vector<void*>* peers = nullptr;  // the State of each block of the cluster, by rank, if it has more than one
  uintptr_t shared_base = 0;  // of the block's shared memory, for the others of the cluster
  // mbarriers, by address: what is before the arrivals of the phase that goes on, and before those of the last one that ended.
  struct Known {
    std::vector<uint64_t> clock;
    Fences fences;
  };
  std::map<uintptr_t, std::array<Known, 2>> meetings;
  // The `__shared__` variables with a size of their own: the thread-local memory of the program, on this host thread. What the emulator keeps there has CUDA_EMU_OWN, or is used only by functions with CUDA_EMU_UNSEEN.
  uintptr_t variables = 0;
  size_t variable_bytes = 0;
  // The emulator's own part of that. A template of the standard library is once in a program, so the library may run the checked copy of a kernel's file on it.
  size_t skipped = 0, skipped_bytes = 0;
  std::unordered_map<size_t, std::unique_ptr<std::array<Byte, kPageBytes>>> variable_pages;
  std::vector<uint64_t> ties; // by thread: how often it has tied copies to an mbarrier
  uint64_t tied = 0;          // the next access is of such a copy: its `turn`
};
/* That of this host thread. A thread_local State out here has a constructor, so each use would call the function that asks whether it has run: a third of the time
 * of a program under the check. A plain pointer needs no such call. Where a function uses S often, it reads it once. */
State& start();
CUDA_EMU_OWN thread_local State* started = nullptr;
inline State& state_here() { return __builtin_expect(started != nullptr, 1) ? *started : start(); }
State& start() {
  CUDA_EMU_OWN thread_local State made;
  return *(started = &made);
}
#define S (state_here())

/* The trial store of a file compiled for the check, until it arrives, and whether one did not. */
const volatile void* trial = nullptr;
bool silent = false;

/* Not the address of a word: a device has none that high. */
uintptr_t tied_lane(uint32_t thread) { return uintptr_t(1) << 63 | uintptr_t(S.block) << 10 | thread; }

uint64_t* clock(uint32_t thread) { return &S.clocks[size_t(thread) * S.threads]; }

void see(Known& sum, uintptr_t word, uint64_t turns) {
  uint64_t& mine = sum.seen[word];
  mine = std::max(mine, turns);
}
void add(Known& sum, const Known& b) {
  for (const auto& [word, turns] : b.seen) see(sum, word, turns);
  for (const auto& [block, times] : b.blocks) {
    Times& mine = sum.blocks[block];
    if (!mine || mine == times) {
      mine = times;
      continue;
    }
    auto latest = std::make_shared<std::vector<uint64_t>>(*mine);
    for (size_t t = 0; t < latest->size(); ++t) (*latest)[t] = std::max((*latest)[t], (*times)[t]);
    mine = std::move(latest);
  }
}
Clock both(const Clock& a, const Clock& b) {
  if (!a || a == b) return b;
  if (!b) return a;
  auto sum = std::make_shared<Known>(*a);
  add(*sum, *b);
  return sum;
}

// Puts `recent` of the lanes into one new `past`, or gives the old one if there is nothing new.
struct Sum {
  Clock one;
  std::shared_ptr<Known> many;
  const Known* last = nullptr;
  Known& own() {
    if (!many) many = one ? std::make_shared<Known>(*one) : std::make_shared<Known>();
    return *many;
  }
  void take(const Clock& c) {
    if (!c || c == one || c.get() == last) return;
    if (!one && !many) one = c;
    else add(own(), *c);
    last = c.get();
  }
  Clock all() const { return many ? Clock(many) : one; }
};
void settle(Fences& f) {
  if (f.recent.empty()) return;
  Sum sum;
  sum.take(f.past);
  for (const auto& [word, turns] : f.recent) see(sum.own(), word, turns);
  f.past = sum.all();
  f.recent.clear();
}
uint64_t seen(const Fences& f, uintptr_t word) {
  for (const auto& [w, turns] : f.recent)
    if (w == word) return turns; // never less than in `past`
  if (!f.past) return 0;
  const auto found = f.past->seen.find(word);
  return found == f.past->seen.end() ? 0 : found->second;
}

bool ordered(const Access& a, uint32_t thread) {
  if (a.block == S.block) {
    if (S.dense ? a.when <= clock(thread)[a.thread]
                : a.thread == thread || a.when <= S.block_clock[a.thread] || (a.thread / 32u == thread / 32u && a.when <= S.warp_clock[a.thread]))
      return true;
  } else if (S.all->words_used && S.lanes[thread].past) {
    const auto& blocks = S.lanes[thread].past->blocks;
    const auto known = blocks.find(a.block);
    if (known != blocks.end() && a.when <= (*known->second)[a.thread]) return true;
  }
  return a.turn && S.all->words_used && a.turn <= seen(S.lanes[thread], a.tied ? a.tied : a.base);
}

bool same_atomic_object(const Access& a, const Access& b) {
  return a.base == b.base && a.size == b.size;
}

bool equivalent(const Access& a, const Access& b) {
  return a.kind == b.kind && a.own_block == b.own_block && a.own_cluster == b.own_cluster && (!a.own_cluster || a.cluster == b.cluster) && a.store == b.store && (!strong(a.kind) || same_atomic_object(a, b));
}

// Within one kind/object, a later causally ordered record dominates its predecessors: every future lane that
// orders the later record orders those predecessors, too. No such compression for *different* access kinds.
// The equivalent record of a CTA that has ended is unordered with every other CTA and answers for all equivalent records. Not if that CTA had a fence.
// Of the atomics on an object the last one answers for all: who has seen it, or is behind it, has it for those before it too.
// A record that is dominated and still there does no harm: who races with it races with the later one too. So a long list is gone through only when
// it has doubled, or each of many lanes that read a byte would look at all those before it.
void keep(Byte& b, const Record& n) {
  b.updated |= writes(n->kind);
  b.mixed |= !strong(n->kind) || n->own_block || n->own_cluster || (b.first && !same_atomic_object(*n, *b.first));
  const auto foreign = [&](const Record& r) {
    return r && r->block != S.block && !S.all->running.count(r->block) && !S.all->fenced.count(r->block) && equivalent(*r, *n);
  };
  constexpr uint32_t kShort = 8;
  if (b.more.size() >= kShort && b.more.size() < b.full && !foreign(b.first)) {
    b.more.push_back(n);
    return;
  }
  if (n->turn && !n->tied && !n->store) {
    const auto before = [&](const Record& r) { return r && equivalent(*r, *n); };
    if (before(b.first)) b.first.reset();
    b.more.erase(std::remove_if(b.more.begin(), b.more.end(), before), b.more.end());
  }
  if (foreign(b.first)) return;
  for (const Record& r : b.more)
    if (foreign(r)) return;
  const auto dominated = [&](const Record& r) {
    return r && equivalent(*r, *n) && ordered(*r, n->thread);
  };
  if (dominated(b.first)) b.first.reset();
  b.more.erase(std::remove_if(b.more.begin(), b.more.end(), dominated), b.more.end());
  if (!b.first)
    b.first = n;
  else
    b.more.push_back(n);
  b.full = uint32_t(2u * b.more.size()) & 0x3FFFFFFFu;
}

// Intersect without pointer arithmetic or overflow on unchecked addresses. The upper endpoint is exclusive.
bool intersects(uintptr_t a, size_t an, uintptr_t b, size_t bn) {
  return an && bn && (a <= b ? b - a < an : a - b < bn);
}

struct Place {
  uintptr_t code, file;
};
int place(dl_phdr_info* object, size_t, void* out) {
  Place& p = *(Place*)out;
  for (int i = 0; i < object->dlpi_phnum; i++) {
    const auto& h = object->dlpi_phdr[i];
    if (h.p_type == PT_LOAD && p.code - (object->dlpi_addr + h.p_vaddr) < h.p_memsz) p.file = p.code - object->dlpi_addr;
  }
  return p.file != 0;
}

/* "write (code 0x1234)", as addr2line takes it. */
void name(char (&text)[48], Kind kind, const Access& a) {
  Place p{a.code, 0};
  dl_iterate_phdr(place, &p);
  if (a.row)
    snprintf(text, sizeof text, "ldmatrix");
  else if (kind == COPY)
    snprintf(text, sizeof text, "cp.async");
  else
    snprintf(text, sizeof text, "%s (code 0x%llx)", kind == READ || kind == VOLATILE_READ ? "read" : kind == WRITE ? "write" : "atomic", (unsigned long long)p.file);
}

[[noreturn]] void race(const char* space, size_t at, const Access& now, const Access& a, size_t region) {
  char mine[48], other[48], text[384];
  name(mine, now.kind, now);
  name(other, a.kind, a);
  snprintf(text, sizeof text, "a data race in %s at byte %llu: no barrier %sorders this %s and the %s by thread %u (block %u.%u.%u)",
           space, (unsigned long long)at, S.all->fences ? "or fence " : "", mine, other, a.thread, a.idx.x, a.idx.y, a.idx.z);
  if (region != SIZE_MAX) {
    const size_t used = strlen(text);
    snprintf(text + used, sizeof text - used, "; global registration %llu", (unsigned long long)region);
  }
  stop(text);
}

void conflict(const char* space, size_t at, const Access& n, const Record& r, size_t region) {
  if (!r || (!writes(n.kind) && !writes(r->kind))) return;
  // CUDA's supported relaxed atomic accesses to the same aligned object do not race with one another. Overlapping
  // differently-sized objects are not covered by that guarantee. An atomic operation is not a barrier for plain memory.
  if (strong(n.kind) && strong(r->kind) && same_atomic_object(n, *r) && (n.block == r->block || !(n.own_block || r->own_block)) &&
      (n.cluster == r->cluster || !(n.own_cluster || r->own_cluster)))
    return;
  if (!ordered(*r, n.thread)) race(space, at, n, *r, region);
}

void byte_access(Byte& b, const char* space, size_t at, const Record& n, size_t region = SIZE_MAX) {
  State& here = S;
  if (region != SIZE_MAX || here.peers || b.phase == uint32_t(here.phase)) {  // a barrier of this block says nothing of another one's access
    conflict(space, at, *n, b.write, region);
    const bool strong_all = strong(n->kind) && !n->own_block && !b.mixed && !n->own_cluster && b.first && same_atomic_object(*n, *b.first);
    if (!strong_all && (b.updated || writes(n->kind))) {
      conflict(space, at, *n, b.first, region);
      for (const Record& r : b.more) conflict(space, at, *n, r, region);
    }
  }
  if (n->kind == WRITE) {
    // All earlier accesses to this byte that conflict are ordered; a plain write dominates every earlier access.
    b = Byte{};
    b.write = n;
  } else {
    keep(b, n);
  }
  b.phase = uint32_t(here.phase);
}

/* Calls `see` with each lane of the block that has a cp.async in flight. */
template <class See>
void each_copying(const See& see) {
  for (size_t i = 0; i < S.copying.size();) {
    const Fiber* const f = S.copying[i];
    if (!f->copies.empty()) {
      see(*f);
      ++i;
      continue;
    }
    S.listed[thread_number(*f)] = 0;
    S.copying[i] = S.copying.back();
    S.copying.pop_back();
  }
}

/* Whether a store may touch the source of a copy in flight. After a wait this goes through the lanes once, as a full look does, so
 * `copying` keeps the order that decides which of several races a barrier reports. */
bool may_be_source(const Access& n) {
  if (S.waited) {
    S.sources.clear();
    each_copying([](const Fiber& f) { for (const Copy& c : f.copies) S.sources.add(c); });
    S.waited = false;
  } else if (S.issuing && !S.issuing->copies.empty()) {
    S.sources.add(S.issuing->copies.back());
  }
  S.issuing = nullptr;
  return S.sources.may_have(n.base, n.size);
}

/* A cp.async reads its source at any time until its lane waits for it. While it is in flight, no order that a barrier gives puts
 * a write behind that wait, whichever lane writes. So the write stops here, before it happens. The writer's own copies come
 * first. Of several, the lowest byte is reported, and then the lowest thread. */
void check_sources(const Access& n, const GlobalRegion& r) {
  if (!may_be_source(n)) return;
  const Copy* copy = nullptr;
  const Fiber* lane = nullptr;
  uintptr_t first = 0;
  const auto look = [&](const Fiber& f) {
    for (const Copy& c : f.copies) {
      const uintptr_t source = (uintptr_t)c.src, at = std::max(source, n.base);
      if (!intersects(source, c.bytes, n.base, n.size)) continue;
      if (copy && (first < at || (first == at && thread_number(*lane) <= thread_number(f)))) continue;
      copy = &c;
      lane = &f;
      first = at;
    }
  };
  look(*B.cur);
  if (!copy) each_copying(look);
  if (!copy) return;
  const size_t overlap = std::min<size_t>(n.size - (first - n.base), copy->bytes - (first - (uintptr_t)copy->src));
  char mine[48], whose[32] = "", text[384];
  name(mine, n.kind, n);
  if (lane != B.cur) snprintf(whose, sizeof whose, " of thread %u", thread_number(*lane));
  snprintf(text, sizeof text, "this %s changes the source of a cp.async in flight, in global memory at byte %llu: %llu of its %u bytes, group %u%s; global registration %llu",
           mine, (unsigned long long)(first - r.base), (unsigned long long)overlap, copy->bytes, copy->group, whose,
           (unsigned long long)(&r - S.all->regions.data()));
  stop(text);
}

/* A read of a cp.async's destination while the copy is in flight. */
struct Early {
  const Copy* copy = nullptr; // null: there is none
  uint32_t lane = 0;          // that issued it
  size_t at = 0;              // the first such byte
  bool variable = false;      // of a `__shared__` variable, and not of the memory of the launch
  Record read;
};

/* Before a store to these bytes of shared memory. Whatever barriers are around it, a read between the issue and the wait finds neither
 * the old bytes nor the new ones. What is in flight at a byte changes only at the issue and at the wait, and both are stores there. So
 * the records of the reads since the last store tell it, and the wait's own store is the latest that finds them: a read costs nothing.
 * The lowest byte is reported, then the lowest lane that copies, its oldest copy, and the lowest lane that reads. */
Early read_in_flight(size_t first, size_t end, bool variable = false) {
  State& here = S;
  Early e;
  e.variable = variable;
  size_t from = first;
  const uintptr_t base = variable ? here.variables : (uintptr_t)B.sm;
  const size_t size = variable ? here.variable_bytes : B.sm_size;
  const auto known = [&](size_t i) -> const Byte* {
    if (!variable) return &here.bytes[i];
    const auto page = here.variable_pages.find(i / kPageBytes);
    static const Byte none{};
    return page == here.variable_pages.end() ? &none : &(*page->second)[i % kPageBytes];
  };
  if (variable && !here.into_variables) return e;
  if (!variable)
    while (from < end && !(here.bytes[from].first && here.landing[from / 4u])) ++from;
  if (from == end) return e;
  // Copies that have landed leave `landing` here. This does not touch `copying`, whose order decides what a barrier reports.
  if (!variable) here.landing.reset();
  for (const Fiber* f : here.copying)
    for (const Copy& c : f->copies) {
      const size_t to = (uintptr_t)c.dst - base, last = to + c.bytes;
      if (to >= size) continue;  // in the other of the two memories
      if (!variable)
        for (size_t i = to / 4u; 4u * i < last; ++i) here.landing.set(i);
      for (size_t i = std::max(from, to); i < std::min(end, last); ++i) {
        if (!known(i)->first) continue;
        if (!e.copy || i < e.at || (i == e.at && thread_number(*f) < e.lane)) e.copy = &c, e.lane = thread_number(*f), e.at = i;
        break;
      }
    }
  if (!e.copy) return e;
  e.read = known(e.at)->first;
  for (const Record& r : known(e.at)->more)
    if (r->thread < e.read->thread) e.read = r;
  return e;
}

[[noreturn]] void early(const Early& e) {
  const Access& a = *e.read;
  const uintptr_t at = (e.variable ? S.variables : (uintptr_t)B.sm) + e.at;
  const size_t overlap = std::min<size_t>(a.base + a.size - at, (uintptr_t)e.copy->dst + e.copy->bytes - at);
  char what[48], text[384];
  name(what, a.kind, a);
  snprintf(text, sizeof text, "the %s by thread %u was of the destination of a cp.async in flight, in %s at byte %llu: %llu of its %u bytes, group %u of thread %u",
           what, a.thread, e.variable ? "a __shared__ variable" : "shared memory", (unsigned long long)e.at, (unsigned long long)overlap, e.copy->bytes, e.copy->group, e.lane);
  stop(text);
}

Page& global_page(GlobalRegion& r, size_t offset, bool write) {
  auto& page = r.pages[offset / kPageBytes];
  if (!page) page = std::make_unique<Page>();
  if (write) {
    page->block = !page->block || page->block == S.block ? S.block : kSeveral;
    page->phase = S.phase;
  }
  return *page;
}

/* Before the clocks of these lanes join: a write that ran before a cp.async was issued, with no barrier between them, races with
 * its read. After the join the two would look ordered. A later write to the source has been refused already. */
void check_issued(uint32_t begin, uint32_t end, uint32_t mask) {
  if (S.in_check || S.copying.empty()) return;
  struct Guard {
    Fiber* const cur = B.cur;
    Guard() { S.in_check = true; }
    ~Guard() { S.in_check = false; B.cur = cur; }
  } guard;
  each_copying([&](const Fiber& f) {
    const uint32_t t = thread_number(f);
    if (t < begin || t >= end || !(mask & (1u << (t % 32u)))) return;
    B.cur = const_cast<Fiber*>(&f); // for the message
    for (const Copy& c : f.copies) {
      const uintptr_t source = (uintptr_t)c.src;
      for (const GlobalRegion& r : S.all->regions) {
        // The wait stops a copy that is only partly in a region.
        if (source < r.base || source - r.base >= r.size || c.bytes > r.size - (source - r.base)) continue;
        const Access n{S.local[t], S.block, t, B.idx, COPY, false, 0, source, c.bytes};
        const size_t region = size_t(&r - S.all->regions.data());
        for (size_t i = source - r.base, last = i + c.bytes, end; i < last; i = end) {
          end = i + std::min(last - i, kPageBytes - i % kPageBytes);
          const auto found = r.pages.find(i / kPageBytes);
          if (found == r.pages.end()) continue; // no access to it yet
          const Page& page = *found->second;
          if (!page.block || (page.block == S.block && page.phase != S.phase)) continue; // a block barrier orders all its writes
          // Neighbours often have the same record, and one that was in order for this copy stays so.
          const Access *write = nullptr, *first = nullptr;
          for (; i < end; ++i) {
            const Byte& b = page.bytes[i % kPageBytes];
            if (b.write.get() != write) conflict("global memory", i, n, b.write, region), write = b.write.get();
            if (b.first.get() != first) conflict("global memory", i, n, b.first, region), first = b.first.get();
            if (b.updated)
              for (const Record& a : b.more) conflict("global memory", i, n, a, region);
          }
        }
      }
    }
  });
}

/* A write or a read of a word that a fence of its writer can go with. An atomic is both. Whether its result is used is not known here: a device's `red` reads nothing
 * for its lane. A plain store ends nothing here: it is behind all atomics on the word, or a race, and then behind their fences too. */
void pass_word(uint32_t thread, uintptr_t at, size_t n, Kind kind, bool store) {
  if (!strong(kind)) return;
  Fences& mine = S.lanes[thread];
  const auto found = S.all->words.find(at);
  uint64_t turns = 0;
  if (!store && found != S.all->words.end() && found->second.size == n) {
    for (const auto& [block, known] : found->second.block)
      if (block == S.block) mine.got_block = both(mine.got_block, known);
    for (const auto& [cluster, known] : found->second.cluster)
      if (cluster == S.cluster) mine.got_cluster = both(mine.got_cluster, known);
    mine.got_grid = both(mine.got_grid, found->second.grid);
    turns = found->second.turns;
  }
  if (kind == ATOMIC_WRITE) {
    Word& w = S.all->words[at];
    if (w.size != n) {
      Word other{};
      other.size = n, other.turns = w.turns;
      w = std::move(other);
    }
    if (mine.block) {
      auto own = std::find_if(w.block.begin(), w.block.end(), [](const auto& b) { return b.first == S.block; });
      if (own == w.block.end()) {
        w.block.erase(std::remove_if(w.block.begin(), w.block.end(), [](const auto& b) { return !S.all->running.count(b.first); }), w.block.end());
        own = w.block.insert(w.block.end(), {S.block, nullptr});
      }
      own->second = both(own->second, mine.block);
    }
    if (mine.cluster && S.peers) {
      auto own = std::find_if(w.cluster.begin(), w.cluster.end(), [](const auto& c) { return c.first == S.cluster; });
      if (own == w.cluster.end()) {
        if (w.cluster.size() >= 256u) w.cluster.erase(w.cluster.begin());  // at most 128 clusters run at once, and the first ones have ended
        own = w.cluster.insert(w.cluster.end(), {S.cluster, nullptr});
      }
      own->second = both(own->second, mine.cluster);
    }
    w.grid = both(w.grid, mine.grid);
    turns = ++w.turns;
  }
  if (store || !turns || seen(mine, at) >= turns) return;
  for (auto& [word, last] : mine.recent)
    if (word == at) {
      last = turns;
      return;
    }
  if (mine.recent.size() >= 32u) settle(mine);
  mine.recent.emplace_back(at, turns);
}

/* Whether it is memory that the check looks at */
bool check(uint32_t thread, const void* p, size_t n, Kind kind, uintptr_t code, bool row = false, bool instrumented = false, bool store = false) {
  State& here = S;
  const bool own_block = here.own_block && atomic(kind);
  if (here.in_check || !n) return false;
  const bool own_cluster = here.own_cluster && atomic(kind);
  if (atomic(kind)) here.own_block = false;
  if (atomic(kind)) here.own_cluster = false;
  const uintptr_t sm = (uintptr_t)B.sm, from = (uintptr_t)p;
  const bool shared = intersects(sm, B.sm_size, from, n);
  GlobalRegion* global = nullptr;
  for (auto& r : here.all->regions) {
    if (!intersects(r.base, r.size, from, n)) continue;
    if (from < r.base || from - r.base >= r.size || n > r.size - (from - r.base) || global || shared)
      stop("a memory access crosses a registered global memory boundary");
    global = &r;
  }
  State* owner = &here;  // of the shared memory
  if (!shared && !global && here.peers)
    for (void* const p : *here.peers) {
      State* const other = static_cast<State*>(p);
      if (other != &here && intersects(other->shared_base, other->bytes.size(), from, n)) owner = other;
    }
  const bool remote = owner != &here;
  State* holder = nullptr;  // of the variables
  if (!shared && !global && !remote) {
    if (from - here.variables < here.variable_bytes && from - sm >= B.sm_cap) holder = &here;
    else if (here.peers)
      for (void* const p : *here.peers) {
        State* const other = static_cast<State*>(p);
        if (other != &here && from - other->variables < other->variable_bytes) holder = other;
      }
    if (!holder || from - holder->variables - holder->skipped < holder->skipped_bytes) return false;
  }
  if (n > UINTPTR_MAX - from) stop("race check address overflow");
  if (atomic(kind) && ((n & (n - 1)) || from % n)) stop("race check requires a naturally aligned atomic object");
  if (thread >= here.threads || !here.block) stop("race check access outside a block");
  // The interposed libc routines also service shadow allocations, which are not device accesses.
  struct Guard {
    State& s;
    explicit Guard(State& s) : s(s) { s.in_check = true; }
    ~Guard() { s.in_check = false; }
  } guard(here);
  if (instrumented && ((shared && from - sm < B.sm_size) || remote || holder)) ++here.all->checked; // preserve the original metric
  if (global) ++here.all->global_checked;
  uint64_t& event = here.local[thread];
  if (event == UINT64_MAX) stop("race check logical clock overflow");
  ++event;
  if (here.dense) clock(thread)[thread] = event;
  if (kind == ATOMIC_WRITE) here.all->words_used = true;
  uint64_t turn = 0;
  if (kind == ATOMIC_WRITE) {
    const auto w = here.all->words.find(from);
    turn = 1 + (w == here.all->words.end() ? 0 : w->second.turns);
  }
  const Record now = std::make_shared<Access>(Access{event, here.block, thread, B.idx, kind, row, code, from, n, own_block, here.tied ? here.tied : turn, here.tied ? tied_lane(thread) : 0, store, own_cluster, here.cluster});
  if (shared) {
    const size_t first = from < sm ? 0 : from - sm;
    const size_t end = std::min<size_t>(from + n - sm, B.sm_size);
    const Early e = kind == WRITE ? read_in_flight(first, end) : Early{};
    for (size_t i = first; i < end; i++) byte_access(here.bytes[i], "shared memory", i, now);
    if (e.copy) early(e); // a race of this store with any access goes first
  } else if (remote) {
    const size_t first = from < owner->shared_base ? 0 : from - owner->shared_base;
    const size_t end = std::min<size_t>(from + n - owner->shared_base, owner->bytes.size());
    for (size_t i = first; i < end; i++) byte_access(owner->bytes[i], "shared memory", i, now);
  } else if (holder) {
    const size_t first = from - holder->variables, end = std::min(first + n, holder->variable_bytes);
    const Early e = kind == WRITE && holder == &here ? read_in_flight(first, end, true) : Early{};
    for (size_t i = first; i < end; ++i) {
      auto& page = holder->variable_pages[i / kPageBytes];
      if (!page) page = std::make_unique<std::array<Byte, kPageBytes>>();
      byte_access((*page)[i % kPageBytes], "a __shared__ variable", i, now);
    }
    if (e.copy) early(e);
  } else {
    if (writes(kind)) check_sources(*now, *global);
    const size_t first = from - global->base;
    Page* page = nullptr;
    for (size_t i = first; i < first + n; ++i) {
      if (!page || i % kPageBytes == 0) page = &global_page(*global, i, writes(kind));
      byte_access(page->bytes[i % kPageBytes], "global memory", i, now, size_t(global - here.all->regions.data()));
    }
  }
  if (here.all->words_used) pass_word(thread, from, n, kind, store);
  return true;
}

void order(uint32_t thread, uintptr_t at, size_t n, Kind kind, int order, bool store);

/* Of the running thread. The scheduler, the launcher and what a warp instruction does itself are no accesses of a lane. */
inline void access(const void* p, size_t n, Kind kind, const void* code, bool instrumented = false, int how = __ATOMIC_RELAXED, bool store = false) {
  if (B.cur && B.cur->state == RUN && check(thread_number(*B.cur), p, n, kind, (uintptr_t)code - 1, false, instrumented, store) && atomic(kind))
    order(thread_number(*B.cur), (uintptr_t)p, n, kind, how, store);
}
/* The same from a file compiled for the check. */
inline void compiled(const void* p, size_t n, Kind kind, const void* code, int how = __ATOMIC_RELAXED, bool store = false) {
  if (!B.cur && p == trial) trial = nullptr;
  access(p, n, kind, code, true, how, store);
}

// Expand the compact full-barrier representation at the first partial-mask rendezvous. These epochs are
// sufficient because before this point all synchronization was either the whole CTA or a complete warp.
void activate_dense() {
  if (S.dense) return;
  S.clocks.resize(size_t(S.threads) * S.threads);
  for (uint32_t t = 0; t < S.threads; ++t) {
    uint64_t* c = clock(t);
    std::copy(S.block_clock.begin(), S.block_clock.end(), c);
    const uint32_t warp = t & ~31u;
    for (uint32_t j = warp; j < warp + 32u; ++j) c[j] = std::max(c[j], S.warp_clock[j]);
    c[t] = S.local[t];
  }
  S.dense = true;
}

// Join only the actual barrier participants; overlapping masks propagate happens-before transitively.
template <class Included>
void join_those(uint32_t begin, uint32_t end, const Included& included) {
  uint64_t* const joined = S.joined.data(); // read once: a look at the thread-local S can cost a call
  const uint32_t threads = S.threads;
  std::fill_n(joined, threads, 0);
  for (uint32_t t = begin; t < end; ++t) {
    if (!included(t)) continue;
    const uint64_t* c = clock(t);
    for (uint32_t j = 0; j < threads; ++j) joined[j] = std::max(joined[j], c[j]);
  }
  for (uint32_t t = begin; t < end; ++t) {
    if (included(t)) std::copy_n(joined, threads, clock(t));
  }
}
void join(uint32_t begin, uint32_t end, uint32_t mask) {
  join_those(begin, end, [&](uint32_t t) { return mask & (1u << (t - begin)); });
}

// The same for what the participants know through fences.
template <class Included>
void join_fences_of(uint32_t begin, uint32_t end, const Included& included) {
  if (!S.all->words_used) return;
  Sum past, block, cluster, grid, got_block, got_cluster, got_grid;
  for (uint32_t t = begin; t < end; ++t) {
    if (!included(t)) continue;
    const Fences& f = S.lanes[t];
    past.take(f.past);
    block.take(f.block);
    cluster.take(f.cluster);
    grid.take(f.grid);
    got_block.take(f.got_block);
    got_cluster.take(f.got_cluster);
    got_grid.take(f.got_grid);
  }
  for (uint32_t t = begin; t < end; ++t)
    if (included(t))
      for (const auto& [word, turns] : S.lanes[t].recent) see(past.own(), word, turns);
  const Fences all{past.all(), {}, block.all(), cluster.all(), grid.all(), got_block.all(), got_cluster.all(), got_grid.all()};
  for (uint32_t t = begin; t < end; ++t)
    if (included(t)) S.lanes[t] = all;
}
void join_fences(uint32_t begin, uint32_t end, uint32_t mask) {
  join_fences_of(begin, end, [&](uint32_t t) { return end - begin > 32u || mask & (1u << (t - begin)); });
}

}  // namespace

uint64_t shared_accesses_checked() { return S.all->checked; }
uint64_t global_accesses_checked() { return S.all->global_checked; }
void register_global_memory(const void* base, size_t size) {
  if (B.cur) stop("global memory registration inside a kernel");
  const uintptr_t address = reinterpret_cast<uintptr_t>(base);
  if (!address || !size || size > UINTPTR_MAX - address) stop("invalid global memory registration");
  for (const auto& r : S.all->regions)
    if (intersects(address, size, r.base, r.size)) stop("overlapping global memory registrations");
  S.all->regions.push_back(GlobalRegion{address, size, {}});
}
void clear_global_memory() {
  if (B.cur) stop("global memory clearing inside a kernel");
  S.all->regions.clear();
}
void races_expect(const volatile char* p) { trial = p; }
void races_arrived() {
  if (trial) silent = true;
  trial = nullptr;
}

void races_host(void* launch);
/* The scheduler's calls, weak there. A launch starts: */
void races_launch() {
  if (__tsan_acquire) stop("the race check does not work with -fsanitize=thread given to the linker");
  if (silent) stop("the compiler does not report the accesses of a file to the race check, as with -flto");
  for (const volatile char* p = __start_emu_checked; p != __stop_emu_checked; p++)
    if (!*p) stop("a launch before the race check has tried every file of the program");
  if (&__start_emu_unchecked[0] != &__stop_emu_unchecked[0]) stop("a file of this program was not compiled for the race check it links");
  if (!block_threads() || block_threads() > 1024u) stop("race check requires at most 1024 threads per block");
  Launch& all = *S.all;
  for (auto& r : all.regions) r.pages.clear(); // the previous kernel launch is complete, not concurrent with this one
  all.blocks = all.checked = all.global_checked = 0;
  all.fences = all.words_used = false;
  all.words.clear();
  all.barriers.clear();
  all.running.clear();
  all.fenced.clear();
  S.block = 0;
  races_host(&all);
}
void* races_shared() { return S.all; }
/* The host thread of the launch, and of each of several blocks before its first one. */
void races_host(void* launch) {
  S.all = static_cast<Launch*>(launch);
  S.threads = (block_threads() + 31u) / 32u * 32u;  // whole warps, also where the last one has fewer lanes
  S.local.resize(S.threads);
  S.block_clock.resize(S.threads);
  S.warp_clock.resize(S.threads);
  S.joined.resize(S.threads);
  S.copying.clear();
  S.listed.assign(S.threads, 0);
  S.sources.clear();
  S.issuing = nullptr;
  S.waited = false;
  S.bytes.assign(B.sm_size, Byte{});
  S.peers = nullptr;
  S.shared_base = reinterpret_cast<uintptr_t>(B.sm);
  S.variable_pages.clear();
  for (auto name = __start_emu_names; name != __stop_emu_names; ++name) (*name)();
  dl_iterate_phdr([](dl_phdr_info* program, size_t, void*) {  // the first one is the program itself
    for (int i = 0; i < program->dlpi_phnum; ++i)
      if (const auto& part = program->dlpi_phdr[i]; part.p_type == PT_TLS && program->dlpi_tls_data) {
        S.variables = reinterpret_cast<uintptr_t>(program->dlpi_tls_data), S.variable_bytes = part.p_memsz;
        const size_t own = reinterpret_cast<uintptr_t>(__start_emu_own) - program->dlpi_addr - part.p_vaddr, bytes = size_t(__stop_emu_own - __start_emu_own);
        if (own < part.p_memsz && bytes <= part.p_memsz - own) S.skipped = own, S.skipped_bytes = bytes;  // else the emulator is in a shared library
      }
    return 1;
  }, nullptr);
  for (const auto& r : S.all->regions)
    if (intersects(r.base, r.size, reinterpret_cast<uintptr_t>(B.sm), B.sm_cap))
      stop("global memory registration overlaps the shared memory region");
}
void* races_state() { return &S; }
void races_cluster(const std::vector<void*>* blocks, uint64_t instance) {
  S.peers = blocks;
  S.cluster = instance;
}

namespace {
/* What the lane knew of its own block at this moment. */
uint64_t knows(uint32_t t, uint32_t i) {
  return S.dense ? clock(t)[i] : i == t ? S.local[t] : i / 32u == t / 32u ? std::max(S.block_clock[i], S.warp_clock[i]) : S.block_clock[i];
}
/* All of this is before these lanes of a warp from here on. */
void learn(uint32_t warp, uint32_t lanes, const Clock& seen) {
  const uint32_t begin = 32u * warp;
  check_issued(begin, begin + 32u, lanes); // as at a barrier
  auto past = std::make_shared<Known>(*seen);
  const auto here = past->blocks.find(S.block);
  const Times own = here == past->blocks.end() ? nullptr : here->second;
  if (own) {
    activate_dense();
    past->blocks.erase(here);
  }
  for (uint32_t t = begin; t < begin + 32u; ++t) {
    if (!(lanes & (1u << (t % 32u)))) continue;
    if (own) {
      uint64_t* const c = clock(t);
      for (uint32_t i = 0; i < S.threads; ++i) c[i] = std::max(c[i], (*own)[i]);
    }
    settle(S.lanes[t]);
    S.lanes[t].past = both(S.lanes[t].past, past);
  }
}
/* All that is before the lane now. */
Clock before(uint32_t t) {
  Fences& mine = S.lanes[t];
  settle(mine);
  auto known = std::make_shared<std::vector<uint64_t>>(S.threads);
  for (uint32_t i = 0; i < S.threads; ++i) (*known)[i] = knows(t, i);
  auto now = mine.past ? std::make_shared<Known>(*mine.past) : std::make_shared<Known>();
  now->blocks[S.block] = std::move(known);
  return now;
}
bool acquires(int order) { return order != __ATOMIC_RELAXED && order != __ATOMIC_RELEASE; }
bool releases(int order) { return order == __ATOMIC_RELEASE || order == __ATOMIC_ACQ_REL || order == __ATOMIC_SEQ_CST; }

/* What the running lane has just done to a word that the check looks at, as an atomic of C++. */
void order(uint32_t t, uintptr_t at, size_t n, Kind kind, int order, bool store) {
  const auto found = S.all->words.find(at);
  if (found == S.all->words.end() || found->second.size != n) return;
  Word& w = found->second;
  Fences& mine = S.lanes[t];
  if (!store && acquires(order)) {
    Clock got = w.released;
    if (w.last_block == S.block) got = both(got, w.in_block);
    if (w.last_cluster == S.cluster) got = both(got, w.in_cluster);
    if (got) learn(t / 32u, 1u << (t % 32u), got);
  } else if (!store && w.released) {
    if (w.by_block == S.block) mine.got_block = both(mine.got_block, w.released);
    if (w.by_cluster == S.cluster) mine.got_cluster = both(mine.got_cluster, w.released);
    mine.got_grid = both(mine.got_grid, w.released);
  }
  if (kind != ATOMIC_WRITE) return;
  if (store) w.released = nullptr;
  if (store || w.last_block != S.block) w.in_block = nullptr;
  if (store || w.last_cluster != S.cluster) w.in_cluster = nullptr;
  w.last_block = S.block, w.last_cluster = S.cluster;
  w.in_block = both(w.in_block, mine.block);
  w.in_cluster = both(w.in_cluster, mine.cluster);
  if (releases(order)) S.all->fenced.insert(S.block);
  const Clock now = releases(order) ? before(t) : mine.grid;
  if (!now) return;
  const bool first = !w.released;
  w.released = both(w.released, now);
  w.by_block = first || w.by_block == S.block ? S.block : 0;
  w.by_cluster = first || w.by_cluster == S.cluster ? S.cluster : 0;
}

void fence(uint32_t scope, bool acquire, bool release) {
  const uint32_t t = thread_number(*B.cur);
  S.all->words_used = true;
  S.all->fences = true;
  S.all->fenced.insert(S.block);
  Fences& mine = S.lanes[t];
  settle(mine);
  if (acquire) {
    Clock seen = std::exchange(mine.got_block, nullptr);
    if (scope >= 1u) seen = both(seen, std::exchange(mine.got_cluster, nullptr));
    if (scope >= 2u) seen = both(seen, std::exchange(mine.got_grid, nullptr));
    if (seen) learn(t / 32u, 1u << (t % 32u), seen);
  }
  if (!release) return;
  const Clock now = before(t);
  mine.block = both(mine.block, now);
  if (scope >= 1u) mine.cluster = both(mine.cluster, now);
  if (scope >= 2u) mine.grid = both(mine.grid, now);
}
}  // namespace

/* What the lane has seen by reads is before it from here on, and what is before it now goes with the writes behind the fence. A fence takes part only in what the blocks
 * of its scope do: 0 the block, 1 the cluster, 2 all. */
void races_fence(uint32_t scope) { fence(scope, true, true); }
/* A fence of the __nv_atomic functions, which can be an acquire or a release alone. */
void races_fence_of(uint32_t scope, bool acquire, bool release) { fence(scope, acquire, release); }
/* The same for a fence of C++, whose scope libcu++ does not say on the host. */
static void compiled_fence(int order) {
  if (B.cur && B.cur->state == RUN && order != __ATOMIC_RELAXED) fence(2, acquires(order), releases(order));
}
/* The cluster barrier: what is before the arrival of a lane is before every lane behind its wait. Of a relaxed one only what is before a fence
 * of the lane that the cluster takes part in, as a write behind a fence brings it. */
void races_cluster_arrive(uint32_t warp, uint32_t lanes, uint32_t relaxed, uint64_t generation) {
  S.all->words_used = true;
  S.all->fenced.insert(S.block);
  Sum sum;
  auto known = std::make_shared<std::vector<uint64_t>>(S.threads);
  for (uint32_t t = 32u * warp; t < 32u * warp + 32u; ++t) {
    if (relaxed & (1u << (t % 32u))) sum.take(S.lanes[t].cluster);
    if (!(lanes & (1u << (t % 32u)))) continue;
    settle(S.lanes[t]);
    sum.take(S.lanes[t].past);
    for (uint32_t i = 0; i < S.threads; ++i) (*known)[i] = std::max((*known)[i], knows(t, i));
  }
  Known here;
  if (lanes) here.blocks[S.block] = std::move(known), add(sum.own(), here);
  if (generation > 2u) S.all->barriers.erase({S.cluster, generation - 2u});  // every warp has waited for it
  const Clock known_here = sum.all();
  if (!known_here) return;  // relaxed arrivals without a fence before them
  Clock& all = S.all->barriers[{S.cluster, generation}];
  all = both(all, known_here);
}
void races_cluster_wait(uint32_t warp, uint32_t lanes, uint64_t generation) {
  const auto found = S.all->barriers.find({S.cluster, generation});
  if (found != S.all->barriers.end()) learn(warp, lanes, found->second);
}
/* The barrier of a cooperative grid: the running lane arrives and waits for its block, which has met before the one and meets behind the other. */
namespace {
constexpr uint64_t kGrid = 1ull << 62;  // no cluster and no block alone has this number
struct AsGrid {
  const uint64_t cluster = S.cluster;
  AsGrid() { S.cluster = kGrid; }
  ~AsGrid() { S.cluster = cluster; }
};
}  // namespace
void races_grid_arrive(uint64_t generation) {
  const AsGrid here;
  races_cluster_arrive(thread_number(*B.cur) / 32u, 1u << (thread_number(*B.cur) % 32u), 0, generation);
}
void races_grid_wait(uint64_t generation) {
  const AsGrid here;
  races_cluster_wait(thread_number(*B.cur) / 32u, 1u << (thread_number(*B.cur) % 32u), generation);
}
void races_block_atomic() { S.own_block = true; }
void races_cluster_atomic() { S.own_cluster = true; }
/* One that has an order, or that stores without a read. */
void races_atomic_of(const void* word, size_t n, bool writes, int order, bool store, const void* code) {
  access(word, n, writes ? ATOMIC_WRITE : ATOMIC_READ, code, false, order, store);
}
void races_atomic(const void* word, size_t n, bool writes, const void* code) { access(word, n, writes ? ATOMIC_WRITE : ATOMIC_READ, code); }
void races_block_start() {
  if (S.all->blocks + 1u == kSeveral) stop("race check block counter overflow");
  S.all->running.erase(S.block);
  S.block = ++S.all->blocks;
  if (!S.cluster) S.cluster = S.block | 1ull << 63;  // a block alone
  S.all->running.insert(S.block);
  S.dense = false;
  S.copying.clear(); // every lane of the block before waited for its copies
  S.sources.clear();
  S.issuing = nullptr;
  S.waited = false;
  std::fill(S.listed.begin(), S.listed.end(), 0);
  std::fill(S.local.begin(), S.local.end(), 0);
  std::fill(S.block_clock.begin(), S.block_clock.end(), 0);
  std::fill(S.warp_clock.begin(), S.warp_clock.end(), 0);
  std::fill(S.bytes.begin(), S.bytes.end(), Byte{}); // shared memory belongs to only this CTA
  S.variable_pages.clear();
  S.landing.reset();
  S.into_variables = false;
  S.lanes.assign(S.threads, Fences{});
  S.meetings.clear();
  S.ties.assign(S.threads, 0);
  S.tied = 0;
  for (auto w = S.all->words.begin(); w != S.all->words.end();)
    if (intersects(w->first, w->second.size, reinterpret_cast<uintptr_t>(B.sm), B.sm_size) || intersects(w->first, w->second.size, S.variables, S.variable_bytes)) w = S.all->words.erase(w);
    else ++w;
}
void races_block() {
  check_issued(0, S.threads, UINT32_MAX);
  // Every lane arrived. Every preceding event is now ordered for the CTA, including any earlier partial-mask joins.
  S.block_clock = S.local;
  S.warp_clock = S.local;
  S.dense = false;
  ++S.phase;
  join_fences(0, S.threads, UINT32_MAX);
}
namespace {
void hear(Fences& to, const Fences& from) {
  to.past = both(to.past, from.past);
  for (const auto& last : from.recent) {
    if (seen(to, last.first) >= last.second) continue;
    const auto mine = std::find_if(to.recent.begin(), to.recent.end(), [&](const auto& r) { return r.first == last.first; });
    if (mine != to.recent.end()) *mine = last;
    else to.recent.push_back(last);
  }
  if (to.recent.size() >= 32u) settle(to);
  to.block = both(to.block, from.block);
  to.grid = both(to.grid, from.grid);
  to.got_block = both(to.got_block, from.got_block);
  to.got_grid = both(to.got_grid, from.got_grid);
}
}  // namespace
/* The running lane does something to an mbarrier. Others may do so too, but no plain access may meet it, and that is what setting it up and making it invalid are. */
void races_barrier(const void* word, Touch how, const void* code) {
  check(thread_number(*B.cur), word, 8, how == Touch::all ? WRITE : how == Touch::arrival ? ATOMIC_WRITE : ATOMIC_READ, uintptr_t(code) - 1);
  if (how == Touch::all) S.meetings.erase(uintptr_t(word));
}
/* It arrives: all it has done is before the end of the phase. */
void races_arrive(const void* word) {
  activate_dense();
  const uint32_t t = thread_number(*B.cur);
  auto& open = S.meetings[uintptr_t(word)][0];
  open.clock.resize(S.threads);
  for (uint32_t i = 0; i < S.threads; ++i) open.clock[i] = std::max(open.clock[i], clock(t)[i]);
  hear(open.fences, S.lanes[t]);
}
void races_phase(const void* word) {
  auto& known = S.meetings[uintptr_t(word)];
  known[1] = std::move(known[0]);
  known[0] = {};
}
/* It has seen the end of a phase, and all before the arrivals of it. */
void races_waited(const void* word) {
  activate_dense();
  const uint32_t t = thread_number(*B.cur);
  check_issued(t & ~31u, (t & ~31u) + 32u, 1u << (t % 32u)); // as at a barrier
  const auto& ended = S.meetings[uintptr_t(word)][1];
  for (uint32_t i = 0; i < ended.clock.size(); ++i) clock(t)[i] = std::max(clock(t)[i], ended.clock[i]);
  hear(S.lanes[t], ended.fences);
}
/* An mbarrier tracks these copies of the running lane. From here on each counts as a read of its source and a write of its destination that only who has seen the
 * phase end is behind. What else the lane did before is not: for that it has to arrive itself. */
void races_tie(const void* word, const Copy* copies, size_t n, const void* code) {
  const uint32_t t = thread_number(*B.cur);
  S.all->words_used = true;
  S.tied = ++S.ties[t];
  for (size_t i = 0; i < n; ++i) {
    check(t, copies[i].src, copies[i].bytes, READ, uintptr_t(code) - 1);
    check(t, copies[i].dst, copies[i].bytes, WRITE, uintptr_t(code) - 1);
  }
  Fences these;
  these.recent.emplace_back(tied_lane(t), S.tied);
  S.tied = 0;
  hear(S.meetings[uintptr_t(word)][0].fences, these);
}
/* Such a copy comes. Its lane may have read the destination too early, and so may one behind it by another barrier. */
void races_landed(const Copy& copy) {
  const bool launch = uintptr_t(copy.dst) - uintptr_t(B.sm) < B.sm_size;
  const size_t first = uintptr_t(copy.dst) - (launch ? uintptr_t(B.sm) : S.variables);
  const Early e = launch || first < S.variable_bytes ? read_in_flight(first, first + copy.bytes, !launch) : Early{};
  if (e.copy) early(e);
  S.waited = true;
}
/* A bulk copy into the block's shared memory, which races_tie has checked as a write behind all accesses so far. The reads among them have no more to say, so a read that is
 * there when the copy comes was made while it was on its way. */
void races_bulk(const void* p, size_t n, bool landed) {
  const size_t first = uintptr_t(p) - uintptr_t(B.sm);
  const auto read = [](const Record& r) { return r && (r->kind == READ || r->kind == VOLATILE_READ || r->kind == ATOMIC_READ); };
  for (size_t i = first; i < first + n; ++i) {
    Byte& b = S.bytes[i];
    if (!landed) {
      b.more.erase(std::remove_if(b.more.begin(), b.more.end(), read), b.more.end());
      if (!read(b.first)) continue;
      b.first.reset();
      if (!b.more.empty()) b.first = b.more.back(), b.more.pop_back();
      continue;
    }
    const auto early = read(b.first) ? &b.first : [&]() -> const Record* {
      const auto at = std::find_if(b.more.begin(), b.more.end(), read);
      return at == b.more.end() ? nullptr : &*at;
    }();
    if (!early) continue;
    char what[48], text[256];
    name(what, (*early)->kind, **early);
    snprintf(text, sizeof text, "the %s by thread %u was of the destination of a cp.async.bulk in flight, in shared memory at byte %llu", what, (*early)->thread, (unsigned long long)i);
    stop(text);
  }
}
void races_warp_mask(uint32_t warp, uint32_t mask) {
  if (warp >= S.threads / 32u || !mask) stop("invalid race check warp mask");
  const uint32_t begin = warp * 32u;
  if ((mask & (mask - 1u)) == 0) return; // a singleton adds no cross-thread ordering
  check_issued(begin, begin + 32u, mask);
  join_fences(begin, begin + 32u, mask);
  if (mask == UINT32_MAX && !S.dense) {
    std::copy(S.local.begin() + begin, S.local.begin() + begin + 32u, S.warp_clock.begin() + begin);
    return;
  }
  activate_dense();
  join(begin, begin + 32u, mask);
}
void races_warp(uint32_t warp) { races_warp_mask(warp, UINT32_MAX); }
/* Those who met at a barrier with a number: a mask for each warp. They are in order, and nobody else is. */
void races_met(const std::vector<uint32_t>& lanes) {
  if (std::all_of(lanes.begin(), lanes.end(), [](uint32_t mask) { return mask == UINT32_MAX; })) return races_block();
  const auto included = [&](uint32_t t) { return lanes[t / 32u] >> (t % 32u) & 1u; };
  for (uint32_t w = 0; w < lanes.size(); ++w)
    if (lanes[w]) check_issued(32u * w, 32u * w + 32u, lanes[w]);
  join_fences_of(0, S.threads, included);
  activate_dense();
  join_those(0, S.threads, included);
}
/* cp.async, where it is issued and where the thread waits. The compiler may write its 16 bytes without a call. */
void races_store(const void* p, size_t n) {
  access(p, n, WRITE, __builtin_return_address(0));
  if (!B.cur || thread_number(*B.cur) >= S.listed.size()) return;
  if (S.issuing && !S.issuing->copies.empty()) S.sources.add(S.issuing->copies.back());
  S.issuing = B.cur;
  // A wait takes copies off the front of the queue and calls this first.
  if (!B.cur->copies.empty() && B.cur->copies.front().dst == p) S.waited = true;
  const uintptr_t to = (uintptr_t)p - (uintptr_t)B.sm; // copy_async() has checked the bounds
  if (to >= B.sm_size) S.into_variables = true;
  else for (size_t i = to / 4u; 4u * i < to + n; ++i) S.landing.set(i);
  if (S.listed[thread_number(*B.cur)]) return;
  S.listed[thread_number(*B.cur)] = 1; // the copy itself follows in emu::copy_async
  S.copying.push_back(B.cur);
}
/* Each of the first lanes reads the row it gives the address of. */
void races_rows(Fiber* const lanes[32], uint32_t rows) {
  for (uint32_t i = 0; i < rows; i++) {
    uint64_t p;
    memcpy(&p, lanes[i]->lane.in, 8);
    B.cur = lanes[i];
    check(thread_number(*lanes[i]), (const void*)(uintptr_t)p, 16, READ, 0, true);
  }
}

}  // namespace emu

/* ---- what the compiler calls ------------------------------------------------------------------------------ */

#define CODE __builtin_return_address(0)
#define ACCESS(n)                                                                              \
  void __tsan_read##n(void* p) { emu::compiled(p, n, emu::READ, CODE); }                       \
  void __tsan_write##n(void* p) { emu::compiled(p, n, emu::WRITE, CODE); }                     \
  void __tsan_unaligned_read##n(void* p) { emu::compiled(p, n, emu::READ, CODE); }             \
  void __tsan_unaligned_write##n(void* p) { emu::compiled(p, n, emu::WRITE, CODE); }           \
  void __tsan_volatile_read##n(void* p) { emu::compiled(p, n, emu::VOLATILE_READ, CODE); }     \
  void __tsan_volatile_write##n(void* p) { emu::compiled(p, n, emu::WRITE, CODE); }            \
  void __tsan_unaligned_volatile_read##n(void* p) { emu::compiled(p, n, emu::READ, CODE); }    \
  void __tsan_unaligned_volatile_write##n(void* p) { emu::compiled(p, n, emu::WRITE, CODE); }
/* Atomics of up to 64 bits, those of cuda_builtins.h and of libcu++. A file with one of 128 bits does not link. The host fibers run on one thread and cannot yield here. */
#define EXCHANGE(bits, name)                                                                   \
  int __tsan_atomic##bits##_compare_exchange_##name(volatile uint##bits##_t* p, uint##bits##_t* old, uint##bits##_t v, int success, int failure) { \
    /* A failed CAS reads, but does not store. The weak one fails for no other reason. */      \
    const bool will_write = __atomic_load_n(p, __ATOMIC_RELAXED) == *old;                       \
    emu::compiled((const void*)p, bits / 8, will_write ? emu::ATOMIC_WRITE : emu::ATOMIC_READ, CODE, will_write ? success : failure); \
    return __atomic_compare_exchange_n(p, old, v, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);   \
  }
#define UPDATE(bits, op, call)                                                                 \
  uint##bits##_t __tsan_atomic##bits##_##op(volatile uint##bits##_t* p, uint##bits##_t v, int order) { \
    emu::compiled((const void*)p, bits / 8, emu::ATOMIC_WRITE, CODE, order);                    \
    return call(p, v, __ATOMIC_SEQ_CST);                                                       \
  }
#define ATOMICS(bits)                                                                          \
  uint##bits##_t __tsan_atomic##bits##_load(const volatile uint##bits##_t* p, int order) {     \
    emu::compiled((const void*)p, bits / 8, emu::ATOMIC_READ, CODE, order);                     \
    return __atomic_load_n(p, __ATOMIC_SEQ_CST);                                               \
  }                                                                                            \
  void __tsan_atomic##bits##_store(volatile uint##bits##_t* p, uint##bits##_t v, int order) {  \
    emu::compiled((const void*)p, bits / 8, emu::ATOMIC_WRITE, CODE, order, true);              \
    __atomic_store_n(p, v, __ATOMIC_SEQ_CST);                                                  \
  }                                                                                            \
  UPDATE(bits, exchange, __atomic_exchange_n)                                                  \
  UPDATE(bits, fetch_add, __atomic_fetch_add)                                                  \
  UPDATE(bits, fetch_sub, __atomic_fetch_sub)                                                  \
  UPDATE(bits, fetch_and, __atomic_fetch_and)                                                  \
  UPDATE(bits, fetch_or, __atomic_fetch_or)                                                    \
  UPDATE(bits, fetch_xor, __atomic_fetch_xor)                                                  \
  UPDATE(bits, fetch_nand, __atomic_fetch_nand)                                                \
  EXCHANGE(bits, strong)                                                                       \
  EXCHANGE(bits, weak)

extern "C" {
void __tsan_init() {}
void __tsan_func_entry(void*) {}
void __tsan_func_exit() {}
void __tsan_vptr_update(void**, void*) {}
void __tsan_vptr_read(void**) {}
ACCESS(1)
ACCESS(2)
ACCESS(4)
ACCESS(8)
ACCESS(16)
void __tsan_read_range(void* p, size_t n) { emu::compiled(p, n, emu::READ, CODE); }
void __tsan_write_range(void* p, size_t n) { emu::compiled(p, n, emu::WRITE, CODE); }
ATOMICS(8)
ATOMICS(16)
ATOMICS(32)
ATOMICS(64)
void __tsan_atomic_thread_fence(int order) { emu::compiled_fence(order); }
void __tsan_atomic_signal_fence(int) {}

/* The compiler makes no such call for these three, so the program gets them from here. The options of the library keep it from
 * writing a copy of a fixed size without a call. */
void* __memmove_chk(void*, const void*, size_t, size_t);
void* __memset_chk(void*, int, size_t, size_t);
static void* (*volatile const libc_move)(void*, const void*, size_t, size_t) = __memmove_chk;
static void* (*volatile const libc_set)(void*, int, size_t, size_t) = __memset_chk;
void* memmove(void* to, const void* from, size_t n) noexcept {
  emu::access(from, n, emu::READ, CODE);
  emu::access(to, n, emu::WRITE, CODE);
  return libc_move(to, from, n, SIZE_MAX);
}
void* memcpy(void* __restrict to, const void* __restrict from, size_t n) noexcept {
  emu::access(from, n, emu::READ, CODE);
  emu::access(to, n, emu::WRITE, CODE);
  return libc_move(to, from, n, SIZE_MAX);
}
void* memset(void* to, int v, size_t n) noexcept {
  emu::access(to, n, emu::WRITE, CODE);
  return libc_set(to, v, n, SIZE_MAX);
}
}
