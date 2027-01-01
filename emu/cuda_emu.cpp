/* cuda_emu.cpp — the scheduler and scalar instruction exports. */
#define CUDA_EMU_NO_KERNEL
#include "cuda_emu.h"
#include "bulk.h"
#include "cluster.h"
#include "mma_exact.h"
#include "mma_gb10.h"
#include "mma_int.h"
#include "mxf4_emu.h"

#include <algorithm>
#include <condition_variable>
#include <cxxabi.h>
#include <fcntl.h>
#include <link.h>
#include <map>
#include <mutex>
#include <sys/mman.h>
#include <sys/stat.h>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <unordered_set>

namespace emu {

CUDA_EMU_OWN thread_local Block B;
CUDA_EMU_OWN static thread_local std::vector<std::unique_ptr<Fiber>> fibers;
CUDA_EMU_OWN static thread_local std::function<void()> kernel;
CUDA_EMU_OWN static thread_local uint64_t launches = 0;

/* A grid of this host thread runs. B.cur does not tell it: the scheduler has no current lane when it lets go of the body of the launch before, whose
 * captures can have a destructor. */
CUDA_EMU_OWN static thread_local bool in_grid = false;
bool launching() { return in_grid; }
namespace {
struct InGrid {
  InGrid() {
    if (in_grid) stop("a launch from inside a kernel");
    in_grid = true;
  }
  ~InGrid() { in_grid = false; }
  InGrid(const InGrid&) = delete;
};
}  // namespace

constexpr size_t kStack = 96u << 10;
constexpr size_t kGuard = 4096;

[[noreturn]] void stop(const char* what) {
  const Fiber* f = B.cur;
  fprintf(stderr, "cuda_emu: %s (block %u.%u.%u, thread %u, warp %u, lane %u)\n", what, B.idx.x, B.idx.y, B.idx.z, f ? thread_number(*f) : 0u, f ? thread_number(*f) / 32u : 0u,
          f ? thread_number(*f) % 32u : 0u);
  fflush(stderr);
  abort();
}

static bool untied_copies();
static void end_bulk();
static void cluster_exit();

namespace {
struct LaneExit {};  // thrown and caught in the same fiber, with no other one in between
}
void bulk::exit_lane() {
  running_lane();
  throw LaneExit{};
}

/* A fiber's stack is reused by the next block: it runs a body, says so, and waits for the next one. */
static void fiber_main() {
  for (;;) {
    try {
      kernel();
    } catch (const LaneExit&) {
    }
    if (untied_copies()) stop("a thread ends with a cp.async it never waited for");
    end_bulk();
    cluster_exit();
    yield(DONE);
  }
}

void yield(State s) {
  Fiber* f = B.cur;
  f->state = s;
  if (_setjmp(f->at) == 0) _longjmp(B.scheduler, 1);
}

CUDA_EMU_OWN static thread_local std::vector<uintptr_t> stacks;  // where those of `fibers` begin, in order
static void resume(Fiber* f) {
  B.cur = f;
  f->state = RUN;
  if (_setjmp(B.scheduler) == 0) {
    if (f->started) _longjmp(f->at, 1);
    f->started = true;
    f->stack.reset(new char[kStack]);
    stacks.insert(std::upper_bound(stacks.begin(), stacks.end(), uintptr_t(f->stack.get())), uintptr_t(f->stack.get()));
    getcontext(&f->start);
    f->start.uc_stack.ss_sp = f->stack.get();
    f->start.uc_stack.ss_size = kStack;
    f->start.uc_link = nullptr;
    makecontext(&f->start, fiber_main, 0);
    setcontext(&f->start);
  }
  B.cur = nullptr;
}

bool own_local(const void* p) {
  if (!B.cur || B.cur->state != RUN) stop("a question about local memory outside a running lane");
  return uintptr_t(p) - uintptr_t(B.cur->stack.get()) < kStack;
}
bool in_local(const void* p) {
  if (own_local(p)) return true;
  const auto behind = std::upper_bound(stacks.begin(), stacks.end(), uintptr_t(p));
  return behind != stacks.begin() && uintptr_t(p) - behind[-1] < kStack;
}

/* In shared_races.cpp, and null in a program that does not link cuda_emulator::races. */
__attribute__((weak)) void races_launch();
__attribute__((weak)) void* races_shared();
__attribute__((weak)) void races_host(void* launch);
__attribute__((weak)) void races_block();
__attribute__((weak)) void races_block_atomic();
__attribute__((weak)) void races_cluster_atomic();
__attribute__((weak)) void races_fence(uint32_t scope);
__attribute__((weak)) void races_fence_of(uint32_t scope, bool acquire, bool release);
__attribute__((weak)) void races_cluster(const std::vector<void*>* blocks, uint64_t instance);
__attribute__((weak)) void* races_state();
__attribute__((weak)) void races_cluster_arrive(uint32_t warp, uint32_t lanes, uint32_t relaxed, uint64_t generation);
__attribute__((weak)) void races_cluster_wait(uint32_t warp, uint32_t lanes, uint64_t generation);
__attribute__((weak)) void races_grid_arrive(uint64_t generation);
__attribute__((weak)) void races_grid_wait(uint64_t generation);
__attribute__((weak)) void races_atomic(const void* word, size_t n, bool writes, const void* code);
__attribute__((weak)) void races_atomic_of(const void* word, size_t n, bool writes, int order, bool store, const void* code);
__attribute__((weak)) void races_block_start();
__attribute__((weak)) void races_warp(uint32_t warp);
__attribute__((weak)) void races_warp_mask(uint32_t warp, uint32_t mask);
__attribute__((weak)) void races_met(const std::vector<uint32_t>& lanes);
__attribute__((weak)) void races_rows(Fiber* const lanes[32], uint32_t rows);
__attribute__((weak)) void races_barrier(const void* word, Touch how, const void* code);
__attribute__((weak)) void races_arrive(const void* word);
__attribute__((weak)) void races_phase(const void* word);
__attribute__((weak)) void races_waited(const void* word);
__attribute__((weak)) void races_tie(const void* word, const Copy* copies, size_t n, const void* code);
__attribute__((weak)) void races_landed(const Copy& copy);
__attribute__((weak)) void races_bulk(const void* p, size_t n, bool landed);

/* Blocks side by side. Each worker is a host thread with one block, and only the one whose turn it is runs. The others wait here, also from inside a lane. */
namespace {
struct Turns {
  std::mutex lock;
  std::vector<std::condition_variable> wake;
  std::vector<uint32_t> live;  // the workers that have a block
  uint32_t now = UINT32_MAX;
  uint64_t rng, limit, since = 0;  // turns since a block ended
  std::function<uint32_t(uint32_t)> choose;  // of emu::choose_turns, in place of the random numbers

  Turns(uint32_t workers, uint64_t seed, uint64_t most) : wake(workers), rng(seed), limit(most) {
    for (uint32_t i = 0; i < workers; ++i) live.push_back(i);
  }
  uint32_t draw(uint32_t n) {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return uint32_t((rng >> 32) % n);
  }
  /* The worker that goes on. */
  uint32_t next() {
    const uint32_t n = uint32_t(live.size());
    if (!choose || n < 2) return live[draw(n)];
    const uint32_t i = choose(n);
    if (i >= n) stop("the function of emu::choose_turns chose a block that is not there");
    return live[i];
  }
  void wait(uint32_t me) {
    std::unique_lock<std::mutex> held(lock);
    wake[me].wait(held, [&] { return now == me; });
  }
  void give(uint32_t to) {
    std::lock_guard<std::mutex> held(lock);
    now = to;
    wake[to].notify_one();
  }
  /* Only the worker whose turn it is calls these, so what they change needs no lock but `now`. */
  void pass(uint32_t me) {
    if (++since > limit)
      stop("no block of the launch ended within the limit of turns: blocks wait for each other in a cycle, or for one that has not started, or the limit of emu::blocks_together is too low");
    const uint32_t to = next();
    if (to == me) return;
    give(to);
    wait(me);
  }
  void leave(uint32_t me) {
    live.erase(std::find(live.begin(), live.end(), me));
    if (!live.empty()) give(next());
  }
  /* A block of a cluster that can do nothing until another one does something. That one calls back(). */
  void park(uint32_t me) {
    if (live.size() < 2) stop("no block of the launch can go on");
    leave(me);
    wait(me);
  }
  void back(uint32_t who) { live.insert(std::lower_bound(live.begin(), live.end(), who), who); }
};
struct Together {
  uint32_t blocks = 1;
  std::function<void()> ready;
  uint64_t limit = 0;
};
CUDA_EMU_OWN thread_local Together together;
CUDA_EMU_OWN thread_local std::function<uint32_t(uint32_t)> chooser;
CUDA_EMU_OWN thread_local std::function<bool(uint3)> which;
CUDA_EMU_OWN thread_local Turns* turns = nullptr;  // only on a worker
CUDA_EMU_OWN thread_local uint32_t worker = 0;
/* Between two steps of a warp, and at a fence: now and then another block goes on here. At a block barrier always. */
void may_pass() {
  if (turns && (turns->choose || !turns->draw(16))) turns->pass(worker);
}
}  // namespace

static uint32_t draw(uint32_t n) {
  B.rng ^= B.rng << 13;
  B.rng ^= B.rng >> 7;
  B.rng ^= B.rng << 17;
  return (uint32_t)((B.rng >> 32) % n);
}

/* Shadow only explicitly instrumented words. Ownership lasts one block. The publisher's
 * value survives a barrier, but earlier accesses can no longer conflict with later ones. */
namespace {
struct ScratchWord {
  uint32_t owner = UINT32_MAX;
  uint32_t readers = 0, writer = 0;
  uint64_t phase = 0;
};
CUDA_EMU_OWN thread_local std::vector<ScratchWord> scratch;
CUDA_EMU_OWN thread_local std::vector<uint64_t> phases;
/* The optional word scratch check models full-warp epochs, not partial-mask
 * publication. Never silently give all lanes a fence on a partial barrier. */
CUDA_EMU_OWN thread_local std::vector<uint8_t> partial_warps, scratch_used_warps;

uint32_t warps_of(uint32_t threads) { return (threads + 31u) / 32u; }
uint32_t lanes_of(uint32_t warp) {  // as a mask
  const uint32_t left = block_threads() - 32u * warp;
  return left < 32u ? (1u << left) - 1u : UINT32_MAX;
}
CUDA_EMU_OWN thread_local uint32_t lanes_here = 32;  // of the warp that meets

struct WarpBarrierGroup {
  const void* site;
  uint32_t mask, arrived = 0;
  uint64_t generation = 1;
};
CUDA_EMU_OWN thread_local std::vector<std::vector<WarpBarrierGroup>> warp_barriers;
CUDA_EMU_OWN thread_local std::vector<const void*> warp_sync_sites;  // by thread of the block: the site of the last __syncwarp it passed
CUDA_EMU_OWN thread_local std::vector<uint32_t> warp_sync_masks;     // and its mask
CUDA_EMU_OWN thread_local uint64_t block_generation = 1;
CUDA_EMU_OWN thread_local uint32_t block_arrived = 0;

WarpBarrierGroup& warp_group(uint32_t warp, const void* site, uint32_t mask) {
  auto& groups = warp_barriers[warp];
  for (auto& group : groups)
    if (group.site == site && group.mask == mask) return group;
  groups.push_back({site, mask});
  return groups.back();
}

uint64_t generation(const Fiber& f) {
  return uint64_t(f.lane.in[1]) | (uint64_t(f.lane.in[2]) << 32);
}

void record_generation(Fiber& f, uint64_t gen) {
  f.lane.in[1] = uint32_t(gen);
  f.lane.in[2] = uint32_t(gen >> 32);
}

/* An mbarrier of the block, by its address. The word holds what the instructions work on. This has what the rules of PTX ask besides. */
struct Meeting {
  uint64_t word;
  bool unseen = false;  // a phase has ended, and no wait has seen it yet
};
CUDA_EMU_OWN thread_local std::map<uint64_t*, Meeting> meetings;
/* cp.async.mbarrier.arrive: the copies of a lane that must be there before the arrival. They stay in the lane's queue until they are. */
struct Tied {
  uint64_t* word;
  Fiber* lane;
  std::vector<Copy> copies;
};
CUDA_EMU_OWN thread_local std::vector<Tied> tied;
/* The bulk copies on their way to barriers of this block, whoever started them. `there` is how many bytes have come. */
struct Flight {
  bulk::Incoming copy;
  uint32_t starter, there = 0;  // the starter's rank in the cluster
};
CUDA_EMU_OWN thread_local std::vector<Flight> flights;
/* A bulk copy of a lane to global memory. */
struct Outgoing {
  Fiber* lane;
  uint32_t group;
  const uint8_t* from;
  uint32_t bytes;
  std::vector<uint8_t> read;  // what a wait_group.read has seen
  std::function<void(const uint8_t*)> write;
};
CUDA_EMU_OWN thread_local std::vector<Outgoing> outgoing;
CUDA_EMU_OWN thread_local std::map<const Fiber*, uint32_t> bulk_groups;
/* The block whose shared memory has a word: that of this host thread, or another one of the cluster. */
struct Home {
  std::map<uint64_t*, Meeting>* meetings;
  std::vector<Flight>* flights;
  uint32_t rank;
};
Home home_of(const void* p, size_t bytes, const char* what);
CUDA_EMU_OWN thread_local uint64_t cycles = 0, looks = 0;  // looks since something else was done
constexpr uint64_t kMostLooks = 1u << 17;

void reset_barriers(uint32_t warps) {
  meetings.clear();
  tied.clear();
  flights.clear();
  outgoing.clear();
  bulk_groups.clear();
  looks = 0;
  warp_barriers.resize(warps);
  for (auto& groups : warp_barriers) groups.clear();
  warp_sync_sites.assign(size_t(warps) * 32u, nullptr);
  warp_sync_masks.assign(size_t(warps) * 32u, 0u);
  block_generation = 1;
  block_arrived = 0;
  partial_warps.assign(warps, 0);
  scratch_used_warps.assign(warps, 0);
}

void advance_generation(uint64_t& gen) {
  if (gen == UINT64_MAX) stop("barrier generation overflow");
  ++gen;
}
}  // namespace

namespace {
CUDA_EMU_OWN thread_local bool one_barrier = false;
void arrive(Fiber* f, const void* site, bool plain) {
  if (!site || block_arrived >= block_threads()) stop("invalid block barrier arrival");
  f->barrier = site;
  f->lane.in[0] = plain;
  record_generation(*f, block_generation);
  ++block_arrived;
  yield(BLOCK);
}
/* B.cur waits at another place in the source than thread 0. */
void meet_elsewhere() {
  if (!one_barrier) stop("threads of a block are at different barriers");
  if (!B.cur->lane.in[0] || !fibers[0]->lane.in[0]) stop("threads of a block are at different barriers, and not all of them at a __syncthreads()");
}
}  // namespace

void block_sync(const void* site) {
  Fiber* f = B.cur;
  if (!f || f->state != RUN) stop("__syncthreads outside a running block");
  arrive(f, site, false);
}

void block_barrier(const void* site) {
  Fiber* f = B.cur;
  if (!f || f->state != RUN) stop("__syncthreads outside a running block");
  arrive(f, site, true);
}

void one_block_barrier(bool on) {
  if (in_grid) stop("emu::one_block_barrier inside a kernel");
  one_barrier = on;
}

void warp_barrier(const void* site, uint32_t mask) {
  Fiber* f = B.cur;
  if (!f || f->state != RUN) stop("__syncwarp outside a running warp");
  const uint32_t member = 1u << (thread_number(*f) % 32u);
  if (!(mask & member)) stop("__syncwarp mask does not include the calling lane");
  if (!site) stop("__syncwarp has no source site");
  const uint32_t warp = thread_number(*f) / 32u;
  mask &= lanes_of(warp);
  auto& group = warp_group(warp, site, mask);
  if (group.arrived & member) stop("duplicate __syncwarp arrival in one generation");
  group.arrived |= member;
  f->barrier = site;
  f->lane.in[0] = mask;
  record_generation(*f, group.generation);
  f->fn = sync_warp_site;
  yield(WARP);
}

namespace {
size_t warp_sync_slot(uint32_t lane, const char* what) {  // of a lane of the calling warp
  Fiber* f = B.cur;
  if (!f || f->state != RUN) stop((std::string("emu::") + what + " outside a running lane").c_str());
  if (lane >= 32u) stop((std::string("emu::") + what + " of a lane that is not 0 to 31").c_str());
  const uint32_t warp = thread_number(*f) / 32u;
  const size_t at = size_t(warp) * 32u + lane;
  if (at >= warp_sync_sites.size() || !(lanes_of(warp) >> lane & 1u)) stop((std::string("emu::") + what + " of a lane that the warp does not have").c_str());
  return at;
}
uint32_t own_lane(const char* what) {
  if (!B.cur || B.cur->state != RUN) stop((std::string("emu::") + what + " outside a running lane").c_str());
  return thread_number(*B.cur) % 32u;
}
}  // namespace
const void* last_warp_sync_site(uint32_t lane) { return warp_sync_sites[warp_sync_slot(lane, "last_warp_sync_site")]; }
const void* last_warp_sync_site() { return last_warp_sync_site(own_lane("last_warp_sync_site")); }
uint32_t last_warp_sync_mask(uint32_t lane) { return warp_sync_masks[warp_sync_slot(lane, "last_warp_sync_mask")]; }
uint32_t last_warp_sync_mask() { return last_warp_sync_mask(own_lane("last_warp_sync_mask")); }

void look_again() {
  if (!B.cur || B.cur->state != RUN) stop("a wait outside a running lane");
  cycles += 16 + looks++;  // faster and faster, so that a wait with a time of its own comes to its end before the limit here
  // Blocks side by side have a limit of their own: one of them may look for as long as another one works.
  if (!turns && looks > kMostLooks) stop("the lanes that still run only wait and look again, and nothing changes: what they wait for never comes");
  yield(LOOK);
}
uint64_t clock_cycles() {
  if (!B.cur || B.cur->state != RUN) stop("a look at the clock outside a running lane");
  return cycles += 8;
}
static uint64_t next_grid_id = 1ULL;
static uint64_t active_grid_id = 0ULL;
uint64_t grid_id() {
  if (!B.cur || B.cur->state != RUN) stop("a look at gridid outside a running lane");
  return __atomic_load_n(&active_grid_id, __ATOMIC_RELAXED);
}
void sleep_lane(uint32_t nanoseconds) {
  if (!B.cur || B.cur->state != RUN) stop("__nanosleep outside a running lane");
  cycles += nanoseconds;
  look_again();
}

/* The word of an mbarrier, as on a GB10: bit 63 is the parity of the phase, bits 43 to 62 are 2^20 less the arrivals that are missing in it, bits 21 to 41 are 2^21 less the
 * bytes that are missing in it, bits 1 to 20 are 2^20 less the arrivals that each phase expects, and bit 0 is the layout. A phase ends when no arrival and no byte is missing, whichever comes last. */
namespace {
constexpr uint64_t kPhase = 1ull << 63, kMissing = 0xFFFFFull << 43, kOne = 1ull << 43, kBytes = 0x1FFFFFull << 21;
uint64_t missing_of(uint64_t word) { return 0x100000ull - (word >> 1 & 0xFFFFFull); }

void lane_at(const uint64_t* word) {
  if (!B.cur || B.cur->state != RUN) stop("an mbarrier instruction outside a running lane");
  check_block(word, 8, 8, "an mbarrier outside shared memory or not aligned");
}
Meeting& meeting(uint64_t* word) {
  const auto found = meetings.find(word);
  if (found == meetings.end()) stop("an mbarrier instruction on a word that __mbarrier_init has not set up, or that is invalid again");
  if (*word != found->second.word) stop("something else has written over an mbarrier");
  return found->second;
}
int32_t bytes_of(uint64_t word) {  // missing ones. Less than 0 if more have come than anyone expects so far
  const int32_t field = int32_t(word >> 21 & 0x1FFFFFu);
  return field & 0x100000 ? 0x200000 - field : -field;
}
/* Ends the phase if nothing is missing in it. */
void phase_end(uint64_t* word, Meeting& m) {
  if (!(m.word & (kMissing | kBytes))) {
    m.word = (m.word ^ kPhase) | (m.word >> 1 & 0xFFFFFull) << 43;  // none missing in the next one either when all have dropped out
    m.unseen = true;
    looks = 0;
    if (races_phase) races_phase(word);
  }
  *word = m.word;
}
/* Arrivals, no more than are missing. */
void arrival(uint64_t* word, Meeting& m, uint32_t count = 1) {
  m.word = (m.word & ~kMissing) | ((m.word + count * kOne) & kMissing);
  phase_end(word, m);
}
void more_bytes(Meeting& m, int64_t bytes) {
  const int64_t all = bytes_of(m.word) + bytes;
  if (all > 0xFFFFF || all < -0xFFFFF) stop("an mbarrier that waits for more than 1048575 bytes, or has got as many too many");
  m.word = (m.word & ~kBytes) | (uint64_t(-all) & 0x1FFFFFull) << 21;
}
/* What PTX asks before an arrival. */
void may_arrive(const Meeting& m) {
  if (m.unseen) stop("an arrival at an mbarrier before a wait has seen that the phase before it ended");
  if (!(m.word & kMissing)) stop("an arrival at an mbarrier that expects none");
}
/* The copies are there, and then the arrival that waited for them. */
void land(size_t i) {
  Tied t = std::move(tied[i]);
  tied.erase(tied.begin() + ptrdiff_t(i));
  Fiber* const running = B.cur;
  auto& queue = t.lane->copies;
  for (const Copy& c : t.copies) {
    const auto here = std::find_if(queue.begin(), queue.end(), [&](const Copy& q) { return q.dst == c.dst && q.src == c.src && q.bytes == c.bytes && q.group == c.group; });
    if (here == queue.end()) continue;  // a wait for its group was first
    B.cur = t.lane;  // for the message
    if (races_landed) races_landed(c);
    B.cur = nullptr;  // no access of a lane that runs
    memcpy(c.dst, c.src, c.bytes);
    queue.erase(here);
  }
  B.cur = t.lane;
  arrival(t.word, meeting(t.word));
  B.cur = running;
  looks = 0;
}
}  // namespace

namespace {
/* What is copied while one of these is there is no access of the lane. */
struct Unseen {
  Fiber* const lane = B.cur;
  Unseen() { B.cur = nullptr; }
  ~Unseen() { B.cur = lane; }
};
/* A bulk copy comes, or the first part of what is left of it, and its barrier hears of these bytes. */
void come(std::vector<Flight>& all, size_t i, bool part) {
  Flight& f = all[i];
  const bool whole = races_bulk && !f.copy.pieces.empty();
  const uint32_t units = (f.copy.bytes - f.there) / f.copy.unit, bytes = part && !whole && units > 1 ? (1 + draw(units - 1)) * f.copy.unit : f.copy.bytes - f.there;
  uint64_t* const word = f.copy.word;
  if (races_bulk && !whole) races_bulk(f.copy.to + f.there, bytes, true);
  if (whole)
    for (const bulk::Piece& p : f.copy.pieces) races_bulk(f.copy.to + p.at, p.bytes, true);
  {
    const Unseen now;
    f.copy.bring(f.there, f.there + bytes);
  }
  f.there += bytes;
  if (f.there == f.copy.bytes) all.erase(all.begin() + ptrdiff_t(i));
  Meeting& m = home_of(word, 8, "").meetings->at(word);
  more_bytes(m, -int64_t(bytes));
  phase_end(word, m);
  looks = 0;
}
}  // namespace

/* Whether the lane has a copy in flight that no mbarrier tracks. */
static bool untied_copies() {
  size_t n = 0;
  for (const Tied& t : tied)
    if (t.lane == B.cur)
      for (const Copy& c : t.copies)
        for (const Copy& q : B.cur->copies) n += q.dst == c.dst && q.src == c.src && q.bytes == c.bytes && q.group == c.group;
  return B.cur->copies.size() > n;
}

void mbarrier_init(uint64_t* word, uint32_t count, uint32_t layout) {
  lane_at(word);
  if (layout && (!count || count > 511)) stop("mbarrier.init.layout::v1 needs a count from 1 to 511");
  if (!count || count > 0xFFFFFu) stop("__mbarrier_init needs a count from 1 to 1048575");
  if (meetings.count(word)) stop("__mbarrier_init of an mbarrier that __mbarrier_inval has not made invalid");
  if (races_barrier) races_barrier(word, Touch::all, __builtin_return_address(0));
  const uint64_t field = 0x100000u - count;
  meetings[word] = {*word = field << 43 | field << 1 | layout};
}
void mbarrier_inval(uint64_t* word) {
  lane_at(word);
  meeting(word);
  for (const Tied& t : tied)
    if (t.word == word) stop("__mbarrier_inval while the mbarrier still tracks a cp.async");
  for (const Flight& f : flights)
    if (f.copy.word == word) stop("mbarrier.inval while a bulk copy to the mbarrier is on its way");
  if (races_barrier) races_barrier(word, Touch::all, __builtin_return_address(0));
  meetings.erase(word);
}
namespace {
uint64_t arrive_at(uint64_t* word, Meeting& m, uint32_t count, uint32_t expect, bool drop) {
  const uint64_t state = m.word >> 32 << 32;  // the lower half of a state is 0
  if (!count && !expect) return state;
  if (count) {
    may_arrive(m);
    if (count > ((0x100000ull - (m.word >> 43 & 0xFFFFFull)) & 0xFFFFFull)) stop("more arrivals at an mbarrier than its phase still expects");
  }
  more_bytes(m, expect);
  if (drop) {
    if (missing_of(m.word) > 0xFFFFFull || missing_of(m.word) < count) stop("__mbarrier_arrive_and_drop when no thread is left to drop out");
    const uint64_t left = missing_of(m.word) - count;
    m.word = (m.word & ~(0xFFFFFull << 1)) | ((0x100000ull - left) & 0xFFFFFull) << 1;
  }
  arrival(word, m, count);
  return state;
}
}  // namespace
uint64_t mbarrier_arrive(uint64_t* word, bool drop) {
  lane_at(word);
  Meeting& m = meeting(word);
  may_arrive(m);
  if (races_barrier) races_barrier(word, Touch::arrival, __builtin_return_address(0));
  if (races_arrive) races_arrive(word);
  return arrive_at(word, m, 1, 0, drop);
}
bool mbarrier_wait(uint64_t* word, bool parity, bool sleep) {
  const auto ended = [&] {
    lane_at(word);
    Meeting& m = meeting(word);
    if (races_barrier) races_barrier(word, Touch::wait, __builtin_return_address(0));
    if (bool(m.word & kPhase) == parity) return false;  // that is the phase that goes on
    m.unseen = false;
    if (races_waited) races_waited(word);
    return true;
  };
  const auto one_lands = [&] {
    std::vector<size_t> here;
    for (size_t i = 0; i < tied.size(); ++i)
      if (tied[i].word == word) here.push_back(i);
    const uint32_t copies = uint32_t(here.size());
    for (size_t i = 0; i < flights.size(); ++i)
      if (flights[i].copy.word == word) here.push_back(i);
    if (here.empty() || !draw(2)) return;
    const uint32_t one = draw(uint32_t(here.size()));
    if (one < copies) land(here[one]);
    else come(flights, here[one], draw(2));
  };
  if (ended()) return true;
  one_lands();
  look_again();
  return sleep && ended();
}
void copies_arrive_on(uint64_t* word) {
  lane_at(word);
  Meeting& m = meeting(word);
  may_arrive(m);
  if ((m.word & kMissing) == kOne) stop("cp.async.mbarrier.arrive makes an mbarrier expect more than 1048575 arrivals");
  if (races_barrier) races_barrier(word, Touch::arrival, __builtin_return_address(0));
  const auto& queue = B.cur->copies;
  if (races_tie) races_tie(word, queue.data(), queue.size(), __builtin_return_address(0));
  *word = m.word -= kOne;
  tied.push_back({word, B.cur, queue});
}
void copy_async_filled(void* dst, const void* src, uint32_t bytes, uint32_t from_source) {
  if (!B.cur || B.cur->state != RUN) stop("a cp.async outside a running lane");
  if (from_source > bytes) stop("cp.async: more bytes of the source than of the copy");
  check_block(dst, bytes, bytes, "cp.async: the destination is outside shared memory or not aligned");
  if ((uintptr_t)src & (bytes - 1)) stop("cp.async: the source is not aligned");
  static const uint8_t zeros[16] = {};
  const auto issue = [](void* to, const void* from, uint32_t n) {
    if (!n) return;
    if (races_store) races_store(to, n);
    memset(to, 0xA5, n);
    B.cur->copies.push_back({to, from, n, B.cur->group});
  };
  issue((uint8_t*)dst + from_source, zeros, bytes - from_source);
  issue(dst, src, from_source);
}

void scratch_access(const void* address, size_t width, bool store) {
  if (!B.cur || B.cur->state != RUN) stop("warp scratch outside a running lane");
  const uintptr_t offset = uintptr_t(address) - uintptr_t(B.sm);
  if ((width != 4 && (store || (width != 1 && width != 2))) || offset >= B.sm_size || width > B.sm_size - offset ||
      ((uintptr_t(address) | offset) & (width - 1)) != 0)
    stop("invalid warp scratch access");
  if (scratch.empty()) {
    scratch.resize((B.sm_size + 3) / 4);
    phases.assign(warps_of(block_threads()), 1);
  }
  const uint32_t warp = thread_number(*B.cur) / 32u, lane = 1u << lane_number();
  if (partial_warps[warp]) stop("warp scratch does not support partial-mask __syncwarp");
  scratch_used_warps[warp] = 1;
  ScratchWord& word = scratch[offset / 4];
  if (word.owner == UINT32_MAX) {
    if (!store) stop("uninitialized warp scratch");
    word.owner = warp;
  }
  if (word.owner != warp) stop("warp scratch used by another warp");
  if (word.phase != phases[warp]) {
    word.phase = phases[warp];
    word.readers = word.writer = 0;
  }
  if (word.writer & ~lane) stop("unordered warp scratch writer");
  if (store) {
    if (word.readers & ~lane) stop("warp scratch reused before peer reads complete");
    word.writer = lane;
  } else {
    word.readers |= lane;
  }
}

/* ---- clusters ---------------------------------------------------------------------------------------------- */

namespace {
struct Window {
  uint8_t* base;  // null: this host thread has not used the variables of that library
  size_t size;
};
/* The `__shared__` variables of this host thread: the thread-local ones of the program and of each library, in one order for all threads. */
std::vector<Window> shared_variables() {
  std::vector<Window> all;
  dl_iterate_phdr([](dl_phdr_info* object, size_t, void* out) {
    for (int i = 0; i < object->dlpi_phnum; ++i)
      if (object->dlpi_phdr[i].p_type == PT_TLS)
        static_cast<std::vector<Window>*>(out)->push_back({static_cast<uint8_t*>(object->dlpi_tls_data), object->dlpi_phdr[i].p_memsz});
    return 0;
  }, &all);
  return all;
}

struct Member {
  uint32_t worker = 0;
  bool stuck = false, ended = false;  // it can do nothing before the cluster barrier completes; it has no thread left
  Window region = {};
  size_t used = 0;
  std::vector<Window> variables;
  std::map<uint64_t*, Meeting>* meetings = nullptr;
  std::vector<Flight>* flights = nullptr;
};
/* A cluster whose blocks run now. Each block has a host thread, and one of them runs at a time, so this needs no lock. */
struct Cluster {
  std::vector<Member> members;    // by rank. None for a block that is a cluster of its own
  std::vector<void*> races;       // of each, for the race check
  uint32_t live = 0, arrived = 0; // threads that have not ended, and those of them that have arrived
  uint64_t generation = 1;        // of the barrier. It never goes back, also from one cluster to the next
  uint64_t instance = 0;          // which cluster of the launch, from 1
  uint3 index = {};
};
struct Arrival {
  bool open = false;  // the warp has arrived and not waited
  uint64_t generation = 0;
};
struct Shape {
  bool given = false;
  dim3 dims{1, 1, 1};
  uint32_t size() const { return dims.x * dims.y * dims.z; }
};
CUDA_EMU_OWN thread_local Cluster alone;
CUDA_EMU_OWN thread_local Cluster* several_blocks = nullptr;  // only on a worker of a launch with clusters
CUDA_EMU_OWN thread_local std::vector<Arrival> arrivals;      // by warp
CUDA_EMU_OWN thread_local Shape shape;
CUDA_EMU_OWN thread_local ClusterPlace place;
Cluster& cluster() { return several_blocks ? *several_blocks : alone; }

/* Every thread that has not ended has arrived: the next arrival is for the next barrier, also before the others have looked. */
void cluster_met(Cluster& c) {
  if (!c.live || c.arrived != c.live) return;
  c.arrived = 0;
  advance_generation(c.generation);
  for (Member& m : c.members)
    if (m.stuck) {
      m.stuck = false;
      turns->back(m.worker);
    }
}

void cluster_begin(Cluster& c, uint32_t threads) {
  c.live = threads;
  c.arrived = 0;
  for (Member& m : c.members) m.stuck = m.ended = false;
}

/* A block starts on this host thread. */
void cluster_block(uint3 idx, uint32_t threads) {
  const dim3 d = shape.dims;
  place.given = shape.given;
  place.dims = d;
  place.grid = dim3(B.grid.x / d.x, B.grid.y / d.y, B.grid.z / d.z);
  place.index = {idx.x / d.x, idx.y / d.y, idx.z / d.z};
  place.block = {idx.x % d.x, idx.y % d.y, idx.z % d.z};
  place.rank = place.block.x + d.x * (place.block.y + d.y * place.block.z);
  place.size = d.x * d.y * d.z;
  arrivals.assign(warps_of(threads), Arrival{});
  if (!several_blocks) cluster_begin(alone, threads);
}

constexpr char kNeverMet[] = "a cluster barrier that some threads of the cluster do not arrive at: they wait for something else";
bool others_cannot_go_on(const Cluster& c) {
  for (uint32_t r = 0; r < c.members.size(); ++r)
    if (r != place.rank && !c.members[r].stuck && !c.members[r].ended) return false;
  return true;
}

/* In place of a function of the warp: the scheduler has the lanes that have not ended meet there. */
void arrive_warp(Lane* const[32]) { stop("__cluster_barrier_arrive requires a scheduler rendezvous"); }
void wait_warp(Lane* const[32]) { stop("__cluster_barrier_wait requires a scheduler rendezvous"); }

enum class Met { no, on, waits };
/* PTX: a barrier.cluster instruction also waits for all threads of the warp that have not ended. */
Met cluster_step(uint32_t w, Fiber* const f[32]) {
  WarpFn at = nullptr;
  uint32_t lanes = 0, releasing = 0;
  for (uint32_t i = 0; i < 32; ++i) {
    if (f[i]->state == DONE) continue;
    if (f[i]->state != WARP || (f[i]->fn != arrive_warp && f[i]->fn != wait_warp) || (at && f[i]->fn != at)) return Met::no;
    at = f[i]->fn;
    lanes |= 1u << i;
    if (!f[i]->lane.in[0]) releasing |= 1u << i;
  }
  if (!at) return Met::no;
  Cluster& c = cluster();
  Arrival& mine = arrivals[w];
  if (at == arrive_warp) {
    mine = {true, c.generation};
    c.arrived += uint32_t(__builtin_popcount(lanes));
    if (races_cluster_arrive) races_cluster_arrive(w, releasing, lanes & ~releasing, c.generation);
    cluster_met(c);
  } else {
    if (mine.generation == c.generation) return Met::waits;
    mine.open = false;
    if (races_cluster_wait) races_cluster_wait(w, lanes, mine.generation);
  }
  for (uint32_t i = 0; i < 32; ++i)
    if (lanes & (1u << i)) f[i]->state = RUN;
  return Met::on;
}

/* No warp of the block can go on. Whether one waits for the cluster. If so it can go on when this returns. */
bool cluster_waits(uint32_t warps) {
  Cluster& c = cluster();
  Fiber* waits = nullptr;
  for (uint32_t w = 0; w < warps; ++w)
    for (uint32_t i = 0; i < 32; ++i) {
      Fiber* const f = fibers[32 * w + i].get();
      if (f->state == DONE) continue;
      if (f->state != WARP || (f->fn != arrive_warp && f->fn != wait_warp)) break;
      if (arrivals[w].generation != c.generation) return true;  // a later warp of the block was the last one
      waits = f;
      break;
    }
  if (!waits) return false;
  if (others_cannot_go_on(c)) {
    B.cur = waits;
    stop(kNeverMet);
  }
  c.members[place.rank].stuck = true;
  turns->park(worker);
  return true;
}

/* The block of this host thread has ended. Its shared memory stays with another pattern, until all blocks of the cluster have ended. */
void cluster_block_ended(Cluster& c) {
  Member& mine = c.members[place.rank];
  mine.ended = true;
  memset(B.sm, 0xDD, mine.used);
  for (const Member& m : c.members)
    if (m.stuck && others_cannot_go_on(c)) stop(kNeverMet);
  for (const Member& m : c.members)
    if (!m.ended) return;
  for (const Member& m : c.members) {
    for (size_t i = 0; i < m.used; ++i)
      if (m.region.base[i] != 0xDD) stop("a write to the shared memory of a block that had ended");
    for (size_t i = 0; i < kGuard; ++i)
      if (m.region.base[m.used + i] != 0x5A) stop("a write past the shared memory of another block of the cluster");
  }
}

/* Of an address in shared memory: whose, in which window (0 the region, then the variables), and how far in. */
struct Spot {
  uint32_t rank, window;
  size_t offset;
};
constexpr uint32_t kNobody = UINT32_MAX;
bool in(const Window& w, const void* p, size_t& offset) {
  offset = uintptr_t(p) - uintptr_t(w.base);
  return w.base && offset < w.size;
}
Spot find(const void* p) {
  size_t at;
  if (in({B.sm, B.sm_cap}, p, at)) return at < B.sm_size ? Spot{place.rank, 0, at} : Spot{kNobody, 0, 0};
  const auto variables = [&](const std::vector<Window>& all, uint32_t rank) {
    for (uint32_t i = 0; i < all.size(); ++i)
      if (in(all[i], p, at)) return Spot{rank, i + 1, at};
    return Spot{kNobody, 0, 0};
  };
  const std::vector<Member>& members = cluster().members;
  for (uint32_t r = 0; r < members.size(); ++r) {
    if (in(members[r].region, p, at)) return at < members[r].used ? Spot{r, 0, at} : Spot{kNobody, 0, 0};
    const Spot s = variables(members[r].variables, r);
    if (s.rank != kNobody) return s;
  }
  return variables(shared_variables(), place.rank);
}
Spot spot(const void* p) {
  if (!B.cur || B.cur->state != RUN) stop("a cluster function outside a running lane");
  return find(p);
}
constexpr const char* kUnknownToRaces = "the race check does not know copies, mbarriers and matrix rows in a __shared__ variable with a size of its own: use the dynamic shared memory";
Spot shared_spot(const void* p, const char* what) {
  const Spot s = spot(p);
  if (s.rank == kNobody) stop(what);
  return s;
}
void* address(Spot s, uint32_t rank);
Home home_of(const void* p, size_t bytes, const char* what) {
  const uint8_t* const at = static_cast<const uint8_t*>(p);
  if (at >= B.sm && at + bytes <= B.sm + B.sm_size) return {&meetings, &flights, place.rank};
  const std::vector<Member>& members = cluster().members;
  for (uint32_t r = 0; r < members.size(); ++r) {
    const Member& m = members[r];
    if (at < m.region.base || at + bytes > m.region.base + m.used) continue;
    if (m.ended) stop("a bulk copy or an mbarrier instruction to a block that has ended");
    return {m.meetings, m.flights, r};
  }
  const Spot s = find(p);
  if (s.rank == kNobody || !s.window || !bytes || find(at + bytes - 1).window != s.window) stop(what);
  if (races_launch) stop(kUnknownToRaces);
  if (s.rank == place.rank) return {&meetings, &flights, place.rank};
  if (members[s.rank].ended) stop("a bulk copy or an mbarrier instruction to a block that has ended");
  return {members[s.rank].meetings, members[s.rank].flights, s.rank};
}
void* address(Spot s, uint32_t rank) {
  const std::vector<Member>& members = cluster().members;
  if (s.window == 0) return (members.empty() ? B.sm : members[rank].region.base) + s.offset;
  const std::vector<Window> own = members.empty() ? shared_variables() : std::vector<Window>{};
  const std::vector<Window>& all = members.empty() ? own : members[rank].variables;
  if (s.window > all.size() || !all[s.window - 1].base) stop("a __shared__ variable of a library that the other block has not used yet: use one in ready() of emu::blocks_together");
  return all[s.window - 1].base + s.offset;
}
}  // namespace

/* A GB10 has 16 MiB for each block, and dynamic shared memory starts at byte 1024 if the kernel has no `__shared__` variable of its own.
 * Where such a variable is there is up to nvcc. Here those of library i start at (i + 1) MiB. */
constexpr uint32_t kDynamic = 0x400, kLibrary = 1u << 20, kBlock = 1u << 24;
namespace {
/* For device_shared_addresses(): the variables that the kernel has said, which are the same for each block. */
struct Said {
  uint32_t window;
  size_t offset, bytes;
  uint32_t at;  // in the window of the block
};
struct Numbers {
  bool on = false;
  uint32_t variables = 0;
};
CUDA_EMU_OWN thread_local Numbers numbers;
CUDA_EMU_OWN thread_local std::vector<Said> said;
}  // namespace
bool device_shared() { return numbers.on; }
uint32_t shared_start() { return kDynamic + numbers.variables; }
namespace {
Meeting& meeting_at(uint64_t* word, Home& home) {
  if (!B.cur || B.cur->state != RUN) stop("an mbarrier instruction outside a running lane");
  if (uintptr_t(word) % 8u) stop("an mbarrier outside shared memory or not aligned");
  home = home_of(word, 8, "an mbarrier outside shared memory or not aligned");
  const auto found = home.meetings->find(word);
  if (found == home.meetings->end()) stop("an mbarrier instruction on a word that mbarrier.init has not set up, or that is invalid again");
  if (*word != found->second.word) stop("something else has written over an mbarrier");
  if (races_barrier && home.rank != place.rank) stop("the race check does not know mbarriers and bulk copies between blocks");
  return found->second;
}
/* All that is on its way to this block, and from it to others of the cluster. */
void bulk_block_ends() {
  while (!flights.empty()) come(flights, 0, false);
  for (Member& m : cluster().members) {
    if (m.ended || !m.flights || m.flights == &flights) continue;
    for (size_t i = m.flights->size(); i-- > 0;)
      if ((*m.flights)[i].starter == place.rank) come(*m.flights, i, false);
  }
}
void write_out(Outgoing& o) {
  const Unseen now;
  o.write(o.read.empty() ? o.from : o.read.data());
}
}  // namespace

namespace bulk {
uint64_t arrive(uint64_t* word, uint32_t count, uint32_t expect, bool drop) {
  Home home;
  Meeting& m = meeting_at(word, home);
  if (races_barrier) races_barrier(word, Touch::arrival, __builtin_return_address(0));
  if (races_arrive && count) races_arrive(word);
  return arrive_at(word, m, count, expect, drop);
}
void transact(uint64_t* word, uint32_t bytes, bool more) {
  Home home;
  Meeting& m = meeting_at(word, home);
  if (races_barrier) races_barrier(word, Touch::arrival, __builtin_return_address(0));
  if (!bytes) return;
  more_bytes(m, more ? int64_t(bytes) : -int64_t(bytes));
  phase_end(word, m);
}
/* The word is the lower half of the host's address, which __cvta_generic_to_shared gives here, or an address as a GB10 has it: ptx_inline.h takes both too. */
uint8_t* window(uint32_t at, size_t bytes, bool own, const char* what) {
  if (!B.cur || B.cur->state != RUN) stop("an instruction on shared memory outside a running lane");
  uint8_t* found = nullptr;
  for (uint32_t r = own ? place.rank : 0; r < (own ? place.rank + 1 : place.size); ++r) {
    uint8_t* const base = r == place.rank ? B.sm : static_cast<uint8_t*>(address({r, 0, 0}, r));
    const uint32_t device = r * kBlock + shared_start();
    for (const uint32_t first : {numbers.on ? device : uint32_t(uintptr_t(base)), device}) {
      const uint32_t offset = at - first;
      if (offset > B.sm_size || bytes > B.sm_size - offset) continue;
      if (found && found != base + offset) stop("a shared address of 32 bits that can stand for two places");
      found = base + offset;
    }
  }
  for (uint32_t r = own ? place.rank : 0; !found && r < (own ? place.rank + 1 : place.size); ++r) found = variable_at(at, bytes, r);
  if (!found) stop(what);
  return found;
}
uint8_t* at_rank(uint8_t* p, uint32_t rank) { return static_cast<uint8_t*>(cluster_map(p, rank)); }

uint32_t offset_of(const uint8_t* p) {
  for (uint32_t r = 0; r < place.size; ++r) {
    const uint8_t* const base = r == place.rank ? B.sm : static_cast<const uint8_t*>(address({r, 0, 0}, r));
    if (size_t(p - base) < B.sm_size) return uint32_t(p - base);
  }
  stop("an address outside the shared memory of the cluster");
}

void start(Incoming copy) {
  Home home;
  Meeting& m = meeting_at(copy.word, home);
  (void)m;
  if (home_of(copy.to, copy.bytes, "a bulk copy: the destination is outside the shared memory of the cluster").rank != home.rank)
    stop("a bulk copy whose mbarrier is not in the block of its destination");
  if (!copy.bytes) return;
  const std::vector<Piece> all = copy.pieces.empty() ? std::vector<Piece>{{0, copy.bytes}} : copy.pieces;
  if (races_tie && copy.replaces && copy.from) {
    std::vector<Copy> parts;
    for (const Piece& p : all) parts.push_back({copy.to + p.at, copy.from, p.bytes, 0});
    races_tie(copy.word, parts.data(), parts.size(), __builtin_return_address(0));
    for (const Piece& p : all) races_bulk(copy.to + p.at, p.bytes, false);
  } else if (races_tie) stop("the race check does not know reductions in shared memory by bulk copies, and st.async");
  if (copy.replaces) {
    const Unseen now;
    for (const Piece& p : all) memset(copy.to + p.at, 0xA5, p.bytes);
  }
  home.flights->push_back({std::move(copy), place.rank});
}
void start_out(const uint8_t* from, uint32_t bytes, std::function<void(const uint8_t*)> write) {
  if (races_launch) stop("the race check does not know bulk copies to global memory");
  if (bytes) outgoing.push_back({B.cur, bulk_groups[B.cur], from, bytes, {}, std::move(write)});
}
void commit() {
  running_lane();
  ++bulk_groups[B.cur];
}
void wait(uint32_t groups, bool read) {
  running_lane();
  const uint32_t now = bulk_groups[B.cur];
  for (size_t i = 0; i < outgoing.size();) {
    Outgoing& o = outgoing[i];
    if (o.lane != B.cur || uint64_t(o.group) + groups >= now) {
      ++i;
      continue;
    }
    if (!read) {
      write_out(o);
      outgoing.erase(outgoing.begin() + ptrdiff_t(i));
      continue;
    }
    if (o.read.empty()) o.read.assign(o.from, o.from + o.bytes);
    ++i;
  }
}
}  // namespace bulk

/* A lane ends. What a wait_group.read has seen is written, and the rest had no wait at all. */
static void end_bulk() {
  for (size_t i = 0; i < outgoing.size();) {
    if (outgoing[i].lane != B.cur) {
      ++i;
      continue;
    }
    if (outgoing[i].read.empty()) stop("a thread ends with a cp.async.bulk to global memory it never waited for");
    write_out(outgoing[i]);
    outgoing.erase(outgoing.begin() + ptrdiff_t(i));
  }
}

static void cluster_exit() {
  Cluster& c = cluster();
  const Arrival& mine = arrivals[thread_number(*B.cur) / 32u];
  if (mine.open && mine.generation == c.generation) --c.arrived;
  --c.live;
  cluster_met(c);
}

const ClusterPlace& cluster_place() {
  if (!B.cur || B.cur->state != RUN) stop("a cluster function outside a running lane");
  return place;
}
bool in_block(const void* p) {
  if (in_shared(p)) return true;
  size_t at;
  for (const Window& w : shared_variables())
    if (in(w, p, at)) return true;
  return false;
}
bool in_variables(const void* p, size_t n) {
  if (!B.cur || B.cur->state != RUN || !n) return false;
  const Spot s = find(p);
  if (s.rank != place.rank || !s.window || find(static_cast<const uint8_t*>(p) + n - 1).window != s.window) return false;
  if (races_launch) stop(kUnknownToRaces);
  return true;
}
/* The pointer into this window that has these low 32 bits. The place right behind the last byte is one too. */
static uint8_t* completed(const void* base, size_t size, uint32_t low) {
  const uint32_t at = low - uint32_t(uintptr_t(base));
  return base && at <= size ? static_cast<uint8_t*>(const_cast<void*>(base)) + at : nullptr;
}
namespace {
/* The thread-local variables of a program or library by its own symbol table, as nothing else says where one ends: in the order of their places, without those of the emulator. */
struct Extent {
  size_t at, size;
  std::string name;
};
struct Extents {
  bool known = false;  // false: it was stripped, or its file is gone
  std::vector<Extent> all;
};
Extents extents_of(const char* file) {
  Extents r;
  const int f = open(file, O_RDONLY | O_CLOEXEC);
  if (f < 0) return r;
  struct stat info;
  const size_t size = fstat(f, &info) ? 0 : size_t(info.st_size);
  void* const map = size < sizeof(ElfW(Ehdr)) ? MAP_FAILED : mmap(nullptr, size, PROT_READ, MAP_PRIVATE, f, 0);
  close(f);
  if (map == MAP_FAILED) return r;
  const char* const all = static_cast<const char*>(map);
  const auto inside = [&](uint64_t at, uint64_t bytes) { return at <= size && bytes <= size - at; };
  const auto& head = *reinterpret_cast<const ElfW(Ehdr)*>(all);
  if (!memcmp(head.e_ident, ELFMAG, SELFMAG) && head.e_shentsize == sizeof(ElfW(Shdr)) && head.e_shoff % alignof(ElfW(Shdr)) == 0 && inside(head.e_shoff, uint64_t(head.e_shnum) * sizeof(ElfW(Shdr))) && head.e_shstrndx < head.e_shnum) {
    const auto* const sections = reinterpret_cast<const ElfW(Shdr)*>(all + head.e_shoff);
    const auto text = [&](const ElfW(Shdr)& table, size_t at) -> const char* {
      if (table.sh_type != SHT_STRTAB || !inside(table.sh_offset, table.sh_size) || at >= table.sh_size || !memchr(all + table.sh_offset + at, 0, table.sh_size - at)) return "";
      return all + table.sh_offset + at;
    };
    for (size_t i = 0; i < head.e_shnum; ++i) {
      const auto& table = sections[i];
      if (table.sh_type != SHT_SYMTAB || table.sh_entsize != sizeof(ElfW(Sym)) || table.sh_offset % alignof(ElfW(Sym)) || !inside(table.sh_offset, table.sh_size) || table.sh_link >= head.e_shnum) continue;
      r.known = true;
      const auto* const symbols = reinterpret_cast<const ElfW(Sym)*>(all + table.sh_offset);
      for (size_t k = 0; k < table.sh_size / sizeof(ElfW(Sym)); ++k) {
        const auto& s = symbols[k];
        if (ELF64_ST_TYPE(s.st_info) != STT_TLS || !s.st_size || s.st_shndx == SHN_UNDEF || s.st_shndx >= head.e_shnum) continue;
        if (!strcmp(text(sections[head.e_shstrndx], sections[s.st_shndx].sh_name), "emu_own")) continue;
        const char* const name = text(sections[table.sh_link], s.st_name);
        if (!strcmp(name, "cuda_emu_launch_memory")) continue;
        int bad = 0;
        char* const plain = abi::__cxa_demangle(name, nullptr, nullptr, &bad);
        r.all.push_back({size_t(s.st_value), size_t(s.st_size), plain ? plain : name});
        free(plain);
      }
    }
  }
  munmap(map, size);
  std::sort(r.all.begin(), r.all.end(), [](const Extent& a, const Extent& b) { return a.at < b.at; });
  return r;
}
/* Of the i-th object that dl_iterate_phdr names. Read once for each file and place. */
const Extents& extents(size_t i) {
  static std::mutex lock;
  static std::map<std::pair<uintptr_t, std::string>, Extents> known;
  struct Find {
    size_t left;
    std::pair<uintptr_t, std::string> key;
  } find{i, {}};
  dl_iterate_phdr([](dl_phdr_info* object, size_t, void* to) {
    Find& f = *static_cast<Find*>(to);
    for (int k = 0; k < object->dlpi_phnum; ++k)
      if (object->dlpi_phdr[k].p_type == PT_TLS && !f.left--) return f.key = {uintptr_t(object->dlpi_addr), object->dlpi_name}, 1;
    return 0;
  }, &find);
  const std::lock_guard<std::mutex> guard(lock);
  const auto found = known.find(find.key);
  return found != known.end() ? found->second : known[find.key] = extents_of(find.key.second.empty() ? "/proc/self/exe" : find.key.second.c_str());
}
CUDA_EMU_OWN thread_local uintptr_t last_variable = 0;  // of this host thread, the last one that was found, in the program itself
CUDA_EMU_OWN thread_local size_t last_bytes = 0;
}  // namespace
/* All n bytes have to be in one variable. One that begins in a variable and ends behind it stops here, before anything is written. */
uint8_t* in_variable(uint64_t address, size_t n, bool low) {
  if (!low && address - last_variable < last_bytes && n <= last_bytes - (address - last_variable)) return reinterpret_cast<uint8_t*>(uintptr_t(address));
  const std::vector<Window> all = shared_variables();
  for (size_t i = 0; i < all.size(); ++i) {
    const Window& w = all[i];
    const uint64_t at = low ? uint32_t(address) - uint32_t(uintptr_t(w.base)) : address - uintptr_t(w.base);
    if (!w.base || at >= w.size || in_shared(w.base + at)) continue;
    const Extents& e = extents(i);
    if (!e.known) stop("an instruction on a `__shared__` variable with a size of its own, in a program or library without its symbol table: where the variable ends is not known. Do not strip it");
    for (const Extent& v : e.all) {
      if (at - v.at >= v.size) continue;
      if (n > v.size - (at - v.at)) {
        char text[512];
        snprintf(text, sizeof text, "%zu bytes from byte %zu on of the `__shared__` variable %.300s, which has %zu", n, size_t(at - v.at), v.name.c_str(), v.size);
        stop(text);
      }
      if (!i) last_variable = uintptr_t(w.base) + v.at, last_bytes = v.size;
      return w.base + at;
    }
  }
  return nullptr;
}
void device_shared_addresses(bool on, uint32_t variables) {
  if (in_grid) stop("emu::device_shared_addresses inside a kernel");
  if (variables > 101376u) stop("more __shared__ variables than the shared memory of a block");
  numbers = {on, on ? variables : 0};
}
void shared_variable(const void* variable, size_t bytes, size_t align) {
  if (!numbers.on) return;
  if (!B.cur || B.cur->state != RUN) stop("emu::shared_variable outside a running lane");
  const Spot s = spot(variable);
  if (s.rank != place.rank || !s.window || !bytes || !align || align & (align - 1)) stop("emu::shared_variable of something that is no __shared__ variable of this block");
  for (const Said& v : said)
    if (v.window == s.window && v.offset == s.offset) {
      if (v.bytes != bytes || v.at % align) stop("emu::shared_variable twice for a variable, with another size");
      return;
    }
  const size_t at = ((said.empty() ? kDynamic : said.back().at + said.back().bytes) + align - 1) & ~(align - 1);
  if (at + bytes > shared_start()) stop("emu::shared_variable: more variables than emu::device_shared_addresses was told");
  said.push_back({s.window, s.offset, bytes, uint32_t(at)});
}
uint64_t to_shared(const void* p) {
  if (!B.cur || B.cur->state != RUN) stop("__cvta_generic_to_shared outside a running lane");
  if (p == B.sm + B.sm_size) return uint64_t(place.rank) * kBlock + shared_start() + B.sm_size;  // right behind the last byte
  const Spot s = shared_spot(p, "__cvta_generic_to_shared of an address outside the shared memory of this block or its cluster");
  if (!s.window) return uint64_t(s.rank) * kBlock + shared_start() + s.offset;
  for (const Said& v : said)
    if (v.window == s.window && s.offset - v.offset < v.bytes) return uint64_t(s.rank) * kBlock + v.at + (s.offset - v.offset);
  // Also right behind one that was said: on the host another variable can begin there.
  stop("__cvta_generic_to_shared of a __shared__ variable that the kernel did not give to emu::shared_variable, or of the place behind one");
}
/* The way back from to_shared(). A place between two variables is none. */
static void* from_device(uint64_t number) {
  const uint32_t rank = uint32_t(number / kBlock), at = uint32_t(number % kBlock), start = shared_start();
  if (number / kBlock < place.size) {
    if (at >= start && at - start < B.sm_size) return address({rank, 0, at - start}, rank);
    if (at - start == B.sm_size && rank == place.rank) return B.sm + B.sm_size;
    for (const Said& v : said)
      if (at - v.at < v.bytes) return address({rank, v.window, v.offset + (at - v.at)}, rank);
    for (const Said& v : said)
      if (at == v.at + v.bytes) return address({rank, v.window, v.offset + v.bytes}, rank);
  }
  stop("__cvta_shared_to_generic of a number that is no place in the shared memory of this block or its cluster");
}
void* from_shared(uint64_t number) {
  if (!B.cur || B.cur->state != RUN) stop("__cvta_shared_to_generic outside a running lane");
  if (numbers.on) return from_device(number);
  const auto here = [](const void* p) { return p == B.sm + B.sm_size || spot(p).rank != kNobody; };
  void* const whole = reinterpret_cast<void*>(number);
  if (here(whole)) return whole;
  void* found = nullptr;
  if (!(number >> 32)) {
    const auto look = [&](const Window& w) {
      void* const p = completed(w.base, w.size, uint32_t(number));
      if (!p || !here(p) || p == found) return;
      if (found) stop("__cvta_shared_to_generic: two places in shared memory have these low 32 bits");
      found = p;
    };
    look({B.sm, B.sm_size});
    for (const Window& w : shared_variables()) look(w);
    for (const Member& m : cluster().members) {
      look({m.region.base, m.used});
      for (const Window& w : m.variables) look(w);
    }
  }
  if (!found) stop("__cvta_shared_to_generic of a number that is no place in the shared memory of this block or its cluster");
  return found;
}
uint8_t* variable_at(uint32_t number, size_t bytes, uint32_t rank) {
  if (!B.cur || B.cur->state != RUN) stop("an instruction on shared memory outside a running lane");
  if (rank == UINT32_MAX) rank = place.rank;
  uint8_t* found = nullptr;
  if (numbers.on) {
    const uint32_t at = number % kBlock;
    for (const Said& v : said)
      if (number / kBlock == rank && at - v.at < v.bytes && bytes <= v.bytes - (at - v.at)) found = static_cast<uint8_t*>(address({rank, v.window, v.offset + (at - v.at)}, rank));
  } else {
    const std::vector<Member>& members = cluster().members;
    for (const Window& w : members.empty() ? shared_variables() : members[rank].variables) {
      uint8_t* const p = completed(w.base, w.size, number);
      if (!p || bytes > size_t(w.base + w.size - p) || !find(p).window || find(p + bytes - 1).rank == kNobody) continue;
      if (found) stop("a shared address of 32 bits that can stand for two places");
      found = p;
    }
  }
  if (found && races_launch) stop(kUnknownToRaces);
  return found;
}
uint64_t to_local(const void* p) {
  if (in_parameter(p)) stop("__cvta_generic_to_local of an address in a __grid_constant__ parameter");
  if (!own_local(p) && !own_local(static_cast<const char*>(p) - 1)) stop("__cvta_generic_to_local of an address outside the local memory of this lane");
  return uintptr_t(p);
}
namespace {
struct Named {
  const uint8_t* place;
  size_t bytes;
  uint64_t number;
};
/* The number of a place in one of these. The place right behind one has a number too, if it is not in another one. */
uint64_t number_of(const std::vector<Named>& all, const void* p, const char* none) {
  for (const size_t behind : {0, 1})
    for (const Named& n : all)
      if (uintptr_t(p) - uintptr_t(n.place) < n.bytes + behind) return n.number + (uintptr_t(p) - uintptr_t(n.place));
  stop(none);
}
void* place_of(const std::vector<Named>& all, uint64_t number, const char* none) {
  for (const size_t behind : {0, 1})
    for (const Named& n : all)
      if (number - n.number < n.bytes + behind) return const_cast<uint8_t*>(n.place) + (number - n.number);
  stop(none);
}
bool in_one(const std::vector<Named>& all, const void* p) {
  for (const Named& n : all)
    if (uintptr_t(p) - uintptr_t(n.place) < n.bytes) return true;
  return false;
}
/* Of the program and not of a host thread. The objects behind the variables are made before main. */
std::vector<Named>& constants() {
  static std::vector<Named> all;
  return all;
}
uint64_t rounded(uint64_t at, size_t align) { return (at + align - 1) / align * align; }
}  // namespace
ConstantVariable::ConstantVariable(const void* variable, size_t bytes, size_t align, uint32_t place, uint32_t of_file) {
  static std::vector<std::pair<Named, size_t>> file;  // with the alignment. The variables of one file are made one after the other, before those of the next
  static uint32_t made = 0;
  if (!made) file.assign(of_file, {});
  file[place] = {{static_cast<const uint8_t*>(variable), bytes, 0}, align};
  if (++made < of_file) return;
  made = 0;
  auto& all = constants();
  for (auto& [named, to] : file) {
    named.number = rounded(all.empty() ? 0 : all.back().number + all.back().bytes, to);
    all.push_back(named);
  }
}
struct Parameters::Known {
  const Fiber* lane;
  std::vector<Named> grid;
  Known* before;
};
namespace {
CUDA_EMU_OWN thread_local Parameters::Known* parameters = nullptr;
const Parameters::Known* parameters_here(const void* p = nullptr) {
  if (!B.cur || B.cur->state != RUN) stop("a question about the parameters of a kernel outside a running lane");
  const Parameters::Known* k = parameters;
  while (k && k->lane != B.cur) k = k->before;
  // Each lane has a copy of its own here. On a device all lanes have the same one, so an address that another lane handed over is in it too.
  if (p && in_local(p) && !own_local(p))
    for (k = parameters; k && !in_one(k->grid, p);) k = k->before;
  return k;
}
}  // namespace
Parameters::Parameters(std::initializer_list<Parameter> all) : known(new Known{B.cur, {}, parameters}) {
  uint64_t at = 0;
  for (const Parameter& p : all) {
    at = rounded(at, p.align);
    if (p.grid_constant) known->grid.push_back({static_cast<const uint8_t*>(p.place), p.bytes, at});
    at += p.bytes;
  }
  parameters = known;
}
Parameters::~Parameters() {
  Known** at = &parameters;
  while (*at != known) at = &(*at)->before;
  *at = known->before;
  delete known;
}
bool in_constant(const void* p) { return in_one(constants(), p); }
bool in_parameter(const void* p) {
  const auto* k = parameters_here(p);
  return k && in_one(k->grid, p);
}
uint64_t to_constant(const void* p) { return number_of(constants(), p, "__cvta_generic_to_constant of an address in no __constant__ variable that tools/constant_memory.py has marked"); }
void* from_constant(uint64_t number) { return place_of(constants(), number, "__cvta_constant_to_generic of a number that is no place in constant memory"); }
uint64_t to_parameter(const void* p) {
  const auto* k = parameters_here(p);
  return number_of(k ? k->grid : std::vector<Named>{}, p, "__cvta_generic_to_grid_constant of an address in no __grid_constant__ parameter that tools/constant_memory.py has marked");
}
void* from_parameter(uint64_t number) {
  const auto* k = parameters_here();
  return place_of(k ? k->grid : std::vector<Named>{}, number, "__cvta_grid_constant_to_generic of a number that is no place in a __grid_constant__ parameter");
}
uint64_t to_global(const void* p) {
  if (in_constant(p)) stop("__cvta_generic_to_global of an address in constant memory");
  if (B.cur && B.cur->state == RUN && in_parameter(p)) return uintptr_t(p);
  if (numbers.on && B.cur && (in_local(p) || spot(p).rank != kNobody || in_block(p))) stop("__cvta_generic_to_global of an address in shared or local memory");
  return uintptr_t(p);
}
void* from_local(uint64_t number) {
  void* const whole = reinterpret_cast<void*>(number);
  if (own_local(whole)) return whole;
  void* const p = completed(B.cur->stack.get(), kStack, uint32_t(number));
  if (!p || (number >> 32 && p != whole)) stop("__cvta_local_to_generic of a number that is no place in the local memory of this lane");
  return p;
}
void* from_global(uint64_t number) {
  void* const p = reinterpret_cast<void*>(number);
  if (numbers.on && number / kBlock < place.size) stop("__cvta_global_to_generic of a number of shared memory");
  if (in_constant(p)) stop("__cvta_global_to_generic of an address in constant memory");
  if (in_parameter(p)) return p;
  if (in_local(p) || spot(p).rank != kNobody || in_block(p)) stop("__cvta_global_to_generic of an address in shared or local memory");
  return p;
}
bool cluster_shared(const void* p, bool own_block_only) {
  const uint32_t rank = spot(p).rank;
  return own_block_only ? rank == place.rank : rank != kNobody;
}
uint32_t cluster_rank_of(const void* p) { return shared_spot(p, "__cluster_query_shared_rank of an address outside shared memory").rank; }
void* cluster_map(const void* p, uint32_t rank) {
  const Spot s = shared_spot(p, "__cluster_map_shared_rank of an address outside shared memory");
  if (rank >= place.size) stop("__cluster_map_shared_rank to a block that the cluster does not have");
  return address(s, rank);
}
uint2 cluster_multicast(const void* p, uint32_t mask) {
  const Spot s = shared_spot(p, "__cluster_map_shared_multicast of an address outside shared memory");
  const size_t at = s.offset + (s.window ? 0u : shared_start());
  if (at >= kLibrary || s.window >= kBlock / kLibrary) stop("__cluster_map_shared_multicast of a __shared__ variable too far from the first one");
  return {s.rank * kBlock + s.window * kLibrary + uint32_t(at), mask};
}
void* cluster_multicast_target(uint2 to, uint32_t rank) {
  if (!B.cur || B.cur->state != RUN) stop("a cluster function outside a running lane");
  if (rank >= place.size || uint64_t(to.y) >> place.size) stop("a multicast to a block that the cluster does not have");
  const uint32_t window = to.x % kBlock / kLibrary, at = to.x % kLibrary;
  if (to.x / kBlock >= place.size || (!window && (at < shared_start() || at - shared_start() >= B.sm_size))) stop("not an address of __cluster_map_shared_multicast");
  if (!(to.y >> rank & 1u)) return nullptr;
  return address({rank, window, window ? at : at - shared_start()}, rank);
}

void cluster_arrive(bool relaxed) {
  running_lane();
  if (arrivals[thread_number(*B.cur) / 32u].open) stop("__cluster_barrier_arrive again before __cluster_barrier_wait");
  const uint32_t in = relaxed;
  warp_op(arrive_warp, &in, 1);
}
void cluster_wait() {
  running_lane();
  if (!arrivals[thread_number(*B.cur) / 32u].open) stop("__cluster_barrier_wait without __cluster_barrier_arrive before it");
  const uint32_t in = 0;
  warp_op(wait_warp, &in, 1);
}
namespace {
struct Allowed {
  std::mutex lock;
  std::unordered_set<const void*> kernels;
};
Allowed& allowed_kernels() {
  static Allowed all;  // made at the first use, which can be in a constructor of the program
  return all;
}
}  // namespace
void non_portable_clusters(const void* kernel, bool allowed) {
  if (in_grid) stop("emu::non_portable_clusters inside a kernel");
  if (!kernel) stop("emu::non_portable_clusters without a kernel");
  Allowed& all = allowed_kernels();
  std::lock_guard<std::mutex> held(all.lock);
  if (allowed) all.kernels.insert(kernel);
  else all.kernels.erase(kernel);
}
bool non_portable_clusters(const void* kernel) {
  Allowed& all = allowed_kernels();
  std::lock_guard<std::mutex> held(all.lock);
  return all.kernels.count(kernel) != 0;
}
void choose_clusters(std::function<bool(uint3)> preferred) {
  if (in_grid) stop("emu::choose_clusters inside a kernel");
  which = std::move(preferred);
}
void choose_turns(std::function<uint32_t(uint32_t)> choose) {
  if (in_grid) stop("emu::choose_turns inside a kernel");
  chooser = std::move(choose);
}

namespace {
struct ClusterDimRange {
  uintptr_t lo = 0, hi = 0;
  dim3 dims = {0, 0, 0};
  bool valid = false;
};
struct ClusterDimCache {
  std::mutex lock;
  std::vector<uintptr_t> loaded_bases;
  std::vector<ClusterDimRange> ranges;
};
bool parse_u32_part(const char* begin, const char* end, uint32_t& out) {
  while (begin < end && (*begin == ' ' || *begin == '\t')) ++begin;
  while (end > begin && (end[-1] == ' ' || end[-1] == '\t')) --end;
  if (begin == end) return false;
  uint64_t val = 0;
  for (const char* p = begin; p < end; ++p) {
    if (*p < '0' || *p > '9') return false;
    val = val * 10u + uint64_t(*p - '0');
    if (val > UINT32_MAX) return false;
  }
  out = uint32_t(val);
  return true;
}
bool parse_cdim_section_name(const char* name, dim3& dims) {
  constexpr char kPrefix[] = ".cuda_emu_cdim.";
  constexpr size_t kPrefixLen = sizeof(kPrefix) - 1;
  if (strncmp(name, kPrefix, kPrefixLen) != 0) return false;
  const char* p = name + kPrefixLen;
  const char* dot1 = strchr(p, '.');
  if (!dot1) return false;
  const char* dot2 = strchr(dot1 + 1, '.');
  if (!dot2 || strchr(dot2 + 1, '.')) return false;
  return parse_u32_part(p, dot1, dims.x) && parse_u32_part(dot1 + 1, dot2, dims.y) && parse_u32_part(dot2 + 1, dot2 + 1 + strlen(dot2 + 1), dims.z);
}
void load_cdim_sections(uintptr_t base, const char* path, std::vector<ClusterDimRange>& out) {
  FILE* f = fopen(path, "rb");
  if (!f) return;
  Elf64_Ehdr ehdr{};
  const bool header_ok = fread(&ehdr, sizeof ehdr, 1, f) == 1 && memcmp(ehdr.e_ident, ELFMAG, SELFMAG) == 0 && ehdr.e_ident[EI_CLASS] == ELFCLASS64 &&
                         ehdr.e_shentsize == sizeof(Elf64_Shdr) && ehdr.e_shnum > 0 && ehdr.e_shstrndx < ehdr.e_shnum;
  if (!header_ok) {
    fclose(f);
    return;
  }
  std::vector<Elf64_Shdr> shdrs(ehdr.e_shnum);
  if (fseek(f, long(ehdr.e_shoff), SEEK_SET) != 0 || fread(shdrs.data(), sizeof(Elf64_Shdr), ehdr.e_shnum, f) != ehdr.e_shnum) {
    fclose(f);
    return;
  }
  const Elf64_Shdr& shstr = shdrs[ehdr.e_shstrndx];
  std::vector<char> strtab(shstr.sh_size + 1, '\0');
  if (shstr.sh_size == 0 || fseek(f, long(shstr.sh_offset), SEEK_SET) != 0 || fread(strtab.data(), 1, shstr.sh_size, f) != shstr.sh_size) {
    fclose(f);
    return;
  }
  fclose(f);
  const uintptr_t bias = ehdr.e_type == ET_DYN ? base : uintptr_t(0);
  for (const Elf64_Shdr& s : shdrs) {
    if (s.sh_type != SHT_PROGBITS || !(s.sh_flags & SHF_ALLOC) || s.sh_size == 0 || s.sh_name >= shstr.sh_size) continue;
    const char* name = strtab.data() + s.sh_name;
    if (strncmp(name, ".cuda_emu_cdim.", 15) != 0) continue;
    ClusterDimRange entry{};
    entry.lo = bias + uintptr_t(s.sh_addr);
    entry.hi = entry.lo + uintptr_t(s.sh_size);
    entry.valid = parse_cdim_section_name(name, entry.dims);
    out.push_back(entry);
  }
}
}  // namespace

bool declared_cluster_dims(const void* kernel, dim3& dims) {
  if (!kernel) return false;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(kernel);
  struct Owner {
    uintptr_t addr, base = 0;
    const char* name = nullptr;
    bool found = false;
  } owner{addr};
  dl_iterate_phdr(
      [](dl_phdr_info* info, size_t, void* data) {
        Owner* o = static_cast<Owner*>(data);
        for (int i = 0; i < info->dlpi_phnum; ++i) {
          const Elf64_Phdr& ph = info->dlpi_phdr[i];
          if (ph.p_type != PT_LOAD) continue;
          const uintptr_t lo = uintptr_t(info->dlpi_addr) + uintptr_t(ph.p_vaddr);
          const uintptr_t hi = lo + uintptr_t(ph.p_memsz);
          if (o->addr >= lo && o->addr < hi) {
            o->base = uintptr_t(info->dlpi_addr);
            o->name = (info->dlpi_name && info->dlpi_name[0]) ? info->dlpi_name : "/proc/self/exe";
            o->found = true;
            return 1;
          }
        }
        return 0;
      },
      &owner);
  if (!owner.found) return false;
  static ClusterDimCache cache;
  std::lock_guard<std::mutex> held(cache.lock);
  if (std::find(cache.loaded_bases.begin(), cache.loaded_bases.end(), owner.base) == cache.loaded_bases.end()) {
    cache.loaded_bases.push_back(owner.base);
    load_cdim_sections(owner.base, owner.name, cache.ranges);
  }
  for (const ClusterDimRange& r : cache.ranges) {
    if (addr >= r.lo && addr < r.hi) {
      if (!r.valid) stop("__cluster_dims__ requires integer literal dimensions");
      if (!r.dims.x || !r.dims.y || !r.dims.z) stop("a cluster without blocks in one dimension");
      dims = r.dims;
      return true;
    }
  }
  return false;
}

/* ---- the barriers with a number ---- */
namespace {
constexpr uint32_t kNoCount = UINT32_MAX;
CUDA_EMU_OWN thread_local bool named = false;    // this block has been at one
CUDA_EMU_OWN thread_local bool revived = false;  // warps go on that were at a __syncthreads()
void named_warp(Lane* const[32]) { stop("a named barrier requires the scheduler"); }
void arrive_named(uint32_t id, uint32_t count) {
  if (!B.cur || B.cur->state != RUN) stop("a named barrier outside a running lane");
  if (id > 15u) stop("a named barrier has a number from 0 to 15");
  if (count != kNoCount && (!count || count % 32u)) stop("the count of a named barrier is no multiple of 32 threads");
  if (count != kNoCount && count > block_threads()) stop("the count of a named barrier is more than the block has");
  named = true;
  const uint32_t in[2] = {id, count};
  warp_op(named_warp, in, 2);
}
bool at_syncthreads(const Fiber& f) { return f.state == BLOCK && f.lane.in[0]; }
bool at_named(const Fiber& f) { return f.state == WARP && f.fn == named_warp; }
/* The lanes of a warp that have not ended, if all of them wait at a named barrier, or at a __syncthreads(), which is barrier 0 for all. */
struct Here {
  uint32_t live = 0, id = 0, count = 0;
  bool waits = false, by_number = false;
};
Here look_at(uint32_t w) {
  Here h;
  h.waits = true;
  for (uint32_t i = 0; i < 32; ++i) {
    Fiber& f = *fibers[32 * w + i];
    if (f.state == DONE) continue;
    const bool number = at_named(f);
    if (!number && !at_syncthreads(f)) h.waits = false;
    if (!h.live) h.id = number ? f.lane.in[0] : 0u, h.count = number ? f.lane.in[1] : kNoCount;
    h.live |= 1u << i;
    h.by_number |= number;
  }
  if (!h.live || !h.waits || !h.by_number) return h;
  for (uint32_t i = 0; i < 32; ++i) {
    Fiber& f = *fibers[32 * w + i];
    if (f.state == DONE) continue;
    B.cur = &f;
    if ((at_named(f) ? f.lane.in[0] : 0u) != h.id) stop("the lanes of a warp are at different named barriers");
    if ((at_named(f) ? f.lane.in[1] : kNoCount) != h.count) stop("the lanes of a warp give different counts at a named barrier");
  }
  B.cur = nullptr;
  return h;
}
/* Lets those go on whose barrier has all it waits for. */
bool named_go() {
  const uint32_t warps = warps_of(block_threads());
  std::vector<Here> here(warps);
  uint32_t live = 0;
  for (uint32_t w = 0; w < warps; ++w) here[w] = look_at(w), live += here[w].live != 0;
  bool on = false;
  for (uint32_t id = 0; id < 16; ++id) {
    uint32_t at = 0, count = 0;
    bool by_number = false;
    for (uint32_t w = 0; w < warps; ++w) {
      const Here& h = here[w];
      if (!h.live || !h.waits || h.id != id) continue;
      if (at++ && h.count != count) {
        for (uint32_t i = 0; i < 32; ++i)
          if (h.live >> i & 1u) { B.cur = fibers[32 * w + i].get(); break; }
        stop("warps at one named barrier give different counts, or only some of them one");
      }
      count = h.count;
      by_number |= h.by_number;
    }
    // Where all are at a __syncthreads(), the block barrier sees to them.
    if (!by_number || at < (count == kNoCount ? live : count / 32u)) continue;
    std::vector<uint32_t> lanes(warps);
    uint32_t left = count == kNoCount ? live : count / 32u;
    for (uint32_t w = 0; w < warps && left; ++w) {
      const Here& h = here[w];
      if (!h.live || !h.waits || h.id != id) continue;
      --left;
      lanes[w] = h.live;
      if (!scratch.empty()) ++phases[w];
      for (uint32_t i = 0; i < 32; ++i) {
        if (!(h.live >> i & 1u)) continue;
        Fiber& f = *fibers[32 * w + i];
        if (f.state == BLOCK) --block_arrived, revived = true;
        f.state = RUN;
      }
    }
    if (races_met) races_met(lanes);
    on = true;
  }
  if (on) looks = 0;
  return on;
}
/* When no warp has a turn: true if one can go on. */
bool named_goes_on(uint32_t threads) {
  if (!named) return false;
  if (named_go()) return true;
  for (uint32_t t = 0; t < threads; ++t)
    if (fibers[t]->state == RUN) return true;
  return false;
}
void named_stuck(uint32_t threads) {
  for (uint32_t t = 0; named && t < threads; ++t)
    if (at_named(*fibers[t])) B.cur = fibers[t].get(), stop("a named barrier waits for threads that never come");
}
}  // namespace
void named_barrier(uint32_t id) { arrive_named(id, kNoCount); }
void named_barrier_count(uint32_t id, uint32_t threads) { arrive_named(id, threads == kNoCount ? 1u : threads); }

/* ---- the barrier of a cooperative grid ---- */

namespace {
/* Of one launch. One of its blocks runs at a time, so this needs no lock. */
struct Grid {
  std::vector<uint8_t> here, ended;  // by block: it has arrived for this generation, it has no thread left
  uint32_t arrived = 0;
  uint64_t generation = 1;
  explicit Grid(uint32_t blocks) : here(blocks), ended(blocks) {}
};
CUDA_EMU_OWN thread_local Grid* grid_of_launch = nullptr;  // null in an ordinary launch. The workers of a launch have the same one
struct GridArrival {
  bool open = false;  // the block has arrived and not waited
  bool seen = false;  // thread 0 has seen the end of the generation
  uint64_t generation = 0;
};
CUDA_EMU_OWN thread_local GridArrival grid_arrival;
uint32_t block_rank() { return B.idx.x + B.grid.x * (B.idx.y + B.grid.y * B.idx.z); }
constexpr char kNoFirst[] = "a grid barrier without thread 0 of the block, which arrives and waits for it";
Grid& grid_here() {
  if (!B.cur || B.cur->state != RUN) stop("a grid barrier outside a running lane");
  if (!grid_of_launch) stop("a grid barrier in a launch that is not cooperative");
  return *grid_of_launch;
}
void grid_block_ended() {
  if (grid_of_launch) grid_of_launch->ended[block_rank()] = 1;
}
}  // namespace
bool cooperative() { return grid_of_launch; }
uint64_t grid_arrive() {
  Grid& grid = grid_here();
  if (grid_arrival.open) stop("a second arrival at the grid barrier before the wait for the first");
  named_barrier(0);  // of the threads that have not ended
  if (!grid_arrival.open) {  // the first lane behind the barrier arrives for the block
    if (fibers[0]->state == DONE) stop(kNoFirst);
    grid_arrival = {true, false, grid.generation};
    if (races_grid_arrive) races_grid_arrive(grid.generation);
    grid.here[block_rank()] = 1;
    if (++grid.arrived == grid.here.size()) {
      grid.arrived = 0;
      std::fill(grid.here.begin(), grid.here.end(), 0);
      advance_generation(grid.generation);
    }
  }
  return grid_arrival.generation;
}
void grid_wait(uint64_t arrival) {
  Grid& grid = grid_here();
  if (!grid_arrival.open) stop("a wait at the grid barrier without an arrival before it");
  if (arrival != grid_arrival.generation) stop("a wait at the grid barrier for another arrival than the last one");
  if (B.cur == fibers[0].get()) {
    while (grid.generation == arrival) {
      for (size_t b = 0; b < grid.ended.size(); ++b)
        if (grid.ended[b] && !grid.here[b]) stop("the grid barrier waits for a block that has ended");
      look_again();
    }
    if (races_grid_wait) races_grid_wait(arrival);
    grid_arrival.seen = true;
  }
  named_barrier(0);
  if (!grid_arrival.seen) stop(kNoFirst);
  grid_arrival.open = false;  // each lane, before it can come to the next arrival
}
void grid_sync() { grid_wait(grid_arrive()); }

/* One scheduling step. Execute each runnable lane once, then release
 * complete rendezvous. A true return means some lanes can make further
 * progress; false means the warp's lanes are all BLOCK/DONE. */
/* The instructions whose first operand is the mask of the lanes that take part. */
static bool of_a_mask(WarpFn fn) {
  constexpr WarpFn all[] = {reduce_warp<Reduce::add_u32>, reduce_warp<Reduce::add_s32>, reduce_warp<Reduce::min_u32>, reduce_warp<Reduce::min_s32>, reduce_warp<Reduce::max_u32>,
                            reduce_warp<Reduce::max_s32>, reduce_warp<Reduce::and_b32>, reduce_warp<Reduce::or_b32>, reduce_warp<Reduce::xor_b32>,
                            match_warp<false, 1>, match_warp<false, 2>, match_warp<true, 1>, match_warp<true, 2>,
                            vote_part_warp<Vote::any>, vote_part_warp<Vote::all>, vote_part_warp<Vote::uni>, vote_part_warp<Vote::ballot>,
                            shuffle_part_warp<Way::index>, shuffle_part_warp<Way::up>, shuffle_part_warp<Way::down>, shuffle_part_warp<Way::exclusive>};
  return std::find(std::begin(all), std::end(all), fn) != std::end(all);
}

/* The votes and shuffles of a whole warp, which have no mask among their operands. */
static bool of_the_warp(WarpFn fn) {
  return fn == ballot_warp || fn == vote_warp<false> || fn == vote_warp<true> || fn == shuffle_warp<0> || fn == shuffle_warp<1> || fn == shuffle_index_warp || fn == shuffle_down_warp;
}

/* Runs each vote, shuffle, reduction and match whose lanes are all there or have ended. Other lanes can be anywhere, and like any exchange it orders no memory. */
static bool reduce_groups(Fiber* const f[32]) {
  uint32_t ended = 0, open = 0;  // open: the lanes that wait at one of them
  for (uint32_t i = 0; i < 32; ++i) ended |= uint32_t(f[i]->state == DONE) << i;
  for (uint32_t i = 0; i < 32; ++i) open |= uint32_t(f[i]->state == WARP && (of_a_mask(f[i]->fn) || (ended && of_the_warp(f[i]->fn)))) << i;
  const auto mask_of = [&](uint32_t i) { return of_a_mask(f[i]->fn) ? f[i]->lane.in[0] : UINT32_MAX; };
  bool released = false;
  for (uint32_t i = 0; i < 32; ++i) {
    if (!(open & (1u << i))) continue;
    const uint32_t named = mask_of(i), mask = named & ~ended;
    Lane* lanes[32] = {};
    bool there = (mask & ~open) == 0;
    for (uint32_t j = 0; j < 32 && there; ++j) {
      if (!(mask & (1u << j))) continue;
      there = f[j]->fn == f[i]->fn && mask_of(j) == named;
      lanes[j] = &f[j]->lane;
    }
    if (!there) continue;
    B.cur = f[i];  // a shuffle can stop
    f[i]->fn(lanes);
    B.cur = nullptr;
    for (uint32_t j = 0; j < 32; ++j)
      if (lanes[j]) f[j]->state = RUN;
    open &= ~mask;
    released = true;
  }
  return released;
}

void active_warp(Lane* const l[32]) {
  uint32_t mask = 0;
  for (uint32_t i = 0; i < 32; i++) mask |= uint32_t(l[i] != nullptr) << i;
  for (uint32_t i = 0; i < 32; i++)
    if (l[i]) l[i]->out[0] = mask;
}
uint32_t active_mask(const void* site) {
  if (!B.cur || B.cur->state != RUN) stop("__activemask outside a running lane");
  B.cur->barrier = site;
  return warp_op(active_warp, nullptr, 0).out[0];
}
/* The lanes at each __activemask(). Only when nothing else goes on, so that a lane that can still come there does. */
static bool active_groups(Fiber* const f[32]) {
  bool released = false;
  for (uint32_t i = 0; i < 32; ++i) {
    if (f[i]->state != WARP || f[i]->fn != active_warp) continue;
    Lane* lanes[32] = {};
    for (uint32_t j = i; j < 32; ++j)
      if (f[j]->state == WARP && f[j]->fn == active_warp && f[j]->barrier == f[i]->barrier) lanes[j] = &f[j]->lane;
    active_warp(lanes);
    for (uint32_t j = i; j < 32; ++j)
      if (lanes[j]) f[j]->state = RUN;
    released = true;
  }
  return released;
}

/* ENDS: all lanes are at a block barrier or have left. LOOKS: some wait and look again, and nothing else can go on. MEETS: all are at a barrier of the cluster or one with a number, which waits for other warps. */
enum Step { ENDS, GOES, LOOKS, MEETS };
static Step step_warp(uint32_t w) {
  lanes_here = std::min(32u, block_threads() - 32u * w);
  Fiber* f[32];
  for (uint32_t i = 0; i < 32; i++) f[i] = fibers[w * 32 + i].get();
  const uint32_t first = draw(32), step = 2u * draw(16) + 1u;
  for (uint32_t i = 0; i < 32; i++) {
    Fiber* g = f[(first + i * step) & 31u];
    if (g->state == RUN || g->state == LOOK) resume(g);
  }

  /* Finish every complete masked group. Distinct groups can be disjoint;
   * an overlapping group waiting on one of these lanes must wait until
   * that lane resumes and reaches it. No group fences unrelated lanes. */
  bool released = false;
  for (auto& group : warp_barriers[w]) {
    if (group.arrived != group.mask) continue;
    for (uint32_t i = 0; i < 32; ++i) {
      if (!(group.mask & (1u << i))) continue;
      B.cur = f[i];
      if (f[i]->state != WARP || f[i]->fn != sync_warp_site ||
          f[i]->barrier != group.site || f[i]->lane.in[0] != group.mask ||
          generation(*f[i]) != group.generation)
        stop("__syncwarp rendezvous generation mismatch");
    }
    const uint32_t mask = group.mask;
    if (mask != lanes_of(w)) {
      if (scratch_used_warps[w]) stop("warp scratch does not support partial-mask __syncwarp");
      partial_warps[w] = 1;
      if (races_warp && !races_warp_mask) stop("race check does not support partial-mask __syncwarp");
    } else if (!scratch.empty()) {
      ++phases[w];
    }
    if (races_warp_mask)
      races_warp_mask(w, mask);
    else if (races_warp)
      races_warp(w);
    for (uint32_t i = 0; i < 32; ++i)
      if (mask & (1u << i)) {
        f[i]->state = RUN;
        warp_sync_sites[size_t(w) * 32u + i] = group.site;
        warp_sync_masks[size_t(w) * 32u + i] = mask;
      }
    group.arrived = 0;
    advance_generation(group.generation);
    released = true;
  }
  B.cur = nullptr;
  released |= reduce_groups(f);
  const Met met = released ? Met::no : cluster_step(w, f);
  if (met == Met::waits) return MEETS;
  if (named && !released && met == Met::no) {
    const Here here = look_at(w);
    if (here.waits && here.by_number) return named_go() ? GOES : MEETS;
  }
  if (met == Met::on || released || active_groups(f)) {
    looks = 0;
    return GOES;
  }

  /* No complete masked group: either all lanes finished/wait at a block
   * barrier, or a full-warp operand exchange can proceed, or there is
   * no remaining executable lane that can satisfy a pending rendezvous. */
  uint32_t at = 0;
  for (uint32_t i = 0; i < 32; i++) at += f[i]->state == WARP;
  uint32_t looking = 0;
  for (uint32_t i = 0; i < 32; i++) looking += f[i]->state == LOOK;
  if (looking) return LOOKS;  // a lane that looks can still come to where the others are
  if (at == 0) {
    looks = 0;
    return ENDS;
  }
  for (uint32_t i = 0; i < 32; ++i) {
    if (f[i]->state != WARP) continue;
    B.cur = f[i];
    if (f[i]->fn == sync_warp) stop("unlabelled __syncwarp; rebuild with the current emulator headers");
    if (of_a_mask(f[i]->fn)) {
      const uint32_t mask = f[i]->lane.in[0];
      for (uint32_t j = 0; j < 32; ++j) {
        if (!(mask & (1u << j))) continue;
        if (f[j]->state == DONE) continue;
        if (f[j]->state != WARP) stop("a lane in the mask of a vote, shuffle, reduction or match does not take part in it");
        if (f[j]->fn != f[i]->fn) stop("the lanes in the mask of a vote, shuffle, reduction or match are at different instructions");
        if (f[j]->lane.in[0] != mask) stop("the lanes of a vote, shuffle, reduction or match disagree on the mask");
      }
      stop("a vote, shuffle, reduction or match made no progress");
    }
    if (f[i]->fn != sync_warp_site) continue;
    const uint32_t mask = f[i]->lane.in[0];
    for (uint32_t j = 0; j < 32; ++j) {
      if (!(mask & (1u << j))) continue;
      if (f[j]->state != WARP) stop("__syncwarp named lane did not reach the barrier");
      if (f[j]->fn != sync_warp_site) stop("__syncwarp named lanes wait at different instructions");
      if (f[j]->barrier != f[i]->barrier) stop("__syncwarp named lanes wait at different sites");
      if (f[j]->lane.in[0] != mask) stop("__syncwarp named lanes disagree on the mask");
      if (generation(*f[j]) != generation(*f[i])) stop("__syncwarp named lanes disagree on the generation");
    }
    stop("__syncwarp rendezvous made no progress");
  }
  for (uint32_t i = 0; i < 32; i++) {
    B.cur = f[i];
    if (f[i]->state != WARP) stop("a warp instruction this lane does not take part in");
    if (f[i]->fn != f[0]->fn) stop("the lanes of a warp are at different instructions");
  }
  Lane* lanes[32];
  for (uint32_t i = 0; i < 32; i++) lanes[i] = &f[i]->lane;
  if (races_rows && f[0]->fn == ldmatrix_warp) races_rows(f, 32);
  if (races_rows && f[0]->fn == ldmatrix_x2_warp) races_rows(f, 16);
  f[0]->fn(lanes);
  // Operand exchange (including MMA) is not a shared-memory fence.
  for (uint32_t i = 0; i < 32; i++) f[i]->state = RUN;
  B.cur = nullptr;
  looks = 0;
  return GOES;
}

/* Null, unless the program has the flags of tools/shared_memory.py: then it is the function in launch_memory.cpp. */
extern "C" [[gnu::weak]] void* cuda_emu_names_launch_memory(size_t* bytes);
static const auto launch_memory = cuda_emu_names_launch_memory;

void shared_region(void* base, size_t capacity) {
  if (launch_memory) stop("emu::shared_region() in a program whose kernels have their shared memory by tools/shared_memory.py");
  B.sm = (uint8_t*)base;
  B.sm_cap = capacity;
}

/* ---- what happens when a warp meets: each function is one instruction ---- */

/* The lane that another one reads. */
static const Lane* read(Lane* const l[32], uint32_t from) {
  static const Lane none = {};
  if (from >= lanes_here) return &none;  // a GB10 gives 0 for a lane that the last warp of a block does not have (tests/block_shapes)
  if (!l[from]) stop("a shuffle reads a lane that does not take part in it");
  return l[from];
}

template <int KIND> /* 0 xor, 1 up */
void shuffle_warp(Lane* const l[32]) {
  for (uint32_t i = 0; i < 32; i++) {
    if (!l[i]) continue;
    const uint32_t o = l[i]->in[1] & 31u;
    l[i]->out[0] = read(l, KIND == 0 ? i ^ o : (i >= o ? i - o : i))->in[0];
  }
}
template void shuffle_warp<0>(Lane* const l[32]);
template void shuffle_warp<1>(Lane* const l[32]);

void shuffle_index_warp(Lane* const l[32]) {
  for (uint32_t i = 0; i < 32; i++)
    if (l[i]) l[i]->out[0] = read(l, l[i]->in[1] & 31u)->in[0];
}

void shuffle_down_warp(Lane* const l[32]) {
  for (uint32_t i = 0; i < 32; i++) {
    if (!l[i]) continue;
    const uint32_t o = l[i]->in[1] % 32u;
    l[i]->out[0] = read(l, i + o <= 31u ? i + o : i)->in[0];
  }
}

template <Way WAY>
void shuffle_part_warp(Lane* const l[32]) {
  for (uint32_t i = 0; i < 32; i++) {
    if (!l[i]) continue;
    const uint32_t o = l[i]->in[1] & 31u, below = l[i]->in[2] - 1u, at = i & below, last = i | below;
    uint32_t from = i;  // also where the lane to read is not in the part of this one
    if (WAY == Way::index) from = (i & ~below) | (o & below);
    if (WAY == Way::up && at >= o) from = i - o;
    if (WAY == Way::down && i + o <= last) from = i + o;
    if (WAY == Way::exclusive && (i ^ o) <= last) from = i ^ o;  // downwards it does leave its part
    l[i]->out[0] = read(l, from)->in[3];
  }
}
template void shuffle_part_warp<Way::index>(Lane* const l[32]);
template void shuffle_part_warp<Way::up>(Lane* const l[32]);
template void shuffle_part_warp<Way::down>(Lane* const l[32]);
template void shuffle_part_warp<Way::exclusive>(Lane* const l[32]);

void ballot_warp(Lane* const l[32]) {
  uint32_t m = 0;
  for (uint32_t i = 0; i < 32; i++) m |= (l[i] && l[i]->in[0] ? 1u : 0u) << i;
  for (uint32_t i = 0; i < 32; i++)
    if (l[i]) l[i]->out[0] = m;
}

template <bool ALL>
void vote_warp(Lane* const l[32]) {
  uint32_t lanes = 0, yes = 0;
  for (uint32_t i = 0; i < 32; i++)
    if (l[i]) lanes++, yes += l[i]->in[0];
  const uint32_t answer = ALL ? yes == lanes : yes != 0u;
  for (uint32_t i = 0; i < 32; i++)
    if (l[i]) l[i]->out[0] = answer;
}
template void vote_warp<false>(Lane* const l[32]);
template void vote_warp<true>(Lane* const l[32]);

template <Vote OP>
void vote_part_warp(Lane* const l[32]) {
  uint32_t lanes = 0, yes = 0;
  for (uint32_t i = 0; i < 32; i++)
    if (l[i]) lanes |= 1u << i, yes |= l[i]->in[1] << i;
  const uint32_t answer = OP == Vote::ballot ? yes : OP == Vote::any ? yes != 0u : OP == Vote::all ? yes == lanes : yes == lanes || !yes;
  for (uint32_t i = 0; i < 32; i++)
    if (l[i]) l[i]->out[0] = answer;
}
template void vote_part_warp<Vote::any>(Lane* const l[32]);
template void vote_part_warp<Vote::all>(Lane* const l[32]);
template void vote_part_warp<Vote::uni>(Lane* const l[32]);
template void vote_part_warp<Vote::ballot>(Lane* const l[32]);

template <Reduce OP>
void reduce_warp(Lane* const l[32]) {
  constexpr bool is_signed = OP == Reduce::min_s32 || OP == Reduce::max_s32;
  bool any = false;
  uint32_t r = 0;
  for (uint32_t i = 0; i < 32; i++) {
    if (!l[i]) continue;
    const uint32_t v = l[i]->in[1];
    const bool less = is_signed ? int32_t(v) < int32_t(r) : v < r;
    if (!any) r = v;
    else if (OP == Reduce::add_u32 || OP == Reduce::add_s32) r += v;  // modulo 2^32, also for int
    else if (OP == Reduce::min_u32 || OP == Reduce::min_s32) r = less ? v : r;
    else if (OP == Reduce::max_u32 || OP == Reduce::max_s32) r = less ? r : v;
    else if (OP == Reduce::and_b32) r &= v;
    else if (OP == Reduce::or_b32) r |= v;
    else r ^= v;
    any = true;
  }
  for (uint32_t i = 0; i < 32; i++)
    if (l[i]) l[i]->out[0] = r;
}
template <bool ALL, uint32_t WORDS>
void match_warp(Lane* const l[32]) {
  uint32_t mask = 0, least = UINT32_MAX;
  for (uint32_t i = 0; i < 32; i++) {
    if (!l[i]) continue;
    mask |= 1u << i;
    uint32_t same = 0;
    for (uint32_t j = 0; j < 32; j++)
      if (l[j] && !memcmp(l[i]->in + 1, l[j]->in + 1, 4 * WORDS)) same |= 1u << j;
    l[i]->out[0] = same;
    least &= same;
  }
  if (!ALL) return;
  for (uint32_t i = 0; i < 32; i++)
    if (l[i]) l[i]->out[0] = (least & mask) == mask ? mask : 0u;
}
template void match_warp<false, 1>(Lane* const l[32]);
template void match_warp<false, 2>(Lane* const l[32]);
template void match_warp<true, 1>(Lane* const l[32]);
template void match_warp<true, 2>(Lane* const l[32]);
template void reduce_warp<Reduce::add_u32>(Lane* const l[32]);
template void reduce_warp<Reduce::add_s32>(Lane* const l[32]);
template void reduce_warp<Reduce::min_u32>(Lane* const l[32]);
template void reduce_warp<Reduce::min_s32>(Lane* const l[32]);
template void reduce_warp<Reduce::max_u32>(Lane* const l[32]);
template void reduce_warp<Reduce::max_s32>(Lane* const l[32]);
template void reduce_warp<Reduce::and_b32>(Lane* const l[32]);
template void reduce_warp<Reduce::or_b32>(Lane* const l[32]);
template void reduce_warp<Reduce::xor_b32>(Lane* const l[32]);

void ldmatrix_warp(Lane* const l[32]) {
  const uint8_t* row[32];
  for (uint32_t i = 0; i < 32; i++) {
    uint64_t p;
    memcpy(&p, l[i]->in, 8);
    row[i] = (const uint8_t*)(uintptr_t)p;
  }
  for (uint32_t i = 0; i < 32; i++)
    for (uint32_t r = 0; r < 4; r++) memcpy(&l[i]->out[r], row[8 * r + i / 4] + 4 * (i % 4), 4);
}
void ldmatrix_x2_warp(Lane* const l[32]) {
  const uint8_t* row[16];
  for (uint32_t i = 0; i < 16; i++) {
    uint64_t p;
    memcpy(&p, l[i]->in, 8);
    row[i] = (const uint8_t*)(uintptr_t)p;
  }
  for (uint32_t i = 0; i < 32; i++)
    for (uint32_t r = 0; r < 2; r++) memcpy(&l[i]->out[r], row[i / 4 + 8 * r] + 4 * (i % 4), 4);
}

template void mma_k16_warp<5, 10>(Lane* const l[32]);
template void mma_k16_warp<8, 7>(Lane* const l[32]);
template void int_detail::warp<8, true>(Lane* const l[32]);
template void int_detail::warp<8, false>(Lane* const l[32]);
template void int_detail::warp<4, false>(Lane* const l[32]);
template void mma_exact::detail::warp<mma_exact::detail::Op::half_acc>(Lane* const l[32]);
template void mma_exact::detail::warp<mma_exact::detail::Op::bf_zero>(Lane* const l[32]);
template void mma_exact::detail::warp<mma_exact::detail::Op::bf_acc>(Lane* const l[32]);

/* The products with block scales. The selectors only say where the scales are, so each selector has a few instructions here and the sum is there once. */
namespace mma_gb10 {
[[gnu::noinline, gnu::noclone]] static void e4m3_sum(Lane* const l[32], uint32_t BYTE_A, uint32_t THREAD_A, uint32_t BYTE_B, uint32_t THREAD_B) {
  tensor::Factor a[16][32], b[8][32];
  uint32_t of_row[16], of_column[8];
  bool finite = true;
  for (uint32_t i = 0; i < 32; i++) {
    const uint32_t *in = l[i]->in, g = i / 4, t = i % 4;
    for (uint32_t j = 0; j < 4; j++) {
      const auto take = [&](uint32_t word) {
        const tensor::Factor f = tensor::factor_e4m3(word >> (8 * j) & 255u);
        finite &= f.kind == tensor::Factor::finite;
        return f;
      };
      for (uint32_t r = 0; r < 4; r++) a[g + 8 * (r % 2)][16 * (r / 2) + 4 * t + j] = take(in[4 + r]);
      for (uint32_t r = 0; r < 2; r++) b[g][16 * r + 4 * t + j] = take(in[8 + r]);
    }
    if (t / 2 == THREAD_A) of_row[g + 8 * (t % 2)] = in[10] >> (8 * BYTE_A) & 255u;
    if (t == THREAD_B) of_column[g] = in[11] >> (8 * BYTE_B) & 255u;
  }
  for (uint32_t i = 0; i < 32; i++)
    for (uint32_t r = 0; r < 4; r++) {
      const uint32_t row = i / 4 + 8 * (r / 2), column = 2 * (i % 4) + r % 2;
      const float c = bits<float>(l[i]->in[r]);
      const int32_t scale = (int32_t)(of_row[row] + of_column[column]) - 254;
      const bool numbers = finite && (l[i]->in[r] & 0x7F800000u) != 0x7F800000u;
      const float d = of_row[row] == 255u || of_column[column] == 255u ? bits<float>(kNan)
                      : numbers                                         ? tensor::add<3, 32>(c, a[row], b[column], scale)
                                                                        : tensor::add_any<3, 32>(c, a[row], b[column], scale);
      l[i]->out[r] = bits<uint32_t>(d);
    }
}
template <uint32_t BYTE_A, uint32_t THREAD_A, uint32_t BYTE_B, uint32_t THREAD_B>
void e4m3_warp(Lane* const l[32]) {
  e4m3_sum(l, BYTE_A, THREAD_A, BYTE_B, THREAD_B);
}
#define E4M3_THREAD_B(...) \
  template void e4m3_warp<__VA_ARGS__, 0>(Lane* const l[32]); \
  template void e4m3_warp<__VA_ARGS__, 1>(Lane* const l[32]); \
  template void e4m3_warp<__VA_ARGS__, 2>(Lane* const l[32]); \
  template void e4m3_warp<__VA_ARGS__, 3>(Lane* const l[32]);
#define E4M3_BYTE_B(...) E4M3_THREAD_B(__VA_ARGS__, 0) E4M3_THREAD_B(__VA_ARGS__, 1) E4M3_THREAD_B(__VA_ARGS__, 2) E4M3_THREAD_B(__VA_ARGS__, 3)
E4M3_BYTE_B(0, 0) E4M3_BYTE_B(0, 1)
E4M3_BYTE_B(1, 0) E4M3_BYTE_B(1, 1)
E4M3_BYTE_B(2, 0) E4M3_BYTE_B(2, 1)
E4M3_BYTE_B(3, 0) E4M3_BYTE_B(3, 1)
#undef E4M3_THREAD_B
#undef E4M3_BYTE_B
}  // namespace mma_gb10

void weights(const void* base, size_t bytes) {
  B.weights = (const uint8_t*)base;
  B.weight_bytes = bytes;
}

/* A wait for the kernel before does not order an `.nc` load: of what a kernel wrote it can bring what was there before. */
void check_weight(const void* p, size_t bytes) {
  // A refused range need not belong to the same array. Do not form either end pointer.
  const uintptr_t base = reinterpret_cast<uintptr_t>(B.weights), q = reinterpret_cast<uintptr_t>(p);
  if (!base || B.weight_bytes > UINTPTR_MAX - base || q < base ||
      bytes > B.weight_bytes || q - base > B.weight_bytes - bytes)
    stop("an __ldg of what is no weight: a kernel may have written it, and takes a plain load");
}

namespace {
/* A launch-local traversal. Never draw from the warp/lane stream. */
struct BlockOrder {
  bool reverse = false;
  uint64_t count = 0, mask = 0, next = 0, increment = 0;

  explicit BlockOrder(dim3 grid) {
    const char* mode = getenv("CUDA_EMU_BLOCK_ORDER");
    if (!mode || !strcmp(mode, "ascending")) return;
    if (!strcmp(mode, "descending")) {
      reverse = true;
      return;
    }
    if (strncmp(mode, "seeded:", 7) || !mode[7]) stop("invalid block order");
    uint64_t seed = 0;
    for (const char* p = mode + 7; *p; ++p) {
      if (*p < '0' || *p > '9') stop("invalid block order");
      seed = seed * 10 + (*p - '0');
      if (seed > UINT32_MAX) stop("invalid block order");
    }
    const uint64_t plane = uint64_t(grid.x) * grid.y;
    if (grid.z && plane > UINT64_MAX / grid.z) stop("too many blocks for seeded order");
    count = plane * grid.z;
    if (!count) return;
    while (mask < count - 1) mask = (mask << 1) | 1;
    next = (seed * 0x9E3779B97F4A7C15ull) & mask;
    increment = 2 * seed + 1;
  }

  uint3 index(dim3 grid, uint3 pos) {
    if (reverse) return {grid.x - 1 - pos.x, grid.y - 1 - pos.y, grid.z - 1 - pos.z};
    if (!count) return pos;
    // Odd increment and multiplier 1 mod 4 give a full cycle modulo mask + 1.
    // Skip padding above the grid. No array proportional to the block count.
    uint64_t i;
    do {
      i = next;
      next = (6364136223846793005ull * next + increment) & mask;
    } while (i >= count);
    return {uint32_t(i % grid.x), uint32_t(i / grid.x % grid.y), uint32_t(i / grid.x / grid.y)};
  }
};
/* Keep the default scheduler's historical random stream. Explicit modes use an independent
 * deterministic stream for warp choices, so reproducible order does not depend on lane draws. */
struct WarpOrder {
  enum Mode { legacy, ascending, descending, seeded, interleaved } mode = legacy;
  uint64_t rng = 0;

  WarpOrder() {
    const char* text = getenv("CUDA_EMU_WARP_ORDER");
    if (!text || !strcmp(text, "legacy")) return;
    if (!strcmp(text, "ascending")) { mode = ascending; return; }
    if (!strcmp(text, "descending")) { mode = descending; return; }
    const char* p = text;
    if (!strncmp(p, "seeded:", 7)) { mode = seeded; p += 7; }
    else if (!strncmp(p, "interleaved:", 12)) { mode = interleaved; p += 12; }
    else stop("invalid warp order");
    if (!*p) stop("invalid warp order");
    uint64_t seed = 0;
    for (; *p; ++p) {
      if (*p < '0' || *p > '9') stop("invalid warp order");
      seed = seed * 10 + (*p - '0');
      if (seed > UINT32_MAX) stop("invalid warp order");
    }
    rng = 0x9E3779B97F4A7C15ull ^ seed;  // nonzero even for seed zero
  }

  uint32_t next(uint32_t n) {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return uint32_t((rng >> 32) % n);
  }

  void shuffle(std::vector<uint32_t>& order) {
    for (uint32_t i = uint32_t(order.size()); i > 1; --i)
      std::swap(order[i - 1], order[mode == legacy ? draw(i) : next(i)]);
  }

  void run(std::vector<uint32_t>& order) {
    if (mode == legacy) shuffle(order);
    else {
      for (uint32_t i = 0, n = uint32_t(order.size()); i < n; ++i)
        order[i] = mode == descending ? n - 1 - i : i;
      if (mode == seeded) shuffle(order);
    }
    if (mode != interleaved) {
      const auto until_it_waits = [](uint32_t w) {
        Step s;
        while ((s = step_warp(w)) == GOES) may_pass();
        return s;
      };
      // A warp whose lanes only look again lets the others go on, and gets another turn when they have had theirs. So does one at a barrier of the cluster while others look:
      // what they look for can be behind that barrier. When none looks, the launch sees to the cluster.
      std::vector<uint32_t> waiting;
      bool some_look = false;
      const auto stays = [&](uint32_t w) {
        const Step s = until_it_waits(w);
        some_look |= s == LOOKS;
        return s != ENDS;
      };
      for (uint32_t w : order)
        if (stays(w)) waiting.push_back(w);
      while (some_look) {
        if (revived) waiting = order, revived = false;
        if (turns) turns->pass(worker);
        if (mode == legacy || mode == seeded) shuffle(waiting);
        some_look = false;
        waiting.erase(std::remove_if(waiting.begin(), waiting.end(), [&](uint32_t w) { return !stays(w); }), waiting.end());
      }
      return;
    }
    // Shuffle one round of runnable warps, giving every warp a turn before the next round.
    // A turn is bounded by an emulated collective or block boundary, not a scalar instruction.
    std::vector<uint32_t> live = order;
    while (!live.empty()) {
      shuffle(live);
      size_t next_size = 0;
      bool goes = false, some_look = false;
      for (uint32_t w : live)
        if (const Step s = step_warp(w)) {
          live[next_size++] = w;
          goes |= s == GOES;
          some_look |= s == LOOKS;
          may_pass();
        }
      live.resize(next_size);
      if (revived) live = order, revived = false;
      if (goes) continue;
      if (!some_look) return;  // the others wait for the cluster, and the launch sees to it
      if (turns) turns->pass(worker);
    }
  }
};
}  // namespace

uint64_t launch_count() { return launches; }

static void fence_of(uint32_t scope) {
  if (!B.cur || B.cur->state != RUN) stop("a fence outside a running fiber");
  if (races_fence) races_fence(scope);
  may_pass();
}
void fence(bool other_blocks) { fence_of(other_blocks ? 2u : 0u); }
void fence_cluster() { fence_of(1u); }

void block_atomic() {
  if (races_block_atomic) races_block_atomic();
}
void ordered_fence(uint32_t scope, bool acquire, bool release) {
  if (!B.cur || B.cur->state != RUN) stop("a fence outside a running fiber");
  if (races_fence_of) races_fence_of(scope, acquire, release);
  may_pass();
}
void atomic_scope(uint32_t scope) {
  if (scope == 0u) block_atomic();
  if (scope == 1u && races_cluster_atomic) races_cluster_atomic();
}
void atomic_old(const void* word, void* old, size_t bytes) {
  const Unseen now;
  memcpy(old, word, bytes);
}
void atomic_new(void* word, const void* value, size_t element, size_t n, bool in_block) {
  for (size_t i = 0; races_atomic && i < n; ++i) {
    if (in_block) races_block_atomic();
    races_atomic((char*)word + i * element, element, value != nullptr, __builtin_return_address(0));
  }
  const Unseen now;
  if (value) memcpy(word, value, element * n);
}
void atomic_put(void* word, const void* value, size_t bytes, uint32_t scope, int order, bool store) {
  atomic_scope(scope);
  if (races_atomic_of) races_atomic_of(word, bytes, value != nullptr, order, store, __builtin_return_address(0));
  const Unseen now;
  if (value) memcpy(word, value, bytes);
}

namespace {
/* One block from its start to its end, on this host thread. */
void run_block(uint3 idx, uint32_t threads, WarpOrder& warp_order, std::vector<uint32_t>& order) {
  const uint32_t warps = warps_of(threads);
  const size_t smem = B.sm_size;
  B.idx = idx;
  cluster_block(idx, threads);
  said.clear();
  scratch.clear();
  reset_barriers(warps);
  named = false;
  grid_arrival = {};
  memset(B.sm, 0xCD, smem);
  memset(B.sm + smem, 0x5A, kGuard);
  for (uint32_t t = 0; t < threads; t++) {
    Fiber* f = fibers[t].get();
    f->tid = {t % B.dims.x, t / B.dims.x % B.dims.y, t / B.dims.x / B.dims.y};
    f->state = RUN;
    f->group = 0;
  }
  for (uint32_t t = threads; t < 32u * warps; t++) {  // the lanes that the last warp does not have
    fibers[t]->tid = {t % B.dims.x, t / B.dims.x % B.dims.y, t / B.dims.x / B.dims.y};
    fibers[t]->state = DONE;
  }
  if (races_cluster) races_cluster(several_blocks ? &several_blocks->races : nullptr, several_blocks ? several_blocks->instance : 0);
  if (races_block_start) races_block_start();
  else if (races_block) races_block();
  for (;;) {
    revived = false;
    warp_order.run(order);
    if (named_goes_on(threads) || cluster_waits(warps)) continue;
    named_stuck(threads);
    uint32_t waiting = 0, done = 0;
    for (uint32_t t = 0; t < threads; t++) (fibers[t]->state == BLOCK ? waiting : done)++;
    if (waiting == 0) break;
    if (done != 0) stop("some threads left the kernel, others wait at a barrier");
    if (block_arrived != threads) stop("block barrier rendezvous missing arrivals; rebuild with the current emulator headers");
    for (uint32_t t = 0; t < threads; t++) {
      B.cur = fibers[t].get();
      if (B.cur->barrier != fibers[0]->barrier) meet_elsewhere();
      if (B.cur->barrier != fibers[t & ~31u]->barrier) stop("lanes of a warp are at different barriers");
      if (generation(*B.cur) != block_generation) stop("block barrier rendezvous generation mismatch");
    }
    block_arrived = 0;
    advance_generation(block_generation);
    for (uint32_t t = 0; t < threads; t++) fibers[t]->state = RUN;
    if (!scratch.empty())
      for (auto& phase : phases) ++phase;
    B.cur = nullptr;
    if (races_block) races_block();
    if (turns) turns->pass(worker);
  }
  grid_block_ended();
  while (!tied.empty()) land(0);  // copies that no lane waited for
  bulk_block_ends();
  for (size_t i = 0; i < kGuard; i++)
    if (B.sm[smem + i] != 0x5A) stop("a write past the block's shared memory");
}

std::vector<uint32_t> ready_to_run(uint32_t threads) {
  std::vector<uint32_t> order(warps_of(threads));
  while (fibers.size() < 32u * order.size()) fibers.emplace_back(new Fiber);
  for (uint32_t i = 0; i < order.size(); i++) order[i] = i;
  return order;
}

/* The next position of a grid, x first. False behind the last one. */
/* Of the running launch: the next cluster that has not started, by its first block. It will not start. Blocks side by side take turns, so one of them is here at a time. */
std::function<bool(uint3&)> take_cluster;

bool advance(uint3& pos, dim3 grid) {
  if (++pos.x < grid.x) return true;
  pos.x = 0;
  if (++pos.y < grid.y) return true;
  pos.y = 0;
  return ++pos.z < grid.z;
}

/* Neighbouring workers with a whole number of clusters: one of them, or the regular ones in the place of a preferred one. */
struct Region {
  Shape shape;  // of each of its clusters
  std::vector<Cluster> clusters;
  uint32_t left = 0;  // blocks that have not ended
  bool over = false;  // and there is no other region for these workers
};

/* All launch checks have passed, and B is that of the launch. The blocks of a region are on neighbouring workers, cluster by cluster and in each by rank. They start together,
 * and the next region starts there when all of them have ended. `shape` is that of a region. Without clusters each block is one. With `regular`, the function of
 * emu::choose_clusters says for each region whether it is one cluster or is made of regular ones. */
void run_together(uint32_t workers, BlockOrder& blocks, dim3 clusters, const dim3* regular, const std::function<void()>& body) {
  const Shape of = shape;
  const uint32_t size = of.size(), threads = block_threads();
  const Block launch = B;
  const Numbers how = numbers;
  const uint64_t count = launches;
  void* const races = races_launch ? races_shared() : nullptr;  // one for the launch: a race can be between two of its blocks
  Turns shared(workers, (launch.rng ^ 0xD1B54A32D192ED03ull) | 1u, together.limit);
  shared.choose = chooser;
  const std::function<bool(uint3)> preferred = which;  // the workers have a `which` of their own
  draw(1);  // the next launch gets other turns
  uint3 pos{};
  bool more = true;
  uint64_t instances = 0;
  std::vector<Member> homes(workers);    // what each worker has: its shared memory does not change from block to block
  std::vector<void*> states(workers);    // and its part of the race check
  std::vector<Region> groups(workers / size);
  const auto settle = [&](uint32_t group) {
    uint32_t at = group * size;
    for (Cluster& c : groups[group].clusters)
      for (uint32_t r = 0; r < c.members.size(); ++r, ++at) c.members[r] = homes[at], c.races[r] = states[at];
  };
  const auto next_region = [&](uint32_t group) {
    Region& g = groups[group];
    const uint3 at = blocks.index(clusters, pos);
    more = advance(pos, clusters);
    g.shape = of;
    if (regular && !preferred(at)) g.shape.dims = *regular;
    const dim3 d = g.shape.dims, n(of.dims.x / d.x, of.dims.y / d.y, of.dims.z / d.z);
    const uint32_t each = g.shape.size();
    g.clusters.assign(size / each, Cluster{});
    for (uint32_t i = 0; i < g.clusters.size(); ++i) {
      Cluster& c = g.clusters[i];
      c.index = {at.x * n.x + i % n.x, at.y * n.y + i / n.x % n.y, at.z * n.z + i / n.x / n.y};
      c.instance = ++instances;
      if (each > 1) c.members.resize(each), c.races.resize(each);
    }
    settle(group);
    for (Cluster& c : g.clusters) cluster_begin(c, each * threads);
    g.left = size;
  };
  for (uint32_t i = 0; i < groups.size(); ++i) next_region(i);
  take_cluster = [&](uint3& first) {
    if (regular) stop("clusterlaunchcontrol in a launch with a preferred cluster dimension: not there");
    if (!more) return false;
    const uint3 at = blocks.index(clusters, pos);
    more = advance(pos, clusters);
    first = {at.x * of.dims.x, at.y * of.dims.y, at.z * of.dims.z};
    return true;
  };
  const bool sites = one_barrier;
  Grid* const grid = grid_of_launch;
  std::vector<std::pair<uintptr_t, size_t>> regions(workers);
  const auto work = [&, ready = &together.ready](uint32_t me) {
    Region& mine = groups[me / size];
    const auto enter = [&]() -> uint3 {  // the block that this worker has in its region
      shape = mine.shape;
      const dim3 d = shape.dims;
      const uint32_t each = shape.size(), rank = me % size % each;
      Cluster& c = mine.clusters[me % size / each];
      several_blocks = each > 1 ? &c : nullptr;
      return {c.index.x * d.x + rank % d.x, c.index.y * d.y + rank / d.x % d.y, c.index.z * d.z + rank / d.x / d.y};
    };
    in_grid = true;
    one_barrier = sites;
    grid_of_launch = grid;
    launches = count;
    B.grid = launch.grid;
    B.dims = launch.dims;
    B.idx = enter();
    B.rng = (launch.rng + 0x9E3779B97F4A7C15ull * (me + 1u)) | 1u;
    B.weights = launch.weights;
    B.weight_bytes = launch.weight_bytes;
    numbers = how;
    if (*ready) (*ready)();
    if (launch_memory) B.sm = static_cast<uint8_t*>(launch_memory(&B.sm_cap));
    if (!B.sm) stop("ready() of emu::blocks_together gave this host thread no shared region");
    if (launch.sm_size + kGuard > B.sm_cap) stop("the test's shared region is too small");
    B.sm_size = launch.sm_size;
    regions[me] = {reinterpret_cast<uintptr_t>(B.sm), B.sm_size + kGuard};
    for (uint32_t i = 0; i < me; ++i)
      if (regions[i].first < regions[me].first + regions[me].second && regions[me].first < regions[i].first + regions[i].second)
        stop("two blocks have the same shared region: ready() of emu::blocks_together must give each host thread its own");
    if (races) races_host(races);
    if (size > 1) {
      Member& m = homes[me];
      m.worker = me;
      m.region = {B.sm, B.sm_cap};
      m.used = B.sm_size;
      m.variables = shared_variables();
      m.meetings = &meetings;
      m.flights = &flights;
      states[me] = races_state ? races_state() : nullptr;
      if (me + 1u == workers)
        for (uint32_t i = 0; i < groups.size(); ++i) settle(i);
    }
    std::vector<uint32_t> order = ready_to_run(block_threads());
    WarpOrder warp_order;
    kernel = [&body] { body(); };
    turns = &shared;
    worker = me;
    // The workers get ready one after the other. The last one starts the turns.
    shared.give(me + 1u < workers ? me + 1u : shared.next());
    shared.wait(me);
    const auto others = [&] {
      for (uint32_t i = me - me % size, end = i + size; i < end; ++i)
        if (i != me) shared.back(i);
    };
    for (;;) {
      run_block(enter(), threads, warp_order, order);
      shared.since = 0;
      if (several_blocks) cluster_block_ended(*several_blocks);
      if (--mine.left) {
        shared.park(me);
        if (mine.over) break;
        continue;
      }
      if (!more) {
        mine.over = true;
        others();
        break;
      }
      next_region(me / size);
      others();
      shared.pass(me);
    }
    shared.leave(me);
  };
  std::vector<std::thread> hosts;
  hosts.reserve(workers);
  try {
    for (uint32_t i = 0; i < workers; ++i)
      hosts.emplace_back([&, i] {
        shared.wait(i);
        work(i);
      });
  } catch (const std::system_error&) {
    stop("no host thread for a block of emu::blocks_together");
  }
  shared.give(0);
  for (std::thread& host : hosts) host.join();
  take_cluster = nullptr;
}
}  // namespace

void blocks_together(uint32_t blocks, std::function<void()> ready, uint64_t limit) {
  if (in_grid) stop("emu::blocks_together inside a kernel");
  if (blocks > 256u) stop("more than 256 blocks side by side");
  if (blocks > 1u && !ready && !launch_memory) stop("emu::blocks_together needs a ready() that gives each host thread a shared region");
  if (blocks > 1u && !limit) stop("emu::blocks_together needs a limit of at least one turn");
  together = {blocks, std::move(ready), limit};
}

static void launch_grid(dim3 grid, dim3 dims, dim3 cluster_dims, size_t smem, std::function<void()> body, bool non_portable, dim3 preferred, bool meets = false) {
  const InGrid whole_launch;  // refuses a launch inside another one, before anything here changes
  __atomic_store_n(&active_grid_id, __atomic_fetch_add(&next_grid_id, 1ULL, __ATOMIC_RELAXED), __ATOMIC_RELAXED);
  B.cur = nullptr;
  B.idx = {0, 0, 0};
  if (!dims.x || !dims.y || !dims.z) stop("a launch of empty blocks");
  if (smem > 101376u) stop("more shared memory than a block of the device may have");
  const bool several = together.blocks > 1u;
  if (launch_memory) B.sm = static_cast<uint8_t*>(launch_memory(&B.sm_cap));
  if (!several && smem + kGuard > B.sm_cap) stop("the test's shared region is too small");  // else each block's own is looked at
  const bool given = cluster_dims.x || cluster_dims.y || cluster_dims.z;
  const dim3 per = given ? cluster_dims : dim3(1, 1, 1);
  if (!per.x || !per.y || !per.z) stop("a cluster without blocks in one dimension");
  if (grid.x % per.x || grid.y % per.y || grid.z % per.z) stop("the dimensions of a cluster do not divide those of the grid");
  const uint64_t limit = non_portable ? kLargestCluster : kPortableCluster;
  if (per.x > limit || per.y > limit || per.z > limit || uint64_t(per.x) * per.y * per.z > limit)
    stop(non_portable ? "a larger cluster than a GB10 runs" : "a larger cluster than the 8 blocks of a portable one");
  dim3 most = per;  // the largest clusters of the launch
  if (preferred.x || preferred.y || preferred.z) {
    if (!given) stop("a preferred cluster without a cluster dimension");
    if (!preferred.x || !preferred.y || !preferred.z) stop("a preferred cluster without blocks in one dimension");
    if (preferred.x % per.x || preferred.y % per.y || preferred.z != per.z) stop("the dimensions of a preferred cluster are not multiples of those of the cluster in x and y, and the same in z");
    if (grid.x % preferred.x || grid.y % preferred.y) stop("the dimensions of a preferred cluster do not divide those of the grid");
    if (preferred.x > kPreferredCluster || preferred.y > kPreferredCluster || preferred.x * preferred.y * preferred.z > kPreferredCluster)
      stop("a preferred cluster of more than 32 blocks: with driver 580 a GB10 can lose the results of blocks or end the launch");
    if (preferred.x * preferred.y * preferred.z <= kLargestCluster) most = preferred;  // else a GB10 has regular clusters alone
  }
  const dim3 clusters(grid.x / most.x, grid.y / most.y, grid.z / most.z);
  const uint32_t size = most.x * most.y * most.z;
  if (size > 1u && together.blocks < size) stop("a cluster needs emu::blocks_together with at least as many blocks as it has");
  BlockOrder blocks(clusters);
  WarpOrder warp_order;
  // Last of the checks here, so what they stop already keeps its words. launch_ex.h has these three too, before the others.
  if (!grid.x || !grid.y || !grid.z) stop("a launch of an empty grid");
  if (grid.x > 0x7FFFFFFFu || grid.y > 65535u || grid.z > 65535u) stop("a larger grid than a device takes");
  if (too_large(dims)) stop("a larger block than a device takes");
  const uint32_t threads = dims.x * dims.y * dims.z;
  const uint64_t all = uint64_t(grid.x) * grid.y * grid.z;
  if (meets && (all > 256u || all > together.blocks)) stop("a cooperative launch needs emu::blocks_together with at least as many blocks as its grid has");
  std::unique_ptr<Grid> barrier(meets ? new Grid(uint32_t(all)) : nullptr);
  struct OfLaunch {
    explicit OfLaunch(Grid* g) { grid_of_launch = g; }
    ~OfLaunch() { grid_of_launch = nullptr; }
  } const of_launch(barrier.get());
  B.grid = grid;
  B.dims = dims;
  B.sm_size = smem;
  shape = {given, most};
  kernel = std::move(body);
  std::vector<uint32_t> order = ready_to_run(several ? 0 : threads);
  if (races_launch) races_launch();
  ++launches;  // All launch checks passed. A stop inside the grid still counts.
  if (several) {
    const uint64_t plane = uint64_t(clusters.x) * clusters.y, room = together.blocks / size;
    run_together(size * uint32_t(std::min<uint64_t>(plane < room ? plane * clusters.z : plane, room)), blocks, clusters, which && size != per.x * per.y * per.z ? &per : nullptr, kernel);
    B.idx = {grid.x, grid.y, grid.z};
    return;
  }
  uint3 pos{};
  bool more = true;
  const auto next = [&] {
    const uint3 at = blocks.index(grid, pos);
    more = advance(pos, grid);
    return at;
  };
  take_cluster = [&](uint3& first) {
    if (more) return first = next(), true;
    return false;
  };
  while (more) run_block(next(), threads, warp_order, order);
  take_cluster = nullptr;
  B.idx = {grid.x, grid.y, grid.z};
}
bulk::Place bulk::here() {
  const ClusterPlace& p = cluster_place();
  return {p.given, p.dims, p.grid, p.index, p.block, p.rank, p.size};
}
void bulk::cluster_arrive(bool relaxed) { emu::cluster_arrive(relaxed); }
void bulk::cluster_wait() { emu::cluster_wait(); }
void bulk::cluster_fence() { fence_cluster(); }
bool bulk::cancel_cluster(uint3& first) {
  running_lane();
  return take_cluster && take_cluster(first);
}
void run_grid(dim3 grid, dim3 dims, size_t smem, std::function<void()> body) { launch_grid(grid, dims, {0, 0, 0}, smem, std::move(body), false, {0, 0, 0}); }
void run_cooperative_grid(dim3 grid, dim3 dims, size_t smem, std::function<void()> body) { launch_grid(grid, dims, {0, 0, 0}, smem, std::move(body), false, {0, 0, 0}, true); }
void run_grid(dim3 grid, dim3 dims, dim3 cluster_dims, size_t smem, std::function<void()> body, bool non_portable, dim3 preferred) {
  launch_grid(grid, dims, cluster_dims, smem, std::move(body), non_portable, preferred);
}

}  // namespace emu

namespace p1 {
static void unpack_mxf4(emu::Lane* const l[32], uint32_t BYTE_A, uint32_t THREAD_A, uint32_t BYTE_B, uint32_t THREAD_B,
                        int8_t a[16][64], int8_t b[8][64], uint32_t ea[16][2], uint32_t eb[8][2]) {
  for (uint32_t t = 0; t < 32; t++) {
    const uint32_t t0 = t % 4, t1 = t / 4, *in = l[t]->in;
    for (uint32_t v = 0; v < 32; v++) {
      const uint32_t i = t0 * 128 + t1 + (v % 8) * 16 + (v / 8 % 2) * 8 + (v / 16) * 512;
      a[i % 16][i / 16] = (int8_t)e2m1_halves(in[4 + v / 8] >> (4 * (v % 8)) & 15u);
    }
    for (uint32_t v = 0; v < 16; v++) {
      const uint32_t i = t0 * 64 + t1 + (v % 8) * 8 + (v / 8) * 256;
      b[i % 8][i / 8] = (int8_t)e2m1_halves(in[8 + v / 8] >> (4 * (v % 8)) & 15u);
    }
    for (uint32_t h = 0; h < 2; h++) {
      if (t0 / 2 == THREAD_A) ea[(t % 2) * 8 + t1][h] = in[10] >> (8 * (BYTE_A + h)) & 255u;
      if (t0 == THREAD_B) eb[t1][h] = in[11] >> (8 * (BYTE_B + h)) & 255u;
    }
  }
}
[[gnu::noinline, gnu::noclone]] static void mxf4_sum(emu::Lane* const l[32], uint32_t BYTE_A, uint32_t THREAD_A, uint32_t BYTE_B, uint32_t THREAD_B) {
  const int rounding = (int)l[0]->in[12]; /* p1::emu_rounding of the callers */
  for (uint32_t t = 1; t < 32; t++)
    if (l[t]->in[12] != l[0]->in[12]) emu::stop("the lanes of an MXFP4 mma disagree on the rounding");
  if (rounding != 0 && rounding != 1) emu::stop("MXFP4 requires p1::emu_rounding 0 or 1");
  int8_t a[16][64], b[8][64];
  uint32_t ea[16][2], eb[8][2];
  unpack_mxf4(l, BYTE_A, THREAD_A, BYTE_B, THREAD_B, a, b, ea, eb);
  float d[16][8];
  for (uint32_t t = 0; t < 32; t++)
    for (uint32_t r = 0; r < 4; r++) memcpy(&d[t / 4 + 8 * (r / 2)][2 * (t % 4) + r % 2], &l[t]->in[r], 4);
  for (uint32_t m = 0; m < 16; m++) {
    for (uint32_t n = 0; n < 8; n++) {
      double sum = 0;
      bool nan = false;
      for (uint32_t h = 0; h < 2; h++) {
        nan |= ea[m][h] == 255u || eb[n][h] == 255u;
        const double unit = ldexp(0.25, (int)(ea[m][h] + eb[n][h]) - 254); /* two halves, two scales 2^(e − 127) */
        int32_t s = 0;
        for (uint32_t k = 0; k < 32; k++) s += (int32_t)a[m][32 * h + k] * b[n][32 * h + k];
        sum += s * unit;
        if (rounding == 1)
          for (uint32_t k = 0; k < 32; k++) d[m][n] += (float)((int32_t)a[m][32 * h + k] * b[n][32 * h + k] * unit);
      }
      if (rounding == 0) d[m][n] = (float)((double)d[m][n] + sum);
      if (nan) d[m][n] = emu::bits<float>(emu::kNan);
    }
  }
  for (uint32_t t = 0; t < 32; t++)
    for (uint32_t r = 0; r < 4; r++) memcpy(&l[t]->out[r], &d[t / 4 + 8 * (r / 2)][2 * (t % 4) + r % 2], 4);
}
template <uint32_t BYTE_A, uint32_t THREAD_A, uint32_t BYTE_B, uint32_t THREAD_B>
void mxf4_exchange(emu::Lane* const l[32]) {
  mxf4_sum(l, BYTE_A, THREAD_A, BYTE_B, THREAD_B);
}
}  // namespace p1

namespace emu {

// Truncate magnitude before restoring sign. A group has at most 16 * 12 * 12
// quarter units and shifts left by at most 33. C has 24 bits and shifts by at
// most 12. All five aligned terms and their sum fit in a signed 64-bit word.
static int64_t mxf4_align(int32_t value, int shift) {
  const uint64_t mag = value < 0 ? -value : value;
  const int64_t kept = shift >= 0 ? mag << shift : shift <= -64 ? 0 : mag >> -shift;
  return value < 0 ? -kept : kept;
}

static uint32_t mxf4_grouped_word(uint32_t c, const int8_t a[64], const int8_t b[64],
                                  const uint32_t sa[2], const uint32_t sb[2]) {
  const auto acc = tensor::factor<8, 23>(c);
  if (sa[0] == 255 || sa[1] == 255 || sb[0] == 255 || sb[1] == 255 || acc.kind == tensor::Factor::nan)
    return kNan;
  if (acc.kind == tensor::Factor::infinite) return c;

  // A scale contributes only if its half contains a nonzero product.
  // Nonzero products still count when they cancel within a group.
  const int e[2] = {int(sa[0] + sb[0]) - 254, int(sa[1] + sb[1]) - 254};
  int top = acc.mantissa ? acc.exponent : -254;
  int32_t groups[4] = {};
  for (int h = 0; h < 2; ++h) {
    bool active = false;
    for (int k = 32 * h; k < 32 * (h + 1); ++k) {
      const int product = a[k] * b[k];
      active |= product != 0;
      groups[k / 16] += product;
    }
    if (active) top = std::max(top, e[h]);
  }
  const int unit = std::max(top - 35, -174);
  int64_t sum = acc.mantissa ? mxf4_align(acc.mantissa, acc.exponent - 23 - unit) : 0;
  // An inactive half can have an arbitrarily large shift relative to the unit.
  for (int g = 0; g < 4; ++g)
    if (groups[g]) sum += mxf4_align(groups[g], e[g / 2] - 2 - unit);
  // tensor::cut expects a sum in units of 2^(top - kFraction).
  const uint32_t word = bits<uint32_t>(tensor::cut(sum, unit + tensor::kFraction));
  return word == 0x80000000u ? 0 : word;
}

[[gnu::noinline, gnu::noclone]] static void mxf4_grouped_sum(Lane* const l[32], uint32_t ba, uint32_t ta, uint32_t bb, uint32_t tb) {
  int8_t a[16][64], b[8][64];
  uint32_t ea[16][2], eb[8][2];
  p1::unpack_mxf4(l, ba, ta, bb, tb, a, b, ea, eb);
  for (uint32_t i = 0; i < 32; ++i)
    for (uint32_t r = 0; r < 4; ++r) {
      const uint32_t row = i / 4 + 8 * (r / 2), col = 2 * (i % 4) + r % 2;
      l[i]->out[r] = mxf4_grouped_word(l[i]->in[r], a[row], b[col], ea[row], eb[col]);
    }
}

template <uint32_t BYTE_A, uint32_t THREAD_A, uint32_t BYTE_B, uint32_t THREAD_B>
void mxf4_grouped_warp(Lane* const l[32]) {
  mxf4_grouped_sum(l, BYTE_A, THREAD_A, BYTE_B, THREAD_B);
}
}  // namespace emu

#define MXF4_SELECTOR(...) \
  template void p1::mxf4_exchange<__VA_ARGS__>(emu::Lane* const l[32]); \
  template void emu::mxf4_grouped_warp<__VA_ARGS__>(emu::Lane* const l[32]);
#define MXF4_THREAD_B(...) MXF4_SELECTOR(__VA_ARGS__, 0) MXF4_SELECTOR(__VA_ARGS__, 1) MXF4_SELECTOR(__VA_ARGS__, 2) MXF4_SELECTOR(__VA_ARGS__, 3)
#define MXF4_BYTE_B(...) MXF4_THREAD_B(__VA_ARGS__, 0) MXF4_THREAD_B(__VA_ARGS__, 2)
MXF4_BYTE_B(0, 0) MXF4_BYTE_B(0, 1)
MXF4_BYTE_B(2, 0) MXF4_BYTE_B(2, 1)
#undef MXF4_THREAD_B
#undef MXF4_BYTE_B
#undef MXF4_SELECTOR

/* The scalar instructions by the names the kernels call them by, FP32 as its bits. */
extern "C" {
uint32_t emu_div(uint32_t a, uint32_t b) { return __float_as_uint(__fdiv_rn(__uint_as_float(a), __uint_as_float(b))); }
uint32_t emu_fma(uint32_t a, uint32_t b, uint32_t c) { return __float_as_uint(__fmaf_rn(__uint_as_float(a), __uint_as_float(b), __uint_as_float(c))); }
uint32_t emu_fmaf(uint32_t a, uint32_t b, uint32_t c) { return __float_as_uint(__fmaf_rn(__uint_as_float(a), __uint_as_float(b), __uint_as_float(c))); }
uint32_t emu_mul_add(uint32_t a, uint32_t b, uint32_t c) { return __float_as_uint(__fadd_rn(__fmul_rn(__uint_as_float(a), __uint_as_float(b)), __uint_as_float(c))); }
int32_t emu_float2int(uint32_t v) { return __float2int_rn(__uint_as_float(v)); }
uint16_t emu_float2half(uint32_t v) { return emu::half_rn(__uint_as_float(v)); }
uint32_t emu_half2float(uint16_t h) { return __float_as_uint(emu::float_of_half(h)); }
}

namespace emu {
/* A lane that loads the same words again and again, and finds the same there, waits for another one: that one gets its turn here. Nothing of what is waited for in a block can
 * take a hundred thousand turns, so then the wait is for something that never comes, such as a block that this order of the blocks has behind this one. */
void polled(uint64_t address, uint64_t value) {
  struct Seen { uint64_t address, value; };
  struct Lane { Seen seen[64]; uint32_t same; };
  // On the heap: a megabyte in thread-local memory would move the program's __shared__ variables away from the first one.
  CUDA_EMU_OWN static thread_local std::unique_ptr<Lane[]> lanes;
  if (!lanes) lanes.reset(new Lane[1024]());
  CUDA_EMU_OWN static thread_local uint32_t turns = 0;
  Lane& l = lanes[thread_number(*B.cur)];
  Seen& s = l.seen[address * 0x9E3779B97F4A7C15u >> 58];
  if (s.address != address || s.value != value) {
    s = {address, value};
    l.same = turns = 0;
  } else if (++l.same > 32) {
    l.same = 0;
    if (++turns > 1u << 17) stop("lanes load the same words again and again, and nothing changes: what they wait for never comes. CUB needs the blocks in their own order");
    look_again();
  }
}
}  // namespace emu
