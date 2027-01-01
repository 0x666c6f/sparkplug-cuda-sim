// SPDX-License-Identifier: Apache-2.0
// program.cu (GPU gate 3073) on the installed emulator, line for line. The kernels are host entries; each launch goes through
// launch() below, which does what the runtime's launch entry does before it runs a kernel (emu/launch_memory.cpp) and then
// calls lane 6's emu::rt::capture_kernel. It stands in for cudaLaunchKernel until the launch entry makes that call itself.
// --wrong: the launch skips capture_kernel and goes to cudaLaunchKernel as it is, which is what main did before: a launch
// into a capture fails and the graphs have no kernel nodes. installed.sh requires that output to differ.
#include <cuda.h>
#include <cuda_runtime.h>
#include <launch_ex.h>
#include <last_error.h>
#include <runtime_state.h>

#include <cstdio>
#include <cstring>
#include <utility>

struct Pair { int a; long long b; };

static void add(int* x, int v) { x[emu::B.cur->tid.x] += v; }
static void scale(int* x, int m) { x[emu::B.cur->tid.x] *= m; }
static void mix(int* x, Pair p, char c) { x[emu::B.cur->tid.x] += p.a + int(p.b) + c; }
static void coop(int* x) { x[emu::B.cur->tid.x] += 1000; }
static void host_only() {}
static bool wrong = false;

extern "C" void* cuda_emu_launch_memory_here(size_t* bytes);
extern "C" [[gnu::weak]] void* cuda_emu_names_launch_memory(size_t* bytes);

// What a registered invoke does before it runs a block: the host thread gets the memory of a block, as launch_basic does.
static void block_memory() {
  if (cuda_emu_names_launch_memory || emu::B.sm) return;
  size_t bytes = 0;
  void* const memory = cuda_emu_launch_memory_here(&bytes);
  emu::shared_region(memory, bytes);
}

template <class... K>
static cudaError_t launch(void (*f)(K...), dim3 grid, dim3 block, void** args, size_t shared, cudaStream_t stream,
                          bool cooperative = false) {
  static const size_t sizes[sizeof...(K) + 1] = {sizeof(K)...};
  const auto run = [](const void* a, dim3 g, dim3 b, size_t sh, void** p) {
    block_memory();
    return emu::invoke_basic<K...>(a, g, b, sh, p, std::index_sequence_for<K...>{});
  };
  const auto run_cooperative = [](const void* a, dim3 g, dim3 b, size_t sh, void** p) {
    block_memory();
    return emu::invoke_basic<K...>(a, g, b, sh, p, std::index_sequence_for<K...>{}, true);
  };
  emu::rt::register_kernel((const void*)f, sizeof...(K), sizes, run, false);
  emu::rt::register_kernel((const void*)f, sizeof...(K), sizes, run_cooperative, true);
  const bool config = grid.x && grid.y && grid.z && block.x && block.y && block.z && block.x <= 1024 && block.y <= 1024 &&
                      block.z <= 64 && block.x * block.y * block.z <= 1024 && shared <= 49152;
  if (!config) {
    if (!wrong) emu::rt::capture_refused_launch(stream);
    return emu::rt::record_error(cudaErrorInvalidValue);
  }
  bool captured = false;
  const cudaError_t e = wrong ? cudaSuccess
                              : emu::rt::capture_kernel(stream, (const void*)f, grid, block, shared, args, cooperative, &captured);
  if (captured) return emu::rt::record_error(e);
  if (cooperative) {
    const auto binding = emu::bind_cooperative_launch(f);
    return cudaLaunchCooperativeKernel((const void*)f, grid, block, args, shared, stream);
  }
  const auto binding = emu::bind_basic_launch(f);
  return cudaLaunchKernel((const void*)f, grid, block, args, shared, stream);
}

static const char* type_name(cudaGraphNodeType t) {
  switch (t) {
    case cudaGraphNodeTypeKernel: return "kernel";
    case cudaGraphNodeTypeMemcpy: return "memcpy";
    case cudaGraphNodeTypeMemset: return "memset";
    case cudaGraphNodeTypeHost: return "host";
    case cudaGraphNodeTypeEmpty: return "empty";
    case cudaGraphNodeTypeEventRecord: return "record";
    case cudaGraphNodeTypeWaitEvent: return "wait";
    default: return "other";
  }
}

// The nodes in the order cudaGraphGetNodes gives them, and each edge as a pair of those positions.
static void show_graph(const char* what, cudaGraph_t g) {
  size_t n = 0;
  const int rn = int(cudaGraphGetNodes(g, nullptr, &n));
  cudaGraphNode_t nodes[16] = {};
  if (n > 16) n = 16;
  const int rn2 = int(cudaGraphGetNodes(g, nodes, &n));
  printf("%s: nodes %d %d %zu:", what, rn, rn2, n);
  for (size_t i = 0; i < n; ++i) {
    cudaGraphNodeType t = cudaGraphNodeTypeCount;
    cudaGraphNodeGetType(nodes[i], &t);
    printf(" %s", type_name(t));
  }
  size_t e = 0;
  cudaGraphGetEdges(g, nullptr, nullptr, nullptr, &e);
  cudaGraphNode_t from[16] = {}, to[16] = {};
  if (e > 16) e = 16;
  cudaGraphGetEdges(g, from, to, nullptr, &e);
  printf("; edges %zu:", e);
  for (size_t i = 0; i < e; ++i) {
    int f = -1, t = -1;
    for (size_t j = 0; j < n; ++j) { if (nodes[j] == from[i]) f = int(j); if (nodes[j] == to[i]) t = int(j); }
    printf(" %d>%d", f, t);
  }
  printf("\n");
}

static cudaGraphNode_t nth_kernel(cudaGraph_t g, int k) {
  size_t n = 16;
  cudaGraphNode_t nodes[16] = {};
  cudaGraphGetNodes(g, nodes, &n);
  for (size_t i = 0; i < n; ++i) {
    cudaGraphNodeType t = cudaGraphNodeTypeCount;
    cudaGraphNodeGetType(nodes[i], &t);
    if (t == cudaGraphNodeTypeKernel && k-- == 0) return nodes[i];
  }
  return nullptr;
}

static void show_words(const char* what, const int* d) {
  int h[64] = {};
  const int r = int(cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost));
  long long sum = 0;
  for (int i = 0; i < 64; ++i) sum += (long long)h[i] * (i + 1);
  printf("%s: copy %d, first %d last %d sum %lld\n", what, r, h[0], h[63], sum);
}

static void fill(int* d, int base) {
  int h[64];
  for (int i = 0; i < 64; ++i) h[i] = base + i;
  cudaMemcpy(d, h, sizeof h, cudaMemcpyHostToDevice);
}

// A capture of one refused launch: its status, the capture state after it, what cudaStreamEndCapture says and the last error.
#define REFUSED(what, call)                                                                      \
  do {                                                                                           \
    const int b_ = int(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));                  \
    const int l_ = int(call);                                                                    \
    cudaStreamCaptureStatus st_ = cudaStreamCaptureStatusNone;                                   \
    const int q_ = int(cudaStreamIsCapturing(s, &st_));                                          \
    cudaGraph_t g_ = nullptr;                                                                    \
    const int e_ = int(cudaStreamEndCapture(s, &g_));                                            \
    const int last_ = int(cudaGetLastError());                                                   \
    printf("%s: begin %d launch %d capturing %d %d end %d graph %d last %d\n", what, b_, l_, q_, \
           int(st_), e_, g_ != nullptr, last_);                                                  \
    if (g_) cudaGraphDestroy(g_);                                                                \
  } while (0)

int main(int argc, char** argv) {
  wrong = argc > 1 && !std::strcmp(argv[1], "--wrong");
  int* d = nullptr;
  cudaMalloc(&d, 64 * sizeof(int));
  cudaStream_t s = nullptr, t = nullptr;
  cudaStreamCreate(&s);
  cudaStreamCreate(&t);
  static int h[64];
  for (int i = 0; i < 64; ++i) h[i] = i;
  cudaMemset(d, 0, 64 * sizeof(int));

  // 1. Copy in, two kernels, copy out. The host value changes after the launch; the node keeps the value it had.
  int v = 5, m = 3;
  void* add_args[] = {&d, &v};
  void* scale_args[] = {&d, &m};
  cudaGraph_t g = nullptr;
  const int b1 = int(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
  const int c1 = int(cudaMemcpyAsync(d, h, sizeof h, cudaMemcpyHostToDevice, s));
  const int k1 = int(launch(add, dim3(1), dim3(64), add_args, 0, s));
  v = 100;
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  unsigned long long id = 0;
  const cudaGraphNode_t* deps = nullptr;
  size_t ndeps = 0;
  const int i1 = int(cudaStreamGetCaptureInfo(s, &st, &id, nullptr, &deps, nullptr, &ndeps));
  cudaGraphNodeType dep_type = cudaGraphNodeTypeCount;
  if (ndeps == 1) cudaGraphNodeGetType(deps[0], &dep_type);
  const int k2 = int(launch(scale, dim3(1), dim3(64), scale_args, 0, s));
  const int c2 = int(cudaMemcpyAsync(h, d, sizeof h, cudaMemcpyDeviceToHost, s));
  const int e1 = int(cudaStreamEndCapture(s, &g));
  printf("capture: begin %d copy %d add %d info %d status %d deps %zu %s scale %d copy %d end %d\n", b1, c1, k1, i1,
         int(st), ndeps, type_name(dep_type), k2, c2, e1);
  show_words("nothing ran during the capture", d);
  show_graph("captured", g);

  // 2. What the kernel nodes hold.
  for (int k = 0; k < 2; ++k) {
    cudaKernelNodeParams p = {};
    const cudaGraphNode_t node = nth_kernel(g, k);
    const int r = int(cudaGraphKernelNodeGetParams(node, &p));
    const int func = p.func == (void*)add ? 1 : p.func == (void*)scale ? 2 : 0;
    const int same_array = p.kernelParams == (k ? scale_args : add_args);
    const int same_slot = p.kernelParams && p.kernelParams[1] == (k ? (void*)&m : (void*)&v);
    const int ptr = p.kernelParams && *(int**)p.kernelParams[0] == d;
    const int val = p.kernelParams ? *(int*)p.kernelParams[1] : -1;
    printf("kernel node %d: get %d func %d grid %u %u %u block %u %u %u shared %u extra %d array %d slot %d pointer %d value %d\n",
           k, r, func, p.gridDim.x, p.gridDim.y, p.gridDim.z, p.blockDim.x, p.blockDim.y, p.blockDim.z,
           p.sharedMemBytes, p.extra != nullptr, same_array, same_slot, ptr, val);
  }

  // 3. Replay twice. Each replay copies h in again, and h holds the previous result.
  cudaGraphExec_t x = nullptr;
  const int inst = int(cudaGraphInstantiate(&x, g, 0));
  const int l1 = int(cudaGraphLaunch(x, s));
  const int y1 = int(cudaStreamSynchronize(s));
  printf("replay 1: instantiate %d launch %d sync %d host first %d last %d\n", inst, l1, y1, h[0], h[63]);
  const int l2 = int(cudaGraphLaunch(x, s));
  const int y2 = int(cudaStreamSynchronize(s));
  printf("replay 2: launch %d sync %d host first %d last %d\n", l2, y2, h[0], h[63]);

  // 4. New parameters on the graph's node leave the executable graph as it was; on the executable graph they count.
  for (int i = 0; i < 64; ++i) h[i] = i;
  cudaKernelNodeParams p = {};
  const cudaGraphNode_t add_node = nth_kernel(g, 0);
  cudaGraphKernelNodeGetParams(add_node, &p);
  int seven = 7;
  void* seven_args[] = {&d, &seven};
  p.kernelParams = seven_args;
  const int sp = int(cudaGraphKernelNodeSetParams(add_node, &p));
  seven = 70;
  cudaKernelNodeParams q = {};
  const int gp = int(cudaGraphKernelNodeGetParams(add_node, &q));
  printf("set params: set %d get %d value %d array %d\n", sp, gp, q.kernelParams ? *(int*)q.kernelParams[1] : -1, q.kernelParams == seven_args);
  const int l3 = int(cudaGraphLaunch(x, s));
  const int y3 = int(cudaStreamSynchronize(s));
  printf("replay after graph set: launch %d sync %d host first %d last %d\n", l3, y3, h[0], h[63]);
  for (int i = 0; i < 64; ++i) h[i] = i;
  int nine = 9;
  void* nine_args[] = {&d, &nine};
  p.kernelParams = nine_args;
  const int xp = int(cudaGraphExecKernelNodeSetParams(x, add_node, &p));
  nine = 90;
  const int l4 = int(cudaGraphLaunch(x, s));
  const int y4 = int(cudaStreamSynchronize(s));
  printf("replay after exec set: set %d launch %d sync %d host first %d last %d\n", xp, l4, y4, h[0], h[63]);

  // 5. The executable graph outlives its graph.
  for (int i = 0; i < 64; ++i) h[i] = i;
  const int gd = int(cudaGraphDestroy(g));
  const int l5 = int(cudaGraphLaunch(x, s));
  const int y5 = int(cudaStreamSynchronize(s));
  printf("replay after graph destroy: destroy %d launch %d sync %d host first %d last %d\n", gd, l5, y5, h[0], h[63]);
  printf("exec destroy %d\n", int(cudaGraphExecDestroy(x)));

  // 6. A clone of a captured graph runs on its own after the original is destroyed.
  fill(d, 10);
  cudaGraph_t g2 = nullptr, c = nullptr;
  int two = 2;
  void* two_args[] = {&d, &two};
  cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
  launch(add, dim3(1), dim3(64), two_args, 0, s);
  launch(scale, dim3(1), dim3(64), two_args, 0, s);
  cudaStreamEndCapture(s, &g2);
  two = 1000;
  const int cl = int(cudaGraphClone(&c, g2));
  cudaGraphDestroy(g2);
  cudaGraphExec_t cx = nullptr;
  const int ci = int(cudaGraphInstantiate(&cx, c, 0));
  const int cL = int(cudaGraphLaunch(cx, s));
  const int cy = int(cudaStreamSynchronize(s));
  printf("clone: clone %d instantiate %d launch %d sync %d\n", cl, ci, cL, cy);
  show_words("clone result", d);
  cudaKernelNodeParams cp = {};
  cudaGraphKernelNodeGetParams(nth_kernel(c, 1), &cp);
  printf("clone scale node: func %d value %d\n", cp.func == (void*)scale, cp.kernelParams ? *(int*)cp.kernelParams[1] : -1);
  cudaGraphExecDestroy(cx);
  cudaGraphDestroy(c);

  // 7. Fork and join: a kernel on t joins the capture of s through events.
  fill(d, 0);
  cudaEvent_t fork = nullptr, join = nullptr;
  cudaEventCreateWithFlags(&fork, cudaEventDisableTiming);
  cudaEventCreateWithFlags(&join, cudaEventDisableTiming);
  cudaGraph_t g3 = nullptr;
  int one = 1, four = 4;
  void* one_args[] = {&d, &one};
  void* four_args[] = {&d, &four};
  const int fb = int(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
  const int fa = int(launch(add, dim3(1), dim3(64), one_args, 0, s));
  const int fr = int(cudaEventRecord(fork, s));
  const int fw = int(cudaStreamWaitEvent(t, fork, 0));
  const int ft = int(launch(scale, dim3(1), dim3(64), four_args, 0, t));
  cudaStreamCaptureStatus tst = cudaStreamCaptureStatusNone;
  cudaStreamIsCapturing(t, &tst);
  const int jr = int(cudaEventRecord(join, t));
  const int jw = int(cudaStreamWaitEvent(s, join, 0));
  const int fs = int(launch(add, dim3(1), dim3(64), one_args, 0, s));
  const int fe = int(cudaStreamEndCapture(s, &g3));
  printf("fork join: begin %d add %d record %d wait %d scale on t %d t capturing %d record %d wait %d add %d end %d\n", fb, fa,
         fr, fw, ft, int(tst), jr, jw, fs, fe);
  show_graph("fork join", g3);
  cudaGraphExec_t fx = nullptr;
  cudaGraphInstantiate(&fx, g3, 0);
  const int fl = int(cudaGraphLaunch(fx, t));
  const int fy = int(cudaStreamSynchronize(t));
  printf("fork join replay on t: launch %d sync %d\n", fl, fy);
  show_words("fork join result", d);
  cudaGraphExecDestroy(fx);
  cudaGraphDestroy(g3);

  // 8. Arguments of other sizes are copied too.
  fill(d, 0);
  Pair pr = {3, 40};
  char ch = 5;
  void* mix_args[] = {&d, &pr, &ch};
  cudaGraph_t g4 = nullptr;
  cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
  const int ma = int(launch(mix, dim3(1), dim3(64), mix_args, 0, s));
  cudaStreamEndCapture(s, &g4);
  pr.a = -1000;
  pr.b = -1000;
  ch = 0;
  cudaKernelNodeParams mp = {};
  cudaGraphKernelNodeGetParams(nth_kernel(g4, 0), &mp);
  // (the replay reads the held values only when there is a node, so that --wrong, with none, runs to the end)
  static const Pair none = {-1, -1};
  const Pair* held = mp.kernelParams ? (const Pair*)mp.kernelParams[1] : &none;
  printf("struct argument: launch %d held %d %lld %d\n", ma, held->a, held->b, mp.kernelParams ? int(*(const char*)mp.kernelParams[2]) : -1);
  cudaGraphExec_t mx = nullptr;
  cudaGraphInstantiate(&mx, g4, 0);
  cudaGraphLaunch(mx, s);
  printf("struct argument replay sync %d\n", int(cudaStreamSynchronize(s)));
  show_words("struct argument result", d);
  cudaGraphExecDestroy(mx);
  cudaGraphDestroy(g4);

  // 9. A cooperative launch records a kernel node that has the cooperative attribute.
  fill(d, 0);
  void* coop_args[] = {&d};
  cudaGraph_t g5 = nullptr;
  cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
  const int co = int(launch(coop, dim3(1), dim3(64), coop_args, 0, s, true));
  const int coe = int(cudaStreamEndCapture(s, &g5));
  cudaLaunchAttributeValue av = {};
  const cudaGraphNode_t cn = nth_kernel(g5, 0);
  // The runtime form cudaGraphKernelNodeGetAttribute is not in the emulator yet; the driver form reads the same node.
  const int ga = cn ? int(cuGraphKernelNodeGetAttribute((CUgraphNode)cn, CU_LAUNCH_ATTRIBUTE_COOPERATIVE, (CUkernelNodeAttrValue*)&av)) : -1;
  printf("cooperative capture: launch %d end %d kernel node %d attribute %d cooperative %d\n", co, coe, cn != nullptr, ga,
         av.cooperative);
  cudaGraphExec_t ox = nullptr;
  cudaGraphInstantiate(&ox, g5, 0);
  cudaGraphLaunch(ox, s);
  printf("cooperative replay sync %d\n", int(cudaStreamSynchronize(s)));
  show_words("cooperative result", d);
  cudaGraphExecDestroy(ox);
  cudaGraphDestroy(g5);

  // 10. Launches that fail while a stream captures.
  void* bad_args[] = {&d, &v};
  REFUSED("block 1025", launch(add, dim3(1), dim3(1025), bad_args, 0, s));
  REFUSED("block 0", launch(add, dim3(1), dim3(0), bad_args, 0, s));
  REFUSED("grid 0", launch(add, dim3(0), dim3(32), bad_args, 0, s));
  REFUSED("shared 49153", launch(add, dim3(1), dim3(32), bad_args, 49153, s));
  REFUSED("null function", cudaLaunchKernel((const void*)nullptr, dim3(1), dim3(32), bad_args, 0, s));
  REFUSED("not a kernel", cudaLaunchKernel((const void*)host_only, dim3(1), dim3(32), bad_args, 0, s));
  REFUSED("legacy stream", launch(add, dim3(1), dim3(32), bad_args, 0, 0));
  REFUSED("other stream", launch(add, dim3(1), dim3(32), bad_args, 0, t));
  const int as = int(cudaDeviceSynchronize());
  const int al = int(cudaGetLastError());
  printf("after the refusals: sync %d last %d\n", as, al);

  // 11. A refused launch in the middle of a capture: the good node before it is discarded.
  cudaGraph_t g6 = nullptr;
  const int mb = int(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
  const int m1 = int(launch(add, dim3(1), dim3(64), add_args, 0, s));
  const int m2 = int(launch(add, dim3(1), dim3(2048), add_args, 0, s));
  const int m3 = int(launch(add, dim3(1), dim3(64), add_args, 0, s));
  const int me = int(cudaStreamEndCapture(s, &g6));
  printf("refused in the middle: begin %d good %d bad %d after %d end %d graph %d last %d\n", mb, m1, m2, m3, me,
         g6 != nullptr, int(cudaGetLastError()));
  if (g6) cudaGraphDestroy(g6);

  // 12. A relaxed capture: a legacy-stream launch elsewhere is allowed.
  cudaGraph_t g7 = nullptr;
  fill(d, 0);
  const int rb = int(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
  const int rl = int(launch(add, dim3(1), dim3(64), one_args, 0, 0));
  const int rk = int(launch(add, dim3(1), dim3(64), one_args, 0, s));
  const int re = int(cudaStreamEndCapture(s, &g7));
  printf("relaxed: begin %d legacy %d captured %d end %d sync %d\n", rb, rl, rk, re, int(cudaDeviceSynchronize()));
  show_words("relaxed legacy launch ran", d);
  if (g7) show_graph("relaxed", g7);
  if (g7) cudaGraphDestroy(g7);
  printf("done: last %d\n", int(cudaGetLastError()));
  return 0;
}
