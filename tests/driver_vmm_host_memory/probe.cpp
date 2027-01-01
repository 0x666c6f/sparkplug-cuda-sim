// SPDX-License-Identifier: Apache-2.0
// Virtual memory in the host: what can be made, the access of the device and
// of the CPU, pointer queries, and copies. Bytes move only with calls of the
// API, inside mappings that the device and the CPU may both write.
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define OK(x) do { if (const int e = static_cast<int>(x)) { printf("line %d: %d\n", __LINE__, e); exit(2); } } while (0)
constexpr size_t G = size_t{2} << 20;
enum { DEVICE = 1, HOST = 2, NUMA = 3 };

static CUmemAllocationProp prop(int type, int id, int handles = 0, int kind = 1) {
  CUmemAllocationProp p{};
  p.type = static_cast<CUmemAllocationType>(kind);
  p.requestedHandleTypes = static_cast<CUmemAllocationHandleType>(handles);
  p.location.type = static_cast<CUmemLocationType>(type);
  p.location.id = id;
  return p;
}
static CUmemAccessDesc entry(int type, int id, int flags) {
  CUmemAccessDesc d{};
  d.location = prop(type, id).location;
  d.flags = static_cast<CUmemAccess_flags>(flags);
  return d;
}
static void show_prop(CUmemGenericAllocationHandle h, bool handles) {
  CUmemAllocationProp p{};
  OK(cuMemGetAllocationPropertiesFromHandle(&p, h));
  printf("(%d %d %d", p.type, p.location.type, p.location.id);
  if (handles) printf(" %d", p.requestedHandleTypes);
  printf(")");
}
static void both(CUdeviceptr p, size_t size, int device, int cpu) {
  const CUmemAccessDesc d[] = {entry(DEVICE, 0, device), entry(HOST, 0, cpu)};
  OK(cuMemSetAccess(p, size, d, 2));
}
static void show_access(CUdeviceptr p) {
  for (int type : {DEVICE, HOST, NUMA}) {
    unsigned long long f = 9;
    const CUmemLocation l = prop(type, type == DEVICE ? 0 : 5).location;
    const int r = cuMemGetAccess(&f, &l, p);
    if (r) printf("/%d", r); else printf("/%llu", f);
  }
}
static const char* where(const void* q, CUdeviceptr p) { return !q ? "null" : reinterpret_cast<uintptr_t>(q) == p ? "same" : "other"; }

static void pointer(CUdeviceptr p) {
  unsigned int type = 9, listed = 9;
  void *host = &type, *listed_host = &type;
  const int a = cuPointerGetAttribute(&type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, p);
  const int b = cuPointerGetAttribute(&host, CU_POINTER_ATTRIBUTE_HOST_POINTER, p);
  CUpointer_attribute names[] = {CU_POINTER_ATTRIBUTE_MEMORY_TYPE, CU_POINTER_ATTRIBUTE_HOST_POINTER};
  void* out[] = {&listed, &listed_host};
  const int c = cuPointerGetAttributes(2, names, out, p);
  cudaPointerAttributes q;
  const int d = cudaPointerGetAttributes(&q, reinterpret_cast<void*>(p));
  printf(" type %d %u host %d", a, type, b);
  if (!b) printf(" %s", where(host, p));
  printf(" list %d %u %s runtime %d %d %d %s %s\n", c, listed, where(listed_host, p), d, q.type, q.device, where(q.devicePointer, p), where(q.hostPointer, p));
}
static void bytes(const char* name, int r, const unsigned char* b, int n) {
  printf("%s %d", name, r);
  for (int i = 0; i < n; ++i) printf(" %x", b[i]);
  printf("\n");
}

int main() {
  CUcontext ctx;
  CUdeviceptr V;
  OK(cuInit(0));
  OK(cuDevicePrimaryCtxRetain(&ctx, 0));
  OK(cuCtxSetCurrent(ctx));
  OK(cuMemAddressReserve(&V, 16 * G, 0, 0, 0));

  const auto create = [](size_t size, CUmemAllocationProp p, unsigned long long flags = 0) {
    CUmemGenericAllocationHandle h;
    const int r = cuMemCreate(&h, size, &p, flags);
    printf(" %d", r);
    if (!r) {
      show_prop(h, true);
      OK(cuMemRelease(h));
    }
  };
  for (int type : {HOST, NUMA}) {
    for (int id : {0, -1, 1, 7}) {
      printf("create %d %d", type, id);
      for (int handles : {0, 1, 2, 4, 8, 16, 17}) create(G, prop(type, id, handles));
      create(G, prop(type, id, 0, 0));
      create(G, prop(type, id, 0, 2));
      create(G + 1, prop(type, id));
      create(0, prop(type, id));
      create(G, prop(type, id), 1);
      printf("\n");
    }
  }

  for (int type : {HOST, NUMA}) {
    CUmemAllocationProp p = prop(type, 0, type == NUMA);
    CUmemGenericAllocationHandle a, b, again;
    OK(cuMemCreate(&a, 2 * G, &p, 0));
    OK(cuMemCreate(&b, G, &p, 0));
    const CUdeviceptr W = V + 2 * G;  // a, then b, then nothing
    // One call per statement: the order of a function's arguments is not defined, and an x86 compiler takes them from the right.
    const int map_first = cuMemMap(W, G, 0, a, 0);
    const int map_second = cuMemMap(W, G, G, a, 0);
    printf("map %d %d %d", type, map_first, map_second);
    OK(cuMemMap(W, 2 * G, 0, a, 0));
    OK(cuMemMap(W + 2 * G, G, 0, b, 0));
    show_access(W);
    pointer(W);

    const CUmemAccessDesc d[] = {entry(DEVICE, 0, 3), entry(DEVICE, 0, 1), entry(DEVICE, 0, 0), entry(HOST, 0, 3), entry(HOST, 7, 1), entry(HOST, 0, 0),
                                 entry(NUMA, 0, 3), entry(NUMA, 7, 1), entry(NUMA, -1, 0), entry(HOST, 0, 2), entry(4, 0, 1), entry(DEVICE, 7, 1)};
    const int n = sizeof d / sizeof *d;
    for (int start = 0; start < 2; ++start) {
      for (int i = 0; i < n; ++i) {
        printf("set %d %d %d", type, start, i);
        for (int j = -1; j < n; ++j) {
          both(W, 2 * G, start ? 0 : 3, start ? 1 : 0);
          const CUmemAccessDesc list[] = {d[i], d[j < 0 ? 0 : j]};
          printf(" %d", cuMemSetAccess(W, 2 * G, list, j < 0 ? 1 : 2));
          show_access(W);
        }
        printf("\n");
      }
    }
    both(W, 3 * G, 0, 0);
    printf("range %d", type);
    const struct { CUdeviceptr p; size_t size; } range[] = {{W, G}, {W + G, G}, {W + G, 2 * G}, {W, 3 * G}, {W, 4 * G}, {W, 0}, {W, G + 1}, {W + 1, 2 * G}};
    for (const auto& x : range) {
      printf(" %d", cuMemSetAccess(x.p, x.size, &d[7], 1));
      show_access(W);
      show_access(W + 2 * G);
      both(W, 3 * G, 0, 0);
    }
    const int null_list = cuMemSetAccess(W, 2 * G, nullptr, 1);
    const int no_entries = cuMemSetAccess(W, 2 * G, d, 0);
    printf(" %d %d\n", null_list, no_entries);

    for (int device : {0, 1, 3}) {
      for (int cpu : {0, 1, 3}) {
        both(W, 2 * G, device, cpu);
        printf("pointer %d %d %d", type, device, cpu);
        pointer(W + 5);
      }
    }

    both(W, 3 * G, 3, 3);
    unsigned char in[8] = {1, 2, 3, 4, 5, 6, 7, 8}, out[8] = {};
    CUdeviceptr other;
    OK(cuMemAlloc(&other, 64));
    const int fill = cuMemsetD8(W, 0x5a, 2 * G);
    const int to_device = cuMemcpyHtoD(W + 2 * G - 8, in, 8);
    const int device_copy = cuMemcpyDtoD(other, W + 2 * G - 12, 12);
    const int first_word = cuMemsetD32(W, 7, 1);
    printf("write %d %d %d %d\n", fill, to_device, device_copy, first_word);
    int r = cuMemcpyDtoH(out, other + 2, 8);
    bytes("through_device", r, out, 8);
    r = cuMemcpyDtoH(out, W, 8);
    bytes("start", r, out, 8);
    const int runtime_in = cudaMemcpy(reinterpret_cast<void*>(W), in, 8, cudaMemcpyHostToDevice);
    const int runtime_move = cudaMemcpy(reinterpret_cast<void*>(W + 16), reinterpret_cast<void*>(W), 8, cudaMemcpyDefault);
    printf("runtime %d %d", runtime_in, runtime_move);
    r = cudaMemcpy(out, reinterpret_cast<void*>(W + 16), 8, cudaMemcpyDefault);
    bytes("", r, out, 8);
    OK(cuMemRetainAllocationHandle(&again, reinterpret_cast<void*>(W + 3)));
    printf("retained %d", again == a);
    show_prop(again, true);
    OK(cuMemRelease(again));
    printf("\n");

    const CUdeviceptr X = V + 8 * G;  // the same memory a second time, with an access of its own
    OK(cuMemMap(X, 2 * G, 0, a, 0));
    printf("second");
    show_access(X);
    both(X, 2 * G, 3, 3);
    r = cuMemcpyDtoH(out, X + 2 * G - 8, 8);
    bytes("", r, out, 8);
    OK(cuMemUnmap(X, 2 * G));
    OK(cuMemUnmap(W, 2 * G));
    OK(cuMemMap(W, 2 * G, 0, a, 0));
    printf("mapped_again");
    show_access(W);
    printf("\n");
    if (type == NUMA) {
      int fd = -1;
      OK(cuMemExportToShareableHandle(&fd, a, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0));
      OK(cuMemImportFromShareableHandle(&again, reinterpret_cast<void*>(static_cast<intptr_t>(fd)), CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR));
      printf("imported");
      show_prop(again, false);
      OK(cuMemMap(X, 2 * G, 0, again, 0));
      both(X, 2 * G, 3, 3);
      r = cuMemcpyDtoH(out, X + 2 * G - 8, 8);
      bytes("", r, out, 8);
      printf("imported");
      pointer(X);
      OK(cuMemUnmap(X, 2 * G));
      OK(cuMemRelease(again));
      close(fd);
    }
    // device memory where host memory was has no access of the CPU
    OK(cuMemUnmap(W, 2 * G));
    p = prop(DEVICE, 0);
    OK(cuMemCreate(&again, 2 * G, &p, 0));
    OK(cuMemMap(W, 2 * G, 0, again, 0));
    printf("device_after %d", cuMemSetAccess(W, 2 * G, d, 1));
    unsigned long long f = 9;
    OK(cuMemGetAccess(&f, &d[0].location, W));
    printf(" %llu\n", f);
    // one range with host memory (b) after device memory, and before it
    OK(cuMemMap(W + 3 * G, 2 * G, 0, again, 0));
    for (const CUdeviceptr from : {W, W + 2 * G}) {
      for (int i = 0; i < 6; ++i) {
        printf("mixed %d %d %d", type, from == W, i);
        for (int j = -1; j < 6; ++j) {
          const CUmemAccessDesc none[] = {d[2], d[5]}, list[] = {d[i], d[j < 0 ? 0 : j]};
          OK(cuMemSetAccess(W, 5 * G, none, 2));
          printf(" %d", cuMemSetAccess(from, 3 * G, list, j < 0 ? 1 : 2));
          unsigned long long v[2] = {9, 9};
          OK(cuMemGetAccess(&v[0], &d[0].location, W));
          OK(cuMemGetAccess(&v[1], &d[0].location, W + 3 * G));
          printf("/%llu", from == W ? v[0] : v[1]);
          show_access(W + 2 * G);
        }
        printf("\n");
      }
    }
    OK(cuMemUnmap(W + 3 * G, 2 * G));
    OK(cuMemUnmap(W, 2 * G));
    OK(cuMemUnmap(W + 2 * G, G));
    for (const auto h : {a, b, again}) OK(cuMemRelease(h));
  }
  return 0;
}
