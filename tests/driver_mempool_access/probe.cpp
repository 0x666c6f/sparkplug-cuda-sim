#include <cuda.h>
#include <cstdio>
#include <cstdlib>

static void check(CUresult status) {
  if (status != CUDA_SUCCESS) {
    std::fprintf(stderr, "setup failed: %d\n", status);
    std::exit(2);
  }
}

static void access(const char* label, CUmemoryPool pool, CUmemLocationType type, int id) {
  CUmemLocation location{};
  location.type = type;
  location.id = id;
  auto value = static_cast<CUmemAccess_flags>(7);
  const auto status = cuMemPoolGetAccess(&value, pool, &location);
  std::printf("access %s %d %d\n", label, status, value);
}

static void set_access(const char* label, CUmemoryPool pool, CUmemLocationType type,
                       int id, CUmemAccess_flags flags) {
  CUmemAccessDesc desc{};
  desc.location.type = type;
  desc.location.id = id;
  desc.flags = flags;
  const auto status = cuMemPoolSetAccess(pool, &desc, 1);
  std::printf("set-access %s %d\n", label, status);
}

static void set_pair(const char* label, CUmemoryPool pool,
                     CUmemAccessDesc first, CUmemAccessDesc second) {
  const CUmemAccessDesc entries[] = {first, second};
  const auto status = cuMemPoolSetAccess(pool, entries, 2);
  std::printf("set-access %s %d\n", label, status);
}

static void current_pool(const char* label, CUmemoryPool default_pool, CUmemoryPool custom) {
  CUmemoryPool got = nullptr;
  const auto status = cuDeviceGetMemPool(&got, 0);
  std::printf("selection %s %d %d %d\n", label, status, got == default_pool, got == custom);
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  check(cuInit(0));
  CUmemoryPool default_pool = nullptr;
  check(cuDeviceGetDefaultMemPool(&default_pool, 0));
  current_pool("initial", default_pool, nullptr);
  access("default", default_pool, CU_MEM_LOCATION_TYPE_DEVICE, 0);
  CUmemPoolProps props{};
  props.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
  props.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  CUmemoryPool pool = nullptr;
  check(cuMemPoolCreate(&pool, &props));
  access("device", pool, CU_MEM_LOCATION_TYPE_DEVICE, 0);
  set_access("own-none", pool, CU_MEM_LOCATION_TYPE_DEVICE, 0, CU_MEM_ACCESS_FLAGS_PROT_NONE);
  access("after-none", pool, CU_MEM_LOCATION_TYPE_DEVICE, 0);
  set_access("own-read", pool, CU_MEM_LOCATION_TYPE_DEVICE, 0, CU_MEM_ACCESS_FLAGS_PROT_READ);
  access("after-read", pool, CU_MEM_LOCATION_TYPE_DEVICE, 0);
  set_access("own-readwrite", pool, CU_MEM_LOCATION_TYPE_DEVICE, 0, CU_MEM_ACCESS_FLAGS_PROT_READWRITE);
  access("after-readwrite", pool, CU_MEM_LOCATION_TYPE_DEVICE, 0);
  access("bad-id", pool, CU_MEM_LOCATION_TYPE_DEVICE, 1);
  access("host-location", pool, CU_MEM_LOCATION_TYPE_HOST, 0);
  access("host-id-ignored", pool, CU_MEM_LOCATION_TYPE_HOST, 9);
  access("bad-numa", pool, CU_MEM_LOCATION_TYPE_HOST_NUMA, 999);
  access("none-type", pool, CU_MEM_LOCATION_TYPE_NONE, 0);
  access("numa-location", pool, CU_MEM_LOCATION_TYPE_HOST_NUMA, 0);
  set_access("bad-id", pool, CU_MEM_LOCATION_TYPE_DEVICE, 1, CU_MEM_ACCESS_FLAGS_PROT_NONE);
  set_access("host-location", pool, CU_MEM_LOCATION_TYPE_HOST, 0, CU_MEM_ACCESS_FLAGS_PROT_NONE);
  set_access("numa-location", pool, CU_MEM_LOCATION_TYPE_HOST_NUMA, 0, CU_MEM_ACCESS_FLAGS_PROT_NONE);
  set_access("bad-id-read", pool, CU_MEM_LOCATION_TYPE_DEVICE, 1, CU_MEM_ACCESS_FLAGS_PROT_READ);
  set_access("host-readwrite", pool, CU_MEM_LOCATION_TYPE_HOST, 0, CU_MEM_ACCESS_FLAGS_PROT_READWRITE);
  set_access("none-type", pool, CU_MEM_LOCATION_TYPE_NONE, 0, CU_MEM_ACCESS_FLAGS_PROT_READWRITE);
  const auto empty = cuMemPoolSetAccess(pool, nullptr, 0);
  std::printf("set-access empty %d\n", empty);
  const auto selected = cuDeviceSetMemPool(0, pool);
  std::printf("select device %d\n", selected);
  current_pool("selected", default_pool, pool);
  check(cuMemPoolDestroy(pool));
  current_pool("after-destroy", default_pool, nullptr);

  CUmemoryPool managed = nullptr;
  props.allocType = CU_MEM_ALLOCATION_TYPE_MANAGED;
  props.location.type = CU_MEM_LOCATION_TYPE_NONE;
  check(cuMemPoolCreate(&managed, &props));
  access("managed-device", managed, CU_MEM_LOCATION_TYPE_DEVICE, 0);
  access("managed-host", managed, CU_MEM_LOCATION_TYPE_HOST, 0);
  access("managed-numa", managed, CU_MEM_LOCATION_TYPE_HOST_NUMA, 0);
  CUmemAccessDesc rw{{CU_MEM_LOCATION_TYPE_DEVICE, {0}}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
  CUmemAccessDesc none{{CU_MEM_LOCATION_TYPE_DEVICE, {0}}, CU_MEM_ACCESS_FLAGS_PROT_NONE};
  CUmemAccessDesc bad{{CU_MEM_LOCATION_TYPE_DEVICE, {1}}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
  set_pair("managed-late-bad-id", managed, rw, bad);
  access("managed-after-bad-id", managed, CU_MEM_LOCATION_TYPE_DEVICE, 0);
  set_pair("managed-duplicate", managed, rw, none);
  access("managed-after-duplicate", managed, CU_MEM_LOCATION_TYPE_DEVICE, 0);
  set_access("managed-read", managed, CU_MEM_LOCATION_TYPE_DEVICE, 0, CU_MEM_ACCESS_FLAGS_PROT_READ);
  set_access("managed-device", managed, CU_MEM_LOCATION_TYPE_DEVICE, 0, CU_MEM_ACCESS_FLAGS_PROT_READWRITE);
  access("managed-after-set", managed, CU_MEM_LOCATION_TYPE_DEVICE, 0);
  set_access("managed-revoke", managed, CU_MEM_LOCATION_TYPE_DEVICE, 0, CU_MEM_ACCESS_FLAGS_PROT_NONE);
  access("managed-after-revoke", managed, CU_MEM_LOCATION_TYPE_DEVICE, 0);
  const auto selected_managed = cuDeviceSetMemPool(0, managed);
  std::printf("select managed %d\n", selected_managed);
  current_pool("after-managed-select", default_pool, managed);
  check(cuMemPoolDestroy(managed));
  props.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  check(cuMemPoolCreate(&managed, &props));
  access("managed-preferred-device", managed, CU_MEM_LOCATION_TYPE_DEVICE, 0);
  check(cuMemPoolDestroy(managed));
  CUcontext ctx = nullptr;
  check(cuCtxGetCurrent(&ctx));
  std::printf("current %d\n", ctx != nullptr);
}
