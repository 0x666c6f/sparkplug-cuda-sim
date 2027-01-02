#include <cuda.h>
#include <array>
#include <cstdio>
#include <cstdlib>

constexpr unsigned int sentinel = 0xabcdef98;

static void check(CUresult status) {
  if (status != CUDA_SUCCESS) std::exit(2);
}

static void host(const char* label, const CUatomicOperation* ops, unsigned count,
                 int dev = 0, bool null_out = false) {
  std::array<unsigned, 15> out;
  out.fill(sentinel);
  const auto status = cuDeviceGetHostAtomicCapabilities(null_out ? nullptr : out.data(),
                                                        ops, count, dev);
  std::printf("host %s %d", label, status);
  for (auto mask : out) std::printf(" %x", mask);
  std::puts("");
}

static void peer(const char* label, const CUatomicOperation* ops, unsigned count,
                 int src, int dst, bool null_out = false) {
  std::array<unsigned, 3> out;
  out.fill(sentinel);
  const auto status = cuDeviceGetP2PAtomicCapabilities(null_out ? nullptr : out.data(), ops, count, src, dst);
  std::printf("peer %s %d %x %x %x\n", label, status, out[0], out[1], out[2]);
}

static void attr(const char* label, CUdevice_attribute key) {
  int value = -77;
  const auto status = cuDeviceGetAttribute(&value, key, 0);
  std::printf("attr %s %d %d\n", label, status, value);
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  constexpr CUatomicOperation all[] = {
    CU_ATOMIC_OPERATION_INTEGER_ADD, CU_ATOMIC_OPERATION_INTEGER_MIN,
    CU_ATOMIC_OPERATION_INTEGER_MAX, CU_ATOMIC_OPERATION_INTEGER_INCREMENT,
    CU_ATOMIC_OPERATION_INTEGER_DECREMENT, CU_ATOMIC_OPERATION_AND,
    CU_ATOMIC_OPERATION_OR, CU_ATOMIC_OPERATION_XOR, CU_ATOMIC_OPERATION_EXCHANGE,
    CU_ATOMIC_OPERATION_CAS, CU_ATOMIC_OPERATION_FLOAT_ADD,
    CU_ATOMIC_OPERATION_FLOAT_MIN, CU_ATOMIC_OPERATION_FLOAT_MAX,
  };
  constexpr CUatomicOperation late[] = {CU_ATOMIC_OPERATION_CAS, CU_ATOMIC_OPERATION_MAX};
  constexpr CUatomicOperation early[] = {CU_ATOMIC_OPERATION_MAX, CU_ATOMIC_OPERATION_CAS};
  host("cold", all, 1);
  peer("cold", all, 1, 0, 0);
  check(cuInit(0));
  host("all", all, std::size(all));
  constexpr CUatomicOperation repeated[] = {
    CU_ATOMIC_OPERATION_XOR, CU_ATOMIC_OPERATION_CAS, CU_ATOMIC_OPERATION_XOR,
  };
  host("repeated", repeated, std::size(repeated));
  host("empty", all, 0);
  host("empty-null", nullptr, 0, 0, true);
  host("null-out", all, 1, 0, true);
  host("null-ops", nullptr, 1);
  host("bad-device", all, 1, 1);
  host("bad-device-empty", all, 0, 1);
  host("bad-device-null-ops", nullptr, 1, 1);
  host("bad-device-invalid-op", late, 2, 1);
  host("late-invalid", late, 2);
  host("early-invalid", early, 2);
  peer("same", all, 1, 0, 0);
  peer("same-empty", all, 0, 0, 0);
  peer("wrong-src", all, 1, 1, 0);
  peer("wrong-dst", all, 1, 0, 1);
  peer("wrong-dst-empty", all, 0, 0, 1);
  peer("same-null-ops", nullptr, 1, 0, 0);
  peer("same-null-out", all, 1, 0, 0, true);
  peer("wrong-dst-invalid-op", late, 2, 0, 1);
  attr("all", CU_DEVICE_ATTRIBUTE_HOST_NATIVE_ATOMIC_SUPPORTED);
  attr("partial", CU_DEVICE_ATTRIBUTE_ONLY_PARTIAL_HOST_NATIVE_ATOMIC_SUPPORTED);
  CUcontext ctx = nullptr;
  check(cuCtxGetCurrent(&ctx));
  std::printf("current %d\n", ctx != nullptr);
  CUcontext owned = nullptr;
  check(cuCtxCreate(&owned, nullptr, 0, 0));
  host("with-context", all + 9, 2);
  check(cuCtxGetCurrent(&ctx));
  std::printf("context-kept %d\n", ctx == owned);
  check(cuCtxDestroy(owned));
}
