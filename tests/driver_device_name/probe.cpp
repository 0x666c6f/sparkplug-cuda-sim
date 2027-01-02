#include <cuda.h>
#include <array>
#include <cstdio>
#include <cstdlib>

static void check(CUresult status) {
  if (status != CUDA_SUCCESS) std::exit(2);
}

static void count(const char* label) {
  int value = -77;
  auto status = cuDeviceGetCount(&value);
  std::printf("count %s %d %d\n", label, status, value);
}

static void ordinal(const char* label, int ordinal) {
  CUdevice value = -77;
  auto status = cuDeviceGet(&value, ordinal);
  std::printf("ordinal %s %d %d\n", label, status, value);
}

static void name(const char* label, int len, CUdevice dev) {
  std::array<char, 260> storage;
  storage.fill('!');
  char* const name = storage.data() + 1;
  const auto status = cuDeviceGetName(name, len, dev);
  std::printf("name %s %d ", label, status);
  for (int i = 0; i < 13; ++i) {
    std::printf("%02x", static_cast<unsigned char>(name[i]));
  }
  size_t end = 13;
  while (end < storage.size() - 1 && name[end] == 0) ++end;
  bool tail_kept = storage.front() == '!';
  for (size_t i = end; i < storage.size() - 1; ++i) {
    if (name[i] != '!') tail_kept = false;
  }
  std::printf(" %zu %d\n", end - 13, tail_kept);
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  count("cold");
  ordinal("cold", 0);
  name("cold", 18, 0);
  check(cuInit(0));
  count("valid");
  ordinal("valid", 0);
  ordinal("negative", -1);
  ordinal("unavailable", 1);
  name("1", 1, 0);
  name("4", 4, 0);
  name("10", 10, 0);
  name("11", 11, 0);
  name("12", 12, 0);
  name("13", 13, 0);
  name("18", 18, 0);
  name("63", 63, 0);
  name("64", 64, 0);
  name("65", 65, 0);
  name("128", 128, 0);
  name("256", 256, 0);
  name("invalid-device", 18, 1);
  CUcontext ctx = nullptr;
  check(cuCtxGetCurrent(&ctx));
  std::printf("current %d\n", ctx != nullptr);
  CUcontext own = nullptr;
  check(cuCtxCreate(&own, nullptr, 0, 0));
  name("with-context", 18, 0);
  check(cuCtxGetCurrent(&ctx));
  std::printf("context-kept %d\n", ctx == own);
  check(cuCtxDestroy(own));
}
