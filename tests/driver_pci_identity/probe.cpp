#include <cuda.h>
#include <cuda_runtime_api.h>
#include <array>
#include <cstdio>
#include <cstdlib>

static void check(CUresult status) {
  if (status != CUDA_SUCCESS) std::exit(2);
}

static void lookup(const char* label, const char* bus, bool missing_output = false) {
  CUdevice driver = -77;
  int runtime = -77;
  const auto dr = cuDeviceGetByPCIBusId(missing_output ? nullptr : &driver, bus);
  const auto rt = cudaDeviceGetByPCIBusId(missing_output ? nullptr : &runtime, bus);
  std::printf("lookup %s %d %d %d %d\n", label, dr, driver, rt, runtime);
}

static void emit_buffer(const std::array<char, 18>& out) {
  for (const unsigned char byte : out) std::printf("%02x", byte);
}

static void format(int size, int dev, bool missing_output = false) {
  std::array<char, 18> driver, runtime;
  driver.fill('!');
  runtime.fill('!');
  const auto dr = cuDeviceGetPCIBusId(missing_output ? nullptr : driver.data(), size, dev);
  const auto rt = cudaDeviceGetPCIBusId(missing_output ? nullptr : runtime.data(), size, dev);
  std::printf("format %d %d %d %d ", size, dev, missing_output, dr);
  emit_buffer(driver);
  std::printf(" %d ", rt);
  emit_buffer(runtime);
  std::puts("");
}

int main() {
  char before_init[18] = {};
  CUdevice before_device = -77;
  const auto before_format = cuDeviceGetPCIBusId(before_init, sizeof(before_init), 0);
  const auto before_lookup = cuDeviceGetByPCIBusId(&before_device, "000f:01:00.0");
  std::printf("before-init %d %d %d %d\n", before_format, before_init[0], before_lookup, before_device);
  check(cuInit(0));
  lookup("canonical", "000F:01:00.0");
  lookup("lowercase", "000f:01:00.0");
  lookup("without-function", "000f:01:00");
  lookup("without-domain", "01:00.0");
  lookup("without-function-short-fields", "f:1:0");
  lookup("full-short-fields", "f:1:0.0");
  lookup("oversize-domain", "1000f:01:00.0");
  lookup("oversize-bus", "000f:101:00.0");
  lookup("out-of-range-device", "000f:01:20.0");
  lookup("out-of-range-function", "000f:01:00.8");
  lookup("without-both", "01:00");
  lookup("zero-domain", "0000:01:00.0");
  lookup("wrong-domain", "000e:01:00.0");
  lookup("wrong-bus", "000f:02:00.0");
  lookup("wrong-device", "000f:01:01.0");
  lookup("wrong-function", "000f:01:00.1");
  lookup("trailing-junk", "000f:01:00.0junk");
  lookup("empty", "");
  lookup("null-input", nullptr);
  lookup("null-output", "000f:01:00.0", true);
  for (int size : {0, 1, 4, 11, 12, 13, 18}) format(size, 0);
  format(18, 99);
  format(1, 99);
  format(18, 0, true);
  CUcontext current = nullptr;
  check(cuCtxGetCurrent(&current));
  std::printf("current %d\n", current != nullptr);
  CUcontext own = nullptr;
  check(cuCtxCreate(&own, nullptr, 0, 0));
  lookup("with-context", "000f:01:00");
  check(cuCtxGetCurrent(&current));
  std::printf("context-kept %d\n", current == own);
  check(cuCtxDestroy(own));
}
