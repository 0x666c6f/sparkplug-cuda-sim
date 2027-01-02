// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <unistd.h>

static void check(CUresult status) {
  if (status != CUDA_SUCCESS) {
    std::fprintf(stderr, "setup CUDA status %d\n", status);
    std::exit(1);
  }
}

static CUcontext current() {
  CUcontext ctx = nullptr;
  check(cuCtxGetCurrent(&ctx));
  return ctx;
}

static void clear_current() {
  for (int i = 0; i < 4; ++i) {
    if (!current()) return;
    CUcontext ctx = nullptr;
    check(cuCtxPopCurrent(&ctx));
  }
  std::abort();
}

static std::string read(const std::string& path) {
  std::ifstream file(path);
  return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

static void dump(const char* label, CUgraph graph, const char* path, CUcontext before) {
  const auto status = cuGraphDebugDotPrint(graph, path, 0);
  std::printf("%s %d %d\n", label, status, current() == before);
}

static void shape(const char* label, const std::string& path) {
  const auto data = read(path);
  std::printf("%s %d %d\n", label, data.find("digraph") != std::string::npos,
              data.find("->") != std::string::npos);
}

int main() {
  char scratch[] = "/tmp/cuda-graph-dot-XXXXXX";
  if (!mkdtemp(scratch)) return 2;
  const std::string path = std::string(scratch) + "/graph.dot";
  const std::string missing = std::string(scratch) + "/missing/graph.dot";
  check(cuInit(0));
  CUdevice device;
  CUcontext owner, other;
  check(cuDeviceGet(&device, 0));
  check(cuCtxCreate(&owner, nullptr, 0, device));
  CUgraph graph;
  CUgraphNode first, second;
  check(cuGraphCreate(&graph, 0));
  check(cuGraphAddEmptyNode(&first, graph, nullptr, 0));
  check(cuGraphAddEmptyNode(&second, graph, &first, 1));
  check(cuCtxCreate(&other, nullptr, 0, device));
  dump("other-context", graph, path.c_str(), other);
  shape("first-file", path);
  clear_current();

  dump("no-context", graph, path.c_str(), nullptr);
  shape("second-file", path);
  clear_current();
  const auto before = read(path);
  dump("null-graph", nullptr, path.c_str(), nullptr);
  std::printf("file-preserved %d\n", !before.empty() && read(path) == before);
  clear_current();
  dump("null-path", graph, nullptr, nullptr);
  clear_current();
  dump("bad-path", graph, missing.c_str(), nullptr);
  std::printf("no-file %d\n", access(missing.c_str(), F_OK) != 0);

  clear_current();
  check(cuCtxSetCurrent(owner));
  check(cuGraphDestroy(graph));
  check(cuCtxDestroy(other));
  check(cuCtxDestroy(owner));
  unlink(path.c_str());
  rmdir(scratch);
}
