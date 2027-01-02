// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

static void check(CUresult status) {
  if (status != CUDA_SUCCESS) {
    std::fprintf(stderr, "setup CUDA status %d\n", status);
    std::exit(1);
  }
}

struct Batch {
  CUstreamBatchMemOpParams op[2]{};
  CUDA_BATCH_MEM_OP_NODE_PARAMS params{};
  Batch(CUcontext context, CUdeviceptr ptr, bool replacement) {
    op[0].writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
    op[0].writeValue.address = ptr;
    op[0].writeValue.value = replacement ? 21 : 11;
    op[1].writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
    op[1].writeValue.address = ptr + (replacement ? 16 : 8);
    op[1].writeValue.value = replacement ? 22 : 12;
    params = {context, 2, op, 0};
  }
};


static bool unchanged(CUgraphNode node, CUcontext expected, CUdeviceptr ptr) {
  CUDA_BATCH_MEM_OP_NODE_PARAMS got{};
  check(cuGraphBatchMemOpNodeGetParams(node, &got));
  return got.ctx == expected && got.flags == 0 && got.count == 2 && got.paramArray &&
         got.paramArray[0].operation == CU_STREAM_MEM_OP_WRITE_VALUE_32 &&
         got.paramArray[0].writeValue.address == ptr && got.paramArray[0].writeValue.value == 11 &&
         got.paramArray[1].operation == CU_STREAM_MEM_OP_WRITE_VALUE_32 &&
         got.paramArray[1].writeValue.address == ptr + 8 && got.paramArray[1].writeValue.value == 12 &&
         got.paramArray[1].writeValue.flags == 0;
}

int main() {
  check(cuInit(0));
  CUdevice device;
  CUcontext ctx;
  check(cuDeviceGet(&device, 0));
  check(cuCtxCreate(&ctx, nullptr, 0, device));
  CUdeviceptr ptr;
  check(cuMemAlloc(&ptr, 32));
  CUgraph graph;
  CUgraphNode node, sentinel;
  check(cuGraphCreate(&graph, 0));
  check(cuGraphAddEmptyNode(&sentinel, graph, nullptr, 0));
  Batch original(ctx, ptr, false);
  check(cuGraphAddBatchMemOpNode(&node, graph, nullptr, 0, &original.params));
  std::printf("valid-source %d\n", unchanged(node, ctx, ptr));

  const char* labels[] = {"late-op", "late-misaligned", "late-write-flags", "late-wait-flags",
                         "null-context", "zero-count", "node-flags", "null-array"};
  for (int i = 0; i < 8; ++i) {
    Batch bad(ctx, ptr, false);
    bad.op[0].writeValue.value = 77;
    switch (i) {
      case 0: bad.op[1].operation = static_cast<CUstreamBatchMemOpType>(0); break;
      case 1: bad.op[1].writeValue.address = ptr + 1; break;
      case 2: bad.op[1].writeValue.flags = 4; break;
      case 3:
        bad.op[1] = {};
        bad.op[1].waitValue.operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
        bad.op[1].waitValue.address = ptr;
        bad.op[1].waitValue.value = 77;
        bad.op[1].waitValue.flags = 4;
        break;
      case 4: bad.params.ctx = nullptr; break;
      case 5: bad.params.count = 0; bad.params.paramArray = nullptr; break;
      case 6: bad.params.flags = 1; break;
      case 7: bad.params.paramArray = nullptr; break;
    }
    CUgraphNode output = sentinel;
    auto status = cuGraphAddBatchMemOpNode(&output, graph, nullptr, 0, &bad.params);
    size_t count = 0;
    check(cuGraphGetNodes(graph, nullptr, &count));
    std::printf("add-%s %d %d %d %zu\n", labels[i], status, output == sentinel, output == nullptr, count);
    if (status == CUDA_SUCCESS && output && output != sentinel) check(cuGraphDestroyNode(output));

    status = cuGraphBatchMemOpNodeSetParams(node, &bad.params);
    std::printf("set-%s %d %d\n", labels[i], status, unchanged(node, ctx, ptr));
    check(cuGraphBatchMemOpNodeSetParams(node, &original.params));
  }
  Batch replacement(ctx, ptr, true);
  const auto status = cuGraphBatchMemOpNodeSetParams(node, &replacement.params);
  replacement.op[0].writeValue.value = 99;
  CUDA_BATCH_MEM_OP_NODE_PARAMS copied{};
  check(cuGraphBatchMemOpNodeGetParams(node, &copied));
  if (status != CUDA_SUCCESS || copied.count != 2 || !copied.paramArray) return 2;
  std::printf("valid-set %d %u %u %d\n", status, copied.paramArray[0].writeValue.value,
              copied.paramArray[1].writeValue.value, copied.paramArray[1].writeValue.address == ptr + 16);
  check(cuGraphDestroy(graph));
  check(cuMemFree(ptr));
  check(cuCtxDestroy(ctx));
}
