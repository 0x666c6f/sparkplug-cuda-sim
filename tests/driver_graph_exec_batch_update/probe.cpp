// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdio>
#include <cstdlib>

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

static void observe(const char* label, CUresult status, CUgraphExec exec, CUdeviceptr ptr, CUstream stream,
                    bool run) {
  if (!run) {
    std::printf("%s %d skipped\n", label, status);
    return;
  }
  check(cuMemsetD32Async(ptr, 0, 8, stream));
  check(cuGraphLaunch(exec, stream));
  check(cuStreamSynchronize(stream));
  unsigned words[8]{};
  check(cuMemcpyDtoH(words, ptr, sizeof(words)));
  std::printf("%s %d", label, status);
  for (auto word : words) std::printf(" %u", word);
  std::printf("\n");
}

int main() {
  check(cuInit(0));
  CUdevice device;
  CUcontext owner, other;
  check(cuDeviceGet(&device, 0));
  check(cuCtxCreate(&owner, nullptr, 0, device));
  CUdeviceptr ptr;
  check(cuMemAlloc(&ptr, 32));
  CUstream stream;
  check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
  CUgraph graph;
  CUgraphNode node;
  Batch original(owner, ptr, false);
  check(cuGraphCreate(&graph, 0));
  check(cuGraphAddBatchMemOpNode(&node, graph, nullptr, 0, &original.params));
  check(cuCtxCreate(&other, nullptr, 0, device));
  check(cuCtxSetCurrent(owner));

  CUgraphExec exec;
  check(cuGraphInstantiate(&exec, graph, 0));
  observe("original", CUDA_SUCCESS, exec, ptr, stream, true);
  Batch replacement(owner, ptr, true);
  const auto status = cuGraphExecBatchMemOpNodeSetParams(exec, node, &replacement.params);
  replacement.op[0].writeValue.value = 89;
  observe("valid-copy", status, exec, ptr, stream, status == CUDA_SUCCESS);
  check(cuGraphExecDestroy(exec));

  const char* labels[] = {"count", "context", "late-type", "late-write-flags", "null-array"};
  for (int i = 0; i < 5; ++i) {
    check(cuGraphInstantiate(&exec, graph, 0));
    Batch accepted(owner, ptr, true);
    check(cuGraphExecBatchMemOpNodeSetParams(exec, node, &accepted.params));
    Batch rejected(owner, ptr, true);
    rejected.op[0].writeValue.value = 77;
    switch (i) {
      case 0: rejected.params.count = 1; break;
      case 1: rejected.params.ctx = other; break;
      case 2: rejected.op[1].writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_64; break;
      case 3: rejected.op[1].writeValue.flags = CU_STREAM_WRITE_VALUE_NO_MEMORY_BARRIER; break;
      case 4: rejected.params.paramArray = nullptr; break;
    }
    const auto refusal = cuGraphExecBatchMemOpNodeSetParams(exec, node, &rejected.params);
    observe(labels[i], refusal, exec, ptr, stream, refusal == CUDA_ERROR_INVALID_VALUE);
    check(cuGraphExecDestroy(exec));
  }

  CUDA_BATCH_MEM_OP_NODE_PARAMS source{};
  check(cuGraphBatchMemOpNodeGetParams(node, &source));
  std::printf("source %u %u %u %d\n", source.count, source.paramArray[0].writeValue.value,
              source.paramArray[1].writeValue.value, source.paramArray[1].writeValue.address == ptr + 8);
  check(cuGraphDestroy(graph));
  check(cuStreamDestroy(stream));
  check(cuMemFree(ptr));
  check(cuCtxDestroy(other));
  check(cuCtxDestroy(owner));
}
