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

using Query = CUresult (CUDAAPI *)(CUgraphNode, CUevent*);

static void read_event(const char* label, Query query, CUgraphNode node, CUevent wanted,
                       CUevent sentinel, CUcontext expected_context, bool pass_output = true) {
  CUevent output = sentinel;
  const auto status = query(node, pass_output ? &output : nullptr);
  std::printf("%s %d %d %d %d %d\n", label, status, output == wanted,
              output == sentinel, output == nullptr, current() == expected_context);
}

int main() {
  check(cuInit(0));
  CUdevice device;
  CUcontext owner, other;
  check(cuDeviceGet(&device, 0));
  check(cuCtxCreate(&owner, nullptr, 0, device));
  CUevent record_event, wait_event, sentinel;
  check(cuEventCreate(&record_event, CU_EVENT_DISABLE_TIMING));
  check(cuEventCreate(&wait_event, CU_EVENT_DISABLE_TIMING));
  check(cuEventCreate(&sentinel, CU_EVENT_DISABLE_TIMING));
  CUgraph source, clone;
  CUgraphNode record, wait, record_clone, wait_clone;
  check(cuGraphCreate(&source, 0));
  check(cuGraphAddEventRecordNode(&record, source, nullptr, 0, record_event));
  check(cuGraphAddEventWaitNode(&wait, source, &record, 1, wait_event));
  check(cuGraphClone(&clone, source));
  check(cuGraphNodeFindInClone(&record_clone, record, clone));
  check(cuGraphNodeFindInClone(&wait_clone, wait, clone));
  check(cuGraphDestroy(source));
  check(cuCtxCreate(&other, nullptr, 0, device));
  read_event("record-other", cuGraphEventRecordNodeGetEvent, record_clone, record_event, sentinel, other);
  read_event("wait-other", cuGraphEventWaitNodeGetEvent, wait_clone, wait_event, sentinel, other);
  clear_current();

  const Query queries[] = {cuGraphEventRecordNodeGetEvent, cuGraphEventWaitNodeGetEvent};
  const CUgraphNode nodes[] = {record_clone, wait_clone};
  const CUevent events[] = {record_event, wait_event};
  for (int i = 0; i < 2; ++i) {
    read_event("source-destroyed", queries[i], nodes[i], events[i], sentinel, nullptr);
    clear_current();
    read_event("wrong-type", queries[i], nodes[1-i], events[i], sentinel, nullptr);
    clear_current();
    read_event("null-node", queries[i], nullptr, events[i], sentinel, nullptr);
    read_event("null-output", queries[i], nodes[i], events[i], sentinel, nullptr, false);
    read_event("after-errors", queries[i], nodes[i], events[i], sentinel, nullptr);
    clear_current();
  }

  check(cuCtxSetCurrent(owner));
  check(cuGraphDestroy(clone));
  check(cuEventDestroy(sentinel));
  check(cuEventDestroy(wait_event));
  check(cuEventDestroy(record_event));
  check(cuCtxDestroy(other));
  check(cuCtxDestroy(owner));
}
