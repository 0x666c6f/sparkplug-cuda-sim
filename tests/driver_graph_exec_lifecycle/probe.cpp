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

static constexpr cuuint64_t flag_sentinel = 0xabcdef0123456789ULL;

static void query(const char* label, CUgraphExec exec, cuuint64_t expected_flags,
                  CUcontext expected_context) {
    cuuint64_t flags = flag_sentinel;
    const auto status = cuGraphExecGetFlags(exec, &flags);
    CUcontext current = nullptr;
    check(cuCtxGetCurrent(&current));
    std::printf("%s %d %d %d %d\n", label, status, flags == expected_flags,
                flags == flag_sentinel, current == expected_context);
}

static void clear_current() {
    for (int i = 0; i < 4; ++i) {
        CUcontext current = nullptr;
        check(cuCtxGetCurrent(&current));
        if (current == nullptr) return;
        check(cuCtxPopCurrent(&current));
    }
    std::abort();
}

int main() {
    check(cuInit(0));
    CUdevice device;
    check(cuDeviceGet(&device, 0));
    CUcontext owner, other;
    check(cuCtxCreate(&owner, nullptr, 0, device));
    CUgraph source;
    check(cuGraphCreate(&source, 0));
    CUgraphExec exec;
    constexpr auto mask = CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH;
    check(cuGraphInstantiate(&exec, source, mask));
    query("owner", exec, mask, owner);
    check(cuGraphDestroy(source));
    query("source-destroyed", exec, mask, owner);

    check(cuCtxCreate(&other, nullptr, 0, device));
    query("other-current", exec, mask, other);
    clear_current();
    query("no-current", exec, mask, nullptr);
    clear_current();
    query("null-exec", nullptr, mask, nullptr);
    const auto null_flags = cuGraphExecGetFlags(exec, nullptr);
    CUcontext current = nullptr;
    check(cuCtxGetCurrent(&current));
    std::printf("null-output %d %d\n", null_flags, current == nullptr);
    const auto null_destroy = cuGraphExecDestroy(nullptr);
    std::printf("null-destroy %d\n", null_destroy);
    query("after-errors", exec, mask, nullptr);

    clear_current();
    check(cuGraphExecDestroy(exec));
    check(cuCtxGetCurrent(&current));
    std::printf("destroy %d\n", current == nullptr);
    check(cuCtxDestroy(other));
    check(cuCtxDestroy(owner));
}
