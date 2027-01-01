/* runtime_state.h — internal runtime/driver state interface shared with Lane 13
 * (Emu Runtime Launch & Devices) and the emulator scheduler.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Intentionally includes only C headers and driver_types.h so it compiles safely
 * behind CUDA_EMU_NOINLINE and does not inject kernel race-check marks.
 */
#ifndef CUDA_EMU_RUNTIME_STATE_H
#define CUDA_EMU_RUNTIME_STATE_H

#include <stddef.h>
#include <stdint.h>

#include "driver_types.h"

#ifdef __cplusplus
namespace emu {
namespace rt {

/* Thread-local Runtime API last-error slot.
 * Lane 6 records failures from runtime API calls via record_error();
 * Lane 13 implements cudaGetLastError() -> take_last_error() and
 * cudaPeekAtLastError() -> peek_last_error(). */
cudaError_t record_error(cudaError_t err);
cudaError_t peek_last_error();
cudaError_t take_last_error();
void set_last_error(cudaError_t err);

/* Ensures the emulated GB10 device and primary context are initialized on the calling thread. */
cudaError_t ensure_initialized();
int current_device();

/* Validates a stream handle (0, cudaStreamLegacy, cudaStreamPerThread, or a live created stream).
 * Returns cudaSuccess or cudaErrorInvalidResourceHandle. */
cudaError_t validate_stream(cudaStream_t stream);

/* Shared GB10 hardware identity and CUdevice_attribute table (measured on NVIDIA GB10).
 * Lane 13's cudaDeviceGetAttribute / cudaGetDeviceProperties can query this directly. */
cudaError_t device_attribute(int device, int attr, int* value);
const char* device_name(int device);
size_t device_total_mem(int device);
const char* device_pci_bus_id(int device);

/* True while the calling host thread is executing a cudaLaunchHostFunc / cudaStreamAddCallback. */
bool in_host_callback();

/* Kernel nodes. A typed launch binding knows what the C launch ABI loses: how many parameters a kernel has, their sizes,
 * and how to run it from an array of argument pointers. It registers that once per kernel, so that a graph can copy the
 * argument values when it records a kernel node (a GB10 does, tests/graph_kernel_capture) and run the node later.
 * A kernel that was never registered still gets a node from cudaGraphAddKernelNode, but the graph launch refuses it. */
typedef cudaError_t (*KernelInvoke)(const void* func, dim3 grid, dim3 block, size_t shared, void** args);
void register_kernel(const void* func, unsigned count, const size_t* sizes, KernelInvoke invoke, bool cooperative);

/* For a launch of func on stream after its configuration and function were checked. When stream captures, this records a
 * kernel node with copies of the argument values and sets *captured: the caller then returns the status and does not run
 * the kernel. cudaErrorStreamCaptureImplicit for the legacy stream while a blocking stream captures (that capture ends),
 * cudaErrorStreamCaptureInvalidated on a stream whose capture has ended, cudaErrorNotSupported (the capture ends) for a
 * kernel that was never registered. With *captured false the caller launches as usual. */
cudaError_t capture_kernel(cudaStream_t stream, const void* func, dim3 grid, dim3 block, size_t shared, void** args,
                           bool cooperative, bool* captured);

/* A launch refused for its configuration (status cudaErrorInvalidValue) ends a capture of stream, as on a GB10:
 * cudaStreamEndCapture then returns cudaErrorStreamCaptureInvalidated. A refused function leaves the capture as it is. */
void capture_refused_launch(cudaStream_t stream);

/* Resets all runtime/driver state (allocations, streams, events, contexts, errors). Test helper only. */
void reset_all_for_test();

}  // namespace rt
}  // namespace emu
#endif

#endif /* CUDA_EMU_RUNTIME_STATE_H */
