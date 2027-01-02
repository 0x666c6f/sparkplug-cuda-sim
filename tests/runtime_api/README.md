# CUDA Runtime API core & Driver API tests

Tests for `emu/include/driver_types.h`, `emu/include/cuda_runtime_api.h`,
`emu/include/cuda.h`, `emu/runtime_state.h`, and `emu/runtime_core.cpp`.

## Targets

- `runtime_api_check` (`check_runtime.cpp`): Exercises all 74 Runtime API core
  declarations, C++ typed overloads in `cuda_runtime.h`, multi-threaded last-error
  isolation, `emu::rt` hooks shared with launch/device-property layers, and
  rejection of a copy whose source is both a `cudaArray_t` and memory.
- `runtime_api_check_races` (`check_runtime.cpp` linked with `cuda_emulator::races`):
  Confirms runtime code links and passes cleanly alongside the opt-in race checker.
- `driver_api_check` (`check_driver.cpp`): Exercises all 98 canonical Driver API
  declarations (plus `_v2`/`_v3`/`_v4` variants), pre-`cuInit` gating, primary and
  explicit contexts, 1D/2D/3D memory copies and memset alignment checks, pointer
  attributes, streams/events/callbacks, fail-closed `CUarray` rejection, and
  Runtime/Driver interoperability.
- `runtime_driver_gb10_parity` (`gb10_parity_sample.cu`, `gb10_golden.json`, `check_parity.py`):
  Compiles the unchanged CUDA host + kernel program `gb10_parity_sample.cu` on the
  CPU emulator (`cpu_shared_init.cpp` provides the emulator's 4 KiB shared-memory
  guard buffer without modifying the `.cu` source) and checks all 8 SHA-256 digests
  (167 `CUdevice_attribute` values, 139 Runtime error strings, 106 Driver error
  strings, 5 kernel/memory output buffers) and 95 API state/return-code fields
  bit-for-bit against the NVIDIA GB10 (`sm_121a`) capture in `gb10_golden.json`.
  Also runs 5 deliberately injected negative controls and strict C11 header checks
  in both include orders.
- `runtime_api_ext_check` / `runtime_api_ext_check_races` (`check_runtime_ext.cpp`):
  Exercises the 36 Runtime API extensions (stream-ordered memory pools, managed range
  attributes, stream attach/attributes, persisting L2 cache, device symbols and C++
  wrappers, driver entry-point lookup, and peer/P2P APIs) with and without `cuda_emulator::races`.
- `driver_api_ext_check` (`check_driver_ext.cpp`): Exercises the 54 canonical Driver API
  extensions (Driver MemPools, POSIX `memfd_create`/`mmap`/`mprotect` VMM with dual-VA
  ring-buffer aliasing, managed range queries, stream memory ops including atomic batch
  reductions and fail-closed unsatisfied waits, stream attributes, `cuGetProcAddress_v2`,
  and peer/P2P APIs).
- `runtime_driver_gb10_parity_ext` (`gb10_parity_ext.cu`, `gb10_golden_ext.json`, `check_parity_ext.py`):
  Unchanged CUDA host + kernel program comparing dual-mapped VMM aliasing, custom MemPools,
  `__device__` symbols, stream memory operations, `cuGetProcAddress`, and single-GPU P2P
  error semantics bit-for-bit against NVIDIA GB10 (`sm_121a`) with 5 injected negative controls.
- `runtime_api_graphs_check` / `runtime_api_graphs_check_races` (`check_runtime_graphs.cpp`):
  Exercises all 97 Runtime API PR 3 additions (CUDA Graphs DAG CRUD, clone, update, enable/disable,
  MemAlloc/MemFree, UserObjects, Stream Capture, Batch/3D Batch Memcpy, Atomic Capabilities, RDMA Flush,
  and C++ symbol graph templates) with and without `cuda_emulator::races`.
- `driver_api_graphs_check` (`check_driver_graphs.cpp`): Exercises all 95 canonical Driver API PR 3
  additions (Driver Graphs, `cuGraphAddBatchMemOpNode`, Driver Stream Capture, Context Attach/ExecAffinity,
  Batch Memcpy, `cuGetProcAddress` lookup of all new Driver symbols, and fail-closed unsupported paths).
- `runtime_driver_gb10_parity_graphs` (`gb10_parity_graphs.cu`, `gb10_golden_graphs.json`, `check_parity_graphs.py`):
  Unchanged CUDA host + kernel program comparing explicit CUDA Graph DAG execution, multi-stream
  fork/join Stream Capture feeding a kernel launch, Driver Graph BatchMemOp + Batch Memcpy,
  and device/context capabilities bit-for-bit against NVIDIA GB10 (`sm_121a`) with 5 negative controls.
- `runtime_api_ipc_green_check` / `runtime_api_ipc_green_check_races` (`check_runtime_ipc_green.cpp`):
  Exercises all 49 Runtime API PR 4 additions (POSIX-FD shareable MemPool export/import & pointer
  aliasing, IPC handles, Green Contexts/Execution Contexts/DevResources, POSIX-FD External Memory &
  Timeline/Binary External Semaphores with Graph Signal/Wait nodes and Stream Recapture, Conditional
  Handles, CUDA Logs ring buffer & callbacks, and Async Notifications) with and without `cuda_emulator::races`.
- `driver_api_ipc_green_check` (`check_driver_ipc_green.cpp`): Exercises all 62 canonical Driver API PR 4
  additions (Driver MemPool/VMM POSIX-FD export/import aliasing, IPC, Green Contexts & `cuStreamGetCtx_v2`,
  External Memory/Semaphores & Graph nodes, Conditional Handles, Stream Recapture, Logs, Async Notifications,
  Driver Coredump global/per-context attributes & callbacks, fail-closed fabric clique queries, and
  `cuGetProcAddress_v2` lookup of all 62 new Driver symbols).
- `runtime_driver_gb10_parity_ipc_green` (`gb10_parity_ipc_green.cu`, `gb10_golden_ipc_green.json`,
  `check_parity_ipc_green.py`): Unchanged CUDA host + kernel program comparing POSIX-FD MemPool/VMM
  kernel aliasing, 48-SM Green Context partitioning & stream kernel execution, Execution Contexts,
  IPC, Logs, Coredump, and Async Notification semantics bit-for-bit against NVIDIA GB10 (`sm_121a`)
  with 5 injected negative controls.
- `driver_api_tensormap_check` (`check_driver_tensormap.cpp`): Exercises all 24 Driver + 2 Runtime PR 5
  additions (TMA `CUtensorMap` tiled/im2col/im2colWide encoding across all 16 data types & 7 swizzle modes,
  `cuTensorMapReplaceAddress`, `cuTensorMapSetAllocationClass`, Multicast, Process Checkpoint, CIG capture,
  Batch Decompress, Fabric Copy Batch, ExportTable, NvSciSync, and `cuGetProcAddress_v2` lookup).
- `runtime_driver_gb10_parity_tensormap` (`gb10_parity_tensormap.cu`, `gb10_golden_tensormap.json`,
  `check_parity_tensormap.py`): Unchanged CUDA program comparing TMA `CUtensorMap` validation rules,
  `opaque[0]` replacement semantics, Multicast, Checkpoint, Decompress, ExportTable, and NvSciSync
  bit-for-bit against NVIDIA GB10 (`sm_121a`) with 5 negative controls.
- `runtime_graphics_endpoints_check` / `runtime_graphics_endpoints_check_races` (`check_graphics_endpoints.cpp`):
  Exercises all 7 Runtime `cudaGraphics*`, all 7 Driver `cuGraphics*`, and all 12 CUDA 13.5 Driver
  `cuLogicalEndpoint*` entry points (full single-GPU unicast logical endpoint lifecycle, VMM `BindMem`/`BindAddr`,
  enclosing `Unbind`, fail-closed multicast/fabric `801`, `cuGetProcAddress_v2` lookup, and `cuda_emulator::races`).
- `runtime_driver_gb10_parity_graphics_endpoints` (`gb10_parity_graphics_endpoints.cu`,
  `gb10_golden_graphics_endpoints.json`, `check_parity_graphics_endpoints.py`): Unchanged CUDA program
  comparing all 7 Runtime and 7 Driver Graphics APIs (pre-init `3`, `count <= 0` -> `1`, zeroed-pointer vs
  preserved-array output rules, stream capture non-invalidation, host callback `800`, `cuGetProcAddress_v2`)
  and `CUlogicalEndpoint*` struct layout bit-for-bit against NVIDIA GB10 (`sm_121a`) with 5 negative controls.
- `runtime_cxx_wrappers_check` / `runtime_cxx_wrappers_check_races` (`check_cxx_wrappers.cpp`):
  Exercises all 16 newly added Lane 6 C++ typed/convenience overloads in `cuda_runtime.h` (including
  `cudaMemcpyAsync(..., cudaMemcpyAttributes*, stream)` and typed `cudaUserObjectCreate<T>`) plus
  CUDA 13.5 Driver `cuLaunchHostFunc_v2` (`CU_HOST_TASK_BLOCKING`/`SPINWAIT`, pre-init `3`, invalid
  `syncMode` `1`, callback guard `800`, stream capture + graph replay, `cuGetProcAddress_v2` at `13050`),
  with and without `cuda_emulator::races`.
- `runtime_driver_gb10_parity_cxx_wrappers` (`gb10_parity_cxx_wrappers.cu`, `gb10_golden_cxx_wrappers.json`,
  `check_parity_cxx_wrappers.py`): Unchanged CUDA host + kernel program comparing kernel output fed via
  typed `cudaMallocHost`, `cudaHostGetDevicePointer<T>`, `cudaMallocAsync`, 6/8-arg `cudaMemcpyBatchAsync<T,U>`,
  6/8-arg `cudaMemPrefetchBatchAsync<T>`/`cudaMemDiscardAndPrefetchBatchAsync<T>`, `cudaStreamAttachMemAsync<T>`,
  2-arg `cudaEventCreate`, `cudaUserObjectCreate<T>` destructors, 5-arg `cudaGraphInstantiate`, 4-arg
  `cudaGraphExecUpdate`, and `cuLaunchHostFunc`/`cudaLaunchHostFunc_v2` callback rules bit-for-bit against
  NVIDIA GB10 (`sm_121a`) with 5 negative controls.
- `runtime_library_module_check` / `runtime_library_module_check_races` (`check_library_module.cpp`):
  Exercises all 11 Runtime Library/Kernel APIs (+ 4 C++ templates) and all 30 Driver Module/Library/Kernel
  APIs (real PTX text parser for `.entry` parameter ABI offsets/sizes and `.global` device backing,
  `cuKernelGetParamCount`, `cuModuleGetLoadingMode`, unload invalidation, and `cuGetProcAddress_v2`
  lookup of all 30 Driver symbols) with and without `cuda_emulator::races`.
- `runtime_driver_gb10_parity_library_module` (`gb10_parity_library_module.cu`, `gb10_golden_library_module.json`,
  `check_parity_library_module.py`): Unchanged CUDA host + kernel program comparing real PTX module/library
  loading (memory and file), SHA-256 readback of device globals and constants, kernel enumeration and
  names, parameter offsets and sizes, kernel attributes (`MAX_DYNAMIC_SHARED_SIZE_BYTES`), `cudaGetKernel`,
  callbacks, and unload behavior against NVIDIA GB10 (`sm_121a`). The fixture covers natural and explicit
  alignment of byte arrays, exact floating-point hex literals (signed zero, subnormal, infinity, NaN
  sign and payload), and decimal binary64-to-binary32 rounding. Eight negative controls catch corrupted
  values and offsets. Initializer expressions requiring symbol relocation fail closed in the CPU loader.
- `runtime_driver_gb10_parity_module_lifetime` (`gb10_parity_module_lifetime.cpp`,
  `gb10_golden_module_lifetime.txt`): Verifies that a Driver module remains queryable with a different
  current context while the loading context exists. Destroying the loading context invalidates the
  module without affecting modules loaded by another context. The fixture compares return codes and
  global memory readback against GB10 `sm_121a` (gpuq gate 582).
- `runtime_driver_gb10_parity_library_context` (`gb10_parity_library_context.cpp`,
  `gb10_golden_library_context.txt`, `check_parity_library_context.py`): Verifies context-independent
  `CUlibrary`/`CUkernel` handles, per-context `CUmodule`/`CUfunction`/mutable `.global` materialization,
  `cuModuleUnload` rejection on library-owned modules, two-level `CUkernel` vs `CUfunction` dynamic
  shared-memory attributes, primary-context reset isolation, and contextless `cuLibraryUnload`
  bit-for-bit against GB10 `sm_121a` with four negative controls.
- `runtime_driver_gb10_parity_library_managed` (`gb10_parity_library_managed.cpp`,
  `gb10_golden_library_managed.txt`, `check_parity_library_managed.py`): Verifies PTX
  `.attribute(.managed)` global parsing, contextless `cuLibraryGetManaged` and `cudaLibraryGetManaged`
  lookup, shared library-scoped managed backing across contexts and context destruction,
  `cuLibraryGetGlobal` pointer identity, and `CU_POINTER_ATTRIBUTE_IS_MANAGED` / `MEMORY_TYPE`
  bit-for-bit against GB10 `sm_121a` (`gpuq` gate 654) with four negative controls.
- `runtime_func_link_occ_check` / `runtime_func_link_occ_check_races` (`check_func_link_occ.cpp`):
  Exercises all 5 Driver `cuLink*` JIT Linker APIs, all 12 Driver `cuFunc*` metadata APIs, all 7 Driver
  `cuOccupancy*` GB10 `sm_121a` occupancy APIs, all 7 Driver `cuGraph*KernelNode*` and 5 Runtime
  `cudaGraph*KernelNode*` APIs, and `cuGetProcAddress_v2` lookup of all 31 Driver symbols (+ `_v2` aliases),
  with and without `cuda_emulator::races`.
- `runtime_driver_gb10_parity_func_link_occ` (`gb10_parity_func_link_occ.cu`, `gb10_golden_func_link_occ.json`,
  `check_parity_func_link_occ.py`): Unchanged CUDA host + kernel program comparing multi-unit PTX JIT
  linking + `.global` SHA-256 digest, `cuFunc*` metadata/ABI params/attributes, GB10 `sm_121a` occupancy
  (`128->12`, `256->6`, `1024->1`, `2048->0`, `MaxPotentialBlockSize` `96/768` & `288/256`, `65536` dynamic
  shared memory, portable cluster size `8`), and graph kernel node parameters and Driver attributes on
  Driver and Runtime nodes bit-for-bit against NVIDIA GB10 (`sm_121a`) with six negative controls.
- `runtime_driver_gb10_parity_mem_advice_ptr_pool` (`gb10_parity_mem_advice_ptr_pool.cpp`,
  `gb10_golden_mem_advice_ptr_pool.txt`, `check_parity_mem_advice_ptr_pool.py`): Reusable differential
  GB10 parity fixture covering 26 `memory_vmm` entries (managed advice/prefetch/range attributes,
  `cuPointerGetAttributes` unregistered-host behavior & `SYNC_MEMOPS`, pinned/registered host memory
  flags & double-register/unregister errors, `cuMemGetInfo`, and Driver MemPool lifecycle/attributes/access/trim)
  bit-for-bit against GB10 `sm_121a` (`gpuq` gate 723) with five negative controls.
- `gb10_parity_mem_ipc_peer_batch.cpp` + `gb10_golden_mem_ipc_peer_batch.txt` + `check_parity_mem_ipc_peer_batch.py`:
  GB10 parity fixture covering 24 `memory_vmm` entries (Driver IPC memory handles, generic `cuMemcpy`/`cuMemcpyDtoD`
  sync/async, Driver & Runtime Peer and 3D Peer copies with FNV-1a payload hash, Driver & Runtime 1D/3D Batch memcpy
  with legacy NULL stream rejection and FNV-1a payload hash, and Driver & Runtime Batch prefetch/discard with legacy
  NULL stream and non-managed device pointer rejection) bit-for-bit against GB10 `sm_121a` (`gpuq` gate 787) with five
  planted negative controls.
- `gb10_parity_mem_ext_multicast_sym.cu` + `gb10_golden_mem_ext_multicast_sym.txt` + `check_parity_mem_ext_multicast_sym.py`:
  GB10 parity fixture closing out the remaining 17 GB10-testable `memory_vmm` entries (Runtime async symbol copies
  with offset/OOB/FNV-1a hash, Driver & Runtime external memory and external semaphore lifecycle/errors,
  `cuMulticastBindMem` GB10 `801` fail-closed behavior, `cuTensorMapEncodeIm2colWide` swizzle validation, and
  `cudaLogsDumpToMemory`) bit-for-bit against GB10 `sm_121a` with five planted negative controls.
- `gb10_parity_ptsz_jit.cpp` + `gb10_golden_ptsz_jit.txt` + `check_parity_ptsz_jit.py`: GB10 parity fixture for Driver `_ptsz` entry points and `cuModuleLoadDataEx` JIT options (`gpuq` gate 679).
- `gb10_parity_jit_link.cu` + `gb10_golden_jit_link.txt` + `check_parity_jit_link.py`: GB10 parity fixture for JIT/linker, module/library/kernel/func/param, and graph node params APIs (`gpuq` gate 892).
- `gb10_parity_graphs_update.cpp` + `gb10_golden_graphs_update.txt` + `check_parity_graphs_update.py`: GB10 parity fixture for CUDA Graph update/lifetime/child-graph/user-object/capture-dependencies APIs (46 graphs + 2 jit_modules_libs entries, `gpuq` gate 844).
- `gb10_parity_streams_events.cpp` + `gb10_golden_streams_events.txt` + `check_parity_streams_events.py`: GB10 parity fixture for streams, events, external record flags, IPC events, graph event nodes, and coredump callbacks (`gpuq` gate 872).
- `gb10_parity_ctx_lifetime.cpp` + `gb10_golden_ctx_lifetime.txt` + `check_parity_ctx_lifetime.py`: GB10 parity fixture for context lifetime, primary context flags/reset, and green-context creation (`gpuq` gates 687/690/694).
- `gb10_parity_mem_vmm_pool_2d3d.cpp` + `gb10_golden_mem_vmm_pool_2d3d.txt` + `check_parity_mem_vmm_pool_2d3d.py`: GB10 parity fixture for Driver VMM address reservation/map/access/granularities, 2D/3D/pitch copies, and Runtime MemPool lifecycle (`gpuq` gate 756).
- `gb10_parity_errors_other.cpp` + `gb10_golden_errors_other.txt` + `check_parity_errors_other.py`: GB10 parity fixture for remaining 24 device P2P/atomic/UUID, multicast/checkpoint/coredump, dev-resource, notification, and log APIs (`gpuq` gate 902).

## Installed Driver core contract replays

These fixtures run unchanged host probes against a relocated emulator install
and compare the results with retained GB10 captures. They check return codes,
output boundaries, and state visible to callers.

- `driver_graph_*_installed` fixtures cover graph and executable lifetimes,
  node enumeration and metadata, host and event nodes, child graphs,
  external-semaphore metadata, DOT output, graph allocations, user references,
  and batch-memory node validation and executable updates. The fixtures name
  the particular operations they run, including cases with no current context.
- `driver_user_object_validation_installed` checks caller-owned references and
  exactly-once destruction.
- `driver_pci_identity_installed` and `driver_device_name_installed` check
  parsing, truncation, padding, and error-output behavior for device identity.
- `driver_atomic_capabilities_installed` covers the tested single-device
  validation paths and GB10 host capability masks.
- `driver_mempool_access_installed` covers Driver-created pinned and managed
  pools, access-list rejection and ordering, and current-pool selection.
  Reservation accounting and newer pool metadata selectors are separate.
