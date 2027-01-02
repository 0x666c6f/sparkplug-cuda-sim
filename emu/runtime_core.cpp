/* runtime_core.cpp — host-side CUDA 13.5 Runtime API core and Driver API implementation (Lane 6).
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Hardware attributes, limits, pitch alignment, and error strings were captured directly on an
 * NVIDIA GB10 (sm_121a) with CUDA 13.5. Runtime and Driver APIs share one thread-safe state.
 */
#define CUDA_EMU_NO_KERNEL

#include <algorithm>
#include <cerrno>
#include <cfenv>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <map>
#include <memory>
#include <mutex>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <type_traits>
#include <unistd.h>
#include <vector>

#include "cuda.h"
#include "cuda_runtime_api.h"
#include "runtime_state.h"
#include "texture.h"

namespace {

struct ErrorEntry {
  int code;
  const char* name;
  const char* desc;
};

static const ErrorEntry kRtErrors[] = {
  {0, "cudaSuccess", "no error"},
  {1, "cudaErrorInvalidValue", "invalid argument"},
  {2, "cudaErrorMemoryAllocation", "out of memory"},
  {3, "cudaErrorInitializationError", "initialization error"},
  {4, "cudaErrorCudartUnloading", "driver shutting down"},
  {5, "cudaErrorProfilerDisabled", "profiler disabled while using external profiling tool"},
  {6, "cudaErrorProfilerNotInitialized", "profiler not initialized: call cudaProfilerInitialize()"},
  {7, "cudaErrorProfilerAlreadyStarted", "profiler already started"},
  {8, "cudaErrorProfilerAlreadyStopped", "profiler already stopped"},
  {9, "cudaErrorInvalidConfiguration", "invalid configuration argument"},
  {10, "cudaErrorVersionTranslation", "Driver is newer than runtime and returned parameters the runtime cannot process"},
  {12, "cudaErrorInvalidPitchValue", "invalid pitch argument"},
  {13, "cudaErrorInvalidSymbol", "invalid device symbol"},
  {16, "cudaErrorInvalidHostPointer", "invalid host pointer"},
  {17, "cudaErrorInvalidDevicePointer", "invalid device pointer"},
  {18, "cudaErrorInvalidTexture", "invalid texture reference"},
  {19, "cudaErrorInvalidTextureBinding", "texture is not bound to a pointer"},
  {20, "cudaErrorInvalidChannelDescriptor", "invalid channel descriptor"},
  {21, "cudaErrorInvalidMemcpyDirection", "invalid copy direction for memcpy"},
  {22, "cudaErrorAddressOfConstant", "invalid address of constant"},
  {23, "cudaErrorTextureFetchFailed", "fetch from texture failed"},
  {24, "cudaErrorTextureNotBound", "cannot fetch from a texture that is not bound"},
  {25, "cudaErrorSynchronizationError", "incorrect use of __syncthreads()"},
  {26, "cudaErrorInvalidFilterSetting", "linear filtering not supported for non-float type"},
  {27, "cudaErrorInvalidNormSetting", "read as normalized float not supported for data type"},
  {28, "cudaErrorMixedDeviceExecution", "device emulation mode and device execution mode cannot be mixed"},
  {31, "cudaErrorNotYetImplemented", "feature not yet implemented"},
  {32, "cudaErrorMemoryValueTooLarge", "memory size or pointer value too large to fit in 32 bit"},
  {34, "cudaErrorStubLibrary", "CUDA driver is a stub library"},
  {35, "cudaErrorInsufficientDriver", "CUDA driver version is insufficient for CUDA runtime version"},
  {36, "cudaErrorCallRequiresNewerDriver", "API call is not supported in the installed CUDA driver"},
  {37, "cudaErrorInvalidSurface", "invalid surface reference"},
  {43, "cudaErrorDuplicateVariableName", "duplicate global variable looked up by string name"},
  {44, "cudaErrorDuplicateTextureName", "duplicate texture looked up by string name"},
  {45, "cudaErrorDuplicateSurfaceName", "duplicate surface looked up by string name"},
  {46, "cudaErrorDevicesUnavailable", "CUDA-capable device(s) is/are busy or unavailable"},
  {49, "cudaErrorIncompatibleDriverContext", "incompatible driver context"},
  {52, "cudaErrorMissingConfiguration", "__global__ function call is not configured"},
  {53, "cudaErrorPriorLaunchFailure", "unspecified launch failure in prior launch"},
  {65, "cudaErrorLaunchMaxDepthExceeded", "launch would exceed maximum depth of nested launches"},
  {66, "cudaErrorLaunchFileScopedTex", "launch failed because kernel uses unsupported, file-scoped textures (texture objects are supported)"},
  {67, "cudaErrorLaunchFileScopedSurf", "launch failed because kernel uses unsupported, file-scoped surfaces (surface objects are supported)"},
  {68, "cudaErrorSyncDepthExceeded", "cudaDeviceSynchronize failed because caller's grid depth exceeds cudaLimitDevRuntimeSyncDepth"},
  {69, "cudaErrorLaunchPendingCountExceeded", "launch failed because launch would exceed cudaLimitDevRuntimePendingLaunchCount"},
  {98, "cudaErrorInvalidDeviceFunction", "invalid device function"},
  {100, "cudaErrorNoDevice", "no CUDA-capable device is detected"},
  {101, "cudaErrorInvalidDevice", "invalid device ordinal"},
  {102, "cudaErrorDeviceNotLicensed", "device doesn't have valid Grid license"},
  {103, "cudaErrorSoftwareValidityNotEstablished", "integrity checks failed"},
  {127, "cudaErrorStartupFailure", "startup failure in cuda runtime"},
  {200, "cudaErrorInvalidKernelImage", "device kernel image is invalid"},
  {201, "cudaErrorDeviceUninitialized", "invalid device context"},
  {205, "cudaErrorMapBufferObjectFailed", "mapping of buffer object failed"},
  {206, "cudaErrorUnmapBufferObjectFailed", "unmapping of buffer object failed"},
  {207, "cudaErrorArrayIsMapped", "array is mapped"},
  {208, "cudaErrorAlreadyMapped", "resource already mapped"},
  {209, "cudaErrorNoKernelImageForDevice", "no kernel image is available for execution on the device"},
  {210, "cudaErrorAlreadyAcquired", "resource already acquired"},
  {211, "cudaErrorNotMapped", "resource not mapped"},
  {212, "cudaErrorNotMappedAsArray", "resource not mapped as array"},
  {213, "cudaErrorNotMappedAsPointer", "resource not mapped as pointer"},
  {214, "cudaErrorECCUncorrectable", "uncorrectable ECC error encountered"},
  {215, "cudaErrorUnsupportedLimit", "limit is not supported on this architecture"},
  {216, "cudaErrorDeviceAlreadyInUse", "exclusive-thread device already in use by a different thread"},
  {217, "cudaErrorPeerAccessUnsupported", "peer access is not supported between these two devices"},
  {218, "cudaErrorInvalidPtx", "a PTX JIT compilation failed"},
  {219, "cudaErrorInvalidGraphicsContext", "invalid OpenGL or DirectX context"},
  {220, "cudaErrorNvlinkUncorrectable", "uncorrectable NVLink error detected during the execution"},
  {221, "cudaErrorJitCompilerNotFound", "PTX JIT compiler library not found"},
  {222, "cudaErrorUnsupportedPtxVersion", "the provided PTX was compiled with an unsupported toolchain."},
  {223, "cudaErrorJitCompilationDisabled", "PTX JIT compilation was disabled"},
  {224, "cudaErrorUnsupportedExecAffinity", "the provided execution affinity is not supported"},
  {225, "cudaErrorUnsupportedDevSideSync", "the provided PTX contains unsupported call to cudaDeviceSynchronize"},
  {226, "cudaErrorContained", "Invalid access of peer GPU memory over nvlink or a hardware error"},
  {227, "cudaErrorInsufficientLoaderVersion", "Loader version is insufficient for fatbin"},
  {300, "cudaErrorInvalidSource", "device kernel image is invalid"},
  {301, "cudaErrorFileNotFound", "file not found"},
  {302, "cudaErrorSharedObjectSymbolNotFound", "shared object symbol not found"},
  {303, "cudaErrorSharedObjectInitFailed", "shared object initialization failed"},
  {304, "cudaErrorOperatingSystem", "OS call failed or operation not supported on this OS"},
  {400, "cudaErrorInvalidResourceHandle", "invalid resource handle"},
  {401, "cudaErrorIllegalState", "the operation cannot be performed in the present state"},
  {402, "cudaErrorLossyQuery", "attempted introspection would be semantically lossy"},
  {500, "cudaErrorSymbolNotFound", "named symbol not found"},
  {600, "cudaErrorNotReady", "device not ready"},
  {700, "cudaErrorIllegalAddress", "an illegal memory access was encountered"},
  {701, "cudaErrorLaunchOutOfResources", "too many resources requested for launch"},
  {702, "cudaErrorLaunchTimeout", "the launch timed out and was terminated"},
  {703, "cudaErrorLaunchIncompatibleTexturing", "launch uses incompatible texturing mode"},
  {704, "cudaErrorPeerAccessAlreadyEnabled", "peer access is already enabled"},
  {705, "cudaErrorPeerAccessNotEnabled", "peer access has not been enabled"},
  {708, "cudaErrorSetOnActiveProcess", "cannot set while device is active in this process"},
  {709, "cudaErrorContextIsDestroyed", "context is destroyed"},
  {710, "cudaErrorAssert", "device-side assert triggered"},
  {711, "cudaErrorTooManyPeers", "peer mapping resources exhausted"},
  {712, "cudaErrorHostMemoryAlreadyRegistered", "part or all of the requested memory range is already mapped"},
  {713, "cudaErrorHostMemoryNotRegistered", "pointer does not correspond to a registered memory region"},
  {714, "cudaErrorHardwareStackError", "hardware stack error"},
  {715, "cudaErrorIllegalInstruction", "an illegal instruction was encountered"},
  {716, "cudaErrorMisalignedAddress", "misaligned address"},
  {717, "cudaErrorInvalidAddressSpace", "operation not supported on global/shared address space"},
  {718, "cudaErrorInvalidPc", "invalid program counter"},
  {719, "cudaErrorLaunchFailure", "unspecified launch failure"},
  {720, "cudaErrorCooperativeLaunchTooLarge", "too many blocks in cooperative launch"},
  {721, "cudaErrorTensorMemoryLeak", "tensor memory not completely freed"},
  {800, "cudaErrorNotPermitted", "operation not permitted"},
  {801, "cudaErrorNotSupported", "operation not supported"},
  {802, "cudaErrorSystemNotReady", "system not yet initialized"},
  {803, "cudaErrorSystemDriverMismatch", "system has unsupported display driver / cuda driver combination"},
  {804, "cudaErrorCompatNotSupportedOnDevice", "forward compatibility was attempted on non supported HW"},
  {805, "cudaErrorMpsConnectionFailed", "MPS client failed to connect to the MPS control daemon or the MPS server"},
  {806, "cudaErrorMpsRpcFailure", "the remote procedural call between the MPS server and the MPS client failed"},
  {807, "cudaErrorMpsServerNotReady", "MPS server is not ready to accept new MPS client requests"},
  {808, "cudaErrorMpsMaxClientsReached", "the hardware resources required to create MPS client have been exhausted"},
  {809, "cudaErrorMpsMaxConnectionsReached", "the hardware resources required to support device connections have been exhausted"},
  {810, "cudaErrorMpsClientTerminated", "the MPS client has been terminated by the server"},
  {811, "cudaErrorCdpNotSupported", "is using CUDA Dynamic Parallelism, but the current configuration, like MPS, does not support it"},
  {812, "cudaErrorCdpVersionMismatch", "unsupported interaction between different versions of CUDA Dynamic Parallelism"},
  {900, "cudaErrorStreamCaptureUnsupported", "operation not permitted when stream is capturing"},
  {901, "cudaErrorStreamCaptureInvalidated", "operation failed due to a previous error during capture"},
  {902, "cudaErrorStreamCaptureMerge", "operation would result in a merge of separate capture sequences"},
  {903, "cudaErrorStreamCaptureUnmatched", "capture was not ended in the same stream as it began"},
  {904, "cudaErrorStreamCaptureUnjoined", "capturing stream has unjoined work"},
  {905, "cudaErrorStreamCaptureIsolation", "dependency created on uncaptured work in another stream"},
  {906, "cudaErrorStreamCaptureImplicit", "operation would make the legacy stream depend on a capturing blocking stream"},
  {907, "cudaErrorCapturedEvent", "operation not permitted on an event last recorded in a capturing stream"},
  {908, "cudaErrorStreamCaptureWrongThread", "attempt to terminate a thread-local capture sequence from another thread"},
  {909, "cudaErrorTimeout", "wait operation timed out"},
  {910, "cudaErrorGraphExecUpdateFailure", "the graph update was not performed because it included changes which violated constraints specific to instantiated graph update"},
  {911, "cudaErrorExternalDevice", "an async error has occured in external entity outside of CUDA"},
  {912, "cudaErrorInvalidClusterSize", "a kernel launch error has occurred due to cluster misconfiguration"},
  {913, "cudaErrorFunctionNotLoaded", "the function handle is not loaded when calling an API that requires a loaded function"},
  {914, "cudaErrorInvalidResourceType", "one or more resources passed in are not valid resource types for the operation"},
  {915, "cudaErrorInvalidResourceConfiguration", "one or more resources are insufficient or non-applicable for the operation"},
  {917, "cudaErrorStreamDetached", "API call not permitted since the green context associated with the stream has been destroyed"},
  {918, "cudaErrorGraphRecaptureFailure", "recapturing to the source graph failed and had to be terminated"},
  {919, "cudaErrorFabricNotReady", "GPU fabric is not ready within the probe wait budget; application may retry (see CUDA_FABRIC_INIT_TIMEOUT_MS)"},
  {999, "cudaErrorUnknown", "unknown error"},
  {10000, "cudaErrorApiFailureBase", "api failure base"},
};

static const ErrorEntry kCuErrors[] = {
  {0, "CUDA_SUCCESS", "no error"},
  {1, "CUDA_ERROR_INVALID_VALUE", "invalid argument"},
  {2, "CUDA_ERROR_OUT_OF_MEMORY", "out of memory"},
  {3, "CUDA_ERROR_NOT_INITIALIZED", "initialization error"},
  {4, "CUDA_ERROR_DEINITIALIZED", "driver shutting down"},
  {5, "CUDA_ERROR_PROFILER_DISABLED", "profiler disabled while using external profiling tool"},
  {6, "CUDA_ERROR_PROFILER_NOT_INITIALIZED", "profiler not initialized: call cudaProfilerInitialize()"},
  {7, "CUDA_ERROR_PROFILER_ALREADY_STARTED", "profiler already started"},
  {8, "CUDA_ERROR_PROFILER_ALREADY_STOPPED", "profiler already stopped"},
  {34, "CUDA_ERROR_STUB_LIBRARY", "CUDA driver is a stub library"},
  {36, "CUDA_ERROR_CALL_REQUIRES_NEWER_DRIVER", "API call is not supported in the installed CUDA driver"},
  {46, "CUDA_ERROR_DEVICE_UNAVAILABLE", "CUDA-capable device(s) is/are busy or unavailable"},
  {100, "CUDA_ERROR_NO_DEVICE", "no CUDA-capable device is detected"},
  {101, "CUDA_ERROR_INVALID_DEVICE", "invalid device ordinal"},
  {102, "CUDA_ERROR_DEVICE_NOT_LICENSED", "device doesn't have valid Grid license"},
  {200, "CUDA_ERROR_INVALID_IMAGE", "device kernel image is invalid"},
  {201, "CUDA_ERROR_INVALID_CONTEXT", "invalid device context"},
  {202, "CUDA_ERROR_CONTEXT_ALREADY_CURRENT", "context already current"},
  {205, "CUDA_ERROR_MAP_FAILED", "mapping of buffer object failed"},
  {206, "CUDA_ERROR_UNMAP_FAILED", "unmapping of buffer object failed"},
  {207, "CUDA_ERROR_ARRAY_IS_MAPPED", "array is mapped"},
  {208, "CUDA_ERROR_ALREADY_MAPPED", "resource already mapped"},
  {209, "CUDA_ERROR_NO_BINARY_FOR_GPU", "no kernel image is available for execution on the device"},
  {210, "CUDA_ERROR_ALREADY_ACQUIRED", "resource already acquired"},
  {211, "CUDA_ERROR_NOT_MAPPED", "resource not mapped"},
  {212, "CUDA_ERROR_NOT_MAPPED_AS_ARRAY", "resource not mapped as array"},
  {213, "CUDA_ERROR_NOT_MAPPED_AS_POINTER", "resource not mapped as pointer"},
  {214, "CUDA_ERROR_ECC_UNCORRECTABLE", "uncorrectable ECC error encountered"},
  {215, "CUDA_ERROR_UNSUPPORTED_LIMIT", "limit is not supported on this architecture"},
  {216, "CUDA_ERROR_CONTEXT_ALREADY_IN_USE", "exclusive-thread device already in use by a different thread"},
  {217, "CUDA_ERROR_PEER_ACCESS_UNSUPPORTED", "peer access is not supported between these two devices"},
  {218, "CUDA_ERROR_INVALID_PTX", "a PTX JIT compilation failed"},
  {219, "CUDA_ERROR_INVALID_GRAPHICS_CONTEXT", "invalid OpenGL or DirectX context"},
  {220, "CUDA_ERROR_NVLINK_UNCORRECTABLE", "uncorrectable NVLink error detected during the execution"},
  {221, "CUDA_ERROR_JIT_COMPILER_NOT_FOUND", "PTX JIT compiler library not found"},
  {222, "CUDA_ERROR_UNSUPPORTED_PTX_VERSION", "the provided PTX was compiled with an unsupported toolchain."},
  {223, "CUDA_ERROR_JIT_COMPILATION_DISABLED", "PTX JIT compilation was disabled"},
  {224, "CUDA_ERROR_UNSUPPORTED_EXEC_AFFINITY", "the provided execution affinity is not supported"},
  {225, "CUDA_ERROR_UNSUPPORTED_DEVSIDE_SYNC", "the provided PTX contains unsupported call to cudaDeviceSynchronize"},
  {226, "CUDA_ERROR_CONTAINED", "Invalid access of peer GPU memory over nvlink or a hardware error"},
  {300, "CUDA_ERROR_INVALID_SOURCE", "device kernel image is invalid"},
  {301, "CUDA_ERROR_FILE_NOT_FOUND", "file not found"},
  {302, "CUDA_ERROR_SHARED_OBJECT_SYMBOL_NOT_FOUND", "shared object symbol not found"},
  {303, "CUDA_ERROR_SHARED_OBJECT_INIT_FAILED", "shared object initialization failed"},
  {304, "CUDA_ERROR_OPERATING_SYSTEM", "OS call failed or operation not supported on this OS"},
  {400, "CUDA_ERROR_INVALID_HANDLE", "invalid resource handle"},
  {401, "CUDA_ERROR_ILLEGAL_STATE", "the operation cannot be performed in the present state"},
  {402, "CUDA_ERROR_LOSSY_QUERY", "attempted introspection would be semantically lossy"},
  {500, "CUDA_ERROR_NOT_FOUND", "named symbol not found"},
  {600, "CUDA_ERROR_NOT_READY", "device not ready"},
  {700, "CUDA_ERROR_ILLEGAL_ADDRESS", "an illegal memory access was encountered"},
  {701, "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES", "too many resources requested for launch"},
  {702, "CUDA_ERROR_LAUNCH_TIMEOUT", "the launch timed out and was terminated"},
  {703, "CUDA_ERROR_LAUNCH_INCOMPATIBLE_TEXTURING", "launch uses incompatible texturing mode"},
  {704, "CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED", "peer access is already enabled"},
  {705, "CUDA_ERROR_PEER_ACCESS_NOT_ENABLED", "peer access has not been enabled"},
  {708, "CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE", "cannot set while device is active in this process"},
  {709, "CUDA_ERROR_CONTEXT_IS_DESTROYED", "context is destroyed"},
  {710, "CUDA_ERROR_ASSERT", "device-side assert triggered"},
  {711, "CUDA_ERROR_TOO_MANY_PEERS", "peer mapping resources exhausted"},
  {712, "CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED", "part or all of the requested memory range is already mapped"},
  {713, "CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED", "pointer does not correspond to a registered memory region"},
  {714, "CUDA_ERROR_HARDWARE_STACK_ERROR", "hardware stack error"},
  {715, "CUDA_ERROR_ILLEGAL_INSTRUCTION", "an illegal instruction was encountered"},
  {716, "CUDA_ERROR_MISALIGNED_ADDRESS", "misaligned address"},
  {717, "CUDA_ERROR_INVALID_ADDRESS_SPACE", "operation not supported on global/shared address space"},
  {718, "CUDA_ERROR_INVALID_PC", "invalid program counter"},
  {719, "CUDA_ERROR_LAUNCH_FAILED", "unspecified launch failure"},
  {720, "CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE", "too many blocks in cooperative launch"},
  {721, "CUDA_ERROR_TENSOR_MEMORY_LEAK", "tensor memory not completely freed"},
  {800, "CUDA_ERROR_NOT_PERMITTED", "operation not permitted"},
  {801, "CUDA_ERROR_NOT_SUPPORTED", "operation not supported"},
  {802, "CUDA_ERROR_SYSTEM_NOT_READY", "system not yet initialized"},
  {803, "CUDA_ERROR_SYSTEM_DRIVER_MISMATCH", "system has unsupported display driver / cuda driver combination"},
  {804, "CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE", "forward compatibility was attempted on non supported HW"},
  {805, "CUDA_ERROR_MPS_CONNECTION_FAILED", "MPS client failed to connect to the MPS control daemon or the MPS server"},
  {806, "CUDA_ERROR_MPS_RPC_FAILURE", "the remote procedural call between the MPS server and the MPS client failed"},
  {807, "CUDA_ERROR_MPS_SERVER_NOT_READY", "MPS server is not ready to accept new MPS client requests"},
  {808, "CUDA_ERROR_MPS_MAX_CLIENTS_REACHED", "the hardware resources required to create MPS client have been exhausted"},
  {809, "CUDA_ERROR_MPS_MAX_CONNECTIONS_REACHED", "the hardware resources required to support device connections have been exhausted"},
  {810, "CUDA_ERROR_MPS_CLIENT_TERMINATED", "the MPS client has been terminated by the server"},
  {811, "CUDA_ERROR_CDP_NOT_SUPPORTED", "is using CUDA Dynamic Parallelism, but the current configuration, like MPS, does not support it"},
  {812, "CUDA_ERROR_CDP_VERSION_MISMATCH", "unsupported interaction between different versions of CUDA Dynamic Parallelism"},
  {900, "CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED", "operation not permitted when stream is capturing"},
  {901, "CUDA_ERROR_STREAM_CAPTURE_INVALIDATED", "operation failed due to a previous error during capture"},
  {902, "CUDA_ERROR_STREAM_CAPTURE_MERGE", "operation would result in a merge of separate capture sequences"},
  {903, "CUDA_ERROR_STREAM_CAPTURE_UNMATCHED", "capture was not ended in the same stream as it began"},
  {904, "CUDA_ERROR_STREAM_CAPTURE_UNJOINED", "capturing stream has unjoined work"},
  {905, "CUDA_ERROR_STREAM_CAPTURE_ISOLATION", "dependency created on uncaptured work in another stream"},
  {906, "CUDA_ERROR_STREAM_CAPTURE_IMPLICIT", "operation would make the legacy stream depend on a capturing blocking stream"},
  {907, "CUDA_ERROR_CAPTURED_EVENT", "operation not permitted on an event last recorded in a capturing stream"},
  {908, "CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD", "attempt to terminate a thread-local capture sequence from another thread"},
  {909, "CUDA_ERROR_TIMEOUT", "wait operation timed out"},
  {910, "CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE", "the graph update was not performed because it included changes which violated constraints specific to instantiated graph update"},
  {911, "CUDA_ERROR_EXTERNAL_DEVICE", "an async error has occured in external entity outside of CUDA"},
  {912, "CUDA_ERROR_INVALID_CLUSTER_SIZE", "a kernel launch error has occurred due to cluster misconfiguration"},
  {913, "CUDA_ERROR_FUNCTION_NOT_LOADED", "the function handle is not loaded when calling an API that requires a loaded function"},
  {914, "CUDA_ERROR_INVALID_RESOURCE_TYPE", "one or more resources passed in are not valid resource types for the operation"},
  {915, "CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION", "one or more resources are insufficient or non-applicable for the operation"},
  {916, "CUDA_ERROR_KEY_ROTATION", "an error happened during the key rotation sequence"},
  {999, "CUDA_ERROR_UNKNOWN", "unknown error"},
};

struct AttrEntry {
  int code;
  int value;
};

static const AttrEntry kGb10Attrs[] = {
  {1, 1024},
  {2, 1024},
  {3, 1024},
  {4, 64},
  {5, 2147483647},
  {6, 65535},
  {7, 65535},
  {8, 49152},
  {9, 65536},
  {10, 32},
  {11, 2147483647},
  {12, 65536},
  {13, 2418000},
  {14, 512},
  {15, 1},
  {16, 48},
  {17, 1},
  {18, 1},
  {19, 1},
  {20, 0},
  {21, 131072},
  {22, 131072},
  {23, 65536},
  {24, 16384},
  {25, 16384},
  {26, 16384},
  {27, 32768},
  {28, 32768},
  {29, 2048},
  {30, 512},
  {31, 1},
  {32, 0},
  {33, 1},
  {34, 0},
  {35, 0},
  {36, 8533000},
  {37, 256},
  {38, 25165824},
  {39, 1536},
  {40, 1},
  {41, 1},
  {42, 32768},
  {43, 2048},
  {44, 1},
  {45, 32768},
  {46, 32768},
  {47, 8192},
  {48, 8192},
  {49, 32768},
  {50, 15},
  {51, 32},
  {52, 32768},
  {53, 32768},
  {54, 2046},
  {55, 32768},
  {56, 131072},
  {57, 65536},
  {58, 16384},
  {59, 16384},
  {60, 16384},
  {61, 32768},
  {62, 2048},
  {63, 32768},
  {64, 32768},
  {65, 2048},
  {66, 32768},
  {67, 32768},
  {68, 2046},
  {69, 268435456},
  {70, 131072},
  {71, 65000},
  {72, 2097120},
  {73, 32768},
  {74, 32768},
  {75, 12},
  {76, 1},
  {77, 32768},
  {78, 1},
  {79, 1},
  {80, 1},
  {81, 102400},
  {82, 65536},
  {83, 1},
  {84, 0},
  {85, 0},
  {86, 1},
  {87, 64},
  {88, 1},
  {89, 1},
  {90, 1},
  {91, 1},
  {92, 0},
  {93, 0},
  {94, 0},
  {95, 1},
  {96, 1},
  {97, 101376},
  {98, 0},
  {99, 1},
  {100, 1},
  {101, 0},
  {102, 1},
  {103, 1},
  {104, 0},
  {105, 0},
  {106, 24},
  {107, 1},
  {108, 18874368},
  {109, 134217728},
  {110, 0},
  {111, 1024},
  {112, 1},
  {113, 0},
  {114, 1},
  {115, 1},
  {116, 0},
  {117, 1},
  {118, 100},
  {119, 1},
  {120, 1},
  {121, 1},
  {122, 1},
  {123, 1},
  {124, 0},
  {125, 1},
  {126, 4},
  {127, 1},
  {128, 0},
  {129, 1},
  {130, 0},
  {131, -1},
  {132, 0},
  {133, 0},
  {134, 0},
  {135, 0},
  {136, 0},
  {137, 0},
  {138, 0},
  {139, 772935902},
  {140, 4318},
  {141, 1},
  {142, 1},
  {143, 0},
  {144, 1},
  {145, 1},
  {146, 1},
  {147, 0},
};

constexpr int kDeviceCount = 1;
constexpr int kRuntimeVersion = 13050;
constexpr int kDriverVersion = 13000;
constexpr int kLeastStreamPriority = 0;
constexpr int kGreatestStreamPriority = -5;
constexpr size_t kPitchAlignment = 512u;
constexpr size_t kDeviceAllocAlignment = 256u;
constexpr size_t kHostAllocAlignment = 4096u;
constexpr uint64_t kDeviceTotalMem = 130594021376ull;
constexpr unsigned int kCtxApiVersion = 3020u;
constexpr const char* kDeviceName = "NVIDIA GB10";
constexpr const char* kDevicePciBusId = "000F:01:00.0";
constexpr unsigned char kDeviceUuidBytes[16] = {
    0x47, 0x42, 0x31, 0x30, 0x2d, 0x45, 0x4d, 0x55,
    0x00, 0x01, 0x12, 0x10, 0x13, 0x50, 0x00, 0x01
};

constexpr uintptr_t kPrimaryCtxHandle = 0x30000u;

enum class AllocKind {
  Device,
  Managed,
  HostPinned,
};

/* What cudaMemAdvise and prefetches left on pages of managed memory. */
struct ManagedAdvice {
  bool read_mostly = false;
  bool for_device = false;  // accessed by the device
  bool for_host = false;
  int preferred_location = cudaInvalidDeviceId;
  int prefetch_type = cudaMemLocationTypeNone;
  int prefetch_id = cudaInvalidDeviceId;
  bool operator==(const ManagedAdvice& o) const {
    return read_mostly == o.read_mostly && for_device == o.for_device && for_host == o.for_host &&
           preferred_location == o.preferred_location && prefetch_type == o.prefetch_type && prefetch_id == o.prefetch_id;
  }
};

struct AllocRecord {
  void* ptr = nullptr;
  size_t size = 0;
  AllocKind kind = AllocKind::Device;
  int device = 0;
  unsigned int flags = 0;
  unsigned int sync_memops = 0;
  uint64_t buffer_id = 0;
  CUcontext ctx = nullptr;
  CUmemoryPool pool = nullptr;
  unsigned long long pool_handle_types = 0;  // kept here, for a pool can go before its memory
  std::map<size_t, ManagedAdvice> advice{{0, {}}};  // from this page up to the next key, neighbours are not equal
  bool is_mmap = false;
  void* mmap_base = nullptr;
  size_t mmap_len = 0;
  int mmap_fd = -1;
  bool owns_fd = false;
  bool is_imported_pool_alias = false;
  bool is_ext_mem_view = false;
  bool is_library_managed = false;
  bool is_graph_memory = false;  // the storage is in graph_memory
};

struct HostRegRecord {
  void* ptr = nullptr;
  size_t size = 0;
  unsigned int flags = 0;
  unsigned int sync_memops = 0;
  uint64_t buffer_id = 0;
};

struct StreamRecord {
  uint64_t id = 0;
  unsigned int flags = 0;
  int priority = 0;
  int device = 0;
  CUcontext ctx = nullptr;
  CUgreenCtx green_ctx = nullptr;
  int sync_policy = -1;
  CUaccessPolicyWindow access_policy_window = {};
  CUlaunchMemSyncDomainMap mem_sync_domain_map = {0, 1};
  CUlaunchMemSyncDomain mem_sync_domain = CU_LAUNCH_MEM_SYNC_DOMAIN_DEFAULT;
  enum cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  uint64_t capture_id = 0;
  CUgraph capture_graph = nullptr;
  bool capture_origin = false;
  bool capture_external_graph = false;
  bool capture_is_recapture = false;
  CUgraphRecaptureCallback recapture_cu_cb = nullptr;
  cudaGraphRecaptureCallback_t recapture_rt_cb = nullptr;
  void* recapture_ud = nullptr;
  enum cudaStreamCaptureMode capture_mode = cudaStreamCaptureModeGlobal;
  const void* capture_thread = nullptr;  // where the capture began
  std::vector<CUgraphNode> capture_deps;
  std::vector<CUgraphEdgeData> capture_edge_data;
};

struct ActiveHostWork;
/* When a host function that a stream runs has returned. */
struct HostCompletion {
  std::mutex mu;
  std::condition_variable cv;
  bool done = false;
  int64_t stamp = 0;
};
using HostCompletions = std::vector<std::shared_ptr<HostCompletion>>;

struct EventRecord {
  unsigned int flags = 0;
  bool recorded = false;
  int64_t timestamp_ns = 0;
  HostCompletions prerequisites;
  int device = 0;
  CUcontext ctx = nullptr;
  uint64_t captured_id = 0;
  CUgraph captured_graph = nullptr;
  std::vector<CUgraphNode> captured_deps;
  std::vector<CUgraphEdgeData> captured_edge_data;
};

struct CoredumpConfig {
  bool enable_on_exception = false;
  bool trigger_host = true;
  bool lightweight = false;
  bool enable_user_trigger = false;
  std::string file;
  std::string pipe;
  uint32_t generation_flags = 0u;
};

struct ContextRecord {
  CUdevice dev = 0;
  unsigned int flags = 0;
  unsigned int own_sync_memops = 0;  // SYNC_MEMOPS from cuCtxSetFlags
  bool is_primary = false;
  uint64_t ctx_id = 0;
  unsigned int attach_refcount = 0;
  CUgreenCtx from_green_ctx = nullptr;
  unsigned int sm_count = 48u;
  cudaFuncCache cache_cfg = cudaFuncCachePreferNone;
  cudaSharedMemConfig smem_cfg = cudaSharedMemBankSizeFourByte;
  size_t limits[11] = {};
  size_t configured_stack = 1024u;  // what the last stack limit was rounded up to
  CoredumpConfig coredump;
};

struct UserObjectRecord {
  void* ptr = nullptr;
  CUhostFn destroy = nullptr;
  int64_t refcount = 0;  // below zero after too many releases
  unsigned int flags = 0;
};

struct GraphNodeRecord {
  CUgraph graph = nullptr;
  CUgraphNode handle = nullptr;
  CUgraphNodeType type = CU_GRAPH_NODE_TYPE_EMPTY;
  unsigned int local_id = 0;
  uint64_t tools_id = 0;
  bool enabled = true;
  std::vector<CUgraphNode> deps;
  std::vector<CUgraphEdgeData> dep_edge_data;
  std::vector<CUgraphNode> dependents;
  std::vector<CUgraphEdgeData> dependent_edge_data;

  /* Payloads by node type */
  bool memcpy_is_rt = false;
  bool memcpy_is_1d = false;
  void* memcpy_dst1d = nullptr;
  const void* memcpy_src1d = nullptr;
  size_t memcpy_count1d = 0;
  enum cudaMemcpyKind memcpy_kind1d = cudaMemcpyDefault;
  struct cudaMemcpy3DParms memcpy_rt = {};
  CUDA_MEMCPY3D memcpy_drv = {};

  CUDA_MEMSET_NODE_PARAMS memset_params = {};
  CUDA_HOST_NODE_PARAMS host_params = {};
  unsigned int host_sync_mode = 0;
  CUgraph child_graph = nullptr;
  CUevent event = nullptr;
  CUDA_MEM_ALLOC_NODE_PARAMS alloc_params = {};
  CUdeviceptr free_dptr = 0;
  CUcontext memop_ctx = nullptr;
  unsigned int memop_flags = 0;
  std::vector<CUstreamBatchMemOpParams> memops;
  std::vector<CUexternalSemaphore> ext_sems;
  std::vector<CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS> ext_sem_signal_params;
  std::vector<CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS> ext_sem_wait_params;
  bool kernel_is_rt = false;
  struct cudaKernelNodeParams kernel_rt = {};
  CUDA_KERNEL_NODE_PARAMS kernel_drv = {};
  std::map<int, CUkernelNodeAttrValue> kernel_attrs;
};

struct GraphRecord {
  unsigned int graph_id = 0;
  std::vector<CUgraphNode> nodes;
  std::map<CUgraphNode, CUgraphNode> clone_map;
  std::map<CUuserObject, int64_t> retained_uos;
  bool is_child_owned = false;
};

struct GraphExecRecord {
  unsigned int exec_id = 0;
  uint64_t flags = 0;
  CUgraph snapshot_graph = nullptr;
  std::map<CUgraphNode, CUgraphNode> orig_to_exec;
  std::vector<CUgraphNode> topo_order;
  CUgraph source_graph = nullptr;  // not dereferenced: the graph can go first
};

struct MemPoolRecord {
  bool is_default = false;
  bool is_imported = false;
  CUmemoryPool origin_pool = nullptr;
  int shareable_fd = -1;
  CUmemAllocationType alloc_type = CU_MEM_ALLOCATION_TYPE_PINNED;
  CUmemAllocationHandleType handle_types = CU_MEM_HANDLE_TYPE_NONE;
  CUmemLocation location = {CU_MEM_LOCATION_TYPE_DEVICE, {0}};
  size_t max_size = 0;
  int reuse_follow_event = 1;
  int reuse_opportunistic = 1;
  int reuse_internal = 1;
  uint64_t release_threshold = 0;
  uint64_t reserved_cur = 0;
  uint64_t reserved_high = 0;
  uint64_t used_cur = 0;
  uint64_t used_high = 0;
  CUmemAccess_flags dev0_access = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
};

struct DevResourceDescRecord {
  CUdevResource sm_res = {};
};

struct GreenCtxRecord {
  uint64_t id = 0;
  int device = 0;
  unsigned int sm_count = 48u;
  unsigned int flags = 0;
  bool is_primary = false;
  CUcontext alias_ctx = nullptr;
};

struct ExtMemRecord {
  int fd = -1;
  size_t size = 0;
  unsigned int flags = 0;
};

struct ExtSemSharedState {
  int type = 0;
  uint64_t value = 0;
};

struct ExtSemRecord {
  int fd = -1;
  int type = 0;
  std::pair<uint64_t, uint64_t> inode_key = {0, 0};
};

struct ConditionalHandleRecord {
  CUgraph graph = nullptr;
  unsigned int default_val = 0;
  unsigned int flags = 0;
  unsigned int current_val = 0;
};

struct LogEntry {
  uint32_t seq = 0;
  int level = 0;
  std::string msg;
};

struct LogCallbackRecord {
  bool is_rt = false;
  cudaLogsCallback_t rt_fn = nullptr;
  CUlogsCallback cu_fn = nullptr;
  void* ud = nullptr;
};

struct AsyncNotifRecord {
  bool is_rt = false;
  int device = 0;
  cudaAsyncCallback rt_fn = nullptr;
  CUasyncCallback cu_fn = nullptr;
  void* ud = nullptr;
};

struct CoredumpCallbackRecord {
  bool is_complete = false;
  CUcoredumpStatusCallback fn = nullptr;
  void* ud = nullptr;
};

struct VmmHandleRecord {
  int fd = -1;
  size_t size = 0;
  CUmemAllocationProp prop = {};
  uint64_t refcount = 1;
  size_t mapping_count = 0;
};

struct VmmReservationRecord {
  uintptr_t base = 0;
  size_t size = 0;
};

// GB10 gives each mapping its own buffer id, also when the same allocation is mapped again. The high bit keeps them apart from allocations.
// Called with the lock of RuntimeState held, like all that makes a mapping.
static uint64_t next_vmm_buffer_id() {
  static uint64_t next = 1;
  return (uint64_t{1} << 63) | next++;
}

struct VmmMappingRecord {
  uintptr_t base = 0;
  size_t size = 0;
  CUmemGenericAllocationHandle handle = 0;
  size_t offset = 0;
  CUmemAccess_flags access = CU_MEM_ACCESS_FLAGS_PROT_NONE;
  uint64_t buffer_id = next_vmm_buffer_id();
};

static constexpr size_t kVmmGranularity = 2u * 1024u * 1024u; /* GB10 measured: 2 MiB */
static constexpr uintptr_t kDefaultMemPoolHandle = 0x40000u;

struct LogicalEndpointBinding {
  uint64_t offset = 0;
  uint64_t size = 0;
  uintptr_t addr = 0;
  CUmemGenericAllocationHandle mem_handle = 0;
  uint64_t mem_offset = 0;
  bool is_mem_handle = false;
};

struct LogicalEndpointRecord {
  CUlogicalEndpointId id = 0;
  CUlogicalEndpointType type = CU_LOGICAL_ENDPOINT_TYPE_INVALID;
  CUdevice device = 0;
  uint64_t size = 0;
  unsigned int ipc_handle_types = 0;
  unsigned int flags = 0;
  std::map<uint64_t, LogicalEndpointBinding> bindings;
};

struct KernelParamInfo {
  size_t offset = 0;
  size_t size = 0;
};

struct KernelRecord {
  CUkernel handle = nullptr;
  CUfunction func_handle = nullptr;
  CUlibrary library = nullptr;
  CUmodule module = nullptr;
  const void* host_entry = nullptr;
  std::string name;
  std::vector<KernelParamInfo> params;
  int max_threads_per_block = 1024;
  int shared_size_bytes = 0;
  int const_size_bytes = 0;
  int local_size_bytes = 0;
  int num_regs = 16;
  int ptx_version = 85;
  int binary_version = 121;
  int cache_mode_ca = 0;
  int max_dynamic_shared_size_bytes = 49152;
  int preferred_shared_memory_carveout = -1;
  int cluster_size_must_be_set = 0;
  int required_cluster_width = 0;
  int required_cluster_height = 0;
  int required_cluster_depth = 0;
  int non_portable_cluster_size_allowed = 0;
  int cluster_scheduling_policy_preference = 0;
  int device_node_update_supported = 0;
  int shared_memory_mode = 0;
  bool body_is_noop = true;
  int legacy_block_x = 1;
  int legacy_block_y = 1;
  int legacy_block_z = 1;
  unsigned int legacy_shared_bytes = 0;
  std::vector<uint8_t> legacy_param_buf;
  CUfunc_cache cache_config = CU_FUNC_CACHE_PREFER_NONE;
  uint64_t overridden_attr_mask = 0;
  bool cache_config_overridden = false;
};

struct ParsedPtxGlobal {
  std::string name;
  size_t elem_size = 0;
  size_t count = 1;
  bool is_managed = false;
  std::vector<uint64_t> init_vals;
};

struct ModuleGlobalRecord {
  std::string name;
  void* dev_ptr = nullptr;
  size_t size = 0;
};

struct ModuleInstanceRecord {
  CUmodule mod_handle = nullptr;
  CUlibrary lib_handle = nullptr;
  CUcontext context = nullptr;
  bool owned_by_library = false;
  std::vector<CUfunction> functions;
  std::map<std::string, CUfunction> functions_by_name;
  std::map<CUkernel, CUfunction> func_by_kernel;
  std::map<std::string, ModuleGlobalRecord> globals;
};

struct LibraryModuleRecord {
  CUlibrary lib_handle = nullptr;
  bool is_library = false;
  std::vector<ParsedPtxGlobal> parsed_globals;
  std::map<std::string, ModuleGlobalRecord> managed_globals;
  std::vector<CUkernel> kernels;
  std::map<std::string, CUkernel> kernels_by_name;
  std::map<CUcontext, CUmodule> context_modules;
};

struct LinkStateRecord {
  CUlinkState handle = nullptr;
  std::string combined_ptx;
  bool completed = false;
  bool has_header = false;
  std::string version_line;
  std::string target_line;
  std::string addr_line;
};

struct ThreadState {
  cudaError_t last_error = cudaSuccess;
  int current_device = 0;
  std::vector<CUcontext> ctx_stack;
  bool in_callback = false;
  enum cudaStreamCaptureMode capture_mode = cudaStreamCaptureModeGlobal;
};

static thread_local ThreadState g_tls;

static void init_default_limits(size_t limits[11]) {
  for (int i = 0; i < 11; ++i) limits[i] = 0;
  limits[cudaLimitStackSize] = 1024u;
  limits[cudaLimitPrintfFifoSize] = 2359296u;
  limits[cudaLimitMallocHeapSize] = 8388608u;
  limits[cudaLimitDevRuntimePendingLaunchCount] = 2048u;
  limits[cudaLimitMaxL2FetchGranularity] = 64u;
  limits[cudaLimitPersistingL2CacheSize] = 4718592u;
  limits[CU_LIMIT_SHMEM_SIZE] = 101376u;
}

struct RuntimeState {
  std::mutex mu;
  std::vector<const ActiveHostWork*> active_host_work;
  bool driver_initialized = false;
  bool primary_active = false;
  unsigned int primary_refcount = 0;
  bool runtime_holds_primary = false;  // one of the references is of the runtime, as far as it knows
  unsigned int primary_flags = 0u;
  uint64_t next_stream_handle = 0x10000u;
  uint64_t next_event_handle = 0x20000u;
  uint64_t next_ctx_handle = 0x30008u;
  uint64_t next_pool_handle = 0x40008u;
  uint64_t next_vmm_handle = 0x50001u;
  uint64_t next_graph_handle = 0x60000u;
  uint64_t next_node_handle = 0x70000u;
  uint64_t next_exec_handle = 0x80000u;
  uint64_t next_uo_handle = 0x90000u;
  uint64_t next_desc_handle = 0xA0000u;
  uint64_t next_green_ctx_handle = 0xB0008u;
  uint64_t next_ext_mem_handle = 0xC0000u;
  uint64_t next_ext_sem_handle = 0xD0000u;
  uint64_t next_log_cb_handle = 0xE0000u;
  uint64_t next_async_cb_handle = 0xF0000u;
  uint64_t next_cd_cb_handle = 0x100000u;
  uint64_t next_lib_handle = 0x110000u;
  uint64_t next_mod_handle = 0x120000u;
  uint64_t next_kern_handle = 0x130000u;
  uint64_t next_func_handle = 0x140000u;
  uint64_t next_link_handle = 0x150000u;
  uint64_t next_cond_handle = 1u;
  CUlogicalEndpointId next_le_id = 1u;
  uint32_t next_log_seq = 1u;
  uint64_t next_ctx_id = 1u;
  uint64_t next_stream_id = 10u;
  uint64_t next_buffer_id = 1u;
  unsigned int next_graph_id = 1u;
  unsigned int next_exec_id = 1u;
  unsigned int next_node_local_id = 1u;
  uint64_t next_node_tools_id = 1u;
  uint64_t next_capture_id = 1u;
  size_t allocated_bytes = 0;
  // The storage of allocation nodes, by address. It stays as long as a node of a graph or of an executable graph has the address. It is an
  // allocation (an entry of allocs) only from the launch that makes it to the call or node that frees it.
  std::map<uintptr_t, size_t> graph_memory;
  uint64_t graph_mem_used_cur = 0;
  uint64_t graph_mem_used_high = 0;
  uint64_t graph_mem_reserved_cur = 0;
  uint64_t graph_mem_reserved_high = 0;
  CUmemoryPool current_mempool = nullptr;
  StreamRecord default_stream_attrs;
  CoredumpConfig global_coredump;

  std::map<CUcontext, ContextRecord> contexts;
  std::map<CUcontext, bool> destroyed_contexts;
  std::map<uintptr_t, AllocRecord> allocs;
  std::map<uintptr_t, HostRegRecord> host_regs;
  std::map<CUstream, StreamRecord> streams;
  std::map<CUevent, EventRecord> events;
  std::map<CUmemoryPool, MemPoolRecord> mempools;
  std::map<std::pair<uint64_t, uint64_t>, CUmemoryPool> mempool_inodes;
  std::map<CUmemGenericAllocationHandle, VmmHandleRecord> vmm_handles;
  std::map<std::pair<uint64_t, uint64_t>, CUmemGenericAllocationHandle> vmm_inodes;
  std::map<uintptr_t, VmmReservationRecord> vmm_reservations;
  std::map<uintptr_t, VmmMappingRecord> vmm_mappings;
  std::map<CUgraph, GraphRecord> graphs;
  std::map<CUgraphNode, GraphNodeRecord> graph_nodes;
  std::map<CUgraphExec, GraphExecRecord> graph_execs;
  std::map<CUuserObject, UserObjectRecord> user_objects;
  std::map<CUdevResourceDesc, DevResourceDescRecord> dev_res_descs;
  std::map<CUgreenCtx, GreenCtxRecord> green_ctxs;
  std::map<CUexternalMemory, ExtMemRecord> ext_mems;
  std::map<CUexternalSemaphore, ExtSemRecord> ext_sems;
  std::map<std::pair<uint64_t, uint64_t>, ExtSemSharedState> ext_sem_states;
  std::map<CUgraphConditionalHandle, ConditionalHandleRecord> cond_handles;
  std::mutex log_mu;
  std::vector<LogEntry> log_entries;
  std::map<CUlogsCallbackHandle, LogCallbackRecord> log_callbacks;
  std::map<CUasyncCallbackHandle, AsyncNotifRecord> async_callbacks;
  std::map<CUcoredumpCallbackHandle, CoredumpCallbackRecord> coredump_callbacks;
  std::map<CUlogicalEndpointId, bool> reserved_le_ids;
  std::map<CUlogicalEndpointId, LogicalEndpointRecord> logical_endpoints;
  std::map<CUlibrary, LibraryModuleRecord> libraries;
  std::map<CUmodule, ModuleInstanceRecord> modules;
  std::map<CUkernel, KernelRecord> kernels;
  std::map<CUfunction, KernelRecord> functions;
  std::map<const void*, CUkernel> host_kernels;
  std::map<CUlinkState, LinkStateRecord> link_states;

  static constexpr uintptr_t kPrimaryExecCtxHandle = 0xB0000u;
  CUgreenCtx primary_green_handle() const { return reinterpret_cast<CUgreenCtx>(kPrimaryExecCtxHandle); }

  CUcontext primary_ctx_handle() const { return reinterpret_cast<CUcontext>(kPrimaryCtxHandle); }
  CUmemoryPool default_pool_handle() const { return reinterpret_cast<CUmemoryPool>(kDefaultMemPoolHandle); }

  MemPoolRecord& ensure_default_pool_locked() {
    const CUmemoryPool h = default_pool_handle();
    auto it = mempools.find(h);
    if (it == mempools.end()) {
      MemPoolRecord rec;
      rec.is_default = true;
      rec.alloc_type = CU_MEM_ALLOCATION_TYPE_PINNED;
      rec.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
      rec.location.id = 0;
      rec.dev0_access = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
      it = mempools.emplace(h, rec).first;
    }
    if (!current_mempool || mempools.find(current_mempool) == mempools.end()) {
      current_mempool = h;
    }
    return it->second;
  }

  ContextRecord& ensure_primary_locked() {
    const CUcontext h = primary_ctx_handle();
    auto it = contexts.find(h);
    if (it == contexts.end()) {
      ContextRecord rec;
      rec.dev = 0;
      rec.flags = primary_flags | CU_CTX_MAP_HOST;
      rec.is_primary = true;
      rec.ctx_id = next_ctx_id++;
      init_default_limits(rec.limits);
      it = contexts.emplace(h, rec).first;
    }
    primary_active = true;
    (void)ensure_default_pool_locked();
    return it->second;
  }

  ContextRecord* current_ctx_locked() {
    if (!g_tls.ctx_stack.empty()) {
      auto it = contexts.find(g_tls.ctx_stack.back());
      if (it != contexts.end()) return &it->second;
    }
    return nullptr;
  }

  bool primary_is_current() const { return !g_tls.ctx_stack.empty() && g_tls.ctx_stack.back() == primary_ctx_handle(); }

  /* The runtime takes a reference once. When a program gave it back, the runtime takes one again only if none is left. */
  void use_primary_for_runtime_locked() {
    if (!runtime_holds_primary || (!primary_active && primary_refcount == 0)) ++primary_refcount;
    runtime_holds_primary = true;
    (void)ensure_primary_locked();
  }

  /* The context of a runtime call: the current one, which is the primary context if there was none. */
  ContextRecord& ensure_rt_ctx_locked() {
    driver_initialized = true;
    if (!g_tls.ctx_stack.empty()) {
      if (ContextRecord* cur = current_ctx_locked()) {
        if (cur->is_primary) use_primary_for_runtime_locked();
        (void)ensure_default_pool_locked();
        return *cur;
      }
      g_tls.ctx_stack.pop_back();
    }
    use_primary_for_runtime_locked();
    g_tls.ctx_stack.push_back(primary_ctx_handle());
    return *current_ctx_locked();
  }

  const AllocRecord* find_alloc_locked(uintptr_t addr) const {
    if (addr == 0 || allocs.empty()) return nullptr;
    auto it = allocs.upper_bound(addr);
    if (it == allocs.begin()) return nullptr;
    --it;
    if (addr >= it->first && addr - it->first < it->second.size) return &it->second;
    return nullptr;
  }

  AllocRecord* find_alloc_mut_locked(uintptr_t addr) {
    if (addr == 0 || allocs.empty()) return nullptr;
    auto it = allocs.upper_bound(addr);
    if (it == allocs.begin()) return nullptr;
    --it;
    if (addr >= it->first && addr - it->first < it->second.size) return &it->second;
    return nullptr;
  }

  const HostRegRecord* find_host_reg_locked(uintptr_t addr) const {
    if (addr == 0 || host_regs.empty()) return nullptr;
    auto it = host_regs.upper_bound(addr);
    if (it == host_regs.begin()) return nullptr;
    --it;
    if (addr >= it->first && addr - it->first < it->second.size) return &it->second;
    return nullptr;
  }

  HostRegRecord* find_host_reg_mut_locked(uintptr_t addr) {
    if (addr == 0 || host_regs.empty()) return nullptr;
    auto it = host_regs.upper_bound(addr);
    if (it == host_regs.begin()) return nullptr;
    --it;
    if (addr >= it->first && addr - it->first < it->second.size) return &it->second;
    return nullptr;
  }

  bool host_reg_overlaps_locked(uintptr_t start, size_t size) const {
    if (host_regs.empty() || size == 0) return false;
    const uintptr_t end = start + size;
    auto it = host_regs.lower_bound(start);
    if (it != host_regs.end() && it->first < end) return true;
    if (it != host_regs.begin()) {
      --it;
      if (it->first + it->second.size > start) return true;
    }
    return false;
  }

  // Memory of CUDA is not host memory that a program can register, whatever its kind.
  bool overlaps_cuda_memory_locked(uintptr_t start, size_t size) const {
    if (find_alloc_locked(start) || find_vmm_reservation_locked(start, 1u)) return true;
    const auto alloc = allocs.lower_bound(start);
    const auto range = vmm_reservations.lower_bound(start);
    return (alloc != allocs.end() && alloc->first - start < size) || (range != vmm_reservations.end() && range->first - start < size);
  }

  // INVALID_VALUE for memory CUDA knows that is not the start of a registration, HOST_MEMORY_NOT_REGISTERED for all other memory.
  cudaError_t unregister_error_locked(uintptr_t addr) const {
    return find_alloc_locked(addr) || find_host_reg_locked(addr) || find_vmm_mapping_locked(addr) ? cudaErrorInvalidValue
                                                                                                  : cudaErrorHostMemoryNotRegistered;
  }

  // GB10 can use all memory of the host, so each address is its own device pointer. Managed memory is refused, with a null output.
  cudaError_t host_device_pointer_locked(const void* p, uintptr_t* out) const {
    const AllocRecord* rec = find_alloc_locked(reinterpret_cast<uintptr_t>(p));
    const bool managed = rec && rec->kind == AllocKind::Managed;
    *out = managed ? 0u : reinterpret_cast<uintptr_t>(p);
    return managed ? cudaErrorInvalidValue : cudaSuccess;
  }

  // Host memory is always mapped for the device, and PORTABLE is reported for registered memory only.
  bool host_flags_locked(uintptr_t addr, unsigned int* out) const {
    const AllocRecord* rec = find_alloc_locked(addr);
    const HostRegRecord* reg = rec ? nullptr : find_host_reg_locked(addr);
    if (rec && rec->kind == AllocKind::Device) return false;
    if (!rec && !reg) {
      if (!find_vmm_mapping_locked(addr)) return false;
      *out = CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP;
      return true;
    }
    unsigned int flags = reg ? reg->flags : (rec->kind == AllocKind::Managed ? 0u : rec->flags);
    if (rec) flags &= ~static_cast<unsigned int>(CU_MEMHOSTALLOC_PORTABLE);
    *out = flags | static_cast<unsigned int>(CU_MEMHOSTALLOC_DEVICEMAP);
    return true;
  }

  const VmmMappingRecord* find_vmm_mapping_locked(uintptr_t addr) const {
    if (addr == 0 || vmm_mappings.empty()) return nullptr;
    auto it = vmm_mappings.upper_bound(addr);
    if (it == vmm_mappings.begin()) return nullptr;
    --it;
    if (addr >= it->first && addr - it->first < it->second.size) return &it->second;
    return nullptr;
  }

  VmmMappingRecord* find_vmm_mapping_mut_locked(uintptr_t addr) {
    if (addr == 0 || vmm_mappings.empty()) return nullptr;
    auto it = vmm_mappings.upper_bound(addr);
    if (it == vmm_mappings.begin()) return nullptr;
    --it;
    if (addr >= it->first && addr - it->first < it->second.size) return &it->second;
    return nullptr;
  }

  const VmmReservationRecord* find_vmm_reservation_locked(uintptr_t addr, size_t size) const {
    if (addr == 0 || size == 0 || vmm_reservations.empty()) return nullptr;
    auto it = vmm_reservations.upper_bound(addr);
    if (it == vmm_reservations.begin()) return nullptr;
    --it;
    if (addr >= it->first && addr - it->first <= it->second.size &&
        size <= it->second.size - (addr - it->first)) {
      return &it->second;
    }
    return nullptr;
  }

  bool vmm_mapping_overlaps_locked(uintptr_t start, size_t size) const {
    if (vmm_mappings.empty() || size == 0) return false;
    const uintptr_t end = start + size;
    auto it = vmm_mappings.lower_bound(start);
    if (it != vmm_mappings.end() && it->first < end) return true;
    if (it != vmm_mappings.begin()) {
      --it;
      if (it->first + it->second.size > start) return true;
    }
    return false;
  }

  bool is_builtin_stream(CUstream s) const {
    return s == nullptr || s == CU_STREAM_LEGACY || s == CU_STREAM_PER_THREAD;
  }

  bool valid_stream_locked(CUstream s) const {
    if (is_builtin_stream(s)) return true;
    return streams.find(s) != streams.end();
  }

  void release_alloc_storage(AllocRecord& rec) {
    if (rec.is_graph_memory) {
      // see graph_memory
    } else if (rec.is_mmap) {
      if (rec.mmap_base && rec.mmap_len) munmap(rec.mmap_base, rec.mmap_len);
      if (rec.owns_fd && rec.mmap_fd >= 0) close(rec.mmap_fd);
      rec.mmap_base = nullptr;
      rec.mmap_fd = -1;
    } else if (rec.ptr) {
      free(rec.ptr);
    }
    rec.ptr = nullptr;
  }

  void free_device_resources_locked() {
    const CUcontext pctx = primary_ctx_handle();
    for (auto it = allocs.begin(); it != allocs.end();) {
      if (it->second.kind != AllocKind::HostPinned &&
          !it->second.is_library_managed &&
          (it->second.ctx == pctx || it->second.ctx == nullptr)) {
        if (!it->second.is_imported_pool_alias && !it->second.is_ext_mem_view && allocated_bytes >= it->second.size) {
          allocated_bytes -= it->second.size;
        }
        release_alloc_storage(it->second);
        it = allocs.erase(it);
      } else {
        ++it;
      }
    }
    /* Streams and events of other contexts live on. */
    const auto of_primary = [pctx](CUcontext c) { return c == pctx || c == nullptr; };
    for (auto it = streams.begin(); it != streams.end();) it = of_primary(it->second.ctx) ? streams.erase(it) : std::next(it);
    for (auto it = events.begin(); it != events.end();) it = of_primary(it->second.ctx) ? events.erase(it) : std::next(it);
    for (auto& kv : mempools) {
      if (kv.second.shareable_fd >= 0) close(kv.second.shareable_fd);
    }
    mempools.clear();
    mempool_inodes.clear();
    graphs.clear();
    graph_nodes.clear();
    graph_execs.clear();
    user_objects.clear();
    dev_res_descs.clear();
    green_ctxs.clear();
    for (auto& kv : ext_mems) {
      if (kv.second.fd >= 0) close(kv.second.fd);
    }
    ext_mems.clear();
    for (auto& kv : ext_sems) {
      if (kv.second.fd >= 0) close(kv.second.fd);
    }
    ext_sems.clear();
    ext_sem_states.clear();
    cond_handles.clear();
    logical_endpoints.clear();
    reserved_le_ids.clear();
    for (const auto& kv : host_kernels) {
      auto kit = kernels.find(kv.second);
      if (kit != kernels.end()) {
        functions.erase(kit->second.func_handle);
        kernels.erase(kit);
      }
    }
    host_kernels.clear();
    link_states.clear();
    graph_mem_used_cur = 0;
    graph_mem_used_high = 0;
    graph_mem_reserved_cur = 0;
    graph_mem_reserved_high = 0;
    current_mempool = nullptr;
    default_stream_attrs = StreamRecord{};
    contexts.erase(primary_ctx_handle());
    primary_active = false;
    primary_flags = 0u;
  }

  void reset_everything_locked() {
    for (auto& kv : allocs) release_alloc_storage(kv.second);
    allocs.clear();
    for (const auto& kv : graph_memory) free(reinterpret_cast<void*>(kv.first));
    graph_memory.clear();
    host_regs.clear();
    streams.clear();
    events.clear();
    for (auto& kv : mempools) {
      if (kv.second.shareable_fd >= 0) close(kv.second.shareable_fd);
    }
    mempools.clear();
    mempool_inodes.clear();
    graphs.clear();
    graph_nodes.clear();
    graph_execs.clear();
    user_objects.clear();
    dev_res_descs.clear();
    green_ctxs.clear();
    for (auto& kv : ext_mems) {
      if (kv.second.fd >= 0) close(kv.second.fd);
    }
    ext_mems.clear();
    for (auto& kv : ext_sems) {
      if (kv.second.fd >= 0) close(kv.second.fd);
    }
    ext_sems.clear();
    ext_sem_states.clear();
    cond_handles.clear();
    logical_endpoints.clear();
    reserved_le_ids.clear();
    libraries.clear();
    modules.clear();
    kernels.clear();
    functions.clear();
    host_kernels.clear();
    link_states.clear();
    log_entries.clear();
    log_callbacks.clear();
    async_callbacks.clear();
    coredump_callbacks.clear();
    global_coredump = CoredumpConfig{};
    graph_mem_used_cur = 0;
    graph_mem_used_high = 0;
    graph_mem_reserved_cur = 0;
    graph_mem_reserved_high = 0;
    current_mempool = nullptr;
    default_stream_attrs = StreamRecord{};
    for (auto& kv : vmm_reservations) {
      if (kv.second.base && kv.second.size) munmap(reinterpret_cast<void*>(kv.second.base), kv.second.size);
    }
    vmm_mappings.clear();
    vmm_reservations.clear();
    for (auto& kv : vmm_handles) {
      if (kv.second.fd >= 0) close(kv.second.fd);
    }
    vmm_handles.clear();
    vmm_inodes.clear();
    contexts.clear();
    destroyed_contexts.clear();
    allocated_bytes = 0;
    driver_initialized = false;
    primary_active = false;
    primary_refcount = 0;
    runtime_holds_primary = false;
    primary_flags = 0u;
  }
};

static RuntimeState& state() {
  static RuntimeState s;
  return s;
}

static cudaError_t check_capture_sync_locked(RuntimeState& s, CUstream stream);
static cudaError_t check_default_stream_locked(RuntimeState& s, CUstream stream);
static cudaError_t check_capture_global_sync_locked(RuntimeState& s);
static cudaError_t check_capture_context_sync_locked(RuntimeState& s, CUcontext only = nullptr);
static StreamRecord* active_capture_stream_locked(RuntimeState& s, CUstream stream, cudaError_t* out_err);
static cudaError_t check_synchronous_copy_locked(RuntimeState& s);
static cudaError_t capture_record_memcpy1d_locked(RuntimeState& s, StreamRecord& sr, void* dst, const void* src,
                                                  size_t count, enum cudaMemcpyKind kind);
static cudaError_t capture_record_memcpy2d_locked(RuntimeState& s, StreamRecord& sr, void* dst, size_t dpitch,
                                                  const void* src, size_t spitch, size_t width, size_t height,
                                                  enum cudaMemcpyKind kind);
static cudaError_t capture_record_memcpy3d_rt_locked(RuntimeState& s, StreamRecord& sr, const struct cudaMemcpy3DParms* p);
static cudaError_t capture_record_memcpy3d_cu_locked(RuntimeState& s, StreamRecord& sr, const CUDA_MEMCPY3D* p);
static cudaError_t capture_record_memset_locked(RuntimeState& s, StreamRecord& sr, CUdeviceptr dst, size_t pitch,
                                                size_t width, size_t height, uint32_t value, unsigned int elem_bytes);
static cudaError_t capture_record_host_locked(RuntimeState& s, StreamRecord& sr, CUhostFn fn, void* userData,
                                              unsigned int syncMode);
static cudaError_t capture_record_event_record_locked(RuntimeState& s, StreamRecord& sr, CUevent ev, unsigned int flags);
static cudaError_t capture_record_event_wait_locked(RuntimeState& s, StreamRecord& sr, CUevent ev, unsigned int flags);
static cudaError_t capture_record_mem_alloc_locked(RuntimeState& s, StreamRecord& sr, void** out, size_t size,
                                                   CUmemoryPool pool);
static cudaError_t capture_record_mem_free_locked(RuntimeState& s, StreamRecord& sr, void* dptr);
static cudaError_t capture_record_batch_memop_locked(RuntimeState& s, StreamRecord& sr, unsigned int count,
                                                     const CUstreamBatchMemOpParams* params, unsigned int flags);
static CUresult exec_batch_memop_array_locked(unsigned int count, const CUstreamBatchMemOpParams* paramArray,
                                              unsigned int flags);

// Peer copies, prefetches and discards cannot be recorded. On GB10 they end the capture of the stream, before a look at the other arguments.
static bool capture_refuses(CUstream stream, cudaError_t* rc);
static cudaError_t check_capture_event_locked(RuntimeState& s, CUevent event);
static cudaError_t check_capture_event(CUevent event);

static cudaError_t capture_record_memset3d_locked(RuntimeState& s, StreamRecord& sr, const struct cudaPitchedPtr& to, int value,
                                                  const struct cudaExtent& e);
static cudaError_t capture_record_memset2d_cu_locked(RuntimeState& s, StreamRecord& sr, CUdeviceptr dst, size_t pitch, size_t width,
                                                     size_t height, uint32_t value, unsigned int elem_bytes);
static cudaError_t capture_record_memcpy2d_cu_locked(RuntimeState& s, StreamRecord& sr, const CUDA_MEMCPY2D* p);
static cudaError_t capture_record_value_locked(RuntimeState& s, StreamRecord& sr, CUstreamBatchMemOpType op, CUdeviceptr addr,
                                               cuuint64_t value, unsigned int flags);

static int64_t now_ns() {
  using namespace std::chrono;
  return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

// Host functions run inline on the caller, but another host thread may
// record or synchronize an event while the function is still in flight.
struct StreamIdentity {
  CUstream stream;
  CUcontext builtin_context;
  const ThreadState* per_thread;
};

static StreamIdentity stream_identity(CUstream stream) {
  if (!stream) stream = CU_STREAM_LEGACY;
  const bool builtin = stream == CU_STREAM_LEGACY || stream == CU_STREAM_PER_THREAD;
  return {stream, builtin ? g_tls.ctx_stack.back() : nullptr,
          stream == CU_STREAM_PER_THREAD ? &g_tls : nullptr};
}

struct ActiveHostWork {
  RuntimeState& runtime;
  const StreamIdentity identity;
  const std::shared_ptr<HostCompletion> completion = std::make_shared<HostCompletion>();

  // Constructed under the runtime lock before entering user code.
  ActiveHostWork(RuntimeState& s, CUstream stream) : runtime(s), identity(stream_identity(stream)) {
    s.active_host_work.push_back(this);
  }

  ~ActiveHostWork() {
    std::lock_guard<std::mutex> lock(runtime.mu);
    {
      std::lock_guard<std::mutex> done(completion->mu);
      completion->stamp = now_ns();
      completion->done = true;
    }
    completion->cv.notify_all();
    auto& active = runtime.active_host_work;
    active.erase(std::find(active.begin(), active.end(), this));
  }
};

static HostCompletions stream_prerequisites_locked(const RuntimeState& s, CUstream stream) {
  const auto id = stream_identity(stream);
  HostCompletions result;
  for (const auto* work : s.active_host_work) {
    const auto& other = work->identity;
    if (id.stream == other.stream && id.builtin_context == other.builtin_context &&
        id.per_thread == other.per_thread)
      result.push_back(work->completion);
  }
  return result;
}

static bool event_pending(const EventRecord& event) {
  for (const auto& work : event.prerequisites)
    if (std::lock_guard<std::mutex> lock(work->mu); !work->done) return true;
  return false;
}

static void wait_for_host_work(const HostCompletions& work) {
  for (const auto& completion : work) {
    std::unique_lock<std::mutex> lock(completion->mu);
    completion->cv.wait(lock, [&] { return completion->done; });
  }
}

static int64_t event_timestamp(const EventRecord& event) {
  auto stamp = event.timestamp_ns;
  for (const auto& work : event.prerequisites) {
    std::unique_lock<std::mutex> lock(work->mu);
    work->cv.wait(lock, [&] { return work->done; });
    stamp = std::max(stamp, work->stamp);
  }
  return stamp;
}

static void set_event_recording(EventRecord& event, HostCompletions work = {}) {
  event.recorded = true;
  event.prerequisites = std::move(work);
  if ((event.flags & CU_EVENT_DISABLE_TIMING) == 0) event.timestamp_ns = now_ns();
}

struct CallbackGuard {
  bool prev;
  CallbackGuard() : prev(g_tls.in_callback) { g_tls.in_callback = true; }
  ~CallbackGuard() { g_tls.in_callback = prev; }
};

static void append_log_entry(int level, const std::string& msg) {
  RuntimeState& s = state();
  std::vector<LogCallbackRecord> cbs;
  {
    std::lock_guard<std::mutex> llock(s.log_mu);
    LogEntry e;
    e.seq = s.next_log_seq++;
    e.level = level;
    e.msg = msg;
    if (s.log_entries.size() >= 1024u) s.log_entries.erase(s.log_entries.begin());
    s.log_entries.push_back(e);
    cbs.reserve(s.log_callbacks.size());
    for (const auto& kv : s.log_callbacks) cbs.push_back(kv.second);
  }
  if (!cbs.empty() && !g_tls.in_callback) {
    CallbackGuard guard;
    for (const auto& cb : cbs) {
      std::string copy = msg;
      if (cb.is_rt && cb.rt_fn) {
        cb.rt_fn(cb.ud, static_cast<cudaLogLevel>(level), copy.empty() ? const_cast<char*>("") : &copy[0], copy.size());
      } else if (!cb.is_rt && cb.cu_fn) {
        cb.cu_fn(cb.ud, static_cast<CUlogLevel>(level), copy.empty() ? const_cast<char*>("") : &copy[0], copy.size());
      }
    }
  }
}

static cudaError_t rt_ret(cudaError_t err) {
  if (err != cudaSuccess) {
    g_tls.last_error = err;
    append_log_entry(0, std::string("CUDA error: ") + cudaGetErrorName(err));
  }
  return err;
}

static int clamp_priority(int p) {
  if (p < kGreatestStreamPriority) return kGreatestStreamPriority;
  if (p > kLeastStreamPriority) return kLeastStreamPriority;
  return p;
}

static size_t align_up(size_t n, size_t a) {
  return n == 0 ? 0 : ((n + a - 1u) / a) * a;
}

static void* alloc_aligned(size_t alignment, size_t bytes) {
  const size_t actual = bytes == 0 ? 1u : bytes;
  void* ptr = nullptr;
  if (posix_memalign(&ptr, alignment, actual) != 0) return nullptr;
  return ptr;
}

static bool valid_memcpy_kind(enum cudaMemcpyKind kind) {
  return kind == cudaMemcpyHostToHost || kind == cudaMemcpyHostToDevice ||
         kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyDeviceToDevice ||
         kind == cudaMemcpyDefault;
}

enum class RangeUse { Read, Write };

static bool range_within_tracked_locked(const RuntimeState& s, uintptr_t addr, size_t bytes, RangeUse use) {
  if (bytes == 0) return true;
  if (addr + bytes < addr) return false;
  if (const AllocRecord* rec = s.find_alloc_locked(addr)) {
    const uintptr_t base = reinterpret_cast<uintptr_t>(rec->ptr);
    return (addr - base) + bytes <= rec->size;
  }
  if (const HostRegRecord* reg = s.find_host_reg_locked(addr)) {
    const uintptr_t base = reinterpret_cast<uintptr_t>(reg->ptr);
    return (addr - base) + bytes <= reg->size;
  }
  if (s.find_vmm_reservation_locked(addr, 1u)) {
    // A transfer may cross adjacent mappings. Each one has to allow the access, and a hole allows none.
    const unsigned need = use == RangeUse::Write ? CU_MEM_ACCESS_FLAGS_PROT_READWRITE : CU_MEM_ACCESS_FLAGS_PROT_READ;
    const uintptr_t end = addr + bytes;
    for (uintptr_t cur = addr; cur < end;) {
      const VmmMappingRecord* vm = s.find_vmm_mapping_locked(cur);
      if (!vm || (static_cast<unsigned>(vm->access) & need) != need) return false;
      cur = vm->base + vm->size;
    }
  }
  return true;
}

static cudaError_t exec_ext_sem_signal_locked(RuntimeState& s, const CUexternalSemaphore* sems,
                                              const CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS* params,
                                              unsigned int count);
static cudaError_t exec_ext_sem_wait_locked(RuntimeState& s, const CUexternalSemaphore* sems,
                                            const CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS* params,
                                            unsigned int count);

/* Whether the rows of a box lie in memory that is known. Its whole extent has to end in the allocation where it starts. Memory of others is
   not looked at. Offsets count modulo 2^64, as on GB10. If they pass it, each row has to be in an allocation, where GB10 would fault. */
static bool rows_in_memory_locked(const RuntimeState& s, uintptr_t base, size_t x, size_t width, size_t pitch, size_t y, size_t rows, size_t height,
                                  size_t z, size_t layers) {
  size_t before = 0, end = 0;  // rows before the last one, and the end of that one
  const bool passes = __builtin_add_overflow(z, layers - 1u, &before) || __builtin_mul_overflow(before, height, &before) ||
                      __builtin_add_overflow(before, y, &before) || __builtin_add_overflow(before, rows - 1u, &before) ||
                      __builtin_mul_overflow(before, pitch, &end) || __builtin_add_overflow(end, x, &end) || __builtin_add_overflow(end, width, &end);
  if (!passes) {
    const AllocRecord* rec = s.find_alloc_locked(base);
    return !rec || end <= rec->size - (base - reinterpret_cast<uintptr_t>(rec->ptr));
  }
  constexpr size_t kMostRows = size_t(1) << 20;
  if (rows > kMostRows || layers > kMostRows / rows) return false;
  for (size_t k = 0; k < layers; ++k) {
    for (size_t j = 0; j < rows; ++j) {
      const uintptr_t row = base + ((z + k) * height + y + j) * pitch + x;
      const AllocRecord* rec = s.find_alloc_locked(row);
      if (!rec || width > rec->size - (row - reinterpret_cast<uintptr_t>(rec->ptr))) return false;
    }
  }
  return true;
}

/* One side of a copy of the Runtime with something to copy. A single row can have pitch 0. A short pitch of more rows has an error of
   its own, and a row or layer that ends past its pitch or height does not. */
static cudaError_t copy_side_check(const void* ptr, const struct cudaPos& pos, size_t pitch, size_t height, const struct cudaExtent& e) {
  if (!ptr) return cudaErrorInvalidValue;
  if ((e.height > 1u || e.depth > 1u) && pitch < e.width) return cudaErrorInvalidPitchValue;
  if (e.depth > 1u && height < e.height) return cudaErrorInvalidPitchValue;
  if (pitch != 0 && (e.width > pitch || pos.x > pitch - e.width)) return cudaErrorInvalidValue;
  if (height != 0 && (e.height > height || pos.y > height - e.height)) return cudaErrorInvalidValue;
  return cudaSuccess;
}

static bool copy_side_in_memory_locked(const RuntimeState& s, const struct cudaPitchedPtr& m, const struct cudaPos& pos, const struct cudaExtent& e) {
  return rows_in_memory_locked(s, reinterpret_cast<uintptr_t>(m.ptr), pos.x, e.width, m.pitch ? m.pitch : pos.x + e.width, pos.y, e.height, m.ysize, pos.z,
                               e.depth);
}

/* cudaMemcpy2D looks at the pitches of more than one row before the kind and the pointers. */
static cudaError_t copy_2d_check(const void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height,
                                 enum cudaMemcpyKind kind) {
  if (width == 0 || height == 0) return cudaSuccess;
  if (height > 1u && (width > dpitch || width > spitch)) return cudaErrorInvalidPitchValue;
  if (!valid_memcpy_kind(kind)) return cudaErrorInvalidMemcpyDirection;
  const struct cudaPos start = {0, 0, 0};
  const struct cudaExtent e = {width, height, 1u};
  const cudaError_t from = copy_side_check(src, start, spitch, 0, e);
  return from != cudaSuccess ? from : copy_side_check(dst, start, dpitch, 0, e);
}

/* One side of a copy of the Driver with something to copy */
static bool cu_side_valid_locked(const RuntimeState& s, CUmemorytype type, CUarray array, const void* host, CUdeviceptr device, size_t x, size_t width,
                                 size_t pitch, size_t y, size_t rows, size_t height, size_t z, size_t layers) {
  if (type == CU_MEMORYTYPE_ARRAY) return array != nullptr;
  if (type != CU_MEMORYTYPE_HOST && type != CU_MEMORYTYPE_DEVICE && type != CU_MEMORYTYPE_UNIFIED) return false;
  const uintptr_t base = type == CU_MEMORYTYPE_HOST ? reinterpret_cast<uintptr_t>(host) : static_cast<uintptr_t>(device);
  size_t least_pitch = 0, least_height = 0;
  if (base == 0 || __builtin_add_overflow(x, width, &least_pitch) || __builtin_add_overflow(y, rows, &least_height)) return false;
  return rows_in_memory_locked(s, base, x, width, pitch ? pitch : least_pitch, y, rows, height ? height : least_height, z, layers);
}

static bool cu_copy_valid_locked(const RuntimeState& s, const CUDA_MEMCPY2D& p) {
  return cu_side_valid_locked(s, p.srcMemoryType, p.srcArray, p.srcHost, p.srcDevice, p.srcXInBytes, p.WidthInBytes, p.srcPitch, p.srcY, p.Height, 0, 0, 1u) &&
         cu_side_valid_locked(s, p.dstMemoryType, p.dstArray, p.dstHost, p.dstDevice, p.dstXInBytes, p.WidthInBytes, p.dstPitch, p.dstY, p.Height, 0, 0, 1u);
}

static bool cu_copy_valid_locked(const RuntimeState& s, const CUDA_MEMCPY3D& p) {
  return cu_side_valid_locked(s, p.srcMemoryType, p.srcArray, p.srcHost, p.srcDevice, p.srcXInBytes, p.WidthInBytes, p.srcPitch, p.srcY, p.Height, p.srcHeight,
                              p.srcZ, p.Depth) &&
         cu_side_valid_locked(s, p.dstMemoryType, p.dstArray, p.dstHost, p.dstDevice, p.dstXInBytes, p.WidthInBytes, p.dstPitch, p.dstY, p.Height, p.dstHeight,
                              p.dstZ, p.Depth);
}

static bool fd_inode_key(int fd, std::pair<uint64_t, uint64_t>* key_out) {
  if (fd < 0 || !key_out) return false;
  struct stat st;
  if (fstat(fd, &st) != 0) return false;
  *key_out = {static_cast<uint64_t>(st.st_dev), static_cast<uint64_t>(st.st_ino)};
  return true;
}

static cudaError_t do_alloc_locked(RuntimeState& s, void** out, size_t size, AllocKind kind, unsigned int flags, CUcontext ctx,
                                   CUmemoryPool pool = nullptr) {
  if (!out) return cudaErrorInvalidValue;
  *out = nullptr;  // also after a failure, as on GB10
  if (size == 0) return cudaSuccess;
  if (size > kDeviceTotalMem) return cudaErrorMemoryAllocation;
  bool use_shareable_mmap = false;
  if (pool) {
    auto pit = s.mempools.find(pool);
    if (pit != s.mempools.end() && pit->second.handle_types == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
      use_shareable_mmap = true;
    }
  }
  AllocRecord rec;
  void* p = nullptr;
  if (use_shareable_mmap) {
    const size_t ps = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const size_t map_len = align_up(size, ps > 0 ? ps : 4096u);
    const int fd = memfd_create("cuda_emu_pool_alloc", MFD_CLOEXEC);
    if (fd < 0) return cudaErrorOperatingSystem;
    if (ftruncate(fd, static_cast<off_t>(map_len)) != 0) {
      close(fd);
      return cudaErrorMemoryAllocation;
    }
    void* base = mmap(nullptr, map_len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) {
      close(fd);
      return cudaErrorMemoryAllocation;
    }
    p = base;
    rec.is_mmap = true;
    rec.mmap_base = base;
    rec.mmap_len = map_len;
    rec.mmap_fd = fd;
    rec.owns_fd = true;
  } else {
    const size_t alignment = (kind == AllocKind::HostPinned) ? kHostAllocAlignment : kDeviceAllocAlignment;
    p = alloc_aligned(alignment, size);
    if (!p) return cudaErrorMemoryAllocation;
  }
  rec.ptr = p;
  rec.size = size;
  rec.kind = kind;
  rec.device = g_tls.current_device;
  rec.flags = flags;
  rec.buffer_id = s.next_buffer_id++;
  rec.ctx = ctx;
  rec.pool = pool;
  if (const auto from = s.mempools.find(pool); from != s.mempools.end()) rec.pool_handle_types = from->second.handle_types;
  if (pool) {
    auto pit = s.mempools.find(pool);
    if (pit != s.mempools.end()) {
      pit->second.used_cur += size;
      if (pit->second.used_cur > pit->second.used_high) pit->second.used_high = pit->second.used_cur;
      if (pit->second.used_cur > pit->second.reserved_cur) pit->second.reserved_cur = pit->second.used_cur;
      if (pit->second.reserved_cur > pit->second.reserved_high) pit->second.reserved_high = pit->second.reserved_cur;
    }
  }
  s.allocs.emplace(reinterpret_cast<uintptr_t>(p), rec);
  s.allocated_bytes += size;
  *out = p;
  return cudaSuccess;
}

static void graph_mem_account_alloc_locked(RuntimeState& s, size_t bytes);
static void graph_mem_account_free_locked(RuntimeState& s, size_t bytes);

static cudaError_t graph_memory_reserve_locked(RuntimeState& s, size_t size, void** out) {
  if (size > kDeviceTotalMem) return cudaErrorMemoryAllocation;
  *out = alloc_aligned(kDeviceAllocAlignment, size);
  if (!*out) return cudaErrorMemoryAllocation;
  s.graph_memory.emplace(reinterpret_cast<uintptr_t>(*out), size);
  return cudaSuccess;
}

static bool graph_memory_live_locked(const RuntimeState& s, CUdeviceptr ptr) { return s.allocs.count(static_cast<uintptr_t>(ptr)) != 0; }

static void graph_memory_begin_locked(RuntimeState& s, CUdeviceptr ptr) {
  const uintptr_t addr = static_cast<uintptr_t>(ptr);
  AllocRecord rec;
  rec.ptr = reinterpret_cast<void*>(addr);
  rec.size = s.graph_memory.at(addr);
  rec.device = g_tls.current_device;
  rec.buffer_id = s.next_buffer_id++;
  rec.ctx = g_tls.ctx_stack.empty() ? s.primary_ctx_handle() : g_tls.ctx_stack.back();
  rec.is_graph_memory = true;
  s.allocated_bytes += rec.size;
  graph_mem_account_alloc_locked(s, rec.size);
  s.allocs.emplace(addr, rec);
}

// Give back storage that is no allocation now and that no node can make one again.
static void graph_memory_collect_locked(RuntimeState& s) {
  if (s.graph_memory.empty()) return;
  std::map<uintptr_t, bool> named;
  for (const auto& kv : s.graph_nodes) {
    if (kv.second.type == CU_GRAPH_NODE_TYPE_MEM_ALLOC) named[static_cast<uintptr_t>(kv.second.alloc_params.dptr)] = true;
  }
  for (auto it = s.graph_memory.begin(); it != s.graph_memory.end();) {
    if (named.count(it->first) || s.allocs.count(it->first)) {
      ++it;
    } else {
      free(reinterpret_cast<void*>(it->first));
      it = s.graph_memory.erase(it);
    }
  }
}

static cudaError_t do_free_locked(RuntimeState& s, void* ptr, bool host_only) {
  if (!ptr) return cudaSuccess;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  auto it = s.allocs.find(addr);
  if (it == s.allocs.end()) return cudaErrorInvalidValue;
  const bool is_host = (it->second.kind == AllocKind::HostPinned);
  if (host_only != is_host) return cudaErrorInvalidValue;
  if (!it->second.is_imported_pool_alias && !it->second.is_ext_mem_view) {
    if (it->second.pool) {
      auto pit = s.mempools.find(it->second.pool);
      if (pit != s.mempools.end()) {
        if (pit->second.used_cur >= it->second.size) pit->second.used_cur -= it->second.size;
        else pit->second.used_cur = 0;
      }
    }
    if (s.allocated_bytes >= it->second.size) s.allocated_bytes -= it->second.size;
  }
  const bool of_graph = it->second.is_graph_memory;
  if (of_graph) graph_mem_account_free_locked(s, it->second.size);
  s.release_alloc_storage(it->second);
  s.allocs.erase(it);
  if (of_graph) graph_memory_collect_locked(s);
  return cudaSuccess;
}

static void unload_context_modules_locked(RuntimeState& s, CUcontext context);

static bool memcpy_1d_allowed_locked(const RuntimeState& s, const void* dst, const void* src, size_t count) {
  return dst && src && range_within_tracked_locked(s, reinterpret_cast<uintptr_t>(dst), count, RangeUse::Write) &&
         range_within_tracked_locked(s, reinterpret_cast<uintptr_t>(src), count, RangeUse::Read);
}

static cudaError_t do_memcpy_1d_locked(const RuntimeState& s, void* dst, const void* src, size_t count) {
  if (count == 0) return cudaSuccess;
  if (!memcpy_1d_allowed_locked(s, dst, src, count)) return cudaErrorInvalidValue;
  memmove(dst, src, count);
  return cudaSuccess;
}

static cudaError_t do_memcpy_2d_locked(const RuntimeState& s, void* dst, size_t dpitch, const void* src, size_t spitch,
                                       size_t width, size_t height, bool pitch_err_code) {
  if (width == 0 || height == 0) return cudaSuccess;
  if (height > 1u && (width > dpitch || width > spitch)) return pitch_err_code ? cudaErrorInvalidPitchValue : cudaErrorInvalidValue;
  if (!dst || !src || !rows_in_memory_locked(s, reinterpret_cast<uintptr_t>(dst), 0, width, dpitch, 0, height, 0, 0, 1u) ||
      !rows_in_memory_locked(s, reinterpret_cast<uintptr_t>(src), 0, width, spitch, 0, height, 0, 0, 1u)) {
    return cudaErrorInvalidValue;
  }
  const size_t dspan = (height - 1u) * dpitch + width;
  const size_t sspan = (height - 1u) * spitch + width;
  if (!range_within_tracked_locked(s, reinterpret_cast<uintptr_t>(dst), dspan, RangeUse::Write) ||
      !range_within_tracked_locked(s, reinterpret_cast<uintptr_t>(src), sspan, RangeUse::Read)) {
    return cudaErrorInvalidValue;
  }
  uint8_t* d = static_cast<uint8_t*>(dst);
  const uint8_t* q = static_cast<const uint8_t*>(src);
  for (size_t y = 0; y < height; ++y) {
    memmove(d + y * dpitch, q + y * spitch, width);
  }
  return cudaSuccess;
}

static cudaError_t do_memset_2d_locked(const RuntimeState& s, void* dst, size_t pitch, int value, size_t width, size_t height) {
  if (width == 0 || height == 0) return cudaSuccess;
  if (height > 1u && width > pitch) return cudaErrorInvalidValue;  // a single row has no pitch
  if (!dst || !rows_in_memory_locked(s, reinterpret_cast<uintptr_t>(dst), 0, width, pitch, 0, height, 0, 0, 1u)) return cudaErrorInvalidValue;
  const size_t span = (height - 1u) * pitch + width;
  if (!range_within_tracked_locked(s, reinterpret_cast<uintptr_t>(dst), span, RangeUse::Write)) return cudaErrorInvalidValue;
  uint8_t* d = static_cast<uint8_t*>(dst);
  for (size_t y = 0; y < height; ++y) {
    memset(d + y * pitch, value & 0xFF, width);
  }
  return cudaSuccess;
}

/* The limits that a GB10 does not have, and those that it does not know. */
static cudaError_t check_limit_code(int limit) {
  if (limit == CU_LIMIT_DEV_RUNTIME_SYNC_DEPTH || limit == CU_LIMIT_CIG_SHMEM_FALLBACK_ENABLED) return cudaErrorUnsupportedLimit;
  return limit >= 0 && limit <= CU_LIMIT_CIG_ENABLED ? cudaSuccess : cudaErrorInvalidValue;
}

static cudaError_t get_limit_locked(const ContextRecord& ctx, int limit, size_t* out) {
  if (!out) return cudaErrorInvalidValue;
  const cudaError_t err = check_limit_code(limit);
  if (err == cudaSuccess) *out = ctx.limits[limit];
  return err;
}

static cudaError_t set_limit_locked(ContextRecord& ctx, int limit, size_t val) {
  const cudaError_t err = check_limit_code(limit);
  if (err != cudaSuccess) return err;
  const auto round_up = [](size_t v, size_t unit) { return (v + unit - 1) / unit * unit; };
  switch (limit) {
    case CU_LIMIT_STACK_SIZE: {
      /* The rounded size is what a query gives, but only if the call changes it. */
      const size_t rounded = round_up(val, 16u);
      if (rounded != ctx.configured_stack) val = ctx.configured_stack = rounded;
      break;
    }
    case CU_LIMIT_PRINTF_FIFO_SIZE: val = std::max<size_t>(round_up(val, 256u), 393216u); break;
    case CU_LIMIT_MALLOC_HEAP_SIZE: val = std::max<size_t>(round_up(val, 65536u), 4194304u); break;
    case CU_LIMIT_DEV_RUNTIME_PENDING_LAUNCH_COUNT: val = std::min<size_t>(std::max<size_t>(val, 32u), 599186u); break;
    case CU_LIMIT_MAX_L2_FETCH_GRANULARITY:
      if (val > 128u) return cudaErrorInvalidValue;
      break;
    case CU_LIMIT_PERSISTING_L2_CACHE_SIZE: val = round_up(val, 1572864u); break;
    default: return cudaErrorNotPermitted;  // for queries only
  }
  ctx.limits[limit] = val;
  return cudaSuccess;
}

/* One way to schedule at most. */
static bool valid_context_flags(unsigned int flags) {
  const unsigned int sched = flags & CU_CTX_SCHED_MASK;
  return (flags & ~static_cast<unsigned int>(CU_CTX_FLAGS_MASK)) == 0 && (sched & (sched - 1)) == 0;
}

/* The primary context always has MAP_HOST, and the state of the device never. */
static void set_primary_flags_locked(RuntimeState& s, unsigned int flags) {
  s.primary_flags = flags & ~static_cast<unsigned int>(CU_CTX_MAP_HOST);
  auto it = s.contexts.find(s.primary_ctx_handle());
  if (it == s.contexts.end()) return;
  it->second.flags = flags | CU_CTX_MAP_HOST;
  it->second.own_sync_memops = 0;
}

/* Of the flags that cuCtxSetFlags gives the primary context, only SYNC_MEMOPS shows here. */
static unsigned int primary_state_flags_locked(const RuntimeState& s) {
  const auto it = s.contexts.find(s.primary_ctx_handle());
  return s.primary_flags | (it == s.contexts.end() ? 0u : it->second.own_sync_memops);
}

static int lookup_gb10_attr(int attr, int* out) {
  for (size_t i = 0; i < sizeof(kGb10Attrs) / sizeof(kGb10Attrs[0]); ++i) {
    if (kGb10Attrs[i].code == attr) {
      *out = kGb10Attrs[i].value;
      return 0;
    }
  }
  return -1;
}

static cudaError_t lookup_pci_device(const char* id) {
  const char* const end = id + strlen(id);
  const char* field = id;
  unsigned int parts[3] = {};
  unsigned int count = 0;
  bool has_function = false;
  unsigned int function = 0;
  while (count < 3) {
    auto parsed = std::from_chars(field, end, parts[count], 16);
    if (parsed.ec == std::errc::invalid_argument) return cudaErrorInvalidValue;
    if (parsed.ec == std::errc::result_out_of_range) parts[count] = ~0u;
    ++count;
    if (parsed.ptr == end) break;
    if (*parsed.ptr == '.') {
      has_function = true;
      parsed = std::from_chars(parsed.ptr + 1, end, function, 16);
      if (parsed.ec == std::errc::invalid_argument || parsed.ptr != end) return cudaErrorInvalidValue;
      if (parsed.ec == std::errc::result_out_of_range) function = ~0u;
      break;
    }
    if (*parsed.ptr != ':' || count == 3) return cudaErrorInvalidValue;
    field = parsed.ptr + 1;
  }
  if (count < 2 || (count == 2 && !has_function)) return cudaErrorInvalidValue;

  // Omitted domain and function are zero. Match the single emulated GB10's PCI address.
  const unsigned int domain = count == 3 ? parts[0] : 0u;
  const unsigned int bus = parts[count - 2];
  const unsigned int device = parts[count - 1];
  return domain == 0xFu && bus == 1u && device == 0u && function == 0u
             ? cudaSuccess : cudaErrorInvalidDevice;
}

static cudaError_t copy_pci_bus_id(char* out, int length, int device) {
  if (!out || length <= 0) return cudaErrorInvalidValue;
  if (device < 0 || device >= kDeviceCount) return cudaErrorInvalidDevice;
  const size_t size = strlen(kDevicePciBusId);
  const size_t copied = std::min(static_cast<size_t>(length - 1), size);
  memcpy(out, kDevicePciBusId, copied);
  out[copied] = '\0';
  return copied == size ? cudaSuccess : cudaErrorInvalidValue;
}

static CUresult rt_to_cu(cudaError_t e) { return static_cast<CUresult>(static_cast<int>(e)); }

/* The primary context goes, and stays current where it was. References stay as well. */
static void destroy_primary_locked(RuntimeState& s) {
  unload_context_modules_locked(s, s.primary_ctx_handle());
  s.free_device_resources_locked();
}

/* An event belongs to the context that it was made in. */
static bool event_of_context_locked(const EventRecord& event, CUcontext ctx) {
  return !event.ctx || !ctx || event.ctx == ctx;
}
static bool event_of_stream_locked(const RuntimeState& s, const EventRecord& event, CUstream stream) {
  if (s.is_builtin_stream(stream)) return event_of_context_locked(event, g_tls.ctx_stack.empty() ? nullptr : g_tls.ctx_stack.back());
  return event_of_context_locked(event, s.streams.at(stream).ctx);
}

static bool cu_require_init_and_ctx(RuntimeState& s, ContextRecord** out_ctx, CUresult* out_err) {
  if (g_tls.in_callback) {
    *out_err = CUDA_ERROR_NOT_PERMITTED;
    return false;
  }
  if (!s.driver_initialized) {
    *out_err = CUDA_ERROR_NOT_INITIALIZED;
    return false;
  }
  ContextRecord* ctx = s.current_ctx_locked();
  if (!ctx) {
    *out_err = s.primary_is_current() ? CUDA_ERROR_CONTEXT_IS_DESTROYED : CUDA_ERROR_INVALID_CONTEXT;
    return false;
  }
  *out_ctx = ctx;
  return true;
}

/* A call that names a created stream or an event needs no current context on a GB10: it
   works in the context of that object, also while another context is current. Built-in
   streams still need a current context, and so does a handle the emulator does not know. */
static bool cu_require_init_and_object_ctx(RuntimeState& s, CUcontext owner, ContextRecord** out_ctx, CUcontext* out_handle,
                                           CUresult* out_err) {
  if (owner && !g_tls.in_callback && s.driver_initialized) {
    auto it = s.contexts.find(owner);
    if (it != s.contexts.end()) {
      *out_ctx = &it->second;
      if (out_handle) *out_handle = owner;
      return true;
    }
  }
  if (!cu_require_init_and_ctx(s, out_ctx, out_err)) return false;
  if (out_handle) *out_handle = g_tls.ctx_stack.back();
  return true;
}

static CUcontext cu_stream_owner_locked(const RuntimeState& s, CUstream h) {
  if (s.is_builtin_stream(h)) return nullptr;
  auto it = s.streams.find(h);
  return it == s.streams.end() ? nullptr : it->second.ctx;
}

static CUcontext cu_event_owner_locked(const RuntimeState& s, CUevent h) {
  auto it = h ? s.events.find(h) : s.events.end();
  return it == s.events.end() ? nullptr : it->second.ctx;
}

/* Memory is named by its address, so freeing it and reading its attributes need no current
   context on a GB10; an address it does not know still gives CUDA_ERROR_INVALID_VALUE. */
static bool cu_require_init(CUresult* out_err) {
  if (g_tls.in_callback) {
    *out_err = CUDA_ERROR_NOT_PERMITTED;
    return false;
  }
  if (!state().driver_initialized) {
    *out_err = CUDA_ERROR_NOT_INITIALIZED;
    return false;
  }
  return true;
}

/* A row has to end within a pitch that is given, and the rows of a layer within its height. */
static bool cu_box_fits(size_t x, size_t width, size_t pitch, size_t y, size_t rows, size_t height) {
  return (pitch == 0 || (width <= pitch && x <= pitch - width)) && (height == 0 || (rows <= height && y <= height - rows));
}

static const void* cu_src_ptr(CUmemorytype mt, const void* host, CUdeviceptr dev, size_t x, size_t y, size_t z, size_t pitch, size_t height) {
  const uint8_t* base = (mt == CU_MEMORYTYPE_HOST) ? static_cast<const uint8_t*>(host)
                                                   : reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(dev));
  if (!base) return nullptr;
  return base + z * height * pitch + y * pitch + x;
}

static void* cu_dst_ptr(CUmemorytype mt, void* host, CUdeviceptr dev, size_t x, size_t y, size_t z, size_t pitch, size_t height) {
  uint8_t* base = (mt == CU_MEMORYTYPE_HOST) ? static_cast<uint8_t*>(host)
                                             : reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(dev));
  if (!base) return nullptr;
  return base + z * height * pitch + y * pitch + x;
}

}  // namespace

/* ============================================================================================
 * Internal emu::rt interface (shared with Lane 13: Emu Runtime Launch & Devices)
 * ============================================================================================ */

namespace emu {
namespace rt {

cudaError_t record_error(cudaError_t err) { return rt_ret(err); }
cudaError_t peek_last_error() { return g_tls.last_error; }
cudaError_t take_last_error() {
  const cudaError_t e = g_tls.last_error;
  g_tls.last_error = cudaSuccess;
  return e;
}
void set_last_error(cudaError_t err) { g_tls.last_error = err; }

cudaError_t ensure_initialized() {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  return cudaSuccess;
}

int current_device() { return g_tls.current_device; }

cudaError_t validate_stream(cudaStream_t stream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  return s.valid_stream_locked(stream) ? cudaSuccess : cudaErrorInvalidResourceHandle;
}

cudaError_t device_attribute(int device, int attr, int* value) {
  if (!value) return cudaErrorInvalidValue;
  if (device < 0 || device >= kDeviceCount) return cudaErrorInvalidDevice;
  return lookup_gb10_attr(attr, value) == 0 ? cudaSuccess : cudaErrorInvalidValue;
}

const char* device_name(int device) { return (device >= 0 && device < kDeviceCount) ? kDeviceName : nullptr; }
size_t device_total_mem(int device) { return (device >= 0 && device < kDeviceCount) ? kDeviceTotalMem : 0u; }
const char* device_pci_bus_id(int device) { return (device >= 0 && device < kDeviceCount) ? kDevicePciBusId : nullptr; }
bool in_host_callback() { return g_tls.in_callback; }

void reset_all_for_test() {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  s.reset_everything_locked();
  g_tls.last_error = cudaSuccess;
  g_tls.current_device = 0;
  g_tls.ctx_stack.clear();
  g_tls.in_callback = false;
}

}  // namespace rt
}  // namespace emu

/* ============================================================================================
 * CUDA Runtime API core (cuda_runtime_api.h)
 * ============================================================================================ */

extern "C" {

const char* CUDARTAPI cudaGetErrorName(cudaError_t error) {
  const int code = static_cast<int>(error);
  for (size_t i = 0; i < sizeof(kRtErrors) / sizeof(kRtErrors[0]); ++i) {
    if (kRtErrors[i].code == code) return kRtErrors[i].name;
  }
  return "unrecognized error code";
}

const char* CUDARTAPI cudaGetErrorString(cudaError_t error) {
  const int code = static_cast<int>(error);
  for (size_t i = 0; i < sizeof(kRtErrors) / sizeof(kRtErrors[0]); ++i) {
    if (kRtErrors[i].code == code) return kRtErrors[i].desc;
  }
  return "unrecognized error code";
}

cudaError_t CUDARTAPI cudaGetDeviceCount(int* count) {
  if (!count) return rt_ret(cudaErrorInvalidValue);
  *count = kDeviceCount;
  return cudaSuccess;
}

// A GB10 answers device 0 for every non-null description, even one no device has, and also inside a host
// callback; a null output or description is cudaErrorInvalidValue and leaves the output alone (tests/runtime_choose_device).
cudaError_t CUDARTAPI cudaChooseDevice(int* device, const struct cudaDeviceProp* prop) {
  if (!device || !prop) return rt_ret(cudaErrorInvalidValue);
  *device = 0;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGetDevice(int* device) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!device) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  s.driver_initialized = true;
  *device = g_tls.current_device;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaSetDevice(int device) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (device < 0 || device >= kDeviceCount) return rt_ret(cudaErrorInvalidDevice);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  g_tls.current_device = device;
  s.driver_initialized = true;
  s.use_primary_for_runtime_locked();
  if (g_tls.ctx_stack.empty()) g_tls.ctx_stack.push_back(s.primary_ctx_handle());
  else g_tls.ctx_stack.back() = s.primary_ctx_handle();
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaInitDevice(int device, unsigned int deviceFlags, unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (device < 0 || device >= kDeviceCount) return rt_ret(cudaErrorInvalidDevice);
  const bool use_flags = (flags & cudaInitDeviceFlagsAreValid) != 0;
  if (use_flags && !valid_context_flags(deviceFlags)) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  g_tls.current_device = device;
  s.driver_initialized = true;
  (void)s.ensure_primary_locked();  // active, but not current
  if (use_flags) set_primary_flags_locked(s, deviceFlags);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceSynchronize(void) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  return rt_ret(check_capture_context_sync_locked(s));
}

cudaError_t CUDARTAPI cudaDeviceReset(void) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.primary_is_current() || !s.primary_active) return cudaSuccess;  // as on a GB10, also beside another context
  if (s.runtime_holds_primary && s.primary_refcount > 0) --s.primary_refcount;
  s.runtime_holds_primary = false;
  destroy_primary_locked(s);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaSetDeviceFlags(unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!valid_context_flags(flags)) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const ContextRecord* ctx = s.current_ctx_locked();
  if (ctx && !ctx->is_primary) return rt_ret(cudaErrorIncompatibleDriverContext);
  set_primary_flags_locked(s, flags);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGetDeviceFlags(unsigned int* flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!flags) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  s.driver_initialized = true;
  const ContextRecord* ctx = s.current_ctx_locked();
  *flags = ctx ? ctx->flags : primary_state_flags_locked(s) | CU_CTX_MAP_HOST;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceGetStreamPriorityRange(int* leastPriority, int* greatestPriority) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (leastPriority) *leastPriority = kLeastStreamPriority;
  if (greatestPriority) *greatestPriority = kGreatestStreamPriority;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceGetLimit(size_t* pValue, enum cudaLimit limit) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord& ctx = s.ensure_rt_ctx_locked();
  return rt_ret(get_limit_locked(ctx, static_cast<int>(limit), pValue));
}

cudaError_t CUDARTAPI cudaDeviceSetLimit(enum cudaLimit limit, size_t value) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord& ctx = s.ensure_rt_ctx_locked();
  return rt_ret(set_limit_locked(ctx, static_cast<int>(limit), value));
}

cudaError_t CUDARTAPI cudaDeviceGetCacheConfig(enum cudaFuncCache* pCacheConfig) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!pCacheConfig) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord& ctx = s.ensure_rt_ctx_locked();
  *pCacheConfig = ctx.cache_cfg;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceSetCacheConfig(enum cudaFuncCache cacheConfig) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (cacheConfig < cudaFuncCachePreferNone || cacheConfig > cudaFuncCachePreferEqual) {
    return rt_ret(cudaErrorInvalidValue);
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord& ctx = s.ensure_rt_ctx_locked();
  ctx.cache_cfg = cacheConfig;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceGetSharedMemConfig(enum cudaSharedMemConfig* pConfig) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!pConfig) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord& ctx = s.ensure_rt_ctx_locked();
  *pConfig = ctx.smem_cfg;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceSetSharedMemConfig(enum cudaSharedMemConfig config) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (config < cudaSharedMemBankSizeDefault || config > cudaSharedMemBankSizeEightByte) {
    return rt_ret(cudaErrorInvalidValue);
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord& ctx = s.ensure_rt_ctx_locked();
  /* GB10 (sm_121a) has a fixed 4-byte shared-memory bank width. */
  ctx.smem_cfg = cudaSharedMemBankSizeFourByte;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaRuntimeGetVersion(int* runtimeVersion) {
  if (!runtimeVersion) return rt_ret(cudaErrorInvalidValue);
  *runtimeVersion = kRuntimeVersion;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDriverGetVersion(int* driverVersion) {
  if (!driverVersion) return rt_ret(cudaErrorInvalidValue);
  *driverVersion = kDriverVersion;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceCanAccessPeer(int* canAccessPeer, int device, int peerDevice) {
  if (!canAccessPeer) return rt_ret(cudaErrorInvalidValue);
  if (device < 0 || device >= kDeviceCount || peerDevice < 0 || peerDevice >= kDeviceCount) {
    return rt_ret(cudaErrorInvalidDevice);
  }
  *canAccessPeer = 0;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceGetPCIBusId(char* pciBusId, int len, int device) {
  return rt_ret(copy_pci_bus_id(pciBusId, len, device));
}

cudaError_t CUDARTAPI cudaDeviceGetByPCIBusId(int* device, const char* pciBusId) {
  if (!device || !pciBusId) return rt_ret(cudaErrorInvalidValue);
  const cudaError_t result = lookup_pci_device(pciBusId);
  if (result != cudaSuccess) return rt_ret(result);
  *device = 0;
  return cudaSuccess;
}

/* ---- Runtime Streams & Host Callbacks ----------------------------------------------------- */

cudaError_t CUDARTAPI cudaStreamCreateWithPriority(cudaStream_t* pStream, unsigned int flags, int priority) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!pStream) return rt_ret(cudaErrorInvalidValue);
  if ((flags & ~cudaStreamNonBlocking) != 0) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  const CUstream h = reinterpret_cast<CUstream>(static_cast<uintptr_t>(s.next_stream_handle));
  s.next_stream_handle += 8u;
  StreamRecord rec;
  rec.id = s.next_stream_id++;
  rec.flags = flags;
  rec.priority = clamp_priority(priority);
  rec.device = g_tls.current_device;
  rec.ctx = g_tls.ctx_stack.back();
  s.streams.emplace(h, rec);
  *pStream = h;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamCreateWithFlags(cudaStream_t* pStream, unsigned int flags) {
  return cudaStreamCreateWithPriority(pStream, flags, 0);
}

cudaError_t CUDARTAPI cudaStreamCreate(cudaStream_t* pStream) {
  return cudaStreamCreateWithPriority(pStream, cudaStreamDefault, 0);
}

cudaError_t CUDARTAPI cudaStreamDestroy(cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (s.is_builtin_stream(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  auto it = s.streams.find(stream);
  if (it == s.streams.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  s.streams.erase(it);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::unique_lock<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  const auto capture = check_capture_sync_locked(s, stream);
  if (capture != cudaSuccess) return rt_ret(capture);
  const auto work = stream_prerequisites_locked(s, stream);
  lock.unlock();
  wait_for_host_work(work);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamQuery(cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  return rt_ret(check_capture_sync_locked(s, stream));
}

cudaError_t CUDARTAPI cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (flags != cudaEventWaitDefault && flags != cudaEventWaitExternal) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  auto eit = event ? s.events.find(event) : s.events.end();
  if (eit == s.events.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  const cudaError_t implicit = check_default_stream_locked(s, stream);
  if (implicit != cudaSuccess) return rt_ret(implicit);
  auto sit = s.streams.find(stream);
  if (sit != s.streams.end() &&
      (sit->second.capture_status != cudaStreamCaptureStatusNone || eit->second.captured_id != 0)) {
    return rt_ret(capture_record_event_wait_locked(s, sit->second, event, flags));
  }
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamGetFlags(cudaStream_t hStream, unsigned int* flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!flags) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (s.is_builtin_stream(hStream)) {
    *flags = cudaStreamDefault;
    return cudaSuccess;
  }
  auto it = s.streams.find(hStream);
  if (it == s.streams.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  *flags = it->second.flags;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamGetPriority(cudaStream_t hStream, int* priority) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!priority) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (s.is_builtin_stream(hStream)) {
    *priority = 0;
    return cudaSuccess;
  }
  auto it = s.streams.find(hStream);
  if (it == s.streams.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  *priority = it->second.priority;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamGetId(cudaStream_t hStream, unsigned long long* streamId) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!streamId) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (hStream == nullptr) {
    *streamId = 7ull;
    return cudaSuccess;
  }
  if (hStream == cudaStreamLegacy) {
    *streamId = 8ull;
    return cudaSuccess;
  }
  if (hStream == cudaStreamPerThread) {
    *streamId = 9ull;
    return cudaSuccess;
  }
  auto it = s.streams.find(hStream);
  if (it == s.streams.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  *streamId = static_cast<unsigned long long>(it->second.id);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamGetDevice(cudaStream_t hStream, int* device) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!device) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (s.is_builtin_stream(hStream)) {
    *device = g_tls.current_device;
    return cudaSuccess;
  }
  auto it = s.streams.find(hStream);
  if (it == s.streams.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  *device = it->second.device;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamAddCallback(cudaStream_t stream, cudaStreamCallback_t callback, void* userData, unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!callback || flags != 0) return rt_ret(cudaErrorInvalidValue);
  std::unique_ptr<ActiveHostWork> work;
  {
    RuntimeState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    (void)s.ensure_rt_ctx_locked();
    const cudaError_t implicit = check_default_stream_locked(s, stream);
    if (implicit != cudaSuccess) return rt_ret(implicit);
    if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
    work = std::make_unique<ActiveHostWork>(s, stream);
  }
  CallbackGuard guard;
  callback(stream, cudaSuccess, userData);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaLaunchHostFunc(cudaStream_t stream, cudaHostFn_t fn, void* userData) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!fn) return rt_ret(cudaErrorInvalidValue);
  std::unique_ptr<ActiveHostWork> work;
  {
    RuntimeState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    (void)s.ensure_rt_ctx_locked();
    if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
    cudaError_t cerr = cudaSuccess;
    if (StreamRecord* cap = active_capture_stream_locked(s, stream, &cerr)) {
      return rt_ret(capture_record_host_locked(s, *cap, fn, userData, 0u));
    }
    if (cerr != cudaSuccess) return rt_ret(cerr);
    work = std::make_unique<ActiveHostWork>(s, stream);
  }
  CallbackGuard guard;
  fn(userData);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamIsCapturing(cudaStream_t stream, enum cudaStreamCaptureStatus* pCaptureStatus) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!pCaptureStatus) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  auto it = s.streams.find(stream);
  *pCaptureStatus = (it != s.streams.end()) ? it->second.capture_status : cudaStreamCaptureStatusNone;
  return cudaSuccess;
}

/* ---- Runtime Events ----------------------------------------------------------------------- */

cudaError_t CUDARTAPI cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!event) return rt_ret(cudaErrorInvalidValue);
  const unsigned int valid_mask = cudaEventBlockingSync | cudaEventDisableTiming | cudaEventInterprocess;
  if ((flags & ~valid_mask) != 0) return rt_ret(cudaErrorInvalidValue);
  if ((flags & cudaEventInterprocess) != 0 && (flags & cudaEventDisableTiming) == 0) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  const CUevent h = reinterpret_cast<CUevent>(static_cast<uintptr_t>(s.next_event_handle));
  s.next_event_handle += 8u;
  EventRecord rec;
  rec.flags = flags;
  rec.recorded = false;
  rec.timestamp_ns = 0;
  rec.device = g_tls.current_device;
  rec.ctx = g_tls.ctx_stack.back();
  s.events.emplace(h, rec);
  *event = h;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventCreate(cudaEvent_t* event) {
  return cudaEventCreateWithFlags(event, cudaEventDefault);
}

cudaError_t CUDARTAPI cudaEventDestroy(cudaEvent_t event) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!event) return rt_ret(cudaErrorInvalidResourceHandle);
  auto it = s.events.find(event);
  if (it == s.events.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  s.events.erase(it);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventRecordWithFlags(cudaEvent_t event, cudaStream_t stream, unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (flags != cudaEventRecordDefault && flags != cudaEventRecordExternal) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  if (!event) return rt_ret(cudaErrorInvalidResourceHandle);
  auto it = s.events.find(event);
  if (it == s.events.end() || !event_of_stream_locked(s, it->second, stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  cudaError_t cerr = cudaSuccess;
  if (StreamRecord* cap = active_capture_stream_locked(s, stream, &cerr)) {
    return rt_ret(capture_record_event_record_locked(s, *cap, event, flags));
  }
  if (cerr != cudaSuccess) return rt_ret(cerr);
  /* GB10 (sm_121a): cudaEventRecordExternal is only permitted during active stream capture. */
  if (flags == cudaEventRecordExternal) return rt_ret(cudaErrorIllegalState);
  it->second.captured_id = 0;
  it->second.captured_graph = nullptr;
  it->second.captured_deps.clear();
  it->second.captured_edge_data.clear();
  set_event_recording(it->second, stream_prerequisites_locked(s, stream));
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
  return cudaEventRecordWithFlags(event, stream, cudaEventRecordDefault);
}

cudaError_t CUDARTAPI cudaEventSynchronize(cudaEvent_t event) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  const cudaError_t refused = check_capture_event(event);
  if (refused != cudaSuccess) return rt_ret(refused);
  RuntimeState& s = state();
  std::unique_lock<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  const auto it = s.events.find(event);
  if (it == s.events.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  const auto earliest = it->second.prerequisites;
  lock.unlock();
  wait_for_host_work(earliest);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventQuery(cudaEvent_t event) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  const cudaError_t refused = check_capture_event(event);
  if (refused != cudaSuccess) return rt_ret(refused);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  const auto it = s.events.find(event);
  if (it == s.events.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  return event_pending(it->second) ? cudaErrorNotReady : cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!ms) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto is = start ? s.events.find(start) : s.events.end();
  auto ie = end ? s.events.find(end) : s.events.end();
  if (is == s.events.end() || ie == s.events.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  if (!event_of_context_locked(is->second, ie->second.ctx)) return rt_ret(cudaErrorInvalidResourceHandle);
  if (!is->second.recorded || !ie->second.recorded) return rt_ret(cudaErrorInvalidResourceHandle);
  if (((is->second.flags | ie->second.flags) & cudaEventDisableTiming) != 0) {
    return rt_ret(cudaErrorInvalidResourceHandle);
  }
  if (event_pending(is->second) || event_pending(ie->second)) return cudaErrorNotReady;
  *ms = static_cast<float>(static_cast<double>(event_timestamp(ie->second) - event_timestamp(is->second)) * 1e-6);
  return cudaSuccess;
}

/* ---- Runtime Memory Allocation, Copies, Memset, and Pointer Queries ----------------------- */

cudaError_t CUDARTAPI cudaMalloc(void** devPtr, size_t size) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const cudaError_t refused = size == 0 ? cudaSuccess : check_capture_global_sync_locked(s);
  if (refused != cudaSuccess) {
    if (devPtr) *devPtr = nullptr;
    return rt_ret(refused);
  }
  (void)s.ensure_rt_ctx_locked();
  return rt_ret(do_alloc_locked(s, devPtr, size, AllocKind::Device, 0u, g_tls.ctx_stack.back()));
}

cudaError_t CUDARTAPI cudaFree(void* devPtr) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const cudaError_t refused = check_capture_global_sync_locked(s);
  if (refused != cudaSuccess) return rt_ret(refused);
  (void)s.ensure_rt_ctx_locked();
  return rt_ret(do_free_locked(s, devPtr, false));
}

cudaError_t CUDARTAPI cudaHostAlloc(void** pHost, size_t size, unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  const unsigned int valid_mask = cudaHostAllocPortable | cudaHostAllocMapped | cudaHostAllocWriteCombined;
  if (pHost) *pHost = nullptr;
  if (size != 0 && (flags & ~valid_mask) != 0) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const cudaError_t refused = size == 0 ? cudaSuccess : check_capture_global_sync_locked(s);
  if (refused != cudaSuccess) {
    if (pHost) *pHost = nullptr;
    return rt_ret(refused);
  }
  (void)s.ensure_rt_ctx_locked();
  return rt_ret(do_alloc_locked(s, pHost, size, AllocKind::HostPinned, flags, g_tls.ctx_stack.back()));
}

cudaError_t CUDARTAPI cudaMallocHost(void** ptr, size_t size) {
  return cudaHostAlloc(ptr, size, cudaHostAllocDefault);
}

cudaError_t CUDARTAPI cudaFreeHost(void* ptr) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const cudaError_t refused = check_capture_global_sync_locked(s);
  if (refused != cudaSuccess) return rt_ret(refused);
  (void)s.ensure_rt_ctx_locked();
  return rt_ret(do_free_locked(s, ptr, true));
}

cudaError_t CUDARTAPI cudaMallocManaged(void** devPtr, size_t size, unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (devPtr) *devPtr = nullptr;
  if (size != 0 && flags != cudaMemAttachGlobal && flags != cudaMemAttachHost) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const cudaError_t refused = size == 0 ? cudaSuccess : check_capture_global_sync_locked(s);
  if (refused != cudaSuccess) {
    if (devPtr) *devPtr = nullptr;
    return rt_ret(refused);
  }
  (void)s.ensure_rt_ctx_locked();
  return rt_ret(do_alloc_locked(s, devPtr, size, AllocKind::Managed, flags, g_tls.ctx_stack.back()));
}

cudaError_t CUDARTAPI cudaMallocPitch(void** devPtr, size_t* pitch, size_t width, size_t height) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!devPtr || !pitch) return rt_ret(cudaErrorInvalidValue);
  if (width == 0 || height == 0) {
    *devPtr = nullptr;
    *pitch = 0u;
    return cudaSuccess;
  }
  /* GB10 counts the bytes modulo 2^64, refuses 0 of them, and gives the pitch back in any case. */
  const size_t p = align_up(width, kPitchAlignment);
  *devPtr = nullptr;
  *pitch = p;
  if (p * height == 0) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const cudaError_t refused = check_capture_global_sync_locked(s);
  if (refused != cudaSuccess) {
    *devPtr = nullptr;
    return rt_ret(refused);
  }
  (void)s.ensure_rt_ctx_locked();
  const cudaError_t err = do_alloc_locked(s, devPtr, p * height, AllocKind::Device, 0u, g_tls.ctx_stack.back());
  return rt_ret(err);
}

cudaError_t CUDARTAPI cudaMalloc3D(struct cudaPitchedPtr* pitchedDevPtr, struct cudaExtent extent) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!pitchedDevPtr) return rt_ret(cudaErrorInvalidValue);
  /* GB10 counts rows and bytes modulo 2^64. No rows are an empty allocation, and no bytes an error. */
  const size_t rows = extent.height * extent.depth;
  if (extent.width == 0 || rows == 0) {
    pitchedDevPtr->ptr = nullptr;
    pitchedDevPtr->pitch = 0;
    pitchedDevPtr->xsize = extent.width;
    pitchedDevPtr->ysize = extent.height;
    return cudaSuccess;
  }
  const size_t p = align_up(extent.width, kPitchAlignment);
  pitchedDevPtr->ptr = nullptr;
  pitchedDevPtr->pitch = p;
  if (p * rows == 0) return rt_ret(cudaErrorInvalidValue);
  void* ptr = nullptr;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const cudaError_t refused = check_capture_global_sync_locked(s);
  if (refused != cudaSuccess) {
    pitchedDevPtr->ptr = nullptr;
    return rt_ret(refused);
  }
  (void)s.ensure_rt_ctx_locked();
  const cudaError_t err = do_alloc_locked(s, &ptr, p * rows, AllocKind::Device, 0u, g_tls.ctx_stack.back());
  if (err != cudaSuccess) return rt_ret(err);
  pitchedDevPtr->ptr = ptr;
  pitchedDevPtr->xsize = extent.width;
  pitchedDevPtr->ysize = extent.height;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMallocAsync(void** devPtr, size_t size, cudaStream_t hStream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  (void)s.ensure_default_pool_locked();
  if (!s.valid_stream_locked(hStream)) return rt_ret(cudaErrorInvalidResourceHandle);
  cudaError_t cerr = cudaSuccess;
  if (StreamRecord* cap = active_capture_stream_locked(s, hStream, &cerr)) {
    return rt_ret(capture_record_mem_alloc_locked(s, *cap, devPtr, size, s.current_mempool));
  }
  if (cerr != cudaSuccess) return rt_ret(cerr);
  const cudaError_t refused = check_capture_global_sync_locked(s);
  if (refused != cudaSuccess) {
    if (devPtr) *devPtr = nullptr;
    return rt_ret(refused);
  }
  return rt_ret(do_alloc_locked(s, devPtr, size, AllocKind::Device, 0u, g_tls.ctx_stack.back(), s.current_mempool));
}

cudaError_t CUDARTAPI cudaFreeAsync(void* devPtr, cudaStream_t hStream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(hStream)) return rt_ret(cudaErrorInvalidResourceHandle);
  cudaError_t cerr = cudaSuccess;
  if (StreamRecord* cap = active_capture_stream_locked(s, hStream, &cerr)) {
    return rt_ret(capture_record_mem_free_locked(s, *cap, devPtr));
  }
  if (cerr != cudaSuccess) return rt_ret(cerr);
  const cudaError_t refused = check_capture_global_sync_locked(s);
  if (refused != cudaSuccess) return rt_ret(refused);
  return rt_ret(do_free_locked(s, devPtr, false));
}

cudaError_t CUDARTAPI cudaHostRegister(void* ptr, size_t size, unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  const unsigned int valid_mask = cudaHostRegisterPortable | cudaHostRegisterMapped | cudaHostRegisterIoMemory | cudaHostRegisterReadOnly;
  if (!ptr || size == 0 || (flags & ~valid_mask) != 0) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  if (s.overlaps_cuda_memory_locked(addr, size)) return rt_ret(cudaErrorInvalidValue);
  if (s.host_reg_overlaps_locked(addr, size)) return rt_ret(cudaErrorHostMemoryAlreadyRegistered);
  s.host_regs.emplace(addr, HostRegRecord{ptr, size, flags, 0u, s.next_buffer_id++});
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaHostUnregister(void* ptr) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!ptr) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto it = s.host_regs.find(reinterpret_cast<uintptr_t>(ptr));
  if (it == s.host_regs.end()) return rt_ret(s.unregister_error_locked(reinterpret_cast<uintptr_t>(ptr)));
  s.host_regs.erase(it);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaHostGetDevicePointer(void** pDevice, void* pHost, unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!pDevice || !pHost || flags != 0) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  uintptr_t q = 0;
  const cudaError_t r = s.host_device_pointer_locked(pHost, &q);
  *pDevice = reinterpret_cast<void*>(q);
  return rt_ret(r);
}

cudaError_t CUDARTAPI cudaHostGetFlags(unsigned int* pFlags, void* pHost) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!pFlags || !pHost) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  const uintptr_t addr = reinterpret_cast<uintptr_t>(pHost);
  unsigned int flags = 0u;
  if (!s.host_flags_locked(addr, &flags)) return rt_ret(cudaErrorInvalidValue);
  /* GB10 (GPU gate 2518): the runtime keeps cudaHostAllocPortable of pinned allocations, which cuMemHostGetFlags leaves out. */
  const AllocRecord* rec = s.find_alloc_locked(addr);
  if (rec && rec->kind == AllocKind::HostPinned) flags |= rec->flags & static_cast<unsigned int>(cudaHostAllocPortable);
  *pFlags = flags;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemGetInfo(size_t* free_bytes, size_t* total_bytes) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  const size_t free_est = (kDeviceTotalMem > s.allocated_bytes) ? (kDeviceTotalMem - s.allocated_bytes) : 0u;
  if (free_bytes) *free_bytes = free_est;
  if (total_bytes) *total_bytes = kDeviceTotalMem;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaPointerGetAttributes(struct cudaPointerAttributes* attributes, const void* ptr) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!attributes) return rt_ret(cudaErrorInvalidValue);
  memset(attributes, 0, sizeof(*attributes));
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!ptr) {
    attributes->type = cudaMemoryTypeUnregistered;
    attributes->device = -1;
    attributes->devicePointer = nullptr;
    attributes->hostPointer = nullptr;
    return cudaSuccess;
  }
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  void* mut = const_cast<void*>(ptr);
  if (const AllocRecord* rec = s.find_alloc_locked(addr)) {
    attributes->device = rec->device;
    if (rec->kind == AllocKind::Device) {
      attributes->type = cudaMemoryTypeDevice;
      attributes->devicePointer = mut;
      attributes->hostPointer = nullptr;
    } else if (rec->kind == AllocKind::Managed) {
      attributes->type = cudaMemoryTypeManaged;
      attributes->devicePointer = mut;
      attributes->hostPointer = mut;
    } else {
      attributes->type = cudaMemoryTypeHost;
      attributes->devicePointer = mut;
      attributes->hostPointer = mut;
    }
    return cudaSuccess;
  }
  if (s.find_host_reg_locked(addr) != nullptr) {
    attributes->type = cudaMemoryTypeHost;
    attributes->device = g_tls.current_device;
    attributes->devicePointer = mut;
    attributes->hostPointer = mut;
    return cudaSuccess;
  }
  if (const VmmMappingRecord* vm = s.find_vmm_mapping_locked(addr)) {
    attributes->type = cudaMemoryTypeDevice;
    attributes->device = 0;
    attributes->devicePointer = vm->access == CU_MEM_ACCESS_FLAGS_PROT_NONE ? nullptr : mut;
    attributes->hostPointer = nullptr;
    return cudaSuccess;
  }
  /* GB10 UMA unregistered pageable pointer: type=Unregistered, device=-1, both pointers=ptr. */
  attributes->type = cudaMemoryTypeUnregistered;
  attributes->device = -1;
  attributes->devicePointer = mut;
  attributes->hostPointer = mut;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemcpy(void* dst, const void* src, size_t count, enum cudaMemcpyKind kind) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (count != 0 && !valid_memcpy_kind(kind)) return rt_ret(cudaErrorInvalidMemcpyDirection);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const bool some = count != 0;
  const cudaError_t refused = some ? check_synchronous_copy_locked(s) : cudaSuccess;
  if (refused != cudaSuccess) return rt_ret(refused);
  (void)s.ensure_rt_ctx_locked();
  return rt_ret(do_memcpy_1d_locked(s, dst, src, count));
}

cudaError_t CUDARTAPI cudaMemcpyAsync(void* dst, const void* src, size_t count, enum cudaMemcpyKind kind, cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (count != 0 && !valid_memcpy_kind(kind)) return rt_ret(cudaErrorInvalidMemcpyDirection);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  cudaError_t cerr = cudaSuccess;
  if (StreamRecord* cap = active_capture_stream_locked(s, stream, &cerr)) {
    return rt_ret(capture_record_memcpy1d_locked(s, *cap, dst, src, count, kind));
  }
  if (cerr != cudaSuccess) return rt_ret(cerr);
  return rt_ret(do_memcpy_1d_locked(s, dst, src, count));
}

cudaError_t CUDARTAPI cudaMemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, enum cudaMemcpyKind kind) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const bool some = width != 0 && height != 0;
  const cudaError_t refused = some ? check_synchronous_copy_locked(s) : cudaSuccess;
  if (refused != cudaSuccess) return rt_ret(refused);
  (void)s.ensure_rt_ctx_locked();
  const cudaError_t bad = copy_2d_check(dst, dpitch, src, spitch, width, height, kind);
  if (bad != cudaSuccess) return rt_ret(bad);
  return rt_ret(do_memcpy_2d_locked(s, dst, dpitch, src, spitch, width, height, true));
}

cudaError_t CUDARTAPI cudaMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, enum cudaMemcpyKind kind, cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  const cudaError_t bad = copy_2d_check(dst, dpitch, src, spitch, width, height, kind);
  if (bad != cudaSuccess) return rt_ret(bad);
  cudaError_t cerr = cudaSuccess;
  if (StreamRecord* cap = active_capture_stream_locked(s, stream, &cerr)) {
    return rt_ret(capture_record_memcpy2d_locked(s, *cap, dst, dpitch, src, spitch, width, height, kind));
  }
  if (cerr != cudaSuccess) return rt_ret(cerr);
  return rt_ret(do_memcpy_2d_locked(s, dst, dpitch, src, spitch, width, height, true));
}

static bool is_device_mem_ptr_locked(const RuntimeState& s, const void* ptr) {
  if (!ptr) return false;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  if (const AllocRecord* rec = s.find_alloc_locked(addr)) {
    return rec->kind == AllocKind::Device;
  }
  return s.find_vmm_mapping_locked(addr) != nullptr;
}

static cudaError_t do_memcpy_3d_rt_locked(const RuntimeState& s, const struct cudaMemcpy3DParms* p) {
  if (!p) return cudaErrorInvalidValue;
  const bool empty = p->extent.width == 0 || p->extent.height == 0 || p->extent.depth == 0;
  if (empty && !p->srcArray && !p->dstArray) return cudaSuccess;
  if (!valid_memcpy_kind(p->kind)) return cudaErrorInvalidMemcpyDirection;
  if (p->srcArray != nullptr || p->dstArray != nullptr) {
    struct cudaMemcpy3DParms adj = *p;
    if ((p->srcArray != nullptr) != (p->dstArray != nullptr)) {
      const void* mem_ptr = p->srcArray ? p->dstPtr.ptr : p->srcPtr.ptr;
      const bool dev_side = is_device_mem_ptr_locked(s, mem_ptr);
      adj.kind = dev_side ? cudaMemcpyDeviceToDevice
                          : (p->srcArray ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice);
    }
    return emu::copy_with_arrays(&adj);
  }
  const cudaError_t from = copy_side_check(p->srcPtr.ptr, p->srcPos, p->srcPtr.pitch, p->srcPtr.ysize, p->extent);
  if (from != cudaSuccess) return from;
  const cudaError_t to = copy_side_check(p->dstPtr.ptr, p->dstPos, p->dstPtr.pitch, p->dstPtr.ysize, p->extent);
  if (to != cudaSuccess) return to;
  if (!copy_side_in_memory_locked(s, p->srcPtr, p->srcPos, p->extent) || !copy_side_in_memory_locked(s, p->dstPtr, p->dstPos, p->extent)) {
    return cudaErrorInvalidValue;
  }
  struct cudaMemcpy3DParms with_pitch = *p;
  if (with_pitch.srcPtr.pitch == 0) with_pitch.srcPtr.pitch = p->srcPos.x + p->extent.width;
  if (with_pitch.dstPtr.pitch == 0) with_pitch.dstPtr.pitch = p->dstPos.x + p->extent.width;
  p = &with_pitch;
  const size_t s_slice = p->srcPtr.pitch * p->srcPtr.ysize;
  const size_t d_slice = p->dstPtr.pitch * p->dstPtr.ysize;
  const uint8_t* src_base = static_cast<const uint8_t*>(p->srcPtr.ptr);
  uint8_t* dst_base = static_cast<uint8_t*>(p->dstPtr.ptr);
  // Check every row before the first one moves: a refused copy leaves the destination as it was.
  for (const bool move : {false, true}) {
    for (size_t z = 0; z < p->extent.depth; ++z) {
      for (size_t y = 0; y < p->extent.height; ++y) {
        const uint8_t* sp = src_base + (p->srcPos.z + z) * s_slice + (p->srcPos.y + y) * p->srcPtr.pitch + p->srcPos.x;
        uint8_t* dp = dst_base + (p->dstPos.z + z) * d_slice + (p->dstPos.y + y) * p->dstPtr.pitch + p->dstPos.x;
        if (!range_within_tracked_locked(s, reinterpret_cast<uintptr_t>(dp), p->extent.width, RangeUse::Write) ||
            !range_within_tracked_locked(s, reinterpret_cast<uintptr_t>(sp), p->extent.width, RangeUse::Read)) {
          return cudaErrorInvalidValue;
        }
        if (move) memmove(dp, sp, p->extent.width);
      }
    }
  }
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemcpy3D(const struct cudaMemcpy3DParms* p) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const bool some = p && p->extent.width != 0 && p->extent.height != 0 && p->extent.depth != 0;
  const cudaError_t refused = some ? check_synchronous_copy_locked(s) : cudaSuccess;
  if (refused != cudaSuccess) return rt_ret(refused);
  (void)s.ensure_rt_ctx_locked();
  return rt_ret(do_memcpy_3d_rt_locked(s, p));
}

cudaError_t CUDARTAPI cudaMemcpy3DAsync(const struct cudaMemcpy3DParms* p, cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  cudaError_t cerr = cudaSuccess;
  if (StreamRecord* cap = active_capture_stream_locked(s, stream, &cerr)) {
    return rt_ret(capture_record_memcpy3d_rt_locked(s, *cap, p));
  }
  if (cerr != cudaSuccess) return rt_ret(cerr);
  return rt_ret(do_memcpy_3d_rt_locked(s, p));
}

cudaError_t CUDARTAPI cudaMemset(void* devPtr, int value, size_t count) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const bool some = count != 0;
  const cudaError_t refused = some ? check_synchronous_copy_locked(s) : cudaSuccess;
  if (refused != cudaSuccess) return rt_ret(refused);
  (void)s.ensure_rt_ctx_locked();
  if (count == 0) return cudaSuccess;
  if (!devPtr || !range_within_tracked_locked(s, reinterpret_cast<uintptr_t>(devPtr), count, RangeUse::Write)) return rt_ret(cudaErrorInvalidValue);
  memset(devPtr, value & 0xFF, count);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemsetAsync(void* devPtr, int value, size_t count, cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  cudaError_t cerr = cudaSuccess;
  if (StreamRecord* cap = active_capture_stream_locked(s, stream, &cerr)) {
    return rt_ret(capture_record_memset_locked(s, *cap, static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(devPtr)),
                                               count, count, 1u, static_cast<uint32_t>(value & 0xFF), 1u));
  }
  if (cerr != cudaSuccess) return rt_ret(cerr);
  if (count == 0) return cudaSuccess;
  if (!devPtr || !range_within_tracked_locked(s, reinterpret_cast<uintptr_t>(devPtr), count, RangeUse::Write)) return rt_ret(cudaErrorInvalidValue);
  memset(devPtr, value & 0xFF, count);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemset2D(void* devPtr, size_t pitch, int value, size_t width, size_t height) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const bool some = width != 0 && height != 0;
  const cudaError_t refused = some ? check_synchronous_copy_locked(s) : cudaSuccess;
  if (refused != cudaSuccess) return rt_ret(refused);
  (void)s.ensure_rt_ctx_locked();
  return rt_ret(do_memset_2d_locked(s, devPtr, pitch, value, width, height));
}

cudaError_t CUDARTAPI cudaMemset2DAsync(void* devPtr, size_t pitch, int value, size_t width, size_t height, cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  cudaError_t cerr = cudaSuccess;
  if (StreamRecord* cap = active_capture_stream_locked(s, stream, &cerr)) {
    return rt_ret(capture_record_memset_locked(s, *cap, static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(devPtr)),
                                               pitch, width, height, static_cast<uint32_t>(value & 0xFF), 1u));
  }
  if (cerr != cudaSuccess) return rt_ret(cerr);
  return rt_ret(do_memset_2d_locked(s, devPtr, pitch, value, width, height));
}

static cudaError_t do_memset_3d_locked(const RuntimeState& s, struct cudaPitchedPtr pp, int value, struct cudaExtent ext) {
  if (ext.width == 0 || ext.height == 0 || ext.depth == 0) return cudaSuccess;
  if (ext.height > pp.ysize || ((ext.height > 1u || ext.depth > 1u) && ext.width > pp.pitch)) return cudaErrorInvalidValue;
  if (!pp.ptr || !rows_in_memory_locked(s, reinterpret_cast<uintptr_t>(pp.ptr), 0, ext.width, pp.pitch, 0, ext.height, pp.ysize, 0, ext.depth)) {
    return cudaErrorInvalidValue;
  }
  const size_t slice = pp.pitch * pp.ysize;
  uint8_t* base = static_cast<uint8_t*>(pp.ptr);
  // Check every row before the first one moves: a refused set leaves the destination as it was.
  for (const bool move : {false, true}) {
    for (size_t z = 0; z < ext.depth; ++z) {
      for (size_t y = 0; y < ext.height; ++y) {
        uint8_t* row = base + z * slice + y * pp.pitch;
        if (!range_within_tracked_locked(s, reinterpret_cast<uintptr_t>(row), ext.width, RangeUse::Write)) return cudaErrorInvalidValue;
        if (move) memset(row, value & 0xFF, ext.width);
      }
    }
  }
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemset3D(struct cudaPitchedPtr pitchedDevPtr, int value, struct cudaExtent extent) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const bool some = extent.width != 0 && extent.height != 0 && extent.depth != 0;
  const cudaError_t refused = some ? check_synchronous_copy_locked(s) : cudaSuccess;
  if (refused != cudaSuccess) return rt_ret(refused);
  (void)s.ensure_rt_ctx_locked();
  return rt_ret(do_memset_3d_locked(s, pitchedDevPtr, value, extent));
}

cudaError_t CUDARTAPI cudaMemset3DAsync(struct cudaPitchedPtr pitchedDevPtr, int value, struct cudaExtent extent, cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  cudaError_t cerr = cudaSuccess;
  if (StreamRecord* cap = active_capture_stream_locked(s, stream, &cerr)) return rt_ret(capture_record_memset3d_locked(s, *cap, pitchedDevPtr, value, extent));
  if (cerr != cudaSuccess) return rt_ret(cerr);
  return rt_ret(do_memset_3d_locked(s, pitchedDevPtr, value, extent));
}

constexpr size_t kAdvicePage = 4096;

/* A GB10 has one NUMA node of the host, 0. */
static bool valid_memory_location(int type, int id) {
  return type == cudaMemLocationTypeHost || type == cudaMemLocationTypeHostNumaCurrent ||
         (type == cudaMemLocationTypeDevice && id >= 0 && id < kDeviceCount) ||
         (type == cudaMemLocationTypeHostNuma && id == 0);
}

/* Advice, prefetches and range queries take managed memory, within one allocation, and pageable memory, for which
   nothing is kept (*rec is null). */
static cudaError_t advised_range_locked(RuntimeState& s, uintptr_t addr, size_t count, AllocRecord** rec) {
  if (addr == 0 || count == 0) return cudaErrorInvalidValue;
  *rec = s.find_alloc_mut_locked(addr);
  if (!*rec) return s.find_host_reg_locked(addr) ? cudaErrorInvalidValue : cudaSuccess;
  const size_t offset = addr - reinterpret_cast<uintptr_t>((*rec)->ptr);
  return (*rec)->kind == AllocKind::Managed && count <= (*rec)->size - offset ? cudaSuccess : cudaErrorInvalidValue;
}

/* The advice, or 0 for a prefetch. */
static void apply_advice(ManagedAdvice& a, int advice, int type, int id) {
  bool& accessed = type == cudaMemLocationTypeHost ? a.for_host : a.for_device;
  switch (advice) {
    case cudaMemAdviseSetReadMostly: a.read_mostly = true; break;
    case cudaMemAdviseUnsetReadMostly: a.read_mostly = false; break;
    case cudaMemAdviseSetPreferredLocation: a.preferred_location = type == cudaMemLocationTypeHost ? cudaCpuDeviceId : id; break;
    case cudaMemAdviseUnsetPreferredLocation: a.preferred_location = cudaInvalidDeviceId; break;
    case cudaMemAdviseSetAccessedBy: accessed = true; break;
    case cudaMemAdviseUnsetAccessedBy: accessed = false; break;
    default: a.prefetch_type = type; a.prefetch_id = id; break;
  }
}

/* A GB10 goes from piece to piece of equal advice, and each time moves on by the length of the piece it is in, also from
   the middle of it. A range that starts inside a piece can so miss the pages after that piece. Updates and queries both
   do this, and an update moves on by the length that the piece has after it. */
static void change_advice(AllocRecord& rec, uintptr_t addr, size_t count, int advice, int type, int id) {
  const size_t offset = addr - reinterpret_cast<uintptr_t>(rec.ptr);
  const size_t first = offset / kAdvicePage, end = (offset + count - 1) / kAdvicePage + 1;
  auto& pieces = rec.advice;
  for (size_t page = first; page < end;) {
    auto next = pieces.upper_bound(page);
    auto piece = std::prev(next);
    const ManagedAdvice old = piece->second;
    if (next == pieces.end() || next->first > end) next = pieces.emplace(end, old).first;
    if (piece->first < first) piece = pieces.emplace(first, old).first;
    apply_advice(piece->second, advice, type, id);
    if (next->second == piece->second) next = pieces.erase(next);
    if (piece != pieces.begin() && std::prev(piece)->second == piece->second) piece = std::prev(pieces.erase(piece));
    page += (next == pieces.end() ? end : next->first) - piece->first;
  }
}

/* What the pieces of the range have in common. */
static ManagedAdvice common_advice(const AllocRecord& rec, uintptr_t addr, size_t count) {
  const size_t offset = addr - reinterpret_cast<uintptr_t>(rec.ptr);
  const size_t first = offset / kAdvicePage, end = (offset + count - 1) / kAdvicePage + 1;
  ManagedAdvice all = std::prev(rec.advice.upper_bound(first))->second;
  for (size_t page = first; page < end;) {
    const auto next = rec.advice.upper_bound(page);
    const auto piece = std::prev(next);
    const ManagedAdvice& a = piece->second;
    all.read_mostly &= a.read_mostly;
    all.for_device &= a.for_device;
    all.for_host &= a.for_host;
    if (a.preferred_location != all.preferred_location) all.preferred_location = cudaInvalidDeviceId;
    if (a.prefetch_type != all.prefetch_type || a.prefetch_id != all.prefetch_id) {
      all.prefetch_type = cudaMemLocationTypeNone;
      all.prefetch_id = cudaInvalidDeviceId;
    }
    page += (next == rec.advice.end() ? end : next->first) - piece->first;
  }
  return all;
}

static bool prefetched_to_host(const AllocRecord& rec, uintptr_t addr) {
  const int type = common_advice(rec, addr, 1).prefetch_type;
  return type != cudaMemLocationTypeNone && type != cudaMemLocationTypeDevice;
}

static cudaError_t advise_locked(RuntimeState& s, uintptr_t addr, size_t count, int advice, int type, int id) {
  const bool access = advice == cudaMemAdviseSetAccessedBy || advice == cudaMemAdviseUnsetAccessedBy;
  if (advice < cudaMemAdviseSetReadMostly || advice > cudaMemAdviseUnsetAccessedBy) return cudaErrorInvalidValue;
  if (type < cudaMemLocationTypeDevice || type > cudaMemLocationTypeHostNumaCurrent) return cudaErrorInvalidValue;
  if ((access || advice == cudaMemAdviseSetPreferredLocation) && !valid_memory_location(type, id)) return cudaErrorInvalidValue;
  /* A NUMA node of the host is taken without a look at the range, and has no effect. */
  if (type != cudaMemLocationTypeDevice && type != cudaMemLocationTypeHost) return access ? cudaErrorInvalidValue : cudaSuccess;
  AllocRecord* rec = nullptr;
  const cudaError_t err = advised_range_locked(s, addr, count, &rec);
  if (err != cudaSuccess || !rec) return err;
  change_advice(*rec, addr, count, advice, type, id);
  return cudaSuccess;
}

static cudaError_t prefetch_locked(RuntimeState& s, uintptr_t addr, size_t count, int type, int id) {
  if (!valid_memory_location(type, id)) return cudaErrorInvalidValue;
  AllocRecord* rec = nullptr;
  const cudaError_t err = advised_range_locked(s, addr, count, &rec);
  if (err != cudaSuccess || !rec) return err;
  change_advice(*rec, addr, count, 0, type, id);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemPrefetchAsync(const void* devPtr, size_t count, struct cudaMemLocation location, unsigned int flags, cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  cudaError_t refused = cudaSuccess;
  if (flags == 0 && capture_refuses(stream, &refused)) return rt_ret(refused);
  if (!devPtr || count == 0 || flags != 0) return rt_ret(cudaErrorInvalidValue);
  if (location.type == cudaMemLocationTypeDevice && (location.id < 0 || location.id >= kDeviceCount)) {
    return rt_ret(cudaErrorInvalidDevice);
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  const int id = location.type == cudaMemLocationTypeHost ? cudaCpuDeviceId : location.id;
  return rt_ret(prefetch_locked(s, reinterpret_cast<uintptr_t>(devPtr), count, location.type, id));
}

cudaError_t CUDARTAPI cudaMemAdvise(const void* devPtr, size_t count, enum cudaMemoryAdvise advice, struct cudaMemLocation location) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  return rt_ret(advise_locked(s, reinterpret_cast<uintptr_t>(devPtr), count, advice, location.type, location.id));
}

/* ============================================================================================
 * CUDA Driver API core (cuda.h)
 * ============================================================================================ */

CUresult CUDAAPI cuInit(unsigned int Flags) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  if (Flags != 0) return CUDA_ERROR_INVALID_VALUE;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  s.driver_initialized = true;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDriverGetVersion(int* driverVersion) {
  if (!driverVersion) return CUDA_ERROR_INVALID_VALUE;
  *driverVersion = kDriverVersion;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGetErrorName(CUresult error, const char** pStr) {
  if (!pStr) return CUDA_ERROR_INVALID_VALUE;
  const int code = static_cast<int>(error);
  for (size_t i = 0; i < sizeof(kCuErrors) / sizeof(kCuErrors[0]); ++i) {
    if (kCuErrors[i].code == code) {
      *pStr = kCuErrors[i].name;
      return CUDA_SUCCESS;
    }
  }
  return CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuGetErrorString(CUresult error, const char** pStr) {
  if (!pStr) return CUDA_ERROR_INVALID_VALUE;
  const int code = static_cast<int>(error);
  for (size_t i = 0; i < sizeof(kCuErrors) / sizeof(kCuErrors[0]); ++i) {
    if (kCuErrors[i].code == code) {
      *pStr = kCuErrors[i].desc;
      return CUDA_SUCCESS;
    }
  }
  return CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuDeviceGetCount(int* count) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!count) return CUDA_ERROR_INVALID_VALUE;
  *count = kDeviceCount;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGet(CUdevice* device, int ordinal) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!device) return CUDA_ERROR_INVALID_VALUE;
  if (ordinal < 0 || ordinal >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  *device = ordinal;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGetName(char* name, int len, CUdevice dev) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!name || len <= 0) return CUDA_ERROR_INVALID_VALUE;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  // The GB10 driver writes at most 64 bytes, padding the written field with NULs.
  const size_t output_size = std::min(static_cast<size_t>(len), size_t{64});
  const size_t copy_n = std::min(strlen(kDeviceName), output_size - 1u);
  memcpy(name, kDeviceName, copy_n);
  memset(name + copy_n, 0, output_size - copy_n);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceTotalMem_v2(size_t* bytes, CUdevice dev) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!bytes) return CUDA_ERROR_INVALID_VALUE;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  *bytes = kDeviceTotalMem;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGetAttribute(int* pi, CUdevice_attribute attrib, CUdevice dev) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!pi) return CUDA_ERROR_INVALID_VALUE;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  return lookup_gb10_attr(static_cast<int>(attrib), pi) == 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuDeviceGetUuid_v2(CUuuid* uuid, CUdevice dev) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!uuid) return CUDA_ERROR_INVALID_VALUE;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  memcpy(uuid->bytes, kDeviceUuidBytes, 16u);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGetPCIBusId(char* pciBusId, int len, CUdevice dev) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  return rt_to_cu(copy_pci_bus_id(pciBusId, len, dev));
}

CUresult CUDAAPI cuDeviceGetByPCIBusId(CUdevice* dev, const char* pciBusId) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!dev || !pciBusId) return CUDA_ERROR_INVALID_VALUE;
  const cudaError_t result = lookup_pci_device(pciBusId);
  if (result != cudaSuccess) return rt_to_cu(result);
  *dev = 0;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceCanAccessPeer(int* canAccessPeer, CUdevice dev, CUdevice peerDev) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!canAccessPeer) return CUDA_ERROR_INVALID_VALUE;
  if (dev < 0 || dev >= kDeviceCount || peerDev < 0 || peerDev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  *canAccessPeer = 0;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDevicePrimaryCtxRetain(CUcontext* pctx, CUdevice dev) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!pctx) return CUDA_ERROR_INVALID_VALUE;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  (void)s.ensure_primary_locked();
  s.primary_refcount++;
  *pctx = s.primary_ctx_handle();
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDevicePrimaryCtxRelease_v2(CUdevice dev) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  if (s.primary_refcount == 0) return CUDA_ERROR_INVALID_CONTEXT;
  if (--s.primary_refcount == 0) destroy_primary_locked(s);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDevicePrimaryCtxGetState(CUdevice dev, unsigned int* flags, int* active) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  if (!flags || !active) return CUDA_ERROR_INVALID_VALUE;
  *flags = primary_state_flags_locked(s);
  *active = s.primary_active ? 1 : 0;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDevicePrimaryCtxSetFlags_v2(CUdevice dev, unsigned int flags) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  if (!valid_context_flags(flags) || (flags & CU_CTX_MAP_HOST) != 0) return CUDA_ERROR_INVALID_VALUE;
  set_primary_flags_locked(s, flags);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDevicePrimaryCtxReset_v2(CUdevice dev) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  destroy_primary_locked(s);
  return CUDA_SUCCESS;
}

/* ---- Driver Contexts ---------------------------------------------------------------------- */

static CUresult do_ctx_create(CUcontext* pctx, unsigned int flags, CUdevice dev) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!pctx || !valid_context_flags(flags)) return CUDA_ERROR_INVALID_VALUE;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  const CUcontext h = reinterpret_cast<CUcontext>(static_cast<uintptr_t>(s.next_ctx_handle));
  s.next_ctx_handle += 8u;
  ContextRecord rec;
  rec.dev = dev;
  rec.flags = flags;
  rec.is_primary = false;
  rec.ctx_id = s.next_ctx_id++;
  init_default_limits(rec.limits);
  s.contexts.emplace(h, rec);
  g_tls.ctx_stack.push_back(h);
  *pctx = h;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxCreate_v2(CUcontext* pctx, unsigned int flags, CUdevice dev) {
  return do_ctx_create(pctx, flags, dev);
}

CUresult CUDAAPI cuCtxCreate_v3(CUcontext* pctx, CUexecAffinityParam* paramsArray, int numParams, unsigned int flags, CUdevice dev) {
  if (numParams < 0 || (numParams > 0 && !paramsArray)) return CUDA_ERROR_INVALID_VALUE;
  return do_ctx_create(pctx, flags, dev);
}

CUresult CUDAAPI cuCtxCreate_v4(CUcontext* pctx, CUctxCreateParams* ctxCreateParams, unsigned int flags, CUdevice dev) {
  if (ctxCreateParams && ctxCreateParams->numExecAffinityParams > 0 && !ctxCreateParams->execAffinityParams) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  return do_ctx_create(pctx, flags, dev);
}

CUresult CUDAAPI cuCtxDestroy_v2(CUcontext ctx) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!ctx) return CUDA_ERROR_INVALID_CONTEXT;
  if (s.destroyed_contexts.find(ctx) != s.destroyed_contexts.end()) return CUDA_ERROR_CONTEXT_IS_DESTROYED;
  auto it = s.contexts.find(ctx);
  if (it == s.contexts.end() || it->second.is_primary) return CUDA_ERROR_INVALID_CONTEXT;
  s.destroyed_contexts[ctx] = true;
  unload_context_modules_locked(s, ctx);
  s.contexts.erase(it);
  if (!g_tls.ctx_stack.empty() && g_tls.ctx_stack.back() == ctx) {
    g_tls.ctx_stack.pop_back();
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxPushCurrent_v2(CUcontext ctx) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!ctx) return CUDA_ERROR_INVALID_VALUE;
  if (ctx != s.primary_ctx_handle() && s.contexts.find(ctx) == s.contexts.end()) return CUDA_ERROR_INVALID_CONTEXT;
  g_tls.ctx_stack.push_back(ctx);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxPopCurrent_v2(CUcontext* pctx) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (g_tls.ctx_stack.empty()) return CUDA_ERROR_INVALID_CONTEXT;
  const CUcontext top = g_tls.ctx_stack.back();
  g_tls.ctx_stack.pop_back();
  if (pctx) *pctx = top;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxSetCurrent(CUcontext ctx) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!ctx) {
    if (!g_tls.ctx_stack.empty()) g_tls.ctx_stack.pop_back();
    return CUDA_SUCCESS;
  }
  if (ctx != s.primary_ctx_handle() && s.contexts.find(ctx) == s.contexts.end()) return CUDA_ERROR_INVALID_CONTEXT;
  if (g_tls.ctx_stack.empty()) g_tls.ctx_stack.push_back(ctx);
  else g_tls.ctx_stack.back() = ctx;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxGetCurrent(CUcontext* pctx) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!pctx) return CUDA_ERROR_INVALID_VALUE;
  *pctx = g_tls.ctx_stack.empty() ? nullptr : g_tls.ctx_stack.back();
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxGetDevice(CUdevice* device) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err) && err != CUDA_ERROR_CONTEXT_IS_DESTROYED) return err;
  if (!device) return CUDA_ERROR_INVALID_VALUE;
  *device = ctx ? ctx->dev : 0;  // also while the primary context is not active
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxSynchronize(void) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) {
    // Destroying a context from another thread leaves its handle current
    // here until this thread pops or replaces it.
    if (err == CUDA_ERROR_INVALID_CONTEXT && !g_tls.ctx_stack.empty() &&
        g_tls.ctx_stack.back() != s.primary_ctx_handle()) {
      return CUDA_ERROR_CONTEXT_IS_DESTROYED;
    }
    return err;
  }
  return rt_to_cu(check_capture_context_sync_locked(s, g_tls.ctx_stack.back()));
}

CUresult CUDAAPI cuCtxGetFlags(unsigned int* flags) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err) && err != CUDA_ERROR_CONTEXT_IS_DESTROYED) return err;
  if (!flags) return CUDA_ERROR_INVALID_VALUE;
  *flags = ctx ? ctx->flags : 0u;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxGetStreamPriorityRange(int* leastPriority, int* greatestPriority) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (leastPriority) *leastPriority = kLeastStreamPriority;
  if (greatestPriority) *greatestPriority = kGreatestStreamPriority;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxGetLimit(size_t* pvalue, CUlimit limit) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  return rt_to_cu(get_limit_locked(*ctx, static_cast<int>(limit), pvalue));
}

CUresult CUDAAPI cuCtxSetLimit(CUlimit limit, size_t value) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  /* Beside a global recording, or a thread-local one of this thread, a setting of the context is refused with 900 before its
   * arguments are looked at, ends the recording and changes nothing (GPU gates 2116, 2627, 2629 and 2632). */
  if (const cudaError_t refused = check_capture_global_sync_locked(s)) return rt_to_cu(refused);
  return rt_to_cu(set_limit_locked(*ctx, static_cast<int>(limit), value));
}

CUresult CUDAAPI cuCtxGetCacheConfig(CUfunc_cache* pconfig) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!pconfig) return CUDA_ERROR_INVALID_VALUE;
  *pconfig = static_cast<CUfunc_cache>(ctx->cache_cfg);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxSetCacheConfig(CUfunc_cache config) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  /* Beside a global recording, or a thread-local one of this thread, a setting of the context is refused with 900 before its
   * arguments are looked at, ends the recording and changes nothing (GPU gates 2116, 2627, 2629 and 2632). */
  if (const cudaError_t refused = check_capture_global_sync_locked(s)) return rt_to_cu(refused);
  if (config < CU_FUNC_CACHE_PREFER_NONE || config > CU_FUNC_CACHE_PREFER_EQUAL) return CUDA_ERROR_INVALID_VALUE;
  ctx->cache_cfg = static_cast<cudaFuncCache>(config);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxGetSharedMemConfig(CUsharedconfig* pConfig) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!pConfig) return CUDA_ERROR_INVALID_VALUE;
  *pConfig = static_cast<CUsharedconfig>(ctx->smem_cfg);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxSetSharedMemConfig(CUsharedconfig config) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (config < CU_SHARED_MEM_CONFIG_DEFAULT_BANK_SIZE || config > CU_SHARED_MEM_CONFIG_EIGHT_BYTE_BANK_SIZE) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  /* GB10 (sm_121a) has a fixed 4-byte shared-memory bank width. */
  ctx->smem_cfg = cudaSharedMemBankSizeFourByte;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxGetApiVersion(CUcontext ctx, unsigned int* version) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!version) return CUDA_ERROR_INVALID_VALUE;
  CUcontext target = ctx ? ctx : (g_tls.ctx_stack.empty() ? nullptr : g_tls.ctx_stack.back());
  if (!target || s.contexts.find(target) == s.contexts.end()) {
    return target == s.primary_ctx_handle() ? CUDA_ERROR_CONTEXT_IS_DESTROYED : CUDA_ERROR_INVALID_CONTEXT;
  }
  *version = kCtxApiVersion;
  return CUDA_SUCCESS;
}

/* ---- Driver Memory Allocation, Copies, Memset, and Pointer Attributes --------------------- */

CUresult CUDAAPI cuMemGetInfo_v2(size_t* free_bytes, size_t* total_bytes) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  const size_t free_est = (kDeviceTotalMem > s.allocated_bytes) ? (kDeviceTotalMem - s.allocated_bytes) : 0u;
  if (free_bytes) *free_bytes = free_est;
  if (total_bytes) *total_bytes = kDeviceTotalMem;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemAlloc_v2(CUdeviceptr* dptr, size_t bytesize) {
  if (dptr) *dptr = 0;  // also when the call fails, as on GB10
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const cudaError_t refused = check_capture_global_sync_locked(s);
  if (refused != cudaSuccess) {
    if (dptr) *dptr = 0;
    return rt_to_cu(refused);
  }
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!dptr || bytesize == 0) return CUDA_ERROR_INVALID_VALUE;
  void* p = nullptr;
  const cudaError_t r = do_alloc_locked(s, &p, bytesize, AllocKind::Device, 0u, g_tls.ctx_stack.back());
  if (r != cudaSuccess) return rt_to_cu(r);
  *dptr = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(p));
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemAllocPitch_v2(CUdeviceptr* dptr, size_t* pPitch, size_t WidthInBytes, size_t Height, unsigned int ElementSizeBytes) {
  if (dptr) *dptr = 0;  // also when the call fails, as on GB10
  if (pPitch) *pPitch = 0u;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const cudaError_t refused = check_capture_global_sync_locked(s);
  if (refused != cudaSuccess) {
    if (dptr) *dptr = 0;
    return rt_to_cu(refused);
  }
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!dptr || !pPitch || WidthInBytes == 0 || Height == 0) return CUDA_ERROR_INVALID_VALUE;
  if (ElementSizeBytes != 4u && ElementSizeBytes != 8u && ElementSizeBytes != 16u) return CUDA_ERROR_INVALID_VALUE;
  const size_t pitch = align_up(WidthInBytes, kPitchAlignment);
  /* GB10 counts the bytes modulo 2^64, refuses 0 of them, and gives the pitch back in any case. */
  *pPitch = pitch;
  if (pitch * Height == 0) return CUDA_ERROR_INVALID_VALUE;
  void* p = nullptr;
  const cudaError_t r = do_alloc_locked(s, &p, pitch * Height, AllocKind::Device, 0u, g_tls.ctx_stack.back());
  if (r != cudaSuccess) return rt_to_cu(r);
  *dptr = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(p));
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemFree_v2(CUdeviceptr dptr) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const cudaError_t refused = check_capture_global_sync_locked(s);
  if (refused != cudaSuccess) return rt_to_cu(refused);
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init(&err)) return err;
  return rt_to_cu(do_free_locked(s, reinterpret_cast<void*>(static_cast<uintptr_t>(dptr)), false));
}

CUresult CUDAAPI cuMemGetAddressRange_v2(CUdeviceptr* pbase, size_t* psize, CUdeviceptr dptr) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  const uintptr_t addr = static_cast<uintptr_t>(dptr);
  if (const AllocRecord* rec = s.find_alloc_locked(addr)) {
    if (pbase) *pbase = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(rec->ptr));
    if (psize) *psize = rec->size;
    return CUDA_SUCCESS;
  }
  const VmmMappingRecord* vm = s.find_vmm_mapping_locked(addr);
  if (vm && vm->access != CU_MEM_ACCESS_FLAGS_PROT_NONE) {
    if (pbase) *pbase = static_cast<CUdeviceptr>(vm->base);
    if (psize) *psize = vm->size;
    return CUDA_SUCCESS;
  }
  if (pbase) *pbase = 0u;
  if (psize) *psize = 0u;
  return CUDA_ERROR_NOT_FOUND;
}

CUresult CUDAAPI cuMemHostAlloc(void** pp, size_t bytesize, unsigned int Flags) {
  if (pp) *pp = nullptr;  // also when the call fails, as on GB10
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const cudaError_t refused = check_capture_global_sync_locked(s);
  if (refused != cudaSuccess) {
    if (pp) *pp = nullptr;
    return rt_to_cu(refused);
  }
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  const unsigned int valid_mask = CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_WRITECOMBINED;
  if (!pp || (Flags & ~valid_mask) != 0) return CUDA_ERROR_INVALID_VALUE;
  return rt_to_cu(do_alloc_locked(s, pp, bytesize, AllocKind::HostPinned, Flags, g_tls.ctx_stack.back()));
}

CUresult CUDAAPI cuMemAllocHost_v2(void** pp, size_t bytesize) {
  return cuMemHostAlloc(pp, bytesize, 0u);
}

CUresult CUDAAPI cuMemFreeHost(void* p) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const cudaError_t refused = check_capture_global_sync_locked(s);
  if (refused != cudaSuccess) return rt_to_cu(refused);
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init(&err)) return err;
  return rt_to_cu(do_free_locked(s, p, true));
}

CUresult CUDAAPI cuMemHostGetDevicePointer_v2(CUdeviceptr* pdptr, void* p, unsigned int Flags) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!pdptr || Flags != 0) return CUDA_ERROR_INVALID_VALUE;
  uintptr_t q = 0;
  const cudaError_t r = s.host_device_pointer_locked(p, &q);
  *pdptr = static_cast<CUdeviceptr>(q);
  return rt_to_cu(r);
}

CUresult CUDAAPI cuMemHostGetFlags(unsigned int* pFlags, void* p) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!pFlags || !p) return CUDA_ERROR_INVALID_VALUE;
  return s.host_flags_locked(reinterpret_cast<uintptr_t>(p), pFlags) ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuMemHostRegister_v2(void* p, size_t bytesize, unsigned int Flags) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  {  // beside a recording it is refused and ends it, before the arguments are looked at (gpuq job 2577)
    const cudaError_t refused = check_capture_global_sync_locked(s);
    if (refused != cudaSuccess) return rt_to_cu(refused);
  }
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  const unsigned int valid_mask = CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP | CU_MEMHOSTREGISTER_IOMEMORY | CU_MEMHOSTREGISTER_READ_ONLY;
  if (!p || bytesize == 0 || (Flags & ~valid_mask) != 0) return CUDA_ERROR_INVALID_VALUE;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
  if (s.overlaps_cuda_memory_locked(addr, bytesize)) return CUDA_ERROR_INVALID_VALUE;
  if (s.host_reg_overlaps_locked(addr, bytesize)) return CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED;
  s.host_regs.emplace(addr, HostRegRecord{p, bytesize, Flags, 0u, s.next_buffer_id++});
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemHostUnregister(void* p) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  {  // beside a recording it is refused and ends it, before the arguments are looked at (gpuq job 2577)
    const cudaError_t refused = check_capture_global_sync_locked(s);
    if (refused != cudaSuccess) return rt_to_cu(refused);
  }
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!p) return CUDA_ERROR_INVALID_VALUE;
  auto it = s.host_regs.find(reinterpret_cast<uintptr_t>(p));
  if (it == s.host_regs.end()) return rt_to_cu(s.unregister_error_locked(reinterpret_cast<uintptr_t>(p)));
  s.host_regs.erase(it);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemAllocManaged(CUdeviceptr* dptr, size_t bytesize, unsigned int flags) {
  if (dptr) *dptr = 0;  // also when the call fails, as on GB10
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const cudaError_t refused = check_capture_global_sync_locked(s);
  if (refused != cudaSuccess) {
    if (dptr) *dptr = 0;
    return rt_to_cu(refused);
  }
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!dptr || bytesize == 0 || (flags != CU_MEM_ATTACH_GLOBAL && flags != CU_MEM_ATTACH_HOST)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  void* p = nullptr;
  const cudaError_t r = do_alloc_locked(s, &p, bytesize, AllocKind::Managed, flags, g_tls.ctx_stack.back());
  if (r != cudaSuccess) return rt_to_cu(r);
  *dptr = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(p));
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemAllocAsync(CUdeviceptr* dptr, size_t bytesize, CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  CUcontext owner = nullptr;
  if (!cu_require_init_and_object_ctx(s, cu_stream_owner_locked(s, hStream), &ctx, &owner, &err)) return err;
  (void)s.ensure_default_pool_locked();
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  if (!dptr) return CUDA_ERROR_INVALID_VALUE;
  *dptr = 0;
  void* p = nullptr;
  cudaError_t cerr = cudaSuccess;
  if (StreamRecord* cap = active_capture_stream_locked(s, hStream, &cerr)) {
    const cudaError_t r = capture_record_mem_alloc_locked(s, *cap, &p, bytesize, s.current_mempool);
    if (r != cudaSuccess) return rt_to_cu(r);
    *dptr = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(p));
    return CUDA_SUCCESS;
  }
  if (cerr != cudaSuccess) return rt_to_cu(cerr);
  const cudaError_t refused = check_capture_global_sync_locked(s);
  if (refused != cudaSuccess) {
    if (dptr) *dptr = 0;
    return rt_to_cu(refused);
  }
  const cudaError_t r = do_alloc_locked(s, &p, bytesize, AllocKind::Device, 0u, owner, s.current_mempool);
  if (r != cudaSuccess) return rt_to_cu(r);
  *dptr = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(p));
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemFreeAsync(CUdeviceptr dptr, CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_object_ctx(s, cu_stream_owner_locked(s, hStream), &ctx, nullptr, &err)) return err;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  cudaError_t cerr = cudaSuccess;
  if (StreamRecord* cap = active_capture_stream_locked(s, hStream, &cerr)) {
    return rt_to_cu(capture_record_mem_free_locked(s, *cap, reinterpret_cast<void*>(static_cast<uintptr_t>(dptr))));
  }
  if (cerr != cudaSuccess) return rt_to_cu(cerr);
  const cudaError_t refused = check_capture_global_sync_locked(s);
  if (refused != cudaSuccess) return rt_to_cu(refused);
  return rt_to_cu(do_free_locked(s, reinterpret_cast<void*>(static_cast<uintptr_t>(dptr)), false));
}

CUresult CUDAAPI cuMemcpy(CUdeviceptr dst, CUdeviceptr src, size_t ByteCount) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const cudaError_t refused = check_synchronous_copy_locked(s);
  if (refused != cudaSuccess) return rt_to_cu(refused);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  return rt_to_cu(do_memcpy_1d_locked(s, reinterpret_cast<void*>(static_cast<uintptr_t>(dst)),
                                      reinterpret_cast<const void*>(static_cast<uintptr_t>(src)), ByteCount));
}

CUresult CUDAAPI cuMemcpyAsync(CUdeviceptr dst, CUdeviceptr src, size_t ByteCount, CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_object_ctx(s, cu_stream_owner_locked(s, hStream), &ctx, nullptr, &err)) return err;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  cudaError_t cerr = cudaSuccess;
  if (StreamRecord* cap = active_capture_stream_locked(s, hStream, &cerr)) {
    return rt_to_cu(capture_record_memcpy1d_locked(
        s, *cap, reinterpret_cast<void*>(static_cast<uintptr_t>(dst)),
        reinterpret_cast<const void*>(static_cast<uintptr_t>(src)), ByteCount, cudaMemcpyDefault));
  }
  if (cerr != cudaSuccess) return rt_to_cu(cerr);
  return rt_to_cu(do_memcpy_1d_locked(s, reinterpret_cast<void*>(static_cast<uintptr_t>(dst)),
                                      reinterpret_cast<const void*>(static_cast<uintptr_t>(src)), ByteCount));
}

CUresult CUDAAPI cuMemcpyHtoD_v2(CUdeviceptr dstDevice, const void* srcHost, size_t ByteCount) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const cudaError_t refused = check_synchronous_copy_locked(s);
  if (refused != cudaSuccess) return rt_to_cu(refused);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  return rt_to_cu(do_memcpy_1d_locked(s, reinterpret_cast<void*>(static_cast<uintptr_t>(dstDevice)), srcHost, ByteCount));
}

CUresult CUDAAPI cuMemcpyHtoDAsync_v2(CUdeviceptr dstDevice, const void* srcHost, size_t ByteCount, CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_object_ctx(s, cu_stream_owner_locked(s, hStream), &ctx, nullptr, &err)) return err;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  cudaError_t cerr = cudaSuccess;
  if (StreamRecord* cap = active_capture_stream_locked(s, hStream, &cerr)) {
    return rt_to_cu(capture_record_memcpy1d_locked(
        s, *cap, reinterpret_cast<void*>(static_cast<uintptr_t>(dstDevice)), srcHost, ByteCount, cudaMemcpyHostToDevice));
  }
  if (cerr != cudaSuccess) return rt_to_cu(cerr);
  return rt_to_cu(do_memcpy_1d_locked(s, reinterpret_cast<void*>(static_cast<uintptr_t>(dstDevice)), srcHost, ByteCount));
}

CUresult CUDAAPI cuMemcpyDtoH_v2(void* dstHost, CUdeviceptr srcDevice, size_t ByteCount) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const cudaError_t refused = check_synchronous_copy_locked(s);
  if (refused != cudaSuccess) return rt_to_cu(refused);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  return rt_to_cu(do_memcpy_1d_locked(s, dstHost, reinterpret_cast<const void*>(static_cast<uintptr_t>(srcDevice)), ByteCount));
}

CUresult CUDAAPI cuMemcpyDtoHAsync_v2(void* dstHost, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_object_ctx(s, cu_stream_owner_locked(s, hStream), &ctx, nullptr, &err)) return err;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  cudaError_t cerr = cudaSuccess;
  if (StreamRecord* cap = active_capture_stream_locked(s, hStream, &cerr)) {
    return rt_to_cu(capture_record_memcpy1d_locked(
        s, *cap, dstHost, reinterpret_cast<const void*>(static_cast<uintptr_t>(srcDevice)), ByteCount, cudaMemcpyDeviceToHost));
  }
  if (cerr != cudaSuccess) return rt_to_cu(cerr);
  return rt_to_cu(do_memcpy_1d_locked(s, dstHost, reinterpret_cast<const void*>(static_cast<uintptr_t>(srcDevice)), ByteCount));
}

CUresult CUDAAPI cuMemcpyDtoD_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount) {
  return cuMemcpy(dstDevice, srcDevice, ByteCount);
}

CUresult CUDAAPI cuMemcpyDtoDAsync_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream) {
  return cuMemcpyAsync(dstDevice, srcDevice, ByteCount, hStream);
}

static CUresult do_cu_memcpy_2d_locked(const RuntimeState& s, const CUDA_MEMCPY2D* p) {
  if (!p) return CUDA_ERROR_INVALID_VALUE;
  const bool empty = p->WidthInBytes == 0 || p->Height == 0;
  if (!empty && !cu_copy_valid_locked(s, *p)) return CUDA_ERROR_INVALID_VALUE;
  if (!empty && (p->srcMemoryType == CU_MEMORYTYPE_ARRAY || p->dstMemoryType == CU_MEMORYTYPE_ARRAY)) {
    fprintf(stderr, "cuda_emu: cuMemcpy2D with CUarray is not supported (owned by Texture/Surface lanes)\n");
    return CUDA_ERROR_NOT_SUPPORTED;
  }
  if (p->WidthInBytes == 0 || p->Height == 0) return CUDA_SUCCESS;
  if (!cu_box_fits(p->srcXInBytes, p->WidthInBytes, p->srcPitch, 0, 0, 0) ||
      !cu_box_fits(p->dstXInBytes, p->WidthInBytes, p->dstPitch, 0, 0, 0)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const size_t spitch = p->srcPitch ? p->srcPitch : p->srcXInBytes + p->WidthInBytes;
  const size_t dpitch = p->dstPitch ? p->dstPitch : p->dstXInBytes + p->WidthInBytes;
  const void* src = cu_src_ptr(p->srcMemoryType, p->srcHost, p->srcDevice, p->srcXInBytes, p->srcY, 0, spitch, 0);
  void* dst = cu_dst_ptr(p->dstMemoryType, p->dstHost, p->dstDevice, p->dstXInBytes, p->dstY, 0, dpitch, 0);
  return rt_to_cu(do_memcpy_2d_locked(s, dst, dpitch, src, spitch, p->WidthInBytes, p->Height, false));
}

CUresult CUDAAPI cuMemcpy2D_v2(const CUDA_MEMCPY2D* pCopy) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const cudaError_t refused = check_synchronous_copy_locked(s);
  if (refused != cudaSuccess) return rt_to_cu(refused);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  return do_cu_memcpy_2d_locked(s, pCopy);
}

CUresult CUDAAPI cuMemcpy2DUnaligned_v2(const CUDA_MEMCPY2D* pCopy) {
  return cuMemcpy2D_v2(pCopy);
}

CUresult CUDAAPI cuMemcpy2DAsync_v2(const CUDA_MEMCPY2D* pCopy, CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  cudaError_t cerr = cudaSuccess;
  if (StreamRecord* cap = active_capture_stream_locked(s, hStream, &cerr)) return rt_to_cu(capture_record_memcpy2d_cu_locked(s, *cap, pCopy));
  if (cerr != cudaSuccess) return rt_to_cu(cerr);
  return do_cu_memcpy_2d_locked(s, pCopy);
}

static CUresult do_cu_memcpy_3d_locked(const RuntimeState& s, const CUDA_MEMCPY3D* p) {
  if (!p) return CUDA_ERROR_INVALID_VALUE;
  const bool empty = p->WidthInBytes == 0 || p->Height == 0 || p->Depth == 0;
  if (!empty && !cu_copy_valid_locked(s, *p)) return CUDA_ERROR_INVALID_VALUE;
  if (!empty && (p->srcMemoryType == CU_MEMORYTYPE_ARRAY || p->dstMemoryType == CU_MEMORYTYPE_ARRAY)) {
    fprintf(stderr, "cuda_emu: cuMemcpy3D with CUarray is not supported (owned by Texture/Surface lanes)\n");
    return CUDA_ERROR_NOT_SUPPORTED;
  }
  if (p->WidthInBytes == 0 || p->Height == 0 || p->Depth == 0) return CUDA_SUCCESS;
  if (!cu_box_fits(p->srcXInBytes, p->WidthInBytes, p->srcPitch, p->srcY, p->Height, p->srcHeight) ||
      !cu_box_fits(p->dstXInBytes, p->WidthInBytes, p->dstPitch, p->dstY, p->Height, p->dstHeight)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  /* A pitch or height of 0 means the smallest that holds the offset and the copy, as on GB10. */
  const size_t spitch = p->srcPitch ? p->srcPitch : p->srcXInBytes + p->WidthInBytes;
  const size_t dpitch = p->dstPitch ? p->dstPitch : p->dstXInBytes + p->WidthInBytes;
  const size_t sh = p->srcHeight ? p->srcHeight : p->srcY + p->Height;
  const size_t dh = p->dstHeight ? p->dstHeight : p->dstY + p->Height;
  if (p->WidthInBytes > spitch || p->WidthInBytes > dpitch) return CUDA_ERROR_INVALID_VALUE;
  // Check every row before the first one moves: a refused copy leaves the destination as it was.
  for (const bool move : {false, true}) {
    for (size_t z = 0; z < p->Depth; ++z) {
      for (size_t y = 0; y < p->Height; ++y) {
        const void* sp = cu_src_ptr(p->srcMemoryType, p->srcHost, p->srcDevice, p->srcXInBytes, p->srcY + y, p->srcZ + z, spitch, sh);
        void* dp = cu_dst_ptr(p->dstMemoryType, p->dstHost, p->dstDevice, p->dstXInBytes, p->dstY + y, p->dstZ + z, dpitch, dh);
        if (!memcpy_1d_allowed_locked(s, dp, sp, p->WidthInBytes)) return CUDA_ERROR_INVALID_VALUE;
        if (move) memmove(dp, sp, p->WidthInBytes);
      }
    }
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemcpy3D_v2(const CUDA_MEMCPY3D* pCopy) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const cudaError_t refused = check_synchronous_copy_locked(s);
  if (refused != cudaSuccess) return rt_to_cu(refused);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  return do_cu_memcpy_3d_locked(s, pCopy);
}

CUresult CUDAAPI cuMemcpy3DAsync_v2(const CUDA_MEMCPY3D* pCopy, CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  cudaError_t cerr = cudaSuccess;
  if (StreamRecord* cap = active_capture_stream_locked(s, hStream, &cerr)) {
    return rt_to_cu(capture_record_memcpy3d_cu_locked(s, *cap, pCopy));
  }
  if (cerr != cudaSuccess) return rt_to_cu(cerr);
  return do_cu_memcpy_3d_locked(s, pCopy);
}

// The piece of memory behind an address, as GB10 reports it: allocations have whole pages of 2 MiB, registered memory whole pages of the
// host, and pools are made of pieces of 32 MiB. GB10 also puts small allocations together in one piece, here each has its own.
struct MemoryPiece {
  CUdeviceptr base;
  size_t size;
  uint64_t id;
};

static MemoryPiece memory_piece(const AllocRecord* rec, const HostRegRecord* reg, uintptr_t addr) {
  if (reg) {
    const uintptr_t page = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE)), start = reinterpret_cast<uintptr_t>(reg->ptr);
    const uintptr_t base = start & ~(page - 1u);
    return {base, ((start + reg->size + page - 1u) & ~(page - 1u)) - base, reg->buffer_id << 16};
  }
  const uintptr_t start = reinterpret_cast<uintptr_t>(rec->ptr);
  constexpr size_t kPage = size_t{2} << 20, kPoolPiece = size_t{32} << 20;
  if (!rec->pool) return {start, (rec->size + kPage - 1u) & ~(kPage - 1u), rec->buffer_id << 16};
  const size_t piece = (addr - start) / kPoolPiece;
  return {start + piece * kPoolPiece, kPoolPiece, (rec->buffer_id << 16) + piece};
}

static CUresult do_memset_elem_locked(const RuntimeState& s, CUdeviceptr dst, size_t pitch, size_t width, size_t height,
                                      uint32_t val, size_t elem_bytes) {
  if (width == 0 || height == 0) return CUDA_SUCCESS;
  if (dst == 0 || (dst & (elem_bytes - 1u)) != 0) return CUDA_ERROR_INVALID_VALUE;
  const size_t row_bytes = width * elem_bytes;
  if (row_bytes / elem_bytes != width) {
    /* GB10 counts the bytes of a single row modulo 2^64. */
    if (height > 1u) return CUDA_ERROR_INVALID_VALUE;
    if (row_bytes == 0) return CUDA_SUCCESS;
    width = row_bytes / elem_bytes;
  }
  if (height > 1u && !rows_in_memory_locked(s, static_cast<uintptr_t>(dst), 0, row_bytes, pitch, 0, height, 0, 0, 1u)) return CUDA_ERROR_INVALID_VALUE;
  if (height > 1u && (pitch < row_bytes || (pitch & (elem_bytes - 1u)) != 0)) return CUDA_ERROR_INVALID_VALUE;
  const size_t eff_pitch = (height > 1u) ? pitch : row_bytes;
  const size_t span = (height - 1u) * eff_pitch + row_bytes;
  if (!range_within_tracked_locked(s, static_cast<uintptr_t>(dst), span, RangeUse::Write)) return CUDA_ERROR_INVALID_VALUE;
  uint8_t* base = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(dst));
  for (size_t y = 0; y < height; ++y) {
    uint8_t* row = base + y * eff_pitch;
    if (elem_bytes == 1u && val <= 0xFFu) {
      memset(row, static_cast<int>(val), width);
    } else {
      /* GB10 spreads a value over four bytes with OR, so one that is too large shows in the elements after the first. */
      uint32_t word = val;
      if (elem_bytes == 1u) word |= word << 8;
      if (elem_bytes <= 2u) word |= word << 16;
      for (size_t x = 0; x < row_bytes; x += 4u) memcpy(row + x, &word, row_bytes - x < 4u ? row_bytes - x : 4u);
    }
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemsetD8_v2(CUdeviceptr dstDevice, unsigned char uc, size_t N) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const cudaError_t refused = check_synchronous_copy_locked(s);
  if (refused != cudaSuccess) return rt_to_cu(refused);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  return do_memset_elem_locked(s, dstDevice, N, N, 1u, uc, 1u);
}

CUresult CUDAAPI cuMemsetD16_v2(CUdeviceptr dstDevice, unsigned short us, size_t N) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const cudaError_t refused = check_synchronous_copy_locked(s);
  if (refused != cudaSuccess) return rt_to_cu(refused);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  return do_memset_elem_locked(s, dstDevice, N * 2u, N, 1u, us, 2u);
}

CUresult CUDAAPI cuMemsetD32_v2(CUdeviceptr dstDevice, unsigned int ui, size_t N) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const cudaError_t refused = check_synchronous_copy_locked(s);
  if (refused != cudaSuccess) return rt_to_cu(refused);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  return do_memset_elem_locked(s, dstDevice, N * 4u, N, 1u, ui, 4u);
}

CUresult CUDAAPI cuMemsetD2D8_v2(CUdeviceptr dstDevice, size_t dstPitch, unsigned char uc, size_t Width, size_t Height) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const cudaError_t refused = check_synchronous_copy_locked(s);
  if (refused != cudaSuccess) return rt_to_cu(refused);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  return do_memset_elem_locked(s, dstDevice, dstPitch, Width, Height, uc, 1u);
}

CUresult CUDAAPI cuMemsetD2D16_v2(CUdeviceptr dstDevice, size_t dstPitch, unsigned short us, size_t Width, size_t Height) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const cudaError_t refused = check_synchronous_copy_locked(s);
  if (refused != cudaSuccess) return rt_to_cu(refused);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  return do_memset_elem_locked(s, dstDevice, dstPitch, Width, Height, us, 2u);
}

CUresult CUDAAPI cuMemsetD2D32_v2(CUdeviceptr dstDevice, size_t dstPitch, unsigned int ui, size_t Width, size_t Height) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const cudaError_t refused = check_synchronous_copy_locked(s);
  if (refused != cudaSuccess) return rt_to_cu(refused);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  return do_memset_elem_locked(s, dstDevice, dstPitch, Width, Height, ui, 4u);
}

CUresult CUDAAPI cuMemsetD8Async(CUdeviceptr dstDevice, unsigned char uc, size_t N, CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_object_ctx(s, cu_stream_owner_locked(s, hStream), &ctx, nullptr, &err)) return err;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  cudaError_t cerr = cudaSuccess;
  if (StreamRecord* cap = active_capture_stream_locked(s, hStream, &cerr)) {
    return rt_to_cu(capture_record_memset_locked(s, *cap, dstDevice, N, N, 1u, uc, 1u));
  }
  if (cerr != cudaSuccess) return rt_to_cu(cerr);
  return do_memset_elem_locked(s, dstDevice, N, N, 1u, uc, 1u);
}

CUresult CUDAAPI cuMemsetD16Async(CUdeviceptr dstDevice, unsigned short us, size_t N, CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_object_ctx(s, cu_stream_owner_locked(s, hStream), &ctx, nullptr, &err)) return err;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  cudaError_t cerr = cudaSuccess;
  if (StreamRecord* cap = active_capture_stream_locked(s, hStream, &cerr)) {
    return rt_to_cu(capture_record_memset_locked(s, *cap, dstDevice, N * 2u, N, 1u, us, 2u));
  }
  if (cerr != cudaSuccess) return rt_to_cu(cerr);
  return do_memset_elem_locked(s, dstDevice, N * 2u, N, 1u, us, 2u);
}

CUresult CUDAAPI cuMemsetD32Async(CUdeviceptr dstDevice, unsigned int ui, size_t N, CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_object_ctx(s, cu_stream_owner_locked(s, hStream), &ctx, nullptr, &err)) return err;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  cudaError_t cerr = cudaSuccess;
  if (StreamRecord* cap = active_capture_stream_locked(s, hStream, &cerr)) {
    return rt_to_cu(capture_record_memset_locked(s, *cap, dstDevice, N * 4u, N, 1u, ui, 4u));
  }
  if (cerr != cudaSuccess) return rt_to_cu(cerr);
  return do_memset_elem_locked(s, dstDevice, N * 4u, N, 1u, ui, 4u);
}

CUresult CUDAAPI cuMemsetD2D8Async(CUdeviceptr dstDevice, size_t dstPitch, unsigned char uc, size_t Width, size_t Height, CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_object_ctx(s, cu_stream_owner_locked(s, hStream), &ctx, nullptr, &err)) return err;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  cudaError_t cerr = cudaSuccess;
  if (StreamRecord* cap = active_capture_stream_locked(s, hStream, &cerr)) return rt_to_cu(capture_record_memset2d_cu_locked(s, *cap, dstDevice, dstPitch, Width, Height, uc, 1u));
  if (cerr != cudaSuccess) return rt_to_cu(cerr);
  return do_memset_elem_locked(s, dstDevice, dstPitch, Width, Height, uc, 1u);
}

CUresult CUDAAPI cuMemsetD2D16Async(CUdeviceptr dstDevice, size_t dstPitch, unsigned short us, size_t Width, size_t Height, CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  cudaError_t cerr = cudaSuccess;
  if (StreamRecord* cap = active_capture_stream_locked(s, hStream, &cerr)) return rt_to_cu(capture_record_memset2d_cu_locked(s, *cap, dstDevice, dstPitch, Width, Height, us, 2u));
  if (cerr != cudaSuccess) return rt_to_cu(cerr);
  return do_memset_elem_locked(s, dstDevice, dstPitch, Width, Height, us, 2u);
}

CUresult CUDAAPI cuMemsetD2D32Async(CUdeviceptr dstDevice, size_t dstPitch, unsigned int ui, size_t Width, size_t Height, CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  cudaError_t cerr = cudaSuccess;
  if (StreamRecord* cap = active_capture_stream_locked(s, hStream, &cerr)) return rt_to_cu(capture_record_memset2d_cu_locked(s, *cap, dstDevice, dstPitch, Width, Height, ui, 4u));
  if (cerr != cudaSuccess) return rt_to_cu(cerr);
  return do_memset_elem_locked(s, dstDevice, dstPitch, Width, Height, ui, 4u);
}

// Pointers into a VMM reservation, as measured on GB10. One query (cuPointerGetAttribute) fails for an address without a mapping, a list
// (cuPointerGetAttributes) gives defaults. The range is the whole reservation, the mapping size and base are those of the mapping.
static CUresult query_vmm_ptr_attr_locked(const RuntimeState& s, const VmmReservationRecord& range, void* data, CUpointer_attribute attr,
                                          CUdeviceptr ptr, bool list) {
  const VmmMappingRecord* vm = s.find_vmm_mapping_locked(static_cast<uintptr_t>(ptr));
  const auto put = [data](auto value) {
    memcpy(data, &value, sizeof(value));
    return CUDA_SUCCESS;
  };
  if (attr == CU_POINTER_ATTRIBUTE_P2P_TOKENS || attr < CU_POINTER_ATTRIBUTE_CONTEXT || attr > CU_POINTER_ATTRIBUTE_IS_HW_DECOMPRESS_CAPABLE) {
    return CUDA_ERROR_NOT_SUPPORTED;
  }
  if (!vm && !list) return CUDA_ERROR_INVALID_VALUE;
  switch (attr) {
    case CU_POINTER_ATTRIBUTE_MEMORY_TYPE: return put(vm ? unsigned{CU_MEMORYTYPE_DEVICE} : 0u);
    case CU_POINTER_ATTRIBUTE_DEVICE_POINTER: {
      const bool visible = !vm || vm->access != CU_MEM_ACCESS_FLAGS_PROT_NONE;
      put(visible ? ptr : CUdeviceptr{0});
      return visible || list ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
    }
    case CU_POINTER_ATTRIBUTE_HOST_POINTER:
      put(vm ? CUdeviceptr{0} : ptr);
      return list ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
    case CU_POINTER_ATTRIBUTE_BUFFER_ID: return put(vm ? vm->buffer_id : uint64_t{0});
    case CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL: return put(vm ? 0 : -1);
    case CU_POINTER_ATTRIBUTE_RANGE_START_ADDR: return put(static_cast<CUdeviceptr>(range.base));
    case CU_POINTER_ATTRIBUTE_RANGE_SIZE: return put(range.size);
    case CU_POINTER_ATTRIBUTE_MAPPED: return put(vm ? 1u : 0u);
    case CU_POINTER_ATTRIBUTE_ALLOWED_HANDLE_TYPES: {
      const auto handle = vm ? s.vmm_handles.find(vm->handle) : s.vmm_handles.end();
      return put(handle == s.vmm_handles.end() ? 0ull : static_cast<unsigned long long>(handle->second.prop.requestedHandleTypes));
    }
    case CU_POINTER_ATTRIBUTE_ACCESS_FLAGS: return put(static_cast<unsigned>(vm ? vm->access : CU_MEM_ACCESS_FLAGS_PROT_READWRITE));
    case CU_POINTER_ATTRIBUTE_MAPPING_SIZE: return put(vm ? vm->size : size_t{0});
    case CU_POINTER_ATTRIBUTE_MAPPING_BASE_ADDR: return put(vm ? static_cast<CUdeviceptr>(vm->base) : CUdeviceptr{0});
    case CU_POINTER_ATTRIBUTE_MEMORY_BLOCK_ID: return put(vm ? static_cast<unsigned long long>(vm->handle) : 0ull);
    case CU_POINTER_ATTRIBUTE_CONTEXT:
    case CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE: return put(static_cast<void*>(nullptr));
    default: return put(0u);
  }
}

static CUresult query_ptr_attr_locked(const RuntimeState& s, void* data, CUpointer_attribute attr, CUdeviceptr ptr,
                                      bool allow_unregistered) {
  if (!data) return CUDA_ERROR_INVALID_VALUE;
  const uintptr_t addr = static_cast<uintptr_t>(ptr);
  const AllocRecord* rec = s.find_alloc_locked(addr);
  const HostRegRecord* reg = rec ? nullptr : s.find_host_reg_locked(addr);
  if (!rec && !reg) {
    if (const VmmReservationRecord* range = s.find_vmm_reservation_locked(addr, 1u)) {
      return query_vmm_ptr_attr_locked(s, *range, data, attr, ptr, allow_unregistered);
    }
  }
  switch (attr) {
    case CU_POINTER_ATTRIBUTE_CONTEXT: {
      CUcontext c = rec ? (rec->pool ? nullptr : rec->ctx) : (reg ? s.primary_ctx_handle() : nullptr);
      memcpy(data, &c, sizeof(c));
      return CUDA_SUCCESS;
    }
    case CU_POINTER_ATTRIBUTE_MEMORY_TYPE: {
      unsigned int mt = 0u;
      if (rec) {
        mt = (rec->kind == AllocKind::HostPinned) ? CU_MEMORYTYPE_HOST : CU_MEMORYTYPE_DEVICE;
      } else if (reg) {
        mt = CU_MEMORYTYPE_HOST;
      } else if (!allow_unregistered) {
        return CUDA_ERROR_INVALID_VALUE;
      }
      memcpy(data, &mt, sizeof(mt));
      return CUDA_SUCCESS;
    }
    case CU_POINTER_ATTRIBUTE_DEVICE_POINTER: {
      if (!rec && !reg) {
        if (!allow_unregistered) return CUDA_ERROR_INVALID_VALUE;
        CUdeviceptr zero = 0;
        memcpy(data, &zero, sizeof(zero));
        return CUDA_SUCCESS;
      }
      memcpy(data, &ptr, sizeof(ptr));
      return CUDA_SUCCESS;
    }
    case CU_POINTER_ATTRIBUTE_HOST_POINTER: {
      if (rec && rec->kind == AllocKind::Device) {
        void* nullp = nullptr;  // written also when the single query fails
        memcpy(data, &nullp, sizeof(nullp));
        return allow_unregistered ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
      }
      if (!rec && !reg) {
        if (!allow_unregistered) return CUDA_ERROR_INVALID_VALUE;
        void* nullp = nullptr;
        memcpy(data, &nullp, sizeof(nullp));
        return CUDA_SUCCESS;
      }
      void* hp = reinterpret_cast<void*>(addr);
      memcpy(data, &hp, sizeof(hp));
      return CUDA_SUCCESS;
    }
    case CU_POINTER_ATTRIBUTE_IS_MANAGED: {
      unsigned int m = (rec && rec->kind == AllocKind::Managed) ? 1u : 0u;
      memcpy(data, &m, sizeof(m));
      return CUDA_SUCCESS;
    }
    case CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL: {
      int d = rec ? rec->device : (reg ? 0 : -1);
      memcpy(data, &d, sizeof(d));
      return CUDA_SUCCESS;
    }
    case CU_POINTER_ATTRIBUTE_RANGE_START_ADDR: {
      if (!rec && !reg) {
        if (!allow_unregistered) return CUDA_ERROR_INVALID_VALUE;
        CUdeviceptr zero = 0;
        memcpy(data, &zero, sizeof(zero));
        return CUDA_SUCCESS;
      }
      CUdeviceptr start = rec ? static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(rec->ptr))
                              : static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(reg->ptr));
      memcpy(data, &start, sizeof(start));
      return CUDA_SUCCESS;
    }
    case CU_POINTER_ATTRIBUTE_RANGE_SIZE: {
      if (!rec && !reg) {
        if (!allow_unregistered) return CUDA_ERROR_INVALID_VALUE;
        size_t zero = 0;
        memcpy(data, &zero, sizeof(zero));
        return CUDA_SUCCESS;
      }
      size_t sz = rec ? rec->size : reg->size;
      memcpy(data, &sz, sizeof(sz));
      return CUDA_SUCCESS;
    }
    case CU_POINTER_ATTRIBUTE_BUFFER_ID: {
      unsigned long long bid = rec ? rec->buffer_id : (reg ? reg->buffer_id : 0ull);
      memcpy(data, &bid, sizeof(bid));
      return CUDA_SUCCESS;
    }
    case CU_POINTER_ATTRIBUTE_MAPPED: {
      unsigned int mapped = (rec || reg) ? 1u : 0u;
      memcpy(data, &mapped, sizeof(mapped));
      return CUDA_SUCCESS;
    }
    case CU_POINTER_ATTRIBUTE_SYNC_MEMOPS: {
      unsigned int sync_val = rec ? (rec->kind == AllocKind::Managed ? 1u : rec->sync_memops) : (reg ? reg->sync_memops : 0u);
      memcpy(data, &sync_val, sizeof(sync_val));
      return CUDA_SUCCESS;
    }
    case CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE:
    case CU_POINTER_ATTRIBUTE_IS_HW_DECOMPRESS_CAPABLE: {
      const unsigned int yes = (rec && rec->kind == AllocKind::Device && !rec->pool) ? 1u : 0u;
      memcpy(data, &yes, sizeof(yes));
      return CUDA_SUCCESS;
    }
    case CU_POINTER_ATTRIBUTE_ALLOWED_HANDLE_TYPES: {
      const unsigned long long types = rec ? rec->pool_handle_types : 0ull;
      memcpy(data, &types, sizeof(types));
      return CUDA_SUCCESS;
    }
    case CU_POINTER_ATTRIBUTE_IS_GPU_DIRECT_RDMA_CAPABLE: {
      const unsigned int no = 0u;
      memcpy(data, &no, sizeof(no));
      return CUDA_SUCCESS;
    }
    case CU_POINTER_ATTRIBUTE_ACCESS_FLAGS: {
      const unsigned int flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
      memcpy(data, &flags, sizeof(flags));
      return CUDA_SUCCESS;
    }
    case CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE: {
      const CUmemoryPool pool = rec ? rec->pool : nullptr;
      memcpy(data, &pool, sizeof(pool));
      return CUDA_SUCCESS;
    }
    case CU_POINTER_ATTRIBUTE_MAPPING_SIZE:
    case CU_POINTER_ATTRIBUTE_MAPPING_BASE_ADDR:
    case CU_POINTER_ATTRIBUTE_MEMORY_BLOCK_ID: {
      if (!rec && !reg) return CUDA_ERROR_NOT_SUPPORTED;
      const MemoryPiece piece = memory_piece(rec, reg, addr);
      const unsigned long long value = attr == CU_POINTER_ATTRIBUTE_MAPPING_SIZE        ? piece.size
                                       : attr == CU_POINTER_ATTRIBUTE_MAPPING_BASE_ADDR ? piece.base : piece.id;
      memcpy(data, &value, sizeof(value));
      return CUDA_SUCCESS;
    }
    default:
      return CUDA_ERROR_NOT_SUPPORTED;
  }
}

// Memory that CUDA does not know. One query fails and leaves the output alone. A list query gives the pointer itself, no device, and
// leaves the outputs for the range alone.
static bool unknown_memory_locked(const RuntimeState& s, CUdeviceptr ptr) {
  const uintptr_t addr = static_cast<uintptr_t>(ptr);
  return !s.find_alloc_locked(addr) && !s.find_host_reg_locked(addr) && !s.find_vmm_reservation_locked(addr, 1u);
}

static CUresult query_unknown_ptr_attr(void* data, CUpointer_attribute attr, CUdeviceptr ptr) {
  if (!data) return CUDA_ERROR_INVALID_VALUE;
  const auto put = [data](auto value) {
    memcpy(data, &value, sizeof(value));
    return CUDA_SUCCESS;
  };
  switch (attr) {
    case CU_POINTER_ATTRIBUTE_DEVICE_POINTER:
    case CU_POINTER_ATTRIBUTE_HOST_POINTER: return put(ptr);
    case CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL: return put(-1);
    case CU_POINTER_ATTRIBUTE_RANGE_START_ADDR:
    case CU_POINTER_ATTRIBUTE_RANGE_SIZE: return CUDA_SUCCESS;
    case CU_POINTER_ATTRIBUTE_ACCESS_FLAGS: return put(static_cast<unsigned int>(CU_MEM_ACCESS_FLAGS_PROT_READWRITE));
    case CU_POINTER_ATTRIBUTE_MEMORY_TYPE:
    case CU_POINTER_ATTRIBUTE_SYNC_MEMOPS:
    case CU_POINTER_ATTRIBUTE_IS_MANAGED:
    case CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE:
    case CU_POINTER_ATTRIBUTE_MAPPED:
    case CU_POINTER_ATTRIBUTE_IS_GPU_DIRECT_RDMA_CAPABLE:
    case CU_POINTER_ATTRIBUTE_IS_HW_DECOMPRESS_CAPABLE: return put(0u);
    case CU_POINTER_ATTRIBUTE_CONTEXT:
    case CU_POINTER_ATTRIBUTE_BUFFER_ID:
    case CU_POINTER_ATTRIBUTE_ALLOWED_HANDLE_TYPES:
    case CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE:
    case CU_POINTER_ATTRIBUTE_MAPPING_SIZE:
    case CU_POINTER_ATTRIBUTE_MAPPING_BASE_ADDR:
    case CU_POINTER_ATTRIBUTE_MEMORY_BLOCK_ID: return put(0ull);
    default: return CUDA_ERROR_NOT_SUPPORTED;
  }
}

CUresult CUDAAPI cuPointerGetAttribute(void* data, CUpointer_attribute attribute, CUdeviceptr ptr) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init(&err)) return err;
  if (unknown_memory_locked(s, ptr)) return CUDA_ERROR_INVALID_VALUE;
  return query_ptr_attr_locked(s, data, attribute, ptr, false);
}

CUresult CUDAAPI cuPointerGetAttributes(unsigned int numAttributes, CUpointer_attribute* attributes, void** data, CUdeviceptr ptr) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init(&err)) return err;
  if (numAttributes > 0 && (!attributes || !data)) return CUDA_ERROR_INVALID_VALUE;
  const bool unknown = unknown_memory_locked(s, ptr);
  for (unsigned int i = 0; i < numAttributes; ++i) {
    const CUresult r = unknown ? query_unknown_ptr_attr(data[i], attributes[i], ptr)
                               : query_ptr_attr_locked(s, data[i], attributes[i], ptr, true);
    if (r != CUDA_SUCCESS) return r;
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuPointerSetAttribute(const void* value, CUpointer_attribute attribute, CUdeviceptr ptr) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!value || ptr == 0) return CUDA_ERROR_INVALID_VALUE;
  if (attribute == CU_POINTER_ATTRIBUTE_SYNC_MEMOPS) {
    unsigned int v = 0u;
    memcpy(&v, value, sizeof(v));
    const uintptr_t addr = static_cast<uintptr_t>(ptr);
    if (AllocRecord* rec = s.find_alloc_mut_locked(addr)) {
      rec->sync_memops = v ? 1u : 0u;
      return CUDA_SUCCESS;
    }
    if (HostRegRecord* reg = s.find_host_reg_mut_locked(addr)) {
      reg->sync_memops = v ? 1u : 0u;
      return CUDA_SUCCESS;
    }
    return s.find_vmm_mapping_locked(addr) ? CUDA_ERROR_NOT_SUPPORTED : CUDA_ERROR_INVALID_VALUE;
  }
  return CUDA_ERROR_NOT_SUPPORTED;
}

/* ---- Driver Streams & Events -------------------------------------------------------------- */

CUresult CUDAAPI cuStreamCreateWithPriority(CUstream* phStream, unsigned int flags, int priority) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!phStream || (flags & ~CU_STREAM_NON_BLOCKING) != 0) return CUDA_ERROR_INVALID_VALUE;
  const CUstream h = reinterpret_cast<CUstream>(static_cast<uintptr_t>(s.next_stream_handle));
  s.next_stream_handle += 8u;
  StreamRecord rec;
  rec.id = s.next_stream_id++;
  rec.flags = flags;
  rec.priority = clamp_priority(priority);
  rec.device = ctx->dev;
  rec.ctx = g_tls.ctx_stack.back();
  s.streams.emplace(h, rec);
  *phStream = h;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamCreate(CUstream* phStream, unsigned int Flags) {
  return cuStreamCreateWithPriority(phStream, Flags, 0);
}

CUresult CUDAAPI cuStreamDestroy_v2(CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_object_ctx(s, cu_stream_owner_locked(s, hStream), &ctx, nullptr, &err)) return err;
  if (s.is_builtin_stream(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  auto it = s.streams.find(hStream);
  if (it == s.streams.end()) return CUDA_ERROR_INVALID_HANDLE;
  s.streams.erase(it);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamSynchronize(CUstream hStream) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::unique_lock<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_object_ctx(s, cu_stream_owner_locked(s, hStream), &ctx, nullptr, &err)) return err;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  const auto capture = check_capture_sync_locked(s, hStream);
  if (capture != cudaSuccess) return rt_to_cu(capture);
  const auto work = stream_prerequisites_locked(s, hStream);
  lock.unlock();
  wait_for_host_work(work);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamQuery(CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_object_ctx(s, cu_stream_owner_locked(s, hStream), &ctx, nullptr, &err)) return err;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  return rt_to_cu(check_capture_sync_locked(s, hStream));
}

CUresult CUDAAPI cuStreamWaitEvent(CUstream hStream, CUevent hEvent, unsigned int Flags) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_object_ctx(s, cu_stream_owner_locked(s, hStream), &ctx, nullptr, &err)) return err;
  if (Flags != CU_EVENT_WAIT_DEFAULT && Flags != CU_EVENT_WAIT_EXTERNAL) return CUDA_ERROR_INVALID_VALUE;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  auto eit = hEvent ? s.events.find(hEvent) : s.events.end();
  if (eit == s.events.end()) return CUDA_ERROR_INVALID_HANDLE;
  const cudaError_t implicit = check_default_stream_locked(s, hStream);
  if (implicit != cudaSuccess) return rt_to_cu(implicit);
  auto sit = s.streams.find(hStream);
  if (sit != s.streams.end() &&
      (sit->second.capture_status != cudaStreamCaptureStatusNone || eit->second.captured_id != 0)) {
    return rt_to_cu(capture_record_event_wait_locked(s, sit->second, hEvent, Flags));
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamGetFlags(CUstream hStream, unsigned int* flags) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_object_ctx(s, cu_stream_owner_locked(s, hStream), &ctx, nullptr, &err)) return err;
  if (!flags) return CUDA_ERROR_INVALID_VALUE;
  if (s.is_builtin_stream(hStream)) { *flags = CU_STREAM_DEFAULT; return CUDA_SUCCESS; }
  auto it = s.streams.find(hStream);
  if (it == s.streams.end()) return CUDA_ERROR_INVALID_HANDLE;
  *flags = it->second.flags;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamGetPriority(CUstream hStream, int* priority) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_object_ctx(s, cu_stream_owner_locked(s, hStream), &ctx, nullptr, &err)) return err;
  if (!priority) return CUDA_ERROR_INVALID_VALUE;
  if (s.is_builtin_stream(hStream)) { *priority = 0; return CUDA_SUCCESS; }
  auto it = s.streams.find(hStream);
  if (it == s.streams.end()) return CUDA_ERROR_INVALID_HANDLE;
  *priority = it->second.priority;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamGetCtx(CUstream hStream, CUcontext* pctx) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_object_ctx(s, cu_stream_owner_locked(s, hStream), &ctx, nullptr, &err)) return err;
  if (!pctx) return CUDA_ERROR_INVALID_VALUE;
  if (s.is_builtin_stream(hStream)) { *pctx = g_tls.ctx_stack.back(); return CUDA_SUCCESS; }
  auto it = s.streams.find(hStream);
  if (it == s.streams.end()) return CUDA_ERROR_INVALID_HANDLE;
  if (it->second.green_ctx) {
    auto git = s.green_ctxs.find(it->second.green_ctx);
    if (git != s.green_ctxs.end() && git->second.alias_ctx) {
      *pctx = git->second.alias_ctx;
      return CUDA_SUCCESS;
    }
  }
  *pctx = it->second.ctx;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamGetId(CUstream hStream, unsigned long long* streamId) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_object_ctx(s, cu_stream_owner_locked(s, hStream), &ctx, nullptr, &err)) return err;
  if (!streamId) return CUDA_ERROR_INVALID_VALUE;
  if (hStream == nullptr) { *streamId = 7ull; return CUDA_SUCCESS; }
  if (hStream == CU_STREAM_LEGACY) { *streamId = 8ull; return CUDA_SUCCESS; }
  if (hStream == CU_STREAM_PER_THREAD) { *streamId = 9ull; return CUDA_SUCCESS; }
  auto it = s.streams.find(hStream);
  if (it == s.streams.end()) return CUDA_ERROR_INVALID_HANDLE;
  *streamId = static_cast<unsigned long long>(it->second.id);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamAddCallback(CUstream hStream, CUstreamCallback callback, void* userData, unsigned int flags) {
  if (!callback || flags != 0) return CUDA_ERROR_INVALID_VALUE;
  std::unique_ptr<ActiveHostWork> work;
  {
    RuntimeState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    ContextRecord* ctx = nullptr;
    CUresult err = CUDA_SUCCESS;
    if (!cu_require_init_and_object_ctx(s, cu_stream_owner_locked(s, hStream), &ctx, nullptr, &err)) return err;
    const cudaError_t implicit = check_default_stream_locked(s, hStream);
    if (implicit != cudaSuccess) return rt_to_cu(implicit);
    if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
    work = std::make_unique<ActiveHostWork>(s, hStream);
  }
  CallbackGuard guard;
  callback(hStream, CUDA_SUCCESS, userData);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLaunchHostFunc(CUstream hStream, CUhostFn fn, void* userData) {
  if (!fn) return CUDA_ERROR_INVALID_VALUE;
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  std::unique_ptr<ActiveHostWork> work;
  {
    RuntimeState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    ContextRecord* ctx = nullptr;
    CUresult err = CUDA_SUCCESS;
    if (!cu_require_init_and_object_ctx(s, cu_stream_owner_locked(s, hStream), &ctx, nullptr, &err)) return err;
    if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
    cudaError_t cerr = cudaSuccess;
    if (StreamRecord* cap = active_capture_stream_locked(s, hStream, &cerr)) {
      return rt_to_cu(capture_record_host_locked(s, *cap, fn, userData, 0u));
    }
    if (cerr != cudaSuccess) return rt_to_cu(cerr);
    work = std::make_unique<ActiveHostWork>(s, hStream);
  }
  CallbackGuard guard;
  fn(userData);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLaunchHostFunc_ptsz(CUstream hStream, CUhostFn fn, void* userData) {
  return cuLaunchHostFunc(hStream ? hStream : CU_STREAM_PER_THREAD, fn, userData);
}

CUresult CUDAAPI cuLaunchHostFunc_v2(CUstream hStream, CUhostFn fn, void* userData, unsigned int syncMode) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  if (!fn || (syncMode != CU_HOST_TASK_BLOCKING && syncMode != CU_HOST_TASK_SPINWAIT)) return CUDA_ERROR_INVALID_VALUE;
  std::unique_ptr<ActiveHostWork> work;
  {
    RuntimeState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    ContextRecord* ctx = nullptr;
    CUresult err = CUDA_SUCCESS;
    if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
    if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
    cudaError_t cerr = cudaSuccess;
    if (StreamRecord* cap = active_capture_stream_locked(s, hStream, &cerr)) {
      return rt_to_cu(capture_record_host_locked(s, *cap, fn, userData, syncMode));
    }
    if (cerr != cudaSuccess) return rt_to_cu(cerr);
    work = std::make_unique<ActiveHostWork>(s, hStream);
  }
  CallbackGuard guard;
  fn(userData);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLaunchHostFunc_v2_ptsz(CUstream hStream, CUhostFn fn, void* userData, unsigned int syncMode) {
  return cuLaunchHostFunc_v2(hStream ? hStream : CU_STREAM_PER_THREAD, fn, userData, syncMode);
}

CUresult CUDAAPI cuStreamIsCapturing(CUstream hStream, CUstreamCaptureStatus* captureStatus) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_object_ctx(s, cu_stream_owner_locked(s, hStream), &ctx, nullptr, &err)) return err;
  if (!captureStatus) return CUDA_ERROR_INVALID_VALUE;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  auto it = s.streams.find(hStream);
  *captureStatus = (it != s.streams.end())
                       ? static_cast<CUstreamCaptureStatus>(static_cast<int>(it->second.capture_status))
                       : CU_STREAM_CAPTURE_STATUS_NONE;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuEventCreate(CUevent* phEvent, unsigned int Flags) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  const unsigned int valid_mask = CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING | CU_EVENT_INTERPROCESS;
  if (!phEvent || (Flags & ~valid_mask) != 0) return CUDA_ERROR_INVALID_VALUE;
  if ((Flags & CU_EVENT_INTERPROCESS) != 0 && (Flags & CU_EVENT_DISABLE_TIMING) == 0) return CUDA_ERROR_INVALID_VALUE;
  const CUevent h = reinterpret_cast<CUevent>(static_cast<uintptr_t>(s.next_event_handle));
  s.next_event_handle += 8u;
  EventRecord rec;
  rec.flags = Flags;
  rec.recorded = false;
  rec.timestamp_ns = 0;
  rec.device = ctx->dev;
  rec.ctx = g_tls.ctx_stack.back();
  s.events.emplace(h, rec);
  *phEvent = h;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuEventDestroy_v2(CUevent hEvent) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_object_ctx(s, cu_event_owner_locked(s, hEvent), &ctx, nullptr, &err)) return err;
  if (!hEvent) return CUDA_ERROR_INVALID_HANDLE;
  auto it = s.events.find(hEvent);
  if (it == s.events.end()) return CUDA_ERROR_INVALID_HANDLE;
  s.events.erase(it);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuEventRecordWithFlags(CUevent hEvent, CUstream hStream, unsigned int flags) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_object_ctx(s, cu_stream_owner_locked(s, hStream), &ctx, nullptr, &err)) return err;
  if (flags != CU_EVENT_RECORD_DEFAULT && flags != CU_EVENT_RECORD_EXTERNAL) return CUDA_ERROR_INVALID_VALUE;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  if (!hEvent) return CUDA_ERROR_INVALID_HANDLE;
  auto it = s.events.find(hEvent);
  if (it == s.events.end() || !event_of_stream_locked(s, it->second, hStream)) return CUDA_ERROR_INVALID_HANDLE;
  cudaError_t cerr = cudaSuccess;
  if (StreamRecord* cap = active_capture_stream_locked(s, hStream, &cerr)) {
    return rt_to_cu(capture_record_event_record_locked(s, *cap, hEvent, flags));
  }
  if (cerr != cudaSuccess) return rt_to_cu(cerr);
  /* GB10 (sm_121a): CU_EVENT_RECORD_EXTERNAL is only permitted during active stream capture. */
  if (flags == CU_EVENT_RECORD_EXTERNAL) return CUDA_ERROR_ILLEGAL_STATE;
  it->second.captured_id = 0;
  it->second.captured_graph = nullptr;
  it->second.captured_deps.clear();
  it->second.captured_edge_data.clear();
  set_event_recording(it->second, stream_prerequisites_locked(s, hStream));
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuEventRecord(CUevent hEvent, CUstream hStream) {
  return cuEventRecordWithFlags(hEvent, hStream, CU_EVENT_RECORD_DEFAULT);
}

CUresult CUDAAPI cuEventSynchronize(CUevent hEvent) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::unique_lock<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  const cudaError_t refused = check_capture_event_locked(s, hEvent);
  if (refused != cudaSuccess) return rt_to_cu(refused);
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_object_ctx(s, cu_event_owner_locked(s, hEvent), &ctx, nullptr, &err)) return err;
  const auto it = s.events.find(hEvent);
  if (it == s.events.end()) return CUDA_ERROR_INVALID_HANDLE;
  const auto earliest = it->second.prerequisites;
  lock.unlock();
  wait_for_host_work(earliest);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuEventQuery(CUevent hEvent) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  const cudaError_t refused = check_capture_event_locked(s, hEvent);
  if (refused != cudaSuccess) return rt_to_cu(refused);
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_object_ctx(s, cu_event_owner_locked(s, hEvent), &ctx, nullptr, &err)) return err;
  const auto it = s.events.find(hEvent);
  if (it == s.events.end()) return CUDA_ERROR_INVALID_HANDLE;
  return event_pending(it->second) ? CUDA_ERROR_NOT_READY : CUDA_SUCCESS;
}

CUresult CUDAAPI cuEventElapsedTime_v2(float* pMilliseconds, CUevent hStart, CUevent hEnd) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_object_ctx(s, cu_event_owner_locked(s, hStart), &ctx, nullptr, &err)) return err;
  if (!pMilliseconds) return CUDA_ERROR_INVALID_VALUE;
  auto is = hStart ? s.events.find(hStart) : s.events.end();
  auto ie = hEnd ? s.events.find(hEnd) : s.events.end();
  if (is == s.events.end() || ie == s.events.end()) return CUDA_ERROR_INVALID_HANDLE;
  if (!event_of_context_locked(is->second, ie->second.ctx)) return CUDA_ERROR_INVALID_HANDLE;
  if (!is->second.recorded || !ie->second.recorded) return CUDA_ERROR_INVALID_HANDLE;
  if (((is->second.flags | ie->second.flags) & CU_EVENT_DISABLE_TIMING) != 0) {
    return CUDA_ERROR_INVALID_HANDLE;
  }
  if (event_pending(is->second) || event_pending(ie->second)) return CUDA_ERROR_NOT_READY;
  *pMilliseconds = static_cast<float>(static_cast<double>(event_timestamp(ie->second) - event_timestamp(is->second)) * 1e-6);
  return CUDA_SUCCESS;
}

#undef cuEventElapsedTime
CUresult CUDAAPI cuEventElapsedTime(float* pMilliseconds, CUevent hStart, CUevent hEnd) {
  return cuEventElapsedTime_v2(pMilliseconds, hStart, hEnd);
}

/* ============================================================================================
 * PR 2 Extensions: Memory Pools, Driver VMM, Managed Range Queries, Stream MemOps/Attrs,
 * Device Symbols, Peer/P2P, Context/Device Extensions, and Entry-Point Lookup
 * ============================================================================================ */

}  // extern "C"

namespace {

static bool valid_device_location_cu(const CUmemLocation* loc) {
  return loc && loc->type == CU_MEM_LOCATION_TYPE_DEVICE && loc->id >= 0 && loc->id < kDeviceCount;
}

static bool valid_device_location_rt(const struct cudaMemLocation* loc) {
  return loc && loc->type == cudaMemLocationTypeDevice && loc->id >= 0 && loc->id < kDeviceCount;
}

static bool is_pow2(size_t x) { return x != 0 && (x & (x - 1u)) == 0; }

static int access_flags_to_prot(CUmemAccess_flags f) {
  if (f == CU_MEM_ACCESS_FLAGS_PROT_READWRITE) return PROT_READ | PROT_WRITE;
  if (f == CU_MEM_ACCESS_FLAGS_PROT_READ) return PROT_READ;
  return PROT_NONE;
}

static CUresult mempool_get_attr_locked(const MemPoolRecord& p, int attr, void* value) {
  if (!value) return CUDA_ERROR_INVALID_VALUE;
  switch (attr) {
    case CU_MEMPOOL_ATTR_REUSE_FOLLOW_EVENT_DEPENDENCIES: {
      int v = p.reuse_follow_event;
      memcpy(value, &v, sizeof(v));
      return CUDA_SUCCESS;
    }
    case CU_MEMPOOL_ATTR_REUSE_ALLOW_OPPORTUNISTIC: {
      int v = p.reuse_opportunistic;
      memcpy(value, &v, sizeof(v));
      return CUDA_SUCCESS;
    }
    case CU_MEMPOOL_ATTR_REUSE_ALLOW_INTERNAL_DEPENDENCIES: {
      int v = p.reuse_internal;
      memcpy(value, &v, sizeof(v));
      return CUDA_SUCCESS;
    }
    case CU_MEMPOOL_ATTR_RELEASE_THRESHOLD: {
      uint64_t v = p.release_threshold;
      memcpy(value, &v, sizeof(v));
      return CUDA_SUCCESS;
    }
    case CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT: {
      uint64_t v = p.reserved_cur;
      memcpy(value, &v, sizeof(v));
      return CUDA_SUCCESS;
    }
    case CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH: {
      uint64_t v = p.reserved_high;
      memcpy(value, &v, sizeof(v));
      return CUDA_SUCCESS;
    }
    case CU_MEMPOOL_ATTR_USED_MEM_CURRENT: {
      uint64_t v = p.used_cur;
      memcpy(value, &v, sizeof(v));
      return CUDA_SUCCESS;
    }
    case CU_MEMPOOL_ATTR_USED_MEM_HIGH: {
      uint64_t v = p.used_high;
      memcpy(value, &v, sizeof(v));
      return CUDA_SUCCESS;
    }
    case CU_MEMPOOL_ATTR_ALLOCATION_TYPE: {
      int v = static_cast<int>(p.alloc_type);
      memcpy(value, &v, sizeof(v));
      return CUDA_SUCCESS;
    }
    default:
      return CUDA_ERROR_INVALID_VALUE;
  }
}

static CUresult mempool_set_attr_locked(MemPoolRecord& p, int attr, void* value) {
  if (!value) return CUDA_ERROR_INVALID_VALUE;
  switch (attr) {
    case CU_MEMPOOL_ATTR_REUSE_FOLLOW_EVENT_DEPENDENCIES: {
      int v = 0;
      memcpy(&v, value, sizeof(v));
      p.reuse_follow_event = v ? 1 : 0;
      return CUDA_SUCCESS;
    }
    case CU_MEMPOOL_ATTR_REUSE_ALLOW_OPPORTUNISTIC: {
      int v = 0;
      memcpy(&v, value, sizeof(v));
      p.reuse_opportunistic = v ? 1 : 0;
      return CUDA_SUCCESS;
    }
    case CU_MEMPOOL_ATTR_REUSE_ALLOW_INTERNAL_DEPENDENCIES: {
      int v = 0;
      memcpy(&v, value, sizeof(v));
      p.reuse_internal = v ? 1 : 0;
      return CUDA_SUCCESS;
    }
    case CU_MEMPOOL_ATTR_RELEASE_THRESHOLD: {
      uint64_t v = 0;
      memcpy(&v, value, sizeof(v));
      p.release_threshold = v;
      return CUDA_SUCCESS;
    }
    case CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH: {
      uint64_t v = 0;
      memcpy(&v, value, sizeof(v));
      if (v != 0) return CUDA_ERROR_INVALID_VALUE;
      p.reserved_high = p.reserved_cur;
      return CUDA_SUCCESS;
    }
    case CU_MEMPOOL_ATTR_USED_MEM_HIGH: {
      uint64_t v = 0;
      memcpy(&v, value, sizeof(v));
      if (v != 0) return CUDA_ERROR_INVALID_VALUE;
      p.used_high = p.used_cur;
      return CUDA_SUCCESS;
    }
    default:
      return CUDA_ERROR_INVALID_VALUE;
  }
}

/* Checks all of it before it writes any of it. */
static CUresult query_mem_range_attrs_locked(RuntimeState& s, void** data, const size_t* sizes, const int* attrs,
                                             size_t num, uintptr_t addr, size_t count) {
  if (num == 0 || !data || !sizes || !attrs) return CUDA_ERROR_INVALID_VALUE;
  for (size_t i = 0; i < num; ++i) {
    const bool list = attrs[i] == CU_MEM_RANGE_ATTRIBUTE_ACCESSED_BY && sizes[i] % sizeof(int) == 0 && sizes[i] != 0;
    if (!data[i] || (sizes[i] != sizeof(int) && !list)) return CUDA_ERROR_INVALID_VALUE;
    if (attrs[i] < CU_MEM_RANGE_ATTRIBUTE_READ_MOSTLY || attrs[i] > CU_MEM_RANGE_ATTRIBUTE_LAST_PREFETCH_LOCATION_ID) {
      return CUDA_ERROR_INVALID_VALUE;
    }
  }
  AllocRecord* rec = nullptr;
  if (advised_range_locked(s, addr, count, &rec) != cudaSuccess) return CUDA_ERROR_INVALID_VALUE;
  const ManagedAdvice a = rec ? common_advice(*rec, addr, count) : ManagedAdvice{};
  for (size_t i = 0; i < num; ++i) {
    int v = 0;
    switch (attrs[i]) {
      case CU_MEM_RANGE_ATTRIBUTE_READ_MOSTLY: v = a.read_mostly; break;
      case CU_MEM_RANGE_ATTRIBUTE_PREFERRED_LOCATION:
      case CU_MEM_RANGE_ATTRIBUTE_PREFERRED_LOCATION_ID: v = a.preferred_location; break;
      case CU_MEM_RANGE_ATTRIBUTE_PREFERRED_LOCATION_TYPE:
        v = a.preferred_location == CU_DEVICE_CPU ? CU_MEM_LOCATION_TYPE_HOST
            : a.preferred_location >= 0           ? CU_MEM_LOCATION_TYPE_DEVICE
                                                  : CU_MEM_LOCATION_TYPE_NONE;
        break;
      case CU_MEM_RANGE_ATTRIBUTE_LAST_PREFETCH_LOCATION:
        v = a.prefetch_type == CU_MEM_LOCATION_TYPE_NONE || a.prefetch_type == CU_MEM_LOCATION_TYPE_DEVICE ? a.prefetch_id
                                                                                                        : CU_DEVICE_CPU;
        break;
      case CU_MEM_RANGE_ATTRIBUTE_LAST_PREFETCH_LOCATION_TYPE: v = a.prefetch_type; break;
      case CU_MEM_RANGE_ATTRIBUTE_LAST_PREFETCH_LOCATION_ID: v = a.prefetch_id; break;
      case CU_MEM_RANGE_ATTRIBUTE_ACCESSED_BY: {
        int* const out = static_cast<int*>(data[i]);
        std::fill_n(out, sizes[i] / sizeof(int), static_cast<int>(CU_DEVICE_INVALID));
        size_t n = 0;
        if (a.for_device) out[n++] = 0;
        if (a.for_host && n < sizes[i] / sizeof(int)) out[n] = CU_DEVICE_CPU;
        continue;
      }
    }
    memcpy(data[i], &v, sizeof(v));
  }
  return CUDA_SUCCESS;
}

static StreamRecord* stream_record_mut_locked(RuntimeState& s, CUstream hStream) {
  if (s.is_builtin_stream(hStream)) return &s.default_stream_attrs;
  auto it = s.streams.find(hStream);
  return it == s.streams.end() ? nullptr : &it->second;
}

static CUresult stream_get_attr_locked(const StreamRecord& sr, int attr, void* out_val) {
  if (!out_val) return CUDA_ERROR_INVALID_VALUE;
  CUstreamAttrValue v;
  memset(&v, 0, sizeof(v));
  switch (attr) {
    case CU_STREAM_ATTRIBUTE_SYNCHRONIZATION_POLICY:
      v.syncPolicy = static_cast<CUsynchronizationPolicy>(sr.sync_policy);
      memcpy(out_val, &v, sizeof(v));
      return CUDA_SUCCESS;
    case CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW:
      v.accessPolicyWindow = sr.access_policy_window;
      memcpy(out_val, &v, sizeof(v));
      return CUDA_SUCCESS;
    case CU_STREAM_ATTRIBUTE_PRIORITY:
      v.priority = sr.priority;
      memcpy(out_val, &v, sizeof(v));
      return CUDA_SUCCESS;
    case CU_STREAM_ATTRIBUTE_MEM_SYNC_DOMAIN_MAP:
      v.memSyncDomainMap = sr.mem_sync_domain_map;
      memcpy(out_val, &v, sizeof(v));
      return CUDA_SUCCESS;
    case CU_STREAM_ATTRIBUTE_MEM_SYNC_DOMAIN:
      v.memSyncDomain = sr.mem_sync_domain;
      memcpy(out_val, &v, sizeof(v));
      return CUDA_SUCCESS;
    default:
      return CUDA_ERROR_INVALID_VALUE;
  }
}

static CUresult stream_set_attr_locked(StreamRecord& sr, int attr, const void* in_val) {
  if (!in_val) return CUDA_ERROR_INVALID_VALUE;
  CUstreamAttrValue v;
  memcpy(&v, in_val, sizeof(v));
  switch (attr) {
    case CU_STREAM_ATTRIBUTE_SYNCHRONIZATION_POLICY: {
      const int sp = static_cast<int>(v.syncPolicy);
      if (sp < CU_SYNC_POLICY_AUTO || sp > CU_SYNC_POLICY_BLOCKING_SYNC) return CUDA_ERROR_INVALID_VALUE;
      sr.sync_policy = sp;
      return CUDA_SUCCESS;
    }
    case CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW:
      if (v.accessPolicyWindow.hitRatio < 0.0f || v.accessPolicyWindow.hitRatio > 1.0f) return CUDA_ERROR_INVALID_VALUE;
      sr.access_policy_window = v.accessPolicyWindow;
      return CUDA_SUCCESS;
    case CU_STREAM_ATTRIBUTE_PRIORITY:
      sr.priority = clamp_priority(v.priority);
      return CUDA_SUCCESS;
    case CU_STREAM_ATTRIBUTE_MEM_SYNC_DOMAIN_MAP:
      sr.mem_sync_domain_map = v.memSyncDomainMap;
      return CUDA_SUCCESS;
    case CU_STREAM_ATTRIBUTE_MEM_SYNC_DOMAIN:
      if (v.memSyncDomain != CU_LAUNCH_MEM_SYNC_DOMAIN_DEFAULT && v.memSyncDomain != CU_LAUNCH_MEM_SYNC_DOMAIN_REMOTE) {
        return CUDA_ERROR_INVALID_VALUE;
      }
      sr.mem_sync_domain = v.memSyncDomain;
      return CUDA_SUCCESS;
    default:
      return CUDA_ERROR_INVALID_VALUE;
  }
}

static CUresult eval_wait32(CUdeviceptr addr, cuuint32_t value, unsigned int flags) {
  if (addr == 0 || (addr & 3u) != 0u) return CUDA_ERROR_INVALID_VALUE;
  const unsigned int op = flags & ~static_cast<unsigned int>(CU_STREAM_WAIT_VALUE_FLUSH);
  if (op > CU_STREAM_WAIT_VALUE_NOR) return CUDA_ERROR_INVALID_VALUE;
  const uint32_t* p = reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(addr));
  const uint32_t cur = __atomic_load_n(p, __ATOMIC_SEQ_CST);
  bool ok = false;
  switch (op) {
    case CU_STREAM_WAIT_VALUE_GEQ: ok = static_cast<int32_t>(cur - value) >= 0; break;
    case CU_STREAM_WAIT_VALUE_EQ: ok = (cur == value); break;
    case CU_STREAM_WAIT_VALUE_AND: ok = ((cur & value) != 0u); break;
    case CU_STREAM_WAIT_VALUE_NOR: ok = ((~(cur | value)) != 0u); break;
    default: return CUDA_ERROR_INVALID_VALUE;
  }
  if (!ok) {
    fprintf(stderr, "cuda_emu: cuStreamWaitValue32 condition not satisfied on synchronous stream\n");
    return CUDA_ERROR_TIMEOUT;
  }
  return CUDA_SUCCESS;
}

static CUresult eval_wait64(CUdeviceptr addr, cuuint64_t value, unsigned int flags) {
  if (addr == 0 || (addr & 7u) != 0u) return CUDA_ERROR_INVALID_VALUE;
  const unsigned int op = flags & ~static_cast<unsigned int>(CU_STREAM_WAIT_VALUE_FLUSH);
  if (op > CU_STREAM_WAIT_VALUE_NOR) return CUDA_ERROR_INVALID_VALUE;
  const uint64_t* p = reinterpret_cast<const uint64_t*>(static_cast<uintptr_t>(addr));
  const uint64_t cur = __atomic_load_n(p, __ATOMIC_SEQ_CST);
  bool ok = false;
  switch (op) {
    case CU_STREAM_WAIT_VALUE_GEQ: ok = static_cast<int64_t>(cur - value) >= 0; break;
    case CU_STREAM_WAIT_VALUE_EQ: ok = (cur == value); break;
    case CU_STREAM_WAIT_VALUE_AND: ok = ((cur & value) != 0ull); break;
    case CU_STREAM_WAIT_VALUE_NOR: ok = ((~(cur | value)) != 0ull); break;
    default: return CUDA_ERROR_INVALID_VALUE;
  }
  if (!ok) {
    fprintf(stderr, "cuda_emu: cuStreamWaitValue64 condition not satisfied on synchronous stream\n");
    return CUDA_ERROR_TIMEOUT;
  }
  return CUDA_SUCCESS;
}

static CUresult eval_write32(CUdeviceptr addr, cuuint32_t value, unsigned int flags) {
  if (addr == 0 || (addr & 3u) != 0u) return CUDA_ERROR_INVALID_VALUE;
  if ((flags & ~static_cast<unsigned int>(CU_STREAM_WRITE_VALUE_NO_MEMORY_BARRIER)) != 0u) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  uint32_t* p = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(addr));
  __atomic_store_n(p, value, __ATOMIC_SEQ_CST);
  return CUDA_SUCCESS;
}

static CUresult eval_write64(CUdeviceptr addr, cuuint64_t value, unsigned int flags) {
  if (addr == 0 || (addr & 7u) != 0u) return CUDA_ERROR_INVALID_VALUE;
  if ((flags & ~static_cast<unsigned int>(CU_STREAM_WRITE_VALUE_NO_MEMORY_BARRIER)) != 0u) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  uint64_t* p = reinterpret_cast<uint64_t*>(static_cast<uintptr_t>(addr));
  __atomic_store_n(p, value, __ATOMIC_SEQ_CST);
  return CUDA_SUCCESS;
}

struct ProcEntry {
  const char* name;
  int min_version;
  void* fn;
};

}  // namespace

extern "C" {

/* ---- Runtime Memory Pools ----------------------------------------------------------------- */

cudaError_t CUDARTAPI cudaDeviceGetDefaultMemPool(cudaMemPool_t* memPool, int device) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!memPool) return rt_ret(cudaErrorInvalidValue);
  if (device < 0 || device >= kDeviceCount) return rt_ret(cudaErrorInvalidDevice);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  (void)s.ensure_default_pool_locked();
  *memPool = s.default_pool_handle();
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceGetMemPool(cudaMemPool_t* memPool, int device) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!memPool) return rt_ret(cudaErrorInvalidValue);
  if (device < 0 || device >= kDeviceCount) return rt_ret(cudaErrorInvalidDevice);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  (void)s.ensure_default_pool_locked();
  *memPool = s.current_mempool;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceSetMemPool(int device, cudaMemPool_t memPool) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (device < 0 || device >= kDeviceCount) return rt_ret(cudaErrorInvalidDevice);
  if (!memPool) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  (void)s.ensure_default_pool_locked();
  auto pit = s.mempools.find(memPool);
  if (pit == s.mempools.end() || pit->second.is_imported) return rt_ret(cudaErrorInvalidValue);
  s.current_mempool = memPool;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemGetDefaultMemPool(cudaMemPool_t* memPool, struct cudaMemLocation* location,
                                               enum cudaMemAllocationType type) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!memPool || !location || type != cudaMemAllocationTypePinned) return rt_ret(cudaErrorInvalidValue);
  if (!valid_device_location_rt(location)) return rt_ret(cudaErrorInvalidDevice);
  return cudaDeviceGetDefaultMemPool(memPool, location->id);
}

cudaError_t CUDARTAPI cudaMemGetMemPool(cudaMemPool_t* memPool, struct cudaMemLocation* location,
                                        enum cudaMemAllocationType type) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!memPool || !location || type != cudaMemAllocationTypePinned) return rt_ret(cudaErrorInvalidValue);
  if (!valid_device_location_rt(location)) return rt_ret(cudaErrorInvalidDevice);
  return cudaDeviceGetMemPool(memPool, location->id);
}

cudaError_t CUDARTAPI cudaMemSetMemPool(struct cudaMemLocation* location, enum cudaMemAllocationType type,
                                        cudaMemPool_t memPool) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!location || type != cudaMemAllocationTypePinned) return rt_ret(cudaErrorInvalidValue);
  if (!valid_device_location_rt(location)) return rt_ret(cudaErrorInvalidDevice);
  return cudaDeviceSetMemPool(location->id, memPool);
}

cudaError_t CUDARTAPI cudaMemPoolCreate(cudaMemPool_t* memPool, const struct cudaMemPoolProps* poolProps) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!memPool || !poolProps) return rt_ret(cudaErrorInvalidValue);
  if (poolProps->allocType != cudaMemAllocationTypePinned && poolProps->allocType != cudaMemAllocationTypeManaged) {
    return rt_ret(cudaErrorInvalidValue);
  }
  if (poolProps->location.type == cudaMemLocationTypeDevice &&
      (poolProps->location.id < 0 || poolProps->location.id >= kDeviceCount)) {
    return rt_ret(cudaErrorInvalidDevice);
  }
  if (poolProps->location.type != cudaMemLocationTypeDevice &&
      !(poolProps->allocType == cudaMemAllocationTypeManaged && poolProps->location.type == cudaMemLocationTypeNone)) {
    return rt_ret(cudaErrorInvalidValue);
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  const CUmemoryPool h = reinterpret_cast<CUmemoryPool>(static_cast<uintptr_t>(s.next_pool_handle));
  s.next_pool_handle += 8u;
  MemPoolRecord rec;
  rec.is_default = false;
  rec.alloc_type = static_cast<CUmemAllocationType>(poolProps->allocType);
  rec.handle_types = static_cast<CUmemAllocationHandleType>(poolProps->handleTypes);
  rec.location.type = static_cast<CUmemLocationType>(poolProps->location.type);
  rec.location.id = poolProps->location.id;
  rec.max_size = poolProps->maxSize;
  rec.dev0_access = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  if (rec.handle_types == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
    const int sfd = memfd_create("cuda_emu_mempool", MFD_CLOEXEC);
    if (sfd < 0) return rt_ret(cudaErrorOperatingSystem);
    rec.shareable_fd = sfd;
    std::pair<uint64_t, uint64_t> ikey;
    if (fd_inode_key(sfd, &ikey)) s.mempool_inodes[ikey] = h;
  }
  s.mempools.emplace(h, rec);
  *memPool = h;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemPoolDestroy(cudaMemPool_t memPool) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!memPool) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto it = s.mempools.find(memPool);
  if (it == s.mempools.end() || it->second.is_default) return rt_ret(cudaErrorInvalidValue);
  if (it->second.shareable_fd >= 0) {
    std::pair<uint64_t, uint64_t> ikey;
    if (fd_inode_key(it->second.shareable_fd, &ikey)) s.mempool_inodes.erase(ikey);
    close(it->second.shareable_fd);
  }
  if (s.current_mempool == memPool) s.current_mempool = s.default_pool_handle();
  s.mempools.erase(it);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemPoolTrimTo(cudaMemPool_t memPool, size_t minBytesToKeep) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!memPool) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto it = s.mempools.find(memPool);
  if (it == s.mempools.end()) return rt_ret(cudaErrorInvalidValue);
  const uint64_t target = (it->second.used_cur > minBytesToKeep) ? it->second.used_cur : static_cast<uint64_t>(minBytesToKeep);
  if (it->second.reserved_cur > target) it->second.reserved_cur = target;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemPoolGetAttribute(cudaMemPool_t memPool, enum cudaMemPoolAttr attr, void* value) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!memPool || !value) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto it = s.mempools.find(memPool);
  if (it == s.mempools.end()) return rt_ret(cudaErrorInvalidValue);
  return rt_ret(static_cast<cudaError_t>(static_cast<int>(mempool_get_attr_locked(it->second, static_cast<int>(attr), value))));
}

cudaError_t CUDARTAPI cudaMemPoolSetAttribute(cudaMemPool_t memPool, enum cudaMemPoolAttr attr, void* value) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!memPool || !value) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto it = s.mempools.find(memPool);
  if (it == s.mempools.end()) return rt_ret(cudaErrorInvalidValue);
  return rt_ret(static_cast<cudaError_t>(static_cast<int>(mempool_set_attr_locked(it->second, static_cast<int>(attr), value))));
}

cudaError_t CUDARTAPI cudaMemPoolGetAccess(enum cudaMemAccessFlags* flags, cudaMemPool_t memPool,
                                           struct cudaMemLocation* location) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!flags || !memPool || !location) return rt_ret(cudaErrorInvalidValue);
  if (!valid_device_location_rt(location)) return rt_ret(cudaErrorInvalidDevice);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto it = s.mempools.find(memPool);
  if (it == s.mempools.end()) return rt_ret(cudaErrorInvalidValue);
  *flags = static_cast<enum cudaMemAccessFlags>(static_cast<int>(it->second.dev0_access));
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemPoolSetAccess(cudaMemPool_t memPool, const struct cudaMemAccessDesc* descList, size_t count) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!memPool || (count > 0 && !descList)) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto it = s.mempools.find(memPool);
  if (it == s.mempools.end()) return rt_ret(cudaErrorInvalidValue);
  for (size_t i = 0; i < count; ++i) {
    if (!valid_device_location_rt(&descList[i].location)) return rt_ret(cudaErrorInvalidDevice);
    if (descList[i].flags != cudaMemAccessFlagsProtNone &&
        descList[i].flags != cudaMemAccessFlagsProtRead &&
        descList[i].flags != cudaMemAccessFlagsProtReadWrite) {
      return rt_ret(cudaErrorInvalidValue);
    }
    it->second.dev0_access = static_cast<CUmemAccess_flags>(static_cast<int>(descList[i].flags));
  }
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMallocFromPoolAsync(void** ptr, size_t size, cudaMemPool_t memPool, cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!ptr || !memPool) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  auto it = s.mempools.find(memPool);
  if (it == s.mempools.end() || it->second.is_imported) return rt_ret(cudaErrorInvalidValue);
  cudaError_t cerr = cudaSuccess;
  if (StreamRecord* cap = active_capture_stream_locked(s, stream, &cerr)) return rt_ret(capture_record_mem_alloc_locked(s, *cap, ptr, size, memPool));
  if (cerr != cudaSuccess) return rt_ret(cerr);
  const AllocKind kind = (it->second.alloc_type == CU_MEM_ALLOCATION_TYPE_MANAGED) ? AllocKind::Managed : AllocKind::Device;
  return rt_ret(do_alloc_locked(s, ptr, size, kind, 0u, g_tls.ctx_stack.back(), memPool));
}

/* ---- Runtime Range Queries, Stream Attach, Persisting L2, Stream Attributes --------------- */

cudaError_t CUDARTAPI cudaMemRangeGetAttribute(void* data, size_t dataSize, enum cudaMemRangeAttribute attribute,
                                               const void* devPtr, size_t count) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  const int attr = attribute;
  const CUresult r = query_mem_range_attrs_locked(s, &data, &dataSize, &attr, 1, reinterpret_cast<uintptr_t>(devPtr), count);
  return rt_ret(static_cast<cudaError_t>(static_cast<int>(r)));
}

cudaError_t CUDARTAPI cudaMemRangeGetAttributes(void** data, size_t* dataSizes, enum cudaMemRangeAttribute* attributes,
                                                size_t numAttributes, const void* devPtr, size_t count) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  const CUresult r = query_mem_range_attrs_locked(s, data, dataSizes, reinterpret_cast<const int*>(attributes), numAttributes,
                                                  reinterpret_cast<uintptr_t>(devPtr), count);
  return rt_ret(static_cast<cudaError_t>(static_cast<int>(r)));
}

cudaError_t CUDARTAPI cudaStreamAttachMemAsync(cudaStream_t stream, void* devPtr, size_t length, unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  (void)length;
  if (!devPtr) return rt_ret(cudaErrorInvalidValue);
  if (flags != cudaMemAttachGlobal && flags != cudaMemAttachHost && flags != cudaMemAttachSingle) {
    return rt_ret(cudaErrorInvalidValue);
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaCtxResetPersistingL2Cache(void) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamGetAttribute(cudaStream_t hStream, cudaStreamAttrID attr, cudaStreamAttrValue* value_out) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  StreamRecord* sr = stream_record_mut_locked(s, hStream);
  if (!sr) return rt_ret(cudaErrorInvalidResourceHandle);
  return rt_ret(static_cast<cudaError_t>(static_cast<int>(stream_get_attr_locked(*sr, static_cast<int>(attr), value_out))));
}

cudaError_t CUDARTAPI cudaStreamSetAttribute(cudaStream_t hStream, cudaStreamAttrID attr, const cudaStreamAttrValue* value) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  StreamRecord* sr = stream_record_mut_locked(s, hStream);
  if (!sr) return rt_ret(cudaErrorInvalidResourceHandle);
  return rt_ret(static_cast<cudaError_t>(static_cast<int>(stream_set_attr_locked(*sr, static_cast<int>(attr), value))));
}

cudaError_t CUDARTAPI cudaStreamCopyAttributes(cudaStream_t dst, cudaStream_t src) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  StreamRecord* d = stream_record_mut_locked(s, dst);
  StreamRecord* sr = stream_record_mut_locked(s, src);
  if (!d || !sr) return rt_ret(cudaErrorInvalidResourceHandle);
  d->sync_policy = sr->sync_policy;
  d->access_policy_window = sr->access_policy_window;
  d->mem_sync_domain_map = sr->mem_sync_domain_map;
  d->mem_sync_domain = sr->mem_sync_domain;
  return cudaSuccess;
}

/* ---- Runtime Device Symbols --------------------------------------------------------------- */

cudaError_t CUDARTAPI cudaGetSymbolAddress(void** devPtr, const void* symbol) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!devPtr) return rt_ret(cudaErrorInvalidValue);
  if (!symbol) return rt_ret(cudaErrorInvalidSymbol);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  *devPtr = const_cast<void*>(symbol);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGetSymbolSize(size_t* size, const void* symbol) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!size) return rt_ret(cudaErrorInvalidValue);
  if (!symbol) return rt_ret(cudaErrorInvalidSymbol);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (const AllocRecord* rec = s.find_alloc_locked(reinterpret_cast<uintptr_t>(symbol))) {
    *size = rec->size;
    return cudaSuccess;
  }
  return rt_ret(cudaErrorInvalidSymbol);
}

cudaError_t CUDARTAPI cudaMemcpyToSymbol(const void* symbol, const void* src, size_t count, size_t offset,
                                         enum cudaMemcpyKind kind) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!valid_memcpy_kind(kind)) return rt_ret(cudaErrorInvalidMemcpyDirection);
  if (!symbol) return rt_ret(cudaErrorInvalidSymbol);
  if (count == 0) return cudaSuccess;
  if (!src) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  uint8_t* dst = const_cast<uint8_t*>(static_cast<const uint8_t*>(symbol)) + offset;
  memmove(dst, src, count);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemcpyToSymbolAsync(const void* symbol, const void* src, size_t count, size_t offset,
                                              enum cudaMemcpyKind kind, cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!valid_memcpy_kind(kind)) return rt_ret(cudaErrorInvalidMemcpyDirection);
  if (!symbol) return rt_ret(cudaErrorInvalidSymbol);
  {
    RuntimeState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    (void)s.ensure_rt_ctx_locked();
    if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
    cudaError_t cerr = cudaSuccess;
    if (StreamRecord* cap = active_capture_stream_locked(s, stream, &cerr)) {
      uint8_t* dst = const_cast<uint8_t*>(static_cast<const uint8_t*>(symbol)) + offset;
      return rt_ret(capture_record_memcpy1d_locked(s, *cap, dst, src, count, kind));
    }
    if (cerr != cudaSuccess) return rt_ret(cerr);
  }
  return cudaMemcpyToSymbol(symbol, src, count, offset, kind);
}

cudaError_t CUDARTAPI cudaMemcpyFromSymbol(void* dst, const void* symbol, size_t count, size_t offset,
                                           enum cudaMemcpyKind kind) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!valid_memcpy_kind(kind)) return rt_ret(cudaErrorInvalidMemcpyDirection);
  if (!symbol) return rt_ret(cudaErrorInvalidSymbol);
  if (count == 0) return cudaSuccess;
  if (!dst) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  const uint8_t* src = static_cast<const uint8_t*>(symbol) + offset;
  memmove(dst, src, count);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemcpyFromSymbolAsync(void* dst, const void* symbol, size_t count, size_t offset,
                                                enum cudaMemcpyKind kind, cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!valid_memcpy_kind(kind)) return rt_ret(cudaErrorInvalidMemcpyDirection);
  if (!symbol) return rt_ret(cudaErrorInvalidSymbol);
  {
    RuntimeState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    (void)s.ensure_rt_ctx_locked();
    if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
    cudaError_t cerr = cudaSuccess;
    if (StreamRecord* cap = active_capture_stream_locked(s, stream, &cerr)) {
      const uint8_t* src = static_cast<const uint8_t*>(symbol) + offset;
      return rt_ret(capture_record_memcpy1d_locked(s, *cap, dst, src, count, kind));
    }
    if (cerr != cudaSuccess) return rt_ret(cerr);
  }
  return cudaMemcpyFromSymbol(dst, symbol, count, offset, kind);
}

/* ---- Runtime Peer Access & P2P ------------------------------------------------------------ */

cudaError_t CUDARTAPI cudaDeviceEnablePeerAccess(int peerDevice, unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (flags != 0) return rt_ret(cudaErrorInvalidValue);
  if (peerDevice < 0 || peerDevice >= kDeviceCount) return rt_ret(cudaErrorInvalidDevice);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  return rt_ret(cudaErrorPeerAccessUnsupported);
}

cudaError_t CUDARTAPI cudaDeviceDisablePeerAccess(int peerDevice) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (peerDevice < 0 || peerDevice >= kDeviceCount) return rt_ret(cudaErrorInvalidDevice);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  return rt_ret(cudaErrorPeerAccessNotEnabled);
}

cudaError_t CUDARTAPI cudaDeviceGetP2PAttribute(int* value, enum cudaDeviceP2PAttr attr, int srcDevice, int dstDevice) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!value) return rt_ret(cudaErrorInvalidValue);
  if (attr < cudaDevP2PAttrPerformanceRank || attr > cudaDevP2PAttrOnlyPartialNativeAtomicSupported) {
    return rt_ret(cudaErrorInvalidValue);
  }
  if (srcDevice < 0 || srcDevice >= kDeviceCount || dstDevice < 0 || dstDevice >= kDeviceCount || srcDevice == dstDevice) {
    return rt_ret(cudaErrorInvalidDevice);
  }
  *value = 0;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemcpyPeer(void* dst, int dstDevice, const void* src, int srcDevice, size_t count) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (dstDevice < 0 || dstDevice >= kDeviceCount || srcDevice < 0 || srcDevice >= kDeviceCount) {
    return rt_ret(cudaErrorInvalidDevice);
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const bool some = count != 0;
  const cudaError_t refused = some ? check_synchronous_copy_locked(s) : cudaSuccess;
  if (refused != cudaSuccess) return rt_ret(refused);
  (void)s.ensure_rt_ctx_locked();
  return rt_ret(do_memcpy_1d_locked(s, dst, src, count));
}

cudaError_t CUDARTAPI cudaMemcpyPeerAsync(void* dst, int dstDevice, const void* src, int srcDevice, size_t count,
                                         cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (dstDevice < 0 || dstDevice >= kDeviceCount || srcDevice < 0 || srcDevice >= kDeviceCount) {
    return rt_ret(cudaErrorInvalidDevice);
  }
  cudaError_t refused = cudaSuccess;
  if (capture_refuses(stream, &refused)) return rt_ret(refused);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  return rt_ret(do_memcpy_1d_locked(s, dst, src, count));
}

cudaError_t CUDARTAPI cudaMemcpy3DPeer(const struct cudaMemcpy3DPeerParms* p) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!p) return rt_ret(cudaErrorInvalidValue);
  if (p->srcDevice < 0 || p->srcDevice >= kDeviceCount || p->dstDevice < 0 || p->dstDevice >= kDeviceCount) {
    return rt_ret(cudaErrorInvalidDevice);
  }
  struct cudaMemcpy3DParms p3;
  memset(&p3, 0, sizeof(p3));
  p3.srcArray = p->srcArray;
  p3.srcPos = p->srcPos;
  p3.srcPtr = p->srcPtr;
  p3.dstArray = p->dstArray;
  p3.dstPos = p->dstPos;
  p3.dstPtr = p->dstPtr;
  p3.extent = p->extent;
  p3.kind = cudaMemcpyDeviceToDevice;
  return cudaMemcpy3D(&p3);
}

cudaError_t CUDARTAPI cudaMemcpy3DPeerAsync(const struct cudaMemcpy3DPeerParms* p, cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!p) return rt_ret(cudaErrorInvalidValue);
  if (p->srcDevice < 0 || p->srcDevice >= kDeviceCount || p->dstDevice < 0 || p->dstDevice >= kDeviceCount) {
    return rt_ret(cudaErrorInvalidDevice);
  }
  cudaError_t refused = cudaSuccess;
  if (capture_refuses(stream, &refused)) return rt_ret(refused);
  struct cudaMemcpy3DParms p3;
  memset(&p3, 0, sizeof(p3));
  p3.srcArray = p->srcArray;
  p3.srcPos = p->srcPos;
  p3.srcPtr = p->srcPtr;
  p3.dstArray = p->dstArray;
  p3.dstPos = p->dstPos;
  p3.dstPtr = p->dstPtr;
  p3.extent = p->extent;
  p3.kind = cudaMemcpyDeviceToDevice;
  return cudaMemcpy3DAsync(&p3, stream);
}

/* ---- Driver Memory Pools ------------------------------------------------------------------ */

CUresult CUDAAPI cuDeviceGetDefaultMemPool(CUmemoryPool* pool_out, CUdevice dev) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!pool_out) return CUDA_ERROR_INVALID_VALUE;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  (void)s.ensure_default_pool_locked();
  *pool_out = s.default_pool_handle();
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGetMemPool(CUmemoryPool* pool, CUdevice dev) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!pool) return CUDA_ERROR_INVALID_VALUE;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  (void)s.ensure_default_pool_locked();
  *pool = s.current_mempool;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceSetMemPool(CUdevice dev, CUmemoryPool pool) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  {  // beside a recording it is refused and ends it, before the arguments are looked at (gpuq job 2577)
    const cudaError_t refused = check_capture_global_sync_locked(s);
    if (refused != cudaSuccess) return rt_to_cu(refused);
  }
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  (void)s.ensure_default_pool_locked();
  auto pit = pool ? s.mempools.find(pool) : s.mempools.end();
  if (pit == s.mempools.end() || pit->second.is_imported ||
      pit->second.alloc_type != CU_MEM_ALLOCATION_TYPE_PINNED) return CUDA_ERROR_INVALID_VALUE;
  s.current_mempool = pool;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemGetDefaultMemPool(CUmemoryPool* pool_out, CUmemLocation* location, CUmemAllocationType type) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  if (!pool_out || !location || type != CU_MEM_ALLOCATION_TYPE_PINNED) return CUDA_ERROR_INVALID_VALUE;
  if (!valid_device_location_cu(location)) return CUDA_ERROR_INVALID_DEVICE;
  return cuDeviceGetDefaultMemPool(pool_out, location->id);
}

CUresult CUDAAPI cuMemGetMemPool(CUmemoryPool* pool, CUmemLocation* location, CUmemAllocationType type) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  if (!pool || !location || type != CU_MEM_ALLOCATION_TYPE_PINNED) return CUDA_ERROR_INVALID_VALUE;
  if (!valid_device_location_cu(location)) return CUDA_ERROR_INVALID_DEVICE;
  return cuDeviceGetMemPool(pool, location->id);
}

CUresult CUDAAPI cuMemSetMemPool(CUmemLocation* location, CUmemAllocationType type, CUmemoryPool pool) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  if (!location || type != CU_MEM_ALLOCATION_TYPE_PINNED) return CUDA_ERROR_INVALID_VALUE;
  if (!valid_device_location_cu(location)) return CUDA_ERROR_INVALID_DEVICE;
  return cuDeviceSetMemPool(location->id, pool);
}

CUresult CUDAAPI cuMemPoolCreate(CUmemoryPool* pool, const CUmemPoolProps* poolProps) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  {  // beside a recording it is refused and ends it, before the arguments are looked at (gpuq job 2577)
    const cudaError_t refused = check_capture_global_sync_locked(s);
    if (refused != cudaSuccess) return rt_to_cu(refused);
  }
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!pool || !poolProps) return CUDA_ERROR_INVALID_VALUE;
  if (poolProps->allocType != CU_MEM_ALLOCATION_TYPE_PINNED && poolProps->allocType != CU_MEM_ALLOCATION_TYPE_MANAGED) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (poolProps->location.type == CU_MEM_LOCATION_TYPE_DEVICE &&
      (poolProps->location.id < 0 || poolProps->location.id >= kDeviceCount)) {
    return CUDA_ERROR_INVALID_DEVICE;
  }
  if (poolProps->location.type != CU_MEM_LOCATION_TYPE_DEVICE &&
      !(poolProps->allocType == CU_MEM_ALLOCATION_TYPE_MANAGED && poolProps->location.type == CU_MEM_LOCATION_TYPE_NONE)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const CUmemoryPool h = reinterpret_cast<CUmemoryPool>(static_cast<uintptr_t>(s.next_pool_handle));
  s.next_pool_handle += 8u;
  MemPoolRecord rec;
  rec.is_default = false;
  rec.alloc_type = poolProps->allocType;
  rec.handle_types = poolProps->handleTypes;
  rec.location = poolProps->location;
  rec.max_size = poolProps->maxSize;
  rec.dev0_access = rec.alloc_type == CU_MEM_ALLOCATION_TYPE_MANAGED
                        ? CU_MEM_ACCESS_FLAGS_PROT_NONE : CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  if (rec.handle_types == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
    const int sfd = memfd_create("cuda_emu_mempool", MFD_CLOEXEC);
    if (sfd < 0) return CUDA_ERROR_OPERATING_SYSTEM;
    rec.shareable_fd = sfd;
    std::pair<uint64_t, uint64_t> ikey;
    if (fd_inode_key(sfd, &ikey)) s.mempool_inodes[ikey] = h;
  }
  s.mempools.emplace(h, rec);
  *pool = h;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemPoolDestroy(CUmemoryPool pool) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  {  // beside a recording it is refused and ends it, before the arguments are looked at (gpuq job 2577)
    const cudaError_t refused = check_capture_global_sync_locked(s);
    if (refused != cudaSuccess) return rt_to_cu(refused);
  }
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  auto it = pool ? s.mempools.find(pool) : s.mempools.end();
  if (it == s.mempools.end() || it->second.is_default) return CUDA_ERROR_INVALID_VALUE;
  if (it->second.shareable_fd >= 0) {
    std::pair<uint64_t, uint64_t> ikey;
    if (fd_inode_key(it->second.shareable_fd, &ikey)) s.mempool_inodes.erase(ikey);
    close(it->second.shareable_fd);
  }
  if (s.current_mempool == pool) s.current_mempool = s.default_pool_handle();
  s.mempools.erase(it);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemPoolTrimTo(CUmemoryPool pool, size_t minBytesToKeep) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  {  // beside a recording it is refused and ends it, before the arguments are looked at (gpuq job 2577)
    const cudaError_t refused = check_capture_global_sync_locked(s);
    if (refused != cudaSuccess) return rt_to_cu(refused);
  }
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  auto it = pool ? s.mempools.find(pool) : s.mempools.end();
  if (it == s.mempools.end()) return CUDA_ERROR_INVALID_VALUE;
  const uint64_t target = (it->second.used_cur > minBytesToKeep) ? it->second.used_cur : static_cast<uint64_t>(minBytesToKeep);
  if (it->second.reserved_cur > target) it->second.reserved_cur = target;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemPoolGetAttribute(CUmemoryPool pool, CUmemPool_attribute attr, void* value) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  {  // beside a recording it is refused and ends it, before the arguments are looked at (gpuq job 2577)
    const cudaError_t refused = check_capture_global_sync_locked(s);
    if (refused != cudaSuccess) return rt_to_cu(refused);
  }
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  auto it = pool ? s.mempools.find(pool) : s.mempools.end();
  if (it == s.mempools.end()) return CUDA_ERROR_INVALID_VALUE;
  return mempool_get_attr_locked(it->second, static_cast<int>(attr), value);
}

CUresult CUDAAPI cuMemPoolSetAttribute(CUmemoryPool pool, CUmemPool_attribute attr, void* value) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  {  // beside a recording it is refused and ends it, before the arguments are looked at (gpuq job 2577)
    const cudaError_t refused = check_capture_global_sync_locked(s);
    if (refused != cudaSuccess) return rt_to_cu(refused);
  }
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  auto it = pool ? s.mempools.find(pool) : s.mempools.end();
  if (it == s.mempools.end()) return CUDA_ERROR_INVALID_VALUE;
  return mempool_set_attr_locked(it->second, static_cast<int>(attr), value);
}

CUresult CUDAAPI cuMemPoolGetAccess(CUmemAccess_flags* flags, CUmemoryPool memPool, CUmemLocation* location) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!flags || !memPool || !location) return CUDA_ERROR_INVALID_VALUE;
  const auto it = s.mempools.find(memPool);
  if (it == s.mempools.end()) return CUDA_ERROR_INVALID_VALUE;
  switch (location->type) {
    case CU_MEM_LOCATION_TYPE_DEVICE:
      if (!valid_device_location_cu(location)) return CUDA_ERROR_INVALID_VALUE;
      *flags = it->second.dev0_access;
      return CUDA_SUCCESS;
    case CU_MEM_LOCATION_TYPE_HOST:
    case CU_MEM_LOCATION_TYPE_HOST_NUMA:
      // The supported Driver pool kinds expose no host access on native GB10.
      *flags = CU_MEM_ACCESS_FLAGS_PROT_NONE;
      return CUDA_SUCCESS;
    default:
      return CUDA_ERROR_INVALID_VALUE;
  }
}

CUresult CUDAAPI cuMemPoolSetAccess(CUmemoryPool pool, const CUmemAccessDesc* map, size_t count) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!pool || !map || count == 0) return CUDA_ERROR_INVALID_VALUE;
  const auto it = s.mempools.find(pool);
  if (it == s.mempools.end()) return CUDA_ERROR_INVALID_VALUE;
  auto& record = it->second;
  CUmemAccess_flags device_access = record.dev0_access;
  for (size_t i = 0; i < count; ++i) {
    const auto& desc = map[i];
    if (desc.location.type != CU_MEM_LOCATION_TYPE_DEVICE ||
        desc.flags == CU_MEM_ACCESS_FLAGS_PROT_READ) return CUDA_ERROR_NOT_SUPPORTED;
    if (!valid_device_location_cu(&desc.location)) return CUDA_ERROR_INVALID_DEVICE;
    if (desc.flags != CU_MEM_ACCESS_FLAGS_PROT_NONE &&
        desc.flags != CU_MEM_ACCESS_FLAGS_PROT_READWRITE) return CUDA_ERROR_INVALID_VALUE;
    if (record.alloc_type == CU_MEM_ALLOCATION_TYPE_PINNED &&
        desc.flags == CU_MEM_ACCESS_FLAGS_PROT_NONE) return CUDA_ERROR_INVALID_DEVICE;
    device_access = desc.flags;
  }
  record.dev0_access = device_access;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemAllocFromPoolAsync(CUdeviceptr* dptr, size_t bytesize, CUmemoryPool pool, CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  CUcontext owner = nullptr;
  if (!cu_require_init_and_object_ctx(s, cu_stream_owner_locked(s, hStream), &ctx, &owner, &err)) return err;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  if (dptr) *dptr = 0;
  if (!dptr || !pool) return CUDA_ERROR_INVALID_VALUE;
  auto it = s.mempools.find(pool);
  if (it == s.mempools.end() || it->second.is_imported) return CUDA_ERROR_INVALID_VALUE;
  void* p = nullptr;
  cudaError_t cerr = cudaSuccess;
  if (StreamRecord* cap = active_capture_stream_locked(s, hStream, &cerr)) {
    const cudaError_t recorded = capture_record_mem_alloc_locked(s, *cap, &p, bytesize, pool);
    if (recorded == cudaSuccess) *dptr = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(p));
    return rt_to_cu(recorded);
  }
  if (cerr != cudaSuccess) return rt_to_cu(cerr);
  const cudaError_t refused = check_capture_global_sync_locked(s);
  if (refused != cudaSuccess) {
    if (dptr) *dptr = 0;
    return rt_to_cu(refused);
  }
  const AllocKind kind = (it->second.alloc_type == CU_MEM_ALLOCATION_TYPE_MANAGED) ? AllocKind::Managed : AllocKind::Device;
  const cudaError_t r = do_alloc_locked(s, &p, bytesize, kind, 0u, owner, pool);
  if (r != cudaSuccess) return rt_to_cu(r);
  *dptr = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(p));
  return CUDA_SUCCESS;
}

/* ---- Driver Virtual Memory Management (VMM: real POSIX memfd + mmap + mprotect) ----------- */

static bool host_location_cu(const CUmemLocation& loc) {
  return loc.type == CU_MEM_LOCATION_TYPE_HOST || loc.type == CU_MEM_LOCATION_TYPE_HOST_NUMA;
}

// What a GB10 refuses before it looks at the address: wrong arguments first,
// then everything but the whole allocation.
static CUresult vmm_map_check_locked(const RuntimeState& s, CUdeviceptr ptr, size_t size, size_t offset,
                                     CUmemGenericAllocationHandle handle, unsigned long long flags) {
  const auto it = s.vmm_handles.find(handle);
  if (ptr == 0 || size == 0 || flags != 0 || it == s.vmm_handles.end() || it->second.refcount == 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  return offset != 0 || size != it->second.size ? CUDA_ERROR_NOT_SUPPORTED : CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemGetAllocationGranularity(size_t* granularity, const CUmemAllocationProp* prop,
                                               CUmemAllocationGranularity_flags option) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!granularity || !prop) return CUDA_ERROR_INVALID_VALUE;
  if (option != CU_MEM_ALLOC_GRANULARITY_MINIMUM && option != CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *granularity = kVmmGranularity;  // a GB10 does not look at the type or location
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemAddressReserve(CUdeviceptr* ptr, size_t size, size_t alignment, CUdeviceptr addr,
                                     unsigned long long flags) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!ptr || size == 0 || (size % kVmmGranularity) != 0 || flags != 0) return CUDA_ERROR_INVALID_VALUE;
  if (alignment != 0 && !is_pow2(alignment)) return CUDA_ERROR_INVALID_VALUE;
  if (alignment >= (size_t{1} << 58)) return CUDA_ERROR_INVALID_VALUE;
  if (alignment >= (size_t{1} << 47)) return CUDA_ERROR_OUT_OF_MEMORY;  // no such address
  const size_t eff_align = std::max<size_t>(alignment, kVmmGranularity);
  if (addr != 0 && (addr % eff_align) != 0) return CUDA_ERROR_INVALID_VALUE;

  const size_t reserve_len = size + eff_align;
  if (reserve_len < size) return CUDA_ERROR_OUT_OF_MEMORY;
  void* raw = mmap(reinterpret_cast<void*>(static_cast<uintptr_t>(addr)), reserve_len, PROT_NONE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (raw == MAP_FAILED) return CUDA_ERROR_OUT_OF_MEMORY;

  const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw);
  const uintptr_t aligned = (raw_addr + eff_align - 1u) & ~(eff_align - 1u);
  const size_t prefix = aligned - raw_addr;
  const size_t suffix = (raw_addr + reserve_len) - (aligned + size);
  if (prefix > 0) munmap(raw, prefix);
  if (suffix > 0) munmap(reinterpret_cast<void*>(aligned + size), suffix);

  s.vmm_reservations.emplace(aligned, VmmReservationRecord{aligned, size});
  *ptr = static_cast<CUdeviceptr>(aligned);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemAddressFree(CUdeviceptr ptr, size_t size) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  const uintptr_t base = static_cast<uintptr_t>(ptr);
  auto it = s.vmm_reservations.find(base);
  if (it == s.vmm_reservations.end() || it->second.size != size) return CUDA_ERROR_INVALID_VALUE;
  if (s.vmm_mapping_overlaps_locked(base, size)) return CUDA_ERROR_INVALID_VALUE;
  munmap(reinterpret_cast<void*>(base), size);
  s.vmm_reservations.erase(it);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemCreate(CUmemGenericAllocationHandle* handle, size_t size, const CUmemAllocationProp* prop,
                             unsigned long long flags) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!handle || !prop || size == 0 || (size % kVmmGranularity) != 0 || flags != 0) return CUDA_ERROR_INVALID_VALUE;
  const CUmemLocation& loc = prop->location;
  if (loc.type != CU_MEM_LOCATION_TYPE_DEVICE && !host_location_cu(loc)) return CUDA_ERROR_INVALID_VALUE;
  if (loc.type == CU_MEM_LOCATION_TYPE_HOST_NUMA && loc.id != 0) return CUDA_ERROR_INVALID_VALUE;
  if (!valid_device_location_cu(&loc)) return CUDA_ERROR_INVALID_DEVICE;
  if (prop->type != CU_MEM_ALLOCATION_TYPE_PINNED) return CUDA_ERROR_INVALID_VALUE;
  const unsigned int no_handle_types = CU_MEM_HANDLE_TYPE_WIN32 | CU_MEM_HANDLE_TYPE_WIN32_KMT | CU_MEM_HANDLE_TYPE_FABRIC;
  if ((prop->requestedHandleTypes & no_handle_types) != 0) return CUDA_ERROR_INVALID_VALUE;
  if (size > kDeviceTotalMem) return CUDA_ERROR_OUT_OF_MEMORY;
  const int fd = memfd_create("cuda_emu_vmm", MFD_CLOEXEC);
  if (fd < 0) return CUDA_ERROR_OPERATING_SYSTEM;
  if (ftruncate(fd, static_cast<off_t>(size)) != 0) {
    close(fd);
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  const CUmemGenericAllocationHandle h = s.next_vmm_handle++;
  VmmHandleRecord rec;
  rec.fd = fd;
  rec.size = size;
  rec.prop = *prop;
  rec.refcount = 1;
  s.vmm_handles.emplace(h, rec);
  std::pair<uint64_t, uint64_t> ikey;
  if (fd_inode_key(fd, &ikey)) s.vmm_inodes[ikey] = h;
  *handle = h;
  return CUDA_SUCCESS;
}

// A mapping can retain its allocation even after the last explicit handle
// reference is released. Retaining through that mapping revives the handle.
static void erase_unused_vmm_handle(RuntimeState& s,
                                    std::map<CUmemGenericAllocationHandle, VmmHandleRecord>::iterator it) {
  if (it->second.refcount != 0 || it->second.mapping_count != 0) return;
  const auto handle = it->first;
  if (it->second.fd >= 0) {
    std::pair<uint64_t, uint64_t> ikey;
    if (fd_inode_key(it->second.fd, &ikey)) {
      auto iit = s.vmm_inodes.find(ikey);
      if (iit != s.vmm_inodes.end() && iit->second == handle) s.vmm_inodes.erase(iit);
    }
    close(it->second.fd);
  }
  s.vmm_handles.erase(it);
}

CUresult CUDAAPI cuMemRelease(CUmemGenericAllocationHandle handle) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  auto it = s.vmm_handles.find(handle);
  if (it == s.vmm_handles.end() || it->second.refcount == 0) return CUDA_ERROR_INVALID_VALUE;
  --it->second.refcount;
  erase_unused_vmm_handle(s, it);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemMap(CUdeviceptr ptr, size_t size, size_t offset, CUmemGenericAllocationHandle handle,
                          unsigned long long flags) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  const CUresult bad = vmm_map_check_locked(s, ptr, size, offset, handle, flags);
  if (bad != CUDA_SUCCESS) return bad;
  const uintptr_t base = static_cast<uintptr_t>(ptr);
  if (base == 0 || size == 0 || (base % kVmmGranularity) != 0 || (size % kVmmGranularity) != 0 ||
      (offset % kVmmGranularity) != 0 || flags != 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  auto hit = s.vmm_handles.find(handle);
  if (hit == s.vmm_handles.end() || hit->second.refcount == 0) return CUDA_ERROR_INVALID_VALUE;
  if (offset > hit->second.size || size > hit->second.size - offset) return CUDA_ERROR_INVALID_VALUE;
  if (!s.find_vmm_reservation_locked(base, size)) return CUDA_ERROR_INVALID_VALUE;
  if (s.vmm_mapping_overlaps_locked(base, size)) return CUDA_ERROR_INVALID_VALUE;
  // GB10 supports mapping complete physical allocations at offset zero.
  if (offset != 0 || size != hit->second.size) return CUDA_ERROR_NOT_SUPPORTED;

  void* mapped = mmap(reinterpret_cast<void*>(base), size, PROT_NONE, MAP_SHARED | MAP_FIXED, hit->second.fd,
                      static_cast<off_t>(offset));
  if (mapped == MAP_FAILED) return CUDA_ERROR_OPERATING_SYSTEM;
  s.vmm_mappings.emplace(base, VmmMappingRecord{base, size, handle, offset, CU_MEM_ACCESS_FLAGS_PROT_NONE});
  ++hit->second.mapping_count;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemUnmap(CUdeviceptr ptr, size_t size) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  const uintptr_t base = static_cast<uintptr_t>(ptr);
  if (base == 0 || size == 0 || (base % kVmmGranularity) != 0 || (size % kVmmGranularity) != 0 ||
      size > UINTPTR_MAX - base || !s.find_vmm_reservation_locked(base, kVmmGranularity)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  // The range may span several mappings and holes, but must not cut a mapping. Check both ends before changing anything.
  const uintptr_t end = base + size;
  const VmmMappingRecord* head = s.find_vmm_mapping_locked(base);
  const VmmMappingRecord* tail = s.find_vmm_mapping_locked(end - 1u);
  if ((head && head->base != base) || (tail && tail->base + tail->size != end)) return CUDA_ERROR_INVALID_VALUE;
  for (auto it = s.vmm_mappings.lower_bound(base); it != s.vmm_mappings.end() && it->first < end;) {
    /* Restore PROT_NONE reservation backing so VA reservation remains intact. */
    void* res = mmap(reinterpret_cast<void*>(it->first), it->second.size, PROT_NONE,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    if (res == MAP_FAILED) return CUDA_ERROR_OPERATING_SYSTEM;
    // Each mapping holds its allocation; the allocation goes when its last mapping and handle are gone.
    const auto handle = s.vmm_handles.find(it->second.handle);
    it = s.vmm_mappings.erase(it);
    --handle->second.mapping_count;
    erase_unused_vmm_handle(s, handle);
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemSetAccess(CUdeviceptr ptr, size_t size, const CUmemAccessDesc* desc, size_t count) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  const uintptr_t base = static_cast<uintptr_t>(ptr);
  if (base == 0 || size == 0 || (base % kVmmGranularity) != 0 || (size % kVmmGranularity) != 0 || !desc || count == 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  CUmemAccess_flags desired = CU_MEM_ACCESS_FLAGS_PROT_NONE;
  bool applied = false, host_seen = false;  // a GB10 applies the entries before the first one for the host
  for (size_t i = 0; i < count; ++i) {
    const bool host = host_location_cu(desc[i].location);
    if (!host && !valid_device_location_cu(&desc[i].location)) return CUDA_ERROR_INVALID_VALUE;
    if (desc[i].flags != CU_MEM_ACCESS_FLAGS_PROT_NONE &&
        desc[i].flags != CU_MEM_ACCESS_FLAGS_PROT_READ &&
        desc[i].flags != CU_MEM_ACCESS_FLAGS_PROT_READWRITE) {
      return CUDA_ERROR_INVALID_VALUE;
    }
    if (host && desc[i].flags == CU_MEM_ACCESS_FLAGS_PROT_NONE) continue;  // the host has none already
    host_seen = host_seen || host;
    if (host_seen) continue;
    applied = true;
    desired = desc[i].flags;
  }
  // Access permissions change only for whole mappings. Validate every
  // mapping before touching host page protections or recorded access flags.
  if (size > UINTPTR_MAX - base) return CUDA_ERROR_INVALID_VALUE;
  uintptr_t cur = base;
  const uintptr_t end = base + size;
  std::vector<VmmMappingRecord*> touched;
  while (cur < end) {
    VmmMappingRecord* vm = s.find_vmm_mapping_mut_locked(cur);
    if (!vm || vm->base != cur || vm->size > end - cur) return CUDA_ERROR_INVALID_VALUE;
    touched.push_back(vm);
    cur += vm->size;
  }
  if (host_seen) {  // the mappings get the list one after the other, and it ends at the first one
    touched.resize(1);
    size = std::min(size, touched[0]->base + touched[0]->size - base);
  }
  if (!applied) return host_seen ? CUDA_ERROR_NOT_SUPPORTED : CUDA_SUCCESS;
  if (mprotect(reinterpret_cast<void*>(base), size, access_flags_to_prot(desired)) != 0) {
    return CUDA_ERROR_OPERATING_SYSTEM;
  }
  for (VmmMappingRecord* vm : touched) vm->access = desired;
  return host_seen ? CUDA_ERROR_NOT_SUPPORTED : CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemGetAccess(unsigned long long* flags, const CUmemLocation* location, CUdeviceptr ptr) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  // Outside of a reservation there are no flags. Memory of CUDA succeeds, other memory does not.
  const uintptr_t addr = static_cast<uintptr_t>(ptr);
  if (flags && location && addr != 0 && !s.find_vmm_reservation_locked(addr, 1u) &&
      (valid_device_location_cu(location) || location->type == CU_MEM_LOCATION_TYPE_HOST ||
       location->type == CU_MEM_LOCATION_TYPE_HOST_NUMA)) {
    *flags = 0;
    return s.find_alloc_locked(addr) || s.find_host_reg_locked(addr) ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
  }
  if (!flags || !location || ptr == 0) return CUDA_ERROR_INVALID_VALUE;
  if (!valid_device_location_cu(location) && !host_location_cu(*location)) return CUDA_ERROR_INVALID_DEVICE;
  *flags = 0;
  const VmmMappingRecord* vm = s.find_vmm_mapping_locked(static_cast<uintptr_t>(ptr));
  if (!vm) return CUDA_ERROR_INVALID_VALUE;
  // The host sees what the device sees. A NUMA node has no access of its own.
  if (location->type != CU_MEM_LOCATION_TYPE_HOST_NUMA) *flags = static_cast<unsigned long long>(vm->access);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemGetAllocationPropertiesFromHandle(CUmemAllocationProp* prop, CUmemGenericAllocationHandle handle) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!prop) return CUDA_ERROR_INVALID_VALUE;
  auto it = s.vmm_handles.find(handle);
  if (it == s.vmm_handles.end() || it->second.refcount == 0) return CUDA_ERROR_INVALID_VALUE;
  *prop = it->second.prop;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemRetainAllocationHandle(CUmemGenericAllocationHandle* handle, void* addr) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!handle || !addr) return CUDA_ERROR_INVALID_VALUE;
  const VmmMappingRecord* vm = s.find_vmm_mapping_locked(reinterpret_cast<uintptr_t>(addr));
  if (!vm) return CUDA_ERROR_INVALID_VALUE;
  auto hit = s.vmm_handles.find(vm->handle);
  if (hit == s.vmm_handles.end()) return CUDA_ERROR_INVALID_VALUE;
  hit->second.refcount++;
  *handle = vm->handle;
  return CUDA_SUCCESS;
}

/* ---- Driver Managed Memory, Context & Device Extensions ----------------------------------- */

CUresult CUDAAPI cuMemAdvise_v2(CUdeviceptr devPtr, size_t count, CUmem_advise advice, CUmemLocation location) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  {  // beside a recording it is refused and ends it, before the arguments are looked at (gpuq job 2577)
    const cudaError_t refused = check_capture_global_sync_locked(s);
    if (refused != cudaSuccess) return rt_to_cu(refused);
  }
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  return rt_to_cu(advise_locked(s, static_cast<uintptr_t>(devPtr), count, advice, location.type, location.id));
}

CUresult CUDAAPI cuMemPrefetchAsync_v2(CUdeviceptr devPtr, size_t count, CUmemLocation location, unsigned int flags,
                                       CUstream hStream) {
  cudaError_t refused = cudaSuccess;
  if (flags == 0 && capture_refuses(hStream, &refused)) return rt_to_cu(refused);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  if (devPtr == 0 || count == 0 || flags != 0) return CUDA_ERROR_INVALID_VALUE;
  if (location.type == CU_MEM_LOCATION_TYPE_DEVICE && (location.id < 0 || location.id >= kDeviceCount)) {
    return CUDA_ERROR_INVALID_DEVICE;
  }
  const int id = location.type == CU_MEM_LOCATION_TYPE_HOST ? CU_DEVICE_CPU : location.id;
  return rt_to_cu(prefetch_locked(s, static_cast<uintptr_t>(devPtr), count, location.type, id));
}

CUresult CUDAAPI cuMemRangeGetAttribute(void* data, size_t dataSize, CUmem_range_attribute attribute, CUdeviceptr devPtr,
                                        size_t count) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  const int attr = attribute;
  return query_mem_range_attrs_locked(s, &data, &dataSize, &attr, 1, static_cast<uintptr_t>(devPtr), count);
}

CUresult CUDAAPI cuMemRangeGetAttributes(void** data, size_t* dataSizes, CUmem_range_attribute* attributes,
                                         size_t numAttributes, CUdeviceptr devPtr, size_t count) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  return query_mem_range_attrs_locked(s, data, dataSizes, reinterpret_cast<const int*>(attributes), numAttributes,
                                      static_cast<uintptr_t>(devPtr), count);
}

CUresult CUDAAPI cuStreamAttachMemAsync(CUstream hStream, CUdeviceptr dptr, size_t length, unsigned int flags) {
  (void)length;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  {  // beside a recording it is refused and ends it, before the arguments are looked at (gpuq job 2577)
    const cudaError_t refused = check_capture_global_sync_locked(s);
    if (refused != cudaSuccess) return rt_to_cu(refused);
  }
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  if (dptr == 0) return CUDA_ERROR_INVALID_VALUE;
  if (flags != CU_MEM_ATTACH_GLOBAL && flags != CU_MEM_ATTACH_HOST && flags != CU_MEM_ATTACH_SINGLE) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxResetPersistingL2Cache(void) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxGetId(CUcontext ctx, unsigned long long* ctxId) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!ctxId) return CUDA_ERROR_INVALID_VALUE;
  CUcontext target = ctx ? ctx : (g_tls.ctx_stack.empty() ? nullptr : g_tls.ctx_stack.back());
  auto it = target ? s.contexts.find(target) : s.contexts.end();
  if (it == s.contexts.end()) {
    return target == s.primary_ctx_handle() ? CUDA_ERROR_CONTEXT_IS_DESTROYED : CUDA_ERROR_INVALID_CONTEXT;
  }
  *ctxId = static_cast<unsigned long long>(it->second.ctx_id);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxSetFlags(unsigned int flags) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!valid_context_flags(flags)) return CUDA_ERROR_INVALID_VALUE;
  /* A context keeps or lacks MAP_HOST as it was made. */
  ctx->flags = (flags & ~static_cast<unsigned int>(CU_CTX_MAP_HOST)) | (ctx->flags & CU_CTX_MAP_HOST);
  ctx->own_sync_memops = flags & CU_CTX_SYNC_MEMOPS;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxRecordEvent(CUcontext hCtx, CUevent hEvent) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!hCtx || s.contexts.find(hCtx) == s.contexts.end()) return CUDA_ERROR_INVALID_CONTEXT;
  const auto made = s.events.find(hEvent);
  if (made != s.events.end() && !event_of_context_locked(made->second, hCtx)) return CUDA_ERROR_INVALID_HANDLE;
  auto eit = hEvent ? s.events.find(hEvent) : s.events.end();
  if (eit == s.events.end()) return CUDA_ERROR_INVALID_HANDLE;
  set_event_recording(eit->second);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxWaitEvent(CUcontext hCtx, CUevent hEvent) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!hCtx || s.contexts.find(hCtx) == s.contexts.end()) return CUDA_ERROR_INVALID_CONTEXT;
  if (!hEvent || s.events.find(hEvent) == s.events.end()) return CUDA_ERROR_INVALID_HANDLE;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceComputeCapability(int* major, int* minor, CUdevice dev) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!major || !minor) return CUDA_ERROR_INVALID_VALUE;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  *major = 12;
  *minor = 1;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGetProperties(CUdevprop* prop, CUdevice dev) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!prop) return CUDA_ERROR_INVALID_VALUE;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  prop->maxThreadsPerBlock = 1024;
  prop->maxThreadsDim[0] = 1024;
  prop->maxThreadsDim[1] = 1024;
  prop->maxThreadsDim[2] = 64;
  prop->maxGridSize[0] = 2147483647;
  prop->maxGridSize[1] = 65535;
  prop->maxGridSize[2] = 65535;
  prop->sharedMemPerBlock = 49152;
  prop->totalConstantMemory = 65536;
  prop->SIMDWidth = 32;
  prop->memPitch = 2147483647;
  prop->regsPerBlock = 65536;
  prop->clockRate = 2418000;
  prop->textureAlign = 512;
  return CUDA_SUCCESS;
}

/* ---- Driver Stream Memory Operations & Stream Attributes ---------------------------------- */

CUresult CUDAAPI cuStreamWaitValue32_v2(CUstream stream, CUdeviceptr addr, cuuint32_t value, unsigned int flags) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_object_ctx(s, cu_stream_owner_locked(s, stream), &ctx, nullptr, &err)) return err;
  if (!s.valid_stream_locked(stream)) return CUDA_ERROR_INVALID_HANDLE;
  cudaError_t cerr = cudaSuccess;
  if (StreamRecord* cap = active_capture_stream_locked(s, stream, &cerr)) return rt_to_cu(capture_record_value_locked(s, *cap, CU_STREAM_MEM_OP_WAIT_VALUE_32, addr, value, flags));
  if (cerr != cudaSuccess) return rt_to_cu(cerr);
  return eval_wait32(addr, value, flags);
}

CUresult CUDAAPI cuStreamWaitValue64_v2(CUstream stream, CUdeviceptr addr, cuuint64_t value, unsigned int flags) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!s.valid_stream_locked(stream)) return CUDA_ERROR_INVALID_HANDLE;
  cudaError_t cerr = cudaSuccess;
  if (StreamRecord* cap = active_capture_stream_locked(s, stream, &cerr)) return rt_to_cu(capture_record_value_locked(s, *cap, CU_STREAM_MEM_OP_WAIT_VALUE_64, addr, value, flags));
  if (cerr != cudaSuccess) return rt_to_cu(cerr);
  return eval_wait64(addr, value, flags);
}

CUresult CUDAAPI cuStreamWriteValue32_v2(CUstream stream, CUdeviceptr addr, cuuint32_t value, unsigned int flags) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_object_ctx(s, cu_stream_owner_locked(s, stream), &ctx, nullptr, &err)) return err;
  if (!s.valid_stream_locked(stream)) return CUDA_ERROR_INVALID_HANDLE;
  cudaError_t cerr = cudaSuccess;
  if (StreamRecord* cap = active_capture_stream_locked(s, stream, &cerr)) return rt_to_cu(capture_record_value_locked(s, *cap, CU_STREAM_MEM_OP_WRITE_VALUE_32, addr, value, flags));
  if (cerr != cudaSuccess) return rt_to_cu(cerr);
  return eval_write32(addr, value, flags);
}

CUresult CUDAAPI cuStreamWriteValue64_v2(CUstream stream, CUdeviceptr addr, cuuint64_t value, unsigned int flags) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!s.valid_stream_locked(stream)) return CUDA_ERROR_INVALID_HANDLE;
  cudaError_t cerr = cudaSuccess;
  if (StreamRecord* cap = active_capture_stream_locked(s, stream, &cerr)) return rt_to_cu(capture_record_value_locked(s, *cap, CU_STREAM_MEM_OP_WRITE_VALUE_64, addr, value, flags));
  if (cerr != cudaSuccess) return rt_to_cu(cerr);
  return eval_write64(addr, value, flags);
}

CUresult CUDAAPI cuStreamBatchMemOp_v2(CUstream stream, unsigned int count, CUstreamBatchMemOpParams* paramArray,
                                       unsigned int flags) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!s.valid_stream_locked(stream)) return CUDA_ERROR_INVALID_HANDLE;
  if (flags != 0 || (count > 0 && !paramArray)) return CUDA_ERROR_INVALID_VALUE;
  cudaError_t cerr = cudaSuccess;
  if (StreamRecord* cap = active_capture_stream_locked(s, stream, &cerr)) {
    return rt_to_cu(capture_record_batch_memop_locked(s, *cap, count, paramArray, flags));
  }
  if (cerr != cudaSuccess) return rt_to_cu(cerr);
  return exec_batch_memop_array_locked(count, paramArray, flags);
}

CUresult CUDAAPI cuStreamGetAttribute(CUstream hStream, CUstreamAttrID attr, CUstreamAttrValue* value_out) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  StreamRecord* sr = stream_record_mut_locked(s, hStream);
  if (!sr) return CUDA_ERROR_INVALID_HANDLE;
  return stream_get_attr_locked(*sr, static_cast<int>(attr), value_out);
}

CUresult CUDAAPI cuStreamSetAttribute(CUstream hStream, CUstreamAttrID attr, const CUstreamAttrValue* value) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  StreamRecord* sr = stream_record_mut_locked(s, hStream);
  if (!sr) return CUDA_ERROR_INVALID_HANDLE;
  return stream_set_attr_locked(*sr, static_cast<int>(attr), value);
}

CUresult CUDAAPI cuStreamCopyAttributes(CUstream dst, CUstream src) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_object_ctx(s, cu_stream_owner_locked(s, dst), &ctx, nullptr, &err)) return err;
  StreamRecord* d = stream_record_mut_locked(s, dst);
  StreamRecord* sr = stream_record_mut_locked(s, src);
  if (!d || !sr) return CUDA_ERROR_INVALID_HANDLE;
  d->priority = sr->priority;
  d->sync_policy = sr->sync_policy;
  d->access_policy_window = sr->access_policy_window;
  d->mem_sync_domain_map = sr->mem_sync_domain_map;
  d->mem_sync_domain = sr->mem_sync_domain;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamGetDevice(CUstream hStream, CUdevice* device) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_object_ctx(s, cu_stream_owner_locked(s, hStream), &ctx, nullptr, &err)) return err;
  if (!device) return CUDA_ERROR_INVALID_VALUE;
  if (s.is_builtin_stream(hStream)) {
    *device = ctx->dev;
    return CUDA_SUCCESS;
  }
  auto it = s.streams.find(hStream);
  if (it == s.streams.end()) return CUDA_ERROR_INVALID_HANDLE;
  *device = it->second.device;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamGetCtx_v2(CUstream hStream, CUcontext* pCtx, CUgreenCtx* pGreenCtx) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_object_ctx(s, cu_stream_owner_locked(s, hStream), &ctx, nullptr, &err)) return err;
  if (pGreenCtx) *pGreenCtx = nullptr;
  if (s.is_builtin_stream(hStream)) {
    if (pCtx) *pCtx = g_tls.ctx_stack.back();
    return CUDA_SUCCESS;
  }
  auto it = s.streams.find(hStream);
  if (it == s.streams.end()) return CUDA_ERROR_INVALID_HANDLE;
  if (it->second.green_ctx) {
    if (pCtx) *pCtx = s.primary_ctx_handle();
    if (pGreenCtx) *pGreenCtx = it->second.green_ctx;
    return CUDA_SUCCESS;
  }
  if (pCtx) *pCtx = it->second.ctx;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamGetCtx_v2_ptsz(CUstream hStream, CUcontext* pCtx, CUgreenCtx* pGreenCtx) {
  return cuStreamGetCtx_v2(hStream ? hStream : CU_STREAM_PER_THREAD, pCtx, pGreenCtx);
}

/* ---- Driver Peer Access & P2P ------------------------------------------------------------- */

CUresult CUDAAPI cuCtxEnablePeerAccess(CUcontext peerContext, unsigned int Flags) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (Flags != 0) return CUDA_ERROR_INVALID_VALUE;
  if (!peerContext || s.contexts.find(peerContext) == s.contexts.end()) return CUDA_ERROR_INVALID_CONTEXT;
  return CUDA_ERROR_PEER_ACCESS_UNSUPPORTED;
}

CUresult CUDAAPI cuCtxDisablePeerAccess(CUcontext peerContext) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!peerContext || s.contexts.find(peerContext) == s.contexts.end()) return CUDA_ERROR_INVALID_CONTEXT;
  return CUDA_ERROR_PEER_ACCESS_NOT_ENABLED;
}

CUresult CUDAAPI cuDeviceGetP2PAttribute(int* value, CUdevice_P2PAttribute attrib, CUdevice srcDevice, CUdevice dstDevice) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!value) return CUDA_ERROR_INVALID_VALUE;
  if (attrib < CU_DEVICE_P2P_ATTRIBUTE_PERFORMANCE_RANK ||
      attrib > CU_DEVICE_P2P_ATTRIBUTE_ONLY_PARTIAL_NATIVE_ATOMIC_SUPPORTED) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (srcDevice < 0 || srcDevice >= kDeviceCount || dstDevice < 0 || dstDevice >= kDeviceCount || srcDevice == dstDevice) {
    return CUDA_ERROR_INVALID_DEVICE;
  }
  *value = 0;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemcpyPeer(CUdeviceptr dstDevice, CUcontext dstContext, CUdeviceptr srcDevice, CUcontext srcContext,
                              size_t ByteCount) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const cudaError_t refused = check_synchronous_copy_locked(s);
  if (refused != cudaSuccess) return rt_to_cu(refused);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!dstContext || s.contexts.find(dstContext) == s.contexts.end() ||
      !srcContext || s.contexts.find(srcContext) == s.contexts.end()) {
    return CUDA_ERROR_INVALID_CONTEXT;
  }
  return rt_to_cu(do_memcpy_1d_locked(s, reinterpret_cast<void*>(static_cast<uintptr_t>(dstDevice)),
                                      reinterpret_cast<const void*>(static_cast<uintptr_t>(srcDevice)), ByteCount));
}

CUresult CUDAAPI cuMemcpyPeerAsync(CUdeviceptr dstDevice, CUcontext dstContext, CUdeviceptr srcDevice, CUcontext srcContext,
                                   size_t ByteCount, CUstream hStream) {
  cudaError_t refused = cudaSuccess;
  if (capture_refuses(hStream, &refused)) return rt_to_cu(refused);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  if (!dstContext || s.contexts.find(dstContext) == s.contexts.end() ||
      !srcContext || s.contexts.find(srcContext) == s.contexts.end()) {
    return CUDA_ERROR_INVALID_CONTEXT;
  }
  return rt_to_cu(do_memcpy_1d_locked(s, reinterpret_cast<void*>(static_cast<uintptr_t>(dstDevice)),
                                      reinterpret_cast<const void*>(static_cast<uintptr_t>(srcDevice)), ByteCount));
}

CUresult CUDAAPI cuMemcpy3DPeer(const CUDA_MEMCPY3D_PEER* pCopy) {
  if (!pCopy) return CUDA_ERROR_INVALID_VALUE;
  {
    RuntimeState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    ContextRecord* ctx = nullptr;
    CUresult err = CUDA_SUCCESS;
    if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
    if (pCopy->srcMemoryType == CU_MEMORYTYPE_DEVICE &&
        (!pCopy->srcContext || s.contexts.find(pCopy->srcContext) == s.contexts.end())) {
      return CUDA_ERROR_INVALID_CONTEXT;
    }
    if (pCopy->dstMemoryType == CU_MEMORYTYPE_DEVICE &&
        (!pCopy->dstContext || s.contexts.find(pCopy->dstContext) == s.contexts.end())) {
      return CUDA_ERROR_INVALID_CONTEXT;
    }
  }
  CUDA_MEMCPY3D c3;
  memset(&c3, 0, sizeof(c3));
  c3.srcXInBytes = pCopy->srcXInBytes;
  c3.srcY = pCopy->srcY;
  c3.srcZ = pCopy->srcZ;
  c3.srcLOD = pCopy->srcLOD;
  c3.srcMemoryType = pCopy->srcMemoryType;
  c3.srcHost = pCopy->srcHost;
  c3.srcDevice = pCopy->srcDevice;
  c3.srcArray = pCopy->srcArray;
  c3.srcPitch = pCopy->srcPitch;
  c3.srcHeight = pCopy->srcHeight;
  c3.dstXInBytes = pCopy->dstXInBytes;
  c3.dstY = pCopy->dstY;
  c3.dstZ = pCopy->dstZ;
  c3.dstLOD = pCopy->dstLOD;
  c3.dstMemoryType = pCopy->dstMemoryType;
  c3.dstHost = pCopy->dstHost;
  c3.dstDevice = pCopy->dstDevice;
  c3.dstArray = pCopy->dstArray;
  c3.dstPitch = pCopy->dstPitch;
  c3.dstHeight = pCopy->dstHeight;
  c3.WidthInBytes = pCopy->WidthInBytes;
  c3.Height = pCopy->Height;
  c3.Depth = pCopy->Depth;
  return cuMemcpy3D_v2(&c3);
}

CUresult CUDAAPI cuMemcpy3DPeerAsync(const CUDA_MEMCPY3D_PEER* pCopy, CUstream hStream) {
  cudaError_t refused = cudaSuccess;
  if (capture_refuses(hStream, &refused)) return rt_to_cu(refused);
  {
    RuntimeState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    ContextRecord* ctx = nullptr;
    CUresult err = CUDA_SUCCESS;
    if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
    if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  }
  return cuMemcpy3DPeer(pCopy);
}

/* ============================================================================================
 * Graph, Stream Capture, Batch Memcpy, Atomic Capabilities & Context Affinity Engine (PR 3)
 * ============================================================================================ */
}  // extern "C"

namespace {

static CUresult exec_batch_memop_array_locked(unsigned int count, const CUstreamBatchMemOpParams* paramArray,
                                              unsigned int flags) {
  if (flags != 0 || (count > 0 && !paramArray)) return CUDA_ERROR_INVALID_VALUE;
  for (unsigned int i = 0; i < count; ++i) {
    const CUstreamBatchMemOpParams& p = paramArray[i];
    CUresult r = CUDA_SUCCESS;
    switch (p.operation) {
      case CU_STREAM_MEM_OP_WAIT_VALUE_32:
        r = eval_wait32(p.waitValue.address, p.waitValue.value, p.waitValue.flags);
        break;
      case CU_STREAM_MEM_OP_WRITE_VALUE_32:
        r = eval_write32(p.writeValue.address, p.writeValue.value, p.writeValue.flags);
        break;
      case CU_STREAM_MEM_OP_WAIT_VALUE_64:
        r = eval_wait64(p.waitValue.address, p.waitValue.value64, p.waitValue.flags);
        break;
      case CU_STREAM_MEM_OP_WRITE_VALUE_64:
        r = eval_write64(p.writeValue.address, p.writeValue.value64, p.writeValue.flags);
        break;
      case CU_STREAM_MEM_OP_FLUSH_REMOTE_WRITES:
        if (p.flushRemoteWrites.flags != 0) return CUDA_ERROR_INVALID_VALUE;
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        break;
      case CU_STREAM_MEM_OP_BARRIER:
        if (p.memoryBarrier.flags != CU_STREAM_MEMORY_BARRIER_TYPE_SYS &&
            p.memoryBarrier.flags != CU_STREAM_MEMORY_BARRIER_TYPE_GPU) {
          return CUDA_ERROR_INVALID_VALUE;
        }
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        break;
      case CU_STREAM_MEM_OP_ATOMIC_REDUCTION: {
        if (p.atomicReduction.flags != 0 || p.atomicReduction.address == 0) return CUDA_ERROR_INVALID_VALUE;
        if (p.atomicReduction.dataType == CU_STREAM_ATOMIC_REDUCTION_UNSIGNED_32) {
          if ((p.atomicReduction.address & 3u) != 0u) return CUDA_ERROR_INVALID_VALUE;
          uint32_t* ptr = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(p.atomicReduction.address));
          const uint32_t v = static_cast<uint32_t>(p.atomicReduction.value);
          if (p.atomicReduction.reductionOp == CU_STREAM_ATOMIC_REDUCTION_OP_ADD) __atomic_fetch_add(ptr, v, __ATOMIC_SEQ_CST);
          else if (p.atomicReduction.reductionOp == CU_STREAM_ATOMIC_REDUCTION_OP_AND) __atomic_fetch_and(ptr, v, __ATOMIC_SEQ_CST);
          else if (p.atomicReduction.reductionOp == CU_STREAM_ATOMIC_REDUCTION_OP_OR) __atomic_fetch_or(ptr, v, __ATOMIC_SEQ_CST);
          else return CUDA_ERROR_INVALID_VALUE;
        } else if (p.atomicReduction.dataType == CU_STREAM_ATOMIC_REDUCTION_UNSIGNED_64) {
          if ((p.atomicReduction.address & 7u) != 0u) return CUDA_ERROR_INVALID_VALUE;
          uint64_t* ptr = reinterpret_cast<uint64_t*>(static_cast<uintptr_t>(p.atomicReduction.address));
          const uint64_t v = p.atomicReduction.value;
          if (p.atomicReduction.reductionOp == CU_STREAM_ATOMIC_REDUCTION_OP_ADD) __atomic_fetch_add(ptr, v, __ATOMIC_SEQ_CST);
          else if (p.atomicReduction.reductionOp == CU_STREAM_ATOMIC_REDUCTION_OP_AND) __atomic_fetch_and(ptr, v, __ATOMIC_SEQ_CST);
          else if (p.atomicReduction.reductionOp == CU_STREAM_ATOMIC_REDUCTION_OP_OR) __atomic_fetch_or(ptr, v, __ATOMIC_SEQ_CST);
          else return CUDA_ERROR_INVALID_VALUE;
        } else {
          return CUDA_ERROR_INVALID_VALUE;
        }
        break;
      }
      default:
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (r != CUDA_SUCCESS) return r;
  }
  return CUDA_SUCCESS;
}

static void invalidate_capture_id_locked(RuntimeState& s, uint64_t cap_id) {
  if (cap_id == 0) return;
  for (auto& kv : s.streams) {
    if (kv.second.capture_id == cap_id && kv.second.capture_status == cudaStreamCaptureStatusActive) {
      kv.second.capture_status = cudaStreamCaptureStatusInvalidated;
    }
  }
}

// Synchronous copies and sets use the default stream, which waits for all streams that are not CU_STREAM_NON_BLOCKING.
// While such a stream records, they are refused and end the recording. It stays an error until cuStreamEndCapture.
static cudaError_t check_synchronous_copy_locked(RuntimeState& s) {
  cudaError_t r = cudaSuccess;
  for (auto& kv : s.streams) {
    if (kv.second.capture_status == cudaStreamCaptureStatusNone || (kv.second.flags & CU_STREAM_NON_BLOCKING) != 0) continue;
    invalidate_capture_id_locked(s, kv.second.capture_id);
    r = cudaErrorStreamCaptureImplicit;
  }
  return r;
}

static cudaError_t check_capture_global_sync_locked(RuntimeState& s) {
  cudaError_t r = cudaSuccess;
  for (auto& kv : s.streams) {
    const StreamRecord& sr = kv.second;
    if (sr.capture_status == cudaStreamCaptureStatusNone || !sr.capture_origin) continue;
    // Allocations, frees and waits end recordings in global mode, and in thread-local mode those of the same thread.
    if (sr.capture_mode == cudaStreamCaptureModeRelaxed) continue;
    if (sr.capture_mode == cudaStreamCaptureModeThreadLocal && sr.capture_thread != &g_tls) continue;
    invalidate_capture_id_locked(s, sr.capture_id);
    r = cudaErrorStreamCaptureUnsupported;
  }
  return r;
}

// A wait for all work of the context ends each recording, whatever its mode and thread. With a context, only the
// recordings of that context: cuCtxSynchronize leaves those of another context (gpuq job 2577).
static cudaError_t check_capture_context_sync_locked(RuntimeState& s, CUcontext only) {
  cudaError_t r = cudaSuccess;
  for (auto& kv : s.streams) {
    if (kv.second.capture_status == cudaStreamCaptureStatusNone) continue;
    if (only && kv.second.ctx != only) continue;
    invalidate_capture_id_locked(s, kv.second.capture_id);
    r = cudaErrorStreamCaptureUnsupported;
  }
  return r;
}

// The default stream waits for all streams that are not CU_STREAM_NON_BLOCKING. While such a stream records, no call can
// use the default stream, and one that tries ends the recording. The error stays until cuStreamEndCapture.
static cudaError_t check_default_stream_locked(RuntimeState& s, CUstream stream) {
  if (stream != nullptr && stream != CU_STREAM_LEGACY) return cudaSuccess;
  cudaError_t r = cudaSuccess;
  for (auto& kv : s.streams) {
    if (kv.second.capture_status == cudaStreamCaptureStatusNone || (kv.second.flags & CU_STREAM_NON_BLOCKING) != 0) continue;
    invalidate_capture_id_locked(s, kv.second.capture_id);
    r = cudaErrorStreamCaptureImplicit;
  }
  return r;
}

static cudaError_t check_capture_sync_locked(RuntimeState& s, CUstream stream) {
  const cudaError_t implicit = check_default_stream_locked(s, stream);
  if (implicit != cudaSuccess) return implicit;
  auto it = s.streams.find(stream);
  if (it != s.streams.end()) {
    if (it->second.capture_status == cudaStreamCaptureStatusActive) {
      invalidate_capture_id_locked(s, it->second.capture_id);
      return cudaErrorStreamCaptureUnsupported;
    }
    if (it->second.capture_status == cudaStreamCaptureStatusInvalidated) {
      return cudaErrorStreamCaptureInvalidated;
    }
  }
  return check_capture_global_sync_locked(s);
}

static StreamRecord* active_capture_stream_locked(RuntimeState& s, CUstream stream, cudaError_t* out_err) {
  *out_err = check_default_stream_locked(s, stream);
  if (*out_err != cudaSuccess) return nullptr;
  auto it = s.streams.find(stream);
  if (it == s.streams.end()) return nullptr;
  if (it->second.capture_status == cudaStreamCaptureStatusActive) return &it->second;
  if (it->second.capture_status == cudaStreamCaptureStatusInvalidated) {
    *out_err = cudaErrorStreamCaptureInvalidated;
  }
  return nullptr;
}

static bool capture_refuses(CUstream stream, cudaError_t* rc) {
  if (g_tls.in_callback) return false;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (StreamRecord* cap = active_capture_stream_locked(s, stream, rc)) {
    invalidate_capture_id_locked(s, cap->capture_id);
    *rc = cudaErrorStreamCaptureUnsupported;
  }
  return *rc != cudaSuccess;
}

/* Whether bytes that start in an allocation also end in it. Other memory is left to the launch. */
static bool graph_range_fits_locked(const RuntimeState& s, uintptr_t addr, size_t bytes) {
  const AllocRecord* rec = s.find_alloc_locked(addr);
  return !rec || bytes <= rec->size - (addr - reinterpret_cast<uintptr_t>(rec->ptr));
}

/* What GB10 looks at when a set or a copy goes into a graph. */
static bool graph_memset_fits_locked(const RuntimeState& s, const CUDA_MEMSET_NODE_PARAMS& p) {
  const size_t e = p.elementSize;
  if ((e != 1u && e != 2u && e != 4u) || p.dst == 0 || p.dst % e != 0 || p.width == 0 || p.height == 0) return false;
  size_t row = 0, span = 0;
  if (__builtin_mul_overflow(p.width, e, &row)) return false;
  if (p.height > 1u && (p.pitch < row || p.pitch % e != 0)) return false;
  if (__builtin_mul_overflow(p.height - 1u, p.height > 1u ? p.pitch : 0u, &span) || __builtin_add_overflow(span, row, &span)) return false;
  return graph_range_fits_locked(s, static_cast<uintptr_t>(p.dst), span);
}

static CUresult graph_copy_check_locked(const RuntimeState& s, const CUDA_MEMCPY3D& p) {
  if (p.WidthInBytes == 0 || p.Height == 0 || p.Depth == 0) return CUDA_ERROR_INVALID_VALUE;
  bool array = false;
  auto side = [&](CUmemorytype type, const void* host, CUdeviceptr dev, CUarray arr, size_t x, size_t y, size_t z, size_t pitch, size_t height) {
    if (type == CU_MEMORYTYPE_ARRAY) {
      array = true;
      return arr != nullptr;
    }
    if (type != CU_MEMORYTYPE_HOST && type != CU_MEMORYTYPE_DEVICE && type != CU_MEMORYTYPE_UNIFIED) return false;
    const uintptr_t base = type == CU_MEMORYTYPE_HOST ? reinterpret_cast<uintptr_t>(host) : static_cast<uintptr_t>(dev);
    if (base == 0 || !cu_box_fits(x, p.WidthInBytes, pitch, y, p.Height, height)) return false;
    if (pitch == 0) pitch = x + p.WidthInBytes;
    if (height == 0) height = y + p.Height;
    size_t rows = 0, end = 0;  // rows before the last one
    if (__builtin_mul_overflow(z + p.Depth - 1u, height, &rows) || __builtin_add_overflow(rows, y + p.Height - 1u, &rows) ||
        __builtin_mul_overflow(rows, pitch, &end) || __builtin_add_overflow(end, x + p.WidthInBytes, &end)) {
      return false;
    }
    return graph_range_fits_locked(s, base, end);
  };
  if (!side(p.srcMemoryType, p.srcHost, p.srcDevice, p.srcArray, p.srcXInBytes, p.srcY, p.srcZ, p.srcPitch, p.srcHeight) ||
      !side(p.dstMemoryType, p.dstHost, p.dstDevice, p.dstArray, p.dstXInBytes, p.dstY, p.dstZ, p.dstPitch, p.dstHeight)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  return array ? CUDA_ERROR_NOT_SUPPORTED : CUDA_SUCCESS;
}

/* The Driver's view of a copy of the Runtime. The kind gives the types of memory, whatever the pointers are. */
static CUDA_MEMCPY3D graph_copy_from_rt(const struct cudaMemcpy3DParms& p) {
  CUDA_MEMCPY3D c;
  memset(&c, 0, sizeof(c));
  const bool any = p.kind == cudaMemcpyDefault;
  const bool from_host = p.kind == cudaMemcpyHostToHost || p.kind == cudaMemcpyHostToDevice;
  const bool to_host = p.kind == cudaMemcpyHostToHost || p.kind == cudaMemcpyDeviceToHost;
  c.srcMemoryType = any ? CU_MEMORYTYPE_UNIFIED : from_host ? CU_MEMORYTYPE_HOST : CU_MEMORYTYPE_DEVICE;
  c.dstMemoryType = any ? CU_MEMORYTYPE_UNIFIED : to_host ? CU_MEMORYTYPE_HOST : CU_MEMORYTYPE_DEVICE;
  if (from_host) c.srcHost = p.srcPtr.ptr; else c.srcDevice = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(p.srcPtr.ptr));
  if (to_host) c.dstHost = p.dstPtr.ptr; else c.dstDevice = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(p.dstPtr.ptr));
  c.srcXInBytes = p.srcPos.x;
  c.srcY = p.srcPos.y;
  c.srcZ = p.srcPos.z;
  c.srcPitch = p.srcPtr.pitch;
  c.srcHeight = p.srcPtr.ysize;
  c.dstXInBytes = p.dstPos.x;
  c.dstY = p.dstPos.y;
  c.dstZ = p.dstPos.z;
  c.dstPitch = p.dstPtr.pitch;
  c.dstHeight = p.dstPtr.ysize;
  c.WidthInBytes = p.extent.width;
  c.Height = p.extent.height;
  c.Depth = p.extent.depth;
  return c;
}

static struct cudaMemcpy3DParms graph_copy_1d(void* dst, const void* src, size_t count, enum cudaMemcpyKind kind) {
  struct cudaMemcpy3DParms p;
  memset(&p, 0, sizeof(p));
  p.srcPtr.ptr = const_cast<void*>(src);
  p.dstPtr.ptr = dst;
  p.extent = make_cudaExtent(count, 1u, 1u);
  p.kind = kind;
  return p;
}

/* The Runtime looks at the size, the kind, and the pointer and pitch of the source and then of the destination.
   The Driver looks at the rest. */
static cudaError_t graph_copy_check_rt_locked(const RuntimeState& s, const struct cudaMemcpy3DParms& p) {
  if (p.extent.width == 0 || p.extent.height == 0 || p.extent.depth == 0) return cudaErrorInvalidValue;
  if (!valid_memcpy_kind(p.kind)) return cudaErrorInvalidMemcpyDirection;
  if (p.srcArray || p.dstArray) return cudaErrorNotSupported;
  for (const struct cudaPitchedPtr* m : {&p.srcPtr, &p.dstPtr}) {
    if (!m->ptr) return cudaErrorInvalidValue;
    if ((p.extent.height > 1u || p.extent.depth > 1u) && m->pitch < p.extent.width) return cudaErrorInvalidPitchValue;
    if (p.extent.depth > 1u && m->ysize < p.extent.height) return cudaErrorInvalidPitchValue;
  }
  return static_cast<cudaError_t>(static_cast<int>(graph_copy_check_locked(s, graph_copy_from_rt(p))));
}

static CUDA_MEMSET_NODE_PARAMS graph_memset_from_rt(const struct cudaMemsetParams& p) {
  CUDA_MEMSET_NODE_PARAMS m;
  memset(&m, 0, sizeof(m));
  m.dst = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(p.dst));
  m.pitch = p.pitch;
  m.value = p.value;
  m.elementSize = p.elementSize;
  m.width = p.width;
  m.height = p.height;
  return m;
}

static CUDA_MEMCPY3D graph_copy_params(const GraphNodeRecord& n) {
  if (!n.memcpy_is_rt) return n.memcpy_drv;
  return graph_copy_from_rt(n.memcpy_is_1d ? graph_copy_1d(n.memcpy_dst1d, n.memcpy_src1d, n.memcpy_count1d, n.memcpy_kind1d) : n.memcpy_rt);
}

static CUgraph graph_alloc_handle_locked(RuntimeState& s) {
  const CUgraph h = reinterpret_cast<CUgraph>(static_cast<uintptr_t>(s.next_graph_handle));
  s.next_graph_handle += 8u;
  GraphRecord rec;
  rec.graph_id = s.next_graph_id++;
  s.graphs.emplace(h, rec);
  return h;
}

static void uo_collect_release_locked(RuntimeState& s, CUuserObject uo, int64_t count,
                                      std::vector<std::pair<CUhostFn, void*>>& pending_destroy) {
  auto it = s.user_objects.find(uo);
  if (it == s.user_objects.end() || count == 0) return;
  // The destructor runs when the count becomes exactly zero. A release of more
  // references than there are passes zero, and the destructor never runs.
  it->second.refcount -= count;
  if (it->second.refcount == 0) {
    pending_destroy.emplace_back(it->second.destroy, it->second.ptr);
    s.user_objects.erase(it);
  }
}

// Runs the destructors when it goes out of scope. Declare it before the lock,
// so that they run without the lock and can call the API.
struct PendingDestroys {
  std::vector<std::pair<CUhostFn, void*>> calls;
  ~PendingDestroys() {
    for (const auto& c : calls) c.first(c.second);
  }
};

// Gives graph `to` references of its own to the user objects of graph `from`.
static void graph_share_user_objects_locked(RuntimeState& s, CUgraph from, CUgraph to) {
  const std::map<CUuserObject, int64_t> held = s.graphs.at(from).retained_uos;
  for (const auto& kv : held) {
    auto it = s.user_objects.find(kv.first);
    if (it == s.user_objects.end()) continue;
    it->second.refcount += kv.second;
    s.graphs.at(to).retained_uos[kv.first] += kv.second;
  }
}

// After an update of `snapshot` from `source`, which has the same topology:
// snapshot holds the user objects of source and no longer its old ones.
static void graph_swap_user_objects_locked(RuntimeState& s, CUgraph snapshot, CUgraph source,
                                           std::vector<std::pair<CUhostFn, void*>>& pending_destroy) {
  const std::map<CUuserObject, int64_t> old = std::move(s.graphs.at(snapshot).retained_uos);
  s.graphs.at(snapshot).retained_uos.clear();
  graph_share_user_objects_locked(s, source, snapshot);
  const std::vector<CUgraphNode>& sn = s.graphs.at(snapshot).nodes;
  const std::vector<CUgraphNode>& en = s.graphs.at(source).nodes;
  for (size_t i = 0; i < sn.size() && i < en.size(); ++i) {
    const CUgraph a = s.graph_nodes.at(sn[i]).child_graph;
    const CUgraph b = s.graph_nodes.at(en[i]).child_graph;
    if (a && b) graph_swap_user_objects_locked(s, a, b, pending_destroy);
  }
  for (const auto& kv : old) uo_collect_release_locked(s, kv.first, kv.second, pending_destroy);
}

static void run_pending_destroys(const std::vector<std::pair<CUhostFn, void*>>& pending_destroy) {
  for (const auto& kv : pending_destroy) {
    if (kv.first) kv.first(kv.second);
  }
}

static void graph_destroy_locked(RuntimeState& s, CUgraph g, std::vector<std::pair<CUhostFn, void*>>& pending_destroy) {
  auto git = s.graphs.find(g);
  if (git == s.graphs.end()) return;
  const std::vector<CUgraphNode> nodes = git->second.nodes;
  const std::map<CUuserObject, int64_t> uos = git->second.retained_uos;
  s.graphs.erase(git);
  for (CUgraphNode n : nodes) {
    auto nit = s.graph_nodes.find(n);
    if (nit != s.graph_nodes.end()) {
      const CUgraph cg = nit->second.child_graph;
      s.graph_nodes.erase(nit);
      if (cg) graph_destroy_locked(s, cg, pending_destroy);
    }
  }
  graph_memory_collect_locked(s);
  for (const auto& kv : uos) {
    uo_collect_release_locked(s, kv.first, kv.second, pending_destroy);
  }
}

static cudaError_t graph_add_edge_locked(RuntimeState& s, CUgraph g, CUgraphNode from, CUgraphNode to,
                                         const CUgraphEdgeData* edge_data) {
  if (!g || !from || !to || from == to) return cudaErrorInvalidValue;
  auto nf = s.graph_nodes.find(from);
  auto nt = s.graph_nodes.find(to);
  if (nf == s.graph_nodes.end() || nt == s.graph_nodes.end()) return cudaErrorInvalidValue;
  if (nf->second.graph != g || nt->second.graph != g) return cudaErrorInvalidValue;
  for (CUgraphNode d : nt->second.deps) {
    if (d == from) return cudaErrorInvalidValue;  /* duplicate edge */
  }
  CUgraphEdgeData ed;
  memset(&ed, 0, sizeof(ed));
  if (edge_data) ed = *edge_data;
  nt->second.deps.push_back(from);
  nt->second.dep_edge_data.push_back(ed);
  nf->second.dependents.push_back(to);
  nf->second.dependent_edge_data.push_back(ed);
  return cudaSuccess;
}

static cudaError_t graph_remove_edge_locked(RuntimeState& s, CUgraph g, CUgraphNode from, CUgraphNode to) {
  if (!g || !from || !to) return cudaErrorInvalidValue;
  auto nf = s.graph_nodes.find(from);
  auto nt = s.graph_nodes.find(to);
  if (nf == s.graph_nodes.end() || nt == s.graph_nodes.end()) return cudaErrorInvalidValue;
  if (nf->second.graph != g || nt->second.graph != g) return cudaErrorInvalidValue;
  size_t idx = nt->second.deps.size();
  for (size_t i = 0; i < nt->second.deps.size(); ++i) {
    if (nt->second.deps[i] == from) { idx = i; break; }
  }
  if (idx == nt->second.deps.size()) return cudaErrorInvalidValue;
  nt->second.deps.erase(nt->second.deps.begin() + static_cast<ptrdiff_t>(idx));
  nt->second.dep_edge_data.erase(nt->second.dep_edge_data.begin() + static_cast<ptrdiff_t>(idx));
  for (size_t i = 0; i < nf->second.dependents.size(); ++i) {
    if (nf->second.dependents[i] == to) {
      nf->second.dependents.erase(nf->second.dependents.begin() + static_cast<ptrdiff_t>(i));
      nf->second.dependent_edge_data.erase(nf->second.dependent_edge_data.begin() + static_cast<ptrdiff_t>(i));
      break;
    }
  }
  return cudaSuccess;
}

static cudaError_t graph_create_node_locked(RuntimeState& s, CUgraph g, const CUgraphNode* deps,
                                            const CUgraphEdgeData* dep_data, size_t num_deps,
                                            CUgraphNodeType type, GraphNodeRecord** out_rec) {
  if (!g || (num_deps > 0 && !deps)) return cudaErrorInvalidValue;
  auto git = s.graphs.find(g);
  if (git == s.graphs.end()) return cudaErrorInvalidValue;
  for (size_t i = 0; i < num_deps; ++i) {
    auto dit = deps[i] ? s.graph_nodes.find(deps[i]) : s.graph_nodes.end();
    if (dit == s.graph_nodes.end() || dit->second.graph != g) return cudaErrorInvalidValue;
    for (size_t j = 0; j < i; ++j) {
      if (deps[j] == deps[i]) return cudaErrorInvalidValue;
    }
  }
  const CUgraphNode h = reinterpret_cast<CUgraphNode>(static_cast<uintptr_t>(s.next_node_handle));
  s.next_node_handle += 8u;
  GraphNodeRecord rec;
  rec.graph = g;
  rec.handle = h;
  rec.type = type;
  rec.local_id = s.next_node_local_id++;
  rec.tools_id = s.next_node_tools_id++;
  rec.enabled = true;
  auto ins = s.graph_nodes.emplace(h, rec);
  git->second.nodes.push_back(h);
  for (size_t i = 0; i < num_deps; ++i) {
    const CUgraphEdgeData* ed = dep_data ? &dep_data[i] : nullptr;
    const cudaError_t r = graph_add_edge_locked(s, g, deps[i], h, ed);
    if (r != cudaSuccess) return r;
  }
  *out_rec = &ins.first->second;
  return cudaSuccess;
}

static bool graph_contains_mem_node_locked(const RuntimeState& s, CUgraph g) {
  auto git = s.graphs.find(g);
  if (git == s.graphs.end()) return false;
  for (CUgraphNode n : git->second.nodes) {
    const GraphNodeRecord& nr = s.graph_nodes.at(n);
    if (nr.type == CU_GRAPH_NODE_TYPE_MEM_ALLOC || nr.type == CU_GRAPH_NODE_TYPE_MEM_FREE) return true;
    if (nr.type == CU_GRAPH_NODE_TYPE_GRAPH && nr.child_graph && graph_contains_mem_node_locked(s, nr.child_graph)) {
      return true;
    }
  }
  return false;
}

static cudaError_t graph_clone_locked(RuntimeState& s, CUgraph orig, CUgraph* out_clone,
                                      std::map<CUgraphNode, CUgraphNode>* out_map = nullptr,
                                      bool allow_mem_nodes = false) {
  if (!orig || !out_clone) return cudaErrorInvalidValue;
  auto git = s.graphs.find(orig);
  if (git == s.graphs.end()) return cudaErrorInvalidValue;
  if (!allow_mem_nodes && graph_contains_mem_node_locked(s, orig)) return cudaErrorNotSupported;
  const std::vector<CUgraphNode> orig_nodes = git->second.nodes;
  const CUgraph clone_h = graph_alloc_handle_locked(s);
  std::map<CUgraphNode, CUgraphNode> nmap;

  for (CUgraphNode on : orig_nodes) {
    const GraphNodeRecord src = s.graph_nodes.at(on);
    GraphNodeRecord* dst = nullptr;
    const cudaError_t r = graph_create_node_locked(s, clone_h, nullptr, nullptr, 0, src.type, &dst);
    if (r != cudaSuccess) {
      std::vector<std::pair<CUhostFn, void*>> tmp;
      graph_destroy_locked(s, clone_h, tmp);
      return r;
    }
    dst->enabled = src.enabled;
    dst->memcpy_is_rt = src.memcpy_is_rt;
    dst->memcpy_is_1d = src.memcpy_is_1d;
    dst->memcpy_dst1d = src.memcpy_dst1d;
    dst->memcpy_src1d = src.memcpy_src1d;
    dst->memcpy_count1d = src.memcpy_count1d;
    dst->memcpy_kind1d = src.memcpy_kind1d;
    dst->memcpy_rt = src.memcpy_rt;
    dst->memcpy_drv = src.memcpy_drv;
    dst->memset_params = src.memset_params;
    dst->host_params = src.host_params;
    dst->host_sync_mode = src.host_sync_mode;
    dst->event = src.event;
    dst->alloc_params = src.alloc_params;
    dst->free_dptr = src.free_dptr;
    dst->memop_ctx = src.memop_ctx;
    dst->memop_flags = src.memop_flags;
    dst->memops = src.memops;
    dst->ext_sems = src.ext_sems;
    dst->ext_sem_signal_params = src.ext_sem_signal_params;
    dst->ext_sem_wait_params = src.ext_sem_wait_params;
    if (src.type == CU_GRAPH_NODE_TYPE_GRAPH && src.child_graph) {
      CUgraph child_clone = nullptr;
      const cudaError_t cr = graph_clone_locked(s, src.child_graph, &child_clone, nullptr, allow_mem_nodes);
      if (cr != cudaSuccess) {
        std::vector<std::pair<CUhostFn, void*>> tmp;
        graph_destroy_locked(s, clone_h, tmp);
        return cr;
      }
      s.graphs.at(child_clone).is_child_owned = true;
      s.graph_nodes.at(dst->handle).child_graph = child_clone;
    }
    nmap[on] = dst->handle;
  }

  for (CUgraphNode on : orig_nodes) {
    const GraphNodeRecord& src = s.graph_nodes.at(on);
    const CUgraphNode cn = nmap.at(on);
    for (size_t i = 0; i < src.deps.size(); ++i) {
      const CUgraphNode cd = nmap.at(src.deps[i]);
      const cudaError_t r = graph_add_edge_locked(s, clone_h, cd, cn, &src.dep_edge_data[i]);
      if (r != cudaSuccess) {
        std::vector<std::pair<CUhostFn, void*>> tmp;
        graph_destroy_locked(s, clone_h, tmp);
        return r;
      }
    }
  }

  graph_share_user_objects_locked(s, orig, clone_h);
  s.graphs.at(clone_h).clone_map = nmap;
  if (out_map) *out_map = nmap;
  *out_clone = clone_h;
  return cudaSuccess;
}

/* A stream records a set without a look at its memory. GB10 refuses a null address or an end past the allocation when the graph is instantiated. */
static bool graph_sets_have_memory_locked(const RuntimeState& s, CUgraph g) {
  for (CUgraphNode n : s.graphs.at(g).nodes) {
    const GraphNodeRecord& nr = s.graph_nodes.at(n);
    if (nr.child_graph && !graph_sets_have_memory_locked(s, nr.child_graph)) return false;
    if (nr.type != CU_GRAPH_NODE_TYPE_MEMSET) continue;
    const CUDA_MEMSET_NODE_PARAMS& m = nr.memset_params;
    const size_t row = m.width * m.elementSize;
    if (m.width == 0 || m.height == 0) continue;
    if (m.dst == 0 || !rows_in_memory_locked(s, static_cast<uintptr_t>(m.dst), 0, row, m.pitch, 0, m.height, 0, 0, 1u)) return false;
  }
  return true;
}

static bool graph_topo_sort_locked(const RuntimeState& s, CUgraph g, std::vector<CUgraphNode>& topo) {
  topo.clear();
  auto git = s.graphs.find(g);
  if (git == s.graphs.end()) return false;
  const auto& nodes = git->second.nodes;
  std::map<CUgraphNode, size_t> indeg;
  for (CUgraphNode n : nodes) indeg[n] = s.graph_nodes.at(n).deps.size();
  std::vector<CUgraphNode> q;
  for (CUgraphNode n : nodes) {
    if (indeg[n] == 0) q.push_back(n);
  }
  size_t head = 0;
  while (head < q.size()) {
    const CUgraphNode u = q[head++];
    topo.push_back(u);
    for (CUgraphNode v : s.graph_nodes.at(u).dependents) {
      if (--indeg[v] == 0) q.push_back(v);
    }
  }
  return topo.size() == nodes.size();
}

static void capture_attach_node_locked(StreamRecord& sr, CUgraphNode n) {
  sr.capture_deps.clear();
  sr.capture_deps.push_back(n);
  sr.capture_edge_data.clear();
  CUgraphEdgeData ed;
  memset(&ed, 0, sizeof(ed));
  sr.capture_edge_data.push_back(ed);
}

static cudaError_t capture_record_memcpy1d_locked(RuntimeState& s, StreamRecord& sr, void* dst, const void* src,
                                                  size_t count, enum cudaMemcpyKind kind) {
  if (count == 0) return cudaSuccess;
  if (!dst || !src || !rows_in_memory_locked(s, reinterpret_cast<uintptr_t>(dst), 0, count, 0, 0, 1u, 0, 0, 1u) ||
      !rows_in_memory_locked(s, reinterpret_cast<uintptr_t>(src), 0, count, 0, 0, 1u, 0, 0, 1u)) {
    return cudaErrorInvalidValue;
  }
  GraphNodeRecord* nr = nullptr;
  const cudaError_t r = graph_create_node_locked(
      s, sr.capture_graph, sr.capture_deps.empty() ? nullptr : sr.capture_deps.data(),
      sr.capture_edge_data.empty() ? nullptr : sr.capture_edge_data.data(), sr.capture_deps.size(),
      CU_GRAPH_NODE_TYPE_MEMCPY, &nr);
  if (r != cudaSuccess) return r;
  nr->memcpy_is_rt = true;
  nr->memcpy_is_1d = true;
  nr->memcpy_dst1d = dst;
  nr->memcpy_src1d = src;
  nr->memcpy_count1d = count;
  nr->memcpy_kind1d = kind;
  memset(&nr->memcpy_rt, 0, sizeof(nr->memcpy_rt));
  nr->memcpy_rt.srcPtr = make_cudaPitchedPtr(const_cast<void*>(src), count, count, 1u);
  nr->memcpy_rt.dstPtr = make_cudaPitchedPtr(dst, count, count, 1u);
  nr->memcpy_rt.extent = make_cudaExtent(count, 1u, 1u);
  nr->memcpy_rt.kind = kind;
  capture_attach_node_locked(sr, nr->handle);
  return cudaSuccess;
}

static cudaError_t capture_record_memcpy2d_locked(RuntimeState& s, StreamRecord& sr, void* dst, size_t dpitch,
                                                  const void* src, size_t spitch, size_t width, size_t height,
                                                  enum cudaMemcpyKind kind) {
  struct cudaMemcpy3DParms p;
  memset(&p, 0, sizeof(p));
  p.srcPtr = make_cudaPitchedPtr(const_cast<void*>(src), spitch, width, height);
  p.dstPtr = make_cudaPitchedPtr(dst, dpitch, width, height);
  p.extent = make_cudaExtent(width, height, 1u);
  p.kind = kind;
  return capture_record_memcpy3d_rt_locked(s, sr, &p);
}

static cudaError_t capture_record_memcpy3d_rt_locked(RuntimeState& s, StreamRecord& sr, const struct cudaMemcpy3DParms* p) {
  if (!p) return cudaErrorInvalidValue;
  if (p->srcArray || p->dstArray) return cudaErrorNotSupported;
  if (p->extent.width == 0 || p->extent.height == 0 || p->extent.depth == 0) return cudaSuccess;
  if (!valid_memcpy_kind(p->kind)) return cudaErrorInvalidMemcpyDirection;
  const cudaError_t from = copy_side_check(p->srcPtr.ptr, p->srcPos, p->srcPtr.pitch, p->srcPtr.ysize, p->extent);
  if (from != cudaSuccess) return from;
  const cudaError_t to = copy_side_check(p->dstPtr.ptr, p->dstPos, p->dstPtr.pitch, p->dstPtr.ysize, p->extent);
  if (to != cudaSuccess) return to;
  if (!copy_side_in_memory_locked(s, p->srcPtr, p->srcPos, p->extent) || !copy_side_in_memory_locked(s, p->dstPtr, p->dstPos, p->extent)) {
    return cudaErrorInvalidValue;
  }
  GraphNodeRecord* nr = nullptr;
  const cudaError_t r = graph_create_node_locked(
      s, sr.capture_graph, sr.capture_deps.empty() ? nullptr : sr.capture_deps.data(),
      sr.capture_edge_data.empty() ? nullptr : sr.capture_edge_data.data(), sr.capture_deps.size(),
      CU_GRAPH_NODE_TYPE_MEMCPY, &nr);
  if (r != cudaSuccess) return r;
  nr->memcpy_is_rt = true;
  nr->memcpy_is_1d = false;
  nr->memcpy_rt = *p;
  if (p->srcPtr.pitch == 0) nr->memcpy_rt.srcPtr.pitch = p->srcPos.x + p->extent.width;
  if (p->dstPtr.pitch == 0) nr->memcpy_rt.dstPtr.pitch = p->dstPos.x + p->extent.width;
  capture_attach_node_locked(sr, nr->handle);
  return cudaSuccess;
}

static cudaError_t capture_record_memcpy3d_cu_locked(RuntimeState& s, StreamRecord& sr, const CUDA_MEMCPY3D* p) {
  if (!p) return cudaErrorInvalidValue;
  if (p->WidthInBytes == 0 || p->Height == 0 || p->Depth == 0) return cudaSuccess;
  if (!cu_copy_valid_locked(s, *p)) return cudaErrorInvalidValue;
  if (p->srcMemoryType == CU_MEMORYTYPE_ARRAY || p->dstMemoryType == CU_MEMORYTYPE_ARRAY) return cudaErrorNotSupported;
  if (!cu_box_fits(p->srcXInBytes, p->WidthInBytes, p->srcPitch, p->srcY, p->Height, p->srcHeight) ||
      !cu_box_fits(p->dstXInBytes, p->WidthInBytes, p->dstPitch, p->dstY, p->Height, p->dstHeight)) {
    return cudaErrorInvalidValue;
  }
  GraphNodeRecord* nr = nullptr;
  const cudaError_t r = graph_create_node_locked(
      s, sr.capture_graph, sr.capture_deps.empty() ? nullptr : sr.capture_deps.data(),
      sr.capture_edge_data.empty() ? nullptr : sr.capture_edge_data.data(), sr.capture_deps.size(),
      CU_GRAPH_NODE_TYPE_MEMCPY, &nr);
  if (r != cudaSuccess) return r;
  nr->memcpy_is_rt = false;
  nr->memcpy_is_1d = false;
  nr->memcpy_drv = *p;
  capture_attach_node_locked(sr, nr->handle);
  return cudaSuccess;
}

static cudaError_t capture_record_memset_locked(RuntimeState& s, StreamRecord& sr, CUdeviceptr dst, size_t pitch,
                                                size_t width, size_t height, uint32_t value, unsigned int elem_bytes) {
  if (width == 0 || height == 0) return cudaSuccess;
  if (dst % elem_bytes != 0 || (height > 1u && (pitch / elem_bytes < width || pitch % elem_bytes != 0))) return cudaErrorInvalidValue;
  GraphNodeRecord* nr = nullptr;
  const cudaError_t r = graph_create_node_locked(
      s, sr.capture_graph, sr.capture_deps.empty() ? nullptr : sr.capture_deps.data(),
      sr.capture_edge_data.empty() ? nullptr : sr.capture_edge_data.data(), sr.capture_deps.size(),
      CU_GRAPH_NODE_TYPE_MEMSET, &nr);
  if (r != cudaSuccess) return r;
  nr->memset_params.dst = dst;
  nr->memset_params.pitch = pitch;
  nr->memset_params.value = value;
  nr->memset_params.elementSize = elem_bytes;
  nr->memset_params.width = width;
  nr->memset_params.height = height;
  capture_attach_node_locked(sr, nr->handle);
  return cudaSuccess;
}

// Layers that follow each other without a gap are one node on GB10, others are one node each.
static cudaError_t capture_record_memset3d_locked(RuntimeState& s, StreamRecord& sr, const struct cudaPitchedPtr& to, int value,
                                                  const struct cudaExtent& e) {
  if (e.width == 0 || e.height == 0 || e.depth == 0) return cudaSuccess;
  if (e.height > to.ysize || ((e.height > 1u || e.depth > 1u) && e.width > to.pitch)) return cudaErrorInvalidValue;
  const size_t nodes = e.height == to.ysize ? 1u : e.depth;
  for (size_t i = 0; i < nodes; ++i) {
    const cudaError_t r = capture_record_memset_locked(
        s, sr, static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(to.ptr)) + i * to.pitch * to.ysize, to.pitch, e.width,
        nodes == 1u ? e.height * e.depth : e.height, static_cast<uint32_t>(value & 0xFF), 1u);
    if (r != cudaSuccess) return r;
  }
  return cudaSuccess;
}

static cudaError_t capture_record_memset2d_cu_locked(RuntimeState& s, StreamRecord& sr, CUdeviceptr dst, size_t pitch, size_t width,
                                                     size_t height, uint32_t value, unsigned int elem_bytes) {
  if (width == 0 || height == 0) return cudaSuccess;
  const size_t row = width * elem_bytes;
  if ((dst & (elem_bytes - 1u)) != 0 || (height > 1u && (row > pitch || (pitch & (elem_bytes - 1u)) != 0))) return cudaErrorInvalidValue;
  return capture_record_memset_locked(s, sr, dst, height > 1u ? pitch : row, width, height, value, elem_bytes);
}

static cudaError_t capture_record_memcpy2d_cu_locked(RuntimeState& s, StreamRecord& sr, const CUDA_MEMCPY2D* p) {
  if (!p) return cudaErrorInvalidValue;
  const bool empty = p->WidthInBytes == 0 || p->Height == 0;
  if (empty || !cu_copy_valid_locked(s, *p)) return empty ? cudaSuccess : cudaErrorInvalidValue;
  if (p->srcMemoryType == CU_MEMORYTYPE_ARRAY || p->dstMemoryType == CU_MEMORYTYPE_ARRAY) return cudaErrorNotSupported;
  if (p->WidthInBytes == 0 || p->Height == 0) return cudaSuccess;
  if (!cu_box_fits(p->srcXInBytes, p->WidthInBytes, p->srcPitch, 0, 0, 0) ||
      !cu_box_fits(p->dstXInBytes, p->WidthInBytes, p->dstPitch, 0, 0, 0)) {
    return cudaErrorInvalidValue;
  }
  if ((p->srcMemoryType == CU_MEMORYTYPE_HOST ? p->srcHost == nullptr : p->srcDevice == 0) ||
      (p->dstMemoryType == CU_MEMORYTYPE_HOST ? p->dstHost == nullptr : p->dstDevice == 0)) {
    return cudaErrorInvalidValue;
  }
  CUDA_MEMCPY3D q;
  memset(&q, 0, sizeof(q));
  q.srcXInBytes = p->srcXInBytes;
  q.srcY = p->srcY;
  q.srcMemoryType = p->srcMemoryType;
  q.srcHost = p->srcHost;
  q.srcDevice = p->srcDevice;
  q.srcPitch = p->srcPitch;
  q.dstXInBytes = p->dstXInBytes;
  q.dstY = p->dstY;
  q.dstMemoryType = p->dstMemoryType;
  q.dstHost = p->dstHost;
  q.dstDevice = p->dstDevice;
  q.dstPitch = p->dstPitch;
  q.WidthInBytes = p->WidthInBytes;
  q.Height = p->Height;
  q.Depth = 1u;
  return capture_record_memcpy3d_cu_locked(s, sr, &q);
}

// One value to write or to wait for is a batch of one operation in the graph. A null address is found when the graph runs.
static cudaError_t capture_record_value_locked(RuntimeState& s, StreamRecord& sr, CUstreamBatchMemOpType op, CUdeviceptr addr,
                                               cuuint64_t value, unsigned int flags) {
  const bool wide = op == CU_STREAM_MEM_OP_WAIT_VALUE_64 || op == CU_STREAM_MEM_OP_WRITE_VALUE_64;
  const bool wait = op == CU_STREAM_MEM_OP_WAIT_VALUE_64 || op == CU_STREAM_MEM_OP_WAIT_VALUE_32;
  const unsigned int known = wait ? static_cast<unsigned int>(CU_STREAM_WAIT_VALUE_FLUSH) | CU_STREAM_WAIT_VALUE_NOR
                                  : static_cast<unsigned int>(CU_STREAM_WRITE_VALUE_NO_MEMORY_BARRIER);
  if ((addr & (wide ? 7u : 3u)) != 0 || (flags & ~known) != 0) return cudaErrorInvalidValue;
  CUstreamBatchMemOpParams p;
  memset(&p, 0, sizeof(p));
  if (wait) {
    p.waitValue.operation = op;
    p.waitValue.address = addr;
    p.waitValue.value64 = value;
    p.waitValue.flags = flags;
  } else {
    p.writeValue.operation = op;
    p.writeValue.address = addr;
    p.writeValue.value64 = value;
    p.writeValue.flags = flags;
  }
  return capture_record_batch_memop_locked(s, sr, 1u, &p, 0u);
}

static cudaError_t capture_record_host_locked(RuntimeState& s, StreamRecord& sr, CUhostFn fn, void* userData,
                                              unsigned int syncMode) {
  GraphNodeRecord* nr = nullptr;
  const cudaError_t r = graph_create_node_locked(
      s, sr.capture_graph, sr.capture_deps.empty() ? nullptr : sr.capture_deps.data(),
      sr.capture_edge_data.empty() ? nullptr : sr.capture_edge_data.data(), sr.capture_deps.size(),
      CU_GRAPH_NODE_TYPE_HOST, &nr);
  if (r != cudaSuccess) return r;
  nr->host_params.fn = fn;
  nr->host_params.userData = userData;
  nr->host_sync_mode = syncMode;
  capture_attach_node_locked(sr, nr->handle);
  return cudaSuccess;
}

static cudaError_t capture_record_event_record_locked(RuntimeState& s, StreamRecord& sr, CUevent ev, unsigned int flags) {
  auto eit = s.events.find(ev);
  if (eit == s.events.end()) return cudaErrorInvalidResourceHandle;
  if ((flags & cudaEventRecordExternal) != 0) {
    GraphNodeRecord* nr = nullptr;
    const cudaError_t r = graph_create_node_locked(
        s, sr.capture_graph, sr.capture_deps.empty() ? nullptr : sr.capture_deps.data(),
        sr.capture_edge_data.empty() ? nullptr : sr.capture_edge_data.data(), sr.capture_deps.size(),
        CU_GRAPH_NODE_TYPE_EVENT_RECORD, &nr);
    if (r != cudaSuccess) return r;
    nr->event = ev;
    capture_attach_node_locked(sr, nr->handle);
    return cudaSuccess;
  }
  eit->second.captured_id = sr.capture_id;
  eit->second.captured_graph = sr.capture_graph;
  eit->second.captured_deps = sr.capture_deps;
  eit->second.captured_edge_data = sr.capture_edge_data;
  return cudaSuccess;
}

// The stream where the capture of an event began, while it records. The id of the capture stays with the event later.
static const StreamRecord* capture_of_event_locked(const RuntimeState& s, const EventRecord& ev) {
  for (const auto& kv : s.streams) {
    const StreamRecord& sr = kv.second;
    if (ev.captured_id != 0 && sr.capture_id == ev.captured_id && sr.capture_origin &&
        sr.capture_status == cudaStreamCaptureStatusActive) {
      return &sr;
    }
  }
  return nullptr;
}

// A query of an event, or a wait for it. While a stream records, the program must not wait for the device: nowhere if
// the mode is global, not in the same thread if it is thread-local.
static cudaError_t check_capture_event_locked(RuntimeState& s, CUevent event) {
  const auto it = s.events.find(event);
  if (it == s.events.end()) return cudaSuccess;
  const EventRecord& ev = it->second;
  if (ev.captured_id != 0) {
    if (!capture_of_event_locked(s, ev)) return cudaErrorInvalidValue;
    invalidate_capture_id_locked(s, ev.captured_id);
    return cudaErrorCapturedEvent;
  }
  cudaError_t r = cudaSuccess;
  for (auto& kv : s.streams) {
    const StreamRecord& sr = kv.second;
    if (sr.capture_status == cudaStreamCaptureStatusNone || sr.capture_mode == cudaStreamCaptureModeRelaxed) continue;
    if (sr.capture_mode == cudaStreamCaptureModeThreadLocal && sr.capture_thread != &g_tls) continue;
    invalidate_capture_id_locked(s, sr.capture_id);
    r = cudaErrorStreamCaptureUnsupported;
  }
  return r;
}

static cudaError_t check_capture_event(CUevent event) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  return check_capture_event_locked(s, event);
}

static cudaError_t capture_record_event_wait_locked(RuntimeState& s, StreamRecord& sr, CUevent ev, unsigned int flags) {
  auto eit = s.events.find(ev);
  if (eit == s.events.end()) return cudaErrorInvalidResourceHandle;
  if (sr.capture_status == cudaStreamCaptureStatusInvalidated) return cudaErrorStreamCaptureInvalidated;
  if (sr.capture_status == cudaStreamCaptureStatusActive && (flags & cudaEventWaitExternal) != 0) {
    GraphNodeRecord* nr = nullptr;
    const cudaError_t r = graph_create_node_locked(
        s, sr.capture_graph, sr.capture_deps.empty() ? nullptr : sr.capture_deps.data(),
        sr.capture_edge_data.empty() ? nullptr : sr.capture_edge_data.data(), sr.capture_deps.size(),
        CU_GRAPH_NODE_TYPE_WAIT_EVENT, &nr);
    if (r != cudaSuccess) return r;
    nr->event = ev;
    capture_attach_node_locked(sr, nr->handle);
    return cudaSuccess;
  }
  const StreamRecord* const origin = capture_of_event_locked(s, eit->second);
  if (eit->second.captured_id != 0 && !origin) {  // of a capture that has ended or has an error
    invalidate_capture_id_locked(s, sr.capture_id);
    return cudaErrorInvalidValue;
  }
  if (eit->second.captured_id == 0 && eit->second.recorded) {  // the capture cannot wait for work outside of it
    invalidate_capture_id_locked(s, sr.capture_id);
    return cudaErrorStreamCaptureIsolation;
  }
  if (origin) {
    if (sr.capture_status == cudaStreamCaptureStatusNone) {
      sr.capture_mode = origin->capture_mode;
      sr.capture_thread = origin->capture_thread;
      sr.capture_status = cudaStreamCaptureStatusActive;
      sr.capture_id = eit->second.captured_id;
      sr.capture_graph = eit->second.captured_graph;
      sr.capture_origin = false;
      sr.capture_external_graph = false;
      sr.capture_deps = eit->second.captured_deps;
      sr.capture_edge_data = eit->second.captured_edge_data;
      return cudaSuccess;
    }
    if (sr.capture_graph != eit->second.captured_graph) {
      invalidate_capture_id_locked(s, sr.capture_id);
      invalidate_capture_id_locked(s, eit->second.captured_id);
      return cudaErrorStreamCaptureMerge;
    }
    for (size_t i = 0; i < eit->second.captured_deps.size(); ++i) {
      const CUgraphNode dep = eit->second.captured_deps[i];
      if (std::find(sr.capture_deps.begin(), sr.capture_deps.end(), dep) == sr.capture_deps.end()) {
        sr.capture_deps.push_back(dep);
        CUgraphEdgeData ed;
        memset(&ed, 0, sizeof(ed));
        if (i < eit->second.captured_edge_data.size()) ed = eit->second.captured_edge_data[i];
        sr.capture_edge_data.push_back(ed);
      }
    }
    return cudaSuccess;
  }
  return cudaSuccess;
}

static void graph_mem_account_alloc_locked(RuntimeState& s, size_t bytes) {
  s.graph_mem_used_cur += bytes;
  if (s.graph_mem_used_cur > s.graph_mem_used_high) s.graph_mem_used_high = s.graph_mem_used_cur;
  if (s.graph_mem_used_cur > s.graph_mem_reserved_cur) s.graph_mem_reserved_cur = s.graph_mem_used_cur;
  if (s.graph_mem_reserved_cur > s.graph_mem_reserved_high) s.graph_mem_reserved_high = s.graph_mem_reserved_cur;
}

static void graph_mem_account_free_locked(RuntimeState& s, size_t bytes) {
  if (s.graph_mem_used_cur >= bytes) s.graph_mem_used_cur -= bytes;
  else s.graph_mem_used_cur = 0;
}

// A graph can free the memory of an allocation node, of its own or of another graph, once.
static bool graph_can_free_locked(const RuntimeState& s, CUgraph g, const void* ptr) {
  const auto graph = s.graphs.find(g);
  if (graph == s.graphs.end() || !s.graph_memory.count(reinterpret_cast<uintptr_t>(ptr))) return false;
  for (const CUgraphNode n : graph->second.nodes) {
    const GraphNodeRecord& nr = s.graph_nodes.at(n);
    if (nr.type == CU_GRAPH_NODE_TYPE_MEM_FREE && nr.free_dptr == static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(ptr))) return false;
  }
  return true;
}

// Before anything of a launch runs. Memory that the last launch made has to be free again, by the program or by the flag, and memory of
// another graph that this one frees has to be there.
static cudaError_t graph_prepare_memory_locked(RuntimeState& s, const GraphExecRecord& exec) {
  std::vector<CUdeviceptr> made, freed;
  for (const CUgraphNode n : s.graphs.at(exec.snapshot_graph).nodes) {
    const GraphNodeRecord& nr = s.graph_nodes.at(n);
    if (nr.type == CU_GRAPH_NODE_TYPE_MEM_ALLOC) made.push_back(nr.alloc_params.dptr);
    if (nr.type == CU_GRAPH_NODE_TYPE_MEM_FREE) freed.push_back(nr.free_dptr);
  }
  const bool auto_free = (exec.flags & cudaGraphInstantiateFlagAutoFreeOnLaunch) != 0;
  for (const CUdeviceptr p : freed) {
    if (std::find(made.begin(), made.end(), p) == made.end() && !graph_memory_live_locked(s, p)) return cudaErrorInvalidValue;
  }
  for (const CUdeviceptr p : made) {
    if (graph_memory_live_locked(s, p) && !auto_free) return cudaErrorInvalidValue;
  }
  for (const CUdeviceptr p : made) {
    if (graph_memory_live_locked(s, p)) (void)do_free_locked(s, reinterpret_cast<void*>(static_cast<uintptr_t>(p)), false);
  }
  return cudaSuccess;
}

static cudaError_t capture_record_mem_alloc_locked(RuntimeState& s, StreamRecord& sr, void** out, size_t size,
                                                   CUmemoryPool pool) {
  (void)pool;
  if (!out) return cudaErrorInvalidValue;
  void* p = nullptr;
  if (size == 0) return cudaErrorInvalidValue;
  const cudaError_t ar = graph_memory_reserve_locked(s, size, &p);
  if (ar != cudaSuccess) return ar;
  GraphNodeRecord* nr = nullptr;
  const cudaError_t r = graph_create_node_locked(
      s, sr.capture_graph, sr.capture_deps.empty() ? nullptr : sr.capture_deps.data(),
      sr.capture_edge_data.empty() ? nullptr : sr.capture_edge_data.data(), sr.capture_deps.size(),
      CU_GRAPH_NODE_TYPE_MEM_ALLOC, &nr);
  if (r != cudaSuccess) {
    graph_memory_collect_locked(s);
    return r;
  }
  memset(&nr->alloc_params, 0, sizeof(nr->alloc_params));
  nr->alloc_params.poolProps.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
  nr->alloc_params.poolProps.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  nr->alloc_params.poolProps.location.id = 0;
  nr->alloc_params.bytesize = size;
  nr->alloc_params.dptr = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(p));
  *out = p;
  capture_attach_node_locked(sr, nr->handle);
  return cudaSuccess;
}

static cudaError_t capture_record_mem_free_locked(RuntimeState& s, StreamRecord& sr, void* dptr) {
  if (!graph_can_free_locked(s, sr.capture_graph, dptr)) return cudaErrorInvalidValue;
  GraphNodeRecord* nr = nullptr;
  const cudaError_t r = graph_create_node_locked(
      s, sr.capture_graph, sr.capture_deps.empty() ? nullptr : sr.capture_deps.data(),
      sr.capture_edge_data.empty() ? nullptr : sr.capture_edge_data.data(), sr.capture_deps.size(),
      CU_GRAPH_NODE_TYPE_MEM_FREE, &nr);
  if (r != cudaSuccess) return r;
  nr->free_dptr = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(dptr));
  capture_attach_node_locked(sr, nr->handle);
  return cudaSuccess;
}

static cudaError_t capture_record_batch_memop_locked(RuntimeState& s, StreamRecord& sr, unsigned int count,
                                                     const CUstreamBatchMemOpParams* params, unsigned int flags) {
  GraphNodeRecord* nr = nullptr;
  const cudaError_t r = graph_create_node_locked(
      s, sr.capture_graph, sr.capture_deps.empty() ? nullptr : sr.capture_deps.data(),
      sr.capture_edge_data.empty() ? nullptr : sr.capture_edge_data.data(), sr.capture_deps.size(),
      CU_GRAPH_NODE_TYPE_BATCH_MEM_OP, &nr);
  if (r != cudaSuccess) return r;
  nr->memop_ctx = g_tls.ctx_stack.empty() ? s.primary_ctx_handle() : g_tls.ctx_stack.back();
  nr->memop_flags = flags;
  nr->memops.assign(params, params + count);
  capture_attach_node_locked(sr, nr->handle);
  return cudaSuccess;
}

static cudaError_t graph_execute_graph_locked(RuntimeState& s, std::unique_lock<std::mutex>& lk, CUgraph g) {
  std::vector<CUgraphNode> topo;
  if (!graph_topo_sort_locked(s, g, topo)) return cudaErrorInvalidValue;
  for (CUgraphNode nh : topo) {
    auto nit = s.graph_nodes.find(nh);
    if (nit == s.graph_nodes.end()) return cudaErrorInvalidResourceHandle;
    GraphNodeRecord& nr = nit->second;
    if (!nr.enabled && (nr.type == CU_GRAPH_NODE_TYPE_MEMCPY || nr.type == CU_GRAPH_NODE_TYPE_MEMSET ||
                        nr.type == CU_GRAPH_NODE_TYPE_KERNEL)) {
      continue;
    }
    switch (nr.type) {
      case CU_GRAPH_NODE_TYPE_EMPTY:
        break;
      case CU_GRAPH_NODE_TYPE_MEMCPY: {
        if (nr.memcpy_is_rt) {
          struct cudaMemcpy3DParms p = nr.memcpy_rt;
          if (p.srcPtr.pitch == 0) p.srcPtr.pitch = p.srcPos.x + p.extent.width;
          if (p.dstPtr.pitch == 0) p.dstPtr.pitch = p.dstPos.x + p.extent.width;
          const cudaError_t r = nr.memcpy_is_1d
                                    ? do_memcpy_1d_locked(s, nr.memcpy_dst1d, nr.memcpy_src1d, nr.memcpy_count1d)
                                    : do_memcpy_3d_rt_locked(s, &p);
          if (r != cudaSuccess) return r;
        } else {
          const CUresult cr = do_cu_memcpy_3d_locked(s, &nr.memcpy_drv);
          if (cr != CUDA_SUCCESS) return static_cast<cudaError_t>(static_cast<int>(cr));
        }
        break;
      }
      case CU_GRAPH_NODE_TYPE_MEMSET: {
        const CUresult cr = do_memset_elem_locked(
            s, nr.memset_params.dst, nr.memset_params.pitch, nr.memset_params.width, nr.memset_params.height,
            nr.memset_params.value, nr.memset_params.elementSize);
        if (cr != CUDA_SUCCESS) return static_cast<cudaError_t>(static_cast<int>(cr));
        break;
      }
      case CU_GRAPH_NODE_TYPE_HOST: {
        const CUhostFn fn = nr.host_params.fn;
        void* ud = nr.host_params.userData;
        if (!fn) return cudaErrorInvalidValue;
        lk.unlock();
        {
          CallbackGuard guard;
          fn(ud);
        }
        lk.lock();
        break;
      }
      case CU_GRAPH_NODE_TYPE_GRAPH: {
        const CUgraph cg = nr.child_graph;
        if (!cg) return cudaErrorInvalidValue;
        const cudaError_t r = graph_execute_graph_locked(s, lk, cg);
        if (r != cudaSuccess) return r;
        break;
      }
      case CU_GRAPH_NODE_TYPE_EVENT_RECORD: {
        auto eit = nr.event ? s.events.find(nr.event) : s.events.end();
        if (eit == s.events.end()) return cudaErrorInvalidResourceHandle;
        set_event_recording(eit->second);
        break;
      }
      case CU_GRAPH_NODE_TYPE_WAIT_EVENT: {
        if (!nr.event || s.events.find(nr.event) == s.events.end()) return cudaErrorInvalidResourceHandle;
        break;
      }
      case CU_GRAPH_NODE_TYPE_MEM_ALLOC:
        graph_memory_begin_locked(s, nr.alloc_params.dptr);
        break;
      case CU_GRAPH_NODE_TYPE_MEM_FREE: {
        const cudaError_t r = do_free_locked(s, reinterpret_cast<void*>(static_cast<uintptr_t>(nr.free_dptr)), false);
        if (r != cudaSuccess) return r;
        break;
      }
      case CU_GRAPH_NODE_TYPE_BATCH_MEM_OP: {
        const CUresult cr = exec_batch_memop_array_locked(
            static_cast<unsigned int>(nr.memops.size()), nr.memops.empty() ? nullptr : nr.memops.data(), nr.memop_flags);
        if (cr != CUDA_SUCCESS) return static_cast<cudaError_t>(static_cast<int>(cr));
        break;
      }
      case CU_GRAPH_NODE_TYPE_EXT_SEMAS_SIGNAL: {
        const cudaError_t r = exec_ext_sem_signal_locked(
            s, nr.ext_sems.empty() ? nullptr : nr.ext_sems.data(),
            nr.ext_sem_signal_params.empty() ? nullptr : nr.ext_sem_signal_params.data(),
            static_cast<unsigned int>(nr.ext_sems.size()));
        if (r != cudaSuccess) return r;
        break;
      }
      case CU_GRAPH_NODE_TYPE_EXT_SEMAS_WAIT: {
        const cudaError_t r = exec_ext_sem_wait_locked(
            s, nr.ext_sems.empty() ? nullptr : nr.ext_sems.data(),
            nr.ext_sem_wait_params.empty() ? nullptr : nr.ext_sem_wait_params.data(),
            static_cast<unsigned int>(nr.ext_sems.size()));
        if (r != cudaSuccess) return r;
        break;
      }
      default:
        return cudaErrorNotSupported;
    }
  }
  return cudaSuccess;
}

static bool graph_node_supports_enable(CUgraphNodeType t) {
  return t == CU_GRAPH_NODE_TYPE_KERNEL || t == CU_GRAPH_NODE_TYPE_MEMCPY || t == CU_GRAPH_NODE_TYPE_MEMSET;
}

static const char* graph_node_type_label(CUgraphNodeType t) {
  switch (t) {
    case CU_GRAPH_NODE_TYPE_KERNEL: return "KERNEL";
    case CU_GRAPH_NODE_TYPE_MEMCPY: return "MEMCPY";
    case CU_GRAPH_NODE_TYPE_MEMSET: return "MEMSET";
    case CU_GRAPH_NODE_TYPE_HOST: return "HOST";
    case CU_GRAPH_NODE_TYPE_GRAPH: return "GRAPH";
    case CU_GRAPH_NODE_TYPE_EMPTY: return "EMPTY";
    case CU_GRAPH_NODE_TYPE_WAIT_EVENT: return "WAIT_EVENT";
    case CU_GRAPH_NODE_TYPE_EVENT_RECORD: return "EVENT_RECORD";
    case CU_GRAPH_NODE_TYPE_EXT_SEMAS_SIGNAL: return "EXT_SEM_SIGNAL";
    case CU_GRAPH_NODE_TYPE_EXT_SEMAS_WAIT: return "EXT_SEM_WAIT";
    case CU_GRAPH_NODE_TYPE_MEM_ALLOC: return "MEM_ALLOC";
    case CU_GRAPH_NODE_TYPE_MEM_FREE: return "MEM_FREE";
    case CU_GRAPH_NODE_TYPE_BATCH_MEM_OP: return "BATCH_MEM_OP";
    case CU_GRAPH_NODE_TYPE_MEMCPY_BATCH: return "MEMCPY_BATCH";
    default: return "NODE";
  }
}

/* An executable graph keeps the shape of a set or copy. Only one with a single row can change its size. */
static bool graph_memset_change_ok(const CUDA_MEMSET_NODE_PARAMS& o, const CUDA_MEMSET_NODE_PARAMS& n) {
  if (o.height == 1u) return n.height == 1u;
  return o.elementSize == n.elementSize && o.width == n.width && o.height == n.height && o.pitch == n.pitch;
}

static bool graph_copy_change_ok(const CUDA_MEMCPY3D& o, const CUDA_MEMCPY3D& n) {
  if (o.srcMemoryType != n.srcMemoryType || o.dstMemoryType != n.dstMemoryType) return false;
  if (o.Height == 1u && o.Depth == 1u) return n.Height == 1u && n.Depth == 1u;
  /* A copy with rows cannot change at all */
  const bool from_host = o.srcMemoryType == CU_MEMORYTYPE_HOST, to_host = o.dstMemoryType == CU_MEMORYTYPE_HOST;
  return (from_host ? o.srcHost == n.srcHost : o.srcDevice == n.srcDevice) && (to_host ? o.dstHost == n.dstHost : o.dstDevice == n.dstDevice) &&
         o.srcXInBytes == n.srcXInBytes && o.srcY == n.srcY && o.srcZ == n.srcZ && o.srcPitch == n.srcPitch && o.srcHeight == n.srcHeight &&
         o.dstXInBytes == n.dstXInBytes && o.dstY == n.dstY && o.dstZ == n.dstZ && o.dstPitch == n.dstPitch && o.dstHeight == n.dstHeight &&
         o.WidthInBytes == n.WidthInBytes && o.Height == n.Height && o.Depth == n.Depth;
}

/* The first node that the executable graph cannot take over, also in graphs inside, or null */
static CUgraphNode graph_node_change_refused_locked(const RuntimeState& s, const GraphNodeRecord& o, const GraphNodeRecord& n) {
  if (o.type == CU_GRAPH_NODE_TYPE_MEMSET) return graph_memset_change_ok(o.memset_params, n.memset_params) ? nullptr : n.handle;
  if (o.type == CU_GRAPH_NODE_TYPE_MEMCPY) return graph_copy_change_ok(graph_copy_params(o), graph_copy_params(n)) ? nullptr : n.handle;
  if (o.type != CU_GRAPH_NODE_TYPE_GRAPH || !o.child_graph || !n.child_graph) return nullptr;
  const auto& from = s.graphs.at(o.child_graph).nodes;
  const auto& to = s.graphs.at(n.child_graph).nodes;
  for (size_t i = 0; i < from.size() && i < to.size(); ++i) {
    const GraphNodeRecord& a = s.graph_nodes.at(from[i]);
    const GraphNodeRecord& b = s.graph_nodes.at(to[i]);
    if (a.type != b.type) return nullptr;  // the comparison of the graphs reports this
    if (CUgraphNode bad = graph_node_change_refused_locked(s, a, b)) return bad;
  }
  return nullptr;
}

/* A node leads to the executable graph as long as it is in the graph that this was made from. */
static CUgraphNode graph_exec_resolve_node_locked(const GraphExecRecord& ge, CUgraphNode user_node) {
  if (!state().graph_nodes.count(user_node)) return nullptr;
  auto it = ge.orig_to_exec.find(user_node);
  if (it != ge.orig_to_exec.end()) return it->second;
  return nullptr;
}

static cudaError_t graph_exec_update_impl_locked(RuntimeState& s, GraphExecRecord& ge, CUgraph new_graph,
                                                 CUgraphExecUpdateResult* res_out, CUgraphNode* err_node_out,
                                                 CUgraphNode* err_from_out) {
  auto set_res = [&](CUgraphExecUpdateResult r, CUgraphNode en, CUgraphNode efn) {
    if (res_out) *res_out = r;
    if (err_node_out) *err_node_out = en;
    if (err_from_out) *err_from_out = efn;
  };
  auto g_old_it = s.graphs.find(ge.snapshot_graph);
  auto g_new_it = s.graphs.find(new_graph);
  if (g_old_it == s.graphs.end() || g_new_it == s.graphs.end()) {
    set_res(CU_GRAPH_EXEC_UPDATE_ERROR, nullptr, nullptr);
    return cudaErrorInvalidValue;
  }
  const auto& old_nodes = g_old_it->second.nodes;
  const auto& new_nodes = g_new_it->second.nodes;
  if (old_nodes.size() != new_nodes.size()) {
    set_res(CU_GRAPH_EXEC_UPDATE_ERROR_TOPOLOGY_CHANGED,
            new_nodes.empty() ? nullptr : new_nodes.back(), nullptr);
    return cudaErrorGraphExecUpdateFailure;
  }
  std::map<CUgraphNode, size_t> old_idx, new_idx;
  for (size_t i = 0; i < old_nodes.size(); ++i) {
    old_idx[old_nodes[i]] = i;
    new_idx[new_nodes[i]] = i;
  }
  for (size_t i = 0; i < old_nodes.size(); ++i) {
    const GraphNodeRecord& o = s.graph_nodes.at(old_nodes[i]);
    const GraphNodeRecord& n = s.graph_nodes.at(new_nodes[i]);
    if (o.deps.size() != n.deps.size()) {
      set_res(CU_GRAPH_EXEC_UPDATE_ERROR_TOPOLOGY_CHANGED, new_nodes[i], nullptr);
      return cudaErrorGraphExecUpdateFailure;
    }
    std::vector<size_t> od, nd;
    od.reserve(o.deps.size());
    nd.reserve(n.deps.size());
    for (CUgraphNode d : o.deps) od.push_back(old_idx.at(d));
    for (CUgraphNode d : n.deps) nd.push_back(new_idx.at(d));
    std::sort(od.begin(), od.end());
    std::sort(nd.begin(), nd.end());
    if (od != nd) {
      set_res(CU_GRAPH_EXEC_UPDATE_ERROR_TOPOLOGY_CHANGED, new_nodes[i], nullptr);
      return cudaErrorGraphExecUpdateFailure;
    }
    if (o.type != n.type) {
      set_res(CU_GRAPH_EXEC_UPDATE_ERROR_NODE_TYPE_CHANGED, new_nodes[i], nullptr);
      return cudaErrorGraphExecUpdateFailure;
    }
    if (CUgraphNode bad = graph_node_change_refused_locked(s, o, n)) {
      set_res(CU_GRAPH_EXEC_UPDATE_ERROR_PARAMETERS_CHANGED, bad, nullptr);
      return cudaErrorGraphExecUpdateFailure;
    }
  }
  /* Topology and node types match: apply in-place parameter updates (including child graphs). */
  for (size_t i = 0; i < old_nodes.size(); ++i) {
    GraphNodeRecord& o = s.graph_nodes.at(old_nodes[i]);
    const GraphNodeRecord& n = s.graph_nodes.at(new_nodes[i]);
    if (o.type == CU_GRAPH_NODE_TYPE_GRAPH && o.child_graph && n.child_graph) {
      GraphExecRecord child_ge;
      child_ge.snapshot_graph = o.child_graph;
      const cudaError_t cr = graph_exec_update_impl_locked(s, child_ge, n.child_graph, res_out, err_node_out, err_from_out);
      if (cr != cudaSuccess) return cr;
    }
    o.memcpy_is_rt = n.memcpy_is_rt;
    o.memcpy_is_1d = n.memcpy_is_1d;
    o.memcpy_dst1d = n.memcpy_dst1d;
    o.memcpy_src1d = n.memcpy_src1d;
    o.memcpy_count1d = n.memcpy_count1d;
    o.memcpy_kind1d = n.memcpy_kind1d;
    o.memcpy_rt = n.memcpy_rt;
    o.memcpy_drv = n.memcpy_drv;
    o.memset_params = n.memset_params;
    o.host_params = n.host_params;
    o.host_sync_mode = n.host_sync_mode;
    o.event = n.event;
    o.memop_ctx = n.memop_ctx;
    o.memop_flags = n.memop_flags;
    o.memops = n.memops;
    ge.orig_to_exec[new_nodes[i]] = old_nodes[i];
  }
  set_res(CU_GRAPH_EXEC_UPDATE_SUCCESS, nullptr, nullptr);
  return cudaSuccess;
}

static cudaError_t graph_dot_print_locked(const RuntimeState& s, CUgraph g, const char* path) {
  if (!g || !path) return cudaErrorInvalidValue;
  auto git = s.graphs.find(g);
  if (git == s.graphs.end()) return cudaErrorInvalidValue;
  FILE* f = fopen(path, "w");
  if (!f) return cudaErrorOperatingSystem;
  fprintf(f, "digraph cuda_graph_%u {\n", git->second.graph_id);
  for (CUgraphNode n : git->second.nodes) {
    const GraphNodeRecord& nr = s.graph_nodes.at(n);
    fprintf(f, "  n_%u [label=\"%u: %s\"];\n", nr.local_id, nr.local_id, graph_node_type_label(nr.type));
  }
  for (CUgraphNode n : git->second.nodes) {
    const GraphNodeRecord& nr = s.graph_nodes.at(n);
    for (CUgraphNode dep : nr.deps) {
      const GraphNodeRecord& dr = s.graph_nodes.at(dep);
      fprintf(f, "  n_%u -> n_%u;\n", dr.local_id, nr.local_id);
    }
  }
  fprintf(f, "}\n");
  fclose(f);
  return cudaSuccess;
}

static bool batch_copy_order_ok(int order, unsigned int flags) {
  return order >= cudaMemcpySrcAccessOrderStream && order <= cudaMemcpySrcAccessOrderAny &&
         (flags & ~static_cast<unsigned int>(cudaMemcpyFlagPreferOverlapWithCompute)) == 0u;
}

// Batch copies on GB10 have two steps. First the arguments of the whole batch: if one is wrong, nothing moves. Then the entries in order: the
// first whose memory is wrong ends the call, and those before it have moved. Attributes are needed, and the first one is for entry 0.
template <class Attributes>
static bool batch_copy_attributes_ok(const Attributes* attrs, const size_t* idxs, size_t num, size_t count) {
  if (num == 0 || num > count || !attrs || !idxs || idxs[0] != 0) return false;
  for (size_t i = 0; i < num; ++i) {
    if (idxs[i] >= count || (i > 0 && idxs[i] <= idxs[i - 1])) return false;
    if (!batch_copy_order_ok(static_cast<int>(attrs[i].srcAccessOrder), attrs[i].flags)) return false;
  }
  return true;
}

struct BatchCopyLayout {
  size_t row, layer, span;
  template <class Operand, class Extent>
  BatchCopyLayout(const Operand& o, const Extent& e)
      : row(o.op.ptr.rowLength ? o.op.ptr.rowLength : e.width),
        layer(o.op.ptr.layerHeight ? o.op.ptr.layerHeight : e.height),
        span(((e.depth - 1u) * layer + e.height - 1u) * row + e.width) {}
};

// Op is cudaMemcpy3DBatchOp or CUDA_MEMCPY3D_BATCH_OP. The operand types have the same values in both.
template <class Op>
static cudaError_t batch_copy_3d_locked(RuntimeState& s, CUstream stream, const Op* ops, size_t count) {
  static_assert(static_cast<int>(cudaMemcpyOperandTypePointer) == CU_MEMCPY_OPERAND_TYPE_POINTER &&
                static_cast<int>(cudaMemcpyOperandTypeArray) == CU_MEMCPY_OPERAND_TYPE_ARRAY, "operand types");
  if (count == 0) return cudaErrorInvalidValue;
  for (size_t i = 0; i < count; ++i) {
    const Op& op = ops[i];
    const int from = static_cast<int>(op.src.type), to = static_cast<int>(op.dst.type);
    if (from == cudaMemcpyOperandTypeArray || to == cudaMemcpyOperandTypeArray) return cudaErrorNotSupported;
    if (from != cudaMemcpyOperandTypePointer || to != cudaMemcpyOperandTypePointer) return cudaErrorInvalidValue;
    if (op.extent.width == 0 || op.extent.height == 0 || op.extent.depth == 0) return cudaErrorInvalidValue;
    const BatchCopyLayout src(op.src, op.extent), dst(op.dst, op.extent);
    if (op.extent.width > src.row || op.extent.width > dst.row || op.extent.height > src.layer || op.extent.height > dst.layer ||
        !batch_copy_order_ok(static_cast<int>(op.srcAccessOrder), op.flags)) {
      return cudaErrorInvalidValue;
    }
  }
  cudaError_t cerr = cudaSuccess;
  if (active_capture_stream_locked(s, stream, &cerr)) return cudaErrorStreamCaptureUnsupported;  // the capture goes on
  if (cerr != cudaSuccess) return cerr;
  for (size_t i = 0; i < count; ++i) {
    const Op& op = ops[i];
    const BatchCopyLayout src(op.src, op.extent), dst(op.dst, op.extent);
    const uintptr_t from = (uintptr_t)op.src.op.ptr.ptr, to = (uintptr_t)op.dst.op.ptr.ptr;
    // The span from the first to the last byte has to be there, with the bytes between the rows.
    if (from == 0 || to == 0 || !range_within_tracked_locked(s, to, dst.span, RangeUse::Write) ||
        !range_within_tracked_locked(s, from, src.span, RangeUse::Read)) {
      return cudaErrorInvalidValue;
    }
    for (size_t z = 0; z < op.extent.depth; ++z) {
      for (size_t y = 0; y < op.extent.height; ++y) {
        memmove(reinterpret_cast<void*>(to + (z * dst.layer + y) * dst.row),
                reinterpret_cast<const void*>(from + (z * src.layer + y) * src.row), op.extent.width);
      }
    }
  }
  return cudaSuccess;
}

static cudaError_t graph_mem_get_attr_locked(const RuntimeState& s, int dev, int attr, void* value) {
  if (!value) return cudaErrorInvalidValue;
  if (dev < 0 || dev >= kDeviceCount) return cudaErrorInvalidDevice;
  uint64_t v = 0;
  switch (attr) {
    case cudaGraphMemAttrUsedMemCurrent: v = s.graph_mem_used_cur; break;
    case cudaGraphMemAttrUsedMemHigh: v = s.graph_mem_used_high; break;
    case cudaGraphMemAttrReservedMemCurrent: v = s.graph_mem_reserved_cur; break;
    case cudaGraphMemAttrReservedMemHigh: v = s.graph_mem_reserved_high; break;
    default: return cudaErrorInvalidValue;
  }
  memcpy(value, &v, sizeof(v));
  return cudaSuccess;
}

static cudaError_t graph_mem_set_attr_locked(RuntimeState& s, int dev, int attr, void* value) {
  if (!value) return cudaErrorInvalidValue;
  if (dev < 0 || dev >= kDeviceCount) return cudaErrorInvalidDevice;
  uint64_t v = 0;
  memcpy(&v, value, sizeof(v));
  if (attr == cudaGraphMemAttrUsedMemHigh) {
    if (v != 0) return cudaErrorInvalidValue;
    s.graph_mem_used_high = s.graph_mem_used_cur;
    return cudaSuccess;
  }
  if (attr == cudaGraphMemAttrReservedMemHigh) {
    if (v != 0) return cudaErrorInvalidValue;
    s.graph_mem_reserved_high = s.graph_mem_reserved_cur;
    return cudaSuccess;
  }
  return cudaErrorInvalidValue;
}

static cudaError_t graph_mem_trim_locked(RuntimeState& s, int dev) {
  if (dev < 0 || dev >= kDeviceCount) return cudaErrorInvalidDevice;
  s.graph_mem_reserved_cur = s.graph_mem_used_cur;
  return cudaSuccess;
}

}  // namespace

extern "C" {

/* ---- Runtime Device Atomic Caps, RDMA Flush, Valid Devices, GraphMem & Batch Memory ------- */

cudaError_t CUDARTAPI cudaSetValidDevices(int* device_arr, int len) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!device_arr || len <= 0) return rt_ret(cudaErrorInvalidValue);
  for (int i = 0; i < len; ++i) {
    if (device_arr[i] < 0 || device_arr[i] >= kDeviceCount) return rt_ret(cudaErrorInvalidDevice);
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  g_tls.current_device = device_arr[0];
  if (!g_tls.ctx_stack.empty()) g_tls.ctx_stack.pop_back();
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceFlushGPUDirectRDMAWrites(enum cudaFlushGPUDirectRDMAWritesTarget target,
                                                         enum cudaFlushGPUDirectRDMAWritesScope scope) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (target != cudaFlushGPUDirectRDMAWritesTargetCurrentDevice) return rt_ret(cudaErrorInvalidValue);
  if (scope != cudaFlushGPUDirectRDMAWritesToOwner && scope != cudaFlushGPUDirectRDMAWritesToAllDevices) {
    return rt_ret(cudaErrorInvalidValue);
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceGetHostAtomicCapabilities(unsigned int* capabilities,
                                                          const enum cudaAtomicOperation* operations,
                                                          unsigned int count, int device) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (device < 0 || device >= kDeviceCount) return rt_ret(cudaErrorInvalidDevice);
  if (count > 0 && (!capabilities || !operations)) return rt_ret(cudaErrorInvalidValue);
  for (unsigned int i = 0; i < count; ++i) {
    if (operations[i] < cudaAtomicOperationIntegerAdd || operations[i] > cudaAtomicOperationFloatMax) {
      return rt_ret(cudaErrorInvalidValue);
    }
    capabilities[i] = 0u;  /* GB10 measured: 0 for all 13 operations */
  }
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceGetP2PAtomicCapabilities(unsigned int* capabilities,
                                                         const enum cudaAtomicOperation* operations,
                                                         unsigned int count, int srcDevice, int dstDevice) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (srcDevice < 0 || srcDevice >= kDeviceCount || dstDevice < 0 || dstDevice >= kDeviceCount ||
      srcDevice == dstDevice) {
    return rt_ret(cudaErrorInvalidDevice);  /* GB10 measured: 101 for (0,0) and (0,1) */
  }
  if (count > 0 && (!capabilities || !operations)) return rt_ret(cudaErrorInvalidValue);
  for (unsigned int i = 0; i < count; ++i) capabilities[i] = 0u;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceGetGraphMemAttribute(int device, enum cudaGraphMemAttributeType attr, void* value) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  return rt_ret(graph_mem_get_attr_locked(s, device, static_cast<int>(attr), value));
}

cudaError_t CUDARTAPI cudaDeviceSetGraphMemAttribute(int device, enum cudaGraphMemAttributeType attr, void* value) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  return rt_ret(graph_mem_set_attr_locked(s, device, static_cast<int>(attr), value));
}

cudaError_t CUDARTAPI cudaDeviceGraphMemTrim(int device) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  return rt_ret(graph_mem_trim_locked(s, device));
}

cudaError_t CUDARTAPI cudaLaunchHostFunc_v2(cudaStream_t stream, cudaHostFn_t fn, void* userData, unsigned int syncMode) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!fn || (syncMode != cudaHostTaskBlocking && syncMode != cudaHostTaskSpinWait)) return rt_ret(cudaErrorInvalidValue);
  {
    RuntimeState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    (void)s.ensure_rt_ctx_locked();
    if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
    cudaError_t cerr = cudaSuccess;
    if (StreamRecord* cap = active_capture_stream_locked(s, stream, &cerr)) {
      return rt_ret(capture_record_host_locked(s, *cap, fn, userData, syncMode));
    }
    if (cerr != cudaSuccess) return rt_ret(cerr);
  }
  CallbackGuard guard;
  fn(userData);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemcpyBatchAsync(void* const* dsts, const void* const* srcs, const size_t* sizes, size_t count,
                                           struct cudaMemcpyAttributes* attrs, size_t* attrsIdxs, size_t numAttrs,
                                           cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!dsts || !srcs || !sizes || !batch_copy_attributes_ok(attrs, attrsIdxs, numAttrs, count)) return rt_ret(cudaErrorInvalidValue);
  if (stream == nullptr || stream == cudaStreamLegacy) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  cudaError_t cerr = cudaSuccess;
  if (active_capture_stream_locked(s, stream, &cerr)) return rt_ret(cudaErrorStreamCaptureUnsupported);  // the capture goes on
  if (cerr != cudaSuccess) return rt_ret(cerr);
  for (size_t i = 0; i < count; ++i) {
    if (sizes[i] == 0) return rt_ret(cudaErrorInvalidValue);
    const cudaError_t r = do_memcpy_1d_locked(s, dsts[i], srcs[i], sizes[i]);
    if (r != cudaSuccess) return rt_ret(r);
  }
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemcpyWithAttributesAsync(void* dst, const void* src, size_t size,
                                                    struct cudaMemcpyAttributes* attr, cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!attr) return rt_ret(cudaErrorInvalidValue);
  size_t idx = 0;
  return cudaMemcpyBatchAsync(&dst, &src, &size, 1u, attr, &idx, 1u, stream);
}

cudaError_t CUDARTAPI cudaMemcpy3DBatchAsync(size_t numOps, struct cudaMemcpy3DBatchOp* opList, unsigned long long flags,
                                             cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (flags != 0 || (numOps > 0 && !opList)) return rt_ret(cudaErrorInvalidValue);
  if (stream == nullptr || stream == cudaStreamLegacy) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  return rt_ret(batch_copy_3d_locked(s, stream, opList, numOps));
}

cudaError_t CUDARTAPI cudaMemcpy3DWithAttributesAsync(struct cudaMemcpy3DBatchOp* op, unsigned long long flags,
                                                      cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!op) return rt_ret(cudaErrorInvalidValue);
  return cudaMemcpy3DBatchAsync(1u, op, flags, stream);
}

cudaError_t CUDARTAPI cudaMemPrefetchBatchAsync(void** dptrs, size_t* sizes, size_t count,
                                                struct cudaMemLocation* prefetchLocs, size_t* prefetchLocIdxs,
                                                size_t numPrefetchLocs, unsigned long long flags, cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  cudaError_t refused = cudaSuccess;
  if (flags == 0 && capture_refuses(stream, &refused)) return rt_ret(refused);
  if (flags != 0 || (count > 0 && (!dptrs || !sizes))) return rt_ret(cudaErrorInvalidValue);
  if (numPrefetchLocs == 0 && count > 0) return rt_ret(cudaErrorInvalidValue);
  if (numPrefetchLocs > 0 && (!prefetchLocs || !prefetchLocIdxs)) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (stream == nullptr || stream == cudaStreamLegacy) return rt_ret(cudaErrorInvalidValue);
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  size_t li = 0;
  for (size_t i = 0; i < count; ++i) {
    while (li + 1 < numPrefetchLocs && prefetchLocIdxs[li + 1] <= i) ++li;
    const struct cudaMemLocation& loc = prefetchLocs[li];
    const cudaError_t err = prefetch_locked(s, reinterpret_cast<uintptr_t>(dptrs[i]), sizes[i], loc.type, loc.id);
    if (err != cudaSuccess) return rt_ret(err);
  }
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemDiscardBatchAsync(void** dptrs, size_t* sizes, size_t count, unsigned long long flags,
                                               cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  cudaError_t refused = cudaSuccess;
  if (flags == 0 && capture_refuses(stream, &refused)) return rt_ret(refused);
  if (flags != 0 || (count > 0 && (!dptrs || !sizes))) return rt_ret(cudaErrorInvalidValue);
  if (stream == nullptr || stream == cudaStreamLegacy) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  for (size_t i = 0; i < count; ++i) {
    if (!dptrs[i] || sizes[i] == 0) return rt_ret(cudaErrorInvalidValue);
    if (const AllocRecord* rec = s.find_alloc_locked(reinterpret_cast<uintptr_t>(dptrs[i]))) {
      if (rec->kind != AllocKind::Managed) return rt_ret(cudaErrorInvalidValue);
    }
  }
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemDiscardAndPrefetchBatchAsync(void** dptrs, size_t* sizes, size_t count,
                                                          struct cudaMemLocation* prefetchLocs, size_t* prefetchLocIdxs,
                                                          size_t numPrefetchLocs, unsigned long long flags,
                                                          cudaStream_t stream) {
  const cudaError_t r = cudaMemDiscardBatchAsync(dptrs, sizes, count, flags, stream);
  if (r != cudaSuccess) return r;
  return cudaMemPrefetchBatchAsync(dptrs, sizes, count, prefetchLocs, prefetchLocIdxs, numPrefetchLocs, flags, stream);
}

cudaError_t CUDARTAPI cudaMemGetLocationInfo(void* devPtr, size_t size, size_t summaryGranularity,
                                             size_t samplingGranularity, struct cudaMemLocation* location_out) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!devPtr || size == 0 || summaryGranularity == 0 || samplingGranularity == 0 || !location_out) {
    return rt_ret(cudaErrorInvalidValue);
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  const uintptr_t addr = reinterpret_cast<uintptr_t>(devPtr);
  if (const AllocRecord* rec = s.find_alloc_locked(addr)) {
    if (rec->kind == AllocKind::HostPinned) {
      location_out->type = cudaMemLocationTypeHost;
      location_out->id = 0;
    } else if (rec->kind == AllocKind::Managed && prefetched_to_host(*rec, addr)) {
      location_out->type = cudaMemLocationTypeHost;
      location_out->id = 0;
    } else {
      location_out->type = cudaMemLocationTypeDevice;
      location_out->id = rec->device;
    }
    return cudaSuccess;
  }
  if (s.find_vmm_mapping_locked(addr) != nullptr) {
    location_out->type = cudaMemLocationTypeDevice;
    location_out->id = 0;
    return cudaSuccess;
  }
  location_out->type = cudaMemLocationTypeHost;
  location_out->id = 0;
  return cudaSuccess;
}

/* ---- Runtime Stream Capture --------------------------------------------------------------- */

cudaError_t CUDARTAPI cudaThreadExchangeStreamCaptureMode(enum cudaStreamCaptureMode* mode) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!mode) return rt_ret(cudaErrorInvalidValue);
  if (*mode < cudaStreamCaptureModeGlobal || *mode > cudaStreamCaptureModeRelaxed) return rt_ret(cudaErrorInvalidValue);
  const enum cudaStreamCaptureMode prev = g_tls.capture_mode;
  g_tls.capture_mode = *mode;
  *mode = prev;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamBeginCaptureToGraph(cudaStream_t stream, cudaGraph_t graph,
                                                    const cudaGraphNode_t* dependencies,
                                                    const cudaGraphEdgeData* dependencyData, size_t numDependencies,
                                                    enum cudaStreamCaptureMode mode) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (mode < cudaStreamCaptureModeGlobal || mode > cudaStreamCaptureModeRelaxed) return rt_ret(cudaErrorInvalidValue);
  if (!graph || (numDependencies > 0 && !dependencies)) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (s.is_builtin_stream(stream)) return rt_ret(cudaErrorStreamCaptureUnsupported);
  auto sit = s.streams.find(stream);
  if (sit == s.streams.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  if (sit->second.capture_status != cudaStreamCaptureStatusNone) return rt_ret(cudaErrorIllegalState);
  if (s.graphs.find(graph) == s.graphs.end()) return rt_ret(cudaErrorInvalidValue);
  for (size_t i = 0; i < numDependencies; ++i) {
    auto nit = dependencies[i] ? s.graph_nodes.find(dependencies[i]) : s.graph_nodes.end();
    if (nit == s.graph_nodes.end() || nit->second.graph != graph) return rt_ret(cudaErrorInvalidValue);
  }
  StreamRecord& sr = sit->second;
  sr.capture_status = cudaStreamCaptureStatusActive;
  sr.capture_id = s.next_capture_id++;
  sr.capture_graph = graph;
  sr.capture_origin = true;
  sr.capture_external_graph = true;
  sr.capture_mode = mode;
  sr.capture_thread = &g_tls;
  sr.capture_deps.assign(dependencies, dependencies + numDependencies);
  sr.capture_edge_data.resize(numDependencies);
  for (size_t i = 0; i < numDependencies; ++i) {
    if (dependencyData) {
      sr.capture_edge_data[i].from_port = dependencyData[i].from_port;
      sr.capture_edge_data[i].to_port = dependencyData[i].to_port;
      sr.capture_edge_data[i].type = dependencyData[i].type;
      memset(sr.capture_edge_data[i].reserved, 0, sizeof(sr.capture_edge_data[i].reserved));
    } else {
      memset(&sr.capture_edge_data[i], 0, sizeof(sr.capture_edge_data[i]));
    }
  }
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamBeginCapture(cudaStream_t stream, enum cudaStreamCaptureMode mode) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (mode < cudaStreamCaptureModeGlobal || mode > cudaStreamCaptureModeRelaxed) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (s.is_builtin_stream(stream)) return rt_ret(cudaErrorStreamCaptureUnsupported);
  auto sit = s.streams.find(stream);
  if (sit == s.streams.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  if (sit->second.capture_status != cudaStreamCaptureStatusNone) return rt_ret(cudaErrorIllegalState);
  const CUgraph g = graph_alloc_handle_locked(s);
  StreamRecord& sr = sit->second;
  sr.capture_status = cudaStreamCaptureStatusActive;
  sr.capture_id = s.next_capture_id++;
  sr.capture_graph = g;
  sr.capture_origin = true;
  sr.capture_external_graph = false;
  sr.capture_mode = mode;
  sr.capture_thread = &g_tls;
  sr.capture_deps.clear();
  sr.capture_edge_data.clear();
  return cudaSuccess;
}

// Whether the stream where the capture began waits, directly or not, for the last work of all other streams in it.
static bool capture_joined_locked(const RuntimeState& s, const StreamRecord& origin) {
  std::map<CUgraphNode, bool> before;
  std::vector<CUgraphNode> todo = origin.capture_deps;
  while (!todo.empty()) {
    const CUgraphNode n = todo.back();
    todo.pop_back();
    const auto it = s.graph_nodes.find(n);
    if (it == s.graph_nodes.end() || !before.emplace(n, true).second) continue;
    todo.insert(todo.end(), it->second.deps.begin(), it->second.deps.end());
  }
  for (const auto& kv : s.streams) {
    if (kv.second.capture_id != origin.capture_id) continue;
    for (const CUgraphNode n : kv.second.capture_deps) {
      if (before.count(n) == 0) return false;
    }
  }
  return true;
}

cudaError_t CUDARTAPI cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* pGraph) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!pGraph) return rt_ret(cudaErrorInvalidValue);
  *pGraph = nullptr;
  std::vector<std::pair<CUhostFn, void*>> pending_destroy;
  cudaError_t ret = cudaSuccess;
  {
    RuntimeState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    (void)s.ensure_rt_ctx_locked();
    if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
    auto sit = s.streams.find(stream);
    if (sit == s.streams.end() || sit->second.capture_status == cudaStreamCaptureStatusNone) {
      return rt_ret(cudaErrorIllegalState);  /* GB10 measured: 401 */
    }
    if (!sit->second.capture_origin) {
      invalidate_capture_id_locked(s, sit->second.capture_id);
      return rt_ret(cudaErrorStreamCaptureUnmatched);
    }
    if (sit->second.capture_status == cudaStreamCaptureStatusInvalidated) {
      ret = cudaErrorStreamCaptureInvalidated;
    } else if (!capture_joined_locked(s, sit->second)) {
      ret = cudaErrorStreamCaptureUnjoined;
    } else if (sit->second.capture_mode != cudaStreamCaptureModeRelaxed && sit->second.capture_thread != &g_tls) {
      ret = cudaErrorStreamCaptureWrongThread;
    }
    const bool ext_graph = sit->second.capture_external_graph;
    const uint64_t cap_id = sit->second.capture_id;
    const CUgraph g = sit->second.capture_graph;
    for (auto& kv : s.streams) {
      if (kv.second.capture_id == cap_id) {
        kv.second.capture_status = cudaStreamCaptureStatusNone;
        kv.second.capture_id = 0;
        kv.second.capture_graph = nullptr;
        kv.second.capture_origin = false;
        kv.second.capture_external_graph = false;
        kv.second.capture_deps.clear();
        kv.second.capture_edge_data.clear();
      }
    }
    for (auto& kv : s.events) {
      if (kv.second.captured_id == cap_id) {
        kv.second.captured_graph = nullptr;
        kv.second.captured_deps.clear();
        kv.second.captured_edge_data.clear();
      }
    }
    if (ret == cudaSuccess) {
      *pGraph = g;
    } else if (!ext_graph && g) {
      graph_destroy_locked(s, g, pending_destroy);
    }
  }
  run_pending_destroys(pending_destroy);
  return rt_ret(ret);
}

cudaError_t CUDARTAPI cudaStreamGetCaptureInfo(cudaStream_t stream, enum cudaStreamCaptureStatus* captureStatus_out,
                                               unsigned long long* id_out, cudaGraph_t* graph_out,
                                               const cudaGraphNode_t** dependencies_out,
                                               const cudaGraphEdgeData** edgeData_out, size_t* numDependencies_out) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!captureStatus_out) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  auto sit = s.streams.find(stream);
  if (sit == s.streams.end() || sit->second.capture_status == cudaStreamCaptureStatusNone) {
    *captureStatus_out = cudaStreamCaptureStatusNone;
    return cudaSuccess;  /* GB10 measured: leaves id_out untouched when None */
  }
  const StreamRecord& sr = sit->second;
  *captureStatus_out = sr.capture_status;
  if (id_out) *id_out = static_cast<unsigned long long>(sr.capture_id);
  if (sr.capture_status == cudaStreamCaptureStatusActive) {
    if (graph_out) *graph_out = sr.capture_graph;
    if (dependencies_out) *dependencies_out = sr.capture_deps.empty() ? nullptr : sr.capture_deps.data();
    if (edgeData_out) {
      *edgeData_out = sr.capture_edge_data.empty()
                          ? nullptr
                          : reinterpret_cast<const cudaGraphEdgeData*>(sr.capture_edge_data.data());
    }
    if (numDependencies_out) *numDependencies_out = sr.capture_deps.size();
  }
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamUpdateCaptureDependencies(cudaStream_t stream, cudaGraphNode_t* dependencies,
                                                          const cudaGraphEdgeData* dependencyData,
                                                          size_t numDependencies, unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (flags != cudaStreamAddCaptureDependencies && flags != cudaStreamSetCaptureDependencies) {
    return rt_ret(cudaErrorInvalidValue);
  }
  if (numDependencies > 0 && !dependencies) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  auto sit = s.streams.find(stream);
  if (sit == s.streams.end() || sit->second.capture_status != cudaStreamCaptureStatusActive) {
    return rt_ret(cudaErrorIllegalState);
  }
  StreamRecord& sr = sit->second;
  for (size_t i = 0; i < numDependencies; ++i) {
    auto nit = dependencies[i] ? s.graph_nodes.find(dependencies[i]) : s.graph_nodes.end();
    if (nit == s.graph_nodes.end() || nit->second.graph != sr.capture_graph) return rt_ret(cudaErrorInvalidValue);
  }
  if (flags == cudaStreamSetCaptureDependencies) {
    sr.capture_deps.clear();
    sr.capture_edge_data.clear();
  }
  for (size_t i = 0; i < numDependencies; ++i) {
    if (std::find(sr.capture_deps.begin(), sr.capture_deps.end(), dependencies[i]) == sr.capture_deps.end()) {
      sr.capture_deps.push_back(dependencies[i]);
      CUgraphEdgeData ed;
      memset(&ed, 0, sizeof(ed));
      if (dependencyData) {
        ed.from_port = dependencyData[i].from_port;
        ed.to_port = dependencyData[i].to_port;
        ed.type = dependencyData[i].type;
      }
      sr.capture_edge_data.push_back(ed);
    }
  }
  return cudaSuccess;
}

/* ---- Runtime CUDA Graphs & User Objects --------------------------------------------------- */

cudaError_t CUDARTAPI cudaGraphCreate(cudaGraph_t* pGraph, unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!pGraph || flags != 0) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  *pGraph = graph_alloc_handle_locked(s);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphDestroy(cudaGraph_t graph) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!graph) return rt_ret(cudaErrorInvalidValue);
  std::vector<std::pair<CUhostFn, void*>> pending_destroy;
  {
    RuntimeState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    (void)s.ensure_rt_ctx_locked();
    if (s.graphs.find(graph) == s.graphs.end()) return rt_ret(cudaErrorInvalidValue);
    graph_destroy_locked(s, graph, pending_destroy);
  }
  run_pending_destroys(pending_destroy);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphClone(cudaGraph_t* pGraphClone, cudaGraph_t originalGraph) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  return rt_ret(graph_clone_locked(s, originalGraph, pGraphClone));
}

cudaError_t CUDARTAPI cudaGraphNodeFindInClone(cudaGraphNode_t* pNode, cudaGraphNode_t originalNode, cudaGraph_t clonedGraph) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!pNode || !originalNode || !clonedGraph) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto git = s.graphs.find(clonedGraph);
  if (git == s.graphs.end()) return rt_ret(cudaErrorInvalidValue);
  auto mit = git->second.clone_map.find(originalNode);
  if (mit == git->second.clone_map.end()) return rt_ret(cudaErrorInvalidValue);
  *pNode = mit->second;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphGetId(cudaGraph_t hGraph, unsigned int* graphID) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!hGraph || !graphID) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto git = s.graphs.find(hGraph);
  if (git == s.graphs.end()) return rt_ret(cudaErrorInvalidValue);
  *graphID = git->second.graph_id;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphExecGetId(cudaGraphExec_t hGraphExec, unsigned int* graphID) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!hGraphExec || !graphID) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto it = s.graph_execs.find(hGraphExec);
  if (it == s.graph_execs.end()) return rt_ret(cudaErrorInvalidValue);
  *graphID = it->second.exec_id;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphExecGetFlags(cudaGraphExec_t graphExec, unsigned long long* flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!graphExec || !flags) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto it = s.graph_execs.find(graphExec);
  if (it == s.graph_execs.end()) return rt_ret(cudaErrorInvalidValue);
  *flags = static_cast<unsigned long long>(it->second.flags);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphGetNodes(cudaGraph_t graph, cudaGraphNode_t* nodes, size_t* numNodes) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!graph || !numNodes) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto git = s.graphs.find(graph);
  if (git == s.graphs.end()) return rt_ret(cudaErrorInvalidValue);
  const auto& nv = git->second.nodes;
  if (!nodes) {
    *numNodes = nv.size();
    return cudaSuccess;
  }
  const size_t n = std::min(*numNodes, nv.size());
  for (size_t i = 0; i < n; ++i) nodes[i] = nv[i];
  *numNodes = n;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphGetRootNodes(cudaGraph_t graph, cudaGraphNode_t* pRootNodes, size_t* pNumRootNodes) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!graph || !pNumRootNodes) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto git = s.graphs.find(graph);
  if (git == s.graphs.end()) return rt_ret(cudaErrorInvalidValue);
  std::vector<CUgraphNode> roots;
  for (CUgraphNode n : git->second.nodes) {
    if (s.graph_nodes.at(n).deps.empty()) roots.push_back(n);
  }
  if (!pRootNodes) {
    *pNumRootNodes = roots.size();
    return cudaSuccess;
  }
  const size_t c = std::min(*pNumRootNodes, roots.size());
  for (size_t i = 0; i < c; ++i) pRootNodes[i] = roots[i];
  *pNumRootNodes = c;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphGetEdges(cudaGraph_t graph, cudaGraphNode_t* from, cudaGraphNode_t* to,
                                        cudaGraphEdgeData* edgeData, size_t* numEdges) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!graph || !numEdges || ((from == nullptr) != (to == nullptr))) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto git = s.graphs.find(graph);
  if (git == s.graphs.end()) return rt_ret(cudaErrorInvalidValue);
  size_t total = 0;
  for (CUgraphNode n : git->second.nodes) total += s.graph_nodes.at(n).deps.size();
  if (!from) {
    *numEdges = total;
    return cudaSuccess;
  }
  size_t cap = *numEdges, written = 0;
  for (CUgraphNode n : git->second.nodes) {
    const GraphNodeRecord& nr = s.graph_nodes.at(n);
    for (size_t i = 0; i < nr.deps.size() && written < cap; ++i) {
      from[written] = nr.deps[i];
      to[written] = n;
      if (edgeData) memcpy(&edgeData[written], &nr.dep_edge_data[i], sizeof(cudaGraphEdgeData));
      ++written;
    }
  }
  *numEdges = written;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphNodeGetType(cudaGraphNode_t node, enum cudaGraphNodeType* pType) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!node || !pType) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto nit = s.graph_nodes.find(node);
  if (nit == s.graph_nodes.end()) return rt_ret(cudaErrorInvalidValue);
  *pType = static_cast<enum cudaGraphNodeType>(static_cast<int>(nit->second.type));
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphNodeGetContainingGraph(cudaGraphNode_t hNode, cudaGraph_t* phGraph) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!hNode || !phGraph) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto nit = s.graph_nodes.find(hNode);
  if (nit == s.graph_nodes.end()) return rt_ret(cudaErrorInvalidValue);
  *phGraph = nit->second.graph;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphNodeGetLocalId(cudaGraphNode_t hNode, unsigned int* nodeId) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!hNode || !nodeId) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto nit = s.graph_nodes.find(hNode);
  if (nit == s.graph_nodes.end()) return rt_ret(cudaErrorInvalidValue);
  *nodeId = nit->second.local_id;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphNodeGetToolsId(cudaGraphNode_t hNode, unsigned long long* toolsNodeId) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!hNode || !toolsNodeId) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto nit = s.graph_nodes.find(hNode);
  if (nit == s.graph_nodes.end()) return rt_ret(cudaErrorInvalidValue);
  *toolsNodeId = static_cast<unsigned long long>(nit->second.tools_id);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphNodeGetDependencies(cudaGraphNode_t node, cudaGraphNode_t* pDependencies,
                                                   cudaGraphEdgeData* edgeData, size_t* pNumDependencies) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!node || !pNumDependencies) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto nit = s.graph_nodes.find(node);
  if (nit == s.graph_nodes.end()) return rt_ret(cudaErrorInvalidValue);
  const auto& dv = nit->second.deps;
  if (!pDependencies) {
    *pNumDependencies = dv.size();
    return cudaSuccess;
  }
  const size_t n = std::min(*pNumDependencies, dv.size());
  for (size_t i = 0; i < n; ++i) {
    pDependencies[i] = dv[i];
    if (edgeData) memcpy(&edgeData[i], &nit->second.dep_edge_data[i], sizeof(cudaGraphEdgeData));
  }
  *pNumDependencies = n;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphNodeGetDependentNodes(cudaGraphNode_t node, cudaGraphNode_t* pDependentNodes,
                                                     cudaGraphEdgeData* edgeData, size_t* pNumDependentNodes) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!node || !pNumDependentNodes) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto nit = s.graph_nodes.find(node);
  if (nit == s.graph_nodes.end()) return rt_ret(cudaErrorInvalidValue);
  const auto& dv = nit->second.dependents;
  if (!pDependentNodes) {
    *pNumDependentNodes = dv.size();
    return cudaSuccess;
  }
  const size_t n = std::min(*pNumDependentNodes, dv.size());
  for (size_t i = 0; i < n; ++i) {
    pDependentNodes[i] = dv[i];
    if (edgeData) memcpy(&edgeData[i], &nit->second.dependent_edge_data[i], sizeof(cudaGraphEdgeData));
  }
  *pNumDependentNodes = n;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphAddDependencies(cudaGraph_t graph, const cudaGraphNode_t* from, const cudaGraphNode_t* to,
                                               const cudaGraphEdgeData* edgeData, size_t numDependencies) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!graph || (numDependencies > 0 && (!from || !to))) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (s.graphs.find(graph) == s.graphs.end()) return rt_ret(cudaErrorInvalidValue);
  for (size_t i = 0; i < numDependencies; ++i) {
    CUgraphEdgeData ed;
    memset(&ed, 0, sizeof(ed));
    if (edgeData) memcpy(&ed, &edgeData[i], sizeof(ed));
    const cudaError_t r = graph_add_edge_locked(s, graph, from[i], to[i], edgeData ? &ed : nullptr);
    if (r != cudaSuccess) return rt_ret(r);
  }
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphRemoveDependencies(cudaGraph_t graph, const cudaGraphNode_t* from, const cudaGraphNode_t* to,
                                                  const cudaGraphEdgeData* edgeData, size_t numDependencies) {
  (void)edgeData;
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!graph || (numDependencies > 0 && (!from || !to))) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (s.graphs.find(graph) == s.graphs.end()) return rt_ret(cudaErrorInvalidValue);
  // A graph with memory nodes does not lose nodes or dependencies.
  if (graph_contains_mem_node_locked(s, graph)) return rt_ret(cudaErrorNotSupported);
  for (size_t i = 0; i < numDependencies; ++i) {
    const cudaError_t r = graph_remove_edge_locked(s, graph, from[i], to[i]);
    if (r != cudaSuccess) return rt_ret(r);
  }
  return cudaSuccess;
}

static cudaError_t graph_destroy_node_locked(RuntimeState& s, CUgraphNode node,
                                            std::vector<std::pair<CUhostFn, void*>>& pending_destroy) {
  auto nit = s.graph_nodes.find(node);
  if (nit == s.graph_nodes.end()) return cudaErrorInvalidValue;
  const CUgraph g = nit->second.graph;
  // A graph with memory nodes does not lose nodes or dependencies.
  if (graph_contains_mem_node_locked(s, g)) return cudaErrorNotSupported;
  const std::vector<CUgraphNode> deps = nit->second.deps;
  const std::vector<CUgraphNode> dependents = nit->second.dependents;
  for (CUgraphNode d : deps) (void)graph_remove_edge_locked(s, g, d, node);
  for (CUgraphNode dep : dependents) (void)graph_remove_edge_locked(s, g, node, dep);
  auto git = s.graphs.find(g);
  if (git != s.graphs.end()) {
    auto& nv = git->second.nodes;
    nv.erase(std::remove(nv.begin(), nv.end(), node), nv.end());
  }
  const CUgraph cg = nit->second.child_graph;
  s.graph_nodes.erase(nit);
  if (cg) graph_destroy_locked(s, cg, pending_destroy);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphDestroyNode(cudaGraphNode_t node) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!node) return rt_ret(cudaErrorInvalidValue);
  std::vector<std::pair<CUhostFn, void*>> pending_destroy;
  {
    RuntimeState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    (void)s.ensure_rt_ctx_locked();
    const auto status = graph_destroy_node_locked(s, node, pending_destroy);
    if (status != cudaSuccess) return rt_ret(status);
  }
  run_pending_destroys(pending_destroy);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphAddEmptyNode(cudaGraphNode_t* pGraphNode, cudaGraph_t graph,
                                            const cudaGraphNode_t* pDependencies, size_t numDependencies) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!pGraphNode) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  GraphNodeRecord* nr = nullptr;
  const cudaError_t r = graph_create_node_locked(s, graph, pDependencies, nullptr, numDependencies,
                                                 CU_GRAPH_NODE_TYPE_EMPTY, &nr);
  if (r != cudaSuccess) return rt_ret(r);
  *pGraphNode = nr->handle;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphAddMemcpyNode(cudaGraphNode_t* pGraphNode, cudaGraph_t graph,
                                             const cudaGraphNode_t* pDependencies, size_t numDependencies,
                                             const struct cudaMemcpy3DParms* pCopyParams) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!pGraphNode || !pCopyParams) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  const cudaError_t bad = graph_copy_check_rt_locked(s, *pCopyParams);
  if (bad != cudaSuccess) return rt_ret(bad);
  GraphNodeRecord* nr = nullptr;
  const cudaError_t r = graph_create_node_locked(s, graph, pDependencies, nullptr, numDependencies,
                                                 CU_GRAPH_NODE_TYPE_MEMCPY, &nr);
  if (r != cudaSuccess) return rt_ret(r);
  nr->memcpy_is_rt = true;
  nr->memcpy_is_1d = false;
  nr->memcpy_rt = *pCopyParams;
  *pGraphNode = nr->handle;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphAddMemcpyNode1D(cudaGraphNode_t* pGraphNode, cudaGraph_t graph,
                                               const cudaGraphNode_t* pDependencies, size_t numDependencies,
                                               void* dst, const void* src, size_t count, enum cudaMemcpyKind kind) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!pGraphNode) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  const struct cudaMemcpy3DParms p = graph_copy_1d(dst, src, count, kind);
  const cudaError_t bad = graph_copy_check_rt_locked(s, p);
  if (bad != cudaSuccess) return rt_ret(bad);
  GraphNodeRecord* nr = nullptr;
  const cudaError_t r = graph_create_node_locked(s, graph, pDependencies, nullptr, numDependencies,
                                                 CU_GRAPH_NODE_TYPE_MEMCPY, &nr);
  if (r != cudaSuccess) return rt_ret(r);
  nr->memcpy_is_rt = true;
  nr->memcpy_is_1d = true;
  nr->memcpy_dst1d = dst;
  nr->memcpy_src1d = src;
  nr->memcpy_count1d = count;
  nr->memcpy_kind1d = kind;
  nr->memcpy_rt = p;
  *pGraphNode = nr->handle;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphAddMemcpyNodeToSymbol(cudaGraphNode_t* pGraphNode, cudaGraph_t graph,
                                                     const cudaGraphNode_t* pDependencies, size_t numDependencies,
                                                     const void* symbol, const void* src, size_t count, size_t offset,
                                                     enum cudaMemcpyKind kind) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!symbol) return rt_ret(cudaErrorInvalidSymbol);
  void* dst = const_cast<uint8_t*>(static_cast<const uint8_t*>(symbol)) + offset;
  return cudaGraphAddMemcpyNode1D(pGraphNode, graph, pDependencies, numDependencies, dst, src, count, kind);
}

cudaError_t CUDARTAPI cudaGraphAddMemcpyNodeFromSymbol(cudaGraphNode_t* pGraphNode, cudaGraph_t graph,
                                                       const cudaGraphNode_t* pDependencies, size_t numDependencies,
                                                       void* dst, const void* symbol, size_t count, size_t offset,
                                                       enum cudaMemcpyKind kind) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!symbol) return rt_ret(cudaErrorInvalidSymbol);
  const void* src = static_cast<const uint8_t*>(symbol) + offset;
  return cudaGraphAddMemcpyNode1D(pGraphNode, graph, pDependencies, numDependencies, dst, src, count, kind);
}

cudaError_t CUDARTAPI cudaGraphMemcpyNodeGetParams(cudaGraphNode_t node, struct cudaMemcpy3DParms* pNodeParams) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!node || !pNodeParams) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto nit = s.graph_nodes.find(node);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_MEMCPY) return rt_ret(cudaErrorInvalidValue);
  *pNodeParams = nit->second.memcpy_rt;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphMemcpyNodeSetParams(cudaGraphNode_t node, const struct cudaMemcpy3DParms* pNodeParams) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!node || !pNodeParams) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto nit = s.graph_nodes.find(node);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_MEMCPY) return rt_ret(cudaErrorInvalidValue);
  const cudaError_t bad = graph_copy_check_rt_locked(s, *pNodeParams);
  if (bad != cudaSuccess) return rt_ret(bad);
  nit->second.memcpy_is_rt = true;
  nit->second.memcpy_is_1d = false;
  nit->second.memcpy_rt = *pNodeParams;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphMemcpyNodeSetParams1D(cudaGraphNode_t node, void* dst, const void* src, size_t count,
                                                     enum cudaMemcpyKind kind) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!node) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto nit = s.graph_nodes.find(node);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_MEMCPY) return rt_ret(cudaErrorInvalidValue);
  const struct cudaMemcpy3DParms p = graph_copy_1d(dst, src, count, kind);
  const cudaError_t bad = graph_copy_check_rt_locked(s, p);
  if (bad != cudaSuccess) return rt_ret(bad);
  nit->second.memcpy_is_rt = true;
  nit->second.memcpy_is_1d = true;
  nit->second.memcpy_dst1d = dst;
  nit->second.memcpy_src1d = src;
  nit->second.memcpy_count1d = count;
  nit->second.memcpy_kind1d = kind;
  nit->second.memcpy_rt = p;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphMemcpyNodeSetParamsToSymbol(cudaGraphNode_t node, const void* symbol, const void* src,
                                                           size_t count, size_t offset, enum cudaMemcpyKind kind) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!symbol) return rt_ret(cudaErrorInvalidSymbol);
  void* dst = const_cast<uint8_t*>(static_cast<const uint8_t*>(symbol)) + offset;
  return cudaGraphMemcpyNodeSetParams1D(node, dst, src, count, kind);
}

cudaError_t CUDARTAPI cudaGraphMemcpyNodeSetParamsFromSymbol(cudaGraphNode_t node, void* dst, const void* symbol,
                                                             size_t count, size_t offset, enum cudaMemcpyKind kind) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!symbol) return rt_ret(cudaErrorInvalidSymbol);
  const void* src = static_cast<const uint8_t*>(symbol) + offset;
  return cudaGraphMemcpyNodeSetParams1D(node, dst, src, count, kind);
}

cudaError_t CUDARTAPI cudaGraphAddMemsetNode(cudaGraphNode_t* pGraphNode, cudaGraph_t graph,
                                             const cudaGraphNode_t* pDependencies, size_t numDependencies,
                                             const struct cudaMemsetParams* pMemsetParams) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!pGraphNode || !pMemsetParams) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  const CUDA_MEMSET_NODE_PARAMS p = graph_memset_from_rt(*pMemsetParams);
  if (!graph_memset_fits_locked(s, p)) return rt_ret(cudaErrorInvalidValue);
  GraphNodeRecord* nr = nullptr;
  const cudaError_t r = graph_create_node_locked(s, graph, pDependencies, nullptr, numDependencies,
                                                 CU_GRAPH_NODE_TYPE_MEMSET, &nr);
  if (r != cudaSuccess) return rt_ret(r);
  nr->memset_params = p;
  *pGraphNode = nr->handle;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphMemsetNodeGetParams(cudaGraphNode_t node, struct cudaMemsetParams* pNodeParams) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!node || !pNodeParams) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto nit = s.graph_nodes.find(node);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_MEMSET) return rt_ret(cudaErrorInvalidValue);
  pNodeParams->dst = reinterpret_cast<void*>(static_cast<uintptr_t>(nit->second.memset_params.dst));
  pNodeParams->pitch = nit->second.memset_params.pitch;
  pNodeParams->value = nit->second.memset_params.value;
  pNodeParams->elementSize = nit->second.memset_params.elementSize;
  pNodeParams->width = nit->second.memset_params.width;
  pNodeParams->height = nit->second.memset_params.height;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphMemsetNodeSetParams(cudaGraphNode_t node, const struct cudaMemsetParams* pNodeParams) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!node || !pNodeParams) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto nit = s.graph_nodes.find(node);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_MEMSET) return rt_ret(cudaErrorInvalidValue);
  const CUDA_MEMSET_NODE_PARAMS p = graph_memset_from_rt(*pNodeParams);
  if (!graph_memset_fits_locked(s, p)) return rt_ret(cudaErrorInvalidValue);
  nit->second.memset_params = p;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphAddHostNode(cudaGraphNode_t* pGraphNode, cudaGraph_t graph,
                                           const cudaGraphNode_t* pDependencies, size_t numDependencies,
                                           const struct cudaHostNodeParams* pNodeParams) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!pGraphNode || !pNodeParams || !pNodeParams->fn) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  GraphNodeRecord* nr = nullptr;
  const cudaError_t r = graph_create_node_locked(s, graph, pDependencies, nullptr, numDependencies,
                                                 CU_GRAPH_NODE_TYPE_HOST, &nr);
  if (r != cudaSuccess) return rt_ret(r);
  nr->host_params.fn = pNodeParams->fn;
  nr->host_params.userData = pNodeParams->userData;
  nr->host_sync_mode = 0u;
  *pGraphNode = nr->handle;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphHostNodeGetParams(cudaGraphNode_t node, struct cudaHostNodeParams* pNodeParams) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!node || !pNodeParams) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto nit = s.graph_nodes.find(node);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_HOST) return rt_ret(cudaErrorInvalidValue);
  pNodeParams->fn = nit->second.host_params.fn;
  pNodeParams->userData = nit->second.host_params.userData;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphHostNodeSetParams(cudaGraphNode_t node, const struct cudaHostNodeParams* pNodeParams) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!node || !pNodeParams || !pNodeParams->fn) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto nit = s.graph_nodes.find(node);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_HOST) return rt_ret(cudaErrorInvalidValue);
  nit->second.host_params.fn = pNodeParams->fn;
  nit->second.host_params.userData = pNodeParams->userData;
  return cudaSuccess;
}

static cudaError_t graph_add_child_node_locked(RuntimeState& s, CUgraphNode* out, CUgraph graph,
                                                const CUgraphNode* dependencies, size_t count,
                                                CUgraph child) {
  CUgraph cloned = nullptr;
  const cudaError_t cr = graph_clone_locked(s, child, &cloned);
  if (cr != cudaSuccess) return cr;
  s.graphs.at(cloned).is_child_owned = true;
  GraphNodeRecord* nr = nullptr;
  const cudaError_t r = graph_create_node_locked(s, graph, dependencies, nullptr, count,
                                                 CU_GRAPH_NODE_TYPE_GRAPH, &nr);
  if (r != cudaSuccess) {
    std::vector<std::pair<CUhostFn, void*>> tmp;
    graph_destroy_locked(s, cloned, tmp);
    return r;
  }
  nr->child_graph = cloned;
  *out = nr->handle;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphAddChildGraphNode(cudaGraphNode_t* pGraphNode, cudaGraph_t graph,
                                                 const cudaGraphNode_t* pDependencies, size_t numDependencies,
                                                 cudaGraph_t childGraph) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!pGraphNode || !childGraph || childGraph == graph) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  return rt_ret(graph_add_child_node_locked(s, pGraphNode, graph, pDependencies, numDependencies, childGraph));
}

cudaError_t CUDARTAPI cudaGraphChildGraphNodeGetGraph(cudaGraphNode_t node, cudaGraph_t* pGraph) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!node || !pGraph) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto nit = s.graph_nodes.find(node);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_GRAPH) return rt_ret(cudaErrorInvalidValue);
  *pGraph = nit->second.child_graph;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphAddEventRecordNode(cudaGraphNode_t* pGraphNode, cudaGraph_t graph,
                                                  const cudaGraphNode_t* pDependencies, size_t numDependencies,
                                                  cudaEvent_t event) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!pGraphNode || !event) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (s.events.find(event) == s.events.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  GraphNodeRecord* nr = nullptr;
  const cudaError_t r = graph_create_node_locked(s, graph, pDependencies, nullptr, numDependencies,
                                                 CU_GRAPH_NODE_TYPE_EVENT_RECORD, &nr);
  if (r != cudaSuccess) return rt_ret(r);
  nr->event = event;
  *pGraphNode = nr->handle;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphEventRecordNodeGetEvent(cudaGraphNode_t node, cudaEvent_t* event_out) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!node || !event_out) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto nit = s.graph_nodes.find(node);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_EVENT_RECORD) return rt_ret(cudaErrorInvalidValue);
  *event_out = nit->second.event;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphEventRecordNodeSetEvent(cudaGraphNode_t node, cudaEvent_t event) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!node || !event) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (s.events.find(event) == s.events.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  auto nit = s.graph_nodes.find(node);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_EVENT_RECORD) return rt_ret(cudaErrorInvalidValue);
  nit->second.event = event;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphAddEventWaitNode(cudaGraphNode_t* pGraphNode, cudaGraph_t graph,
                                                const cudaGraphNode_t* pDependencies, size_t numDependencies,
                                                cudaEvent_t event) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!pGraphNode || !event) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (s.events.find(event) == s.events.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  GraphNodeRecord* nr = nullptr;
  const cudaError_t r = graph_create_node_locked(s, graph, pDependencies, nullptr, numDependencies,
                                                 CU_GRAPH_NODE_TYPE_WAIT_EVENT, &nr);
  if (r != cudaSuccess) return rt_ret(r);
  nr->event = event;
  *pGraphNode = nr->handle;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphEventWaitNodeGetEvent(cudaGraphNode_t node, cudaEvent_t* event_out) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!node || !event_out) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto nit = s.graph_nodes.find(node);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_WAIT_EVENT) return rt_ret(cudaErrorInvalidValue);
  *event_out = nit->second.event;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphEventWaitNodeSetEvent(cudaGraphNode_t node, cudaEvent_t event) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!node || !event) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (s.events.find(event) == s.events.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  auto nit = s.graph_nodes.find(node);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_WAIT_EVENT) return rt_ret(cudaErrorInvalidValue);
  nit->second.event = event;
  return cudaSuccess;
}

static cudaError_t graph_add_mem_alloc_node_locked(RuntimeState& s, CUgraphNode* out, CUgraph graph,
                                                     const CUgraphNode* dependencies, size_t count,
                                                     size_t bytesize, void** dptr) {
  void* p = nullptr;
  const cudaError_t ar = graph_memory_reserve_locked(s, bytesize, &p);
  if (ar != cudaSuccess) return ar;
  GraphNodeRecord* nr = nullptr;
  const cudaError_t r = graph_create_node_locked(s, graph, dependencies, nullptr, count,
                                                 CU_GRAPH_NODE_TYPE_MEM_ALLOC, &nr);
  if (r != cudaSuccess) {
    graph_memory_collect_locked(s);
    return r;
  }
  memset(&nr->alloc_params, 0, sizeof(nr->alloc_params));
  nr->alloc_params.poolProps.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
  nr->alloc_params.poolProps.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  nr->alloc_params.poolProps.location.id = 0;
  nr->alloc_params.bytesize = bytesize;
  nr->alloc_params.dptr = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(p));
  *dptr = p;
  *out = nr->handle;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphAddMemAllocNode(cudaGraphNode_t* pGraphNode, cudaGraph_t graph,
                                               const cudaGraphNode_t* pDependencies, size_t numDependencies,
                                               struct cudaMemAllocNodeParams* nodeParams) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!pGraphNode || !nodeParams || nodeParams->bytesize == 0) return rt_ret(cudaErrorInvalidValue);
  if (nodeParams->poolProps.allocType != cudaMemAllocationTypePinned ||
      nodeParams->poolProps.location.type != cudaMemLocationTypeDevice ||
      nodeParams->poolProps.location.id != 0) {
    return rt_ret(cudaErrorInvalidValue);
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  return rt_ret(graph_add_mem_alloc_node_locked(s, pGraphNode, graph, pDependencies, numDependencies,
                                                  nodeParams->bytesize, &nodeParams->dptr));
}

cudaError_t CUDARTAPI cudaGraphMemAllocNodeGetParams(cudaGraphNode_t node, struct cudaMemAllocNodeParams* params_out) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!node || !params_out) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto nit = s.graph_nodes.find(node);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_MEM_ALLOC) return rt_ret(cudaErrorInvalidValue);
  memset(params_out, 0, sizeof(*params_out));
  params_out->poolProps.allocType = cudaMemAllocationTypePinned;
  params_out->poolProps.location.type = cudaMemLocationTypeDevice;
  params_out->poolProps.location.id = 0;
  params_out->bytesize = nit->second.alloc_params.bytesize;
  params_out->dptr = reinterpret_cast<void*>(static_cast<uintptr_t>(nit->second.alloc_params.dptr));
  return cudaSuccess;
}

static cudaError_t graph_add_mem_free_node_locked(RuntimeState& s, CUgraphNode* out, CUgraph graph,
                                                    const CUgraphNode* dependencies, size_t count, void* dptr) {
  if (!graph_can_free_locked(s, graph, dptr)) return cudaErrorInvalidValue;
  GraphNodeRecord* nr = nullptr;
  const cudaError_t r = graph_create_node_locked(s, graph, dependencies, nullptr, count,
                                                 CU_GRAPH_NODE_TYPE_MEM_FREE, &nr);
  if (r != cudaSuccess) return r;
  nr->free_dptr = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(dptr));
  *out = nr->handle;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphAddMemFreeNode(cudaGraphNode_t* pGraphNode, cudaGraph_t graph,
                                              const cudaGraphNode_t* pDependencies, size_t numDependencies, void* dptr) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!pGraphNode || !dptr) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  return rt_ret(graph_add_mem_free_node_locked(s, pGraphNode, graph, pDependencies, numDependencies, dptr));
}

cudaError_t CUDARTAPI cudaGraphMemFreeNodeGetParams(cudaGraphNode_t node, void* dptr_out) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!node || !dptr_out) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto nit = s.graph_nodes.find(node);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_MEM_FREE) return rt_ret(cudaErrorInvalidValue);
  void* p = reinterpret_cast<void*>(static_cast<uintptr_t>(nit->second.free_dptr));
  memcpy(dptr_out, &p, sizeof(p));
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphAddNode(cudaGraphNode_t* pGraphNode, cudaGraph_t graph,
                                       const cudaGraphNode_t* pDependencies, const cudaGraphEdgeData* dependencyData,
                                       size_t numDependencies, struct cudaGraphNodeParams* nodeParams) {
  (void)dependencyData;
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!pGraphNode || !nodeParams) return rt_ret(cudaErrorInvalidValue);
  switch (nodeParams->type) {
    case cudaGraphNodeTypeEmpty:
      return cudaGraphAddEmptyNode(pGraphNode, graph, pDependencies, numDependencies);
    case cudaGraphNodeTypeMemcpy:
      return cudaGraphAddMemcpyNode(pGraphNode, graph, pDependencies, numDependencies, &nodeParams->memcpy.copyParams);
    case cudaGraphNodeTypeMemset: {
      struct cudaMemsetParams mp;
      mp.dst = nodeParams->memset.dst;
      mp.pitch = nodeParams->memset.pitch;
      mp.value = nodeParams->memset.value;
      mp.elementSize = nodeParams->memset.elementSize;
      mp.width = nodeParams->memset.width;
      mp.height = nodeParams->memset.height;
      return cudaGraphAddMemsetNode(pGraphNode, graph, pDependencies, numDependencies, &mp);
    }
    case cudaGraphNodeTypeHost: {
      struct cudaHostNodeParams hp;
      hp.fn = nodeParams->host.fn;
      hp.userData = nodeParams->host.userData;
      return cudaGraphAddHostNode(pGraphNode, graph, pDependencies, numDependencies, &hp);
    }
    case cudaGraphNodeTypeGraph:
      return cudaGraphAddChildGraphNode(pGraphNode, graph, pDependencies, numDependencies, nodeParams->graph.graph);
    case cudaGraphNodeTypeEventRecord:
      return cudaGraphAddEventRecordNode(pGraphNode, graph, pDependencies, numDependencies, nodeParams->eventRecord.event);
    case cudaGraphNodeTypeWaitEvent:
      return cudaGraphAddEventWaitNode(pGraphNode, graph, pDependencies, numDependencies, nodeParams->eventWait.event);
    case cudaGraphNodeTypeMemAlloc: {
      struct cudaMemAllocNodeParams ap;
      ap.poolProps = nodeParams->alloc.poolProps;
      ap.accessDescs = nodeParams->alloc.accessDescs;
      ap.accessDescCount = nodeParams->alloc.accessDescCount;
      ap.bytesize = nodeParams->alloc.bytesize;
      ap.dptr = nullptr;
      const cudaError_t r = cudaGraphAddMemAllocNode(pGraphNode, graph, pDependencies, numDependencies, &ap);
      if (r == cudaSuccess) nodeParams->alloc.dptr = ap.dptr;
      return r;
    }
    case cudaGraphNodeTypeMemFree:
      return cudaGraphAddMemFreeNode(pGraphNode, graph, pDependencies, numDependencies, nodeParams->free.dptr);
    case cudaGraphNodeTypeExtSemaphoreSignal: {
      struct cudaExternalSemaphoreSignalNodeParams sp = {
          nodeParams->extSemSignal.extSemArray, nodeParams->extSemSignal.paramsArray, nodeParams->extSemSignal.numExtSems};
      return cudaGraphAddExternalSemaphoresSignalNode(pGraphNode, graph, pDependencies, numDependencies, &sp);
    }
    case cudaGraphNodeTypeExtSemaphoreWait: {
      struct cudaExternalSemaphoreWaitNodeParams wp = {
          nodeParams->extSemWait.extSemArray, nodeParams->extSemWait.paramsArray, nodeParams->extSemWait.numExtSems};
      return cudaGraphAddExternalSemaphoresWaitNode(pGraphNode, graph, pDependencies, numDependencies, &wp);
    }
    default:
      return rt_ret(cudaErrorNotSupported);
  }
}

cudaError_t CUDARTAPI cudaGraphNodeGetParams(cudaGraphNode_t node, struct cudaGraphNodeParams* nodeParams) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!node || !nodeParams) return rt_ret(cudaErrorInvalidValue);
  enum cudaGraphNodeType t = cudaGraphNodeTypeCount;
  const cudaError_t tr = cudaGraphNodeGetType(node, &t);
  if (tr != cudaSuccess) return tr;
  memset(nodeParams, 0, sizeof(*nodeParams));
  nodeParams->type = t;
  switch (t) {
    case cudaGraphNodeTypeEmpty: return cudaSuccess;
    case cudaGraphNodeTypeMemcpy: return cudaGraphMemcpyNodeGetParams(node, &nodeParams->memcpy.copyParams);
    case cudaGraphNodeTypeMemset: {
      struct cudaMemsetParams mp;
      const cudaError_t r = cudaGraphMemsetNodeGetParams(node, &mp);
      if (r == cudaSuccess) {
        nodeParams->memset.dst = mp.dst; nodeParams->memset.pitch = mp.pitch;
        nodeParams->memset.value = mp.value; nodeParams->memset.elementSize = mp.elementSize;
        nodeParams->memset.width = mp.width; nodeParams->memset.height = mp.height;
      }
      return r;
    }
    case cudaGraphNodeTypeHost: {
      struct cudaHostNodeParams hp;
      const cudaError_t r = cudaGraphHostNodeGetParams(node, &hp);
      if (r == cudaSuccess) { nodeParams->host.fn = hp.fn; nodeParams->host.userData = hp.userData; }
      return r;
    }
    case cudaGraphNodeTypeGraph: return cudaGraphChildGraphNodeGetGraph(node, &nodeParams->graph.graph);
    case cudaGraphNodeTypeEventRecord: return cudaGraphEventRecordNodeGetEvent(node, &nodeParams->eventRecord.event);
    case cudaGraphNodeTypeWaitEvent: return cudaGraphEventWaitNodeGetEvent(node, &nodeParams->eventWait.event);
    case cudaGraphNodeTypeMemAlloc: {
      struct cudaMemAllocNodeParams ap;
      const cudaError_t r = cudaGraphMemAllocNodeGetParams(node, &ap);
      if (r == cudaSuccess) {
        nodeParams->alloc.poolProps = ap.poolProps; nodeParams->alloc.bytesize = ap.bytesize; nodeParams->alloc.dptr = ap.dptr;
      }
      return r;
    }
    case cudaGraphNodeTypeMemFree: return cudaGraphMemFreeNodeGetParams(node, &nodeParams->free.dptr);
    case cudaGraphNodeTypeExtSemaphoreSignal: {
      struct cudaExternalSemaphoreSignalNodeParams sp;
      const cudaError_t r = cudaGraphExternalSemaphoresSignalNodeGetParams(node, &sp);
      if (r == cudaSuccess) {
        nodeParams->extSemSignal.extSemArray = sp.extSemArray;
        nodeParams->extSemSignal.paramsArray = sp.paramsArray;
        nodeParams->extSemSignal.numExtSems = sp.numExtSems;
      }
      return r;
    }
    case cudaGraphNodeTypeExtSemaphoreWait: {
      struct cudaExternalSemaphoreWaitNodeParams wp;
      const cudaError_t r = cudaGraphExternalSemaphoresWaitNodeGetParams(node, &wp);
      if (r == cudaSuccess) {
        nodeParams->extSemWait.extSemArray = wp.extSemArray;
        nodeParams->extSemWait.paramsArray = wp.paramsArray;
        nodeParams->extSemWait.numExtSems = wp.numExtSems;
      }
      return r;
    }
    default: return rt_ret(cudaErrorNotSupported);
  }
}

cudaError_t CUDARTAPI cudaGraphNodeSetParams(cudaGraphNode_t node, struct cudaGraphNodeParams* nodeParams) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!node || !nodeParams) return rt_ret(cudaErrorInvalidValue);
  switch (nodeParams->type) {
    case cudaGraphNodeTypeMemcpy: return cudaGraphMemcpyNodeSetParams(node, &nodeParams->memcpy.copyParams);
    case cudaGraphNodeTypeMemset: {
      struct cudaMemsetParams mp = {nodeParams->memset.dst, nodeParams->memset.pitch, nodeParams->memset.value,
                                    nodeParams->memset.elementSize, nodeParams->memset.width, nodeParams->memset.height};
      return cudaGraphMemsetNodeSetParams(node, &mp);
    }
    case cudaGraphNodeTypeHost: {
      struct cudaHostNodeParams hp = {nodeParams->host.fn, nodeParams->host.userData};
      return cudaGraphHostNodeSetParams(node, &hp);
    }
    case cudaGraphNodeTypeEventRecord: return cudaGraphEventRecordNodeSetEvent(node, nodeParams->eventRecord.event);
    case cudaGraphNodeTypeWaitEvent: return cudaGraphEventWaitNodeSetEvent(node, nodeParams->eventWait.event);
    case cudaGraphNodeTypeExtSemaphoreSignal: {
      struct cudaExternalSemaphoreSignalNodeParams sp = {
          nodeParams->extSemSignal.extSemArray, nodeParams->extSemSignal.paramsArray, nodeParams->extSemSignal.numExtSems};
      return cudaGraphExternalSemaphoresSignalNodeSetParams(node, &sp);
    }
    case cudaGraphNodeTypeExtSemaphoreWait: {
      struct cudaExternalSemaphoreWaitNodeParams wp = {
          nodeParams->extSemWait.extSemArray, nodeParams->extSemWait.paramsArray, nodeParams->extSemWait.numExtSems};
      return cudaGraphExternalSemaphoresWaitNodeSetParams(node, &wp);
    }
    default: return rt_ret(cudaErrorInvalidValue);
  }
}

cudaError_t CUDARTAPI cudaGraphInstantiateWithParams(cudaGraphExec_t* pGraphExec, cudaGraph_t graph,
                                                     cudaGraphInstantiateParams* instantiateParams) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!pGraphExec || !graph || !instantiateParams) return rt_ret(cudaErrorInvalidValue);
  const unsigned long long valid_flags =
      cudaGraphInstantiateFlagAutoFreeOnLaunch | cudaGraphInstantiateFlagUpload |
      cudaGraphInstantiateFlagDeviceLaunch | cudaGraphInstantiateFlagUseNodePriority;
  if ((instantiateParams->flags & ~valid_flags) != 0) {
    instantiateParams->result_out = cudaGraphInstantiateError;
    return rt_ret(cudaErrorInvalidValue);
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const cudaError_t refused = check_capture_global_sync_locked(s);
  if (refused != cudaSuccess) {
    instantiateParams->result_out = cudaGraphInstantiateError;
    return rt_ret(refused);
  }
  (void)s.ensure_rt_ctx_locked();
  if (s.graphs.find(graph) == s.graphs.end()) {
    instantiateParams->result_out = cudaGraphInstantiateError;
    return rt_ret(cudaErrorInvalidValue);
  }
  if (!graph_sets_have_memory_locked(s, graph)) {
    instantiateParams->result_out = cudaGraphInstantiateError;
    return rt_ret(cudaErrorInvalidValue);
  }
  if ((instantiateParams->flags & cudaGraphInstantiateFlagUpload) != 0 &&
      !s.valid_stream_locked(instantiateParams->uploadStream)) {
    instantiateParams->result_out = cudaGraphInstantiateError;
    return rt_ret(cudaErrorInvalidResourceHandle);
  }
  if (graph_contains_mem_node_locked(s, graph)) {
    // Two executable graphs would make the same memory.
    for (const auto& kv : s.graph_execs) {
      if (kv.second.source_graph == graph) {
        instantiateParams->result_out = cudaGraphInstantiateError;
        return rt_ret(cudaErrorNotSupported);
      }
    }
  }
  std::vector<CUgraphNode> check_topo;
  if (!graph_topo_sort_locked(s, graph, check_topo)) {
    instantiateParams->result_out = cudaGraphInstantiateInvalidStructure;
    instantiateParams->errNode_out = nullptr;
    return rt_ret(cudaErrorInvalidValue);
  }
  CUgraph snap = nullptr;
  std::map<CUgraphNode, CUgraphNode> orig_map;
  const cudaError_t cr = graph_clone_locked(s, graph, &snap, &orig_map, true);
  if (cr != cudaSuccess) {
    instantiateParams->result_out = cudaGraphInstantiateError;
    return rt_ret(cr);
  }
  std::vector<CUgraphNode> snap_topo;
  (void)graph_topo_sort_locked(s, snap, snap_topo);
  const CUgraphExec h = reinterpret_cast<CUgraphExec>(static_cast<uintptr_t>(s.next_exec_handle));
  s.next_exec_handle += 8u;
  GraphExecRecord rec;
  rec.exec_id = s.next_exec_id++;
  rec.flags = instantiateParams->flags;
  rec.snapshot_graph = snap;
  rec.source_graph = graph;
  rec.orig_to_exec = orig_map;
  rec.topo_order = snap_topo;
  s.graph_execs.emplace(h, rec);
  instantiateParams->errNode_out = nullptr;
  instantiateParams->result_out = cudaGraphInstantiateSuccess;
  *pGraphExec = h;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphInstantiateWithFlags(cudaGraphExec_t* pGraphExec, cudaGraph_t graph,
                                                    unsigned long long flags) {
  cudaGraphInstantiateParams ip;
  memset(&ip, 0, sizeof(ip));
  ip.flags = flags;
  return cudaGraphInstantiateWithParams(pGraphExec, graph, &ip);
}

cudaError_t CUDARTAPI cudaGraphInstantiate(cudaGraphExec_t* pGraphExec, cudaGraph_t graph, unsigned long long flags) {
  return cudaGraphInstantiateWithFlags(pGraphExec, graph, flags);
}

cudaError_t CUDARTAPI cudaGraphExecMemcpyNodeSetParams(cudaGraphExec_t hGraphExec, cudaGraphNode_t node,
                                                       const struct cudaMemcpy3DParms* pNodeParams) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!hGraphExec || !node || !pNodeParams) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto it = s.graph_execs.find(hGraphExec);
  if (it == s.graph_execs.end()) return rt_ret(cudaErrorInvalidValue);
  const CUgraphNode en = graph_exec_resolve_node_locked(it->second, node);
  if (!en) return rt_ret(cudaErrorInvalidValue);
  auto nit = s.graph_nodes.find(en);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_MEMCPY) return rt_ret(cudaErrorInvalidValue);
  const cudaError_t bad = graph_copy_check_rt_locked(s, *pNodeParams);
  if (bad != cudaSuccess) return rt_ret(bad);
  if (!graph_copy_change_ok(graph_copy_params(nit->second), graph_copy_from_rt(*pNodeParams))) return rt_ret(cudaErrorInvalidValue);
  nit->second.memcpy_is_rt = true;
  nit->second.memcpy_is_1d = false;
  nit->second.memcpy_rt = *pNodeParams;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphExecMemcpyNodeSetParams1D(cudaGraphExec_t hGraphExec, cudaGraphNode_t node, void* dst,
                                                         const void* src, size_t count, enum cudaMemcpyKind kind) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!hGraphExec || !node) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto it = s.graph_execs.find(hGraphExec);
  if (it == s.graph_execs.end()) return rt_ret(cudaErrorInvalidValue);
  const CUgraphNode en = graph_exec_resolve_node_locked(it->second, node);
  if (!en) return rt_ret(cudaErrorInvalidValue);
  auto nit = s.graph_nodes.find(en);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_MEMCPY) return rt_ret(cudaErrorInvalidValue);
  const struct cudaMemcpy3DParms p = graph_copy_1d(dst, src, count, kind);
  const cudaError_t bad = graph_copy_check_rt_locked(s, p);
  if (bad != cudaSuccess) return rt_ret(bad);
  if (!graph_copy_change_ok(graph_copy_params(nit->second), graph_copy_from_rt(p))) return rt_ret(cudaErrorInvalidValue);
  nit->second.memcpy_is_rt = true;
  nit->second.memcpy_is_1d = true;
  nit->second.memcpy_dst1d = dst;
  nit->second.memcpy_src1d = src;
  nit->second.memcpy_count1d = count;
  nit->second.memcpy_kind1d = kind;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphExecMemcpyNodeSetParamsToSymbol(cudaGraphExec_t hGraphExec, cudaGraphNode_t node,
                                                               const void* symbol, const void* src, size_t count,
                                                               size_t offset, enum cudaMemcpyKind kind) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!symbol) return rt_ret(cudaErrorInvalidSymbol);
  void* dst = const_cast<uint8_t*>(static_cast<const uint8_t*>(symbol)) + offset;
  return cudaGraphExecMemcpyNodeSetParams1D(hGraphExec, node, dst, src, count, kind);
}

cudaError_t CUDARTAPI cudaGraphExecMemcpyNodeSetParamsFromSymbol(cudaGraphExec_t hGraphExec, cudaGraphNode_t node,
                                                                 void* dst, const void* symbol, size_t count,
                                                                 size_t offset, enum cudaMemcpyKind kind) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!symbol) return rt_ret(cudaErrorInvalidSymbol);
  const void* src = static_cast<const uint8_t*>(symbol) + offset;
  return cudaGraphExecMemcpyNodeSetParams1D(hGraphExec, node, dst, src, count, kind);
}

cudaError_t CUDARTAPI cudaGraphExecMemsetNodeSetParams(cudaGraphExec_t hGraphExec, cudaGraphNode_t node,
                                                       const struct cudaMemsetParams* pNodeParams) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!hGraphExec || !node || !pNodeParams) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto it = s.graph_execs.find(hGraphExec);
  if (it == s.graph_execs.end()) return rt_ret(cudaErrorInvalidValue);
  const CUgraphNode en = graph_exec_resolve_node_locked(it->second, node);
  if (!en) return rt_ret(cudaErrorInvalidValue);
  auto nit = s.graph_nodes.find(en);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_MEMSET) return rt_ret(cudaErrorInvalidValue);
  const CUDA_MEMSET_NODE_PARAMS p = graph_memset_from_rt(*pNodeParams);
  if (!graph_memset_fits_locked(s, p) || !graph_memset_change_ok(nit->second.memset_params, p)) return rt_ret(cudaErrorInvalidValue);
  nit->second.memset_params = p;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphExecHostNodeSetParams(cudaGraphExec_t hGraphExec, cudaGraphNode_t node,
                                                     const struct cudaHostNodeParams* pNodeParams) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!hGraphExec || !node || !pNodeParams || !pNodeParams->fn) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto it = s.graph_execs.find(hGraphExec);
  if (it == s.graph_execs.end()) return rt_ret(cudaErrorInvalidValue);
  const CUgraphNode en = graph_exec_resolve_node_locked(it->second, node);
  if (!en) return rt_ret(cudaErrorInvalidValue);
  auto nit = s.graph_nodes.find(en);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_HOST) return rt_ret(cudaErrorInvalidValue);
  nit->second.host_params.fn = pNodeParams->fn;
  nit->second.host_params.userData = pNodeParams->userData;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphExecChildGraphNodeSetParams(cudaGraphExec_t hGraphExec, cudaGraphNode_t node,
                                                           cudaGraph_t childGraph) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!hGraphExec || !node || !childGraph) return rt_ret(cudaErrorInvalidValue);
  PendingDestroys pending;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto it = s.graph_execs.find(hGraphExec);
  if (it == s.graph_execs.end()) return rt_ret(cudaErrorInvalidValue);
  const CUgraphNode en = graph_exec_resolve_node_locked(it->second, node);
  if (!en) return rt_ret(cudaErrorInvalidValue);
  auto nit = s.graph_nodes.find(en);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_GRAPH || !nit->second.child_graph) {
    return rt_ret(cudaErrorInvalidValue);
  }
  GraphExecRecord tmp_ge;
  tmp_ge.snapshot_graph = nit->second.child_graph;
  CUgraphExecUpdateResult ur = CU_GRAPH_EXEC_UPDATE_SUCCESS;
  const cudaError_t r = graph_exec_update_impl_locked(s, tmp_ge, childGraph, &ur, nullptr, nullptr);
  if (r == cudaSuccess) graph_swap_user_objects_locked(s, tmp_ge.snapshot_graph, childGraph, pending.calls);
  return rt_ret(r);
}

cudaError_t CUDARTAPI cudaGraphExecEventRecordNodeSetEvent(cudaGraphExec_t hGraphExec, cudaGraphNode_t hNode,
                                                           cudaEvent_t event) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!hGraphExec || !hNode || !event) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (s.events.find(event) == s.events.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  auto it = s.graph_execs.find(hGraphExec);
  if (it == s.graph_execs.end()) return rt_ret(cudaErrorInvalidValue);
  const CUgraphNode en = graph_exec_resolve_node_locked(it->second, hNode);
  if (!en) return rt_ret(cudaErrorInvalidValue);
  auto nit = s.graph_nodes.find(en);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_EVENT_RECORD) return rt_ret(cudaErrorInvalidValue);
  nit->second.event = event;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphExecEventWaitNodeSetEvent(cudaGraphExec_t hGraphExec, cudaGraphNode_t hNode,
                                                         cudaEvent_t event) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!hGraphExec || !hNode || !event) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (s.events.find(event) == s.events.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  auto it = s.graph_execs.find(hGraphExec);
  if (it == s.graph_execs.end()) return rt_ret(cudaErrorInvalidValue);
  const CUgraphNode en = graph_exec_resolve_node_locked(it->second, hNode);
  if (!en) return rt_ret(cudaErrorInvalidValue);
  auto nit = s.graph_nodes.find(en);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_WAIT_EVENT) return rt_ret(cudaErrorInvalidValue);
  nit->second.event = event;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphExecNodeSetParams(cudaGraphExec_t graphExec, cudaGraphNode_t node,
                                                 struct cudaGraphNodeParams* nodeParams) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!graphExec || !node || !nodeParams) return rt_ret(cudaErrorInvalidValue);
  switch (nodeParams->type) {
    case cudaGraphNodeTypeMemcpy: return cudaGraphExecMemcpyNodeSetParams(graphExec, node, &nodeParams->memcpy.copyParams);
    case cudaGraphNodeTypeMemset: {
      struct cudaMemsetParams mp = {nodeParams->memset.dst, nodeParams->memset.pitch, nodeParams->memset.value,
                                    nodeParams->memset.elementSize, nodeParams->memset.width, nodeParams->memset.height};
      return cudaGraphExecMemsetNodeSetParams(graphExec, node, &mp);
    }
    case cudaGraphNodeTypeHost: {
      struct cudaHostNodeParams hp = {nodeParams->host.fn, nodeParams->host.userData};
      return cudaGraphExecHostNodeSetParams(graphExec, node, &hp);
    }
    case cudaGraphNodeTypeGraph: return cudaGraphExecChildGraphNodeSetParams(graphExec, node, nodeParams->graph.graph);
    case cudaGraphNodeTypeEventRecord: return cudaGraphExecEventRecordNodeSetEvent(graphExec, node, nodeParams->eventRecord.event);
    case cudaGraphNodeTypeWaitEvent: return cudaGraphExecEventWaitNodeSetEvent(graphExec, node, nodeParams->eventWait.event);
    case cudaGraphNodeTypeExtSemaphoreSignal: {
      struct cudaExternalSemaphoreSignalNodeParams sp = {
          nodeParams->extSemSignal.extSemArray, nodeParams->extSemSignal.paramsArray, nodeParams->extSemSignal.numExtSems};
      return cudaGraphExecExternalSemaphoresSignalNodeSetParams(graphExec, node, &sp);
    }
    case cudaGraphNodeTypeExtSemaphoreWait: {
      struct cudaExternalSemaphoreWaitNodeParams wp = {
          nodeParams->extSemWait.extSemArray, nodeParams->extSemWait.paramsArray, nodeParams->extSemWait.numExtSems};
      return cudaGraphExecExternalSemaphoresWaitNodeSetParams(graphExec, node, &wp);
    }
    default: return rt_ret(cudaErrorInvalidValue);
  }
}

cudaError_t CUDARTAPI cudaGraphNodeSetEnabled(cudaGraphExec_t hGraphExec, cudaGraphNode_t hNode, unsigned int isEnabled) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!hGraphExec || !hNode) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto it = s.graph_execs.find(hGraphExec);
  if (it == s.graph_execs.end()) return rt_ret(cudaErrorInvalidValue);
  const CUgraphNode en = graph_exec_resolve_node_locked(it->second, hNode);
  if (!en) return rt_ret(cudaErrorInvalidValue);
  auto nit = s.graph_nodes.find(en);
  if (nit == s.graph_nodes.end() || !graph_node_supports_enable(nit->second.type)) {
    return rt_ret(cudaErrorInvalidValue);  /* GB10 measured: 1 for non-kernel/memcpy/memset */
  }
  nit->second.enabled = (isEnabled != 0);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphNodeGetEnabled(cudaGraphExec_t hGraphExec, cudaGraphNode_t hNode, unsigned int* isEnabled) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!hGraphExec || !hNode || !isEnabled) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto it = s.graph_execs.find(hGraphExec);
  if (it == s.graph_execs.end()) return rt_ret(cudaErrorInvalidValue);
  const CUgraphNode en = graph_exec_resolve_node_locked(it->second, hNode);
  if (!en) return rt_ret(cudaErrorInvalidValue);
  auto nit = s.graph_nodes.find(en);
  if (nit == s.graph_nodes.end() || !graph_node_supports_enable(nit->second.type)) {
    return rt_ret(cudaErrorInvalidValue);
  }
  *isEnabled = nit->second.enabled ? 1u : 0u;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphExecUpdate(cudaGraphExec_t hGraphExec, cudaGraph_t hGraph,
                                          cudaGraphExecUpdateResultInfo* resultInfo) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!hGraphExec || !hGraph || !resultInfo) return rt_ret(cudaErrorInvalidValue);
  PendingDestroys pending;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto it = s.graph_execs.find(hGraphExec);
  if (it == s.graph_execs.end()) {
    resultInfo->result = cudaGraphExecUpdateError;
    resultInfo->errorNode = nullptr;
    resultInfo->errorFromNode = nullptr;
    return rt_ret(cudaErrorInvalidValue);
  }
  CUgraphExecUpdateResult ur = CU_GRAPH_EXEC_UPDATE_SUCCESS;
  CUgraphNode en = nullptr, efn = nullptr;
  const auto own_nodes = it->second.orig_to_exec;
  const cudaError_t r = graph_exec_update_impl_locked(s, it->second, hGraph, &ur, &en, &efn);
  it->second.orig_to_exec = own_nodes;  // the nodes of hGraph do not lead to this one
  resultInfo->result = static_cast<enum cudaGraphExecUpdateResult>(static_cast<int>(ur));
  resultInfo->errorNode = en;
  resultInfo->errorFromNode = efn;
  if (r == cudaSuccess) graph_swap_user_objects_locked(s, it->second.snapshot_graph, hGraph, pending.calls);
  return rt_ret(r);
}

cudaError_t CUDARTAPI cudaGraphUpload(cudaGraphExec_t graphExec, cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!graphExec) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  if (s.graph_execs.find(graphExec) == s.graph_execs.end()) return rt_ret(cudaErrorInvalidValue);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphLaunch(cudaGraphExec_t graphExec, cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!graphExec) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::unique_lock<std::mutex> lk(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  auto it = s.graph_execs.find(graphExec);
  if (it == s.graph_execs.end()) return rt_ret(cudaErrorInvalidValue);
  const CUgraph snap = it->second.snapshot_graph;
  const cudaError_t memory = graph_prepare_memory_locked(s, it->second);
  if (memory != cudaSuccess) return rt_ret(memory);
  return rt_ret(graph_execute_graph_locked(s, lk, snap));
}

static bool graph_exec_destroy_locked(RuntimeState& s, CUgraphExec exec,
                                      std::vector<std::pair<CUhostFn, void*>>& pending_destroy) {
  auto it = s.graph_execs.find(exec);
  if (it == s.graph_execs.end()) return false;
  const CUgraph snap = it->second.snapshot_graph;
  s.graph_execs.erase(it);
  if (snap) graph_destroy_locked(s, snap, pending_destroy);
  return true;
}

cudaError_t CUDARTAPI cudaGraphExecDestroy(cudaGraphExec_t graphExec) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!graphExec) return rt_ret(cudaErrorInvalidValue);
  std::vector<std::pair<CUhostFn, void*>> pending_destroy;
  {
    RuntimeState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    (void)s.ensure_rt_ctx_locked();
    if (!graph_exec_destroy_locked(s, graphExec, pending_destroy)) return rt_ret(cudaErrorInvalidValue);
  }
  run_pending_destroys(pending_destroy);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphDebugDotPrint(cudaGraph_t graph, const char* path, unsigned int flags) {
  (void)flags;
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  return rt_ret(graph_dot_print_locked(s, graph, path));
}

cudaError_t CUDARTAPI cudaUserObjectCreate(cudaUserObject_t* object_out, void* ptr, cudaHostFn_t destroy,
                                           unsigned int initialRefcount, unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  /* GB10 (sm_121a): flags must be cudaUserObjectNoDestructorSync (1); 0 returns cudaErrorInvalidValue. */
  if (!object_out || !destroy || initialRefcount == 0 || flags != cudaUserObjectNoDestructorSync) {
    return rt_ret(cudaErrorInvalidValue);
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  const CUuserObject h = reinterpret_cast<CUuserObject>(static_cast<uintptr_t>(s.next_uo_handle));
  s.next_uo_handle += 8u;
  s.user_objects.emplace(h, UserObjectRecord{ptr, destroy, static_cast<int64_t>(initialRefcount), flags});
  *object_out = h;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaUserObjectRetain(cudaUserObject_t object, unsigned int count) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!object || count == 0 || count > INT32_MAX) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto it = s.user_objects.find(object);
  if (it == s.user_objects.end()) return rt_ret(cudaErrorInvalidValue);
  it->second.refcount += count;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaUserObjectRelease(cudaUserObject_t object, unsigned int count) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!object || count == 0 || count > INT32_MAX) return rt_ret(cudaErrorInvalidValue);
  std::vector<std::pair<CUhostFn, void*>> pending_destroy;
  {
    RuntimeState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    (void)s.ensure_rt_ctx_locked();
    if (s.user_objects.find(object) == s.user_objects.end()) return rt_ret(cudaErrorInvalidValue);
    uo_collect_release_locked(s, object, count, pending_destroy);
  }
  run_pending_destroys(pending_destroy);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphRetainUserObject(cudaGraph_t graph, cudaUserObject_t object, unsigned int count,
                                                unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!graph || !object || count == 0 || count > INT32_MAX || (flags != 0 && flags != cudaGraphUserObjectMove)) {
    return rt_ret(cudaErrorInvalidValue);
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto git = s.graphs.find(graph);
  auto uit = s.user_objects.find(object);
  if (git == s.graphs.end() || uit == s.user_objects.end()) return rt_ret(cudaErrorInvalidValue);
  if ((flags & cudaGraphUserObjectMove) == 0) {
    uit->second.refcount += count;
  }
  git->second.retained_uos[object] += count;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphReleaseUserObject(cudaGraph_t graph, cudaUserObject_t object, unsigned int count) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!graph || !object || count == 0) return rt_ret(cudaErrorInvalidValue);
  std::vector<std::pair<CUhostFn, void*>> pending_destroy;
  {
    RuntimeState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    (void)s.ensure_rt_ctx_locked();
    auto git = s.graphs.find(graph);
    if (git == s.graphs.end()) return rt_ret(cudaErrorInvalidValue);
    if (s.user_objects.find(object) == s.user_objects.end()) return rt_ret(cudaErrorInvalidValue);
    // Also when the graph holds less. Below zero, the end of the graph gives them back.
    int64_t& held = git->second.retained_uos[object];
    held -= count;
    if (held == 0) git->second.retained_uos.erase(object);
    uo_collect_release_locked(s, object, count, pending_destroy);
  }
  run_pending_destroys(pending_destroy);
  return cudaSuccess;
}

/* ---- Driver Context Attach/Affinity, Device Caps & Batch Memory --------------------------- */

CUresult CUDAAPI cuCtxAttach(CUcontext* pctx, unsigned int flags) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (flags != 0) return CUDA_ERROR_INVALID_VALUE;
  ctx->attach_refcount++;
  if (pctx) *pctx = g_tls.ctx_stack.back();
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxDetach(CUcontext ctx) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* cur = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &cur, &err)) return err;
  if (!ctx || s.contexts.find(ctx) == s.contexts.end()) return CUDA_ERROR_INVALID_CONTEXT;
  auto it = s.contexts.find(ctx);
  if (it->second.attach_refcount > 0) it->second.attach_refcount--;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxGetExecAffinity(CUexecAffinityParam* pExecAffinity, CUexecAffinityType type) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!pExecAffinity || type != CU_EXEC_AFFINITY_TYPE_SM_COUNT) return CUDA_ERROR_INVALID_VALUE;
  pExecAffinity->type = CU_EXEC_AFFINITY_TYPE_SM_COUNT;
  pExecAffinity->param.smCount.val = 48u;  /* GB10 measured: 48 SMs */
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGetExecAffinitySupport(int* pi, CUexecAffinityType type, CUdevice dev) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!pi || type != CU_EXEC_AFFINITY_TYPE_SM_COUNT) return CUDA_ERROR_INVALID_VALUE;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  *pi = 0;  /* GB10 measured: 0 */
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGetLuid(char* luid, unsigned int* deviceNodeMask, CUdevice dev) {
  (void)luid;
  (void)deviceNodeMask;
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  return CUDA_ERROR_NOT_SUPPORTED;  /* GB10 Linux measured: 801 */
}

CUresult CUDAAPI cuDeviceGetTexture1DLinearMaxWidth(size_t* maxWidthInElements, CUarray_format format,
                                                    unsigned numChannels, CUdevice dev) {
  (void)format;
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!maxWidthInElements || (numChannels != 1u && numChannels != 2u && numChannels != 4u)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  *maxWidthInElements = 1073741824u;  /* GB10 measured: 2^30 */
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGetHostAtomicCapabilities(unsigned int* capabilities, const CUatomicOperation* operations,
                                                   unsigned int count, CUdevice dev) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (count == 0 || !capabilities || !operations) return CUDA_ERROR_INVALID_VALUE;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  const bool invalid_operation = std::any_of(operations, operations + count, [](CUatomicOperation op) {
    return op < CU_ATOMIC_OPERATION_INTEGER_ADD || op >= CU_ATOMIC_OPERATION_MAX;
  });
  // GB10 clears the whole requested result even when an operation is rejected.
  std::fill_n(capabilities, count, 0u);
  return invalid_operation ? CUDA_ERROR_INVALID_VALUE : CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGetP2PAtomicCapabilities(unsigned int* capabilities, const CUatomicOperation* operations,
                                                  unsigned int count, CUdevice srcDevice, CUdevice dstDevice) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (count == 0 || !capabilities || !operations) return CUDA_ERROR_INVALID_VALUE;
  if (srcDevice < 0 || srcDevice >= kDeviceCount || dstDevice < 0 || dstDevice >= kDeviceCount ||
      srcDevice == dstDevice) {
    return CUDA_ERROR_INVALID_DEVICE;
  }
  for (unsigned int i = 0; i < count; ++i) capabilities[i] = 0u;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuFlushGPUDirectRDMAWrites(CUflushGPUDirectRDMAWritesTarget target,
                                            CUflushGPUDirectRDMAWritesScope scope) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (target != CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TARGET_CURRENT_CTX) return CUDA_ERROR_INVALID_VALUE;
  if (scope != CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_OWNER && scope != CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_ALL_DEVICES) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGetGraphMemAttribute(CUdevice device, CUgraphMem_attribute attr, void* value) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  return rt_to_cu(graph_mem_get_attr_locked(s, device, static_cast<int>(attr), value));
}

CUresult CUDAAPI cuDeviceSetGraphMemAttribute(CUdevice device, CUgraphMem_attribute attr, void* value) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  return rt_to_cu(graph_mem_set_attr_locked(s, device, static_cast<int>(attr), value));
}

CUresult CUDAAPI cuDeviceGraphMemTrim(CUdevice device) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  return rt_to_cu(graph_mem_trim_locked(s, device));
}

CUresult CUDAAPI cuMemcpyBatchAsync_v2(CUdeviceptr* dsts, CUdeviceptr* srcs, size_t* sizes, size_t count,
                                       CUmemcpyAttributes* attrs, size_t* attrsIdxs, size_t numAttrs, CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (hStream == nullptr || hStream == CU_STREAM_LEGACY) return CUDA_ERROR_INVALID_VALUE;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  if (!dsts || !srcs || !sizes || !batch_copy_attributes_ok(attrs, attrsIdxs, numAttrs, count)) return CUDA_ERROR_INVALID_VALUE;
  cudaError_t cerr = cudaSuccess;
  if (active_capture_stream_locked(s, hStream, &cerr)) return CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED;  // the capture goes on
  if (cerr != cudaSuccess) return rt_to_cu(cerr);
  for (size_t i = 0; i < count; ++i) {
    if (sizes[i] == 0) return CUDA_ERROR_INVALID_VALUE;
    const cudaError_t r = do_memcpy_1d_locked(
        s, reinterpret_cast<void*>(static_cast<uintptr_t>(dsts[i])),
        reinterpret_cast<const void*>(static_cast<uintptr_t>(srcs[i])), sizes[i]);
    if (r != cudaSuccess) return rt_to_cu(r);
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemcpyWithAttributesAsync(CUdeviceptr dst, CUdeviceptr src, size_t size, CUmemcpyAttributes* attr,
                                             CUstream hStream) {
  if (!attr) return CUDA_ERROR_INVALID_VALUE;
  size_t idx = 0;
  return cuMemcpyBatchAsync_v2(&dst, &src, &size, 1u, attr, &idx, 1u, hStream);
}

CUresult CUDAAPI cuMemcpy3DBatchAsync_v2(size_t numOps, CUDA_MEMCPY3D_BATCH_OP* opList, unsigned long long flags,
                                         CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (hStream == nullptr || hStream == CU_STREAM_LEGACY) return CUDA_ERROR_INVALID_VALUE;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  if (flags != 0 || (numOps > 0 && !opList)) return CUDA_ERROR_INVALID_VALUE;
  return rt_to_cu(batch_copy_3d_locked(s, hStream, opList, numOps));
}

CUresult CUDAAPI cuMemcpy3DWithAttributesAsync(CUDA_MEMCPY3D_BATCH_OP* op, unsigned long long flags, CUstream hStream) {
  if (!op) return CUDA_ERROR_INVALID_VALUE;
  return cuMemcpy3DBatchAsync_v2(1u, op, flags, hStream);
}

CUresult CUDAAPI cuMemPrefetchBatchAsync(CUdeviceptr* dptrs, size_t* sizes, size_t count, CUmemLocation* prefetchLocs,
                                         size_t* prefetchLocIdxs, size_t numPrefetchLocs, unsigned long long flags,
                                         CUstream hStream) {
  cudaError_t refused = cudaSuccess;
  if (flags == 0 && capture_refuses(hStream, &refused)) return rt_to_cu(refused);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (hStream == nullptr || hStream == CU_STREAM_LEGACY) return CUDA_ERROR_INVALID_VALUE;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  if (flags != 0 || (count > 0 && (!dptrs || !sizes))) return CUDA_ERROR_INVALID_VALUE;
  if (numPrefetchLocs == 0 && count > 0) return CUDA_ERROR_INVALID_VALUE;
  if (numPrefetchLocs > 0 && (!prefetchLocs || !prefetchLocIdxs)) return CUDA_ERROR_INVALID_VALUE;
  size_t li = 0;
  for (size_t i = 0; i < count; ++i) {
    while (li + 1 < numPrefetchLocs && prefetchLocIdxs[li + 1] <= i) ++li;
    const CUmemLocation& loc = prefetchLocs[li];
    const cudaError_t err = prefetch_locked(s, static_cast<uintptr_t>(dptrs[i]), sizes[i], loc.type, loc.id);
    if (err != cudaSuccess) return rt_to_cu(err);
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemDiscardBatchAsync(CUdeviceptr* dptrs, size_t* sizes, size_t count, unsigned long long flags,
                                        CUstream hStream) {
  cudaError_t refused = cudaSuccess;
  if (flags == 0 && capture_refuses(hStream, &refused)) return rt_to_cu(refused);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (hStream == nullptr || hStream == CU_STREAM_LEGACY) return CUDA_ERROR_INVALID_VALUE;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  if (flags != 0 || (count > 0 && (!dptrs || !sizes))) return CUDA_ERROR_INVALID_VALUE;
  for (size_t i = 0; i < count; ++i) {
    if (dptrs[i] == 0 || sizes[i] == 0) return CUDA_ERROR_INVALID_VALUE;
    if (const AllocRecord* rec = s.find_alloc_locked(static_cast<uintptr_t>(dptrs[i]))) {
      if (rec->kind != AllocKind::Managed) return CUDA_ERROR_INVALID_VALUE;
    }
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemDiscardAndPrefetchBatchAsync(CUdeviceptr* dptrs, size_t* sizes, size_t count,
                                                   CUmemLocation* prefetchLocs, size_t* prefetchLocIdxs,
                                                   size_t numPrefetchLocs, unsigned long long flags, CUstream hStream) {
  const CUresult r = cuMemDiscardBatchAsync(dptrs, sizes, count, flags, hStream);
  if (r != CUDA_SUCCESS) return r;
  return cuMemPrefetchBatchAsync(dptrs, sizes, count, prefetchLocs, prefetchLocIdxs, numPrefetchLocs, flags, hStream);
}

CUresult CUDAAPI cuMemGetLocationInfo(CUdeviceptr ptr, size_t size, size_t summaryGranularity, size_t samplingGranularity,
                                      CUmemLocation* location_out) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (ptr == 0 || size == 0 || summaryGranularity == 0 || samplingGranularity == 0 || !location_out) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const uintptr_t addr = static_cast<uintptr_t>(ptr);
  if (const AllocRecord* rec = s.find_alloc_locked(addr)) {
    if (rec->kind == AllocKind::HostPinned ||
        (rec->kind == AllocKind::Managed && prefetched_to_host(*rec, addr))) {
      location_out->type = CU_MEM_LOCATION_TYPE_HOST;
      location_out->id = 0;
    } else {
      location_out->type = CU_MEM_LOCATION_TYPE_DEVICE;
      location_out->id = rec->device;
    }
    return CUDA_SUCCESS;
  }
  if (s.find_vmm_mapping_locked(addr) != nullptr) {
    location_out->type = CU_MEM_LOCATION_TYPE_DEVICE;
    location_out->id = 0;
    return CUDA_SUCCESS;
  }
  location_out->type = CU_MEM_LOCATION_TYPE_HOST;
  location_out->id = 0;
  return CUDA_SUCCESS;
}

/* ---- Driver Stream Capture & Graphs & User Objects ---------------------------------------- */

CUresult CUDAAPI cuThreadExchangeStreamCaptureMode(CUstreamCaptureMode* mode) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  {
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  }
  if (!mode) return CUDA_ERROR_INVALID_VALUE;
  enum cudaStreamCaptureMode m = static_cast<enum cudaStreamCaptureMode>(static_cast<int>(*mode));
  const cudaError_t r = cudaThreadExchangeStreamCaptureMode(&m);
  if (r == cudaSuccess) *mode = static_cast<CUstreamCaptureMode>(static_cast<int>(m));
  return rt_to_cu(r);
}

CUresult CUDAAPI cuStreamBeginCapture_v2(CUstream hStream, CUstreamCaptureMode mode) {
  {
    RuntimeState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    ContextRecord* ctx = nullptr;
    CUresult err = CUDA_SUCCESS;
    if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  }
  return rt_to_cu(cudaStreamBeginCapture(hStream, static_cast<enum cudaStreamCaptureMode>(static_cast<int>(mode))));
}

CUresult CUDAAPI cuStreamBeginCaptureToGraph(CUstream hStream, CUgraph hGraph, const CUgraphNode* dependencies,
                                             const CUgraphEdgeData* dependencyData, size_t numDependencies,
                                             CUstreamCaptureMode mode) {
  {
    RuntimeState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    ContextRecord* ctx = nullptr;
    CUresult err = CUDA_SUCCESS;
    if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  }
  return rt_to_cu(cudaStreamBeginCaptureToGraph(
      hStream, hGraph, dependencies, reinterpret_cast<const cudaGraphEdgeData*>(dependencyData), numDependencies,
      static_cast<enum cudaStreamCaptureMode>(static_cast<int>(mode))));
}

CUresult CUDAAPI cuStreamEndCapture(CUstream hStream, CUgraph* phGraph) {
  {
    RuntimeState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    ContextRecord* ctx = nullptr;
    CUresult err = CUDA_SUCCESS;
    if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  }
  return rt_to_cu(cudaStreamEndCapture(hStream, phGraph));
}

CUresult CUDAAPI cuStreamGetCaptureInfo_v3(CUstream hStream, CUstreamCaptureStatus* captureStatus_out, cuuint64_t* id_out,
                                           CUgraph* graph_out, const CUgraphNode** dependencies_out,
                                           const CUgraphEdgeData** edgeData_out, size_t* numDependencies_out) {
  {
    RuntimeState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    ContextRecord* ctx = nullptr;
    CUresult err = CUDA_SUCCESS;
    if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  }
  if (!captureStatus_out) return CUDA_ERROR_INVALID_VALUE;
  enum cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  unsigned long long id_val = id_out ? static_cast<unsigned long long>(*id_out) : 0ull;
  const cudaGraphEdgeData* ed = nullptr;
  const cudaError_t r = cudaStreamGetCaptureInfo(
      hStream, &st, id_out ? &id_val : nullptr, graph_out, dependencies_out, edgeData_out ? &ed : nullptr,
      numDependencies_out);
  if (r == cudaSuccess) {
    *captureStatus_out = static_cast<CUstreamCaptureStatus>(static_cast<int>(st));
    if (id_out && st != cudaStreamCaptureStatusNone) *id_out = static_cast<cuuint64_t>(id_val);
    if (edgeData_out && st == cudaStreamCaptureStatusActive) *edgeData_out = reinterpret_cast<const CUgraphEdgeData*>(ed);
  }
  return rt_to_cu(r);
}

CUresult CUDAAPI cuStreamUpdateCaptureDependencies_v2(CUstream hStream, CUgraphNode* dependencies,
                                                      const CUgraphEdgeData* dependencyData, size_t numDependencies,
                                                      unsigned int flags) {
  {
    RuntimeState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    ContextRecord* ctx = nullptr;
    CUresult err = CUDA_SUCCESS;
    if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  }
  return rt_to_cu(cudaStreamUpdateCaptureDependencies(
      hStream, dependencies, reinterpret_cast<const cudaGraphEdgeData*>(dependencyData), numDependencies, flags));
}

static CUresult cu_check_init_only() {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  return s.driver_initialized ? CUDA_SUCCESS : CUDA_ERROR_NOT_INITIALIZED;
}

CUresult CUDAAPI cuGraphCreate(CUgraph* phGraph, unsigned int flags) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!phGraph || flags != 0) return CUDA_ERROR_INVALID_VALUE;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  *phGraph = graph_alloc_handle_locked(s);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphDestroy(CUgraph hGraph) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!hGraph) return CUDA_ERROR_INVALID_VALUE;
  std::vector<std::pair<CUhostFn, void*>> pending_destroy;
  {
    RuntimeState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.graphs.find(hGraph) == s.graphs.end()) return CUDA_ERROR_INVALID_VALUE;
    graph_destroy_locked(s, hGraph, pending_destroy);
  }
  run_pending_destroys(pending_destroy);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphClone(CUgraph* phGraphClone, CUgraph originalGraph) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  return rt_to_cu(graph_clone_locked(s, originalGraph, phGraphClone));
}

CUresult CUDAAPI cuGraphNodeFindInClone(CUgraphNode* phNode, CUgraphNode hOriginalNode, CUgraph hClonedGraph) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!phNode || !hOriginalNode || !hClonedGraph) return CUDA_ERROR_INVALID_VALUE;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const auto graph = s.graphs.find(hClonedGraph);
  if (graph == s.graphs.end()) return CUDA_ERROR_INVALID_VALUE;
  const auto match = graph->second.clone_map.find(hOriginalNode);
  if (match == graph->second.clone_map.end()) {
    *phNode = nullptr;
    return CUDA_ERROR_INVALID_VALUE;
  }
  *phNode = match->second;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphGetId(CUgraph hGraph, unsigned int* graphId) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaGraphGetId(hGraph, graphId));
}

CUresult CUDAAPI cuGraphExecGetId(CUgraphExec hGraphExec, unsigned int* graphId) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaGraphExecGetId(hGraphExec, graphId));
}

CUresult CUDAAPI cuGraphExecGetFlags(CUgraphExec hGraphExec, cuuint64_t* flags) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!hGraphExec || !flags) return CUDA_ERROR_INVALID_VALUE;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const auto it = s.graph_execs.find(hGraphExec);
  if (it == s.graph_execs.end()) return CUDA_ERROR_INVALID_VALUE;
  *flags = it->second.flags;
  return CUDA_SUCCESS;
}

static CUresult cu_graph_get_nodes(CUgraph graph, CUgraphNode* nodes, size_t* count,
                                    bool roots_only) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!graph || !count || (nodes && *count == 0)) return CUDA_ERROR_INVALID_VALUE;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const auto found = s.graphs.find(graph);
  if (found == s.graphs.end()) return CUDA_ERROR_INVALID_VALUE;

  const size_t capacity = nodes ? *count : 0;
  size_t written = 0;
  for (const CUgraphNode node : found->second.nodes) {
    if (roots_only && !s.graph_nodes.at(node).deps.empty()) continue;
    if (nodes) {
      if (written == capacity) break;
      nodes[written] = node;
    }
    ++written;
  }
  if (nodes) std::fill(nodes + written, nodes + capacity, nullptr);
  *count = written;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphGetNodes(CUgraph hGraph, CUgraphNode* nodes, size_t* numNodes) {
  return cu_graph_get_nodes(hGraph, nodes, numNodes, false);
}

CUresult CUDAAPI cuGraphGetRootNodes(CUgraph hGraph, CUgraphNode* rootNodes, size_t* numRootNodes) {
  return cu_graph_get_nodes(hGraph, rootNodes, numRootNodes, true);
}

CUresult CUDAAPI cuGraphGetEdges_v2(CUgraph hGraph, CUgraphNode* from, CUgraphNode* to, CUgraphEdgeData* edgeData,
                                    size_t* numEdges) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaGraphGetEdges(hGraph, from, to, reinterpret_cast<cudaGraphEdgeData*>(edgeData), numEdges));
}

CUresult CUDAAPI cuGraphNodeGetType(CUgraphNode hNode, CUgraphNodeType* type) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!hNode || !type) return CUDA_ERROR_INVALID_VALUE;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const auto node = s.graph_nodes.find(hNode);
  if (node == s.graph_nodes.end()) return CUDA_ERROR_INVALID_VALUE;
  *type = node->second.type;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphNodeGetContainingGraph(CUgraphNode hNode, CUgraph* phGraph) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaGraphNodeGetContainingGraph(hNode, phGraph));
}

CUresult CUDAAPI cuGraphNodeGetLocalId(CUgraphNode hNode, unsigned int* nodeId) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaGraphNodeGetLocalId(hNode, nodeId));
}

CUresult CUDAAPI cuGraphNodeGetToolsId(CUgraphNode hNode, unsigned long long* toolsNodeId) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaGraphNodeGetToolsId(hNode, toolsNodeId));
}

CUresult CUDAAPI cuGraphNodeGetDependencies_v2(CUgraphNode hNode, CUgraphNode* dependencies, CUgraphEdgeData* edgeData,
                                               size_t* numDependencies) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaGraphNodeGetDependencies(
      hNode, dependencies, reinterpret_cast<cudaGraphEdgeData*>(edgeData), numDependencies));
}

CUresult CUDAAPI cuGraphNodeGetDependentNodes_v2(CUgraphNode hNode, CUgraphNode* dependentNodes, CUgraphEdgeData* edgeData,
                                                 size_t* numDependentNodes) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaGraphNodeGetDependentNodes(
      hNode, dependentNodes, reinterpret_cast<cudaGraphEdgeData*>(edgeData), numDependentNodes));
}

CUresult CUDAAPI cuGraphAddDependencies_v2(CUgraph hGraph, const CUgraphNode* from, const CUgraphNode* to,
                                           const CUgraphEdgeData* edgeData, size_t numDependencies) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaGraphAddDependencies(
      hGraph, from, to, reinterpret_cast<const cudaGraphEdgeData*>(edgeData), numDependencies));
}

CUresult CUDAAPI cuGraphRemoveDependencies_v2(CUgraph hGraph, const CUgraphNode* from, const CUgraphNode* to,
                                              const CUgraphEdgeData* edgeData, size_t numDependencies) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaGraphRemoveDependencies(
      hGraph, from, to, reinterpret_cast<const cudaGraphEdgeData*>(edgeData), numDependencies));
}

CUresult CUDAAPI cuGraphDestroyNode(CUgraphNode hNode) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!hNode) return CUDA_ERROR_INVALID_VALUE;
  std::vector<std::pair<CUhostFn, void*>> pending_destroy;
  {
    RuntimeState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    const auto status = graph_destroy_node_locked(s, hNode, pending_destroy);
    if (status != cudaSuccess) return rt_to_cu(status);
  }
  run_pending_destroys(pending_destroy);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphAddEmptyNode(CUgraphNode* phGraphNode, CUgraph hGraph, const CUgraphNode* dependencies,
                                     size_t numDependencies) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!phGraphNode) return CUDA_ERROR_INVALID_VALUE;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  GraphNodeRecord* node = nullptr;
  const auto status = graph_create_node_locked(s, hGraph, dependencies, nullptr, numDependencies,
                                               CU_GRAPH_NODE_TYPE_EMPTY, &node);
  if (status != cudaSuccess) return rt_to_cu(status);
  *phGraphNode = node->handle;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphAddMemcpyNode(CUgraphNode* phGraphNode, CUgraph hGraph, const CUgraphNode* dependencies,
                                      size_t numDependencies, const CUDA_MEMCPY3D* copyParams, CUcontext ctx) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!phGraphNode || !copyParams) return CUDA_ERROR_INVALID_VALUE;
  if (ctx && s.contexts.find(ctx) == s.contexts.end()) return CUDA_ERROR_INVALID_CONTEXT;
  const CUresult bad = graph_copy_check_locked(s, *copyParams);
  if (bad != CUDA_SUCCESS) return bad;
  GraphNodeRecord* nr = nullptr;
  const cudaError_t r = graph_create_node_locked(s, hGraph, dependencies, nullptr, numDependencies,
                                                 CU_GRAPH_NODE_TYPE_MEMCPY, &nr);
  if (r != cudaSuccess) return rt_to_cu(r);
  nr->memcpy_is_rt = false;
  nr->memcpy_is_1d = false;
  nr->memcpy_drv = *copyParams;
  *phGraphNode = nr->handle;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphMemcpyNodeGetParams(CUgraphNode hNode, CUDA_MEMCPY3D* nodeParams) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!hNode || !nodeParams) return CUDA_ERROR_INVALID_VALUE;
  auto nit = s.graph_nodes.find(hNode);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_MEMCPY) return CUDA_ERROR_INVALID_VALUE;
  *nodeParams = graph_copy_params(nit->second);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphMemcpyNodeSetParams(CUgraphNode hNode, const CUDA_MEMCPY3D* nodeParams) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!hNode || !nodeParams) return CUDA_ERROR_INVALID_VALUE;
  const CUresult bad = graph_copy_check_locked(s, *nodeParams);
  if (bad != CUDA_SUCCESS) return bad;
  auto nit = s.graph_nodes.find(hNode);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_MEMCPY) return CUDA_ERROR_INVALID_VALUE;
  nit->second.memcpy_is_rt = false;
  nit->second.memcpy_is_1d = false;
  nit->second.memcpy_drv = *nodeParams;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphAddMemsetNode(CUgraphNode* phGraphNode, CUgraph hGraph, const CUgraphNode* dependencies,
                                      size_t numDependencies, const CUDA_MEMSET_NODE_PARAMS* memsetParams, CUcontext ctx) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!phGraphNode || !memsetParams) return CUDA_ERROR_INVALID_VALUE;
  if (ctx && s.contexts.find(ctx) == s.contexts.end()) return CUDA_ERROR_INVALID_CONTEXT;
  if (!graph_memset_fits_locked(s, *memsetParams)) return CUDA_ERROR_INVALID_VALUE;
  GraphNodeRecord* nr = nullptr;
  const cudaError_t r = graph_create_node_locked(s, hGraph, dependencies, nullptr, numDependencies,
                                                 CU_GRAPH_NODE_TYPE_MEMSET, &nr);
  if (r != cudaSuccess) return rt_to_cu(r);
  nr->memset_params = *memsetParams;
  *phGraphNode = nr->handle;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphMemsetNodeGetParams(CUgraphNode hNode, CUDA_MEMSET_NODE_PARAMS* nodeParams) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!hNode || !nodeParams) return CUDA_ERROR_INVALID_VALUE;
  auto nit = s.graph_nodes.find(hNode);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_MEMSET) return CUDA_ERROR_INVALID_VALUE;
  *nodeParams = nit->second.memset_params;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphMemsetNodeSetParams(CUgraphNode hNode, const CUDA_MEMSET_NODE_PARAMS* nodeParams) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!hNode || !nodeParams) return CUDA_ERROR_INVALID_VALUE;
  if (!graph_memset_fits_locked(s, *nodeParams)) return CUDA_ERROR_INVALID_VALUE;
  auto nit = s.graph_nodes.find(hNode);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_MEMSET) return CUDA_ERROR_INVALID_VALUE;
  nit->second.memset_params = *nodeParams;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphAddHostNode(CUgraphNode* phGraphNode, CUgraph hGraph, const CUgraphNode* dependencies,
                                    size_t numDependencies, const CUDA_HOST_NODE_PARAMS* nodeParams) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!phGraphNode || !nodeParams || !nodeParams->fn) return CUDA_ERROR_INVALID_VALUE;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  GraphNodeRecord* node = nullptr;
  const auto status = graph_create_node_locked(s, hGraph, dependencies, nullptr, numDependencies,
                                               CU_GRAPH_NODE_TYPE_HOST, &node);
  if (status != cudaSuccess) return rt_to_cu(status);
  node->host_params = *nodeParams;
  *phGraphNode = node->handle;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphHostNodeGetParams(CUgraphNode hNode, CUDA_HOST_NODE_PARAMS* nodeParams) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!hNode || !nodeParams) return CUDA_ERROR_INVALID_VALUE;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const auto node = s.graph_nodes.find(hNode);
  if (node == s.graph_nodes.end() || node->second.type != CU_GRAPH_NODE_TYPE_HOST) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *nodeParams = node->second.host_params;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphHostNodeSetParams(CUgraphNode hNode, const CUDA_HOST_NODE_PARAMS* nodeParams) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!hNode || !nodeParams || !nodeParams->fn) return CUDA_ERROR_INVALID_VALUE;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const auto node = s.graph_nodes.find(hNode);
  if (node == s.graph_nodes.end() || node->second.type != CU_GRAPH_NODE_TYPE_HOST) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  node->second.host_params = *nodeParams;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphAddChildGraphNode(CUgraphNode* phGraphNode, CUgraph hGraph, const CUgraphNode* dependencies,
                                          size_t numDependencies, CUgraph childGraph) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!phGraphNode || !childGraph || childGraph == hGraph) return CUDA_ERROR_INVALID_VALUE;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  return rt_to_cu(graph_add_child_node_locked(s, phGraphNode, hGraph, dependencies, numDependencies, childGraph));
}

CUresult CUDAAPI cuGraphChildGraphNodeGetGraph(CUgraphNode hNode, CUgraph* phGraph) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!hNode || !phGraph) return CUDA_ERROR_INVALID_VALUE;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const auto node = s.graph_nodes.find(hNode);
  if (node == s.graph_nodes.end() || node->second.type != CU_GRAPH_NODE_TYPE_GRAPH) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *phGraph = node->second.child_graph;
  return CUDA_SUCCESS;
}

static CUresult cu_graph_add_event_node(CUgraphNode* out, CUgraph graph, const CUgraphNode* dependencies,
                                        size_t count, CUevent event, CUgraphNodeType type) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!out || !event) return CUDA_ERROR_INVALID_VALUE;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (s.events.find(event) == s.events.end()) return CUDA_ERROR_INVALID_HANDLE;
  GraphNodeRecord* node = nullptr;
  const auto status = graph_create_node_locked(s, graph, dependencies, nullptr, count, type, &node);
  if (status != cudaSuccess) return rt_to_cu(status);
  node->event = event;
  *out = node->handle;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphAddEventRecordNode(CUgraphNode* phGraphNode, CUgraph hGraph, const CUgraphNode* dependencies,
                                           size_t numDependencies, CUevent event) {
  return cu_graph_add_event_node(phGraphNode, hGraph, dependencies, numDependencies, event,
                                 CU_GRAPH_NODE_TYPE_EVENT_RECORD);
}

static CUresult cu_graph_event_node_get(CUgraphNode node, CUevent* event_out, CUgraphNodeType type) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!node || !event_out) return CUDA_ERROR_INVALID_VALUE;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const auto found = s.graph_nodes.find(node);
  if (found == s.graph_nodes.end() || found->second.type != type) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *event_out = found->second.event;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphEventRecordNodeGetEvent(CUgraphNode hNode, CUevent* event_out) {
  return cu_graph_event_node_get(hNode, event_out, CU_GRAPH_NODE_TYPE_EVENT_RECORD);
}

static CUresult cu_graph_event_node_set(CUgraphNode node, CUevent event, CUgraphNodeType type) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!node || !event) return CUDA_ERROR_INVALID_VALUE;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (s.events.find(event) == s.events.end()) return CUDA_ERROR_INVALID_HANDLE;
  const auto found = s.graph_nodes.find(node);
  if (found == s.graph_nodes.end() || found->second.type != type) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  found->second.event = event;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphEventRecordNodeSetEvent(CUgraphNode hNode, CUevent event) {
  return cu_graph_event_node_set(hNode, event, CU_GRAPH_NODE_TYPE_EVENT_RECORD);
}

CUresult CUDAAPI cuGraphAddEventWaitNode(CUgraphNode* phGraphNode, CUgraph hGraph, const CUgraphNode* dependencies,
                                         size_t numDependencies, CUevent event) {
  return cu_graph_add_event_node(phGraphNode, hGraph, dependencies, numDependencies, event,
                                 CU_GRAPH_NODE_TYPE_WAIT_EVENT);
}

CUresult CUDAAPI cuGraphEventWaitNodeGetEvent(CUgraphNode hNode, CUevent* event_out) {
  return cu_graph_event_node_get(hNode, event_out, CU_GRAPH_NODE_TYPE_WAIT_EVENT);
}

CUresult CUDAAPI cuGraphEventWaitNodeSetEvent(CUgraphNode hNode, CUevent event) {
  return cu_graph_event_node_set(hNode, event, CU_GRAPH_NODE_TYPE_WAIT_EVENT);
}

static bool graph_batch_node_op_valid(const CUstreamBatchMemOpParams& op) {
  constexpr unsigned wait_flags = static_cast<unsigned>(CU_STREAM_WAIT_VALUE_NOR) |
                                  static_cast<unsigned>(CU_STREAM_WAIT_VALUE_FLUSH);
  constexpr unsigned write_flags = static_cast<unsigned>(CU_STREAM_WRITE_VALUE_NO_MEMORY_BARRIER);
  switch (op.operation) {
    case CU_STREAM_MEM_OP_WAIT_VALUE_32:
    case CU_STREAM_MEM_OP_WAIT_VALUE_64: {
      const auto alignment_mask = op.operation == CU_STREAM_MEM_OP_WAIT_VALUE_32 ? 3u : 7u;
      return op.waitValue.address && (op.waitValue.address & alignment_mask) == 0 &&
             (op.waitValue.flags & ~wait_flags) == 0;
    }
    case CU_STREAM_MEM_OP_WRITE_VALUE_32:
    case CU_STREAM_MEM_OP_WRITE_VALUE_64: {
      const auto alignment_mask = op.operation == CU_STREAM_MEM_OP_WRITE_VALUE_32 ? 3u : 7u;
      return op.writeValue.address && (op.writeValue.address & alignment_mask) == 0 &&
             (op.writeValue.flags & ~write_flags) == 0;
    }
    case CU_STREAM_MEM_OP_FLUSH_REMOTE_WRITES:
    case CU_STREAM_MEM_OP_BARRIER:
    case CU_STREAM_MEM_OP_ATOMIC_REDUCTION:
      return true;
  }
  return false;
}

static bool graph_batch_node_params_valid(const CUDA_BATCH_MEM_OP_NODE_PARAMS* params) {
  if (!params || !params->ctx || params->flags != 0 || (params->count && !params->paramArray)) return false;
  for (unsigned i = 0; i < params->count; ++i) {
    if (!graph_batch_node_op_valid(params->paramArray[i])) return false;
  }
  return true;
}

CUresult CUDAAPI cuGraphAddBatchMemOpNode(CUgraphNode* phGraphNode, CUgraph hGraph, const CUgraphNode* dependencies,
                                          size_t numDependencies, const CUDA_BATCH_MEM_OP_NODE_PARAMS* nodeParams) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!phGraphNode || !graph_batch_node_params_valid(nodeParams)) return CUDA_ERROR_INVALID_VALUE;
  if (nodeParams->ctx && s.contexts.find(nodeParams->ctx) == s.contexts.end()) return CUDA_ERROR_INVALID_CONTEXT;
  GraphNodeRecord* nr = nullptr;
  const cudaError_t r = graph_create_node_locked(s, hGraph, dependencies, nullptr, numDependencies,
                                                 CU_GRAPH_NODE_TYPE_BATCH_MEM_OP, &nr);
  if (r != cudaSuccess) return rt_to_cu(r);
  nr->memop_ctx = nodeParams->ctx;
  nr->memop_flags = nodeParams->flags;
  if (nodeParams->count > 0) nr->memops.assign(nodeParams->paramArray, nodeParams->paramArray + nodeParams->count);
  *phGraphNode = nr->handle;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphBatchMemOpNodeGetParams(CUgraphNode hNode, CUDA_BATCH_MEM_OP_NODE_PARAMS* nodeParams_out) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!hNode || !nodeParams_out) return CUDA_ERROR_INVALID_VALUE;
  auto nit = s.graph_nodes.find(hNode);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_BATCH_MEM_OP) return CUDA_ERROR_INVALID_VALUE;
  nodeParams_out->ctx = nit->second.memop_ctx;
  nodeParams_out->count = static_cast<unsigned int>(nit->second.memops.size());
  nodeParams_out->paramArray = nit->second.memops.empty() ? nullptr : nit->second.memops.data();
  nodeParams_out->flags = nit->second.memop_flags;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphBatchMemOpNodeSetParams(CUgraphNode hNode, const CUDA_BATCH_MEM_OP_NODE_PARAMS* nodeParams) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!hNode || !graph_batch_node_params_valid(nodeParams)) return CUDA_ERROR_INVALID_VALUE;
  auto nit = s.graph_nodes.find(hNode);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_BATCH_MEM_OP) return CUDA_ERROR_INVALID_VALUE;
  nit->second.memop_ctx = nodeParams->ctx;
  nit->second.memop_flags = nodeParams->flags;
  if (nodeParams->count) {
    nit->second.memops.assign(nodeParams->paramArray, nodeParams->paramArray + nodeParams->count);
  } else {
    nit->second.memops.clear();
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphAddMemAllocNode(CUgraphNode* phGraphNode, CUgraph hGraph, const CUgraphNode* dependencies,
                                        size_t numDependencies, CUDA_MEM_ALLOC_NODE_PARAMS* nodeParams) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!phGraphNode || !nodeParams || nodeParams->bytesize == 0) return CUDA_ERROR_INVALID_VALUE;
  if (nodeParams->poolProps.allocType != CU_MEM_ALLOCATION_TYPE_PINNED ||
      nodeParams->poolProps.location.type != CU_MEM_LOCATION_TYPE_DEVICE ||
      nodeParams->poolProps.location.id != 0) return CUDA_ERROR_INVALID_VALUE;

  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  void* ptr = nullptr;
  const auto status = graph_add_mem_alloc_node_locked(s, phGraphNode, hGraph, dependencies, numDependencies,
                                                       nodeParams->bytesize, &ptr);
  if (status == cudaSuccess) nodeParams->dptr = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(ptr));
  return rt_to_cu(status);
}

CUresult CUDAAPI cuGraphMemAllocNodeGetParams(CUgraphNode hNode, CUDA_MEM_ALLOC_NODE_PARAMS* params_out) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!hNode || !params_out) return CUDA_ERROR_INVALID_VALUE;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const auto node = s.graph_nodes.find(hNode);
  if (node == s.graph_nodes.end() || node->second.type != CU_GRAPH_NODE_TYPE_MEM_ALLOC) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *params_out = node->second.alloc_params;
  // CUDA returns a non-null view even when there are no access descriptors.
  static constexpr CUmemAccessDesc empty_access_desc{};
  if (params_out->accessDescCount == 0) params_out->accessDescs = &empty_access_desc;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphAddMemFreeNode(CUgraphNode* phGraphNode, CUgraph hGraph, const CUgraphNode* dependencies,
                                       size_t numDependencies, CUdeviceptr dptr) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!phGraphNode || !dptr) return CUDA_ERROR_INVALID_VALUE;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  return rt_to_cu(graph_add_mem_free_node_locked(s, phGraphNode, hGraph, dependencies, numDependencies,
                                                 reinterpret_cast<void*>(static_cast<uintptr_t>(dptr))));
}

CUresult CUDAAPI cuGraphMemFreeNodeGetParams(CUgraphNode hNode, CUdeviceptr* dptr_out) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!hNode || !dptr_out) return CUDA_ERROR_INVALID_VALUE;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const auto node = s.graph_nodes.find(hNode);
  if (node == s.graph_nodes.end() || node->second.type != CU_GRAPH_NODE_TYPE_MEM_FREE) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *dptr_out = node->second.free_dptr;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphAddNode_v2(CUgraphNode* phGraphNode, CUgraph hGraph, const CUgraphNode* dependencies,
                                   const CUgraphEdgeData* dependencyData, size_t numDependencies,
                                   CUgraphNodeParams* nodeParams) {
  (void)dependencyData;
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!phGraphNode || !nodeParams) return CUDA_ERROR_INVALID_VALUE;
  switch (nodeParams->type) {
    case CU_GRAPH_NODE_TYPE_EMPTY: return cuGraphAddEmptyNode(phGraphNode, hGraph, dependencies, numDependencies);
    case CU_GRAPH_NODE_TYPE_MEMCPY:
      return cuGraphAddMemcpyNode(phGraphNode, hGraph, dependencies, numDependencies, &nodeParams->memcpy.copyParams,
                                  nodeParams->memcpy.copyCtx);
    case CU_GRAPH_NODE_TYPE_MEMSET: {
      CUDA_MEMSET_NODE_PARAMS mp = {nodeParams->memset.dst, nodeParams->memset.pitch, nodeParams->memset.value,
                                    nodeParams->memset.elementSize, nodeParams->memset.width, nodeParams->memset.height};
      return cuGraphAddMemsetNode(phGraphNode, hGraph, dependencies, numDependencies, &mp, nodeParams->memset.ctx);
    }
    case CU_GRAPH_NODE_TYPE_HOST: {
      CUDA_HOST_NODE_PARAMS hp = {nodeParams->host.fn, nodeParams->host.userData};
      return cuGraphAddHostNode(phGraphNode, hGraph, dependencies, numDependencies, &hp);
    }
    case CU_GRAPH_NODE_TYPE_GRAPH:
      return cuGraphAddChildGraphNode(phGraphNode, hGraph, dependencies, numDependencies, nodeParams->graph.graph);
    case CU_GRAPH_NODE_TYPE_EVENT_RECORD:
      return cuGraphAddEventRecordNode(phGraphNode, hGraph, dependencies, numDependencies, nodeParams->eventRecord.event);
    case CU_GRAPH_NODE_TYPE_WAIT_EVENT:
      return cuGraphAddEventWaitNode(phGraphNode, hGraph, dependencies, numDependencies, nodeParams->eventWait.event);
    case CU_GRAPH_NODE_TYPE_MEM_ALLOC:
      return cuGraphAddMemAllocNode(phGraphNode, hGraph, dependencies, numDependencies, &nodeParams->alloc);
    case CU_GRAPH_NODE_TYPE_MEM_FREE:
      return cuGraphAddMemFreeNode(phGraphNode, hGraph, dependencies, numDependencies, nodeParams->free.dptr);
    case CU_GRAPH_NODE_TYPE_BATCH_MEM_OP:
      return cuGraphAddBatchMemOpNode(phGraphNode, hGraph, dependencies, numDependencies, &nodeParams->memOp);
    case CU_GRAPH_NODE_TYPE_EXT_SEMAS_SIGNAL: {
      CUDA_EXT_SEM_SIGNAL_NODE_PARAMS sp = {
          nodeParams->extSemSignal.extSemArray, nodeParams->extSemSignal.paramsArray, nodeParams->extSemSignal.numExtSems};
      return cuGraphAddExternalSemaphoresSignalNode(phGraphNode, hGraph, dependencies, numDependencies, &sp);
    }
    case CU_GRAPH_NODE_TYPE_EXT_SEMAS_WAIT: {
      CUDA_EXT_SEM_WAIT_NODE_PARAMS wp = {
          nodeParams->extSemWait.extSemArray, nodeParams->extSemWait.paramsArray, nodeParams->extSemWait.numExtSems};
      return cuGraphAddExternalSemaphoresWaitNode(phGraphNode, hGraph, dependencies, numDependencies, &wp);
    }
    default:
      return CUDA_ERROR_NOT_SUPPORTED;
  }
}

CUresult CUDAAPI cuGraphNodeGetParams(CUgraphNode hNode, CUgraphNodeParams* nodeParams) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!hNode || !nodeParams) return CUDA_ERROR_INVALID_VALUE;
  CUgraphNodeType t = CU_GRAPH_NODE_TYPE_COUNT;
  const CUresult tr = cuGraphNodeGetType(hNode, &t);
  if (tr != CUDA_SUCCESS) return tr;
  memset(nodeParams, 0, sizeof(*nodeParams));
  nodeParams->type = t;
  switch (t) {
    case CU_GRAPH_NODE_TYPE_EMPTY: return CUDA_SUCCESS;
    case CU_GRAPH_NODE_TYPE_MEMCPY: return cuGraphMemcpyNodeGetParams(hNode, &nodeParams->memcpy.copyParams);
    case CU_GRAPH_NODE_TYPE_MEMSET: {
      CUDA_MEMSET_NODE_PARAMS mp;
      const CUresult r = cuGraphMemsetNodeGetParams(hNode, &mp);
      if (r == CUDA_SUCCESS) {
        nodeParams->memset.dst = mp.dst; nodeParams->memset.pitch = mp.pitch; nodeParams->memset.value = mp.value;
        nodeParams->memset.elementSize = mp.elementSize; nodeParams->memset.width = mp.width; nodeParams->memset.height = mp.height;
      }
      return r;
    }
    case CU_GRAPH_NODE_TYPE_HOST: {
      CUDA_HOST_NODE_PARAMS hp;
      const CUresult r = cuGraphHostNodeGetParams(hNode, &hp);
      if (r == CUDA_SUCCESS) { nodeParams->host.fn = hp.fn; nodeParams->host.userData = hp.userData; }
      return r;
    }
    case CU_GRAPH_NODE_TYPE_GRAPH: return cuGraphChildGraphNodeGetGraph(hNode, &nodeParams->graph.graph);
    case CU_GRAPH_NODE_TYPE_EVENT_RECORD: return cuGraphEventRecordNodeGetEvent(hNode, &nodeParams->eventRecord.event);
    case CU_GRAPH_NODE_TYPE_WAIT_EVENT: return cuGraphEventWaitNodeGetEvent(hNode, &nodeParams->eventWait.event);
    case CU_GRAPH_NODE_TYPE_MEM_ALLOC: return cuGraphMemAllocNodeGetParams(hNode, &nodeParams->alloc);
    case CU_GRAPH_NODE_TYPE_MEM_FREE: return cuGraphMemFreeNodeGetParams(hNode, &nodeParams->free.dptr);
    case CU_GRAPH_NODE_TYPE_BATCH_MEM_OP: return cuGraphBatchMemOpNodeGetParams(hNode, &nodeParams->memOp);
    case CU_GRAPH_NODE_TYPE_EXT_SEMAS_SIGNAL: {
      CUDA_EXT_SEM_SIGNAL_NODE_PARAMS sp;
      const CUresult r = cuGraphExternalSemaphoresSignalNodeGetParams(hNode, &sp);
      if (r == CUDA_SUCCESS) {
        nodeParams->extSemSignal.extSemArray = sp.extSemArray;
        nodeParams->extSemSignal.paramsArray = sp.paramsArray;
        nodeParams->extSemSignal.numExtSems = sp.numExtSems;
      }
      return r;
    }
    case CU_GRAPH_NODE_TYPE_EXT_SEMAS_WAIT: {
      CUDA_EXT_SEM_WAIT_NODE_PARAMS wp;
      const CUresult r = cuGraphExternalSemaphoresWaitNodeGetParams(hNode, &wp);
      if (r == CUDA_SUCCESS) {
        nodeParams->extSemWait.extSemArray = wp.extSemArray;
        nodeParams->extSemWait.paramsArray = wp.paramsArray;
        nodeParams->extSemWait.numExtSems = wp.numExtSems;
      }
      return r;
    }
    default: return CUDA_ERROR_NOT_SUPPORTED;
  }
}

CUresult CUDAAPI cuGraphNodeSetParams(CUgraphNode hNode, CUgraphNodeParams* nodeParams) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!hNode || !nodeParams) return CUDA_ERROR_INVALID_VALUE;
  switch (nodeParams->type) {
    case CU_GRAPH_NODE_TYPE_MEMCPY: return cuGraphMemcpyNodeSetParams(hNode, &nodeParams->memcpy.copyParams);
    case CU_GRAPH_NODE_TYPE_MEMSET: {
      CUDA_MEMSET_NODE_PARAMS mp = {nodeParams->memset.dst, nodeParams->memset.pitch, nodeParams->memset.value,
                                    nodeParams->memset.elementSize, nodeParams->memset.width, nodeParams->memset.height};
      return cuGraphMemsetNodeSetParams(hNode, &mp);
    }
    case CU_GRAPH_NODE_TYPE_HOST: {
      CUDA_HOST_NODE_PARAMS hp = {nodeParams->host.fn, nodeParams->host.userData};
      return cuGraphHostNodeSetParams(hNode, &hp);
    }
    case CU_GRAPH_NODE_TYPE_EVENT_RECORD: return cuGraphEventRecordNodeSetEvent(hNode, nodeParams->eventRecord.event);
    case CU_GRAPH_NODE_TYPE_WAIT_EVENT: return cuGraphEventWaitNodeSetEvent(hNode, nodeParams->eventWait.event);
    case CU_GRAPH_NODE_TYPE_BATCH_MEM_OP: return cuGraphBatchMemOpNodeSetParams(hNode, &nodeParams->memOp);
    case CU_GRAPH_NODE_TYPE_EXT_SEMAS_SIGNAL: {
      CUDA_EXT_SEM_SIGNAL_NODE_PARAMS sp = {
          nodeParams->extSemSignal.extSemArray, nodeParams->extSemSignal.paramsArray, nodeParams->extSemSignal.numExtSems};
      return cuGraphExternalSemaphoresSignalNodeSetParams(hNode, &sp);
    }
    case CU_GRAPH_NODE_TYPE_EXT_SEMAS_WAIT: {
      CUDA_EXT_SEM_WAIT_NODE_PARAMS wp = {
          nodeParams->extSemWait.extSemArray, nodeParams->extSemWait.paramsArray, nodeParams->extSemWait.numExtSems};
      return cuGraphExternalSemaphoresWaitNodeSetParams(hNode, &wp);
    }
    default: return CUDA_ERROR_INVALID_VALUE;
  }
}

CUresult CUDAAPI cuGraphInstantiateWithParams(CUgraphExec* phGraphExec, CUgraph hGraph,
                                              CUDA_GRAPH_INSTANTIATE_PARAMS* instantiateParams) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!instantiateParams) return CUDA_ERROR_INVALID_VALUE;
  cudaGraphInstantiateParams ip;
  memset(&ip, 0, sizeof(ip));
  ip.flags = static_cast<unsigned long long>(instantiateParams->flags);
  ip.uploadStream = instantiateParams->hUploadStream;
  const cudaError_t r = cudaGraphInstantiateWithParams(phGraphExec, hGraph, &ip);
  instantiateParams->hErrNode_out = ip.errNode_out;
  instantiateParams->result_out = static_cast<CUgraphInstantiateResult>(static_cast<int>(ip.result_out));
  return rt_to_cu(r);
}

CUresult CUDAAPI cuGraphInstantiate(CUgraphExec* phGraphExec, CUgraph hGraph, unsigned long long flags) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaGraphInstantiate(phGraphExec, hGraph, flags));
}

CUresult CUDAAPI cuGraphExecMemcpyNodeSetParams(CUgraphExec hGraphExec, CUgraphNode hNode, const CUDA_MEMCPY3D* copyParams,
                                                CUcontext ctx) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!hGraphExec || !hNode || !copyParams) return CUDA_ERROR_INVALID_VALUE;
  if (ctx && s.contexts.find(ctx) == s.contexts.end()) return CUDA_ERROR_INVALID_CONTEXT;
  const CUresult bad = graph_copy_check_locked(s, *copyParams);
  if (bad != CUDA_SUCCESS) return bad;
  auto it = s.graph_execs.find(hGraphExec);
  if (it == s.graph_execs.end()) return CUDA_ERROR_INVALID_VALUE;
  const CUgraphNode en = graph_exec_resolve_node_locked(it->second, hNode);
  if (!en) return CUDA_ERROR_INVALID_VALUE;
  auto nit = s.graph_nodes.find(en);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_MEMCPY) return CUDA_ERROR_INVALID_VALUE;
  if (!graph_copy_change_ok(graph_copy_params(nit->second), *copyParams)) return CUDA_ERROR_INVALID_VALUE;
  nit->second.memcpy_is_rt = false;
  nit->second.memcpy_is_1d = false;
  nit->second.memcpy_drv = *copyParams;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphExecMemsetNodeSetParams(CUgraphExec hGraphExec, CUgraphNode hNode,
                                                const CUDA_MEMSET_NODE_PARAMS* memsetParams, CUcontext ctx) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!hGraphExec || !hNode || !memsetParams) return CUDA_ERROR_INVALID_VALUE;
  if (ctx && s.contexts.find(ctx) == s.contexts.end()) return CUDA_ERROR_INVALID_CONTEXT;
  if (!graph_memset_fits_locked(s, *memsetParams)) return CUDA_ERROR_INVALID_VALUE;
  auto it = s.graph_execs.find(hGraphExec);
  if (it == s.graph_execs.end()) return CUDA_ERROR_INVALID_VALUE;
  const CUgraphNode en = graph_exec_resolve_node_locked(it->second, hNode);
  if (!en) return CUDA_ERROR_INVALID_VALUE;
  auto nit = s.graph_nodes.find(en);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_MEMSET) return CUDA_ERROR_INVALID_VALUE;
  if (!graph_memset_change_ok(nit->second.memset_params, *memsetParams)) return CUDA_ERROR_INVALID_VALUE;
  nit->second.memset_params = *memsetParams;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphExecHostNodeSetParams(CUgraphExec hGraphExec, CUgraphNode hNode,
                                              const CUDA_HOST_NODE_PARAMS* nodeParams) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!nodeParams) return CUDA_ERROR_INVALID_VALUE;
  struct cudaHostNodeParams hp = {nodeParams->fn, nodeParams->userData};
  return rt_to_cu(cudaGraphExecHostNodeSetParams(hGraphExec, hNode, &hp));
}

CUresult CUDAAPI cuGraphExecChildGraphNodeSetParams(CUgraphExec hGraphExec, CUgraphNode hNode, CUgraph childGraph) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaGraphExecChildGraphNodeSetParams(hGraphExec, hNode, childGraph));
}

CUresult CUDAAPI cuGraphExecEventRecordNodeSetEvent(CUgraphExec hGraphExec, CUgraphNode hNode, CUevent event) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaGraphExecEventRecordNodeSetEvent(hGraphExec, hNode, event));
}

CUresult CUDAAPI cuGraphExecEventWaitNodeSetEvent(CUgraphExec hGraphExec, CUgraphNode hNode, CUevent event) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaGraphExecEventWaitNodeSetEvent(hGraphExec, hNode, event));
}

static bool graph_exec_batch_mem_op_compatible(const CUstreamBatchMemOpParams& before,
                                                const CUstreamBatchMemOpParams& after) {
  if (before.operation != after.operation) return false;
  switch (before.operation) {
    case CU_STREAM_MEM_OP_WAIT_VALUE_32:
    case CU_STREAM_MEM_OP_WAIT_VALUE_64: {
      constexpr unsigned wait_condition_bits = 3;
      return ((before.waitValue.flags ^ after.waitValue.flags) & ~wait_condition_bits) == 0;
    }
    case CU_STREAM_MEM_OP_WRITE_VALUE_32:
    case CU_STREAM_MEM_OP_WRITE_VALUE_64:
      return before.writeValue.flags == after.writeValue.flags;
    case CU_STREAM_MEM_OP_FLUSH_REMOTE_WRITES:
      return before.flushRemoteWrites.flags == after.flushRemoteWrites.flags;
    case CU_STREAM_MEM_OP_BARRIER:
      return before.memoryBarrier.flags == after.memoryBarrier.flags;
    case CU_STREAM_MEM_OP_ATOMIC_REDUCTION:
      return before.atomicReduction.flags == after.atomicReduction.flags &&
             before.atomicReduction.reductionOp == after.atomicReduction.reductionOp &&
             before.atomicReduction.dataType == after.atomicReduction.dataType &&
             before.atomicReduction.address == after.atomicReduction.address &&
             before.atomicReduction.value == after.atomicReduction.value;
  }
  return false;
}

CUresult CUDAAPI cuGraphExecBatchMemOpNodeSetParams(CUgraphExec hGraphExec, CUgraphNode hNode,
                                                    const CUDA_BATCH_MEM_OP_NODE_PARAMS* nodeParams) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!hGraphExec || !hNode || !nodeParams || nodeParams->flags != 0 ||
      (nodeParams->count > 0 && !nodeParams->paramArray)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  auto it = s.graph_execs.find(hGraphExec);
  if (it == s.graph_execs.end()) return CUDA_ERROR_INVALID_VALUE;
  const CUgraphNode en = graph_exec_resolve_node_locked(it->second, hNode);
  if (!en) return CUDA_ERROR_INVALID_VALUE;
  auto nit = s.graph_nodes.find(en);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_BATCH_MEM_OP) return CUDA_ERROR_INVALID_VALUE;
  auto& ops = nit->second.memops;
  if (nodeParams->ctx != nit->second.memop_ctx || nodeParams->count != ops.size()) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  for (size_t i = 0; i < ops.size(); ++i) {
    if (!graph_exec_batch_mem_op_compatible(ops[i], nodeParams->paramArray[i])) {
      return CUDA_ERROR_INVALID_VALUE;
    }
  }
  // An invalid later operation must leave every earlier operation unchanged.
  if (!ops.empty()) std::copy_n(nodeParams->paramArray, ops.size(), ops.begin());
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphExecNodeSetParams(CUgraphExec hGraphExec, CUgraphNode hNode, CUgraphNodeParams* nodeParams) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!hGraphExec || !hNode || !nodeParams) return CUDA_ERROR_INVALID_VALUE;
  switch (nodeParams->type) {
    case CU_GRAPH_NODE_TYPE_MEMCPY:
      return cuGraphExecMemcpyNodeSetParams(hGraphExec, hNode, &nodeParams->memcpy.copyParams, nodeParams->memcpy.copyCtx);
    case CU_GRAPH_NODE_TYPE_MEMSET: {
      CUDA_MEMSET_NODE_PARAMS mp = {nodeParams->memset.dst, nodeParams->memset.pitch, nodeParams->memset.value,
                                    nodeParams->memset.elementSize, nodeParams->memset.width, nodeParams->memset.height};
      return cuGraphExecMemsetNodeSetParams(hGraphExec, hNode, &mp, nodeParams->memset.ctx);
    }
    case CU_GRAPH_NODE_TYPE_HOST: {
      CUDA_HOST_NODE_PARAMS hp = {nodeParams->host.fn, nodeParams->host.userData};
      return cuGraphExecHostNodeSetParams(hGraphExec, hNode, &hp);
    }
    case CU_GRAPH_NODE_TYPE_GRAPH: return cuGraphExecChildGraphNodeSetParams(hGraphExec, hNode, nodeParams->graph.graph);
    case CU_GRAPH_NODE_TYPE_EVENT_RECORD: return cuGraphExecEventRecordNodeSetEvent(hGraphExec, hNode, nodeParams->eventRecord.event);
    case CU_GRAPH_NODE_TYPE_WAIT_EVENT: return cuGraphExecEventWaitNodeSetEvent(hGraphExec, hNode, nodeParams->eventWait.event);
    case CU_GRAPH_NODE_TYPE_BATCH_MEM_OP: return cuGraphExecBatchMemOpNodeSetParams(hGraphExec, hNode, &nodeParams->memOp);
    case CU_GRAPH_NODE_TYPE_EXT_SEMAS_SIGNAL: {
      CUDA_EXT_SEM_SIGNAL_NODE_PARAMS sp = {
          nodeParams->extSemSignal.extSemArray, nodeParams->extSemSignal.paramsArray, nodeParams->extSemSignal.numExtSems};
      return cuGraphExecExternalSemaphoresSignalNodeSetParams(hGraphExec, hNode, &sp);
    }
    case CU_GRAPH_NODE_TYPE_EXT_SEMAS_WAIT: {
      CUDA_EXT_SEM_WAIT_NODE_PARAMS wp = {
          nodeParams->extSemWait.extSemArray, nodeParams->extSemWait.paramsArray, nodeParams->extSemWait.numExtSems};
      return cuGraphExecExternalSemaphoresWaitNodeSetParams(hGraphExec, hNode, &wp);
    }
    default: return CUDA_ERROR_INVALID_VALUE;
  }
}

CUresult CUDAAPI cuGraphNodeSetEnabled(CUgraphExec hGraphExec, CUgraphNode hNode, unsigned int isEnabled) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaGraphNodeSetEnabled(hGraphExec, hNode, isEnabled));
}

CUresult CUDAAPI cuGraphNodeGetEnabled(CUgraphExec hGraphExec, CUgraphNode hNode, unsigned int* isEnabled) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaGraphNodeGetEnabled(hGraphExec, hNode, isEnabled));
}

CUresult CUDAAPI cuGraphExecUpdate_v2(CUgraphExec hGraphExec, CUgraph hGraph, CUgraphExecUpdateResultInfo* resultInfo) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!resultInfo) return CUDA_ERROR_INVALID_VALUE;
  cudaGraphExecUpdateResultInfo ri;
  memset(&ri, 0, sizeof(ri));
  const cudaError_t r = cudaGraphExecUpdate(hGraphExec, hGraph, &ri);
  resultInfo->result = static_cast<CUgraphExecUpdateResult>(static_cast<int>(ri.result));
  resultInfo->errorNode = ri.errorNode;
  resultInfo->errorFromNode = ri.errorFromNode;
  return rt_to_cu(r);
}

CUresult CUDAAPI cuGraphUpload(CUgraphExec hGraphExec, CUstream hStream) {
  {
    RuntimeState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    ContextRecord* ctx = nullptr;
    CUresult err = CUDA_SUCCESS;
    if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  }
  return rt_to_cu(cudaGraphUpload(hGraphExec, hStream));
}

CUresult CUDAAPI cuGraphLaunch(CUgraphExec hGraphExec, CUstream hStream) {
  {
    RuntimeState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    ContextRecord* ctx = nullptr;
    CUresult err = CUDA_SUCCESS;
    if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  }
  return rt_to_cu(cudaGraphLaunch(hGraphExec, hStream));
}

CUresult CUDAAPI cuGraphExecDestroy(CUgraphExec hGraphExec) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  std::vector<std::pair<CUhostFn, void*>> pending_destroy;
  {  // beside a recording it is refused and ends it, before the handle is looked at (gpuq job 2577)
    RuntimeState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    const cudaError_t refused = check_capture_global_sync_locked(s);
    if (refused != cudaSuccess) return rt_to_cu(refused);
    if (!graph_exec_destroy_locked(s, hGraphExec, pending_destroy)) return CUDA_ERROR_INVALID_VALUE;
  }
  run_pending_destroys(pending_destroy);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphDebugDotPrint(CUgraph hGraph, const char* path, unsigned int flags) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  (void)flags;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  return rt_to_cu(graph_dot_print_locked(s, hGraph, path));
}

CUresult CUDAAPI cuUserObjectCreate(CUuserObject* object_out, void* ptr, CUhostFn destroy, unsigned int initialRefcount,
                                    unsigned int flags) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!object_out || !destroy || initialRefcount == 0 || flags != CU_USER_OBJECT_NO_DESTRUCTOR_SYNC) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const auto object = reinterpret_cast<CUuserObject>(static_cast<uintptr_t>(s.next_uo_handle));
  s.next_uo_handle += 8u;
  s.user_objects.emplace(object, UserObjectRecord{ptr, destroy, static_cast<int64_t>(initialRefcount), flags});
  *object_out = object;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuUserObjectRetain(CUuserObject object, unsigned int count) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!object || count == 0 || count > INT32_MAX) return CUDA_ERROR_INVALID_VALUE;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const auto user = s.user_objects.find(object);
  if (user == s.user_objects.end()) return CUDA_ERROR_INVALID_VALUE;
  user->second.refcount += count;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuUserObjectRelease(CUuserObject object, unsigned int count) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!object || count == 0 || count > INT32_MAX) return CUDA_ERROR_INVALID_VALUE;
  PendingDestroys pending;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (s.user_objects.find(object) == s.user_objects.end()) return CUDA_ERROR_INVALID_VALUE;
  uo_collect_release_locked(s, object, count, pending.calls);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphRetainUserObject(CUgraph graph, CUuserObject object, unsigned int count, unsigned int flags) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!graph || !object || count == 0 || count > INT32_MAX || (flags != 0 && flags != CU_GRAPH_USER_OBJECT_MOVE)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const auto owner = s.graphs.find(graph);
  const auto user = s.user_objects.find(object);
  if (owner == s.graphs.end() || user == s.user_objects.end()) return CUDA_ERROR_INVALID_VALUE;
  if (flags == 0) user->second.refcount += count;
  owner->second.retained_uos[object] += count;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphReleaseUserObject(CUgraph graph, CUuserObject object, unsigned int count) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!graph || !object || count == 0 || count > INT32_MAX) return CUDA_ERROR_INVALID_VALUE;
  PendingDestroys pending;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const auto owner = s.graphs.find(graph);
  if (owner == s.graphs.end() || s.user_objects.find(object) == s.user_objects.end()) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  int64_t& held = owner->second.retained_uos[object];
  held -= count;
  if (held == 0) owner->second.retained_uos.erase(object);
  uo_collect_release_locked(s, object, count, pending.calls);
  return CUDA_SUCCESS;
}

}  // extern "C"

namespace {

static_assert(sizeof(struct cudaExternalSemaphoreSignalParams) == sizeof(CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS),
              "ext sem signal params ABI match");
static_assert(sizeof(struct cudaExternalSemaphoreWaitParams) == sizeof(CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS),
              "ext sem wait params ABI match");
static_assert(sizeof(cudaDevResource) == sizeof(CUdevResource) && sizeof(cudaDevResource) == 144u,
              "dev resource ABI match");
static_assert(sizeof(cudaDevSmResourceGroupParams) == sizeof(CU_DEV_SM_RESOURCE_GROUP_PARAMS),
              "dev sm group params ABI match");

static constexpr uint64_t kPoolPtrMagic = 0x504F4F4C50545231ull;
static constexpr uint64_t kIpcMemMagic = 0x4950434D454D3031ull;
static constexpr uint64_t kIpcEvtMagic = 0x4950434556543031ull;

struct PoolPtrExportPayload {
  uint64_t magic;
  uintptr_t origin_pool;
  uintptr_t ptr;
  size_t size;
};
static_assert(sizeof(PoolPtrExportPayload) <= 64u, "pool export payload fits");

struct IpcMemPayload {
  uint64_t magic;
  uint64_t pid;
  uintptr_t base;
  size_t offset;
  size_t size;
};
static_assert(sizeof(IpcMemPayload) <= CUDA_IPC_HANDLE_SIZE, "ipc mem payload fits");

struct IpcEvtPayload {
  uint64_t magic;
  uint64_t pid;
  uintptr_t event_handle;
};
static_assert(sizeof(IpcEvtPayload) <= CUDA_IPC_HANDLE_SIZE, "ipc evt payload fits");

static bool reserved_is_zero(const unsigned int* r, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    if (r[i] != 0u) return false;
  }
  return true;
}

static GreenCtxRecord& ensure_primary_exec_ctx_locked(RuntimeState& s) {
  ContextRecord& pc = s.ensure_primary_locked();
  const CUgreenCtx ph = s.primary_green_handle();
  auto it = s.green_ctxs.find(ph);
  if (it == s.green_ctxs.end()) {
    GreenCtxRecord g;
    g.id = pc.ctx_id;
    g.device = 0;
    g.sm_count = 48u;
    g.flags = 0u;
    g.is_primary = true;
    g.alias_ctx = s.primary_ctx_handle();
    it = s.green_ctxs.emplace(ph, g).first;
  }
  return it->second;
}

static CUresult fill_sm_dev_resource(CUdevResource* resource, CUdevResourceType type, unsigned int sm_count,
                                     bool root_device) {
  if (!resource) return CUDA_ERROR_INVALID_VALUE;
  if (type != CU_DEV_RESOURCE_TYPE_SM) return CUDA_ERROR_INVALID_RESOURCE_TYPE;
  memset(resource, 0, sizeof(*resource));
  resource->type = CU_DEV_RESOURCE_TYPE_SM;
  resource->sm.smCount = sm_count;
  resource->sm.minSmPartitionSize = root_device ? 8u : 0u;
  resource->sm.smCoscheduledAlignment = root_device ? 8u : 0u;
  resource->sm.flags = 0u;
  resource->sm.localityDomainId = 0u;
  resource->nextResource = nullptr;
  return CUDA_SUCCESS;
}

static CUresult dev_sm_split_by_count_impl(CUdevResource* result, unsigned int* nbGroups, const CUdevResource* input,
                                           CUdevResource* remainder, unsigned int flags, unsigned int minCount) {
  if (!nbGroups || !input) return CUDA_ERROR_INVALID_VALUE;
  if (input->type != CU_DEV_RESOURCE_TYPE_SM || input->sm.smCount == 0u) return CUDA_ERROR_INVALID_VALUE;
  const unsigned int valid_flags =
      CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING | CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE;
  if ((flags & ~valid_flags) != 0u) return CUDA_ERROR_INVALID_VALUE;
  if (minCount == 0u) return CUDA_ERROR_INVALID_VALUE;
  if (minCount > input->sm.smCount) {
    if (!result) *nbGroups = 0u;
    return CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION;
  }
  unsigned int part_sm = 0u;
  unsigned int max_groups = 0u;
  if ((flags & CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING) != 0u) {
    part_sm = ((minCount + 1u) / 2u) * 2u;
    if (part_sm > input->sm.smCount) {
      if (!result) *nbGroups = 0u;
      return CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION;
    }
    max_groups = input->sm.smCount / part_sm;
  } else {
    part_sm = ((minCount + 7u) / 8u) * 8u;
    if (part_sm > input->sm.smCount) {
      if (!result) *nbGroups = 0u;
      return CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION;
    }
    /* GB10 sm_121 measured: 48 SMs split with minCount<=8 yields 4 coscheduled 8-SM partitions + 16 remainder. */
    max_groups = (part_sm == 8u && input->sm.smCount == 48u) ? 4u : (input->sm.smCount / part_sm);
  }
  if (!result) {
    *nbGroups = max_groups;
    return CUDA_SUCCESS;
  }
  const unsigned int actual = (*nbGroups < max_groups) ? *nbGroups : max_groups;
  if (actual == 0u) return CUDA_ERROR_INVALID_VALUE;
  for (unsigned int i = 0; i < actual; ++i) {
    (void)fill_sm_dev_resource(&result[i], CU_DEV_RESOURCE_TYPE_SM, part_sm, false);
  }
  *nbGroups = actual;
  if (remainder) {
    const unsigned int rem_sm = input->sm.smCount - actual * part_sm;
    memset(remainder, 0, sizeof(*remainder));
    if (rem_sm > 0u) {
      (void)fill_sm_dev_resource(remainder, CU_DEV_RESOURCE_TYPE_SM, rem_sm, false);
    } else {
      remainder->type = CU_DEV_RESOURCE_TYPE_INVALID;
    }
  }
  return CUDA_SUCCESS;
}

static CUresult dev_sm_split_impl(CUdevResource* result, unsigned int nbGroups, const CUdevResource* input,
                                  CUdevResource* remainder, unsigned int flags,
                                  CU_DEV_SM_RESOURCE_GROUP_PARAMS* groupParams) {
  if (!result || !input || !groupParams || nbGroups == 0u || flags != 0u) return CUDA_ERROR_INVALID_VALUE;
  if (input->type != CU_DEV_RESOURCE_TYPE_SM || input->sm.smCount == 0u) return CUDA_ERROR_INVALID_VALUE;
  unsigned int total = 0u;
  std::vector<unsigned int> sizes(nbGroups, 0u);
  for (unsigned int i = 0; i < nbGroups; ++i) {
    if (groupParams[i].smCount == 0u) return CUDA_ERROR_INVALID_VALUE;
    const unsigned int align =
        (groupParams[i].coscheduledSmCount > 0u)
            ? groupParams[i].coscheduledSmCount
            : (((groupParams[i].flags & CU_DEV_SM_RESOURCE_GROUP_BACKFILL) != 0u) ? 2u : 8u);
    const unsigned int rounded = ((groupParams[i].smCount + align - 1u) / align) * align;
    if (total + rounded > input->sm.smCount) return CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION;
    sizes[i] = rounded;
    total += rounded;
  }
  for (unsigned int i = 0; i < nbGroups; ++i) {
    (void)fill_sm_dev_resource(&result[i], CU_DEV_RESOURCE_TYPE_SM, sizes[i], false);
    result[i].sm.flags = groupParams[i].flags;
    result[i].sm.localityDomainId = groupParams[i].localityDomainId;
  }
  if (remainder) {
    const unsigned int rem_sm = input->sm.smCount - total;
    memset(remainder, 0, sizeof(*remainder));
    if (rem_sm > 0u) {
      (void)fill_sm_dev_resource(remainder, CU_DEV_RESOURCE_TYPE_SM, rem_sm, false);
    } else {
      remainder->type = CU_DEV_RESOURCE_TYPE_INVALID;
    }
  }
  return CUDA_SUCCESS;
}

static cudaError_t exec_ext_sem_signal_locked(RuntimeState& s, const CUexternalSemaphore* sems,
                                              const CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS* params,
                                              unsigned int count) {
  if (count == 0u) return cudaSuccess;
  if (!sems) return cudaErrorInvalidValue;
  for (unsigned int i = 0; i < count; ++i) {
    auto it = s.ext_sems.find(sems[i]);
    if (it == s.ext_sems.end()) return cudaErrorInvalidResourceHandle;
    auto sit = s.ext_sem_states.find(it->second.inode_key);
    if (sit == s.ext_sem_states.end()) return cudaErrorInvalidResourceHandle;
    if (params && (params[i].flags != 0u || !reserved_is_zero(params[i].reserved, 16u))) return cudaErrorInvalidValue;
    if (it->second.type == CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD) {
      if (!params) return cudaErrorInvalidValue;
      if (params[i].params.fence.value > sit->second.value) sit->second.value = params[i].params.fence.value;
    } else {
      sit->second.value = 1ull;
    }
  }
  return cudaSuccess;
}

static cudaError_t exec_ext_sem_wait_locked(RuntimeState& s, const CUexternalSemaphore* sems,
                                            const CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS* params,
                                            unsigned int count) {
  if (count == 0u) return cudaSuccess;
  if (!sems) return cudaErrorInvalidValue;
  for (unsigned int i = 0; i < count; ++i) {
    auto it = s.ext_sems.find(sems[i]);
    if (it == s.ext_sems.end()) return cudaErrorInvalidResourceHandle;
    auto sit = s.ext_sem_states.find(it->second.inode_key);
    if (sit == s.ext_sem_states.end()) return cudaErrorInvalidResourceHandle;
    if (params && (params[i].flags != 0u || !reserved_is_zero(params[i].reserved, 16u))) return cudaErrorInvalidValue;
    if (it->second.type == CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD) {
      if (!params) return cudaErrorInvalidValue;
      if (sit->second.value < params[i].params.fence.value) return cudaErrorTimeout;
    } else {
      if (sit->second.value == 0ull) return cudaErrorTimeout;
      sit->second.value = 0ull;
    }
  }
  return cudaSuccess;
}

static CUresult coredump_get_attr_impl(const CoredumpConfig& cfg, CUcoredumpSettings attrib, void* value, size_t* size) {
  if (!value || !size) return CUDA_ERROR_INVALID_VALUE;
  switch (attrib) {
    case CU_COREDUMP_ENABLE_ON_EXCEPTION:
    case CU_COREDUMP_TRIGGER_HOST:
    case CU_COREDUMP_LIGHTWEIGHT:
    case CU_COREDUMP_ENABLE_USER_TRIGGER: {
      if (*size != sizeof(bool)) return CUDA_ERROR_INVALID_VALUE;
      bool b = false;
      if (attrib == CU_COREDUMP_ENABLE_ON_EXCEPTION) b = cfg.enable_on_exception;
      else if (attrib == CU_COREDUMP_TRIGGER_HOST) b = cfg.trigger_host;
      else if (attrib == CU_COREDUMP_LIGHTWEIGHT) b = cfg.lightweight;
      else b = cfg.enable_user_trigger;
      memcpy(value, &b, sizeof(bool));
      return CUDA_SUCCESS;
    }
    case CU_COREDUMP_FILE:
    case CU_COREDUMP_PIPE: {
      if (*size == 0u) return CUDA_ERROR_INVALID_VALUE;
      const std::string& str = (attrib == CU_COREDUMP_FILE) ? cfg.file : cfg.pipe;
      if (*size < str.size() + 1u) {
        *size = str.size() + 1u;
        return CUDA_ERROR_INVALID_VALUE;
      }
      memcpy(value, str.c_str(), str.size() + 1u);
      return CUDA_SUCCESS;
    }
    case CU_COREDUMP_GENERATION_FLAGS: {
      if (*size != sizeof(uint32_t)) return CUDA_ERROR_INVALID_VALUE;
      memcpy(value, &cfg.generation_flags, sizeof(uint32_t));
      return CUDA_SUCCESS;
    }
    default:
      return CUDA_ERROR_INVALID_VALUE;
  }
}

static CUresult coredump_set_attr_impl(CoredumpConfig& cfg, CUcoredumpSettings attrib, void* value, size_t* size) {
  if (!value || !size) return CUDA_ERROR_INVALID_VALUE;
  switch (attrib) {
    case CU_COREDUMP_ENABLE_ON_EXCEPTION:
    case CU_COREDUMP_TRIGGER_HOST:
    case CU_COREDUMP_LIGHTWEIGHT:
    case CU_COREDUMP_ENABLE_USER_TRIGGER: {
      if (*size != sizeof(bool)) return CUDA_ERROR_INVALID_VALUE;
      bool b = false;
      memcpy(&b, value, sizeof(bool));
      if (attrib == CU_COREDUMP_ENABLE_ON_EXCEPTION) cfg.enable_on_exception = b;
      else if (attrib == CU_COREDUMP_TRIGGER_HOST) cfg.trigger_host = b;
      else if (attrib == CU_COREDUMP_LIGHTWEIGHT) cfg.lightweight = b;
      else cfg.enable_user_trigger = b;
      return CUDA_SUCCESS;
    }
    case CU_COREDUMP_FILE:
    case CU_COREDUMP_PIPE: {
      if (*size == 0u) return CUDA_ERROR_INVALID_VALUE;
      const char* sptr = static_cast<const char*>(value);
      const size_t n = strnlen(sptr, *size);
      std::string str(sptr, n);
      if (attrib == CU_COREDUMP_FILE) cfg.file = str;
      else cfg.pipe = str;
      return CUDA_SUCCESS;
    }
    case CU_COREDUMP_GENERATION_FLAGS: {
      if (*size != sizeof(uint32_t)) return CUDA_ERROR_INVALID_VALUE;
      memcpy(&cfg.generation_flags, value, sizeof(uint32_t));
      return CUDA_SUCCESS;
    }
    default:
      return CUDA_ERROR_INVALID_VALUE;
  }
}

}  // namespace

extern "C" {

/* ---- Runtime Shareable MemPool Handles & IPC ---------------------------------------------- */

cudaError_t CUDARTAPI cudaMemPoolExportToShareableHandle(void* shareableHandle, cudaMemPool_t memPool,
                                                         enum cudaMemAllocationHandleType handleType,
                                                         unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!shareableHandle || !memPool || flags != 0u) return rt_ret(cudaErrorInvalidValue);
  if (handleType != cudaMemHandleTypePosixFileDescriptor) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto it = s.mempools.find(memPool);
  if (it == s.mempools.end() || it->second.is_imported || it->second.shareable_fd < 0) {
    return rt_ret(cudaErrorInvalidValue);
  }
  const int dfd = dup(it->second.shareable_fd);
  if (dfd < 0) return rt_ret(cudaErrorOperatingSystem);
  *static_cast<int*>(shareableHandle) = dfd;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemPoolImportFromShareableHandle(cudaMemPool_t* memPool, void* shareableHandle,
                                                           enum cudaMemAllocationHandleType handleType,
                                                           unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!memPool || flags != 0u) return rt_ret(cudaErrorInvalidValue);
  if (handleType != cudaMemHandleTypePosixFileDescriptor) return rt_ret(cudaErrorInvalidValue);
  const int fd = static_cast<int>(reinterpret_cast<intptr_t>(shareableHandle));
  std::pair<uint64_t, uint64_t> ikey;
  if (!fd_inode_key(fd, &ikey)) return rt_ret(cudaErrorUnknown);  /* GB10 measured: 999 on invalid fd */
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto mit = s.mempool_inodes.find(ikey);
  if (mit == s.mempool_inodes.end()) return rt_ret(cudaErrorUnknown);
  auto pit = s.mempools.find(mit->second);
  if (pit == s.mempools.end()) return rt_ret(cudaErrorUnknown);
  const CUmemoryPool h = reinterpret_cast<CUmemoryPool>(static_cast<uintptr_t>(s.next_pool_handle));
  s.next_pool_handle += 8u;
  MemPoolRecord rec;
  rec.is_default = false;
  rec.is_imported = true;
  rec.origin_pool = mit->second;
  rec.alloc_type = pit->second.alloc_type;
  rec.handle_types = pit->second.handle_types;
  rec.location = pit->second.location;
  rec.dev0_access = pit->second.dev0_access;
  s.mempools.emplace(h, rec);
  *memPool = h;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemPoolExportPointer(struct cudaMemPoolPtrExportData* exportData, void* ptr) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!exportData || !ptr) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto ait = s.allocs.find(reinterpret_cast<uintptr_t>(ptr));
  if (ait == s.allocs.end() || !ait->second.pool || ait->second.is_imported_pool_alias) {
    return rt_ret(cudaErrorInvalidValue);
  }
  PoolPtrExportPayload pl;
  pl.magic = kPoolPtrMagic;
  pl.origin_pool = reinterpret_cast<uintptr_t>(ait->second.pool);
  pl.ptr = reinterpret_cast<uintptr_t>(ait->second.ptr);
  pl.size = ait->second.size;
  memset(exportData->reserved, 0, sizeof(exportData->reserved));
  memcpy(exportData->reserved, &pl, sizeof(pl));
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemPoolImportPointer(void** ptr, cudaMemPool_t memPool,
                                               struct cudaMemPoolPtrExportData* exportData) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!ptr || !memPool || !exportData) return rt_ret(cudaErrorInvalidValue);
  PoolPtrExportPayload pl;
  memcpy(&pl, exportData->reserved, sizeof(pl));
  if (pl.magic != kPoolPtrMagic || pl.ptr == 0 || pl.size == 0) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto pit = s.mempools.find(memPool);
  if (pit == s.mempools.end()) return rt_ret(cudaErrorInvalidValue);
  const CUmemoryPool expected_origin = pit->second.is_imported ? pit->second.origin_pool : memPool;
  if (reinterpret_cast<uintptr_t>(expected_origin) != pl.origin_pool) return rt_ret(cudaErrorInvalidValue);
  auto ait = s.allocs.find(pl.ptr);
  if (ait == s.allocs.end() || !ait->second.is_mmap || ait->second.mmap_fd < 0) return rt_ret(cudaErrorInvalidValue);
  void* alias = mmap(nullptr, ait->second.mmap_len, PROT_READ | PROT_WRITE, MAP_SHARED, ait->second.mmap_fd, 0);
  if (alias == MAP_FAILED) return rt_ret(cudaErrorMemoryAllocation);
  AllocRecord rec;
  rec.ptr = alias;
  rec.size = ait->second.size;
  rec.kind = ait->second.kind;
  rec.device = ait->second.device;
  rec.buffer_id = s.next_buffer_id++;
  rec.ctx = g_tls.ctx_stack.back();
  rec.pool = memPool;
  rec.is_mmap = true;
  rec.mmap_base = alias;
  rec.mmap_len = ait->second.mmap_len;
  rec.mmap_fd = -1;
  rec.owns_fd = false;
  rec.is_imported_pool_alias = true;
  s.allocs.emplace(reinterpret_cast<uintptr_t>(alias), rec);
  *ptr = alias;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaIpcGetEventHandle(cudaIpcEventHandle_t* handle, cudaEvent_t event) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!handle) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto it = event ? s.events.find(event) : s.events.end();
  if (it == s.events.end() || (it->second.flags & cudaEventInterprocess) == 0u) {
    return rt_ret(cudaErrorInvalidResourceHandle);  /* GB10 measured: 400 on non-interprocess event */
  }
  IpcEvtPayload pl;
  pl.magic = kIpcEvtMagic;
  pl.pid = static_cast<uint64_t>(getpid());
  pl.event_handle = reinterpret_cast<uintptr_t>(event);
  memset(handle->reserved, 0, sizeof(handle->reserved));
  memcpy(handle->reserved, &pl, sizeof(pl));
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaIpcOpenEventHandle(cudaEvent_t* event, cudaIpcEventHandle_t handle) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!event) return rt_ret(cudaErrorInvalidValue);
  IpcEvtPayload pl;
  memcpy(&pl, handle.reserved, sizeof(pl));
  if (pl.magic != kIpcEvtMagic || pl.event_handle == 0) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (pl.pid == static_cast<uint64_t>(getpid())) {
    return rt_ret(cudaErrorDeviceUninitialized);  /* GB10 measured: 201 in same process */
  }
  return rt_ret(cudaErrorInvalidValue);
}

cudaError_t CUDARTAPI cudaIpcGetMemHandle(cudaIpcMemHandle_t* handle, void* devPtr) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!handle || !devPtr) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  const uintptr_t addr = reinterpret_cast<uintptr_t>(devPtr);
  const AllocRecord* rec = s.find_alloc_locked(addr);
  if (!rec || rec->kind != AllocKind::Device) return rt_ret(cudaErrorInvalidValue);
  IpcMemPayload pl;
  pl.magic = kIpcMemMagic;
  pl.pid = static_cast<uint64_t>(getpid());
  pl.base = reinterpret_cast<uintptr_t>(rec->ptr);
  pl.offset = addr - pl.base;
  pl.size = rec->size;
  memset(handle->reserved, 0, sizeof(handle->reserved));
  memcpy(handle->reserved, &pl, sizeof(pl));
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaIpcOpenMemHandle(void** devPtr, cudaIpcMemHandle_t handle, unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!devPtr || flags != cudaIpcMemLazyEnablePeerAccess) return rt_ret(cudaErrorInvalidValue);
  IpcMemPayload pl;
  memcpy(&pl, handle.reserved, sizeof(pl));
  if (pl.magic != kIpcMemMagic || pl.base == 0 || pl.size == 0) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (pl.pid == static_cast<uint64_t>(getpid())) {
    return rt_ret(cudaErrorDeviceUninitialized);  /* GB10 measured: 201 in same process */
  }
  return rt_ret(cudaErrorInvalidValue);
}

cudaError_t CUDARTAPI cudaIpcCloseMemHandle(void* devPtr) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!devPtr) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  return rt_ret(cudaErrorInvalidValue);  /* GB10 measured: 1 on non-IPC pointer */
}

/* ---- Runtime Green Contexts, Execution Contexts & Device Resources ------------------------ */

cudaError_t CUDARTAPI cudaDeviceGetDevResource(int device, cudaDevResource* resource, enum cudaDevResourceType type) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (device < 0 || device >= kDeviceCount) return rt_ret(cudaErrorInvalidDevice);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  return rt_ret(static_cast<cudaError_t>(static_cast<int>(
      fill_sm_dev_resource(reinterpret_cast<CUdevResource*>(resource),
                           static_cast<CUdevResourceType>(static_cast<int>(type)), 48u, true))));
}

cudaError_t CUDARTAPI cudaDevSmResourceSplitByCount(cudaDevResource* result, unsigned int* nbGroups,
                                                    const cudaDevResource* input, cudaDevResource* remaining,
                                                    unsigned int flags, unsigned int minCount) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  return rt_ret(static_cast<cudaError_t>(static_cast<int>(
      dev_sm_split_by_count_impl(reinterpret_cast<CUdevResource*>(result), nbGroups,
                                 reinterpret_cast<const CUdevResource*>(input),
                                 reinterpret_cast<CUdevResource*>(remaining), flags, minCount))));
}

cudaError_t CUDARTAPI cudaDevSmResourceSplit(cudaDevResource* result, unsigned int nbGroups,
                                             const cudaDevResource* input, cudaDevResource* remainder,
                                             unsigned int flags, cudaDevSmResourceGroupParams* groupParams) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  return rt_ret(static_cast<cudaError_t>(static_cast<int>(
      dev_sm_split_impl(reinterpret_cast<CUdevResource*>(result), nbGroups,
                        reinterpret_cast<const CUdevResource*>(input),
                        reinterpret_cast<CUdevResource*>(remainder), flags,
                        reinterpret_cast<CU_DEV_SM_RESOURCE_GROUP_PARAMS*>(groupParams)))));
}

cudaError_t CUDARTAPI cudaDevResourceGenerateDesc(cudaDevResourceDesc_t* phDesc, cudaDevResource* resources,
                                                  unsigned int nbResources) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!phDesc || !resources || nbResources == 0u) return rt_ret(cudaErrorInvalidValue);
  for (unsigned int i = 0; i < nbResources; ++i) {
    if (resources[i].type != cudaDevResourceTypeSm || resources[i].sm.smCount == 0u) {
      return rt_ret(cudaErrorInvalidValue);
    }
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  const CUdevResourceDesc h = reinterpret_cast<CUdevResourceDesc>(static_cast<uintptr_t>(s.next_desc_handle));
  s.next_desc_handle += 8u;
  DevResourceDescRecord rec;
  memcpy(&rec.sm_res, &resources[0], sizeof(rec.sm_res));
  s.dev_res_descs.emplace(h, rec);
  *phDesc = h;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGreenCtxCreate(cudaExecutionContext_t* phCtx, cudaDevResourceDesc_t desc, int device,
                                         unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!phCtx || !desc || flags != 0u) return rt_ret(cudaErrorInvalidValue);
  if (device < 0 || device >= kDeviceCount) return rt_ret(cudaErrorInvalidDevice);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  (void)ensure_primary_exec_ctx_locked(s);
  auto dit = s.dev_res_descs.find(desc);
  if (dit == s.dev_res_descs.end()) return rt_ret(cudaErrorInvalidValue);
  const CUgreenCtx gh = reinterpret_cast<CUgreenCtx>(static_cast<uintptr_t>(s.next_green_ctx_handle));
  s.next_green_ctx_handle += 8u;
  const CUcontext ch = reinterpret_cast<CUcontext>(static_cast<uintptr_t>(s.next_ctx_handle));
  s.next_ctx_handle += 8u;
  const uint64_t gid = s.next_ctx_id++;
  GreenCtxRecord grec;
  grec.id = gid;
  grec.device = device;
  grec.sm_count = dit->second.sm_res.sm.smCount;
  grec.flags = flags;
  grec.is_primary = false;
  grec.alias_ctx = ch;
  ContextRecord crec;
  crec.dev = device;
  crec.flags = 0u;
  crec.is_primary = false;
  crec.ctx_id = gid;
  crec.from_green_ctx = gh;
  crec.sm_count = grec.sm_count;
  init_default_limits(crec.limits);
  s.green_ctxs.emplace(gh, grec);
  s.contexts.emplace(ch, crec);
  *phCtx = reinterpret_cast<cudaExecutionContext_t>(gh);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceGetExecutionCtx(cudaExecutionContext_t* ctx, int device) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!ctx) return rt_ret(cudaErrorInvalidValue);
  if (device < 0 || device >= kDeviceCount) return rt_ret(cudaErrorInvalidDevice);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  (void)ensure_primary_exec_ctx_locked(s);
  *ctx = reinterpret_cast<cudaExecutionContext_t>(s.primary_green_handle());
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaExecutionCtxDestroy(cudaExecutionContext_t ctx) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!ctx) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  const CUgreenCtx gh = reinterpret_cast<CUgreenCtx>(ctx);
  auto it = s.green_ctxs.find(gh);
  if (it == s.green_ctxs.end() || it->second.is_primary) {
    return rt_ret(cudaErrorInvalidValue);  /* GB10 measured: 1 on primary ctx destroy */
  }
  if (it->second.alias_ctx) s.contexts.erase(it->second.alias_ctx);
  s.green_ctxs.erase(it);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaExecutionCtxGetDevice(int* device, cudaExecutionContext_t ctx) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!device || !ctx) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto it = s.green_ctxs.find(reinterpret_cast<CUgreenCtx>(ctx));
  if (it == s.green_ctxs.end()) return rt_ret(cudaErrorInvalidValue);
  *device = it->second.device;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaExecutionCtxGetDevResource(cudaExecutionContext_t ctx, cudaDevResource* resource,
                                                     enum cudaDevResourceType type) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!ctx || !resource) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto it = s.green_ctxs.find(reinterpret_cast<CUgreenCtx>(ctx));
  if (it == s.green_ctxs.end()) return rt_ret(cudaErrorInvalidValue);
  return rt_ret(static_cast<cudaError_t>(static_cast<int>(
      fill_sm_dev_resource(reinterpret_cast<CUdevResource*>(resource),
                           static_cast<CUdevResourceType>(static_cast<int>(type)), it->second.sm_count,
                           it->second.is_primary))));
}

cudaError_t CUDARTAPI cudaExecutionCtxGetId(cudaExecutionContext_t ctx, unsigned long long* ctxId) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!ctx || !ctxId) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto it = s.green_ctxs.find(reinterpret_cast<CUgreenCtx>(ctx));
  if (it == s.green_ctxs.end()) return rt_ret(cudaErrorInvalidValue);
  *ctxId = static_cast<unsigned long long>(it->second.id);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaExecutionCtxSynchronize(cudaExecutionContext_t ctx) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!ctx) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (s.green_ctxs.find(reinterpret_cast<CUgreenCtx>(ctx)) == s.green_ctxs.end()) {
    return rt_ret(cudaErrorInvalidValue);
  }
  return rt_ret(check_capture_global_sync_locked(s));
}

cudaError_t CUDARTAPI cudaExecutionCtxRecordEvent(cudaExecutionContext_t ctx, cudaEvent_t event) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!ctx || !event) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (s.green_ctxs.find(reinterpret_cast<CUgreenCtx>(ctx)) == s.green_ctxs.end()) {
    return rt_ret(cudaErrorInvalidValue);
  }
  auto eit = s.events.find(event);
  if (eit == s.events.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  set_event_recording(eit->second);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaExecutionCtxWaitEvent(cudaExecutionContext_t ctx, cudaEvent_t event) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!ctx || !event) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (s.green_ctxs.find(reinterpret_cast<CUgreenCtx>(ctx)) == s.green_ctxs.end()) {
    return rt_ret(cudaErrorInvalidValue);
  }
  if (s.events.find(event) == s.events.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaExecutionCtxStreamCreate(cudaStream_t* phStream, cudaExecutionContext_t ctx,
                                                   unsigned int flags, int priority) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!phStream || !ctx) return rt_ret(cudaErrorInvalidValue);
  if ((flags & ~cudaStreamNonBlocking) != 0u) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  const CUgreenCtx gh = reinterpret_cast<CUgreenCtx>(ctx);
  auto it = s.green_ctxs.find(gh);
  if (it == s.green_ctxs.end()) return rt_ret(cudaErrorInvalidValue);
  const CUstream sh = reinterpret_cast<CUstream>(static_cast<uintptr_t>(s.next_stream_handle));
  s.next_stream_handle += 8u;
  StreamRecord sr;
  sr.id = s.next_stream_id++;
  sr.flags = flags;
  sr.priority = clamp_priority(priority);
  sr.device = it->second.device;
  sr.ctx = s.primary_ctx_handle();
  sr.green_ctx = it->second.is_primary ? nullptr : gh;
  s.streams.emplace(sh, sr);
  *phStream = sh;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamGetDevResource(cudaStream_t hStream, cudaDevResource* resource,
                                               enum cudaDevResourceType type) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!resource) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(hStream)) return rt_ret(cudaErrorInvalidResourceHandle);
  unsigned int sm_count = 48u;
  bool is_root = true;
  auto sit = s.streams.find(hStream);
  if (sit != s.streams.end() && sit->second.green_ctx) {
    auto git = s.green_ctxs.find(sit->second.green_ctx);
    if (git != s.green_ctxs.end()) {
      sm_count = git->second.sm_count;
      is_root = git->second.is_primary;
    }
  }
  return rt_ret(static_cast<cudaError_t>(static_cast<int>(
      fill_sm_dev_resource(reinterpret_cast<CUdevResource*>(resource),
                           static_cast<CUdevResourceType>(static_cast<int>(type)), sm_count, is_root))));
}

/* ---- Runtime Stream Recapture & Graph Conditional Handles --------------------------------- */

cudaError_t CUDARTAPI cudaStreamBeginRecaptureToGraph(cudaStream_t stream, enum cudaStreamCaptureMode mode,
                                                      cudaGraph_t graph,
                                                      struct cudaGraphRecaptureCallbackData* callbackData) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!graph) return rt_ret(cudaErrorInvalidValue);
  if (mode != cudaStreamCaptureModeGlobal && mode != cudaStreamCaptureModeThreadLocal &&
      mode != cudaStreamCaptureModeRelaxed) {
    return rt_ret(cudaErrorInvalidValue);
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (stream == nullptr || stream == cudaStreamLegacy) return rt_ret(cudaErrorStreamCaptureUnsupported);
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  if (s.graphs.find(graph) == s.graphs.end()) return rt_ret(cudaErrorInvalidValue);
  auto sit = s.streams.find(stream);
  if (sit == s.streams.end()) return rt_ret(cudaErrorStreamCaptureUnsupported);
  if (sit->second.capture_status != cudaStreamCaptureStatusNone) return rt_ret(cudaErrorStreamCaptureUnsupported);
  sit->second.capture_status = cudaStreamCaptureStatusActive;
  sit->second.capture_id = s.next_capture_id++;
  sit->second.capture_graph = graph;
  sit->second.capture_origin = true;
  sit->second.capture_external_graph = true;
  sit->second.capture_is_recapture = true;
  sit->second.recapture_rt_cb = callbackData ? callbackData->callbackFunc : nullptr;
  sit->second.recapture_cu_cb = nullptr;
  sit->second.recapture_ud = callbackData ? callbackData->userData : nullptr;
  sit->second.capture_mode = mode;
  sit->second.capture_thread = &g_tls;
  sit->second.capture_deps.clear();
  sit->second.capture_edge_data.clear();
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphConditionalHandleCreate(cudaGraphConditionalHandle* pHandle_out, cudaGraph_t graph,
                                                       unsigned int defaultLaunchValue, unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!pHandle_out || !graph) return rt_ret(cudaErrorInvalidValue);
  if (flags != 0u && flags != static_cast<unsigned int>(cudaGraphCondAssignDefault)) {
    return rt_ret(cudaErrorInvalidValue);
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (s.graphs.find(graph) == s.graphs.end()) return rt_ret(cudaErrorInvalidValue);
  const cudaGraphConditionalHandle ch = s.next_cond_handle++;
  s.cond_handles.emplace(ch, ConditionalHandleRecord{graph, defaultLaunchValue, flags, defaultLaunchValue});
  *pHandle_out = ch;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphConditionalHandleCreate_v2(cudaGraphConditionalHandle* pHandle_out, cudaGraph_t graph,
                                                          cudaExecutionContext_t ctx, unsigned int defaultLaunchValue,
                                                          unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (ctx) {
    RuntimeState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    (void)s.ensure_rt_ctx_locked();
    if (s.green_ctxs.find(reinterpret_cast<CUgreenCtx>(ctx)) == s.green_ctxs.end()) {
      return rt_ret(cudaErrorInvalidValue);
    }
  }
  return cudaGraphConditionalHandleCreate(pHandle_out, graph, defaultLaunchValue, flags);
}

/* ---- Runtime External Memory, External Semaphores & Graph ExtSem Nodes -------------------- */

static inline CUexternalMemory to_cu_ext_mem(cudaExternalMemory_t m) {
  return reinterpret_cast<CUexternalMemory>(m);
}
static inline cudaExternalMemory_t to_rt_ext_mem(CUexternalMemory m) {
  return reinterpret_cast<cudaExternalMemory_t>(m);
}
static inline CUexternalSemaphore to_cu_ext_sem(cudaExternalSemaphore_t s) {
  return reinterpret_cast<CUexternalSemaphore>(s);
}
static inline cudaExternalSemaphore_t to_rt_ext_sem(CUexternalSemaphore s) {
  return reinterpret_cast<cudaExternalSemaphore_t>(s);
}

cudaError_t CUDARTAPI cudaImportExternalMemory(cudaExternalMemory_t* extMem_out,
                                               const struct cudaExternalMemoryHandleDesc* memHandleDesc) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!extMem_out || !memHandleDesc) return rt_ret(cudaErrorInvalidValue);
  if (memHandleDesc->size == 0u || !reserved_is_zero(memHandleDesc->reserved, 16u)) {
    return rt_ret(cudaErrorInvalidValue);
  }
  if ((memHandleDesc->flags & ~cudaExternalMemoryDedicated) != 0u) return rt_ret(cudaErrorInvalidValue);
  if (memHandleDesc->type != cudaExternalMemoryHandleTypeOpaqueFd) return rt_ret(cudaErrorNotSupported);
  if (memHandleDesc->handle.fd < 0) return rt_ret(cudaErrorUnknown);  /* GB10 measured: 999 on fd=-1 */
  struct stat st;
  if (fstat(memHandleDesc->handle.fd, &st) != 0) return rt_ret(cudaErrorUnknown);
  if (st.st_size < 0 || static_cast<unsigned long long>(st.st_size) < memHandleDesc->size) {
    return rt_ret(cudaErrorInvalidValue);
  }
  const int dfd = dup(memHandleDesc->handle.fd);
  if (dfd < 0) return rt_ret(cudaErrorOperatingSystem);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  const CUexternalMemory h = reinterpret_cast<CUexternalMemory>(static_cast<uintptr_t>(s.next_ext_mem_handle));
  s.next_ext_mem_handle += 8u;
  s.ext_mems.emplace(h, ExtMemRecord{dfd, static_cast<size_t>(memHandleDesc->size), memHandleDesc->flags});
  *extMem_out = to_rt_ext_mem(h);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDestroyExternalMemory(cudaExternalMemory_t extMem) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!extMem) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto it = s.ext_mems.find(to_cu_ext_mem(extMem));
  if (it == s.ext_mems.end()) return rt_ret(cudaErrorInvalidValue);
  if (it->second.fd >= 0) close(it->second.fd);
  s.ext_mems.erase(it);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaExternalMemoryGetMappedBuffer(void** devPtr, cudaExternalMemory_t extMem,
                                                        const struct cudaExternalMemoryBufferDesc* bufferDesc) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!devPtr || !extMem || !bufferDesc) return rt_ret(cudaErrorInvalidValue);
  if (bufferDesc->size == 0u || bufferDesc->flags != 0u || !reserved_is_zero(bufferDesc->reserved, 16u)) {
    return rt_ret(cudaErrorInvalidValue);
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto it = s.ext_mems.find(to_cu_ext_mem(extMem));
  if (it == s.ext_mems.end()) return rt_ret(cudaErrorInvalidValue);
  if (bufferDesc->offset > it->second.size || bufferDesc->size > it->second.size - bufferDesc->offset) {
    return rt_ret(cudaErrorInvalidValue);
  }
  const size_t ps = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  const size_t page = ps > 0u ? ps : 4096u;
  const off_t aligned_off = static_cast<off_t>((bufferDesc->offset / page) * page);
  const size_t sub_off = static_cast<size_t>(bufferDesc->offset - static_cast<unsigned long long>(aligned_off));
  const size_t map_len = sub_off + static_cast<size_t>(bufferDesc->size);
  void* base = mmap(nullptr, map_len, PROT_READ | PROT_WRITE, MAP_SHARED, it->second.fd, aligned_off);
  if (base == MAP_FAILED) return rt_ret(cudaErrorMemoryAllocation);
  void* view_ptr = static_cast<uint8_t*>(base) + sub_off;
  AllocRecord rec;
  rec.ptr = view_ptr;
  rec.size = static_cast<size_t>(bufferDesc->size);
  rec.kind = AllocKind::Device;
  rec.device = g_tls.current_device;
  rec.buffer_id = s.next_buffer_id++;
  rec.ctx = g_tls.ctx_stack.back();
  rec.is_mmap = true;
  rec.mmap_base = base;
  rec.mmap_len = map_len;
  rec.mmap_fd = -1;
  rec.owns_fd = false;
  rec.is_ext_mem_view = true;
  s.allocs.emplace(reinterpret_cast<uintptr_t>(view_ptr), rec);
  *devPtr = view_ptr;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaImportExternalSemaphore(cudaExternalSemaphore_t* extSem_out,
                                                  const struct cudaExternalSemaphoreHandleDesc* semHandleDesc) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!extSem_out || !semHandleDesc) return rt_ret(cudaErrorInvalidValue);
  if (semHandleDesc->flags != 0u || !reserved_is_zero(semHandleDesc->reserved, 16u)) {
    return rt_ret(cudaErrorInvalidValue);
  }
  const int type = static_cast<int>(semHandleDesc->type);
  if (type < cudaExternalSemaphoreHandleTypeOpaqueFd || type > cudaExternalSemaphoreHandleTypeTimelineSemaphoreWin32) {
    return rt_ret(cudaErrorInvalidValue);
  }
  if (type == cudaExternalSemaphoreHandleTypeTimelineSemaphoreFd && semHandleDesc->handle.fd == -1) {
    return rt_ret(cudaErrorInvalidValue);
  }
  if (semHandleDesc->type != cudaExternalSemaphoreHandleTypeOpaqueFd &&
      semHandleDesc->type != cudaExternalSemaphoreHandleTypeTimelineSemaphoreFd) {
    return rt_ret(cudaErrorNotSupported);
  }
  std::pair<uint64_t, uint64_t> ikey;
  if (!fd_inode_key(semHandleDesc->handle.fd, &ikey)) {
    return rt_ret(cudaErrorUnknown);  /* GB10 measured: 999 on fd=-1 */
  }
  const int dfd = dup(semHandleDesc->handle.fd);
  if (dfd < 0) return rt_ret(cudaErrorOperatingSystem);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  const CUexternalSemaphore h = reinterpret_cast<CUexternalSemaphore>(static_cast<uintptr_t>(s.next_ext_sem_handle));
  s.next_ext_sem_handle += 8u;
  const int stype = static_cast<int>(semHandleDesc->type);
  s.ext_sems.emplace(h, ExtSemRecord{dfd, stype, ikey});
  if (s.ext_sem_states.find(ikey) == s.ext_sem_states.end()) {
    s.ext_sem_states.emplace(ikey, ExtSemSharedState{stype, 0ull});
  }
  *extSem_out = to_rt_ext_sem(h);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDestroyExternalSemaphore(cudaExternalSemaphore_t extSem) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!extSem) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto it = s.ext_sems.find(to_cu_ext_sem(extSem));
  if (it == s.ext_sems.end()) return rt_ret(cudaErrorInvalidValue);
  if (it->second.fd >= 0) close(it->second.fd);
  s.ext_sems.erase(it);
  return cudaSuccess;
}

// The default stream waits for the streams that are not CU_STREAM_NON_BLOCKING. While one of them records, a call on it
// ends that recording. It stays an error until cuStreamEndCapture.
static cudaError_t check_capture_implicit_locked(RuntimeState& s, CUstream stream) {
  if (stream != nullptr && stream != CU_STREAM_LEGACY) return cudaSuccess;
  cudaError_t r = cudaSuccess;
  for (auto& kv : s.streams) {
    if (kv.second.capture_status == cudaStreamCaptureStatusNone || (kv.second.flags & CU_STREAM_NON_BLOCKING) != 0) continue;
    if (kv.second.capture_status == cudaStreamCaptureStatusActive) invalidate_capture_id_locked(s, kv.second.capture_id);
    r = cudaErrorStreamCaptureImplicit;
  }
  return r;
}

cudaError_t CUDARTAPI cudaSignalExternalSemaphoresAsync(const cudaExternalSemaphore_t* extSemArray,
                                                        const struct cudaExternalSemaphoreSignalParams* paramsArray,
                                                        unsigned int numExtSems, cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  const auto* cu_sems = reinterpret_cast<const CUexternalSemaphore*>(extSemArray);
  const auto* cu_params = reinterpret_cast<const CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS*>(paramsArray);
  cudaError_t cerr = check_capture_implicit_locked(s, stream);
  if (cerr != cudaSuccess) return rt_ret(cerr);
  StreamRecord* const cap = active_capture_stream_locked(s, stream, &cerr);
  if (cerr != cudaSuccess) return rt_ret(cerr);
  if (numExtSems == 0u || !extSemArray) return rt_ret(cudaErrorInvalidValue);
  if (cap) {
    GraphNodeRecord* nr = nullptr;
    const cudaError_t r = graph_create_node_locked(
        s, cap->capture_graph, cap->capture_deps.empty() ? nullptr : cap->capture_deps.data(),
        cap->capture_edge_data.empty() ? nullptr : cap->capture_edge_data.data(), cap->capture_deps.size(),
        CU_GRAPH_NODE_TYPE_EXT_SEMAS_SIGNAL, &nr);
    if (r != cudaSuccess) return rt_ret(r);
    nr->ext_sems.assign(cu_sems, cu_sems + numExtSems);
    if (cu_params) nr->ext_sem_signal_params.assign(cu_params, cu_params + numExtSems);
    else nr->ext_sem_signal_params.resize(numExtSems);
    capture_attach_node_locked(*cap, nr->handle);
    return cudaSuccess;
  }
  return rt_ret(exec_ext_sem_signal_locked(s, cu_sems, cu_params, numExtSems));
}

cudaError_t CUDARTAPI cudaWaitExternalSemaphoresAsync(const cudaExternalSemaphore_t* extSemArray,
                                                      const struct cudaExternalSemaphoreWaitParams* paramsArray,
                                                      unsigned int numExtSems, cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  const auto* cu_sems = reinterpret_cast<const CUexternalSemaphore*>(extSemArray);
  const auto* cu_params = reinterpret_cast<const CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS*>(paramsArray);
  cudaError_t cerr = check_capture_implicit_locked(s, stream);
  if (cerr != cudaSuccess) return rt_ret(cerr);
  StreamRecord* const cap = active_capture_stream_locked(s, stream, &cerr);
  if (cerr != cudaSuccess) return rt_ret(cerr);
  if (numExtSems == 0u || !extSemArray) return rt_ret(cudaErrorInvalidValue);
  if (cap) {
    GraphNodeRecord* nr = nullptr;
    const cudaError_t r = graph_create_node_locked(
        s, cap->capture_graph, cap->capture_deps.empty() ? nullptr : cap->capture_deps.data(),
        cap->capture_edge_data.empty() ? nullptr : cap->capture_edge_data.data(), cap->capture_deps.size(),
        CU_GRAPH_NODE_TYPE_EXT_SEMAS_WAIT, &nr);
    if (r != cudaSuccess) return rt_ret(r);
    nr->ext_sems.assign(cu_sems, cu_sems + numExtSems);
    if (cu_params) nr->ext_sem_wait_params.assign(cu_params, cu_params + numExtSems);
    else nr->ext_sem_wait_params.resize(numExtSems);
    capture_attach_node_locked(*cap, nr->handle);
    return cudaSuccess;
  }
  return rt_ret(exec_ext_sem_wait_locked(s, cu_sems, cu_params, numExtSems));
}

cudaError_t CUDARTAPI cudaGraphAddExternalSemaphoresSignalNode(
    cudaGraphNode_t* pGraphNode, cudaGraph_t graph, const cudaGraphNode_t* pDependencies, size_t numDependencies,
    const struct cudaExternalSemaphoreSignalNodeParams* nodeParams) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!pGraphNode || !nodeParams || (nodeParams->numExtSems != 0u && !nodeParams->extSemArray)) {
    return rt_ret(cudaErrorInvalidValue);
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  const auto* cu_sems = reinterpret_cast<const CUexternalSemaphore*>(nodeParams->extSemArray);
  for (unsigned int i = 0; i < nodeParams->numExtSems; ++i) {
    if (s.ext_sems.find(cu_sems[i]) == s.ext_sems.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  }
  GraphNodeRecord* nr = nullptr;
  const cudaError_t r = graph_create_node_locked(s, graph, pDependencies, nullptr, numDependencies,
                                                 CU_GRAPH_NODE_TYPE_EXT_SEMAS_SIGNAL, &nr);
  if (r != cudaSuccess) return rt_ret(r);
  nr->ext_sems.assign(cu_sems, cu_sems + nodeParams->numExtSems);
  if (nodeParams->paramsArray) {
    const auto* cp = reinterpret_cast<const CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS*>(nodeParams->paramsArray);
    nr->ext_sem_signal_params.assign(cp, cp + nodeParams->numExtSems);
  } else {
    nr->ext_sem_signal_params.resize(nodeParams->numExtSems);
  }
  *pGraphNode = nr->handle;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphExternalSemaphoresSignalNodeGetParams(
    cudaGraphNode_t hNode, struct cudaExternalSemaphoreSignalNodeParams* params_out) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!hNode || !params_out) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto nit = s.graph_nodes.find(hNode);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_EXT_SEMAS_SIGNAL) {
    return rt_ret(cudaErrorInvalidValue);
  }
  nit->second.ext_sems.reserve(1);  // the arrays are not null, also without semaphores
  nit->second.ext_sem_signal_params.reserve(1);
  params_out->extSemArray = reinterpret_cast<cudaExternalSemaphore_t*>(nit->second.ext_sems.data());
  params_out->paramsArray =
      reinterpret_cast<const struct cudaExternalSemaphoreSignalParams*>(nit->second.ext_sem_signal_params.data());
  params_out->numExtSems = static_cast<unsigned int>(nit->second.ext_sems.size());
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphExternalSemaphoresSignalNodeSetParams(
    cudaGraphNode_t hNode, const struct cudaExternalSemaphoreSignalNodeParams* nodeParams) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!hNode || !nodeParams || (nodeParams->numExtSems != 0u && !nodeParams->extSemArray)) {
    return rt_ret(cudaErrorInvalidValue);
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto nit = s.graph_nodes.find(hNode);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_EXT_SEMAS_SIGNAL) {
    return rt_ret(cudaErrorInvalidValue);
  }
  const auto* cu_sems = reinterpret_cast<const CUexternalSemaphore*>(nodeParams->extSemArray);
  for (unsigned int i = 0; i < nodeParams->numExtSems; ++i) {
    if (s.ext_sems.find(cu_sems[i]) == s.ext_sems.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  }
  nit->second.ext_sems.assign(cu_sems, cu_sems + nodeParams->numExtSems);
  if (nodeParams->paramsArray) {
    const auto* cp = reinterpret_cast<const CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS*>(nodeParams->paramsArray);
    nit->second.ext_sem_signal_params.assign(cp, cp + nodeParams->numExtSems);
  } else {
    nit->second.ext_sem_signal_params.assign(nodeParams->numExtSems, CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS{});
  }
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphExecExternalSemaphoresSignalNodeSetParams(
    cudaGraphExec_t hGraphExec, cudaGraphNode_t hNode,
    const struct cudaExternalSemaphoreSignalNodeParams* nodeParams) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!hGraphExec || !hNode || !nodeParams || (nodeParams->numExtSems != 0u && !nodeParams->extSemArray)) {
    return rt_ret(cudaErrorInvalidValue);
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto it = s.graph_execs.find(hGraphExec);
  if (it == s.graph_execs.end()) return rt_ret(cudaErrorInvalidValue);
  const CUgraphNode en = graph_exec_resolve_node_locked(it->second, hNode);
  if (!en) return rt_ret(cudaErrorInvalidValue);
  auto nit = s.graph_nodes.find(en);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_EXT_SEMAS_SIGNAL) {
    return rt_ret(cudaErrorInvalidValue);
  }
  const auto* cu_sems = reinterpret_cast<const CUexternalSemaphore*>(nodeParams->extSemArray);
  for (unsigned int i = 0; i < nodeParams->numExtSems; ++i) {
    if (s.ext_sems.find(cu_sems[i]) == s.ext_sems.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  }
  nit->second.ext_sems.assign(cu_sems, cu_sems + nodeParams->numExtSems);
  if (nodeParams->paramsArray) {
    const auto* cp = reinterpret_cast<const CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS*>(nodeParams->paramsArray);
    nit->second.ext_sem_signal_params.assign(cp, cp + nodeParams->numExtSems);
  } else {
    nit->second.ext_sem_signal_params.assign(nodeParams->numExtSems, CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS{});
  }
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphAddExternalSemaphoresWaitNode(
    cudaGraphNode_t* pGraphNode, cudaGraph_t graph, const cudaGraphNode_t* pDependencies, size_t numDependencies,
    const struct cudaExternalSemaphoreWaitNodeParams* nodeParams) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!pGraphNode || !nodeParams || (nodeParams->numExtSems != 0u && !nodeParams->extSemArray)) {
    return rt_ret(cudaErrorInvalidValue);
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  const auto* cu_sems = reinterpret_cast<const CUexternalSemaphore*>(nodeParams->extSemArray);
  for (unsigned int i = 0; i < nodeParams->numExtSems; ++i) {
    if (s.ext_sems.find(cu_sems[i]) == s.ext_sems.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  }
  GraphNodeRecord* nr = nullptr;
  const cudaError_t r = graph_create_node_locked(s, graph, pDependencies, nullptr, numDependencies,
                                                 CU_GRAPH_NODE_TYPE_EXT_SEMAS_WAIT, &nr);
  if (r != cudaSuccess) return rt_ret(r);
  nr->ext_sems.assign(cu_sems, cu_sems + nodeParams->numExtSems);
  if (nodeParams->paramsArray) {
    const auto* cp = reinterpret_cast<const CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS*>(nodeParams->paramsArray);
    nr->ext_sem_wait_params.assign(cp, cp + nodeParams->numExtSems);
  } else {
    nr->ext_sem_wait_params.resize(nodeParams->numExtSems);
  }
  *pGraphNode = nr->handle;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphExternalSemaphoresWaitNodeGetParams(
    cudaGraphNode_t hNode, struct cudaExternalSemaphoreWaitNodeParams* params_out) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!hNode || !params_out) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto nit = s.graph_nodes.find(hNode);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_EXT_SEMAS_WAIT) {
    return rt_ret(cudaErrorInvalidValue);
  }
  nit->second.ext_sems.reserve(1);  // the arrays are not null, also without semaphores
  nit->second.ext_sem_wait_params.reserve(1);
  params_out->extSemArray = reinterpret_cast<cudaExternalSemaphore_t*>(nit->second.ext_sems.data());
  params_out->paramsArray =
      reinterpret_cast<const struct cudaExternalSemaphoreWaitParams*>(nit->second.ext_sem_wait_params.data());
  params_out->numExtSems = static_cast<unsigned int>(nit->second.ext_sems.size());
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphExternalSemaphoresWaitNodeSetParams(
    cudaGraphNode_t hNode, const struct cudaExternalSemaphoreWaitNodeParams* nodeParams) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!hNode || !nodeParams || (nodeParams->numExtSems != 0u && !nodeParams->extSemArray)) {
    return rt_ret(cudaErrorInvalidValue);
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto nit = s.graph_nodes.find(hNode);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_EXT_SEMAS_WAIT) {
    return rt_ret(cudaErrorInvalidValue);
  }
  const auto* cu_sems = reinterpret_cast<const CUexternalSemaphore*>(nodeParams->extSemArray);
  for (unsigned int i = 0; i < nodeParams->numExtSems; ++i) {
    if (s.ext_sems.find(cu_sems[i]) == s.ext_sems.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  }
  nit->second.ext_sems.assign(cu_sems, cu_sems + nodeParams->numExtSems);
  if (nodeParams->paramsArray) {
    const auto* cp = reinterpret_cast<const CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS*>(nodeParams->paramsArray);
    nit->second.ext_sem_wait_params.assign(cp, cp + nodeParams->numExtSems);
  } else {
    nit->second.ext_sem_wait_params.assign(nodeParams->numExtSems, CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS{});
  }
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphExecExternalSemaphoresWaitNodeSetParams(
    cudaGraphExec_t hGraphExec, cudaGraphNode_t hNode,
    const struct cudaExternalSemaphoreWaitNodeParams* nodeParams) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!hGraphExec || !hNode || !nodeParams || (nodeParams->numExtSems != 0u && !nodeParams->extSemArray)) {
    return rt_ret(cudaErrorInvalidValue);
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto it = s.graph_execs.find(hGraphExec);
  if (it == s.graph_execs.end()) return rt_ret(cudaErrorInvalidValue);
  const CUgraphNode en = graph_exec_resolve_node_locked(it->second, hNode);
  if (!en) return rt_ret(cudaErrorInvalidValue);
  auto nit = s.graph_nodes.find(en);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_EXT_SEMAS_WAIT) {
    return rt_ret(cudaErrorInvalidValue);
  }
  const auto* cu_sems = reinterpret_cast<const CUexternalSemaphore*>(nodeParams->extSemArray);
  for (unsigned int i = 0; i < nodeParams->numExtSems; ++i) {
    if (s.ext_sems.find(cu_sems[i]) == s.ext_sems.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  }
  nit->second.ext_sems.assign(cu_sems, cu_sems + nodeParams->numExtSems);
  if (nodeParams->paramsArray) {
    const auto* cp = reinterpret_cast<const CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS*>(nodeParams->paramsArray);
    nit->second.ext_sem_wait_params.assign(cp, cp + nodeParams->numExtSems);
  } else {
    nit->second.ext_sem_wait_params.assign(nodeParams->numExtSems, CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS{});
  }
  return cudaSuccess;
}

/* ---- Runtime CUDA Logs & Async Notifications ---------------------------------------------- */

cudaError_t CUDARTAPI cudaLogsCurrent(cudaLogIterator* iterator_out, unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!iterator_out || flags != 0u) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> llock(s.log_mu);
  *iterator_out = s.next_log_seq - 1u;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaLogsDumpToMemory(cudaLogIterator* iterator, char* buffer, size_t* size, unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!buffer || !size || flags != 0u) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> llock(s.log_mu);
  const uint32_t since = iterator ? *iterator : 0u;
  const size_t cap = *size;
  size_t written = 0u;
  uint32_t last_seq = since;
  for (const auto& e : s.log_entries) {
    if (e.seq <= since) continue;
    const size_t need = e.msg.size() + 1u;
    if (written + need > cap) break;
    memcpy(buffer + written, e.msg.data(), e.msg.size());
    buffer[written + e.msg.size()] = '\n';
    written += need;
    last_seq = e.seq;
  }
  *size = written;
  if (iterator) *iterator = last_seq;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaLogsDumpToFile(cudaLogIterator* iterator, const char* pathToFile, unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!pathToFile || flags != 0u) return rt_ret(cudaErrorInvalidValue);
  std::string out;
  uint32_t last_seq = iterator ? *iterator : 0u;
  {
    RuntimeState& s = state();
    std::lock_guard<std::mutex> llock(s.log_mu);
    const uint32_t since = last_seq;
    for (const auto& e : s.log_entries) {
      if (e.seq <= since) continue;
      out += e.msg;
      out.push_back('\n');
      last_seq = e.seq;
    }
  }
  FILE* fp = fopen(pathToFile, "wb");
  if (!fp) return rt_ret(cudaErrorInvalidValue);  /* GB10 measured: 1 on unwritable path */
  if (!out.empty()) (void)fwrite(out.data(), 1u, out.size(), fp);
  fclose(fp);
  if (iterator) *iterator = last_seq;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaLogsRegisterCallback(cudaLogsCallback_t callbackFunc, void* userData,
                                               cudaLogsCallbackHandle* callback_out) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!callbackFunc) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> llock(s.log_mu);
  const CUlogsCallbackHandle h = reinterpret_cast<CUlogsCallbackHandle>(static_cast<uintptr_t>(s.next_log_cb_handle));
  s.next_log_cb_handle += 8u;
  s.log_callbacks.emplace(h, LogCallbackRecord{true, callbackFunc, nullptr, userData});
  if (callback_out) *callback_out = h;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaLogsUnregisterCallback(cudaLogsCallbackHandle callback) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!callback) return rt_ret(cudaErrorInvalidValue);
  bool found = false;
  {
    RuntimeState& s = state();
    std::lock_guard<std::mutex> llock(s.log_mu);
    auto it = s.log_callbacks.find(callback);
    if (it != s.log_callbacks.end()) {
      s.log_callbacks.erase(it);
      found = true;
    }
  }
  if (!found) return rt_ret(cudaErrorInvalidValue);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceRegisterAsyncNotification(int device, cudaAsyncCallback callbackFunc, void* userData,
                                                          cudaAsyncCallbackHandle_t* callback) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (device < 0 || device >= kDeviceCount) return rt_ret(cudaErrorInvalidDevice);
  if (!callbackFunc || !callback) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  const CUasyncCallbackHandle h =
      reinterpret_cast<CUasyncCallbackHandle>(static_cast<uintptr_t>(s.next_async_cb_handle));
  s.next_async_cb_handle += 8u;
  s.async_callbacks.emplace(h, AsyncNotifRecord{true, device, callbackFunc, nullptr, userData});
  *callback = reinterpret_cast<cudaAsyncCallbackHandle_t>(h);
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceUnregisterAsyncNotification(int device, cudaAsyncCallbackHandle_t callback) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (device < 0 || device >= kDeviceCount) return rt_ret(cudaErrorInvalidDevice);
  if (!callback) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto it = s.async_callbacks.find(reinterpret_cast<CUasyncCallbackHandle>(callback));
  if (it == s.async_callbacks.end() || it->second.device != device) return rt_ret(cudaErrorInvalidValue);
  s.async_callbacks.erase(it);
  return cudaSuccess;
}

/* ---- Driver Shareable Handles & IPC ------------------------------------------------------- */

CUresult CUDAAPI cuMemPoolExportToShareableHandle(void* handle_out, CUmemoryPool pool,
                                                  CUmemAllocationHandleType handleType, unsigned long long flags) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (flags != 0ull) return CUDA_ERROR_INVALID_VALUE;
  return rt_to_cu(cudaMemPoolExportToShareableHandle(
      handle_out, pool, static_cast<enum cudaMemAllocationHandleType>(static_cast<int>(handleType)), 0u));
}

CUresult CUDAAPI cuMemPoolImportFromShareableHandle(CUmemoryPool* pool_out, void* handle,
                                                    CUmemAllocationHandleType handleType, unsigned long long flags) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (flags != 0ull) return CUDA_ERROR_INVALID_VALUE;
  return rt_to_cu(cudaMemPoolImportFromShareableHandle(
      pool_out, handle, static_cast<enum cudaMemAllocationHandleType>(static_cast<int>(handleType)), 0u));
}

CUresult CUDAAPI cuMemPoolExportPointer(CUmemPoolPtrExportData* shareData_out, CUdeviceptr ptr) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaMemPoolExportPointer(reinterpret_cast<struct cudaMemPoolPtrExportData*>(shareData_out),
                                           reinterpret_cast<void*>(static_cast<uintptr_t>(ptr))));
}

CUresult CUDAAPI cuMemPoolImportPointer(CUdeviceptr* ptr_out, CUmemoryPool pool, CUmemPoolPtrExportData* shareData) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!ptr_out) return CUDA_ERROR_INVALID_VALUE;
  void* p = nullptr;
  const cudaError_t r =
      cudaMemPoolImportPointer(&p, pool, reinterpret_cast<struct cudaMemPoolPtrExportData*>(shareData));
  if (r == cudaSuccess) *ptr_out = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(p));
  return rt_to_cu(r);
}

CUresult CUDAAPI cuMemExportToShareableHandle(void* shareableHandle, CUmemGenericAllocationHandle handle,
                                              CUmemAllocationHandleType handleType, unsigned long long flags) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!shareableHandle || flags != 0ull || handleType != CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  auto it = s.vmm_handles.find(handle);
  if (it == s.vmm_handles.end() || it->second.refcount == 0 || it->second.fd < 0 ||
      (it->second.prop.requestedHandleTypes & CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) == 0u) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const int dfd = dup(it->second.fd);
  if (dfd < 0) return CUDA_ERROR_OPERATING_SYSTEM;
  *static_cast<int*>(shareableHandle) = dfd;
  return CUDA_SUCCESS;
}

// Whether fd is memory of cuMemCreate. The name tells it, also after the handles are gone or in another process.
static bool vmm_fd_size(int fd, size_t* size) {
  char name[64] = {};
  const std::string link = "/proc/self/fd/" + std::to_string(fd);
  struct stat st;
  if (fd < 0 || readlink(link.c_str(), name, sizeof(name) - 1u) < 0 || fstat(fd, &st) != 0) return false;
  *size = static_cast<size_t>(st.st_size);
  return strcmp(name, "/memfd:cuda_emu_vmm (deleted)") == 0;
}

CUresult CUDAAPI cuMemImportFromShareableHandle(CUmemGenericAllocationHandle* handle, void* osHandle,
                                                CUmemAllocationHandleType shHandleType) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!handle) return CUDA_ERROR_INVALID_VALUE;
  if (shHandleType == CU_MEM_HANDLE_TYPE_WIN32 || shHandleType == CU_MEM_HANDLE_TYPE_WIN32_KMT) return CUDA_ERROR_NOT_SUPPORTED;
  if (shHandleType != CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) return CUDA_ERROR_INVALID_VALUE;
  const int fd = static_cast<int>(reinterpret_cast<intptr_t>(osHandle));
  size_t size = 0;
  if (!vmm_fd_size(fd, &size)) return CUDA_ERROR_UNKNOWN;  /* GB10 measured: 999 on invalid fd */
  const int dfd = dup(fd);
  if (dfd < 0) return CUDA_ERROR_OPERATING_SYSTEM;
  const CUmemGenericAllocationHandle nh = s.next_vmm_handle++;
  VmmHandleRecord rec;
  rec.fd = dfd;
  rec.size = size;
  // A GB10 says memory of the host that cannot be exported, wherever it was made.
  rec.prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  rec.prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
  rec.refcount = 1u;
  s.vmm_handles.emplace(nh, rec);
  *handle = nh;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemGetHandleForAddressRange(void* handle, CUdeviceptr dptr, size_t size,
                                               CUmemRangeHandleType handleType, unsigned long long flags) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!handle || dptr == 0 || size == 0u) return CUDA_ERROR_INVALID_VALUE;
  if (handleType != CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD) return CUDA_ERROR_INVALID_VALUE;
  if ((flags & ~static_cast<unsigned long long>(CU_MEM_RANGE_FLAG_DMA_BUF_MAPPING_TYPE_PCIE)) != 0ull) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  return CUDA_ERROR_INVALID_VALUE;  /* GB10 measured: 1 for standard VMM range without DMA-BUF export */
}

CUresult CUDAAPI cuIpcGetEventHandle(CUipcEventHandle* pHandle, CUevent event) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaIpcGetEventHandle(reinterpret_cast<cudaIpcEventHandle_t*>(pHandle), event));
}

CUresult CUDAAPI cuIpcOpenEventHandle(CUevent* phEvent, CUipcEventHandle handle) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  cudaIpcEventHandle_t rth;
  memcpy(&rth, &handle, sizeof(rth));
  return rt_to_cu(cudaIpcOpenEventHandle(phEvent, rth));
}

CUresult CUDAAPI cuIpcGetMemHandle(CUipcMemHandle* pHandle, CUdeviceptr dptr) {
  RuntimeState& s = state();
  {
    std::lock_guard<std::mutex> lock(s.mu);
    ContextRecord* ctx = nullptr;
    CUresult err = CUDA_SUCCESS;
    if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  }
  return rt_to_cu(cudaIpcGetMemHandle(reinterpret_cast<cudaIpcMemHandle_t*>(pHandle),
                                      reinterpret_cast<void*>(static_cast<uintptr_t>(dptr))));
}

CUresult CUDAAPI cuIpcOpenMemHandle_v2(CUdeviceptr* pdptr, CUipcMemHandle handle, unsigned int Flags) {
  RuntimeState& s = state();
  {
    std::lock_guard<std::mutex> lock(s.mu);
    ContextRecord* ctx = nullptr;
    CUresult err = CUDA_SUCCESS;
    if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  }
  if (!pdptr) return CUDA_ERROR_INVALID_VALUE;
  void* p = nullptr;
  cudaIpcMemHandle_t rth;
  memcpy(&rth, &handle, sizeof(rth));
  const cudaError_t r = cudaIpcOpenMemHandle(&p, rth, Flags);
  if (r == cudaSuccess) *pdptr = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(p));
  return rt_to_cu(r);
}

CUresult CUDAAPI cuIpcCloseMemHandle(CUdeviceptr dptr) {
  RuntimeState& s = state();
  {
    std::lock_guard<std::mutex> lock(s.mu);
    ContextRecord* ctx = nullptr;
    CUresult err = CUDA_SUCCESS;
    if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  }
  return rt_to_cu(cudaIpcCloseMemHandle(reinterpret_cast<void*>(static_cast<uintptr_t>(dptr))));
}

/* ---- Driver Green Contexts & Device Resources --------------------------------------------- */

CUresult CUDAAPI cuDeviceGetDevResource(CUdevice device, CUdevResource* resource, CUdevResourceType type) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (device < 0 || device >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  return fill_sm_dev_resource(resource, type, 48u, true);
}

CUresult CUDAAPI cuDevSmResourceSplitByCount(CUdevResource* result, unsigned int* nbGroups, const CUdevResource* input,
                                             CUdevResource* remainder, unsigned int flags, unsigned int minCount) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return dev_sm_split_by_count_impl(result, nbGroups, input, remainder, flags, minCount);
}

CUresult CUDAAPI cuDevSmResourceSplit(CUdevResource* result, unsigned int nbGroups, const CUdevResource* input,
                                      CUdevResource* remainder, unsigned int flags,
                                      CU_DEV_SM_RESOURCE_GROUP_PARAMS* groupParams) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return dev_sm_split_impl(result, nbGroups, input, remainder, flags, groupParams);
}

CUresult CUDAAPI cuDevResourceGenerateDesc(CUdevResourceDesc* phDesc, CUdevResource* resources,
                                           unsigned int nbResources) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaDevResourceGenerateDesc(phDesc, reinterpret_cast<cudaDevResource*>(resources), nbResources));
}

CUresult CUDAAPI cuGreenCtxCreate(CUgreenCtx* phCtx, CUdevResourceDesc desc, CUdevice dev, unsigned int flags) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!phCtx || !desc || flags != CU_GREEN_CTX_DEFAULT_STREAM) return CUDA_ERROR_INVALID_VALUE;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  (void)ensure_primary_exec_ctx_locked(s);
  auto dit = s.dev_res_descs.find(desc);
  if (dit == s.dev_res_descs.end()) return CUDA_ERROR_INVALID_VALUE;
  const CUgreenCtx gh = reinterpret_cast<CUgreenCtx>(static_cast<uintptr_t>(s.next_green_ctx_handle));
  s.next_green_ctx_handle += 8u;
  const CUcontext ch = reinterpret_cast<CUcontext>(static_cast<uintptr_t>(s.next_ctx_handle));
  s.next_ctx_handle += 8u;
  const uint64_t gid = s.next_ctx_id++;
  GreenCtxRecord grec;
  grec.id = gid;
  grec.device = dev;
  grec.sm_count = dit->second.sm_res.sm.smCount;
  grec.flags = flags;
  grec.is_primary = false;
  grec.alias_ctx = ch;
  ContextRecord crec;
  crec.dev = dev;
  crec.flags = 0u;
  crec.is_primary = false;
  crec.ctx_id = gid;
  crec.from_green_ctx = gh;
  crec.sm_count = grec.sm_count;
  init_default_limits(crec.limits);
  s.green_ctxs.emplace(gh, grec);
  s.contexts.emplace(ch, crec);
  *phCtx = gh;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGreenCtxDestroy(CUgreenCtx hCtx) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaExecutionCtxDestroy(reinterpret_cast<cudaExecutionContext_t>(hCtx)));
}

CUresult CUDAAPI cuCtxFromGreenCtx(CUcontext* pContext, CUgreenCtx hCtx) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!pContext || !hCtx) return CUDA_ERROR_INVALID_VALUE;
  auto it = s.green_ctxs.find(hCtx);
  if (it == s.green_ctxs.end() || !it->second.alias_ctx) return CUDA_ERROR_INVALID_CONTEXT;
  *pContext = it->second.alias_ctx;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxGetDevResource(CUcontext hCtx, CUdevResource* resource, CUdevResourceType type) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!hCtx || !resource) return CUDA_ERROR_INVALID_VALUE;
  auto it = s.contexts.find(hCtx);
  if (it == s.contexts.end()) return CUDA_ERROR_INVALID_CONTEXT;
  return fill_sm_dev_resource(resource, type, it->second.sm_count, it->second.from_green_ctx == nullptr);
}

CUresult CUDAAPI cuGreenCtxGetDevResource(CUgreenCtx hCtx, CUdevResource* resource, CUdevResourceType type) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaExecutionCtxGetDevResource(reinterpret_cast<cudaExecutionContext_t>(hCtx),
                                                 reinterpret_cast<cudaDevResource*>(resource),
                                                 static_cast<enum cudaDevResourceType>(static_cast<int>(type))));
}

CUresult CUDAAPI cuGreenCtxGetId(CUgreenCtx greenCtx, unsigned long long* greenCtxId) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaExecutionCtxGetId(reinterpret_cast<cudaExecutionContext_t>(greenCtx), greenCtxId));
}

CUresult CUDAAPI cuGreenCtxRecordEvent(CUgreenCtx hCtx, CUevent hEvent) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaExecutionCtxRecordEvent(reinterpret_cast<cudaExecutionContext_t>(hCtx), hEvent));
}

CUresult CUDAAPI cuGreenCtxWaitEvent(CUgreenCtx hCtx, CUevent hEvent) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaExecutionCtxWaitEvent(reinterpret_cast<cudaExecutionContext_t>(hCtx), hEvent));
}

CUresult CUDAAPI cuGreenCtxStreamCreate(CUstream* phStream, CUgreenCtx greenCtx, unsigned int flags, int priority) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaExecutionCtxStreamCreate(phStream, reinterpret_cast<cudaExecutionContext_t>(greenCtx),
                                               flags, priority));
}

CUresult CUDAAPI cuStreamGetGreenCtx(CUstream hStream, CUgreenCtx* phCtx) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!phCtx) return CUDA_ERROR_INVALID_VALUE;
  if (s.is_builtin_stream(hStream)) {
    *phCtx = nullptr;
    return CUDA_SUCCESS;
  }
  auto it = s.streams.find(hStream);
  if (it == s.streams.end()) return CUDA_ERROR_INVALID_HANDLE;
  *phCtx = it->second.green_ctx;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamGetDevResource(CUstream hStream, CUdevResource* resource, CUdevResourceType type) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaStreamGetDevResource(hStream, reinterpret_cast<cudaDevResource*>(resource),
                                           static_cast<enum cudaDevResourceType>(static_cast<int>(type))));
}

/* ---- Driver Stream Recapture & Conditional Handles ---------------------------------------- */

CUresult CUDAAPI cuStreamBeginRecaptureToGraph(CUstream hStream, CUstreamCaptureMode mode, CUgraph hGraph,
                                               CUgraphRecaptureCallback callbackFunc, void* userData) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!hGraph) return CUDA_ERROR_INVALID_VALUE;
  if (mode != CU_STREAM_CAPTURE_MODE_GLOBAL && mode != CU_STREAM_CAPTURE_MODE_THREAD_LOCAL &&
      mode != CU_STREAM_CAPTURE_MODE_RELAXED) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (hStream == nullptr || hStream == CU_STREAM_LEGACY) return CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  if (s.graphs.find(hGraph) == s.graphs.end()) return CUDA_ERROR_INVALID_VALUE;
  auto sit = s.streams.find(hStream);
  if (sit == s.streams.end() || sit->second.capture_status != cudaStreamCaptureStatusNone) {
    return CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED;
  }
  sit->second.capture_status = cudaStreamCaptureStatusActive;
  sit->second.capture_id = s.next_capture_id++;
  sit->second.capture_graph = hGraph;
  sit->second.capture_origin = true;
  sit->second.capture_external_graph = true;
  sit->second.capture_is_recapture = true;
  sit->second.recapture_cu_cb = callbackFunc;
  sit->second.recapture_rt_cb = nullptr;
  sit->second.recapture_ud = userData;
  sit->second.capture_mode = static_cast<enum cudaStreamCaptureMode>(static_cast<int>(mode));
  sit->second.capture_thread = &g_tls;
  sit->second.capture_deps.clear();
  sit->second.capture_edge_data.clear();
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphConditionalHandleCreate(CUgraphConditionalHandle* pHandle_out, CUgraph hGraph, CUcontext ctx,
                                                unsigned int defaultLaunchValue, unsigned int flags) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!pHandle_out) return CUDA_ERROR_INVALID_VALUE;
  if (ctx) {
    RuntimeState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.contexts.find(ctx) == s.contexts.end()) return CUDA_ERROR_INVALID_CONTEXT;
  }
  cudaGraphConditionalHandle rt_h = 0;
  const cudaError_t r = cudaGraphConditionalHandleCreate(&rt_h, hGraph, defaultLaunchValue, flags);
  if (r == cudaSuccess) *pHandle_out = static_cast<CUgraphConditionalHandle>(rt_h);
  return rt_to_cu(r);
}

/* ---- Driver External Memory, External Semaphores & Graph ExtSem Nodes --------------------- */

CUresult CUDAAPI cuImportExternalMemory(CUexternalMemory* extMem_out,
                                        const CUDA_EXTERNAL_MEMORY_HANDLE_DESC* memHandleDesc) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!extMem_out) return CUDA_ERROR_INVALID_VALUE;
  cudaExternalMemory_t rt_m = nullptr;
  const cudaError_t r = cudaImportExternalMemory(
      &rt_m, reinterpret_cast<const struct cudaExternalMemoryHandleDesc*>(memHandleDesc));
  if (r == cudaSuccess) *extMem_out = to_cu_ext_mem(rt_m);
  return rt_to_cu(r);
}

CUresult CUDAAPI cuDestroyExternalMemory(CUexternalMemory extMem) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaDestroyExternalMemory(to_rt_ext_mem(extMem)));
}

CUresult CUDAAPI cuExternalMemoryGetMappedBuffer(CUdeviceptr* devPtr, CUexternalMemory extMem,
                                                 const CUDA_EXTERNAL_MEMORY_BUFFER_DESC* bufferDesc) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!devPtr) return CUDA_ERROR_INVALID_VALUE;
  void* p = nullptr;
  const cudaError_t r = cudaExternalMemoryGetMappedBuffer(
      &p, to_rt_ext_mem(extMem), reinterpret_cast<const struct cudaExternalMemoryBufferDesc*>(bufferDesc));
  if (r == cudaSuccess) *devPtr = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(p));
  return rt_to_cu(r);
}

CUresult CUDAAPI cuImportExternalSemaphore(CUexternalSemaphore* extSem_out,
                                           const CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC* semHandleDesc) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!extSem_out) return CUDA_ERROR_INVALID_VALUE;
  cudaExternalSemaphore_t rt_s = nullptr;
  const cudaError_t r = cudaImportExternalSemaphore(
      &rt_s, reinterpret_cast<const struct cudaExternalSemaphoreHandleDesc*>(semHandleDesc));
  if (r == cudaSuccess) *extSem_out = to_cu_ext_sem(rt_s);
  return rt_to_cu(r);
}

CUresult CUDAAPI cuDestroyExternalSemaphore(CUexternalSemaphore extSem) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaDestroyExternalSemaphore(to_rt_ext_sem(extSem)));
}

CUresult CUDAAPI cuSignalExternalSemaphoresAsync(const CUexternalSemaphore* extSemArray,
                                                 const CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS* paramsArray,
                                                 unsigned int numExtSems, CUstream stream) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaSignalExternalSemaphoresAsync(
      reinterpret_cast<const cudaExternalSemaphore_t*>(extSemArray),
      reinterpret_cast<const struct cudaExternalSemaphoreSignalParams*>(paramsArray), numExtSems, stream));
}

CUresult CUDAAPI cuWaitExternalSemaphoresAsync(const CUexternalSemaphore* extSemArray,
                                               const CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS* paramsArray,
                                               unsigned int numExtSems, CUstream stream) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaWaitExternalSemaphoresAsync(
      reinterpret_cast<const cudaExternalSemaphore_t*>(extSemArray),
      reinterpret_cast<const struct cudaExternalSemaphoreWaitParams*>(paramsArray), numExtSems, stream));
}

CUresult CUDAAPI cuGraphAddExternalSemaphoresSignalNode(CUgraphNode* phGraphNode, CUgraph hGraph,
                                                        const CUgraphNode* dependencies, size_t numDependencies,
                                                        const CUDA_EXT_SEM_SIGNAL_NODE_PARAMS* nodeParams) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaGraphAddExternalSemaphoresSignalNode(
      phGraphNode, hGraph, dependencies, numDependencies,
      reinterpret_cast<const struct cudaExternalSemaphoreSignalNodeParams*>(nodeParams)));
}

CUresult CUDAAPI cuGraphExternalSemaphoresSignalNodeGetParams(CUgraphNode hNode,
                                                              CUDA_EXT_SEM_SIGNAL_NODE_PARAMS* params_out) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!hNode || !params_out) return CUDA_ERROR_INVALID_VALUE;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const auto found = s.graph_nodes.find(hNode);
  if (found == s.graph_nodes.end() || found->second.type != CU_GRAPH_NODE_TYPE_EXT_SEMAS_SIGNAL) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  auto& node = found->second;
  node.ext_sems.reserve(1);
  node.ext_sem_signal_params.reserve(1);
  params_out->extSemArray = node.ext_sems.data();
  params_out->paramsArray = node.ext_sem_signal_params.data();
  params_out->numExtSems = static_cast<unsigned int>(node.ext_sems.size());
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphExternalSemaphoresSignalNodeSetParams(CUgraphNode hNode,
                                                              const CUDA_EXT_SEM_SIGNAL_NODE_PARAMS* nodeParams) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaGraphExternalSemaphoresSignalNodeSetParams(
      hNode, reinterpret_cast<const struct cudaExternalSemaphoreSignalNodeParams*>(nodeParams)));
}

CUresult CUDAAPI cuGraphExecExternalSemaphoresSignalNodeSetParams(
    CUgraphExec hGraphExec, CUgraphNode hNode, const CUDA_EXT_SEM_SIGNAL_NODE_PARAMS* nodeParams) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaGraphExecExternalSemaphoresSignalNodeSetParams(
      hGraphExec, hNode, reinterpret_cast<const struct cudaExternalSemaphoreSignalNodeParams*>(nodeParams)));
}

CUresult CUDAAPI cuGraphAddExternalSemaphoresWaitNode(CUgraphNode* phGraphNode, CUgraph hGraph,
                                                      const CUgraphNode* dependencies, size_t numDependencies,
                                                      const CUDA_EXT_SEM_WAIT_NODE_PARAMS* nodeParams) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaGraphAddExternalSemaphoresWaitNode(
      phGraphNode, hGraph, dependencies, numDependencies,
      reinterpret_cast<const struct cudaExternalSemaphoreWaitNodeParams*>(nodeParams)));
}

CUresult CUDAAPI cuGraphExternalSemaphoresWaitNodeGetParams(CUgraphNode hNode,
                                                            CUDA_EXT_SEM_WAIT_NODE_PARAMS* params_out) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!hNode || !params_out) return CUDA_ERROR_INVALID_VALUE;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const auto found = s.graph_nodes.find(hNode);
  if (found == s.graph_nodes.end() || found->second.type != CU_GRAPH_NODE_TYPE_EXT_SEMAS_WAIT) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  auto& node = found->second;
  node.ext_sems.reserve(1);
  node.ext_sem_wait_params.reserve(1);
  params_out->extSemArray = node.ext_sems.data();
  params_out->paramsArray = node.ext_sem_wait_params.data();
  params_out->numExtSems = static_cast<unsigned int>(node.ext_sems.size());
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphExternalSemaphoresWaitNodeSetParams(CUgraphNode hNode,
                                                            const CUDA_EXT_SEM_WAIT_NODE_PARAMS* nodeParams) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaGraphExternalSemaphoresWaitNodeSetParams(
      hNode, reinterpret_cast<const struct cudaExternalSemaphoreWaitNodeParams*>(nodeParams)));
}

CUresult CUDAAPI cuGraphExecExternalSemaphoresWaitNodeSetParams(CUgraphExec hGraphExec, CUgraphNode hNode,
                                                                const CUDA_EXT_SEM_WAIT_NODE_PARAMS* nodeParams) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaGraphExecExternalSemaphoresWaitNodeSetParams(
      hGraphExec, hNode, reinterpret_cast<const struct cudaExternalSemaphoreWaitNodeParams*>(nodeParams)));
}

/* ---- Driver Logs, Async Notifications, Coredump & Fabric Queries -------------------------- */

CUresult CUDAAPI cuLogsCurrent(CUlogIterator* iterator_out, unsigned int flags) {
  return rt_to_cu(cudaLogsCurrent(iterator_out, flags));
}

CUresult CUDAAPI cuLogsDumpToFile(CUlogIterator* iterator, const char* pathToFile, unsigned int flags) {
  return rt_to_cu(cudaLogsDumpToFile(iterator, pathToFile, flags));
}

CUresult CUDAAPI cuLogsDumpToMemory(CUlogIterator* iterator, char* buffer, size_t* size, unsigned int flags) {
  return rt_to_cu(cudaLogsDumpToMemory(iterator, buffer, size, flags));
}

CUresult CUDAAPI cuLogsRegisterCallback(CUlogsCallback callbackFunc, void* userData,
                                        CUlogsCallbackHandle* callback_out) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  if (!callbackFunc) return CUDA_ERROR_INVALID_VALUE;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> llock(s.log_mu);
  const CUlogsCallbackHandle h = reinterpret_cast<CUlogsCallbackHandle>(static_cast<uintptr_t>(s.next_log_cb_handle));
  s.next_log_cb_handle += 8u;
  s.log_callbacks.emplace(h, LogCallbackRecord{false, nullptr, callbackFunc, userData});
  if (callback_out) *callback_out = h;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLogsUnregisterCallback(CUlogsCallbackHandle callback) {
  return rt_to_cu(cudaLogsUnregisterCallback(callback));
}

CUresult CUDAAPI cuDeviceRegisterAsyncNotification(CUdevice device, CUasyncCallback callbackFunc, void* userData,
                                                   CUasyncCallbackHandle* callback) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (device < 0 || device >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  if (!callbackFunc || !callback) return CUDA_ERROR_INVALID_VALUE;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const CUasyncCallbackHandle h =
      reinterpret_cast<CUasyncCallbackHandle>(static_cast<uintptr_t>(s.next_async_cb_handle));
  s.next_async_cb_handle += 8u;
  s.async_callbacks.emplace(h, AsyncNotifRecord{false, device, nullptr, callbackFunc, userData});
  *callback = h;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceUnregisterAsyncNotification(CUdevice device, CUasyncCallbackHandle callback) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (device < 0 || device >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  if (!callback) return CUDA_ERROR_INVALID_VALUE;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  auto it = s.async_callbacks.find(callback);
  if (it == s.async_callbacks.end() || it->second.device != device) return CUDA_ERROR_INVALID_VALUE;
  s.async_callbacks.erase(it);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCoredumpGetAttribute(CUcoredumpSettings attrib, void* value, size_t* size) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  return coredump_get_attr_impl(ctx->coredump, attrib, value, size);
}

CUresult CUDAAPI cuCoredumpGetAttributeGlobal(CUcoredumpSettings attrib, void* value, size_t* size) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  return coredump_get_attr_impl(s.global_coredump, attrib, value, size);
}

CUresult CUDAAPI cuCoredumpSetAttribute(CUcoredumpSettings attrib, void* value, size_t* size) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  return coredump_set_attr_impl(ctx->coredump, attrib, value, size);
}

CUresult CUDAAPI cuCoredumpSetAttributeGlobal(CUcoredumpSettings attrib, void* value, size_t* size) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  return coredump_set_attr_impl(s.global_coredump, attrib, value, size);
}

CUresult CUDAAPI cuCoredumpRegisterStartCallback(CUcoredumpStatusCallback callback, void* userData,
                                                 CUcoredumpCallbackHandle* callbackOut) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  if (!callback || !callbackOut) return CUDA_ERROR_INVALID_VALUE;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const CUcoredumpCallbackHandle h =
      reinterpret_cast<CUcoredumpCallbackHandle>(static_cast<uintptr_t>(s.next_cd_cb_handle));
  s.next_cd_cb_handle += 8u;
  s.coredump_callbacks.emplace(h, CoredumpCallbackRecord{false, callback, userData});
  *callbackOut = h;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCoredumpDeregisterStartCallback(CUcoredumpCallbackHandle callback) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  if (!callback) return CUDA_ERROR_INVALID_VALUE;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  auto it = s.coredump_callbacks.find(callback);
  if (it == s.coredump_callbacks.end() || it->second.is_complete) return CUDA_ERROR_INVALID_VALUE;
  s.coredump_callbacks.erase(it);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCoredumpRegisterCompleteCallback(CUcoredumpStatusCallback callback, void* userData,
                                                    CUcoredumpCallbackHandle* callbackOut) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  if (!callback || !callbackOut) return CUDA_ERROR_INVALID_VALUE;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  const CUcoredumpCallbackHandle h =
      reinterpret_cast<CUcoredumpCallbackHandle>(static_cast<uintptr_t>(s.next_cd_cb_handle));
  s.next_cd_cb_handle += 8u;
  s.coredump_callbacks.emplace(h, CoredumpCallbackRecord{true, callback, userData});
  *callbackOut = h;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCoredumpDeregisterCompleteCallback(CUcoredumpCallbackHandle callback) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  if (!callback) return CUDA_ERROR_INVALID_VALUE;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  auto it = s.coredump_callbacks.find(callback);
  if (it == s.coredump_callbacks.end() || !it->second.is_complete) return CUDA_ERROR_INVALID_VALUE;
  s.coredump_callbacks.erase(it);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGetCliqueCount(size_t* count, CUdevice dev) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  if (!count) return CUDA_ERROR_INVALID_VALUE;
  return CUDA_ERROR_NOT_SUPPORTED;  /* Single-GPU GB10 has no NVSwitch fabric clique */
}

CUresult CUDAAPI cuDeviceGetCliqueInfo(CUcliqueInfo* cliqueInfo, size_t* count, CUdevice dev) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  if (!cliqueInfo || !count) return CUDA_ERROR_INVALID_VALUE;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult CUDAAPI cuDeviceGetFabricClusterUuid(CUuuid* uuid, CUdevice dev) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  if (!uuid) return CUDA_ERROR_INVALID_VALUE;
  return CUDA_ERROR_NOT_SUPPORTED;
}

}  // extern "C"

namespace {

static constexpr uint32_t kTmapMagic = 0x544D4150u;

static bool tmap_is_float(CUtensorMapDataType dt) {
  return dt == CU_TENSOR_MAP_DATA_TYPE_FLOAT16 || dt == CU_TENSOR_MAP_DATA_TYPE_FLOAT32 ||
         dt == CU_TENSOR_MAP_DATA_TYPE_FLOAT64 || dt == CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 ||
         dt == CU_TENSOR_MAP_DATA_TYPE_FLOAT32_FTZ || dt == CU_TENSOR_MAP_DATA_TYPE_TFLOAT32 ||
         dt == CU_TENSOR_MAP_DATA_TYPE_TFLOAT32_FTZ;
}

static size_t tmap_elem_bytes(CUtensorMapDataType dt) {
  switch (dt) {
    case CU_TENSOR_MAP_DATA_TYPE_UINT8: return 1u;
    case CU_TENSOR_MAP_DATA_TYPE_UINT16:
    case CU_TENSOR_MAP_DATA_TYPE_FLOAT16:
    case CU_TENSOR_MAP_DATA_TYPE_BFLOAT16: return 2u;
    case CU_TENSOR_MAP_DATA_TYPE_UINT32:
    case CU_TENSOR_MAP_DATA_TYPE_INT32:
    case CU_TENSOR_MAP_DATA_TYPE_FLOAT32:
    case CU_TENSOR_MAP_DATA_TYPE_FLOAT32_FTZ:
    case CU_TENSOR_MAP_DATA_TYPE_TFLOAT32:
    case CU_TENSOR_MAP_DATA_TYPE_TFLOAT32_FTZ: return 4u;
    case CU_TENSOR_MAP_DATA_TYPE_UINT64:
    case CU_TENSOR_MAP_DATA_TYPE_INT64:
    case CU_TENSOR_MAP_DATA_TYPE_FLOAT64: return 8u;
    default: return 0u;  /* Sub-byte packed 16U4/16U6 types */
  }
}

static size_t tmap_swizzle_max_bytes(CUtensorMapSwizzle sw) {
  switch (sw) {
    case CU_TENSOR_MAP_SWIZZLE_NONE: return 0u;
    case CU_TENSOR_MAP_SWIZZLE_32B: return 32u;
    case CU_TENSOR_MAP_SWIZZLE_64B: return 64u;
    case CU_TENSOR_MAP_SWIZZLE_128B:
    case CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B:
    case CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B_FLIP_8B:
    case CU_TENSOR_MAP_SWIZZLE_128B_ATOM_64B: return 128u;
    default: return 0u;
  }
}

static bool tmap_validate_common(CUtensorMap* tensorMap, CUtensorMapDataType dt, cuuint32_t rank,
                                 cuuint32_t min_rank, void* globalAddress, const cuuint64_t* globalDim,
                                 const cuuint64_t* globalStrides, const cuuint32_t* elementStrides,
                                 CUtensorMapInterleave interleave, CUtensorMapSwizzle swizzle,
                                 CUtensorMapL2promotion l2Promotion, CUtensorMapFloatOOBfill oobFill) {
  if (!tensorMap || !globalAddress || !globalDim || !globalStrides || !elementStrides) return false;
  if ((reinterpret_cast<uintptr_t>(globalAddress) & 15u) != 0u) return false;
  if (rank < min_rank || rank > 5u) return false;
  if (static_cast<unsigned int>(dt) > static_cast<unsigned int>(CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B)) return false;
  if (static_cast<unsigned int>(interleave) > static_cast<unsigned int>(CU_TENSOR_MAP_INTERLEAVE_32B)) return false;
  if (static_cast<unsigned int>(swizzle) > static_cast<unsigned int>(CU_TENSOR_MAP_SWIZZLE_128B_ATOM_64B)) return false;
  if (static_cast<unsigned int>(l2Promotion) > static_cast<unsigned int>(CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) return false;
  if (static_cast<unsigned int>(oobFill) > static_cast<unsigned int>(CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA)) {
    return false;
  }
  if (oobFill == CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA && !tmap_is_float(dt)) return false;
  if (interleave != CU_TENSOR_MAP_INTERLEAVE_NONE && rank < 3u) return false;
  if (interleave == CU_TENSOR_MAP_INTERLEAVE_32B && swizzle != CU_TENSOR_MAP_SWIZZLE_32B) return false;
  for (cuuint32_t i = 0; i < rank; ++i) {
    if (globalDim[i] == 0ull || globalDim[i] > (1ull << 32)) return false;
    if (elementStrides[i] == 0u || elementStrides[i] > 8u) return false;
  }
  for (cuuint32_t i = 0; i + 1u < rank; ++i) {
    if (globalStrides[i] == 0ull || (globalStrides[i] & 15ull) != 0ull || globalStrides[i] >= (1ull << 40)) {
      return false;
    }
  }
  return true;
}

static bool pid_exists(int pid) {
  if (pid <= 0) return false;
  char path[64];
  snprintf(path, sizeof(path), "/proc/%d", pid);
  struct stat st;
  return stat(path, &st) == 0;
}

}  // namespace

extern "C" {

/* ---- Runtime ExportTable & NvSciSync ------------------------------------------------------ */

cudaError_t CUDARTAPI cudaGetExportTable(const void** ppExportTable, const cudaUUID_t* pExportTableId) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!ppExportTable || !pExportTableId) return rt_ret(cudaErrorInvalidValue);
  *ppExportTable = nullptr;
  return rt_ret(cudaErrorInvalidValue);  /* GB10 measured: 1 for unknown export table UUID */
}

cudaError_t CUDARTAPI cudaDeviceGetNvSciSyncAttributes(void* nvSciSyncAttrList, int device, int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  (void)nvSciSyncAttrList; (void)flags;
  if (device < 0 || device >= kDeviceCount) return rt_ret(cudaErrorInvalidDevice);
  return rt_ret(cudaErrorNotSupported);  /* GB10 measured: 801 on standard Linux */
}

/* ---- Driver TMA CUtensorMap Encoding ------------------------------------------------------ */

CUresult CUDAAPI cuTensorMapEncodeTiled(CUtensorMap* tensorMap, CUtensorMapDataType tensorDataType,
                                        cuuint32_t tensorRank, void* globalAddress, const cuuint64_t* globalDim,
                                        const cuuint64_t* globalStrides, const cuuint32_t* boxDim,
                                        const cuuint32_t* elementStrides, CUtensorMapInterleave interleave,
                                        CUtensorMapSwizzle swizzle, CUtensorMapL2promotion l2Promotion,
                                        CUtensorMapFloatOOBfill oobFill) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!boxDim || !tmap_validate_common(tensorMap, tensorDataType, tensorRank, 1u, globalAddress, globalDim,
                                       globalStrides, elementStrides, interleave, swizzle, l2Promotion, oobFill)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  for (cuuint32_t i = 0; i < tensorRank; ++i) {
    if (boxDim[i] == 0u || boxDim[i] > 256u) return CUDA_ERROR_INVALID_VALUE;
  }
  const size_t eb = tmap_elem_bytes(tensorDataType);
  const size_t sw_max = tmap_swizzle_max_bytes(swizzle);
  if (interleave == CU_TENSOR_MAP_INTERLEAVE_NONE && sw_max > 0u && eb > 0u) {
    if (static_cast<size_t>(boxDim[0]) * eb > sw_max) return CUDA_ERROR_INVALID_VALUE;
  }
  memset(tensorMap, 0, sizeof(*tensorMap));
  tensorMap->opaque[0] = static_cast<cuuint64_t>(reinterpret_cast<uintptr_t>(globalAddress));
  tensorMap->opaque[1] =
      (static_cast<cuuint64_t>(kTmapMagic) << 32) |
      (static_cast<cuuint64_t>(tensorDataType) & 0xFFull) |
      ((static_cast<cuuint64_t>(tensorRank) & 0xFull) << 8) |
      ((static_cast<cuuint64_t>(interleave) & 0xFull) << 12) |
      ((static_cast<cuuint64_t>(swizzle) & 0xFull) << 16) |
      ((static_cast<cuuint64_t>(l2Promotion) & 0xFull) << 20) |
      ((static_cast<cuuint64_t>(oobFill) & 0xFull) << 24) |
      ((static_cast<cuuint64_t>(CU_TENSOR_MAP_ALLOC_CLASS_SMALL) & 0x3ull) << 28);
  for (cuuint32_t i = 0; i < tensorRank; ++i) tensorMap->opaque[2u + i] = globalDim[i];
  for (cuuint32_t i = 0; i + 1u < tensorRank; ++i) tensorMap->opaque[7u + i] = globalStrides[i];
  cuuint64_t bpack0 = 0, bpack1 = 0, epack = 0;
  for (cuuint32_t i = 0; i < tensorRank; ++i) {
    if (i < 4u) bpack0 |= (static_cast<cuuint64_t>(boxDim[i]) & 0xFFFFull) << (i * 16u);
    else bpack1 = boxDim[i];
    epack |= (static_cast<cuuint64_t>(elementStrides[i]) & 0xFFull) << (i * 8u);
  }
  tensorMap->opaque[11] = bpack0;
  tensorMap->opaque[12] = bpack1;
  tensorMap->opaque[13] = epack;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTensorMapEncodeIm2col(CUtensorMap* tensorMap, CUtensorMapDataType tensorDataType,
                                         cuuint32_t tensorRank, void* globalAddress, const cuuint64_t* globalDim,
                                         const cuuint64_t* globalStrides, const int* pixelBoxLowerCorner,
                                         const int* pixelBoxUpperCorner, cuuint32_t channelsPerPixel,
                                         cuuint32_t pixelsPerColumn, const cuuint32_t* elementStrides,
                                         CUtensorMapInterleave interleave, CUtensorMapSwizzle swizzle,
                                         CUtensorMapL2promotion l2Promotion, CUtensorMapFloatOOBfill oobFill) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!pixelBoxLowerCorner || !pixelBoxUpperCorner ||
      !tmap_validate_common(tensorMap, tensorDataType, tensorRank, 3u, globalAddress, globalDim, globalStrides,
                            elementStrides, interleave, swizzle, l2Promotion, oobFill)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (channelsPerPixel == 0u || channelsPerPixel > 256u || pixelsPerColumn == 0u || pixelsPerColumn > 1024u) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  for (cuuint32_t i = 0; i + 2u < tensorRank; ++i) {
    if (pixelBoxLowerCorner[i] > pixelBoxUpperCorner[i]) return CUDA_ERROR_INVALID_VALUE;
  }
  const size_t eb = tmap_elem_bytes(tensorDataType);
  const size_t sw_max = tmap_swizzle_max_bytes(swizzle);
  if (interleave == CU_TENSOR_MAP_INTERLEAVE_NONE && sw_max > 0u && eb > 0u) {
    if (static_cast<size_t>(channelsPerPixel) * eb > sw_max) return CUDA_ERROR_INVALID_VALUE;
  }
  memset(tensorMap, 0, sizeof(*tensorMap));
  tensorMap->opaque[0] = static_cast<cuuint64_t>(reinterpret_cast<uintptr_t>(globalAddress));
  tensorMap->opaque[1] =
      (static_cast<cuuint64_t>(kTmapMagic) << 32) |
      (static_cast<cuuint64_t>(tensorDataType) & 0xFFull) |
      ((static_cast<cuuint64_t>(tensorRank) & 0xFull) << 8) |
      ((static_cast<cuuint64_t>(interleave) & 0xFull) << 12) |
      ((static_cast<cuuint64_t>(swizzle) & 0xFull) << 16) |
      ((static_cast<cuuint64_t>(l2Promotion) & 0xFull) << 20) |
      ((static_cast<cuuint64_t>(oobFill) & 0xFull) << 24) |
      ((static_cast<cuuint64_t>(CU_TENSOR_MAP_ALLOC_CLASS_SMALL) & 0x3ull) << 28) |
      (1ull << 30);
  for (cuuint32_t i = 0; i < tensorRank; ++i) tensorMap->opaque[2u + i] = globalDim[i];
  for (cuuint32_t i = 0; i + 1u < tensorRank; ++i) tensorMap->opaque[7u + i] = globalStrides[i];
  tensorMap->opaque[14] = (static_cast<cuuint64_t>(pixelsPerColumn) << 32) | channelsPerPixel;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTensorMapEncodeIm2colWide(CUtensorMap* tensorMap, CUtensorMapDataType tensorDataType,
                                             cuuint32_t tensorRank, void* globalAddress, const cuuint64_t* globalDim,
                                             const cuuint64_t* globalStrides, int pixelBoxLowerCornerWidth,
                                             int pixelBoxUpperCornerWidth, cuuint32_t channelsPerPixel,
                                             cuuint32_t pixelsPerColumn, const cuuint32_t* elementStrides,
                                             CUtensorMapInterleave interleave, CUtensorMapIm2ColWideMode mode,
                                             CUtensorMapSwizzle swizzle, CUtensorMapL2promotion l2Promotion,
                                             CUtensorMapFloatOOBfill oobFill) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!tmap_validate_common(tensorMap, tensorDataType, tensorRank, 3u, globalAddress, globalDim, globalStrides,
                            elementStrides, interleave, swizzle, l2Promotion, oobFill)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (mode != CU_TENSOR_MAP_IM2COL_WIDE_MODE_W && mode != CU_TENSOR_MAP_IM2COL_WIDE_MODE_W128) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  /* GB10 / CUDA 13.5: Im2colWide only supports 64B, 128B, and 128B_ATOM_32B swizzle modes. */
  const bool swizzle_ok =
      swizzle == CU_TENSOR_MAP_SWIZZLE_64B ||
      swizzle == CU_TENSOR_MAP_SWIZZLE_128B ||
      swizzle == CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B;
  if (!swizzle_ok) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (pixelBoxLowerCornerWidth > pixelBoxUpperCornerWidth || channelsPerPixel == 0u || channelsPerPixel > 256u ||
      pixelsPerColumn == 0u || pixelsPerColumn > 1024u) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  memset(tensorMap, 0, sizeof(*tensorMap));
  tensorMap->opaque[0] = static_cast<cuuint64_t>(reinterpret_cast<uintptr_t>(globalAddress));
  tensorMap->opaque[1] =
      (static_cast<cuuint64_t>(kTmapMagic) << 32) |
      (static_cast<cuuint64_t>(tensorDataType) & 0xFFull) |
      ((static_cast<cuuint64_t>(tensorRank) & 0xFull) << 8) |
      ((static_cast<cuuint64_t>(interleave) & 0xFull) << 12) |
      ((static_cast<cuuint64_t>(swizzle) & 0xFull) << 16) |
      ((static_cast<cuuint64_t>(l2Promotion) & 0xFull) << 20) |
      ((static_cast<cuuint64_t>(oobFill) & 0xFull) << 24) |
      ((static_cast<cuuint64_t>(CU_TENSOR_MAP_ALLOC_CLASS_SMALL) & 0x3ull) << 28) |
      (2ull << 30);
  for (cuuint32_t i = 0; i < tensorRank; ++i) tensorMap->opaque[2u + i] = globalDim[i];
  for (cuuint32_t i = 0; i + 1u < tensorRank; ++i) tensorMap->opaque[7u + i] = globalStrides[i];
  tensorMap->opaque[14] = (static_cast<cuuint64_t>(pixelsPerColumn) << 32) | channelsPerPixel;
  tensorMap->opaque[15] = static_cast<cuuint64_t>(mode);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTensorMapReplaceAddress(CUtensorMap* tensorMap, void* globalAddress) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!tensorMap || !globalAddress || (reinterpret_cast<uintptr_t>(globalAddress) & 15u) != 0u) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if ((tensorMap->opaque[1] >> 32) != kTmapMagic) return CUDA_ERROR_INVALID_VALUE;
  tensorMap->opaque[0] = static_cast<cuuint64_t>(reinterpret_cast<uintptr_t>(globalAddress));
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTensorMapSetAllocationClass(CUtensorMap* tensorMap, CUtensorMapAllocClass allocClass,
                                               CUtensorMapAllocClass* outAllocClass) {
  if (outAllocClass) *outAllocClass = CU_TENSOR_MAP_ALLOC_CLASS_SMALL;
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!tensorMap) return CUDA_ERROR_INVALID_VALUE;
  if (allocClass != CU_TENSOR_MAP_ALLOC_CLASS_AUTO && allocClass != CU_TENSOR_MAP_ALLOC_CLASS_SMALL &&
      allocClass != CU_TENSOR_MAP_ALLOC_CLASS_LARGE) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if ((tensorMap->opaque[1] >> 32) != kTmapMagic) return CUDA_ERROR_INVALID_VALUE;
  CUtensorMapAllocClass effective = CU_TENSOR_MAP_ALLOC_CLASS_SMALL;
  if (allocClass == CU_TENSOR_MAP_ALLOC_CLASS_LARGE) {
    effective = CU_TENSOR_MAP_ALLOC_CLASS_LARGE;
  } else if (allocClass == CU_TENSOR_MAP_ALLOC_CLASS_AUTO) {
    const cuuint32_t rank = static_cast<cuuint32_t>((tensorMap->opaque[1] >> 8) & 0xFull);
    const cuuint64_t top_stride = (rank >= 2u) ? tensorMap->opaque[7u + rank - 2u] : 0ull;
    const cuuint64_t top_dim = (rank >= 1u) ? tensorMap->opaque[2u + rank - 1u] : 0ull;
    if (top_stride > 0ull && top_dim > 0ull && top_stride * top_dim >= 131072ull) {
      effective = CU_TENSOR_MAP_ALLOC_CLASS_LARGE;
    }
  }
  tensorMap->opaque[1] = (tensorMap->opaque[1] & ~(0x3ull << 28)) |
                         ((static_cast<cuuint64_t>(effective) & 0x3ull) << 28);
  if (outAllocClass) *outAllocClass = effective;
  return CUDA_SUCCESS;
}

/* ---- Driver Multicast (Single-GPU GB10 fail-closed: 801) ---------------------------------- */

CUresult CUDAAPI cuMulticastGetGranularity(size_t* granularity, const CUmulticastObjectProp* prop,
                                           CUmulticastGranularity_flags option) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!granularity || !prop || prop->numDevices == 0u) return CUDA_ERROR_INVALID_VALUE;
  if (option != CU_MULTICAST_GRANULARITY_MINIMUM && option != CU_MULTICAST_GRANULARITY_RECOMMENDED) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  return CUDA_ERROR_NOT_SUPPORTED;  /* GB10 measured: 801 */
}

CUresult CUDAAPI cuMulticastCreate(CUmemGenericAllocationHandle* mcHandle, const CUmulticastObjectProp* prop) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!mcHandle || !prop || prop->numDevices == 0u || prop->size == 0u) return CUDA_ERROR_INVALID_VALUE;
  return CUDA_ERROR_NOT_SUPPORTED;  /* GB10 measured: 801 */
}

CUresult CUDAAPI cuMulticastAddDevice(CUmemGenericAllocationHandle mcHandle, CUdevice dev) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  (void)mcHandle; (void)dev;
  return CUDA_ERROR_NOT_SUPPORTED;  /* GB10 measured: 801 before handle validation */
}

CUresult CUDAAPI cuMulticastBindMem(CUmemGenericAllocationHandle mcHandle, size_t mcOffset,
                                    CUmemGenericAllocationHandle memHandle, size_t memOffset, size_t size,
                                    unsigned long long flags) {
  return cuMulticastBindMem_v2(mcHandle, 0, mcOffset, memHandle, memOffset, size, flags);
}

CUresult CUDAAPI cuMulticastBindMem_v2(CUmemGenericAllocationHandle mcHandle, CUdevice dev, size_t mcOffset,
                                       CUmemGenericAllocationHandle memHandle, size_t memOffset, size_t size,
                                       unsigned long long flags) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  (void)mcHandle; (void)dev; (void)mcOffset; (void)memHandle; (void)memOffset; (void)size; (void)flags;
  return CUDA_ERROR_NOT_SUPPORTED;  /* GB10 measured: 801 before handle validation */
}

CUresult CUDAAPI cuMulticastBindAddr(CUmemGenericAllocationHandle mcHandle, size_t mcOffset,
                                     CUdeviceptr memptr, size_t size, unsigned long long flags) {
  return cuMulticastBindAddr_v2(mcHandle, 0, mcOffset, memptr, size, flags);
}

CUresult CUDAAPI cuMulticastBindAddr_v2(CUmemGenericAllocationHandle mcHandle, CUdevice dev, size_t mcOffset,
                                        CUdeviceptr memptr, size_t size, unsigned long long flags) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  (void)mcHandle; (void)dev; (void)mcOffset; (void)memptr; (void)size; (void)flags;
  return CUDA_ERROR_NOT_SUPPORTED;  /* GB10 measured: 801 before handle validation */
}

CUresult CUDAAPI cuMulticastUnbind(CUmemGenericAllocationHandle mcHandle, CUdevice dev, size_t mcOffset, size_t size) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  (void)mcHandle; (void)dev; (void)mcOffset; (void)size;
  return CUDA_ERROR_NOT_SUPPORTED;  /* GB10 measured: 801 before handle validation */
}

/* ---- Driver Process Checkpoint ------------------------------------------------------------ */

CUresult CUDAAPI cuCheckpointProcessGetState(int pid, CUprocessState* state_out) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!state_out) return CUDA_ERROR_INVALID_VALUE;
  if (!pid_exists(pid)) return CUDA_ERROR_OPERATING_SYSTEM;  /* GB10 measured: 304 on bad/missing PID */
  *state_out = CU_PROCESS_STATE_RUNNING;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCheckpointProcessGetRestoreThreadId(int pid, int* tid) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!tid) return CUDA_ERROR_INVALID_VALUE;
  if (!pid_exists(pid)) return CUDA_ERROR_OPERATING_SYSTEM;
  *tid = pid;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCheckpointProcessLock(int pid, CUcheckpointLockArgs* args) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  (void)args;
  if (!pid_exists(pid)) return CUDA_ERROR_OPERATING_SYSTEM;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult CUDAAPI cuCheckpointProcessCheckpoint(int pid, CUcheckpointCheckpointArgs* args) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  (void)args;
  if (!pid_exists(pid)) return CUDA_ERROR_OPERATING_SYSTEM;
  return CUDA_ERROR_ILLEGAL_STATE;
}

CUresult CUDAAPI cuCheckpointProcessRestore(int pid, CUcheckpointRestoreArgs* args) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  (void)args;
  if (!pid_exists(pid)) return CUDA_ERROR_OPERATING_SYSTEM;
  return CUDA_ERROR_ILLEGAL_STATE;
}

CUresult CUDAAPI cuCheckpointProcessUnlock(int pid, CUcheckpointUnlockArgs* args) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  (void)args;
  if (!pid_exists(pid)) return CUDA_ERROR_OPERATING_SYSTEM;
  return CUDA_ERROR_ILLEGAL_STATE;  /* GB10 measured: 401 when process is RUNNING */
}

CUresult CUDAAPI cuCheckpointOperationComplete(CUcheckpointOperationHandle handle) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!handle) return CUDA_ERROR_INVALID_VALUE;
  return CUDA_ERROR_NOT_SUPPORTED;
}

/* ---- Driver CIG Capture, Batch Decompress, Fabric Batch, ExportTable & NvSciSync ---------- */

CUresult CUDAAPI cuStreamBeginCaptureToCig(CUstream hStream, CUstreamCigCaptureParams* streamCigCaptureParams) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  if (!streamCigCaptureParams || !streamCigCaptureParams->streamCigParams) return CUDA_ERROR_INVALID_VALUE;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult CUDAAPI cuStreamEndCaptureToCig(CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  return CUDA_ERROR_ILLEGAL_STATE;
}

CUresult CUDAAPI cuMemBatchDecompressAsync(CUmemDecompressParams* paramsArray, size_t count, unsigned int flags,
                                           size_t* errorIndex, CUstream stream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!s.valid_stream_locked(stream)) return CUDA_ERROR_INVALID_HANDLE;
  (void)paramsArray; (void)count; (void)flags; (void)errorIndex;
  return CUDA_ERROR_NOT_SUPPORTED;  /* GB10 measured: 801 (no hardware decompression engine on GB10) */
}

CUresult CUDAAPI cuFabricCpyBatchAsync(size_t numOps, CUDA_FABRIC_COPY_BATCH_OP* opList, unsigned long long flags,
                                       CUstream hStream) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  if (flags != 0ull || (numOps > 0u && !opList)) return CUDA_ERROR_INVALID_VALUE;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult CUDAAPI cuGetExportTable(const void** ppExportTable, const CUuuid* pExportTableId) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  if (!ppExportTable || !pExportTableId) return CUDA_ERROR_INVALID_VALUE;
  *ppExportTable = nullptr;
  return CUDA_ERROR_INVALID_VALUE;  /* GB10 measured: 1 for unknown export table UUID */
}

CUresult CUDAAPI cuDeviceGetNvSciSyncAttributes(void* nvSciSyncAttrList, CUdevice dev, int flags) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  (void)nvSciSyncAttrList; (void)flags;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  return CUDA_ERROR_NOT_SUPPORTED;  /* GB10 measured: 801 on standard Linux */
}

/* ---- Runtime & Driver Graphics Interop (GB10 measured semantics) -------------------------- */
/* Headless CPU emulation has no OpenGL/Vulkan/D3D interop contexts registered, so no valid
   cudaGraphicsResource_t / CUgraphicsResource handle can exist. Every entry point enforces
   GB10's exact initialization, callback, parameter, output-zeroing, and capture semantics. */

cudaError_t CUDARTAPI cudaGraphicsUnregisterResource(cudaGraphicsResource_t resource) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  (void)resource;
  return rt_ret(cudaErrorInvalidResourceHandle);
}

cudaError_t CUDARTAPI cudaGraphicsResourceSetMapFlags(cudaGraphicsResource_t resource, unsigned int flags) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  (void)resource; (void)flags;
  return rt_ret(cudaErrorInvalidResourceHandle);
}

cudaError_t CUDARTAPI cudaGraphicsMapResources(int count, cudaGraphicsResource_t* resources, cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (count <= 0 || !resources) return rt_ret(cudaErrorInvalidValue);
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  return rt_ret(cudaErrorInvalidResourceHandle);
}

cudaError_t CUDARTAPI cudaGraphicsUnmapResources(int count, cudaGraphicsResource_t* resources, cudaStream_t stream) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (count <= 0 || !resources) return rt_ret(cudaErrorInvalidValue);
  if (!s.valid_stream_locked(stream)) return rt_ret(cudaErrorInvalidResourceHandle);
  return rt_ret(cudaErrorInvalidResourceHandle);
}

cudaError_t CUDARTAPI cudaGraphicsResourceGetMappedPointer(void** devPtr, size_t* size, cudaGraphicsResource_t resource) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (devPtr) *devPtr = nullptr;  /* GB10 measured: zeroes non-null outputs even on 400 */
  if (size) *size = 0;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  (void)resource;
  return rt_ret(cudaErrorInvalidResourceHandle);
}

cudaError_t CUDARTAPI cudaGraphicsSubResourceGetMappedArray(cudaArray_t* array, cudaGraphicsResource_t resource,
                                                            unsigned int arrayIndex, unsigned int mipLevel) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  (void)array; (void)resource; (void)arrayIndex; (void)mipLevel;
  return rt_ret(cudaErrorInvalidResourceHandle);
}

cudaError_t CUDARTAPI cudaGraphicsResourceGetMappedMipmappedArray(cudaMipmappedArray_t* mipmappedArray,
                                                                  cudaGraphicsResource_t resource) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  (void)mipmappedArray; (void)resource;
  return rt_ret(cudaErrorInvalidResourceHandle);
}

CUresult CUDAAPI cuGraphicsUnregisterResource(CUgraphicsResource resource) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  (void)resource;
  return CUDA_ERROR_INVALID_HANDLE;
}

CUresult CUDAAPI cuGraphicsResourceSetMapFlags_v2(CUgraphicsResource resource, unsigned int flags) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  (void)resource; (void)flags;
  return CUDA_ERROR_INVALID_HANDLE;
}

CUresult CUDAAPI cuGraphicsMapResources(unsigned int count, CUgraphicsResource* resources, CUstream hStream) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (count == 0u || !resources) return CUDA_ERROR_INVALID_VALUE;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  return CUDA_ERROR_INVALID_HANDLE;
}

CUresult CUDAAPI cuGraphicsUnmapResources(unsigned int count, CUgraphicsResource* resources, CUstream hStream) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (count == 0u || !resources) return CUDA_ERROR_INVALID_VALUE;
  if (!s.valid_stream_locked(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  return CUDA_ERROR_INVALID_HANDLE;
}

CUresult CUDAAPI cuGraphicsResourceGetMappedPointer_v2(CUdeviceptr* pDevPtr, size_t* pSize, CUgraphicsResource resource) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (pDevPtr) *pDevPtr = 0;  /* GB10 measured: zeroes non-null outputs even on 400 */
  if (pSize) *pSize = 0;
  (void)resource;
  return CUDA_ERROR_INVALID_HANDLE;
}

CUresult CUDAAPI cuGraphicsSubResourceGetMappedArray(CUarray* pArray, CUgraphicsResource resource,
                                                     unsigned int arrayIndex, unsigned int mipLevel) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  (void)pArray; (void)resource; (void)arrayIndex; (void)mipLevel;
  return CUDA_ERROR_INVALID_HANDLE;
}

CUresult CUDAAPI cuGraphicsResourceGetMappedMipmappedArray(CUmipmappedArray* pMipmappedArray,
                                                           CUgraphicsResource resource) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  (void)pMipmappedArray; (void)resource;
  return CUDA_ERROR_INVALID_HANDLE;
}

/* ---- Driver Logical Endpoints (CUDA 13.5) ------------------------------------------------- */

static CUresult validate_le_prop(const CUlogicalEndpointProp* prop) {
  if (!prop) return CUDA_ERROR_INVALID_VALUE;
  if ((prop->flags & ~static_cast<unsigned int>(CU_LOGICAL_ENDPOINT_FLAG_COUNTED_OPS)) != 0u) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const unsigned int valid_ipc = static_cast<unsigned int>(CU_LOGICAL_ENDPOINT_IPC_HANDLE_TYPE_FABRIC);
  if ((prop->ipcHandleTypes & ~valid_ipc) != 0u) return CUDA_ERROR_INVALID_VALUE;
  if (prop->type == CU_LOGICAL_ENDPOINT_TYPE_MULTICAST) {
    if (prop->multicast.numDevices == 0u) return CUDA_ERROR_INVALID_VALUE;
    return CUDA_ERROR_NOT_SUPPORTED;  /* Single-GPU GB10 has CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED == 0 */
  }
  if (prop->type != CU_LOGICAL_ENDPOINT_TYPE_UNICAST) return CUDA_ERROR_INVALID_VALUE;
  if (prop->unicast.device < 0 || prop->unicast.device >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  if ((prop->ipcHandleTypes & static_cast<unsigned int>(CU_LOGICAL_ENDPOINT_IPC_HANDLE_TYPE_FABRIC)) != 0u) {
    return CUDA_ERROR_NOT_SUPPORTED;  /* Single-GPU GB10 has no NVSwitch fabric IPC */
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLogicalEndpointIdReserve(CUlogicalEndpointId* baseLeId, cuuint32_t count) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!baseLeId || count == 0u) return CUDA_ERROR_INVALID_VALUE;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (count > 0x100000u || s.next_le_id > 0xFFFFFFFEu - count) return CUDA_ERROR_OUT_OF_MEMORY;
  const CUlogicalEndpointId base = s.next_le_id;
  s.next_le_id += count;
  for (cuuint32_t i = 0; i < count; ++i) {
    s.reserved_le_ids[base + i] = true;
  }
  *baseLeId = base;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLogicalEndpointIdRelease(CUlogicalEndpointId baseLeId, cuuint32_t count) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (count == 0u || baseLeId == 0u || baseLeId > 0xFFFFFFFFu - count) return CUDA_ERROR_INVALID_VALUE;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  for (cuuint32_t i = 0; i < count; ++i) {
    const CUlogicalEndpointId id = baseLeId + i;
    if (s.reserved_le_ids.find(id) == s.reserved_le_ids.end()) return CUDA_ERROR_INVALID_VALUE;
    if (s.logical_endpoints.find(id) != s.logical_endpoints.end()) return CUDA_ERROR_INVALID_VALUE;
  }
  for (cuuint32_t i = 0; i < count; ++i) {
    s.reserved_le_ids.erase(baseLeId + i);
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLogicalEndpointGetLimits(cuuint64_t* bindAlignment, cuuint64_t* maxSize,
                                            const CUlogicalEndpointProp* prop) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!bindAlignment || !maxSize || !prop) return CUDA_ERROR_INVALID_VALUE;
  const CUresult vr = validate_le_prop(prop);
  if (vr != CUDA_SUCCESS) return vr;
  *bindAlignment = static_cast<cuuint64_t>(kVmmGranularity);
  *maxSize = static_cast<cuuint64_t>(kDeviceTotalMem);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLogicalEndpointCreate(CUlogicalEndpointId leId, const CUlogicalEndpointProp* prop) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (leId == 0u || !prop) return CUDA_ERROR_INVALID_VALUE;
  const CUresult vr = validate_le_prop(prop);
  if (vr != CUDA_SUCCESS) return vr;
  if (prop->size == 0ull || (prop->size % kVmmGranularity) != 0ull || prop->size > kDeviceTotalMem) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (s.reserved_le_ids.find(leId) == s.reserved_le_ids.end()) return CUDA_ERROR_INVALID_VALUE;
  if (s.logical_endpoints.find(leId) != s.logical_endpoints.end()) return CUDA_ERROR_INVALID_VALUE;
  LogicalEndpointRecord rec;
  rec.id = leId;
  rec.type = prop->type;
  rec.device = prop->unicast.device;
  rec.size = prop->size;
  rec.ipc_handle_types = prop->ipcHandleTypes;
  rec.flags = prop->flags;
  s.logical_endpoints.emplace(leId, std::move(rec));
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLogicalEndpointAddDevice(CUlogicalEndpointId leId, CUdevice dev) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  auto it = s.logical_endpoints.find(leId);
  if (it == s.logical_endpoints.end()) return CUDA_ERROR_INVALID_VALUE;
  /* Per CUDA 13.5 spec: cuLogicalEndpointAddDevice is only valid on MULTICAST endpoints. */
  if (it->second.type != CU_LOGICAL_ENDPOINT_TYPE_MULTICAST) return CUDA_ERROR_INVALID_VALUE;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult CUDAAPI cuLogicalEndpointDestroy(CUlogicalEndpointId leId) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  auto it = s.logical_endpoints.find(leId);
  if (it == s.logical_endpoints.end()) return CUDA_ERROR_INVALID_VALUE;
  s.logical_endpoints.erase(it);
  return CUDA_SUCCESS;
}

static bool le_binding_overlaps(const std::map<uint64_t, LogicalEndpointBinding>& bindings,
                                uint64_t offset, uint64_t size) {
  if (bindings.empty() || size == 0ull) return false;
  const uint64_t end = offset + size;
  auto it = bindings.lower_bound(offset);
  if (it != bindings.end() && it->first < end) return true;
  if (it != bindings.begin()) {
    --it;
    if (it->first + it->second.size > offset) return true;
  }
  return false;
}

CUresult CUDAAPI cuLogicalEndpointBindAddr(CUlogicalEndpointId leId, CUdevice dev, cuuint64_t offset,
                                           void* ptr, cuuint64_t size, unsigned long long flags) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  if (!ptr || size == 0ull || flags != 0ull) return CUDA_ERROR_INVALID_VALUE;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  if ((offset % kVmmGranularity) != 0ull || (size % kVmmGranularity) != 0ull ||
      (addr % kVmmGranularity) != 0u) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  auto it = s.logical_endpoints.find(leId);
  if (it == s.logical_endpoints.end()) return CUDA_ERROR_INVALID_VALUE;
  LogicalEndpointRecord& ep = it->second;
  if (ep.device != dev || offset > ep.size || size > ep.size - offset) return CUDA_ERROR_INVALID_VALUE;
  if (le_binding_overlaps(ep.bindings, offset, size)) return CUDA_ERROR_INVALID_VALUE;

  /* Must refer to a live tracked VMM mapping or device/pool allocation covering [addr, addr + size). */
  bool valid_mem = false;
  if (const VmmMappingRecord* vm = s.find_vmm_mapping_locked(addr)) {
    if (addr >= vm->base && addr - vm->base <= vm->size && size <= vm->size - (addr - vm->base)) {
      valid_mem = true;
    }
  } else if (const AllocRecord* ar = s.find_alloc_locked(addr)) {
    const uintptr_t abase = reinterpret_cast<uintptr_t>(ar->ptr);
    if (ar->kind != AllocKind::HostPinned && addr >= abase &&
        addr - abase <= ar->size && size <= ar->size - (addr - abase)) {
      valid_mem = true;
    }
  }
  if (!valid_mem) return CUDA_ERROR_INVALID_VALUE;

  LogicalEndpointBinding b;
  b.offset = offset;
  b.size = size;
  b.addr = addr;
  b.is_mem_handle = false;
  ep.bindings.emplace(offset, b);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLogicalEndpointBindMem(CUlogicalEndpointId leId, CUdevice dev, cuuint64_t offset,
                                          CUmemGenericAllocationHandle memHandle, cuuint64_t memOffset,
                                          cuuint64_t size, unsigned long long flags) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  if (memHandle == 0ull || size == 0ull || flags != 0ull) return CUDA_ERROR_INVALID_VALUE;
  if ((offset % kVmmGranularity) != 0ull || (memOffset % kVmmGranularity) != 0ull ||
      (size % kVmmGranularity) != 0ull) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  auto it = s.logical_endpoints.find(leId);
  if (it == s.logical_endpoints.end()) return CUDA_ERROR_INVALID_VALUE;
  LogicalEndpointRecord& ep = it->second;
  if (ep.device != dev || offset > ep.size || size > ep.size - offset) return CUDA_ERROR_INVALID_VALUE;
  if (le_binding_overlaps(ep.bindings, offset, size)) return CUDA_ERROR_INVALID_VALUE;

  auto hit = s.vmm_handles.find(memHandle);
  if (hit == s.vmm_handles.end() || hit->second.refcount == 0) return CUDA_ERROR_INVALID_VALUE;
  if (memOffset > hit->second.size || size > hit->second.size - memOffset) return CUDA_ERROR_INVALID_VALUE;

  LogicalEndpointBinding b;
  b.offset = offset;
  b.size = size;
  b.mem_handle = memHandle;
  b.mem_offset = memOffset;
  b.is_mem_handle = true;
  ep.bindings.emplace(offset, b);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLogicalEndpointUnbind(CUlogicalEndpointId leId, CUdevice dev,
                                         cuuint64_t offset, cuuint64_t size) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  if (size == 0ull || (offset % kVmmGranularity) != 0ull || (size % kVmmGranularity) != 0ull) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  auto it = s.logical_endpoints.find(leId);
  if (it == s.logical_endpoints.end()) return CUDA_ERROR_INVALID_VALUE;
  LogicalEndpointRecord& ep = it->second;
  if (ep.device != dev || offset > ep.size || size > ep.size - offset) return CUDA_ERROR_INVALID_VALUE;

  /* Per CUDA 13.5 spec: offset must match an existing binding start, and [offset, offset + size)
     must fully enclose all covered bindings without partially cutting any binding. */
  const uint64_t end = offset + size;
  auto bit = ep.bindings.find(offset);
  if (bit == ep.bindings.end()) return CUDA_ERROR_INVALID_VALUE;
  std::vector<uint64_t> to_erase;
  for (auto cur = bit; cur != ep.bindings.end() && cur->first < end; ++cur) {
    if (cur->first + cur->second.size > end) return CUDA_ERROR_INVALID_VALUE;
    to_erase.push_back(cur->first);
  }
  if (to_erase.empty()) return CUDA_ERROR_INVALID_VALUE;
  for (uint64_t k : to_erase) ep.bindings.erase(k);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLogicalEndpointExport(void* handle, CUlogicalEndpointId leId,
                                         CUlogicalEndpointIpcHandleType handleType) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!handle) return CUDA_ERROR_INVALID_VALUE;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (s.logical_endpoints.find(leId) == s.logical_endpoints.end()) return CUDA_ERROR_INVALID_VALUE;
  if (handleType == CU_LOGICAL_ENDPOINT_IPC_HANDLE_TYPE_FABRIC) return CUDA_ERROR_NOT_SUPPORTED;
  return CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuLogicalEndpointImport(CUlogicalEndpointId leId, const void* handle,
                                         CUlogicalEndpointIpcHandleType handleType) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!handle || leId == 0u) return CUDA_ERROR_INVALID_VALUE;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (s.reserved_le_ids.find(leId) == s.reserved_le_ids.end()) return CUDA_ERROR_INVALID_VALUE;
  if (s.logical_endpoints.find(leId) != s.logical_endpoints.end()) return CUDA_ERROR_INVALID_VALUE;
  if (handleType == CU_LOGICAL_ENDPOINT_IPC_HANDLE_TYPE_FABRIC) return CUDA_ERROR_NOT_SUPPORTED;
  return CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuLogicalEndpointQuery(CUlogicalEndpointId leId, cuuint32_t count, int* queryStatus) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  if (!queryStatus || count == 0u || leId == 0u || leId > 0xFFFFFFFFu - count) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  bool all_ready = true;
  for (cuuint32_t i = 0; i < count; ++i) {
    const CUlogicalEndpointId id = leId + i;
    if (s.reserved_le_ids.find(id) == s.reserved_le_ids.end()) return CUDA_ERROR_INVALID_VALUE;
    if (s.logical_endpoints.find(id) == s.logical_endpoints.end()) all_ready = false;
  }
  *queryStatus = all_ready ? 1 : 0;
  return CUDA_SUCCESS;
}

}  // extern "C"

/* ============================================================================================
 * PR 8: Driver Module/Library/Kernel & Runtime Library/Kernel Management
 * ============================================================================================ */

namespace {

static size_t ptx_type_size(const std::string& tok) {
  if (tok == ".b8" || tok == ".u8" || tok == ".s8") return 1u;
  if (tok == ".b16" || tok == ".u16" || tok == ".s16" || tok == ".f16") return 2u;
  if (tok == ".b32" || tok == ".u32" || tok == ".s32" || tok == ".f32") return 4u;
  if (tok == ".b64" || tok == ".u64" || tok == ".s64" || tok == ".f64") return 8u;
  if (tok == ".b128") return 16u;
  return 0u;
}

static std::string strip_ptx_comments(const std::string& src) {
  std::string out;
  out.reserve(src.size());
  size_t i = 0;
  while (i < src.size()) {
    if (i + 1 < src.size() && src[i] == '/' && src[i + 1] == '/') {
      i += 2;
      while (i < src.size() && src[i] != '\n') ++i;
    } else if (i + 1 < src.size() && src[i] == '/' && src[i + 1] == '*') {
      i += 2;
      while (i + 1 < src.size() && !(src[i] == '*' && src[i + 1] == '/')) ++i;
      if (i + 1 < src.size()) i += 2;
      out.push_back(' ');
    } else {
      out.push_back(src[i++]);
    }
  }
  return out;
}

static std::vector<std::string> split_ws(const std::string& s) {
  std::vector<std::string> toks;
  size_t i = 0;
  while (i < s.size()) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
    if (i >= s.size()) break;
    size_t j = i;
    while (j < s.size() && s[j] != ' ' && s[j] != '\t' && s[j] != '\r' && s[j] != '\n') ++j;
    toks.push_back(s.substr(i, j - i));
    i = j;
  }
  return toks;
}

struct ParsedPtxKernel {
  std::string name;
  std::vector<KernelParamInfo> params;
  bool body_is_noop = true;
};

struct ParsedPtxModule {
  int ptx_version = 85;
  std::vector<ParsedPtxKernel> kernels;
  std::vector<ParsedPtxGlobal> globals;
};

static bool parse_ptx_initializer(const std::string& token, const std::string& type,
                                  size_t elem_size, uint64_t& bits) {
  if (type == ".f32" || type == ".f64") {
    const char* begin = token.data();
    const char* end = begin + token.size();
    if (token.size() >= 2 && token[0] == '0') {
      const char prefix = token[1];
      if (prefix == 'f' || prefix == 'F' || prefix == 'd' || prefix == 'D') {
        const bool single = prefix == 'f' || prefix == 'F';
        if (single != (type == ".f32") || token.size() != 2 + 2 * elem_size) return false;
        const auto result = std::from_chars(begin + 2, end, bits, 16);
        return result.ec == std::errc{} && result.ptr == end;
      }
    }
    if (*begin == '+') {
      ++begin;
      if (begin == end || *begin == '-') return false;
    }
    const char* digits = begin + (begin != end && *begin == '-');
    if (digits == end || (!isdigit(static_cast<unsigned char>(*digits)) && *digits != '.')) return false;
    double value = 0;
    const auto result = std::from_chars(begin, end, value);
    if (result.ec != std::errc{} || result.ptr != end) return false;
    if (type == ".f64") {
      memcpy(&bits, &value, sizeof(value));
      return true;
    }

    // PTX decimal literals are parsed as binary64 before narrowing. Use the
    // default floating-point environment and restore the caller's settings.
    std::fenv_t saved;
    if (std::fegetenv(&saved) != 0 || std::fesetenv(FE_DFL_ENV) != 0) return false;
    volatile double source = value;
    volatile float rounded = static_cast<float>(source);
    const float narrow = rounded;
    uint32_t narrow_bits = 0;
    memcpy(&narrow_bits, &narrow, sizeof(narrow_bits));
    if (std::fesetenv(&saved) != 0) return false;
    bits = narrow_bits;
    return true;
  }

  if (type == ".f16" || elem_size > sizeof(bits)) return false;
  char* end = nullptr;
  errno = 0;
  bits = strtoull(token.c_str(), &end, 0);
  return errno != ERANGE && end != token.c_str() && *end == '\0';
}

static bool parse_ptx_module(const char* text, ParsedPtxModule& out) {
  if (!text) return false;
  const size_t max_scan = 4u * 1024u * 1024u;
  size_t len = 0;
  while (len < max_scan && text[len] != '\0') {
    unsigned char c = static_cast<unsigned char>(text[len]);
    if (c < 9u || (c > 13u && c < 32u) || c >= 127u) return false;
    ++len;
  }
  if (len == 0 || len == max_scan) return false;
  const std::string clean = strip_ptx_comments(std::string(text, len));

  const size_t vpos = clean.find(".version");
  const size_t tpos = clean.find(".target");
  if (vpos == std::string::npos || tpos == std::string::npos) return false;
  {
    const char* p = clean.c_str() + vpos + 8;
    while (*p == ' ' || *p == '\t') ++p;
    int maj = 0, min = 0;
    if (sscanf(p, "%d.%d", &maj, &min) != 2 || maj <= 0 || min < 0) return false;
    out.ptx_version = maj * 10 + min;
  }
  {
    const char* p = clean.c_str() + tpos + 7;
    while (*p == ' ' || *p == '\t') ++p;
    if (strncmp(p, "sm_", 3) != 0) return false;
  }

  size_t pos = 0;
  int brace_depth = 0;
  while (pos < clean.size()) {
    if (clean[pos] == '{') {
      ++brace_depth;
      ++pos;
      continue;
    }
    if (clean[pos] == '}') {
      if (brace_depth > 0) --brace_depth;
      ++pos;
      continue;
    }
    if (brace_depth > 0) {
      ++pos;
      continue;
    }
    if (clean.compare(pos, 6, ".entry") == 0 &&
        (pos == 0 || clean[pos - 1] == ' ' || clean[pos - 1] == '\t' || clean[pos - 1] == '\n' || clean[pos - 1] == ';') &&
        (pos + 6 < clean.size() && (clean[pos + 6] == ' ' || clean[pos + 6] == '\t' || clean[pos + 6] == '\n'))) {
      size_t p = pos + 6;
      while (p < clean.size() && (clean[p] == ' ' || clean[p] == '\t' || clean[p] == '\n' || clean[p] == '\r')) ++p;
      size_t nstart = p;
      while (p < clean.size() && (isalnum(static_cast<unsigned char>(clean[p])) || clean[p] == '_' || clean[p] == '$')) ++p;
      if (p == nstart) return false;
      ParsedPtxKernel k;
      k.name = clean.substr(nstart, p - nstart);
      while (p < clean.size() && (clean[p] == ' ' || clean[p] == '\t' || clean[p] == '\n' || clean[p] == '\r')) ++p;
      if (p < clean.size() && clean[p] == '(') {
        size_t close_p = clean.find(')', p + 1);
        if (close_p == std::string::npos) return false;
        const std::string plist = clean.substr(p + 1, close_p - (p + 1));
        size_t cur_off = 0;
        size_t seg_start = 0;
        while (seg_start <= plist.size()) {
          size_t comma = plist.find(',', seg_start);
          if (comma == std::string::npos) comma = plist.size();
          const std::string item = plist.substr(seg_start, comma - seg_start);
          const auto toks = split_ws(item);
          if (!toks.empty()) {
            size_t explicit_align = 0;
            size_t elem_sz = 0;
            size_t vec_mul = 1;
            size_t arr_cnt = 1;
            for (size_t ti = 0; ti < toks.size(); ++ti) {
              const std::string& tk = toks[ti];
              if (tk == ".align" && ti + 1 < toks.size()) {
                explicit_align = static_cast<size_t>(strtoull(toks[++ti].c_str(), nullptr, 0));
              } else if (tk == ".v2") {
                vec_mul = 2;
              } else if (tk == ".v4") {
                vec_mul = 4;
              } else if (ptx_type_size(tk) > 0) {
                elem_sz = ptx_type_size(tk);
              } else {
                const size_t lb = tk.find('[');
                const size_t rb = tk.find(']');
                if (lb != std::string::npos && rb != std::string::npos && rb > lb + 1) {
                  arr_cnt = static_cast<size_t>(strtoull(tk.substr(lb + 1, rb - lb - 1).c_str(), nullptr, 0));
                  if (arr_cnt == 0) arr_cnt = 1;
                }
              }
            }
            if (elem_sz > 0) {
              const size_t unit_size = elem_sz * vec_mul;
              const size_t al = explicit_align > 0 ? explicit_align : unit_size;
              if ((al & (al - 1u)) != 0 || cur_off > SIZE_MAX - (al - 1u) ||
                  arr_cnt > SIZE_MAX / unit_size) return false;
              const size_t sz = unit_size * arr_cnt;
              if (al > 1u) cur_off = (cur_off + al - 1u) & ~(al - 1u);
              if (sz > SIZE_MAX - cur_off) return false;
              k.params.push_back(KernelParamInfo{cur_off, sz});
              cur_off += sz;
            }
          }
          if (comma == plist.size()) break;
          seg_start = comma + 1;
        }
        pos = close_p + 1;
      } else {
        pos = p;
      }
      {
        size_t bp = pos;
        while (bp < clean.size() && clean[bp] != '{' && clean[bp] != ';') ++bp;
        if (bp < clean.size() && clean[bp] == '{') {
          size_t depth = 1;
          size_t bstart = bp + 1;
          ++bp;
          while (bp < clean.size() && depth > 0) {
            if (clean[bp] == '{') ++depth;
            else if (clean[bp] == '}') --depth;
            ++bp;
          }
          if (depth == 0) {
            const std::string body = clean.substr(bstart, (bp - 1) - bstart);
            const auto btoks = split_ws(body);
            bool noop = true;
            for (const auto& bt : btoks) {
              if (bt != "ret;" && bt != "ret" && bt != ";") {
                noop = false;
                break;
              }
            }
            k.body_is_noop = noop;
            pos = bp;
          }
        }
      }
      out.kernels.push_back(std::move(k));
      continue;
    }

    const bool is_glob = clean.compare(pos, 7, ".global") == 0 &&
                         (pos == 0 || clean[pos - 1] == ' ' || clean[pos - 1] == '\t' || clean[pos - 1] == '\n' || clean[pos - 1] == ';') &&
                         (pos + 7 < clean.size() && (clean[pos + 7] == ' ' || clean[pos + 7] == '\t'));
    const bool is_const = !is_glob && clean.compare(pos, 6, ".const") == 0 &&
                          (pos == 0 || clean[pos - 1] == ' ' || clean[pos - 1] == '\t' || clean[pos - 1] == '\n' || clean[pos - 1] == ';') &&
                          (pos + 6 < clean.size() && (clean[pos + 6] == ' ' || clean[pos + 6] == '\t'));
    if (is_glob || is_const) {
      size_t semi = clean.find(';', pos);
      if (semi == std::string::npos) return false;
      const std::string decl = clean.substr(pos, semi - pos);
      const size_t eq = decl.find('=');
      const std::string lhs = (eq == std::string::npos) ? decl : decl.substr(0, eq);
      const auto toks = split_ws(lhs);
      ParsedPtxGlobal g;
      std::string type;
      for (size_t ti = 1; ti < toks.size(); ++ti) {
        const std::string& tk = toks[ti];
        if (tk == ".align" && ti + 1 < toks.size()) {
          ++ti;
        } else if (tk.find(".attribute") == 0) {
          if (tk.find(".managed") != std::string::npos) {
            g.is_managed = true;
          } else if (ti + 1 < toks.size() && toks[ti + 1].find(".managed") != std::string::npos) {
            g.is_managed = true;
            ++ti;
          }
        } else if (tk[0] == '.') {
          const size_t es = ptx_type_size(tk);
          if (es > 0) {
            g.elem_size = es;
            type = tk;
          }
        } else {
          const size_t lb = tk.find('[');
          const size_t rb = tk.find(']');
          if (lb != std::string::npos && rb != std::string::npos && rb > lb + 1) {
            g.name = tk.substr(0, lb);
            g.count = static_cast<size_t>(strtoull(tk.substr(lb + 1, rb - lb - 1).c_str(), nullptr, 0));
            if (g.count == 0) g.count = 1;
          } else {
            g.name = tk;
            g.count = 1;
          }
        }
      }
      if (!g.name.empty() && g.elem_size > 0) {
        if (g.count > SIZE_MAX / g.elem_size) return false;
        if (eq != std::string::npos) {
          std::string rhs = decl.substr(eq + 1);
          for (char& ch : rhs) {
            if (ch == '{' || ch == '}' || ch == ',') ch = ' ';
          }
          for (const auto& vt : split_ws(rhs)) {
            uint64_t bits = 0;
            if (g.init_vals.size() == g.count || !parse_ptx_initializer(vt, type, g.elem_size, bits)) return false;
            g.init_vals.push_back(bits);
          }
          if (g.init_vals.empty()) return false;
        }
        out.globals.push_back(std::move(g));
      }
      pos = semi + 1;
      continue;
    }
    ++pos;
  }
  return true;
}

static CUresult materialize_library_for_context_locked(RuntimeState& s, LibraryModuleRecord& lib, CUcontext ctx,
                                                       ModuleInstanceRecord** out_mod) {
  if (!ctx) return CUDA_ERROR_INVALID_CONTEXT;
  auto existing = lib.context_modules.find(ctx);
  if (existing != lib.context_modules.end()) {
    auto mit = s.modules.find(existing->second);
    if (mit != s.modules.end()) {
      if (out_mod) *out_mod = &mit->second;
      return CUDA_SUCCESS;
    }
    lib.context_modules.erase(existing);
  }

  ModuleInstanceRecord mod;
  mod.mod_handle = reinterpret_cast<CUmodule>(static_cast<uintptr_t>(s.next_mod_handle));
  s.next_mod_handle += 8u;
  mod.lib_handle = lib.lib_handle;
  mod.context = ctx;
  mod.owned_by_library = lib.is_library;

  for (const auto& g : lib.parsed_globals) {
    const size_t total_bytes = g.elem_size * g.count;
    void* dptr = nullptr;
    const cudaError_t ae = do_alloc_locked(s, &dptr, total_bytes, AllocKind::Device, 0u, ctx);
    if (ae != cudaSuccess) {
      for (const auto& kv : mod.globals) {
        if (kv.second.dev_ptr) (void)do_free_locked(s, kv.second.dev_ptr, false);
      }
      return rt_to_cu(ae);
    }
    memset(dptr, 0, total_bytes);
    uint8_t* dst = static_cast<uint8_t*>(dptr);
    for (size_t i = 0; i < g.count && i < g.init_vals.size(); ++i) {
      const uint64_t v = g.init_vals[i];
      for (size_t b = 0; b < g.elem_size; ++b) {
        dst[i * g.elem_size + b] = static_cast<uint8_t>((v >> (8u * b)) & 0xFFu);
      }
    }
    mod.globals.emplace(g.name, ModuleGlobalRecord{g.name, dptr, total_bytes});
  }

  for (CUkernel kh : lib.kernels) {
    const KernelRecord& krec = s.kernels.at(kh);
    KernelRecord frec = krec;
    frec.func_handle = reinterpret_cast<CUfunction>(static_cast<uintptr_t>(s.next_func_handle));
    s.next_func_handle += 8u;
    frec.module = mod.mod_handle;
    frec.overridden_attr_mask = 0;
    frec.cache_config_overridden = false;
    mod.functions.push_back(frec.func_handle);
    mod.functions_by_name[frec.name] = frec.func_handle;
    mod.func_by_kernel[kh] = frec.func_handle;
    s.functions.emplace(frec.func_handle, std::move(frec));
  }

  const CUmodule mh = mod.mod_handle;
  lib.context_modules[ctx] = mh;
  auto ins = s.modules.emplace(mh, std::move(mod));
  if (out_mod) *out_mod = &ins.first->second;
  return CUDA_SUCCESS;
}

static CUresult unload_module_instance_locked(RuntimeState& s, CUmodule hmod) {
  if (!hmod) return CUDA_ERROR_INVALID_HANDLE;
  auto mit = s.modules.find(hmod);
  if (mit == s.modules.end()) return CUDA_ERROR_INVALID_HANDLE;
  const CUlibrary lib_h = mit->second.lib_handle;
  const CUcontext ctx = mit->second.context;
  const bool owned_by_lib = mit->second.owned_by_library;

  for (const auto& kv : mit->second.globals) {
    if (kv.second.dev_ptr) (void)do_free_locked(s, kv.second.dev_ptr, false);
  }
  for (CUfunction fh : mit->second.functions) {
    s.functions.erase(fh);
  }
  s.modules.erase(mit);

  auto lit = s.libraries.find(lib_h);
  if (lit != s.libraries.end()) {
    auto cit = lit->second.context_modules.find(ctx);
    if (cit != lit->second.context_modules.end() && cit->second == hmod) {
      lit->second.context_modules.erase(cit);
    }
    if (!owned_by_lib) {
      for (const auto& kv : lit->second.managed_globals) {
        if (kv.second.dev_ptr) (void)do_free_locked(s, kv.second.dev_ptr, false);
      }
      for (CUkernel kh : lit->second.kernels) {
        s.kernels.erase(kh);
      }
      s.libraries.erase(lit);
    }
  }
  return CUDA_SUCCESS;
}

static CUresult load_ptx_library_locked(RuntimeState& s, const char* ptx_text, bool is_library, CUcontext ctx,
                                        CUlibrary* out_lib, CUmodule* out_mod) {
  ParsedPtxModule parsed;
  if (!parse_ptx_module(ptx_text, parsed)) return CUDA_ERROR_INVALID_IMAGE;

  LibraryModuleRecord rec;
  rec.lib_handle = reinterpret_cast<CUlibrary>(static_cast<uintptr_t>(s.next_lib_handle));
  s.next_lib_handle += 8u;
  rec.is_library = is_library;
  for (auto& g : parsed.globals) {
    if (g.is_managed) {
      const size_t total_bytes = g.elem_size * g.count;
      void* dptr = nullptr;
      const cudaError_t ae = do_alloc_locked(s, &dptr, total_bytes, AllocKind::Managed, CU_MEM_ATTACH_GLOBAL, nullptr);
      if (ae != cudaSuccess) {
        for (const auto& kv : rec.managed_globals) {
          if (kv.second.dev_ptr) (void)do_free_locked(s, kv.second.dev_ptr, false);
        }
        return rt_to_cu(ae);
      }
      auto ait = s.allocs.find(reinterpret_cast<uintptr_t>(dptr));
      if (ait != s.allocs.end()) ait->second.is_library_managed = true;
      memset(dptr, 0, total_bytes);
      uint8_t* dst = static_cast<uint8_t*>(dptr);
      for (size_t i = 0; i < g.count && i < g.init_vals.size(); ++i) {
        const uint64_t v = g.init_vals[i];
        for (size_t b = 0; b < g.elem_size; ++b) {
          dst[i * g.elem_size + b] = static_cast<uint8_t>((v >> (8u * b)) & 0xFFu);
        }
      }
      rec.managed_globals.emplace(g.name, ModuleGlobalRecord{g.name, dptr, total_bytes});
    } else {
      rec.parsed_globals.push_back(std::move(g));
    }
  }

  for (const auto& pk : parsed.kernels) {
    KernelRecord kr;
    kr.handle = reinterpret_cast<CUkernel>(static_cast<uintptr_t>(s.next_kern_handle));
    s.next_kern_handle += 8u;
    kr.library = rec.lib_handle;
    kr.name = pk.name;
    kr.params = pk.params;
    kr.body_is_noop = pk.body_is_noop;
    kr.ptx_version = parsed.ptx_version;
    rec.kernels.push_back(kr.handle);
    rec.kernels_by_name[kr.name] = kr.handle;
    s.kernels.emplace(kr.handle, std::move(kr));
  }

  const CUlibrary lh = rec.lib_handle;
  auto ins = s.libraries.emplace(lh, std::move(rec));
  if (!is_library) {
    ModuleInstanceRecord* mod = nullptr;
    const CUresult mr = materialize_library_for_context_locked(s, ins.first->second, ctx, &mod);
    if (mr != CUDA_SUCCESS) {
      for (CUkernel kh : ins.first->second.kernels) s.kernels.erase(kh);
      s.libraries.erase(ins.first);
      return mr;
    }
    if (out_mod) *out_mod = mod->mod_handle;
  }
  if (out_lib) *out_lib = lh;
  return CUDA_SUCCESS;
}

static CUresult load_ptx_from_file_locked(RuntimeState& s, const char* path, bool is_library, CUcontext ctx,
                                          CUlibrary* out_lib, CUmodule* out_mod) {
  if (!path || path[0] == '\0') return CUDA_ERROR_INVALID_VALUE;
  FILE* fp = fopen(path, "rb");
  if (!fp) return CUDA_ERROR_FILE_NOT_FOUND;
  if (fseek(fp, 0, SEEK_END) != 0) {
    fclose(fp);
    return CUDA_ERROR_FILE_NOT_FOUND;
  }
  const long fsz = ftell(fp);
  if (fsz <= 0 || fsz > 4l * 1024l * 1024l) {
    fclose(fp);
    return CUDA_ERROR_INVALID_IMAGE;
  }
  rewind(fp);
  std::string buf(static_cast<size_t>(fsz), '\0');
  const size_t rd = fread(&buf[0], 1, static_cast<size_t>(fsz), fp);
  fclose(fp);
  if (rd != static_cast<size_t>(fsz)) return CUDA_ERROR_FILE_NOT_FOUND;
  return load_ptx_library_locked(s, buf.c_str(), is_library, ctx, out_lib, out_mod);
}

static CUresult unload_library_locked(RuntimeState& s, CUlibrary lib) {
  if (!lib) return CUDA_ERROR_INVALID_HANDLE;
  auto it = s.libraries.find(lib);
  if (it == s.libraries.end()) return CUDA_ERROR_INVALID_HANDLE;
  std::vector<CUmodule> mods;
  mods.reserve(it->second.context_modules.size());
  for (const auto& kv : it->second.context_modules) mods.push_back(kv.second);
  for (CUmodule mh : mods) {
    (void)unload_module_instance_locked(s, mh);
  }
  it = s.libraries.find(lib);
  if (it != s.libraries.end()) {
    for (const auto& kv : it->second.managed_globals) {
      if (kv.second.dev_ptr) (void)do_free_locked(s, kv.second.dev_ptr, false);
    }
    for (CUkernel kh : it->second.kernels) {
      s.kernels.erase(kh);
    }
    s.libraries.erase(it);
  }
  return CUDA_SUCCESS;
}

static void unload_context_modules_locked(RuntimeState& s, CUcontext context) {
  std::vector<CUmodule> mods;
  for (const auto& kv : s.modules) {
    if (kv.second.context == context) mods.push_back(kv.first);
  }
  for (CUmodule mh : mods) {
    (void)unload_module_instance_locked(s, mh);
  }
}

static CUresult kernel_get_attr_locked(const KernelRecord& kr, CUfunction_attribute attrib, int* pi) {
  switch (attrib) {
    case CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: *pi = kr.max_threads_per_block; return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: *pi = kr.shared_size_bytes; return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES: *pi = kr.const_size_bytes; return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: *pi = kr.local_size_bytes; return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_NUM_REGS: *pi = kr.num_regs; return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_PTX_VERSION: *pi = kr.ptx_version; return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_BINARY_VERSION: *pi = kr.binary_version; return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_CACHE_MODE_CA: *pi = kr.cache_mode_ca; return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: *pi = kr.max_dynamic_shared_size_bytes; return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: *pi = kr.preferred_shared_memory_carveout; return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_CLUSTER_SIZE_MUST_BE_SET: *pi = kr.cluster_size_must_be_set; return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH: *pi = kr.required_cluster_width; return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT: *pi = kr.required_cluster_height; return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH: *pi = kr.required_cluster_depth; return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED: *pi = kr.non_portable_cluster_size_allowed; return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE: *pi = kr.cluster_scheduling_policy_preference; return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_DEVICE_NODE_UPDATE_SUPPORTED: *pi = kr.device_node_update_supported; return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_SHARED_MEMORY_MODE: *pi = kr.shared_memory_mode; return CUDA_SUCCESS;
    default: return CUDA_ERROR_INVALID_VALUE;
  }
}

static CUresult kernel_set_attr_locked(KernelRecord& kr, CUfunction_attribute attrib, int val) {
  switch (attrib) {
    case CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES:
      if (val < 0 || val > 101376) return CUDA_ERROR_INVALID_VALUE;
      kr.max_dynamic_shared_size_bytes = val;
      return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT:
      if (val != -1 && (val < 0 || val > 100)) return CUDA_ERROR_INVALID_VALUE;
      kr.preferred_shared_memory_carveout = val;
      return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_CLUSTER_SIZE_MUST_BE_SET:
      kr.cluster_size_must_be_set = val ? 1 : 0;
      return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH:
      if (val < 0) return CUDA_ERROR_INVALID_VALUE;
      kr.required_cluster_width = val;
      return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT:
      if (val < 0) return CUDA_ERROR_INVALID_VALUE;
      kr.required_cluster_height = val;
      return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH:
      if (val < 0) return CUDA_ERROR_INVALID_VALUE;
      kr.required_cluster_depth = val;
      return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED:
      kr.non_portable_cluster_size_allowed = val ? 1 : 0;
      return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE:
      if (val < 0 || val > 2) return CUDA_ERROR_INVALID_VALUE;
      kr.cluster_scheduling_policy_preference = val;
      return CUDA_SUCCESS;
    case CU_FUNC_ATTRIBUTE_SHARED_MEMORY_MODE:
      kr.shared_memory_mode = val;
      return CUDA_SUCCESS;
    default:
      return CUDA_ERROR_INVALID_VALUE;
  }
}

static CUresult kernel_set_attr_propagate_locked(RuntimeState& s, KernelRecord& kr,
                                                 CUfunction_attribute attrib, int val) {
  const CUresult r = kernel_set_attr_locked(kr, attrib, val);
  if (r != CUDA_SUCCESS) return r;
  const uint64_t bit = (static_cast<unsigned>(attrib) < 64u) ? (uint64_t(1) << static_cast<unsigned>(attrib)) : 0u;
  if (kr.library != nullptr) {
    auto lit = s.libraries.find(kr.library);
    if (lit != s.libraries.end()) {
      for (const auto& kv : lit->second.context_modules) {
        auto mit = s.modules.find(kv.second);
        if (mit == s.modules.end()) continue;
        auto fkit = mit->second.func_by_kernel.find(kr.handle);
        if (fkit == mit->second.func_by_kernel.end()) continue;
        auto fit = s.functions.find(fkit->second);
        if (fit != s.functions.end() && (fit->second.overridden_attr_mask & bit) == 0u) {
          (void)kernel_set_attr_locked(fit->second, attrib, val);
        }
      }
    }
  } else if (kr.func_handle != nullptr) {
    auto fit = s.functions.find(kr.func_handle);
    if (fit != s.functions.end() && (fit->second.overridden_attr_mask & bit) == 0u) {
      (void)kernel_set_attr_locked(fit->second, attrib, val);
    }
  }
  return CUDA_SUCCESS;
}

}  // namespace

extern "C" {

CUresult CUDAAPI cuModuleGetLoadingMode(CUmoduleLoadingMode* mode) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!mode) return CUDA_ERROR_INVALID_VALUE;
  const char* env = getenv("CUDA_MODULE_LOADING");
  if (env && strcmp(env, "EAGER") == 0) {
    *mode = CU_MODULE_EAGER_LOADING;
  } else {
    *mode = CU_MODULE_LAZY_LOADING;
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuModuleLoad(CUmodule* module, const char* fname) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!module || !fname) return CUDA_ERROR_INVALID_VALUE;
  return load_ptx_from_file_locked(s, fname, false, g_tls.ctx_stack.back(), nullptr, module);
}

CUresult CUDAAPI cuModuleLoadData(CUmodule* module, const void* image) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!module || !image) return CUDA_ERROR_INVALID_VALUE;
  return load_ptx_library_locked(s, static_cast<const char*>(image), false, g_tls.ctx_stack.back(), nullptr, module);
}

CUresult CUDAAPI cuModuleLoadDataEx(CUmodule* module, const void* image, unsigned int numOptions,
                                    CUjit_option* options, void** optionValues) {
  if (numOptions > 0 && (!options || !optionValues)) return CUDA_ERROR_INVALID_VALUE;
  char* info_buf = nullptr;
  int info_sz_idx = -1;
  size_t info_cap = 0;
  char* err_buf = nullptr;
  int err_sz_idx = -1;
  size_t err_cap = 0;
  int wall_idx = -1;
  for (unsigned int i = 0; i < numOptions; ++i) {
    const int opt = static_cast<int>(options[i]);
    if (opt < 0 || opt >= static_cast<int>(CU_JIT_NUM_OPTIONS)) return CUDA_ERROR_INVALID_VALUE;
    switch (options[i]) {
      case CU_JIT_INFO_LOG_BUFFER:
        info_buf = static_cast<char*>(optionValues[i]);
        break;
      case CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES:
        info_sz_idx = static_cast<int>(i);
        info_cap = reinterpret_cast<uintptr_t>(optionValues[i]);
        break;
      case CU_JIT_ERROR_LOG_BUFFER:
        err_buf = static_cast<char*>(optionValues[i]);
        break;
      case CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES:
        err_sz_idx = static_cast<int>(i);
        err_cap = reinterpret_cast<uintptr_t>(optionValues[i]);
        break;
      case CU_JIT_WALL_TIME:
        wall_idx = static_cast<int>(i);
        break;
      default:
        break;
    }
  }
  const CUresult r = cuModuleLoadData(module, image);
  if (info_buf && info_cap > 0) info_buf[0] = '\0';
  if (info_sz_idx >= 0) optionValues[info_sz_idx] = reinterpret_cast<void*>(static_cast<uintptr_t>(0u));
  if (r == CUDA_SUCCESS) {
    if (err_buf && err_cap > 0) err_buf[0] = '\0';
    if (err_sz_idx >= 0) optionValues[err_sz_idx] = reinterpret_cast<void*>(static_cast<uintptr_t>(0u));
  } else {
    const char* msg = "ptxas error : invalid PTX module image";
    const size_t msg_len = strlen(msg);
    size_t written = 0;
    if (err_buf && err_cap > 0) {
      written = (msg_len < err_cap - 1) ? msg_len : (err_cap - 1);
      memcpy(err_buf, msg, written);
      err_buf[written] = '\0';
    }
    if (err_sz_idx >= 0) optionValues[err_sz_idx] = reinterpret_cast<void*>(static_cast<uintptr_t>(written));
  }
  if (wall_idx >= 0) {
    const float elapsed_ms = 0.0f;
    uintptr_t bits = 0;
    memcpy(&bits, &elapsed_ms, sizeof(elapsed_ms));
    optionValues[wall_idx] = reinterpret_cast<void*>(bits);
  }
  return r;
}

CUresult CUDAAPI cuModuleLoadFatBinary(CUmodule* module, const void* fatCubin) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!module || !fatCubin) return CUDA_ERROR_INVALID_VALUE;
  return load_ptx_library_locked(s, static_cast<const char*>(fatCubin), false, g_tls.ctx_stack.back(), nullptr, module);
}

CUresult CUDAAPI cuModuleUnload(CUmodule hmod) {
  if (!hmod) return CUDA_ERROR_INVALID_HANDLE;
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  {  // beside a recording it is refused and ends it, before the arguments are looked at (gpuq job 2577)
    const cudaError_t refused = check_capture_global_sync_locked(s);
    if (refused != cudaSuccess) return rt_to_cu(refused);
  }
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  auto mit = s.modules.find(hmod);
  if (mit == s.modules.end()) return CUDA_ERROR_INVALID_HANDLE;
  if (mit->second.owned_by_library) return CUDA_ERROR_NOT_PERMITTED;
  return unload_module_instance_locked(s, hmod);
}

CUresult CUDAAPI cuModuleGetFunction(CUfunction* hfunc, CUmodule hmod, const char* name) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!hfunc || !name) return CUDA_ERROR_INVALID_VALUE;
  auto mit = s.modules.find(hmod);
  if (mit == s.modules.end()) return CUDA_ERROR_INVALID_HANDLE;
  auto fit = mit->second.functions_by_name.find(name);
  if (fit == mit->second.functions_by_name.end()) {
    *hfunc = nullptr;  // an unknown name clears the output, an unknown module keeps it (gpuq job 2677)
    return CUDA_ERROR_NOT_FOUND;
  }
  *hfunc = fit->second;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuModuleGetFunctionCount(unsigned int* count, CUmodule mod) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!count) return CUDA_ERROR_INVALID_VALUE;
  auto mit = s.modules.find(mod);
  if (mit == s.modules.end()) return CUDA_ERROR_INVALID_HANDLE;
  *count = static_cast<unsigned int>(mit->second.functions.size());
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuModuleEnumerateFunctions(CUfunction* functions, unsigned int numFunctions, CUmodule mod) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (numFunctions > 0 && !functions) return CUDA_ERROR_INVALID_VALUE;
  auto mit = s.modules.find(mod);
  if (mit == s.modules.end()) return CUDA_ERROR_INVALID_HANDLE;
  const size_t n = mit->second.functions.size() < numFunctions ? mit->second.functions.size() : numFunctions;
  for (size_t i = 0; i < n; ++i) {
    functions[i] = mit->second.functions[i];
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuModuleGetGlobal_v2(CUdeviceptr* dptr, size_t* bytes, CUmodule hmod, const char* name) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if ((!dptr && !bytes) || !name) return CUDA_ERROR_INVALID_VALUE;
  // Both outputs are cleared before the module is looked at: a null, unloaded or unknown module and an unknown name
  // leave 0 there (gpuq job 2677).
  if (dptr) *dptr = 0;
  if (bytes) *bytes = 0;
  auto mit = s.modules.find(hmod);
  if (mit == s.modules.end()) return CUDA_ERROR_INVALID_HANDLE;
  auto git = mit->second.globals.find(name);
  if (git == mit->second.globals.end()) {
    auto lit = s.libraries.find(mit->second.lib_handle);
    if (lit != s.libraries.end()) {
      auto mgit = lit->second.managed_globals.find(name);
      if (mgit != lit->second.managed_globals.end()) {
        if (dptr) *dptr = reinterpret_cast<CUdeviceptr>(mgit->second.dev_ptr);
        if (bytes) *bytes = mgit->second.size;
        return CUDA_SUCCESS;
      }
    }
    return CUDA_ERROR_NOT_FOUND;
  }
  if (dptr) *dptr = reinterpret_cast<CUdeviceptr>(git->second.dev_ptr);
  if (bytes) *bytes = git->second.size;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuModuleGetTexRef(CUtexref* pTexRef, CUmodule hmod, const char* name) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!pTexRef || !name) return CUDA_ERROR_INVALID_VALUE;
  if (s.modules.find(hmod) == s.modules.end()) return CUDA_ERROR_INVALID_HANDLE;
  return CUDA_ERROR_NOT_FOUND;
}

CUresult CUDAAPI cuModuleGetSurfRef(CUsurfref* pSurfRef, CUmodule hmod, const char* name) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!pSurfRef || !name) return CUDA_ERROR_INVALID_VALUE;
  if (s.modules.find(hmod) == s.modules.end()) return CUDA_ERROR_INVALID_HANDLE;
  return CUDA_ERROR_NOT_FOUND;
}

CUresult CUDAAPI cuLibraryLoadData(CUlibrary* library, const void* code, CUjit_option* jitOptions,
                                   void** jitOptionsValues, unsigned int numJitOptions,
                                   CUlibraryOption* libraryOptions, void** libraryOptionValues,
                                   unsigned int numLibraryOptions) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!library || !code) return CUDA_ERROR_INVALID_VALUE;
  if (numJitOptions > 0 && (!jitOptions || !jitOptionsValues)) return CUDA_ERROR_INVALID_VALUE;
  if (numLibraryOptions > 0 && (!libraryOptions || !libraryOptionValues)) return CUDA_ERROR_INVALID_VALUE;
  return load_ptx_library_locked(s, static_cast<const char*>(code), true, nullptr, library, nullptr);
}

CUresult CUDAAPI cuLibraryLoadFromFile(CUlibrary* library, const char* fileName, CUjit_option* jitOptions,
                                       void** jitOptionsValues, unsigned int numJitOptions,
                                       CUlibraryOption* libraryOptions, void** libraryOptionValues,
                                       unsigned int numLibraryOptions) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!library || !fileName) return CUDA_ERROR_INVALID_VALUE;
  if (numJitOptions > 0 && (!jitOptions || !jitOptionsValues)) return CUDA_ERROR_INVALID_VALUE;
  if (numLibraryOptions > 0 && (!libraryOptions || !libraryOptionValues)) return CUDA_ERROR_INVALID_VALUE;
  return load_ptx_from_file_locked(s, fileName, true, nullptr, library, nullptr);
}

CUresult CUDAAPI cuLibraryUnload(CUlibrary library) {
  if (!library) return CUDA_ERROR_INVALID_HANDLE;
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  return unload_library_locked(s, library);
}

CUresult CUDAAPI cuLibraryGetKernel(CUkernel* pKernel, CUlibrary library, const char* name) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!pKernel || !name) return CUDA_ERROR_INVALID_VALUE;
  auto lit = s.libraries.find(library);
  if (lit == s.libraries.end()) return CUDA_ERROR_INVALID_HANDLE;
  auto kit = lit->second.kernels_by_name.find(name);
  if (kit == lit->second.kernels_by_name.end()) return CUDA_ERROR_NOT_FOUND;
  *pKernel = kit->second;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLibraryGetKernelCount(unsigned int* count, CUlibrary lib) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!count) return CUDA_ERROR_INVALID_VALUE;
  auto lit = s.libraries.find(lib);
  if (lit == s.libraries.end()) return CUDA_ERROR_INVALID_HANDLE;
  *count = static_cast<unsigned int>(lit->second.kernels.size());
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLibraryEnumerateKernels(CUkernel* kernels, unsigned int numKernels, CUlibrary lib) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (numKernels > 0 && !kernels) return CUDA_ERROR_INVALID_VALUE;
  auto lit = s.libraries.find(lib);
  if (lit == s.libraries.end()) return CUDA_ERROR_INVALID_HANDLE;
  const size_t n = lit->second.kernels.size() < numKernels ? lit->second.kernels.size() : numKernels;
  for (size_t i = 0; i < n; ++i) kernels[i] = lit->second.kernels[i];
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLibraryGetModule(CUmodule* pMod, CUlibrary library) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!pMod) return CUDA_ERROR_INVALID_VALUE;
  auto lit = s.libraries.find(library);
  if (lit == s.libraries.end()) return CUDA_ERROR_INVALID_HANDLE;
  ModuleInstanceRecord* mod = nullptr;
  const CUresult mr = materialize_library_for_context_locked(s, lit->second, g_tls.ctx_stack.back(), &mod);
  if (mr != CUDA_SUCCESS) return mr;
  *pMod = mod->mod_handle;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLibraryGetGlobal(CUdeviceptr* dptr, size_t* bytes, CUlibrary library, const char* name) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if ((!dptr && !bytes) || !name) return CUDA_ERROR_INVALID_VALUE;
  auto lit = s.libraries.find(library);
  if (lit == s.libraries.end()) return CUDA_ERROR_INVALID_HANDLE;
  ModuleInstanceRecord* mod = nullptr;
  const CUresult mr = materialize_library_for_context_locked(s, lit->second, g_tls.ctx_stack.back(), &mod);
  if (mr != CUDA_SUCCESS) return mr;
  auto git = mod->globals.find(name);
  if (git == mod->globals.end()) {
    auto mgit = lit->second.managed_globals.find(name);
    if (mgit == lit->second.managed_globals.end()) return CUDA_ERROR_NOT_FOUND;
    if (dptr) *dptr = reinterpret_cast<CUdeviceptr>(mgit->second.dev_ptr);
    if (bytes) *bytes = mgit->second.size;
    return CUDA_SUCCESS;
  }
  if (dptr) *dptr = reinterpret_cast<CUdeviceptr>(git->second.dev_ptr);
  if (bytes) *bytes = git->second.size;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLibraryGetManaged(CUdeviceptr* dptr, size_t* bytes, CUlibrary library, const char* name) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if ((!dptr && !bytes) || !name) return CUDA_ERROR_INVALID_VALUE;
  auto lit = s.libraries.find(library);
  if (lit == s.libraries.end()) return CUDA_ERROR_INVALID_HANDLE;
  auto mgit = lit->second.managed_globals.find(name);
  if (mgit == lit->second.managed_globals.end()) return CUDA_ERROR_NOT_FOUND;
  if (dptr) *dptr = reinterpret_cast<CUdeviceptr>(mgit->second.dev_ptr);
  if (bytes) *bytes = mgit->second.size;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLibraryGetUnifiedFunction(void** fptr, CUlibrary library, const char* symbol) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!fptr || !symbol) return CUDA_ERROR_INVALID_VALUE;
  if (s.libraries.find(library) == s.libraries.end()) return CUDA_ERROR_INVALID_HANDLE;
  return CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuKernelGetFunction(CUfunction* pFunc, CUkernel kernel) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!pFunc) return CUDA_ERROR_INVALID_VALUE;
  auto kit = s.kernels.find(kernel);
  if (kit == s.kernels.end()) return CUDA_ERROR_INVALID_HANDLE;
  if (kit->second.library != nullptr) {
    auto lit = s.libraries.find(kit->second.library);
    if (lit == s.libraries.end()) return CUDA_ERROR_INVALID_HANDLE;
    ModuleInstanceRecord* mod = nullptr;
    const CUresult mr = materialize_library_for_context_locked(s, lit->second, g_tls.ctx_stack.back(), &mod);
    if (mr != CUDA_SUCCESS) return mr;
    auto fit = mod->func_by_kernel.find(kernel);
    if (fit == mod->func_by_kernel.end()) return CUDA_ERROR_INVALID_HANDLE;
    *pFunc = fit->second;
    return CUDA_SUCCESS;
  }
  *pFunc = kit->second.func_handle;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuKernelGetLibrary(CUlibrary* pLib, CUkernel kernel) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!pLib) return CUDA_ERROR_INVALID_VALUE;
  auto kit = s.kernels.find(kernel);
  if (kit == s.kernels.end()) return CUDA_ERROR_INVALID_HANDLE;
  *pLib = kit->second.library;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuKernelGetAttribute(int* pi, CUfunction_attribute attrib, CUkernel kernel, CUdevice dev) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  if (!pi) return CUDA_ERROR_INVALID_VALUE;
  auto kit = s.kernels.find(kernel);
  if (kit == s.kernels.end()) return CUDA_ERROR_INVALID_HANDLE;
  return kernel_get_attr_locked(kit->second, attrib, pi);
}

CUresult CUDAAPI cuKernelSetAttribute(CUfunction_attribute attrib, int val, CUkernel kernel, CUdevice dev) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  auto kit = s.kernels.find(kernel);
  if (kit == s.kernels.end()) return CUDA_ERROR_INVALID_HANDLE;
  return kernel_set_attr_propagate_locked(s, kit->second, attrib, val);
}

CUresult CUDAAPI cuKernelSetCacheConfig(CUkernel kernel, CUfunc_cache config, CUdevice dev) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (dev < 0 || dev >= kDeviceCount) return CUDA_ERROR_INVALID_DEVICE;
  if (config < CU_FUNC_CACHE_PREFER_NONE || config > CU_FUNC_CACHE_PREFER_EQUAL) return CUDA_ERROR_INVALID_VALUE;
  auto kit = s.kernels.find(kernel);
  if (kit == s.kernels.end()) return CUDA_ERROR_INVALID_HANDLE;
  kit->second.cache_config = config;
  if (kit->second.library != nullptr) {
    auto lit = s.libraries.find(kit->second.library);
    if (lit != s.libraries.end()) {
      for (const auto& kv : lit->second.context_modules) {
        auto mit = s.modules.find(kv.second);
        if (mit == s.modules.end()) continue;
        auto fkit = mit->second.func_by_kernel.find(kernel);
        if (fkit == mit->second.func_by_kernel.end()) continue;
        auto fit = s.functions.find(fkit->second);
        if (fit != s.functions.end() && !fit->second.cache_config_overridden) {
          fit->second.cache_config = config;
        }
      }
    }
  } else if (kit->second.func_handle != nullptr) {
    auto fit = s.functions.find(kit->second.func_handle);
    if (fit != s.functions.end() && !fit->second.cache_config_overridden) {
      fit->second.cache_config = config;
    }
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuKernelGetName(const char** name, CUkernel hfunc) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!name) return CUDA_ERROR_INVALID_VALUE;
  auto kit = s.kernels.find(hfunc);
  if (kit == s.kernels.end()) return CUDA_ERROR_INVALID_HANDLE;
  *name = kit->second.name.c_str();
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuKernelGetParamInfo(CUkernel kernel, size_t paramIndex, size_t* paramOffset, size_t* paramSize) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  auto kit = s.kernels.find(kernel);
  if (kit == s.kernels.end()) return CUDA_ERROR_INVALID_HANDLE;
  if (paramIndex >= kit->second.params.size()) return CUDA_ERROR_INVALID_VALUE;
  if (paramOffset) *paramOffset = kit->second.params[paramIndex].offset;
  if (paramSize) *paramSize = kit->second.params[paramIndex].size;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuKernelGetParamCount(CUkernel kernel, size_t* paramCount) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.driver_initialized) return CUDA_ERROR_NOT_INITIALIZED;
  if (!paramCount) return CUDA_ERROR_INVALID_VALUE;
  auto kit = s.kernels.find(kernel);
  if (kit == s.kernels.end()) return CUDA_ERROR_INVALID_HANDLE;
  *paramCount = kit->second.params.size();
  return CUDA_SUCCESS;
}

/* ---- Runtime Library & Kernel Management -------------------------------------------------- */

cudaError_t CUDARTAPI cudaLibraryLoadData(cudaLibrary_t* library, const void* code, enum cudaJitOption* jitOptions,
                                          void** jitOptionsValues, unsigned int numJitOptions,
                                          enum cudaLibraryOption* libraryOptions, void** libraryOptionValues,
                                          unsigned int numLibraryOptions) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!library || !code) return rt_ret(cudaErrorInvalidValue);
  if (numJitOptions > 0 && (!jitOptions || !jitOptionsValues)) return rt_ret(cudaErrorInvalidValue);
  if (numLibraryOptions > 0 && (!libraryOptions || !libraryOptionValues)) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  CUlibrary out = nullptr;
  const CUresult r = load_ptx_library_locked(s, static_cast<const char*>(code), true, g_tls.ctx_stack.back(), &out, nullptr);
  if (r != CUDA_SUCCESS) return rt_ret(static_cast<cudaError_t>(static_cast<int>(r)));
  *library = out;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaLibraryLoadFromFile(cudaLibrary_t* library, const char* fileName, enum cudaJitOption* jitOptions,
                                              void** jitOptionsValues, unsigned int numJitOptions,
                                              enum cudaLibraryOption* libraryOptions, void** libraryOptionValues,
                                              unsigned int numLibraryOptions) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!library || !fileName) return rt_ret(cudaErrorInvalidValue);
  if (numJitOptions > 0 && (!jitOptions || !jitOptionsValues)) return rt_ret(cudaErrorInvalidValue);
  if (numLibraryOptions > 0 && (!libraryOptions || !libraryOptionValues)) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  CUlibrary out = nullptr;
  const CUresult r = load_ptx_from_file_locked(s, fileName, true, g_tls.ctx_stack.back(), &out, nullptr);
  if (r != CUDA_SUCCESS) return rt_ret(static_cast<cudaError_t>(static_cast<int>(r)));
  *library = out;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaLibraryUnload(cudaLibrary_t library) {
  if (!library) return rt_ret(cudaErrorInvalidResourceHandle);
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  return rt_ret(static_cast<cudaError_t>(static_cast<int>(unload_library_locked(s, library))));
}

cudaError_t CUDARTAPI cudaLibraryGetKernel(cudaKernel_t* pKernel, cudaLibrary_t library, const char* name) {
  if (!pKernel || !name) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto lit = s.libraries.find(library);
  if (lit == s.libraries.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  auto kit = lit->second.kernels_by_name.find(name);
  if (kit == lit->second.kernels_by_name.end()) return rt_ret(cudaErrorSymbolNotFound);
  *pKernel = kit->second;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaLibraryGetGlobal(void** dptr, size_t* bytes, cudaLibrary_t library, const char* name) {
  if ((!dptr && !bytes) || !name) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto lit = s.libraries.find(library);
  if (lit == s.libraries.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  ModuleInstanceRecord* mod = nullptr;
  const CUresult mr = materialize_library_for_context_locked(s, lit->second, g_tls.ctx_stack.back(), &mod);
  if (mr != CUDA_SUCCESS) return rt_ret(static_cast<cudaError_t>(static_cast<int>(mr)));
  auto git = mod->globals.find(name);
  if (git == mod->globals.end()) {
    auto mgit = lit->second.managed_globals.find(name);
    if (mgit == lit->second.managed_globals.end()) return rt_ret(cudaErrorSymbolNotFound);
    if (dptr) *dptr = mgit->second.dev_ptr;
    if (bytes) *bytes = mgit->second.size;
    return cudaSuccess;
  }
  if (dptr) *dptr = git->second.dev_ptr;
  if (bytes) *bytes = git->second.size;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaLibraryGetManaged(void** dptr, size_t* bytes, cudaLibrary_t library, const char* name) {
  if ((!dptr && !bytes) || !name) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto lit = s.libraries.find(library);
  if (lit == s.libraries.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  auto mgit = lit->second.managed_globals.find(name);
  if (mgit == lit->second.managed_globals.end()) return rt_ret(cudaErrorSymbolNotFound);
  if (dptr) *dptr = mgit->second.dev_ptr;
  if (bytes) *bytes = mgit->second.size;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaLibraryGetUnifiedFunction(void** fptr, cudaLibrary_t library, const char* symbol) {
  if (!fptr || !symbol) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  if (s.libraries.find(library) == s.libraries.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  return rt_ret(cudaErrorInvalidValue);
}

cudaError_t CUDARTAPI cudaLibraryGetKernelCount(unsigned int* count, cudaLibrary_t lib) {
  if (!count) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto lit = s.libraries.find(lib);
  if (lit == s.libraries.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  *count = static_cast<unsigned int>(lit->second.kernels.size());
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaLibraryEnumerateKernels(cudaKernel_t* kernels, unsigned int numKernels, cudaLibrary_t lib) {
  if (numKernels > 0 && !kernels) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto lit = s.libraries.find(lib);
  if (lit == s.libraries.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  const size_t n = lit->second.kernels.size() < numKernels ? lit->second.kernels.size() : numKernels;
  for (size_t i = 0; i < n; ++i) kernels[i] = lit->second.kernels[i];
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaKernelSetAttributeForDevice(cudaKernel_t kernel, enum cudaFuncAttribute attr, int value, int device) {
  if (device < 0 || device >= kDeviceCount) return rt_ret(cudaErrorInvalidDevice);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto kit = s.kernels.find(kernel);
  if (kit == s.kernels.end()) return rt_ret(cudaErrorInvalidResourceHandle);
  CUfunction_attribute ca = CU_FUNC_ATTRIBUTE_MAX;
  switch (attr) {
    case cudaFuncAttributeMaxDynamicSharedMemorySize: ca = CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES; break;
    case cudaFuncAttributePreferredSharedMemoryCarveout: ca = CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT; break;
    case cudaFuncAttributeClusterDimMustBeSet: ca = CU_FUNC_ATTRIBUTE_CLUSTER_SIZE_MUST_BE_SET; break;
    case cudaFuncAttributeRequiredClusterWidth: ca = CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH; break;
    case cudaFuncAttributeRequiredClusterHeight: ca = CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT; break;
    case cudaFuncAttributeRequiredClusterDepth: ca = CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH; break;
    case cudaFuncAttributeNonPortableClusterSizeAllowed: ca = CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED; break;
    case cudaFuncAttributeClusterSchedulingPolicyPreference: ca = CU_FUNC_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE; break;
    case cudaFuncAttributeSharedMemoryMode: ca = CU_FUNC_ATTRIBUTE_SHARED_MEMORY_MODE; break;
    default: return rt_ret(cudaErrorInvalidValue);
  }
  return rt_ret(static_cast<cudaError_t>(static_cast<int>(kernel_set_attr_propagate_locked(s, kit->second, ca, value))));
}

cudaError_t CUDARTAPI cudaGetKernel(cudaKernel_t* kernelPtr, const void* entryFuncAddr) {
  if (!kernelPtr) return rt_ret(cudaErrorInvalidValue);
  if (!entryFuncAddr) return rt_ret(cudaErrorInvalidDeviceFunction);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto hit = s.host_kernels.find(entryFuncAddr);
  if (hit != s.host_kernels.end()) {
    *kernelPtr = hit->second;
    return cudaSuccess;
  }
  KernelRecord kr;
  kr.handle = reinterpret_cast<CUkernel>(static_cast<uintptr_t>(s.next_kern_handle));
  s.next_kern_handle += 8u;
  kr.func_handle = reinterpret_cast<CUfunction>(static_cast<uintptr_t>(s.next_func_handle));
  s.next_func_handle += 8u;
  kr.host_entry = entryFuncAddr;
  kr.name = "host_kernel";
  s.functions.emplace(kr.func_handle, kr);
  s.host_kernels[entryFuncAddr] = kr.handle;
  *kernelPtr = kr.handle;
  s.kernels.emplace(kr.handle, std::move(kr));
  return cudaSuccess;
}

/* ============================================================================================
 * PR 9: Driver JIT Linker (5), Function Metadata (12), Occupancy (7), Graph Kernel Nodes (7+7)
 * ============================================================================================ */

}  // extern "C"

namespace {

static KernelRecord* resolve_func_locked(RuntimeState& s, CUfunction hfunc) {
  auto fit = s.functions.find(hfunc);
  if (fit == s.functions.end()) return nullptr;
  return &fit->second;
}

static int gb10_occ_active_blocks(const KernelRecord& kr, int blockSize, size_t dynamicSMemSize) {
  if (blockSize <= 0 || blockSize > kr.max_threads_per_block || blockSize > 1024) return 0;
  if (dynamicSMemSize > static_cast<size_t>(kr.max_dynamic_shared_size_bytes)) return 0;
  constexpr int kMaxThreadsPerSM = 1536;
  constexpr int kMaxBlocksPerSM = 24;
  constexpr size_t kMaxSmemPerSM = 101376u;
  int by_threads = kMaxThreadsPerSM / blockSize;
  if (by_threads > kMaxBlocksPerSM) by_threads = kMaxBlocksPerSM;
  const size_t per_blk_smem = static_cast<size_t>(kr.shared_size_bytes) + dynamicSMemSize;
  int by_smem = kMaxBlocksPerSM;
  if (per_blk_smem > 0u) {
    const size_t aligned_smem = ((per_blk_smem + 1023u) / 1024u) * 1024u;
    by_smem = static_cast<int>(kMaxSmemPerSM / aligned_smem);
  }
  return by_threads < by_smem ? by_threads : by_smem;
}

static CUresult link_append_ptx_locked(LinkStateRecord& lr, const char* data, size_t size) {
  if (!data || size == 0) return CUDA_ERROR_INVALID_VALUE;
  size_t actual_len = size;
  while (actual_len > 0 && data[actual_len - 1] == '\0') --actual_len;
  std::string text(data, actual_len);
  ParsedPtxModule check;
  if (!parse_ptx_module(text.c_str(), check)) return CUDA_ERROR_INVALID_IMAGE;
  if (!lr.has_header) {
    lr.combined_ptx = text;
    if (!lr.combined_ptx.empty() && lr.combined_ptx.back() != '\n') lr.combined_ptx.push_back('\n');
    lr.has_header = true;
  } else {
    /* Strip duplicate .version/.target/.address_size header lines from subsequent units. */
    size_t pos = 0;
    while (pos < text.size()) {
      size_t nl = text.find('\n', pos);
      if (nl == std::string::npos) nl = text.size();
      std::string line = text.substr(pos, nl - pos);
      size_t lead = 0;
      while (lead < line.size() && (line[lead] == ' ' || line[lead] == '\t')) ++lead;
      if (line.compare(lead, 8, ".version") != 0 &&
          line.compare(lead, 7, ".target") != 0 &&
          line.compare(lead, 13, ".address_size") != 0) {
        lr.combined_ptx.append(line);
        lr.combined_ptx.push_back('\n');
      }
      pos = (nl == text.size()) ? text.size() : nl + 1;
    }
  }
  return CUDA_SUCCESS;
}

}  // namespace

extern "C" {

/* ---- Driver JIT Linker (cuLink*) ---------------------------------------------------------- */

CUresult CUDAAPI cuLinkCreate_v2(unsigned int numOptions, CUjit_option* options, void** optionValues,
                                 CUlinkState* stateOut) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!stateOut) return CUDA_ERROR_INVALID_VALUE;
  if (numOptions > 0 && (!options || !optionValues)) return CUDA_ERROR_INVALID_VALUE;
  LinkStateRecord lr;
  lr.handle = reinterpret_cast<CUlinkState>(static_cast<uintptr_t>(s.next_link_handle));
  s.next_link_handle += 8u;
  *stateOut = lr.handle;
  s.link_states.emplace(lr.handle, std::move(lr));
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLinkAddData_v2(CUlinkState state, CUjitInputType type, void* data, size_t size, const char* name,
                                  unsigned int numOptions, CUjit_option* options, void** optionValues) {
  (void)name;
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = ::state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (numOptions > 0 && (!options || !optionValues)) return CUDA_ERROR_INVALID_VALUE;
  auto it = s.link_states.find(state);
  if (it == s.link_states.end()) return CUDA_ERROR_INVALID_HANDLE;
  if (it->second.completed) return CUDA_ERROR_INVALID_VALUE;
  if (!data || size == 0) return CUDA_ERROR_INVALID_VALUE;
  if (type != CU_JIT_INPUT_PTX) return CUDA_ERROR_INVALID_IMAGE;
  return link_append_ptx_locked(it->second, static_cast<const char*>(data), size);
}

CUresult CUDAAPI cuLinkAddFile_v2(CUlinkState state, CUjitInputType type, const char* path, unsigned int numOptions,
                                  CUjit_option* options, void** optionValues) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = ::state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (numOptions > 0 && (!options || !optionValues)) return CUDA_ERROR_INVALID_VALUE;
  auto it = s.link_states.find(state);
  if (it == s.link_states.end()) return CUDA_ERROR_INVALID_HANDLE;
  if (it->second.completed) return CUDA_ERROR_INVALID_VALUE;
  if (!path || path[0] == '\0') return CUDA_ERROR_INVALID_VALUE;
  FILE* fp = fopen(path, "rb");
  if (!fp) return CUDA_ERROR_FILE_NOT_FOUND;
  if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return CUDA_ERROR_FILE_NOT_FOUND; }
  const long fsz = ftell(fp);
  if (fsz <= 0 || fsz > 4l * 1024l * 1024l) { fclose(fp); return CUDA_ERROR_INVALID_IMAGE; }
  rewind(fp);
  std::string buf(static_cast<size_t>(fsz), '\0');
  const size_t rd = fread(&buf[0], 1, static_cast<size_t>(fsz), fp);
  fclose(fp);
  if (rd != static_cast<size_t>(fsz)) return CUDA_ERROR_FILE_NOT_FOUND;
  if (type != CU_JIT_INPUT_PTX) return CUDA_ERROR_INVALID_IMAGE;
  return link_append_ptx_locked(it->second, buf.c_str(), buf.size());
}

CUresult CUDAAPI cuLinkComplete(CUlinkState state, void** cubinOut, size_t* sizeOut) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = ::state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  auto it = s.link_states.find(state);
  if (it == s.link_states.end()) return CUDA_ERROR_INVALID_HANDLE;
  if (!it->second.has_header) return CUDA_ERROR_INVALID_VALUE;
  it->second.completed = true;
  if (cubinOut) *cubinOut = &it->second.combined_ptx[0];
  if (sizeOut) *sizeOut = it->second.combined_ptx.size() + 1u;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLinkDestroy(CUlinkState state) {
  if (!state) return CUDA_ERROR_INVALID_HANDLE;
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = ::state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  auto it = s.link_states.find(state);
  if (it == s.link_states.end()) return CUDA_ERROR_INVALID_HANDLE;
  s.link_states.erase(it);
  return CUDA_SUCCESS;
}

/* ---- Driver Function Metadata (cuFunc*) --------------------------------------------------- */

CUresult CUDAAPI cuFuncGetAttribute(int* pi, CUfunction_attribute attrib, CUfunction hfunc) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!pi) return CUDA_ERROR_INVALID_VALUE;
  KernelRecord* kr = resolve_func_locked(s, hfunc);
  if (!kr) return CUDA_ERROR_INVALID_HANDLE;
  return kernel_get_attr_locked(*kr, attrib, pi);
}

CUresult CUDAAPI cuFuncSetAttribute(CUfunction hfunc, CUfunction_attribute attrib, int value) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  KernelRecord* kr = resolve_func_locked(s, hfunc);
  if (!kr) return CUDA_ERROR_INVALID_HANDLE;
  const CUresult r = kernel_set_attr_locked(*kr, attrib, value);
  if (r == CUDA_SUCCESS && static_cast<unsigned>(attrib) < 64u) {
    kr->overridden_attr_mask |= (uint64_t(1) << static_cast<unsigned>(attrib));
  }
  return r;
}

CUresult CUDAAPI cuFuncSetCacheConfig(CUfunction hfunc, CUfunc_cache config) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (config < CU_FUNC_CACHE_PREFER_NONE || config > CU_FUNC_CACHE_PREFER_EQUAL) return CUDA_ERROR_INVALID_VALUE;
  KernelRecord* kr = resolve_func_locked(s, hfunc);
  if (!kr) return CUDA_ERROR_INVALID_HANDLE;
  kr->cache_config = config;
  kr->cache_config_overridden = true;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuFuncSetSharedMemConfig(CUfunction hfunc, CUsharedconfig config) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (config < CU_SHARED_MEM_CONFIG_DEFAULT_BANK_SIZE || config > CU_SHARED_MEM_CONFIG_EIGHT_BYTE_BANK_SIZE) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  KernelRecord* kr = resolve_func_locked(s, hfunc);
  if (!kr) return CUDA_ERROR_INVALID_HANDLE;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuFuncGetModule(CUmodule* hmod, CUfunction hfunc) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!hmod) return CUDA_ERROR_INVALID_VALUE;
  KernelRecord* kr = resolve_func_locked(s, hfunc);
  if (!kr) return CUDA_ERROR_INVALID_HANDLE;
  *hmod = kr->module;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuFuncGetName(const char** name, CUfunction hfunc) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!name) return CUDA_ERROR_INVALID_VALUE;
  KernelRecord* kr = resolve_func_locked(s, hfunc);
  if (!kr) return CUDA_ERROR_INVALID_HANDLE;
  *name = kr->name.c_str();
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuFuncGetParamInfo(CUfunction func, size_t paramIndex, size_t* paramOffset, size_t* paramSize) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  KernelRecord* kr = resolve_func_locked(s, func);
  if (!kr) return CUDA_ERROR_INVALID_HANDLE;
  if (paramIndex >= kr->params.size()) return CUDA_ERROR_INVALID_VALUE;
  if (paramOffset) *paramOffset = kr->params[paramIndex].offset;
  if (paramSize) *paramSize = kr->params[paramIndex].size;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuFuncGetParamCount(CUfunction func, size_t* paramCount) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!paramCount) return CUDA_ERROR_INVALID_VALUE;
  KernelRecord* kr = resolve_func_locked(s, func);
  if (!kr) return CUDA_ERROR_INVALID_HANDLE;
  *paramCount = kr->params.size();
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuFuncIsLoaded(CUfunctionLoadingState* state, CUfunction function) {
  RuntimeState& s = ::state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!state) return CUDA_ERROR_INVALID_VALUE;
  if (!resolve_func_locked(s, function)) return CUDA_ERROR_INVALID_HANDLE;
  *state = CU_FUNCTION_LOADING_STATE_LOADED;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuFuncLoad(CUfunction function) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!resolve_func_locked(s, function)) return CUDA_ERROR_INVALID_HANDLE;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuFuncSetBlockShape(CUfunction hfunc, int x, int y, int z) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  KernelRecord* kr = resolve_func_locked(s, hfunc);
  if (!kr) return CUDA_ERROR_INVALID_HANDLE;
  if (x <= 0 || y <= 0 || z <= 0 || x > 1024 || y > 1024 || z > 64 ||
      static_cast<long long>(x) * y * z > 1024) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  kr->legacy_block_x = x;
  kr->legacy_block_y = y;
  kr->legacy_block_z = z;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuFuncSetSharedSize(CUfunction hfunc, unsigned int bytes) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  KernelRecord* kr = resolve_func_locked(s, hfunc);
  if (!kr) return CUDA_ERROR_INVALID_HANDLE;
  if (bytes > static_cast<unsigned int>(kr->max_dynamic_shared_size_bytes)) return CUDA_ERROR_INVALID_VALUE;
  kr->legacy_shared_bytes = bytes;
  return CUDA_SUCCESS;
}

/* ---- Driver Occupancy (cuOccupancy*, GB10 sm_121a model) ---------------------------------- */

CUresult CUDAAPI cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int* numBlocks, CUfunction func, int blockSize,
                                                                      size_t dynamicSMemSize, unsigned int flags) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!numBlocks || blockSize <= 0) return CUDA_ERROR_INVALID_VALUE;
  if ((flags & ~static_cast<unsigned int>(CU_OCCUPANCY_DISABLE_CACHING_OVERRIDE)) != 0u) return CUDA_ERROR_INVALID_VALUE;
  KernelRecord* kr = resolve_func_locked(s, func);
  if (!kr) return CUDA_ERROR_INVALID_HANDLE;
  *numBlocks = gb10_occ_active_blocks(*kr, blockSize, dynamicSMemSize);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuOccupancyMaxActiveBlocksPerMultiprocessor(int* numBlocks, CUfunction func, int blockSize,
                                                             size_t dynamicSMemSize) {
  return cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(numBlocks, func, blockSize, dynamicSMemSize,
                                                              CU_OCCUPANCY_DEFAULT);
}

CUresult CUDAAPI cuOccupancyMaxPotentialBlockSizeWithFlags(int* minGridSize, int* blockSize, CUfunction func,
                                                           CUoccupancyB2DSize blockSizeToDynamicSMemSize,
                                                           size_t dynamicSMemSize, int blockSizeLimit,
                                                           unsigned int flags) {
  KernelRecord kr_copy;
  {
    RuntimeState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    ContextRecord* ctx = nullptr;
    CUresult err = CUDA_SUCCESS;
    if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
    if (!minGridSize || !blockSize) return CUDA_ERROR_INVALID_VALUE;
    if ((flags & ~static_cast<unsigned int>(CU_OCCUPANCY_DISABLE_CACHING_OVERRIDE)) != 0u) return CUDA_ERROR_INVALID_VALUE;
    KernelRecord* kr = resolve_func_locked(s, func);
    if (!kr) return CUDA_ERROR_INVALID_HANDLE;
    kr_copy = *kr;
  }
  const int limit = (blockSizeLimit <= 0 || blockSizeLimit > kr_copy.max_threads_per_block)
                        ? kr_copy.max_threads_per_block
                        : blockSizeLimit;
  int best_threads = 0;
  int best_bs = 0;
  int best_blks = 0;
  for (int bs = 32; bs <= limit; bs += 32) {
    const size_t dsm = blockSizeToDynamicSMemSize ? blockSizeToDynamicSMemSize(bs) : dynamicSMemSize;
    const int blks = gb10_occ_active_blocks(kr_copy, bs, dsm);
    const int active_thr = blks * bs;
    if (active_thr > best_threads || (active_thr == best_threads && active_thr > 0 && bs > best_bs)) {
      best_threads = active_thr;
      best_bs = bs;
      best_blks = blks;
    }
  }
  *blockSize = best_bs;
  *minGridSize = best_blks * 48; /* GB10 has 48 SMs */
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuOccupancyMaxPotentialBlockSize(int* minGridSize, int* blockSize, CUfunction func,
                                                  CUoccupancyB2DSize blockSizeToDynamicSMemSize,
                                                  size_t dynamicSMemSize, int blockSizeLimit) {
  return cuOccupancyMaxPotentialBlockSizeWithFlags(minGridSize, blockSize, func, blockSizeToDynamicSMemSize,
                                                   dynamicSMemSize, blockSizeLimit, CU_OCCUPANCY_DEFAULT);
}

static bool has_zero_cluster_width(const CUlaunchConfig& config) {
  if (!config.attrs) return false;
  constexpr CUlaunchAttributeID cluster_dimension = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
  for (unsigned int i = 0; i < config.numAttrs; ++i) {
    const CUlaunchAttribute& attr = config.attrs[i];
    // Other toolkit versions can pass IDs outside this header's enum range.
    if (memcmp(&attr.id, &cluster_dimension, sizeof(attr.id)) == 0 && attr.value.clusterDim.x == 0) {
      return true;
    }
  }
  return false;
}

CUresult CUDAAPI cuOccupancyAvailableDynamicSMemPerBlock(size_t* dynamicSmemSize, CUfunction func, int numBlocks,
                                                         int blockSize) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!dynamicSmemSize || numBlocks <= 0 || blockSize <= 0) return CUDA_ERROR_INVALID_VALUE;
  KernelRecord* kr = resolve_func_locked(s, func);
  if (!kr) return CUDA_ERROR_INVALID_HANDLE;
  const int max_blks = gb10_occ_active_blocks(*kr, blockSize, 0u);
  if (numBlocks > max_blks) {
    *dynamicSmemSize = 0u;
    return CUDA_SUCCESS;
  }
  constexpr size_t kMaxSmemPerSM = 101376u;
  size_t per_blk = (kMaxSmemPerSM / static_cast<size_t>(numBlocks));
  per_blk = (per_blk / 1024u) * 1024u;
  if (per_blk > static_cast<size_t>(kr->shared_size_bytes)) {
    per_blk -= static_cast<size_t>(kr->shared_size_bytes);
  } else {
    per_blk = 0u;
  }
  const size_t cap = static_cast<size_t>(kr->max_dynamic_shared_size_bytes);
  *dynamicSmemSize = per_blk < cap ? per_blk : cap;
  return CUDA_SUCCESS;
}

static bool has_portable_cluster_size_mode(const CUlaunchConfig& config) {
  if (!config.attrs) return false;
  using AttributeID = std::underlying_type_t<CUlaunchAttributeID>;
  // CUDA 13.5 Driver ABI ID. The public emulator enum does not yet name it.
  constexpr AttributeID kPortableClusterSizeMode = 17;
  for (unsigned int index = 0; index < config.numAttrs; ++index) {
    AttributeID id;
    memcpy(&id, &config.attrs[index].id, sizeof(id));
    if (id == kPortableClusterSizeMode) return true;
  }
  return false;
}

// CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION, as a GB10 with driver 580 answers it in cuLaunchKernelEx and both
// cluster occupancy queries (tests/cluster_driver_preferred_dim, gate 2485): it needs a cluster dimension, blocks in
// every dimension, multiples of the cluster's in x and y, the cluster's z, and a grid of whole preferred clusters in
// x and y. Otherwise 912 and no answer. It changes no answer. A preferred cluster of more than 32 blocks is refused:
// with driver 580 a GB10 can lose the results of blocks or end the launch (emu/cluster.h, kPreferredCluster).
static CUresult cu_preferred_cluster_status(const CUlaunchConfig& config) {
  if (!config.attrs) return CUDA_SUCCESS;
  constexpr CUlaunchAttributeID cluster_dimension = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
  constexpr CUlaunchAttributeID preferred_dimension = CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION;
  bool has_cluster = false, has_preferred = false;
  unsigned int cx = 0, cy = 0, cz = 0, px = 0, py = 0, pz = 0;
  for (unsigned int i = 0; i < config.numAttrs; ++i) {
    const CUlaunchAttribute& attr = config.attrs[i];
    if (memcmp(&attr.id, &cluster_dimension, sizeof(attr.id)) == 0) {
      has_cluster = true, cx = attr.value.clusterDim.x, cy = attr.value.clusterDim.y, cz = attr.value.clusterDim.z;
    } else if (memcmp(&attr.id, &preferred_dimension, sizeof(attr.id)) == 0) {
      has_preferred = true;
      px = attr.value.preferredClusterDim.x, py = attr.value.preferredClusterDim.y, pz = attr.value.preferredClusterDim.z;
    }
  }
  if (!has_preferred) return CUDA_SUCCESS;
  if (!has_cluster || !px || !py || !pz) return CUDA_ERROR_INVALID_CLUSTER_SIZE;
  if (!cx || !cy || !cz) return CUDA_SUCCESS;  // the checks of the cluster dimension answer
  if (px % cx || py % cy || pz != cz || config.gridDimX % px || config.gridDimY % py) return CUDA_ERROR_INVALID_CLUSTER_SIZE;
  if (uint64_t(px) * py * pz > 32u) return CUDA_ERROR_NOT_SUPPORTED;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuOccupancyMaxPotentialClusterSize(int* clusterSize, CUfunction func, const CUlaunchConfig* config) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!clusterSize || !config) return CUDA_ERROR_INVALID_VALUE;
  KernelRecord* kr = resolve_func_locked(s, func);
  if (!kr) return CUDA_ERROR_INVALID_HANDLE;
  if (has_portable_cluster_size_mode(*config)) return CUDA_ERROR_INVALID_VALUE;
  if (const CUresult preferred = cu_preferred_cluster_status(*config)) return preferred;
  const int bsz = static_cast<int>(config->blockDimX * config->blockDimY * config->blockDimZ);
  if (has_zero_cluster_width(*config)) return CUDA_ERROR_INVALID_CLUSTER_SIZE;
  if (bsz <= 0 || gb10_occ_active_blocks(*kr, bsz, config->sharedMemBytes) <= 0) {
    *clusterSize = 0;
    return CUDA_SUCCESS;
  }
  *clusterSize = kr->non_portable_cluster_size_allowed ? 12 : 8;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuOccupancyMaxActiveClusters(int* numClusters, CUfunction func, const CUlaunchConfig* config) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!numClusters || !config) return CUDA_ERROR_INVALID_VALUE;
  KernelRecord* kr = resolve_func_locked(s, func);
  if (!kr) return CUDA_ERROR_INVALID_HANDLE;
  if (has_portable_cluster_size_mode(*config)) return CUDA_ERROR_INVALID_VALUE;
  if (const CUresult preferred = cu_preferred_cluster_status(*config)) return preferred;
  if (!config->attrs || config->numAttrs == 0u) {
    *numClusters = 0;
    return CUDA_SUCCESS;
  }
  const int bsz = static_cast<int>(config->blockDimX * config->blockDimY * config->blockDimZ);
  if (has_zero_cluster_width(*config)) return CUDA_ERROR_INVALID_CLUSTER_SIZE;
  const int blks_per_sm = gb10_occ_active_blocks(*kr, bsz, config->sharedMemBytes);
  for (unsigned int i = 0; i < config->numAttrs; ++i) {
    constexpr CUlaunchAttributeID cluster_dimension = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
    const CUlaunchAttribute& attr = config->attrs[i];
    // Other toolkit versions can pass IDs outside this header's enum range.
    if (memcmp(&attr.id, &cluster_dimension, sizeof(attr.id)) != 0) continue;
    const auto& dims = attr.value.clusterDim;
    constexpr unsigned int kMaxClusterBlocks = 12;
    if (dims.x == 0 || dims.y == 0 || dims.z == 0 ||
        dims.x > kMaxClusterBlocks || dims.y > kMaxClusterBlocks || dims.z > kMaxClusterBlocks) {
      break;
    }
    const unsigned int blocks_per_cluster = dims.x * dims.y * dims.z;
    if (blocks_per_cluster > kMaxClusterBlocks) break;

    // GB10 gate 1654 fits four scheduling partitions of 12 SMs each,
    // with up to two blocks per SM available for cluster residency.
    constexpr int kPartitions = 4;
    constexpr int kSmsPerPartition = 12;
    constexpr int kMaxClusterBlocksPerSm = 2;
    const int blocks_per_partition = kSmsPerPartition * std::min(blks_per_sm, kMaxClusterBlocksPerSm);
    *numClusters = kPartitions * (blocks_per_partition / static_cast<int>(blocks_per_cluster));
    return CUDA_SUCCESS;
  }
  *numClusters = blks_per_sm * 48;
  return CUDA_SUCCESS;
}

/* ---- Driver & Runtime CUDA Graph Kernel Nodes (7 + 7) ------------------------------------- */

cudaError_t CUDARTAPI cudaGraphAddKernelNode(cudaGraphNode_t* pGraphNode, cudaGraph_t graph,
                                             const cudaGraphNode_t* pDependencies, size_t numDependencies,
                                             const struct cudaKernelNodeParams* pNodeParams) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!pGraphNode || !pNodeParams || !pNodeParams->func) return rt_ret(cudaErrorInvalidValue);
  if (pNodeParams->gridDim.x == 0 || pNodeParams->gridDim.y == 0 || pNodeParams->gridDim.z == 0 ||
      pNodeParams->blockDim.x == 0 || pNodeParams->blockDim.y == 0 || pNodeParams->blockDim.z == 0) {
    return rt_ret(cudaErrorInvalidConfiguration);
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  GraphNodeRecord* nr = nullptr;
  const cudaError_t r = graph_create_node_locked(s, graph, pDependencies, nullptr, numDependencies,
                                                 CU_GRAPH_NODE_TYPE_KERNEL, &nr);
  if (r != cudaSuccess) return rt_ret(r);
  nr->kernel_is_rt = true;
  nr->kernel_rt = *pNodeParams;
  *pGraphNode = nr->handle;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphKernelNodeGetParams(cudaGraphNode_t node, struct cudaKernelNodeParams* pNodeParams) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!node || !pNodeParams) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto it = s.graph_nodes.find(node);
  if (it == s.graph_nodes.end() || it->second.type != CU_GRAPH_NODE_TYPE_KERNEL) return rt_ret(cudaErrorInvalidValue);
  *pNodeParams = it->second.kernel_rt;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphKernelNodeSetParams(cudaGraphNode_t node,
                                                   const struct cudaKernelNodeParams* pNodeParams) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!node || !pNodeParams || !pNodeParams->func) return rt_ret(cudaErrorInvalidValue);
  if (pNodeParams->gridDim.x == 0 || pNodeParams->gridDim.y == 0 || pNodeParams->gridDim.z == 0 ||
      pNodeParams->blockDim.x == 0 || pNodeParams->blockDim.y == 0 || pNodeParams->blockDim.z == 0) {
    return rt_ret(cudaErrorInvalidConfiguration);
  }
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto it = s.graph_nodes.find(node);
  if (it == s.graph_nodes.end() || it->second.type != CU_GRAPH_NODE_TYPE_KERNEL) return rt_ret(cudaErrorInvalidValue);
  it->second.kernel_is_rt = true;
  it->second.kernel_rt = *pNodeParams;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphExecKernelNodeSetParams(cudaGraphExec_t hGraphExec, cudaGraphNode_t node,
                                                       const struct cudaKernelNodeParams* pNodeParams) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!hGraphExec || !node || !pNodeParams || !pNodeParams->func) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto it = s.graph_execs.find(hGraphExec);
  if (it == s.graph_execs.end()) return rt_ret(cudaErrorInvalidValue);
  const CUgraphNode en = graph_exec_resolve_node_locked(it->second, node);
  if (!en) return rt_ret(cudaErrorInvalidValue);
  auto nit = s.graph_nodes.find(en);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_KERNEL) return rt_ret(cudaErrorInvalidValue);
  nit->second.kernel_is_rt = true;
  nit->second.kernel_rt = *pNodeParams;
  return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphKernelNodeCopyAttributes(cudaGraphNode_t hDst, cudaGraphNode_t hSrc) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  if (!hDst || !hSrc) return rt_ret(cudaErrorInvalidValue);
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  (void)s.ensure_rt_ctx_locked();
  auto dit = s.graph_nodes.find(hDst);
  auto sit = s.graph_nodes.find(hSrc);
  if (dit == s.graph_nodes.end() || sit == s.graph_nodes.end() ||
      dit->second.type != CU_GRAPH_NODE_TYPE_KERNEL || sit->second.type != CU_GRAPH_NODE_TYPE_KERNEL) {
    return rt_ret(cudaErrorInvalidValue);
  }
  dit->second.kernel_attrs = sit->second.kernel_attrs;
  return cudaSuccess;
}

CUresult CUDAAPI cuGraphAddKernelNode_v2(CUgraphNode* phGraphNode, CUgraph hGraph, const CUgraphNode* dependencies,
                                         size_t numDependencies, const CUDA_KERNEL_NODE_PARAMS* nodeParams) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!phGraphNode || !nodeParams || (!nodeParams->func && !nodeParams->kern)) return CUDA_ERROR_INVALID_VALUE;
  if (nodeParams->gridDimX == 0 || nodeParams->gridDimY == 0 || nodeParams->gridDimZ == 0 ||
      nodeParams->blockDimX == 0 || nodeParams->blockDimY == 0 || nodeParams->blockDimZ == 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  GraphNodeRecord* nr = nullptr;
  const cudaError_t r = graph_create_node_locked(s, hGraph, dependencies, nullptr, numDependencies,
                                                 CU_GRAPH_NODE_TYPE_KERNEL, &nr);
  if (r != cudaSuccess) return rt_to_cu(r);
  nr->kernel_is_rt = false;
  nr->kernel_drv = *nodeParams;
  *phGraphNode = nr->handle;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphKernelNodeGetParams_v2(CUgraphNode hNode, CUDA_KERNEL_NODE_PARAMS* nodeParams) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!hNode || !nodeParams) return CUDA_ERROR_INVALID_VALUE;
  auto it = s.graph_nodes.find(hNode);
  if (it == s.graph_nodes.end() || it->second.type != CU_GRAPH_NODE_TYPE_KERNEL) return CUDA_ERROR_INVALID_VALUE;
  *nodeParams = it->second.kernel_drv;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphKernelNodeSetParams_v2(CUgraphNode hNode, const CUDA_KERNEL_NODE_PARAMS* nodeParams) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!hNode || !nodeParams || (!nodeParams->func && !nodeParams->kern)) return CUDA_ERROR_INVALID_VALUE;
  auto it = s.graph_nodes.find(hNode);
  if (it == s.graph_nodes.end() || it->second.type != CU_GRAPH_NODE_TYPE_KERNEL) return CUDA_ERROR_INVALID_VALUE;
  it->second.kernel_is_rt = false;
  it->second.kernel_drv = *nodeParams;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphExecKernelNodeSetParams_v2(CUgraphExec hGraphExec, CUgraphNode hNode,
                                                   const CUDA_KERNEL_NODE_PARAMS* nodeParams) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!hGraphExec || !hNode || !nodeParams || (!nodeParams->func && !nodeParams->kern)) return CUDA_ERROR_INVALID_VALUE;
  auto it = s.graph_execs.find(hGraphExec);
  if (it == s.graph_execs.end()) return CUDA_ERROR_INVALID_VALUE;
  const CUgraphNode en = graph_exec_resolve_node_locked(it->second, hNode);
  if (!en) return CUDA_ERROR_INVALID_VALUE;
  auto nit = s.graph_nodes.find(en);
  if (nit == s.graph_nodes.end() || nit->second.type != CU_GRAPH_NODE_TYPE_KERNEL) return CUDA_ERROR_INVALID_VALUE;
  nit->second.kernel_is_rt = false;
  nit->second.kernel_drv = *nodeParams;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphKernelNodeCopyAttributes(CUgraphNode dst, CUgraphNode src) {
  const CUresult ic = cu_check_init_only();
  if (ic != CUDA_SUCCESS) return ic;
  return rt_to_cu(cudaGraphKernelNodeCopyAttributes(dst, src));
}

CUresult CUDAAPI cuGraphKernelNodeGetAttribute(CUgraphNode hNode, CUkernelNodeAttrID attr,
                                               CUkernelNodeAttrValue* value_out) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!hNode || !value_out) return CUDA_ERROR_INVALID_VALUE;
  auto it = s.graph_nodes.find(hNode);
  if (it == s.graph_nodes.end() || it->second.type != CU_GRAPH_NODE_TYPE_KERNEL) return CUDA_ERROR_INVALID_VALUE;
  memset(value_out, 0, sizeof(*value_out));
  auto ait = it->second.kernel_attrs.find(static_cast<int>(attr));
  if (ait != it->second.kernel_attrs.end()) *value_out = ait->second;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphKernelNodeSetAttribute(CUgraphNode hNode, CUkernelNodeAttrID attr,
                                               const CUkernelNodeAttrValue* value) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!hNode || !value) return CUDA_ERROR_INVALID_VALUE;
  auto it = s.graph_nodes.find(hNode);
  if (it == s.graph_nodes.end() || it->second.type != CU_GRAPH_NODE_TYPE_KERNEL) return CUDA_ERROR_INVALID_VALUE;
  it->second.kernel_attrs[static_cast<int>(attr)] = *value;
  return CUDA_SUCCESS;
}

/* ---- Driver Launch & Legacy Parameter APIs (12 entry points, GB10 sm_121a parity) --------- */

static CUresult cu_validate_and_run_launch_locked(RuntimeState& s, CUfunction f,
                                                  unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                                  unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                                  unsigned int sharedMemBytes, CUstream hStream,
                                                  void** kernelParams, void** extra,
                                                  bool cooperative,
                                                  bool has_cluster_dim,
                                                  unsigned int clX, unsigned int clY, unsigned int clZ) {
  KernelRecord* kr = resolve_func_locked(s, f);
  if (!kr) return CUDA_ERROR_INVALID_HANDLE;
  if (hStream != nullptr && hStream != CU_STREAM_LEGACY && hStream != CU_STREAM_PER_THREAD &&
      s.streams.find(reinterpret_cast<cudaStream_t>(hStream)) == s.streams.end()) {
    return CUDA_ERROR_INVALID_HANDLE;
  }
  if (gridDimX == 0 || gridDimY == 0 || gridDimZ == 0 ||
      blockDimX == 0 || blockDimY == 0 || blockDimZ == 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const uint64_t block_threads = static_cast<uint64_t>(blockDimX) * blockDimY * blockDimZ;
  if (blockDimX > 1024u || blockDimY > 1024u || blockDimZ > 64u ||
      block_threads > static_cast<uint64_t>(kr->max_threads_per_block) || block_threads > 1024u) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (sharedMemBytes > static_cast<unsigned int>(kr->max_dynamic_shared_size_bytes)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (kernelParams != nullptr && extra != nullptr) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (extra != nullptr) {
    bool has_ptr = false;
    bool has_sz = false;
    for (size_t i = 0; extra[i] != CU_LAUNCH_PARAM_END; ++i) {
      if (extra[i] == CU_LAUNCH_PARAM_BUFFER_POINTER) {
        ++i;
        has_ptr = true;
      } else if (extra[i] == CU_LAUNCH_PARAM_BUFFER_SIZE) {
        ++i;
        if (!extra[i]) return CUDA_ERROR_INVALID_VALUE;
        has_sz = true;
      } else {
        return CUDA_ERROR_INVALID_VALUE;
      }
    }
    if (has_ptr != has_sz) return CUDA_ERROR_INVALID_VALUE;
  }
  if (has_cluster_dim) {
    if (clX == 0 || clY == 0 || clZ == 0) return CUDA_ERROR_INVALID_VALUE;
    const uint64_t cprod = static_cast<uint64_t>(clX) * clY * clZ;
    const uint64_t max_c = kr->non_portable_cluster_size_allowed ? 12u : 8u;
    if (cprod > max_c || (gridDimX % clX) != 0 || (gridDimY % clY) != 0 || (gridDimZ % clZ) != 0) {
      return CUDA_ERROR_INVALID_CLUSTER_SIZE;
    }
  }
  if (cooperative) {
    const int active_per_sm = gb10_occ_active_blocks(*kr, static_cast<int>(block_threads), sharedMemBytes);
    const uint64_t total_blocks = static_cast<uint64_t>(gridDimX) * gridDimY * gridDimZ;
    if (active_per_sm <= 0 || total_blocks > static_cast<uint64_t>(48) * static_cast<uint64_t>(active_per_sm)) {
      return CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE;
    }
  }
  if (!kr->body_is_noop) {
    return CUDA_ERROR_NOT_SUPPORTED;
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLaunchKernel(CUfunction f,
                                unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                unsigned int sharedMemBytes, CUstream hStream,
                                void** kernelParams, void** extra) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  return cu_validate_and_run_launch_locked(s, f, gridDimX, gridDimY, gridDimZ,
                                           blockDimX, blockDimY, blockDimZ,
                                           sharedMemBytes, hStream, kernelParams, extra,
                                           false, false, 1, 1, 1);
}

CUresult CUDAAPI cuLaunchKernelEx(const CUlaunchConfig* config, CUfunction f,
                                  void** kernelParams, void** extra) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!config) return CUDA_ERROR_INVALID_VALUE;
  if (config->numAttrs > 0 && !config->attrs) return CUDA_ERROR_INVALID_VALUE;
  bool cooperative = false;
  bool has_cluster = false;
  unsigned int clX = 1, clY = 1, clZ = 1;
  for (unsigned int i = 0; i < config->numAttrs; ++i) {
    const CUlaunchAttribute& a = config->attrs[i];
    if (a.id == CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION) {
      has_cluster = true;
      clX = a.value.clusterDim.x;
      clY = a.value.clusterDim.y;
      clZ = a.value.clusterDim.z;
    } else if (a.id == CU_LAUNCH_ATTRIBUTE_COOPERATIVE) {
      cooperative = (a.value.cooperative != 0);
    }
  }
  if (const CUresult preferred = cu_preferred_cluster_status(*config)) return preferred;
  return cu_validate_and_run_launch_locked(s, f,
                                           config->gridDimX, config->gridDimY, config->gridDimZ,
                                           config->blockDimX, config->blockDimY, config->blockDimZ,
                                           config->sharedMemBytes, config->hStream,
                                           kernelParams, extra,
                                           cooperative, has_cluster, clX, clY, clZ);
}

CUresult CUDAAPI cuLaunchCooperativeKernel(CUfunction f,
                                           unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                           unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                           unsigned int sharedMemBytes, CUstream hStream,
                                           void** kernelParams) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  return cu_validate_and_run_launch_locked(s, f, gridDimX, gridDimY, gridDimZ,
                                           blockDimX, blockDimY, blockDimZ,
                                           sharedMemBytes, hStream, kernelParams, nullptr,
                                           true, false, 1, 1, 1);
}

CUresult CUDAAPI cuLaunchCooperativeKernelMultiDevice(CUDA_LAUNCH_PARAMS* launchParamsList,
                                                      unsigned int numDevices, unsigned int flags) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  const unsigned int valid_flags = CUDA_COOPERATIVE_LAUNCH_MULTI_DEVICE_NO_PRE_LAUNCH_SYNC |
                                   CUDA_COOPERATIVE_LAUNCH_MULTI_DEVICE_NO_POST_LAUNCH_SYNC;
  if (!launchParamsList || numDevices == 0 || numDevices > 1u || (flags & ~valid_flags) != 0u) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const CUDA_LAUNCH_PARAMS& p = launchParamsList[0];
  return cu_validate_and_run_launch_locked(s, p.function,
                                           p.gridDimX, p.gridDimY, p.gridDimZ,
                                           p.blockDimX, p.blockDimY, p.blockDimZ,
                                           p.sharedMemBytes, p.hStream, p.kernelParams, nullptr,
                                           true, false, 1, 1, 1);
}

CUresult CUDAAPI cuLaunch(CUfunction f) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  KernelRecord* kr = resolve_func_locked(s, f);
  if (!kr) return CUDA_ERROR_INVALID_HANDLE;
  return cu_validate_and_run_launch_locked(s, f, 1u, 1u, 1u,
                                           static_cast<unsigned int>(kr->legacy_block_x),
                                           static_cast<unsigned int>(kr->legacy_block_y),
                                           static_cast<unsigned int>(kr->legacy_block_z),
                                           kr->legacy_shared_bytes, nullptr, nullptr, nullptr,
                                           false, false, 1, 1, 1);
}

CUresult CUDAAPI cuLaunchGrid(CUfunction f, int grid_width, int grid_height) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  KernelRecord* kr = resolve_func_locked(s, f);
  if (!kr) return CUDA_ERROR_INVALID_HANDLE;
  if (grid_width <= 0 || grid_height <= 0) return CUDA_ERROR_INVALID_VALUE;
  return cu_validate_and_run_launch_locked(s, f,
                                           static_cast<unsigned int>(grid_width),
                                           static_cast<unsigned int>(grid_height), 1u,
                                           static_cast<unsigned int>(kr->legacy_block_x),
                                           static_cast<unsigned int>(kr->legacy_block_y),
                                           static_cast<unsigned int>(kr->legacy_block_z),
                                           kr->legacy_shared_bytes, nullptr, nullptr, nullptr,
                                           false, false, 1, 1, 1);
}

CUresult CUDAAPI cuLaunchGridAsync(CUfunction f, int grid_width, int grid_height, CUstream hStream) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  KernelRecord* kr = resolve_func_locked(s, f);
  if (!kr) return CUDA_ERROR_INVALID_HANDLE;
  if (grid_width <= 0 || grid_height <= 0) return CUDA_ERROR_INVALID_VALUE;
  return cu_validate_and_run_launch_locked(s, f,
                                           static_cast<unsigned int>(grid_width),
                                           static_cast<unsigned int>(grid_height), 1u,
                                           static_cast<unsigned int>(kr->legacy_block_x),
                                           static_cast<unsigned int>(kr->legacy_block_y),
                                           static_cast<unsigned int>(kr->legacy_block_z),
                                           kr->legacy_shared_bytes, hStream, nullptr, nullptr,
                                           false, false, 1, 1, 1);
}

CUresult CUDAAPI cuParamSetSize(CUfunction hfunc, unsigned int numbytes) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  KernelRecord* kr = resolve_func_locked(s, hfunc);
  if (!kr) return CUDA_ERROR_INVALID_HANDLE;
  if (numbytes > 32768u) return CUDA_ERROR_INVALID_VALUE;
  kr->legacy_param_buf.resize(numbytes, 0);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuParamSeti(CUfunction hfunc, int offset, unsigned int value) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  KernelRecord* kr = resolve_func_locked(s, hfunc);
  if (!kr) return CUDA_ERROR_INVALID_HANDLE;
  if (offset < 0 || static_cast<size_t>(offset) + sizeof(value) > 32768u) return CUDA_ERROR_INVALID_VALUE;
  const size_t end = static_cast<size_t>(offset) + sizeof(value);
  if (kr->legacy_param_buf.size() < end) kr->legacy_param_buf.resize(end, 0);
  memcpy(kr->legacy_param_buf.data() + offset, &value, sizeof(value));
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuParamSetf(CUfunction hfunc, int offset, float value) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  KernelRecord* kr = resolve_func_locked(s, hfunc);
  if (!kr) return CUDA_ERROR_INVALID_HANDLE;
  if (offset < 0 || static_cast<size_t>(offset) + sizeof(value) > 32768u) return CUDA_ERROR_INVALID_VALUE;
  const size_t end = static_cast<size_t>(offset) + sizeof(value);
  if (kr->legacy_param_buf.size() < end) kr->legacy_param_buf.resize(end, 0);
  memcpy(kr->legacy_param_buf.data() + offset, &value, sizeof(value));
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuParamSetv(CUfunction hfunc, int offset, void* ptr, unsigned int numbytes) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  KernelRecord* kr = resolve_func_locked(s, hfunc);
  if (!kr) return CUDA_ERROR_INVALID_HANDLE;
  if (offset < 0 || (numbytes > 0 && !ptr) ||
      static_cast<size_t>(offset) + numbytes > 32768u) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const size_t end = static_cast<size_t>(offset) + numbytes;
  if (kr->legacy_param_buf.size() < end) kr->legacy_param_buf.resize(end, 0);
  if (numbytes > 0) memcpy(kr->legacy_param_buf.data() + offset, ptr, numbytes);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuParamSetTexRef(CUfunction hfunc, int texunit, CUtexref hTexRef) {
  RuntimeState& s = state();
  std::lock_guard<std::mutex> lock(s.mu);
  ContextRecord* ctx = nullptr;
  CUresult err = CUDA_SUCCESS;
  if (!cu_require_init_and_ctx(s, &ctx, &err)) return err;
  if (!resolve_func_locked(s, hfunc) || !hTexRef) return CUDA_ERROR_INVALID_HANDLE;
  if (texunit != CU_PARAM_TR_DEFAULT) return CUDA_ERROR_INVALID_VALUE;
  return CUDA_ERROR_NOT_SUPPORTED;
}

/* ---- Driver Entry-Point Lookup (cuGetProcAddress_v2, cudaGetDriverEntryPoint*) ------------ */

CUresult CUDAAPI cuGetProcAddress_v2(const char* symbol, void** pfn, int cudaVersion, cuuint64_t flags,
                                     CUdriverProcAddressQueryResult* symbolStatus) {
  if (g_tls.in_callback) return CUDA_ERROR_NOT_PERMITTED;
  if (!symbol || !pfn) return CUDA_ERROR_INVALID_VALUE;
  const cuuint64_t valid_flags = CU_GET_PROC_ADDRESS_LEGACY_STREAM | CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM;
  if ((flags & ~valid_flags) != 0) return CUDA_ERROR_INVALID_VALUE;

  static const ProcEntry kTable[] = {
    {"cuInit", 2000, reinterpret_cast<void*>(&cuInit)},
    {"cuDriverGetVersion", 2020, reinterpret_cast<void*>(&cuDriverGetVersion)},
    {"cuGetErrorName", 6000, reinterpret_cast<void*>(&cuGetErrorName)},
    {"cuGetErrorString", 6000, reinterpret_cast<void*>(&cuGetErrorString)},
    {"cuGetProcAddress", 11030, reinterpret_cast<void*>(&cuGetProcAddress_v2)},
    {"cuGetProcAddress_v2", 12000, reinterpret_cast<void*>(&cuGetProcAddress_v2)},
    {"cuDeviceGetCount", 2000, reinterpret_cast<void*>(&cuDeviceGetCount)},
    {"cuDeviceGet", 2000, reinterpret_cast<void*>(&cuDeviceGet)},
    {"cuDeviceGetName", 2000, reinterpret_cast<void*>(&cuDeviceGetName)},
    {"cuDeviceTotalMem", 2000, reinterpret_cast<void*>(&cuDeviceTotalMem_v2)},
    {"cuDeviceTotalMem_v2", 3020, reinterpret_cast<void*>(&cuDeviceTotalMem_v2)},
    {"cuDeviceGetAttribute", 2000, reinterpret_cast<void*>(&cuDeviceGetAttribute)},
    {"cuDeviceGetUuid", 9020, reinterpret_cast<void*>(&cuDeviceGetUuid_v2)},
    {"cuDeviceGetUuid_v2", 11040, reinterpret_cast<void*>(&cuDeviceGetUuid_v2)},
    {"cuDeviceGetPCIBusId", 4010, reinterpret_cast<void*>(&cuDeviceGetPCIBusId)},
    {"cuDeviceGetByPCIBusId", 4010, reinterpret_cast<void*>(&cuDeviceGetByPCIBusId)},
    {"cuDeviceCanAccessPeer", 4000, reinterpret_cast<void*>(&cuDeviceCanAccessPeer)},
    {"cuDeviceComputeCapability", 2000, reinterpret_cast<void*>(&cuDeviceComputeCapability)},
    {"cuDeviceGetProperties", 2000, reinterpret_cast<void*>(&cuDeviceGetProperties)},
    {"cuDeviceGetP2PAttribute", 8000, reinterpret_cast<void*>(&cuDeviceGetP2PAttribute)},
    {"cuDevicePrimaryCtxRetain", 7000, reinterpret_cast<void*>(&cuDevicePrimaryCtxRetain)},
    {"cuDevicePrimaryCtxRelease", 7000, reinterpret_cast<void*>(&cuDevicePrimaryCtxRelease_v2)},
    {"cuDevicePrimaryCtxRelease_v2", 11000, reinterpret_cast<void*>(&cuDevicePrimaryCtxRelease_v2)},
    {"cuDevicePrimaryCtxGetState", 7000, reinterpret_cast<void*>(&cuDevicePrimaryCtxGetState)},
    {"cuDevicePrimaryCtxSetFlags", 7000, reinterpret_cast<void*>(&cuDevicePrimaryCtxSetFlags_v2)},
    {"cuDevicePrimaryCtxSetFlags_v2", 11000, reinterpret_cast<void*>(&cuDevicePrimaryCtxSetFlags_v2)},
    {"cuDevicePrimaryCtxReset", 7000, reinterpret_cast<void*>(&cuDevicePrimaryCtxReset_v2)},
    {"cuDevicePrimaryCtxReset_v2", 11000, reinterpret_cast<void*>(&cuDevicePrimaryCtxReset_v2)},
    {"cuCtxCreate", 2000, reinterpret_cast<void*>(&cuCtxCreate_v4)},
    {"cuCtxCreate_v2", 3020, reinterpret_cast<void*>(&cuCtxCreate_v2)},
    {"cuCtxCreate_v3", 11040, reinterpret_cast<void*>(&cuCtxCreate_v3)},
    {"cuCtxCreate_v4", 12050, reinterpret_cast<void*>(&cuCtxCreate_v4)},
    {"cuCtxDestroy", 2000, reinterpret_cast<void*>(&cuCtxDestroy_v2)},
    {"cuCtxDestroy_v2", 4000, reinterpret_cast<void*>(&cuCtxDestroy_v2)},
    {"cuCtxPushCurrent", 2000, reinterpret_cast<void*>(&cuCtxPushCurrent_v2)},
    {"cuCtxPushCurrent_v2", 4000, reinterpret_cast<void*>(&cuCtxPushCurrent_v2)},
    {"cuCtxPopCurrent", 2000, reinterpret_cast<void*>(&cuCtxPopCurrent_v2)},
    {"cuCtxPopCurrent_v2", 4000, reinterpret_cast<void*>(&cuCtxPopCurrent_v2)},
    {"cuCtxSetCurrent", 4000, reinterpret_cast<void*>(&cuCtxSetCurrent)},
    {"cuCtxGetCurrent", 4000, reinterpret_cast<void*>(&cuCtxGetCurrent)},
    {"cuCtxGetDevice", 2000, reinterpret_cast<void*>(&cuCtxGetDevice)},
    {"cuCtxSynchronize", 2000, reinterpret_cast<void*>(&cuCtxSynchronize)},
    {"cuCtxGetFlags", 7000, reinterpret_cast<void*>(&cuCtxGetFlags)},
    {"cuCtxSetFlags", 12010, reinterpret_cast<void*>(&cuCtxSetFlags)},
    {"cuCtxGetId", 12000, reinterpret_cast<void*>(&cuCtxGetId)},
    {"cuCtxGetStreamPriorityRange", 5050, reinterpret_cast<void*>(&cuCtxGetStreamPriorityRange)},
    {"cuCtxGetLimit", 3010, reinterpret_cast<void*>(&cuCtxGetLimit)},
    {"cuCtxSetLimit", 3010, reinterpret_cast<void*>(&cuCtxSetLimit)},
    {"cuCtxGetCacheConfig", 3020, reinterpret_cast<void*>(&cuCtxGetCacheConfig)},
    {"cuCtxSetCacheConfig", 3020, reinterpret_cast<void*>(&cuCtxSetCacheConfig)},
    {"cuCtxGetSharedMemConfig", 4020, reinterpret_cast<void*>(&cuCtxGetSharedMemConfig)},
    {"cuCtxSetSharedMemConfig", 4020, reinterpret_cast<void*>(&cuCtxSetSharedMemConfig)},
    {"cuCtxGetApiVersion", 3020, reinterpret_cast<void*>(&cuCtxGetApiVersion)},
    {"cuCtxResetPersistingL2Cache", 11000, reinterpret_cast<void*>(&cuCtxResetPersistingL2Cache)},
    {"cuCtxRecordEvent", 12040, reinterpret_cast<void*>(&cuCtxRecordEvent)},
    {"cuCtxWaitEvent", 12040, reinterpret_cast<void*>(&cuCtxWaitEvent)},
    {"cuCtxEnablePeerAccess", 4000, reinterpret_cast<void*>(&cuCtxEnablePeerAccess)},
    {"cuCtxDisablePeerAccess", 4000, reinterpret_cast<void*>(&cuCtxDisablePeerAccess)},
    {"cuMemGetInfo", 2000, reinterpret_cast<void*>(&cuMemGetInfo_v2)},
    {"cuMemGetInfo_v2", 3020, reinterpret_cast<void*>(&cuMemGetInfo_v2)},
    {"cuMemAlloc", 2000, reinterpret_cast<void*>(&cuMemAlloc_v2)},
    {"cuMemAlloc_v2", 3020, reinterpret_cast<void*>(&cuMemAlloc_v2)},
    {"cuMemAllocPitch", 2000, reinterpret_cast<void*>(&cuMemAllocPitch_v2)},
    {"cuMemAllocPitch_v2", 3020, reinterpret_cast<void*>(&cuMemAllocPitch_v2)},
    {"cuMemFree", 2000, reinterpret_cast<void*>(&cuMemFree_v2)},
    {"cuMemFree_v2", 3020, reinterpret_cast<void*>(&cuMemFree_v2)},
    {"cuMemGetAddressRange", 2000, reinterpret_cast<void*>(&cuMemGetAddressRange_v2)},
    {"cuMemGetAddressRange_v2", 3020, reinterpret_cast<void*>(&cuMemGetAddressRange_v2)},
    {"cuMemAllocHost", 2000, reinterpret_cast<void*>(&cuMemAllocHost_v2)},
    {"cuMemAllocHost_v2", 3020, reinterpret_cast<void*>(&cuMemAllocHost_v2)},
    {"cuMemFreeHost", 2000, reinterpret_cast<void*>(&cuMemFreeHost)},
    {"cuMemHostAlloc", 2020, reinterpret_cast<void*>(&cuMemHostAlloc)},
    {"cuMemHostGetDevicePointer", 2020, reinterpret_cast<void*>(&cuMemHostGetDevicePointer_v2)},
    {"cuMemHostGetDevicePointer_v2", 3020, reinterpret_cast<void*>(&cuMemHostGetDevicePointer_v2)},
    {"cuMemHostGetFlags", 2030, reinterpret_cast<void*>(&cuMemHostGetFlags)},
    {"cuMemHostRegister", 4000, reinterpret_cast<void*>(&cuMemHostRegister_v2)},
    {"cuMemHostRegister_v2", 6050, reinterpret_cast<void*>(&cuMemHostRegister_v2)},
    {"cuMemHostUnregister", 4000, reinterpret_cast<void*>(&cuMemHostUnregister)},
    {"cuMemAllocManaged", 6000, reinterpret_cast<void*>(&cuMemAllocManaged)},
    {"cuMemAllocAsync", 11020, reinterpret_cast<void*>(&cuMemAllocAsync)},
    {"cuMemFreeAsync", 11020, reinterpret_cast<void*>(&cuMemFreeAsync)},
    {"cuMemAllocFromPoolAsync", 11020, reinterpret_cast<void*>(&cuMemAllocFromPoolAsync)},
    {"cuMemcpy", 4000, reinterpret_cast<void*>(&cuMemcpy)},
    {"cuMemcpyAsync", 4000, reinterpret_cast<void*>(&cuMemcpyAsync)},
    {"cuMemcpyHtoD", 2000, reinterpret_cast<void*>(&cuMemcpyHtoD_v2)},
    {"cuMemcpyHtoD_v2", 3020, reinterpret_cast<void*>(&cuMemcpyHtoD_v2)},
    {"cuMemcpyHtoDAsync", 2000, reinterpret_cast<void*>(&cuMemcpyHtoDAsync_v2)},
    {"cuMemcpyHtoDAsync_v2", 3020, reinterpret_cast<void*>(&cuMemcpyHtoDAsync_v2)},
    {"cuMemcpyDtoH", 2000, reinterpret_cast<void*>(&cuMemcpyDtoH_v2)},
    {"cuMemcpyDtoH_v2", 3020, reinterpret_cast<void*>(&cuMemcpyDtoH_v2)},
    {"cuMemcpyDtoHAsync", 2000, reinterpret_cast<void*>(&cuMemcpyDtoHAsync_v2)},
    {"cuMemcpyDtoHAsync_v2", 3020, reinterpret_cast<void*>(&cuMemcpyDtoHAsync_v2)},
    {"cuMemcpyDtoD", 2000, reinterpret_cast<void*>(&cuMemcpyDtoD_v2)},
    {"cuMemcpyDtoD_v2", 3020, reinterpret_cast<void*>(&cuMemcpyDtoD_v2)},
    {"cuMemcpyDtoDAsync", 3000, reinterpret_cast<void*>(&cuMemcpyDtoDAsync_v2)},
    {"cuMemcpyDtoDAsync_v2", 3020, reinterpret_cast<void*>(&cuMemcpyDtoDAsync_v2)},
    {"cuMemcpy2D", 2000, reinterpret_cast<void*>(&cuMemcpy2D_v2)},
    {"cuMemcpy2D_v2", 3020, reinterpret_cast<void*>(&cuMemcpy2D_v2)},
    {"cuMemcpy2DUnaligned", 2000, reinterpret_cast<void*>(&cuMemcpy2DUnaligned_v2)},
    {"cuMemcpy2DUnaligned_v2", 3020, reinterpret_cast<void*>(&cuMemcpy2DUnaligned_v2)},
    {"cuMemcpy2DAsync", 2000, reinterpret_cast<void*>(&cuMemcpy2DAsync_v2)},
    {"cuMemcpy2DAsync_v2", 3020, reinterpret_cast<void*>(&cuMemcpy2DAsync_v2)},
    {"cuMemcpy3D", 2000, reinterpret_cast<void*>(&cuMemcpy3D_v2)},
    {"cuMemcpy3D_v2", 3020, reinterpret_cast<void*>(&cuMemcpy3D_v2)},
    {"cuMemcpy3DAsync", 2000, reinterpret_cast<void*>(&cuMemcpy3DAsync_v2)},
    {"cuMemcpy3DAsync_v2", 3020, reinterpret_cast<void*>(&cuMemcpy3DAsync_v2)},
    {"cuMemcpyPeer", 4000, reinterpret_cast<void*>(&cuMemcpyPeer)},
    {"cuMemcpyPeerAsync", 4000, reinterpret_cast<void*>(&cuMemcpyPeerAsync)},
    {"cuMemcpy3DPeer", 4000, reinterpret_cast<void*>(&cuMemcpy3DPeer)},
    {"cuMemcpy3DPeerAsync", 4000, reinterpret_cast<void*>(&cuMemcpy3DPeerAsync)},
    {"cuMemsetD8", 2000, reinterpret_cast<void*>(&cuMemsetD8_v2)},
    {"cuMemsetD8_v2", 3020, reinterpret_cast<void*>(&cuMemsetD8_v2)},
    {"cuMemsetD16", 2000, reinterpret_cast<void*>(&cuMemsetD16_v2)},
    {"cuMemsetD16_v2", 3020, reinterpret_cast<void*>(&cuMemsetD16_v2)},
    {"cuMemsetD32", 2000, reinterpret_cast<void*>(&cuMemsetD32_v2)},
    {"cuMemsetD32_v2", 3020, reinterpret_cast<void*>(&cuMemsetD32_v2)},
    {"cuMemsetD2D8", 2000, reinterpret_cast<void*>(&cuMemsetD2D8_v2)},
    {"cuMemsetD2D8_v2", 3020, reinterpret_cast<void*>(&cuMemsetD2D8_v2)},
    {"cuMemsetD2D16", 2000, reinterpret_cast<void*>(&cuMemsetD2D16_v2)},
    {"cuMemsetD2D16_v2", 3020, reinterpret_cast<void*>(&cuMemsetD2D16_v2)},
    {"cuMemsetD2D32", 2000, reinterpret_cast<void*>(&cuMemsetD2D32_v2)},
    {"cuMemsetD2D32_v2", 3020, reinterpret_cast<void*>(&cuMemsetD2D32_v2)},
    {"cuMemsetD8Async", 3020, reinterpret_cast<void*>(&cuMemsetD8Async)},
    {"cuMemsetD16Async", 3020, reinterpret_cast<void*>(&cuMemsetD16Async)},
    {"cuMemsetD32Async", 3020, reinterpret_cast<void*>(&cuMemsetD32Async)},
    {"cuMemsetD2D8Async", 3020, reinterpret_cast<void*>(&cuMemsetD2D8Async)},
    {"cuMemsetD2D16Async", 3020, reinterpret_cast<void*>(&cuMemsetD2D16Async)},
    {"cuMemsetD2D32Async", 3020, reinterpret_cast<void*>(&cuMemsetD2D32Async)},
    {"cuPointerGetAttribute", 4000, reinterpret_cast<void*>(&cuPointerGetAttribute)},
    {"cuPointerGetAttributes", 7000, reinterpret_cast<void*>(&cuPointerGetAttributes)},
    {"cuPointerSetAttribute", 6000, reinterpret_cast<void*>(&cuPointerSetAttribute)},
    {"cuDeviceGetDefaultMemPool", 11020, reinterpret_cast<void*>(&cuDeviceGetDefaultMemPool)},
    {"cuDeviceGetMemPool", 11020, reinterpret_cast<void*>(&cuDeviceGetMemPool)},
    {"cuDeviceSetMemPool", 11020, reinterpret_cast<void*>(&cuDeviceSetMemPool)},
    {"cuMemGetDefaultMemPool", 12080, reinterpret_cast<void*>(&cuMemGetDefaultMemPool)},
    {"cuMemGetMemPool", 12080, reinterpret_cast<void*>(&cuMemGetMemPool)},
    {"cuMemSetMemPool", 12080, reinterpret_cast<void*>(&cuMemSetMemPool)},
    {"cuMemPoolCreate", 11020, reinterpret_cast<void*>(&cuMemPoolCreate)},
    {"cuMemPoolDestroy", 11020, reinterpret_cast<void*>(&cuMemPoolDestroy)},
    {"cuMemPoolTrimTo", 11020, reinterpret_cast<void*>(&cuMemPoolTrimTo)},
    {"cuMemPoolGetAttribute", 11020, reinterpret_cast<void*>(&cuMemPoolGetAttribute)},
    {"cuMemPoolSetAttribute", 11020, reinterpret_cast<void*>(&cuMemPoolSetAttribute)},
    {"cuMemPoolGetAccess", 11020, reinterpret_cast<void*>(&cuMemPoolGetAccess)},
    {"cuMemPoolSetAccess", 11020, reinterpret_cast<void*>(&cuMemPoolSetAccess)},
    {"cuMemGetAllocationGranularity", 10020, reinterpret_cast<void*>(&cuMemGetAllocationGranularity)},
    {"cuMemAddressReserve", 10020, reinterpret_cast<void*>(&cuMemAddressReserve)},
    {"cuMemAddressFree", 10020, reinterpret_cast<void*>(&cuMemAddressFree)},
    {"cuMemCreate", 10020, reinterpret_cast<void*>(&cuMemCreate)},
    {"cuMemRelease", 10020, reinterpret_cast<void*>(&cuMemRelease)},
    {"cuMemMap", 10020, reinterpret_cast<void*>(&cuMemMap)},
    {"cuMemUnmap", 10020, reinterpret_cast<void*>(&cuMemUnmap)},
    {"cuMemSetAccess", 10020, reinterpret_cast<void*>(&cuMemSetAccess)},
    {"cuMemGetAccess", 10020, reinterpret_cast<void*>(&cuMemGetAccess)},
    {"cuMemGetAllocationPropertiesFromHandle", 10020, reinterpret_cast<void*>(&cuMemGetAllocationPropertiesFromHandle)},
    {"cuMemRetainAllocationHandle", 11000, reinterpret_cast<void*>(&cuMemRetainAllocationHandle)},
    {"cuMemAdvise", 8000, reinterpret_cast<void*>(&cuMemAdvise_v2)},
    {"cuMemAdvise_v2", 12020, reinterpret_cast<void*>(&cuMemAdvise_v2)},
    {"cuMemPrefetchAsync", 8000, reinterpret_cast<void*>(&cuMemPrefetchAsync_v2)},
    {"cuMemPrefetchAsync_v2", 12020, reinterpret_cast<void*>(&cuMemPrefetchAsync_v2)},
    {"cuMemRangeGetAttribute", 8000, reinterpret_cast<void*>(&cuMemRangeGetAttribute)},
    {"cuMemRangeGetAttributes", 8000, reinterpret_cast<void*>(&cuMemRangeGetAttributes)},
    {"cuStreamAttachMemAsync", 6000, reinterpret_cast<void*>(&cuStreamAttachMemAsync)},
    {"cuStreamCreate", 2000, reinterpret_cast<void*>(&cuStreamCreate)},
    {"cuStreamCreateWithPriority", 5050, reinterpret_cast<void*>(&cuStreamCreateWithPriority)},
    {"cuStreamDestroy", 2000, reinterpret_cast<void*>(&cuStreamDestroy_v2)},
    {"cuStreamDestroy_v2", 4000, reinterpret_cast<void*>(&cuStreamDestroy_v2)},
    {"cuStreamSynchronize", 2000, reinterpret_cast<void*>(&cuStreamSynchronize)},
    {"cuStreamQuery", 2000, reinterpret_cast<void*>(&cuStreamQuery)},
    {"cuStreamWaitEvent", 3020, reinterpret_cast<void*>(&cuStreamWaitEvent)},
    {"cuStreamGetFlags", 5050, reinterpret_cast<void*>(&cuStreamGetFlags)},
    {"cuStreamGetPriority", 5050, reinterpret_cast<void*>(&cuStreamGetPriority)},
    {"cuStreamGetCtx", 9020, reinterpret_cast<void*>(&cuStreamGetCtx)},
    {"cuStreamGetCtx_v2", 12050, reinterpret_cast<void*>(&cuStreamGetCtx_v2)},
    {"cuStreamGetDevice", 12080, reinterpret_cast<void*>(&cuStreamGetDevice)},
    {"cuStreamGetId", 12000, reinterpret_cast<void*>(&cuStreamGetId)},
    {"cuStreamAddCallback", 5000, reinterpret_cast<void*>(&cuStreamAddCallback)},
    {"cuLaunchHostFunc", 10000, reinterpret_cast<void*>(&cuLaunchHostFunc)},
    {"cuLaunchHostFunc_v2", 13050, reinterpret_cast<void*>(&cuLaunchHostFunc_v2)},
    {"cuStreamIsCapturing", 10000, reinterpret_cast<void*>(&cuStreamIsCapturing)},
    {"cuStreamGetAttribute", 11000, reinterpret_cast<void*>(&cuStreamGetAttribute)},
    {"cuStreamSetAttribute", 11000, reinterpret_cast<void*>(&cuStreamSetAttribute)},
    {"cuStreamCopyAttributes", 11000, reinterpret_cast<void*>(&cuStreamCopyAttributes)},
    {"cuStreamWaitValue32", 8000, reinterpret_cast<void*>(&cuStreamWaitValue32_v2)},
    {"cuStreamWaitValue32_v2", 11070, reinterpret_cast<void*>(&cuStreamWaitValue32_v2)},
    {"cuStreamWaitValue64", 9000, reinterpret_cast<void*>(&cuStreamWaitValue64_v2)},
    {"cuStreamWaitValue64_v2", 11070, reinterpret_cast<void*>(&cuStreamWaitValue64_v2)},
    {"cuStreamWriteValue32", 8000, reinterpret_cast<void*>(&cuStreamWriteValue32_v2)},
    {"cuStreamWriteValue32_v2", 11070, reinterpret_cast<void*>(&cuStreamWriteValue32_v2)},
    {"cuStreamWriteValue64", 9000, reinterpret_cast<void*>(&cuStreamWriteValue64_v2)},
    {"cuStreamWriteValue64_v2", 11070, reinterpret_cast<void*>(&cuStreamWriteValue64_v2)},
    {"cuStreamBatchMemOp", 8000, reinterpret_cast<void*>(&cuStreamBatchMemOp_v2)},
    {"cuStreamBatchMemOp_v2", 11070, reinterpret_cast<void*>(&cuStreamBatchMemOp_v2)},
    {"cuEventCreate", 2000, reinterpret_cast<void*>(&cuEventCreate)},
    {"cuEventDestroy", 2000, reinterpret_cast<void*>(&cuEventDestroy_v2)},
    {"cuEventDestroy_v2", 4000, reinterpret_cast<void*>(&cuEventDestroy_v2)},
    {"cuEventRecord", 2000, reinterpret_cast<void*>(&cuEventRecord)},
    {"cuEventRecordWithFlags", 11010, reinterpret_cast<void*>(&cuEventRecordWithFlags)},
    {"cuEventSynchronize", 2000, reinterpret_cast<void*>(&cuEventSynchronize)},
    {"cuEventQuery", 2000, reinterpret_cast<void*>(&cuEventQuery)},
    {"cuEventElapsedTime", 2000, reinterpret_cast<void*>(&cuEventElapsedTime_v2)},
    {"cuEventElapsedTime_v2", 12000, reinterpret_cast<void*>(&cuEventElapsedTime_v2)},
    {"cuCtxAttach", 2000, reinterpret_cast<void*>(&cuCtxAttach)},
    {"cuCtxDetach", 2000, reinterpret_cast<void*>(&cuCtxDetach)},
    {"cuCtxGetExecAffinity", 11040, reinterpret_cast<void*>(&cuCtxGetExecAffinity)},
    {"cuDeviceGetExecAffinitySupport", 11040, reinterpret_cast<void*>(&cuDeviceGetExecAffinitySupport)},
    {"cuDeviceGetLuid", 10000, reinterpret_cast<void*>(&cuDeviceGetLuid)},
    {"cuDeviceGetTexture1DLinearMaxWidth", 11010, reinterpret_cast<void*>(&cuDeviceGetTexture1DLinearMaxWidth)},
    {"cuDeviceGetHostAtomicCapabilities", 12080, reinterpret_cast<void*>(&cuDeviceGetHostAtomicCapabilities)},
    {"cuDeviceGetP2PAtomicCapabilities", 12080, reinterpret_cast<void*>(&cuDeviceGetP2PAtomicCapabilities)},
    {"cuFlushGPUDirectRDMAWrites", 11030, reinterpret_cast<void*>(&cuFlushGPUDirectRDMAWrites)},
    {"cuDeviceGetGraphMemAttribute", 11040, reinterpret_cast<void*>(&cuDeviceGetGraphMemAttribute)},
    {"cuDeviceSetGraphMemAttribute", 11040, reinterpret_cast<void*>(&cuDeviceSetGraphMemAttribute)},
    {"cuDeviceGraphMemTrim", 11040, reinterpret_cast<void*>(&cuDeviceGraphMemTrim)},
    {"cuMemcpyBatchAsync", 12080, reinterpret_cast<void*>(&cuMemcpyBatchAsync_v2)},
    {"cuMemcpyBatchAsync_v2", 13000, reinterpret_cast<void*>(&cuMemcpyBatchAsync_v2)},
    {"cuMemcpy3DBatchAsync", 12080, reinterpret_cast<void*>(&cuMemcpy3DBatchAsync_v2)},
    {"cuMemcpy3DBatchAsync_v2", 13000, reinterpret_cast<void*>(&cuMemcpy3DBatchAsync_v2)},
    {"cuMemcpyWithAttributesAsync", 13000, reinterpret_cast<void*>(&cuMemcpyWithAttributesAsync)},
    {"cuMemcpy3DWithAttributesAsync", 13000, reinterpret_cast<void*>(&cuMemcpy3DWithAttributesAsync)},
    {"cuMemPrefetchBatchAsync", 12080, reinterpret_cast<void*>(&cuMemPrefetchBatchAsync)},
    {"cuMemDiscardBatchAsync", 12080, reinterpret_cast<void*>(&cuMemDiscardBatchAsync)},
    {"cuMemDiscardAndPrefetchBatchAsync", 12080, reinterpret_cast<void*>(&cuMemDiscardAndPrefetchBatchAsync)},
    {"cuMemGetLocationInfo", 13000, reinterpret_cast<void*>(&cuMemGetLocationInfo)},
    {"cuStreamBeginCapture", 10000, reinterpret_cast<void*>(&cuStreamBeginCapture_v2)},
    {"cuStreamBeginCapture_v2", 10010, reinterpret_cast<void*>(&cuStreamBeginCapture_v2)},
    {"cuStreamBeginCaptureToGraph", 12030, reinterpret_cast<void*>(&cuStreamBeginCaptureToGraph)},
    {"cuThreadExchangeStreamCaptureMode", 10010, reinterpret_cast<void*>(&cuThreadExchangeStreamCaptureMode)},
    {"cuStreamEndCapture", 10000, reinterpret_cast<void*>(&cuStreamEndCapture)},
    {"cuStreamGetCaptureInfo", 10010, reinterpret_cast<void*>(&cuStreamGetCaptureInfo_v3)},
    {"cuStreamGetCaptureInfo_v3", 12030, reinterpret_cast<void*>(&cuStreamGetCaptureInfo_v3)},
    {"cuStreamUpdateCaptureDependencies", 11030, reinterpret_cast<void*>(&cuStreamUpdateCaptureDependencies_v2)},
    {"cuStreamUpdateCaptureDependencies_v2", 12030, reinterpret_cast<void*>(&cuStreamUpdateCaptureDependencies_v2)},
    {"cuGraphCreate", 10000, reinterpret_cast<void*>(&cuGraphCreate)},
    {"cuGraphDestroy", 10000, reinterpret_cast<void*>(&cuGraphDestroy)},
    {"cuGraphClone", 10000, reinterpret_cast<void*>(&cuGraphClone)},
    {"cuGraphNodeFindInClone", 10000, reinterpret_cast<void*>(&cuGraphNodeFindInClone)},
    {"cuGraphGetId", 12060, reinterpret_cast<void*>(&cuGraphGetId)},
    {"cuGraphExecGetId", 12060, reinterpret_cast<void*>(&cuGraphExecGetId)},
    {"cuGraphExecGetFlags", 12000, reinterpret_cast<void*>(&cuGraphExecGetFlags)},
    {"cuGraphGetNodes", 10000, reinterpret_cast<void*>(&cuGraphGetNodes)},
    {"cuGraphGetRootNodes", 10000, reinterpret_cast<void*>(&cuGraphGetRootNodes)},
    {"cuGraphGetEdges", 10000, reinterpret_cast<void*>(&cuGraphGetEdges_v2)},
    {"cuGraphGetEdges_v2", 12030, reinterpret_cast<void*>(&cuGraphGetEdges_v2)},
    {"cuGraphNodeGetType", 10000, reinterpret_cast<void*>(&cuGraphNodeGetType)},
    {"cuGraphNodeGetContainingGraph", 12060, reinterpret_cast<void*>(&cuGraphNodeGetContainingGraph)},
    {"cuGraphNodeGetLocalId", 12060, reinterpret_cast<void*>(&cuGraphNodeGetLocalId)},
    {"cuGraphNodeGetToolsId", 12060, reinterpret_cast<void*>(&cuGraphNodeGetToolsId)},
    {"cuGraphNodeGetDependencies", 10000, reinterpret_cast<void*>(&cuGraphNodeGetDependencies_v2)},
    {"cuGraphNodeGetDependencies_v2", 12030, reinterpret_cast<void*>(&cuGraphNodeGetDependencies_v2)},
    {"cuGraphNodeGetDependentNodes", 10000, reinterpret_cast<void*>(&cuGraphNodeGetDependentNodes_v2)},
    {"cuGraphNodeGetDependentNodes_v2", 12030, reinterpret_cast<void*>(&cuGraphNodeGetDependentNodes_v2)},
    {"cuGraphAddDependencies", 10000, reinterpret_cast<void*>(&cuGraphAddDependencies_v2)},
    {"cuGraphAddDependencies_v2", 12030, reinterpret_cast<void*>(&cuGraphAddDependencies_v2)},
    {"cuGraphRemoveDependencies", 10000, reinterpret_cast<void*>(&cuGraphRemoveDependencies_v2)},
    {"cuGraphRemoveDependencies_v2", 12030, reinterpret_cast<void*>(&cuGraphRemoveDependencies_v2)},
    {"cuGraphDestroyNode", 10000, reinterpret_cast<void*>(&cuGraphDestroyNode)},
    {"cuGraphAddEmptyNode", 10000, reinterpret_cast<void*>(&cuGraphAddEmptyNode)},
    {"cuGraphAddMemcpyNode", 10000, reinterpret_cast<void*>(&cuGraphAddMemcpyNode)},
    {"cuGraphMemcpyNodeGetParams", 10000, reinterpret_cast<void*>(&cuGraphMemcpyNodeGetParams)},
    {"cuGraphMemcpyNodeSetParams", 10000, reinterpret_cast<void*>(&cuGraphMemcpyNodeSetParams)},
    {"cuGraphAddMemsetNode", 10000, reinterpret_cast<void*>(&cuGraphAddMemsetNode)},
    {"cuGraphMemsetNodeGetParams", 10000, reinterpret_cast<void*>(&cuGraphMemsetNodeGetParams)},
    {"cuGraphMemsetNodeSetParams", 10000, reinterpret_cast<void*>(&cuGraphMemsetNodeSetParams)},
    {"cuGraphAddHostNode", 10000, reinterpret_cast<void*>(&cuGraphAddHostNode)},
    {"cuGraphHostNodeGetParams", 10000, reinterpret_cast<void*>(&cuGraphHostNodeGetParams)},
    {"cuGraphHostNodeSetParams", 10000, reinterpret_cast<void*>(&cuGraphHostNodeSetParams)},
    {"cuGraphAddChildGraphNode", 10000, reinterpret_cast<void*>(&cuGraphAddChildGraphNode)},
    {"cuGraphChildGraphNodeGetGraph", 10000, reinterpret_cast<void*>(&cuGraphChildGraphNodeGetGraph)},
    {"cuGraphAddEventRecordNode", 11010, reinterpret_cast<void*>(&cuGraphAddEventRecordNode)},
    {"cuGraphEventRecordNodeGetEvent", 11010, reinterpret_cast<void*>(&cuGraphEventRecordNodeGetEvent)},
    {"cuGraphEventRecordNodeSetEvent", 11010, reinterpret_cast<void*>(&cuGraphEventRecordNodeSetEvent)},
    {"cuGraphAddEventWaitNode", 11010, reinterpret_cast<void*>(&cuGraphAddEventWaitNode)},
    {"cuGraphEventWaitNodeGetEvent", 11010, reinterpret_cast<void*>(&cuGraphEventWaitNodeGetEvent)},
    {"cuGraphEventWaitNodeSetEvent", 11010, reinterpret_cast<void*>(&cuGraphEventWaitNodeSetEvent)},
    {"cuGraphAddBatchMemOpNode", 11070, reinterpret_cast<void*>(&cuGraphAddBatchMemOpNode)},
    {"cuGraphBatchMemOpNodeGetParams", 11070, reinterpret_cast<void*>(&cuGraphBatchMemOpNodeGetParams)},
    {"cuGraphBatchMemOpNodeSetParams", 11070, reinterpret_cast<void*>(&cuGraphBatchMemOpNodeSetParams)},
    {"cuGraphAddMemAllocNode", 11040, reinterpret_cast<void*>(&cuGraphAddMemAllocNode)},
    {"cuGraphMemAllocNodeGetParams", 11040, reinterpret_cast<void*>(&cuGraphMemAllocNodeGetParams)},
    {"cuGraphAddMemFreeNode", 11040, reinterpret_cast<void*>(&cuGraphAddMemFreeNode)},
    {"cuGraphMemFreeNodeGetParams", 11040, reinterpret_cast<void*>(&cuGraphMemFreeNodeGetParams)},
    {"cuGraphAddNode", 12020, reinterpret_cast<void*>(&cuGraphAddNode_v2)},
    {"cuGraphAddNode_v2", 12030, reinterpret_cast<void*>(&cuGraphAddNode_v2)},
    {"cuGraphNodeGetParams", 12020, reinterpret_cast<void*>(&cuGraphNodeGetParams)},
    {"cuGraphNodeSetParams", 12020, reinterpret_cast<void*>(&cuGraphNodeSetParams)},
    {"cuGraphInstantiate", 10000, reinterpret_cast<void*>(&cuGraphInstantiate)},
    {"cuGraphInstantiateWithParams", 12000, reinterpret_cast<void*>(&cuGraphInstantiateWithParams)},
    {"cuGraphExecMemcpyNodeSetParams", 10010, reinterpret_cast<void*>(&cuGraphExecMemcpyNodeSetParams)},
    {"cuGraphExecMemsetNodeSetParams", 10010, reinterpret_cast<void*>(&cuGraphExecMemsetNodeSetParams)},
    {"cuGraphExecHostNodeSetParams", 10010, reinterpret_cast<void*>(&cuGraphExecHostNodeSetParams)},
    {"cuGraphExecChildGraphNodeSetParams", 11010, reinterpret_cast<void*>(&cuGraphExecChildGraphNodeSetParams)},
    {"cuGraphExecEventRecordNodeSetEvent", 11010, reinterpret_cast<void*>(&cuGraphExecEventRecordNodeSetEvent)},
    {"cuGraphExecEventWaitNodeSetEvent", 11010, reinterpret_cast<void*>(&cuGraphExecEventWaitNodeSetEvent)},
    {"cuGraphExecBatchMemOpNodeSetParams", 11070, reinterpret_cast<void*>(&cuGraphExecBatchMemOpNodeSetParams)},
    {"cuGraphExecNodeSetParams", 12020, reinterpret_cast<void*>(&cuGraphExecNodeSetParams)},
    {"cuGraphNodeSetEnabled", 11060, reinterpret_cast<void*>(&cuGraphNodeSetEnabled)},
    {"cuGraphNodeGetEnabled", 11060, reinterpret_cast<void*>(&cuGraphNodeGetEnabled)},
    {"cuGraphExecUpdate", 10020, reinterpret_cast<void*>(&cuGraphExecUpdate_v2)},
    {"cuGraphExecUpdate_v2", 12000, reinterpret_cast<void*>(&cuGraphExecUpdate_v2)},
    {"cuGraphUpload", 11010, reinterpret_cast<void*>(&cuGraphUpload)},
    {"cuGraphLaunch", 10000, reinterpret_cast<void*>(&cuGraphLaunch)},
    {"cuGraphExecDestroy", 10000, reinterpret_cast<void*>(&cuGraphExecDestroy)},
    {"cuGraphDebugDotPrint", 11030, reinterpret_cast<void*>(&cuGraphDebugDotPrint)},
    {"cuUserObjectCreate", 11030, reinterpret_cast<void*>(&cuUserObjectCreate)},
    {"cuUserObjectRetain", 11030, reinterpret_cast<void*>(&cuUserObjectRetain)},
    {"cuUserObjectRelease", 11030, reinterpret_cast<void*>(&cuUserObjectRelease)},
    {"cuGraphRetainUserObject", 11030, reinterpret_cast<void*>(&cuGraphRetainUserObject)},
    {"cuGraphReleaseUserObject", 11030, reinterpret_cast<void*>(&cuGraphReleaseUserObject)},
    {"cuMemPoolExportToShareableHandle", 11020, reinterpret_cast<void*>(&cuMemPoolExportToShareableHandle)},
    {"cuMemPoolImportFromShareableHandle", 11020, reinterpret_cast<void*>(&cuMemPoolImportFromShareableHandle)},
    {"cuMemPoolExportPointer", 11020, reinterpret_cast<void*>(&cuMemPoolExportPointer)},
    {"cuMemPoolImportPointer", 11020, reinterpret_cast<void*>(&cuMemPoolImportPointer)},
    {"cuMemExportToShareableHandle", 10020, reinterpret_cast<void*>(&cuMemExportToShareableHandle)},
    {"cuMemImportFromShareableHandle", 10020, reinterpret_cast<void*>(&cuMemImportFromShareableHandle)},
    {"cuMemGetHandleForAddressRange", 11070, reinterpret_cast<void*>(&cuMemGetHandleForAddressRange)},
    {"cuIpcGetEventHandle", 4010, reinterpret_cast<void*>(&cuIpcGetEventHandle)},
    {"cuIpcOpenEventHandle", 4010, reinterpret_cast<void*>(&cuIpcOpenEventHandle)},
    {"cuIpcGetMemHandle", 4010, reinterpret_cast<void*>(&cuIpcGetMemHandle)},
    {"cuIpcOpenMemHandle", 4010, reinterpret_cast<void*>(&cuIpcOpenMemHandle_v2)},
    {"cuIpcOpenMemHandle_v2", 12000, reinterpret_cast<void*>(&cuIpcOpenMemHandle_v2)},
    {"cuIpcCloseMemHandle", 4010, reinterpret_cast<void*>(&cuIpcCloseMemHandle)},
    {"cuDeviceGetDevResource", 12040, reinterpret_cast<void*>(&cuDeviceGetDevResource)},
    {"cuDevSmResourceSplitByCount", 12040, reinterpret_cast<void*>(&cuDevSmResourceSplitByCount)},
    {"cuDevSmResourceSplit", 13010, reinterpret_cast<void*>(&cuDevSmResourceSplit)},
    {"cuDevResourceGenerateDesc", 12040, reinterpret_cast<void*>(&cuDevResourceGenerateDesc)},
    {"cuGreenCtxCreate", 12040, reinterpret_cast<void*>(&cuGreenCtxCreate)},
    {"cuGreenCtxDestroy", 12040, reinterpret_cast<void*>(&cuGreenCtxDestroy)},
    {"cuCtxFromGreenCtx", 12040, reinterpret_cast<void*>(&cuCtxFromGreenCtx)},
    {"cuCtxGetDevResource", 12040, reinterpret_cast<void*>(&cuCtxGetDevResource)},
    {"cuGreenCtxGetDevResource", 12040, reinterpret_cast<void*>(&cuGreenCtxGetDevResource)},
    {"cuGreenCtxGetId", 12080, reinterpret_cast<void*>(&cuGreenCtxGetId)},
    {"cuGreenCtxRecordEvent", 12040, reinterpret_cast<void*>(&cuGreenCtxRecordEvent)},
    {"cuGreenCtxWaitEvent", 12040, reinterpret_cast<void*>(&cuGreenCtxWaitEvent)},
    {"cuGreenCtxStreamCreate", 12040, reinterpret_cast<void*>(&cuGreenCtxStreamCreate)},
    {"cuStreamGetGreenCtx", 12040, reinterpret_cast<void*>(&cuStreamGetGreenCtx)},
    {"cuStreamGetDevResource", 13010, reinterpret_cast<void*>(&cuStreamGetDevResource)},
    {"cuStreamBeginRecaptureToGraph", 13010, reinterpret_cast<void*>(&cuStreamBeginRecaptureToGraph)},
    {"cuGraphConditionalHandleCreate", 12040, reinterpret_cast<void*>(&cuGraphConditionalHandleCreate)},
    {"cuImportExternalMemory", 10000, reinterpret_cast<void*>(&cuImportExternalMemory)},
    {"cuDestroyExternalMemory", 10000, reinterpret_cast<void*>(&cuDestroyExternalMemory)},
    {"cuExternalMemoryGetMappedBuffer", 10000, reinterpret_cast<void*>(&cuExternalMemoryGetMappedBuffer)},
    {"cuImportExternalSemaphore", 10000, reinterpret_cast<void*>(&cuImportExternalSemaphore)},
    {"cuDestroyExternalSemaphore", 10000, reinterpret_cast<void*>(&cuDestroyExternalSemaphore)},
    {"cuSignalExternalSemaphoresAsync", 10000, reinterpret_cast<void*>(&cuSignalExternalSemaphoresAsync)},
    {"cuWaitExternalSemaphoresAsync", 10000, reinterpret_cast<void*>(&cuWaitExternalSemaphoresAsync)},
    {"cuGraphAddExternalSemaphoresSignalNode", 11020, reinterpret_cast<void*>(&cuGraphAddExternalSemaphoresSignalNode)},
    {"cuGraphExternalSemaphoresSignalNodeGetParams", 11020, reinterpret_cast<void*>(&cuGraphExternalSemaphoresSignalNodeGetParams)},
    {"cuGraphExternalSemaphoresSignalNodeSetParams", 11020, reinterpret_cast<void*>(&cuGraphExternalSemaphoresSignalNodeSetParams)},
    {"cuGraphExecExternalSemaphoresSignalNodeSetParams", 11020, reinterpret_cast<void*>(&cuGraphExecExternalSemaphoresSignalNodeSetParams)},
    {"cuGraphAddExternalSemaphoresWaitNode", 11020, reinterpret_cast<void*>(&cuGraphAddExternalSemaphoresWaitNode)},
    {"cuGraphExternalSemaphoresWaitNodeGetParams", 11020, reinterpret_cast<void*>(&cuGraphExternalSemaphoresWaitNodeGetParams)},
    {"cuGraphExternalSemaphoresWaitNodeSetParams", 11020, reinterpret_cast<void*>(&cuGraphExternalSemaphoresWaitNodeSetParams)},
    {"cuGraphExecExternalSemaphoresWaitNodeSetParams", 11020, reinterpret_cast<void*>(&cuGraphExecExternalSemaphoresWaitNodeSetParams)},
    {"cuLogsCurrent", 12090, reinterpret_cast<void*>(&cuLogsCurrent)},
    {"cuLogsDumpToFile", 12090, reinterpret_cast<void*>(&cuLogsDumpToFile)},
    {"cuLogsDumpToMemory", 12090, reinterpret_cast<void*>(&cuLogsDumpToMemory)},
    {"cuLogsRegisterCallback", 12090, reinterpret_cast<void*>(&cuLogsRegisterCallback)},
    {"cuLogsUnregisterCallback", 12090, reinterpret_cast<void*>(&cuLogsUnregisterCallback)},
    {"cuDeviceRegisterAsyncNotification", 12040, reinterpret_cast<void*>(&cuDeviceRegisterAsyncNotification)},
    {"cuDeviceUnregisterAsyncNotification", 12040, reinterpret_cast<void*>(&cuDeviceUnregisterAsyncNotification)},
    {"cuCoredumpGetAttribute", 12010, reinterpret_cast<void*>(&cuCoredumpGetAttribute)},
    {"cuCoredumpGetAttributeGlobal", 12010, reinterpret_cast<void*>(&cuCoredumpGetAttributeGlobal)},
    {"cuCoredumpSetAttribute", 12010, reinterpret_cast<void*>(&cuCoredumpSetAttribute)},
    {"cuCoredumpSetAttributeGlobal", 12010, reinterpret_cast<void*>(&cuCoredumpSetAttributeGlobal)},
    {"cuCoredumpRegisterStartCallback", 13010, reinterpret_cast<void*>(&cuCoredumpRegisterStartCallback)},
    {"cuCoredumpDeregisterStartCallback", 13010, reinterpret_cast<void*>(&cuCoredumpDeregisterStartCallback)},
    {"cuCoredumpRegisterCompleteCallback", 13010, reinterpret_cast<void*>(&cuCoredumpRegisterCompleteCallback)},
    {"cuCoredumpDeregisterCompleteCallback", 13010, reinterpret_cast<void*>(&cuCoredumpDeregisterCompleteCallback)},
    {"cuDeviceGetCliqueCount", 13050, reinterpret_cast<void*>(&cuDeviceGetCliqueCount)},
    {"cuDeviceGetCliqueInfo", 13050, reinterpret_cast<void*>(&cuDeviceGetCliqueInfo)},
    {"cuDeviceGetFabricClusterUuid", 13050, reinterpret_cast<void*>(&cuDeviceGetFabricClusterUuid)},
    {"cuTensorMapEncodeTiled", 12000, reinterpret_cast<void*>(&cuTensorMapEncodeTiled)},
    {"cuTensorMapEncodeIm2col", 12000, reinterpret_cast<void*>(&cuTensorMapEncodeIm2col)},
    {"cuTensorMapEncodeIm2colWide", 12080, reinterpret_cast<void*>(&cuTensorMapEncodeIm2colWide)},
    {"cuTensorMapReplaceAddress", 12000, reinterpret_cast<void*>(&cuTensorMapReplaceAddress)},
    {"cuTensorMapSetAllocationClass", 13050, reinterpret_cast<void*>(&cuTensorMapSetAllocationClass)},
    {"cuMulticastCreate", 12010, reinterpret_cast<void*>(&cuMulticastCreate)},
    {"cuMulticastAddDevice", 12010, reinterpret_cast<void*>(&cuMulticastAddDevice)},
    {"cuMulticastBindMem", 12010, reinterpret_cast<void*>(&cuMulticastBindMem)},
    {"cuMulticastBindMem_v2", 13050, reinterpret_cast<void*>(&cuMulticastBindMem_v2)},
    {"cuMulticastBindAddr", 12010, reinterpret_cast<void*>(&cuMulticastBindAddr)},
    {"cuMulticastBindAddr_v2", 13050, reinterpret_cast<void*>(&cuMulticastBindAddr_v2)},
    {"cuMulticastUnbind", 12010, reinterpret_cast<void*>(&cuMulticastUnbind)},
    {"cuMulticastGetGranularity", 12010, reinterpret_cast<void*>(&cuMulticastGetGranularity)},
    {"cuCheckpointProcessGetState", 12080, reinterpret_cast<void*>(&cuCheckpointProcessGetState)},
    {"cuCheckpointProcessLock", 12080, reinterpret_cast<void*>(&cuCheckpointProcessLock)},
    {"cuCheckpointProcessCheckpoint", 12080, reinterpret_cast<void*>(&cuCheckpointProcessCheckpoint)},
    {"cuCheckpointProcessRestore", 12080, reinterpret_cast<void*>(&cuCheckpointProcessRestore)},
    {"cuCheckpointProcessUnlock", 12080, reinterpret_cast<void*>(&cuCheckpointProcessUnlock)},
    {"cuCheckpointOperationComplete", 13050, reinterpret_cast<void*>(&cuCheckpointOperationComplete)},
    {"cuCheckpointProcessGetRestoreThreadId", 12080, reinterpret_cast<void*>(&cuCheckpointProcessGetRestoreThreadId)},
    {"cuStreamBeginCaptureToCig", 13050, reinterpret_cast<void*>(&cuStreamBeginCaptureToCig)},
    {"cuStreamEndCaptureToCig", 13050, reinterpret_cast<void*>(&cuStreamEndCaptureToCig)},
    {"cuMemBatchDecompressAsync", 12080, reinterpret_cast<void*>(&cuMemBatchDecompressAsync)},
    {"cuFabricCpyBatchAsync", 13050, reinterpret_cast<void*>(&cuFabricCpyBatchAsync)},
    {"cuGetExportTable", 3000, reinterpret_cast<void*>(&cuGetExportTable)},
    {"cuDeviceGetNvSciSyncAttributes", 10020, reinterpret_cast<void*>(&cuDeviceGetNvSciSyncAttributes)},
    {"cuGraphicsUnregisterResource", 3000, reinterpret_cast<void*>(&cuGraphicsUnregisterResource)},
    {"cuGraphicsSubResourceGetMappedArray", 3000, reinterpret_cast<void*>(&cuGraphicsSubResourceGetMappedArray)},
    {"cuGraphicsResourceGetMappedMipmappedArray", 5000, reinterpret_cast<void*>(&cuGraphicsResourceGetMappedMipmappedArray)},
    {"cuGraphicsResourceGetMappedPointer", 3000, reinterpret_cast<void*>(&cuGraphicsResourceGetMappedPointer_v2)},
    {"cuGraphicsResourceGetMappedPointer_v2", 3020, reinterpret_cast<void*>(&cuGraphicsResourceGetMappedPointer_v2)},
    {"cuGraphicsResourceSetMapFlags", 3000, reinterpret_cast<void*>(&cuGraphicsResourceSetMapFlags_v2)},
    {"cuGraphicsResourceSetMapFlags_v2", 6050, reinterpret_cast<void*>(&cuGraphicsResourceSetMapFlags_v2)},
    {"cuGraphicsMapResources", 3000, reinterpret_cast<void*>(&cuGraphicsMapResources)},
    {"cuGraphicsUnmapResources", 3000, reinterpret_cast<void*>(&cuGraphicsUnmapResources)},
    {"cuLogicalEndpointIdReserve", 13050, reinterpret_cast<void*>(&cuLogicalEndpointIdReserve)},
    {"cuLogicalEndpointIdRelease", 13050, reinterpret_cast<void*>(&cuLogicalEndpointIdRelease)},
    {"cuLogicalEndpointCreate", 13050, reinterpret_cast<void*>(&cuLogicalEndpointCreate)},
    {"cuLogicalEndpointAddDevice", 13050, reinterpret_cast<void*>(&cuLogicalEndpointAddDevice)},
    {"cuLogicalEndpointDestroy", 13050, reinterpret_cast<void*>(&cuLogicalEndpointDestroy)},
    {"cuLogicalEndpointBindAddr", 13050, reinterpret_cast<void*>(&cuLogicalEndpointBindAddr)},
    {"cuLogicalEndpointBindMem", 13050, reinterpret_cast<void*>(&cuLogicalEndpointBindMem)},
    {"cuLogicalEndpointUnbind", 13050, reinterpret_cast<void*>(&cuLogicalEndpointUnbind)},
    {"cuLogicalEndpointExport", 13050, reinterpret_cast<void*>(&cuLogicalEndpointExport)},
    {"cuLogicalEndpointImport", 13050, reinterpret_cast<void*>(&cuLogicalEndpointImport)},
    {"cuLogicalEndpointGetLimits", 13050, reinterpret_cast<void*>(&cuLogicalEndpointGetLimits)},
    {"cuLogicalEndpointQuery", 13050, reinterpret_cast<void*>(&cuLogicalEndpointQuery)},
    {"cuModuleLoad", 2000, reinterpret_cast<void*>(&cuModuleLoad)},
    {"cuModuleLoadData", 2000, reinterpret_cast<void*>(&cuModuleLoadData)},
    {"cuModuleLoadDataEx", 2010, reinterpret_cast<void*>(&cuModuleLoadDataEx)},
    {"cuModuleLoadFatBinary", 2000, reinterpret_cast<void*>(&cuModuleLoadFatBinary)},
    {"cuModuleUnload", 2000, reinterpret_cast<void*>(&cuModuleUnload)},
    {"cuModuleGetLoadingMode", 11070, reinterpret_cast<void*>(&cuModuleGetLoadingMode)},
    {"cuModuleGetFunction", 2000, reinterpret_cast<void*>(&cuModuleGetFunction)},
    {"cuModuleGetFunctionCount", 12000, reinterpret_cast<void*>(&cuModuleGetFunctionCount)},
    {"cuModuleEnumerateFunctions", 12000, reinterpret_cast<void*>(&cuModuleEnumerateFunctions)},
    {"cuModuleGetGlobal", 2000, reinterpret_cast<void*>(&cuModuleGetGlobal_v2)},
    {"cuModuleGetGlobal_v2", 3020, reinterpret_cast<void*>(&cuModuleGetGlobal_v2)},
    {"cuModuleGetTexRef", 2000, reinterpret_cast<void*>(&cuModuleGetTexRef)},
    {"cuModuleGetSurfRef", 3000, reinterpret_cast<void*>(&cuModuleGetSurfRef)},
    {"cuLibraryLoadData", 12000, reinterpret_cast<void*>(&cuLibraryLoadData)},
    {"cuLibraryLoadFromFile", 12000, reinterpret_cast<void*>(&cuLibraryLoadFromFile)},
    {"cuLibraryUnload", 12000, reinterpret_cast<void*>(&cuLibraryUnload)},
    {"cuLibraryGetKernel", 12000, reinterpret_cast<void*>(&cuLibraryGetKernel)},
    {"cuLibraryGetKernelCount", 12000, reinterpret_cast<void*>(&cuLibraryGetKernelCount)},
    {"cuLibraryEnumerateKernels", 12000, reinterpret_cast<void*>(&cuLibraryEnumerateKernels)},
    {"cuLibraryGetModule", 12000, reinterpret_cast<void*>(&cuLibraryGetModule)},
    {"cuLibraryGetGlobal", 12000, reinterpret_cast<void*>(&cuLibraryGetGlobal)},
    {"cuLibraryGetManaged", 12000, reinterpret_cast<void*>(&cuLibraryGetManaged)},
    {"cuLibraryGetUnifiedFunction", 12000, reinterpret_cast<void*>(&cuLibraryGetUnifiedFunction)},
    {"cuKernelGetFunction", 12000, reinterpret_cast<void*>(&cuKernelGetFunction)},
    {"cuKernelGetLibrary", 12000, reinterpret_cast<void*>(&cuKernelGetLibrary)},
    {"cuKernelGetAttribute", 12000, reinterpret_cast<void*>(&cuKernelGetAttribute)},
    {"cuKernelSetAttribute", 12000, reinterpret_cast<void*>(&cuKernelSetAttribute)},
    {"cuKernelSetCacheConfig", 12000, reinterpret_cast<void*>(&cuKernelSetCacheConfig)},
    {"cuKernelGetName", 12030, reinterpret_cast<void*>(&cuKernelGetName)},
    {"cuKernelGetParamInfo", 12040, reinterpret_cast<void*>(&cuKernelGetParamInfo)},
    {"cuKernelGetParamCount", 13050, reinterpret_cast<void*>(&cuKernelGetParamCount)},
    {"cuLinkCreate", 5050, reinterpret_cast<void*>(&cuLinkCreate_v2)},
    {"cuLinkCreate_v2", 6050, reinterpret_cast<void*>(&cuLinkCreate_v2)},
    {"cuLinkAddData", 5050, reinterpret_cast<void*>(&cuLinkAddData_v2)},
    {"cuLinkAddData_v2", 6050, reinterpret_cast<void*>(&cuLinkAddData_v2)},
    {"cuLinkAddFile", 5050, reinterpret_cast<void*>(&cuLinkAddFile_v2)},
    {"cuLinkAddFile_v2", 6050, reinterpret_cast<void*>(&cuLinkAddFile_v2)},
    {"cuLinkComplete", 5050, reinterpret_cast<void*>(&cuLinkComplete)},
    {"cuLinkDestroy", 5050, reinterpret_cast<void*>(&cuLinkDestroy)},
    {"cuFuncGetAttribute", 2020, reinterpret_cast<void*>(&cuFuncGetAttribute)},
    {"cuFuncSetAttribute", 9000, reinterpret_cast<void*>(&cuFuncSetAttribute)},
    {"cuFuncSetCacheConfig", 3000, reinterpret_cast<void*>(&cuFuncSetCacheConfig)},
    {"cuFuncSetSharedMemConfig", 4020, reinterpret_cast<void*>(&cuFuncSetSharedMemConfig)},
    {"cuFuncGetModule", 11000, reinterpret_cast<void*>(&cuFuncGetModule)},
    {"cuFuncGetName", 12030, reinterpret_cast<void*>(&cuFuncGetName)},
    {"cuFuncGetParamInfo", 12040, reinterpret_cast<void*>(&cuFuncGetParamInfo)},
    {"cuFuncGetParamCount", 13050, reinterpret_cast<void*>(&cuFuncGetParamCount)},
    {"cuFuncIsLoaded", 12040, reinterpret_cast<void*>(&cuFuncIsLoaded)},
    {"cuFuncLoad", 12040, reinterpret_cast<void*>(&cuFuncLoad)},
    {"cuFuncSetBlockShape", 2000, reinterpret_cast<void*>(&cuFuncSetBlockShape)},
    {"cuFuncSetSharedSize", 2000, reinterpret_cast<void*>(&cuFuncSetSharedSize)},
    {"cuOccupancyMaxActiveBlocksPerMultiprocessor", 6050, reinterpret_cast<void*>(&cuOccupancyMaxActiveBlocksPerMultiprocessor)},
    {"cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags", 7000, reinterpret_cast<void*>(&cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags)},
    {"cuOccupancyMaxPotentialBlockSize", 6050, reinterpret_cast<void*>(&cuOccupancyMaxPotentialBlockSize)},
    {"cuOccupancyMaxPotentialBlockSizeWithFlags", 7000, reinterpret_cast<void*>(&cuOccupancyMaxPotentialBlockSizeWithFlags)},
    {"cuOccupancyAvailableDynamicSMemPerBlock", 10020, reinterpret_cast<void*>(&cuOccupancyAvailableDynamicSMemPerBlock)},
    {"cuOccupancyMaxPotentialClusterSize", 11080, reinterpret_cast<void*>(&cuOccupancyMaxPotentialClusterSize)},
    {"cuOccupancyMaxActiveClusters", 11080, reinterpret_cast<void*>(&cuOccupancyMaxActiveClusters)},
    {"cuGraphAddKernelNode", 10000, reinterpret_cast<void*>(&cuGraphAddKernelNode_v2)},
    {"cuGraphAddKernelNode_v2", 12000, reinterpret_cast<void*>(&cuGraphAddKernelNode_v2)},
    {"cuGraphKernelNodeGetParams", 10000, reinterpret_cast<void*>(&cuGraphKernelNodeGetParams_v2)},
    {"cuGraphKernelNodeGetParams_v2", 12000, reinterpret_cast<void*>(&cuGraphKernelNodeGetParams_v2)},
    {"cuGraphKernelNodeSetParams", 10000, reinterpret_cast<void*>(&cuGraphKernelNodeSetParams_v2)},
    {"cuGraphKernelNodeSetParams_v2", 12000, reinterpret_cast<void*>(&cuGraphKernelNodeSetParams_v2)},
    {"cuGraphExecKernelNodeSetParams", 10010, reinterpret_cast<void*>(&cuGraphExecKernelNodeSetParams_v2)},
    {"cuGraphExecKernelNodeSetParams_v2", 12000, reinterpret_cast<void*>(&cuGraphExecKernelNodeSetParams_v2)},
    {"cuGraphKernelNodeCopyAttributes", 11000, reinterpret_cast<void*>(&cuGraphKernelNodeCopyAttributes)},
    {"cuGraphKernelNodeGetAttribute", 11000, reinterpret_cast<void*>(&cuGraphKernelNodeGetAttribute)},
    {"cuGraphKernelNodeSetAttribute", 11000, reinterpret_cast<void*>(&cuGraphKernelNodeSetAttribute)},
    {"cuLaunchKernel", 4000, reinterpret_cast<void*>(&cuLaunchKernel)},
    {"cuLaunchKernelEx", 11080, reinterpret_cast<void*>(&cuLaunchKernelEx)},
    {"cuLaunchCooperativeKernel", 9000, reinterpret_cast<void*>(&cuLaunchCooperativeKernel)},
    {"cuLaunchCooperativeKernelMultiDevice", 9000, reinterpret_cast<void*>(&cuLaunchCooperativeKernelMultiDevice)},
    {"cuLaunch", 2000, reinterpret_cast<void*>(&cuLaunch)},
    {"cuLaunchGrid", 2000, reinterpret_cast<void*>(&cuLaunchGrid)},
    {"cuLaunchGridAsync", 2000, reinterpret_cast<void*>(&cuLaunchGridAsync)},
    {"cuParamSetSize", 2000, reinterpret_cast<void*>(&cuParamSetSize)},
    {"cuParamSeti", 2000, reinterpret_cast<void*>(&cuParamSeti)},
    {"cuParamSetf", 2000, reinterpret_cast<void*>(&cuParamSetf)},
    {"cuParamSetv", 2000, reinterpret_cast<void*>(&cuParamSetv)},
    {"cuParamSetTexRef", 2000, reinterpret_cast<void*>(&cuParamSetTexRef)},
  };

  const bool want_ptsz = (flags & CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM) != 0 &&
                         (flags & CU_GET_PROC_ADDRESS_LEGACY_STREAM) == 0;
  if (want_ptsz) {
    if (strcmp(symbol, "cuStreamGetCtx") == 0 || strcmp(symbol, "cuStreamGetCtx_v2") == 0) {
      if (cudaVersion < 12050) {
        *pfn = nullptr;
        if (symbolStatus) *symbolStatus = CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT;
        return CUDA_SUCCESS;
      }
      *pfn = reinterpret_cast<void*>(&cuStreamGetCtx_v2_ptsz);
      if (symbolStatus) *symbolStatus = CU_GET_PROC_ADDRESS_SUCCESS;
      return CUDA_SUCCESS;
    }
    if (strcmp(symbol, "cuLaunchHostFunc") == 0) {
      if (cudaVersion < 10000) {
        *pfn = nullptr;
        if (symbolStatus) *symbolStatus = CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT;
        return CUDA_SUCCESS;
      }
      *pfn = reinterpret_cast<void*>(&cuLaunchHostFunc_ptsz);
      if (symbolStatus) *symbolStatus = CU_GET_PROC_ADDRESS_SUCCESS;
      return CUDA_SUCCESS;
    }
    if (strcmp(symbol, "cuLaunchHostFunc_v2") == 0) {
      if (cudaVersion < 13050) {
        *pfn = nullptr;
        if (symbolStatus) *symbolStatus = CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT;
        return CUDA_SUCCESS;
      }
      *pfn = reinterpret_cast<void*>(&cuLaunchHostFunc_v2_ptsz);
      if (symbolStatus) *symbolStatus = CU_GET_PROC_ADDRESS_SUCCESS;
      return CUDA_SUCCESS;
    }
  }

  for (size_t i = 0; i < sizeof(kTable) / sizeof(kTable[0]); ++i) {
    if (strcmp(kTable[i].name, symbol) == 0) {
      if (cudaVersion < kTable[i].min_version) {
        *pfn = nullptr;
        if (symbolStatus) *symbolStatus = CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT;
        return CUDA_SUCCESS;
      }
      *pfn = kTable[i].fn;
      if (symbolStatus) *symbolStatus = CU_GET_PROC_ADDRESS_SUCCESS;
      return CUDA_SUCCESS;
    }
  }
  *pfn = nullptr;
  if (symbolStatus) *symbolStatus = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
  return CUDA_SUCCESS;
}

cudaError_t CUDARTAPI cudaGetDriverEntryPointByVersion(const char* symbol, void** funcPtr, unsigned int cudaVersion,
                                                       unsigned long long flags,
                                                       enum cudaDriverEntryPointQueryResult* driverStatus) {
  if (g_tls.in_callback) return rt_ret(cudaErrorNotPermitted);
  CUdriverProcAddressQueryResult q = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
  const CUresult r = cuGetProcAddress_v2(symbol, funcPtr, static_cast<int>(cudaVersion), flags, &q);
  if (driverStatus) *driverStatus = static_cast<enum cudaDriverEntryPointQueryResult>(static_cast<int>(q));
  return rt_ret(static_cast<cudaError_t>(static_cast<int>(r)));
}

cudaError_t CUDARTAPI cudaGetDriverEntryPoint(const char* symbol, void** funcPtr, unsigned long long flags,
                                              enum cudaDriverEntryPointQueryResult* driverStatus) {
  return cudaGetDriverEntryPointByVersion(symbol, funcPtr, CUDART_VERSION, flags, driverStatus);
}

}  // extern "C"
