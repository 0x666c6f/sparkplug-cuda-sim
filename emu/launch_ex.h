/* launch_ex.h: `cudaLaunchKernelEx` for the CPU, the call behind a launcher that fills in a `cudaLaunchConfig_t`.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Include it explicitly, before or after cuda_builtins.h. It is outside API 1.
 *
 *   - Geometry: the config's grid, block and dynamic shared memory go to `emu::run_grid` as they are.
 *   - Arguments: each is converted to its parameter's type once, before the first thread. Every thread then has its own
 *     copy, so a kernel that writes to a parameter changes neither another thread's nor the caller's.
 *   - Order: the grid is complete when the call returns. Launches run in the order of the calls, whatever their streams.
 *     The programmatic serialization and priority attributes permit a device to overlap or reorder; here they are
 *     accepted and change nothing. A missing wait or stream dependency is therefore not found.
 *   - Clusters: the cluster dimension groups the blocks (cluster.h). The scheduling policy says where a device places them and
 *     changes nothing here. A preferred dimension is what the clusters have, unless `emu::choose_clusters` says otherwise. More than 8 blocks need `emu::non_portable_clusters` for the kernel. The portable cluster size mode
 *     is refused for every value, as driver 580 of a GB10 does, though CUDA 13.5 declares it.
 *   - Refusals: a launch that cannot run stops the process. It does not return an error, because launchers may
 *     discard the result. The call returns 0 (`cudaSuccess`) or not at all.
 *
 * `cudaOccupancyMaxPotentialClusterSize` and `cudaOccupancyMaxActiveClusters` answer for the same configuration as a GB10
 * with CUDA 13.5 does for a kernel with few registers (tests/cluster_occupancy_runtime). Unlike a launch they return
 * their errors, and record them for cudaGetLastError(). A null configuration stops the process: the GB10 driver
 * dereferences it. */
#ifndef CUDA_EMU_LAUNCH_EX_H
#define CUDA_EMU_LAUNCH_EX_H

#include <type_traits>
#include <utility>

#include "cuda_runtime.h"
#include "cuda_emu.h"
#include "device_names.h" /* the dynamic shared memory that cudaFuncSetAttribute lets a kernel have */
#include "runtime_state.h"

namespace emu {

void run_grid(dim3 grid, dim3 dims, dim3 cluster, size_t smem, std::function<void()> body, bool non_portable, dim3 preferred); /* of cluster.h, without its device names */
bool non_portable_clusters(const void* kernel);
bool declared_cluster_dims(const void* kernel, dim3& dims);

inline void launch_config(const cudaLaunchConfig_t* config, const void* kernel, std::function<void()> body) {
  if (B.cur || launching()) stop("a launch from inside a kernel");
  B.idx = {0, 0, 0}; /* a refusal names no block of the launch before */
  if (!config) stop("a launch without a configuration");
  if (!kernel) stop("a launch without a kernel");
  /* By position: cuda_builtins.h makes macros of the names gridDim and blockDim. */
  const auto& [grid, block, smem, stream, attrs, count] = *config;
  (void)stream;
  if (count && !attrs) stop("launch attributes are counted and not given");
  dim3 cluster(0, 0, 0), preferred(0, 0, 0);
  bool has_cluster_attr = false;
  for (unsigned i = 0; i < count; i++) {
    const auto& val = attrs[i].val;
    switch (attrs[i].id) {
      case cudaLaunchAttributeProgrammaticStreamSerialization:
      case cudaLaunchAttributePriority: break;
      case cudaLaunchAttributeClusterDimension:
        cluster = dim3(val.clusterDim.x, val.clusterDim.y, val.clusterDim.z);
        has_cluster_attr = true;
        break;
      case cudaLaunchAttributePreferredClusterDimension: preferred = dim3(val.preferredClusterDim.x, val.preferredClusterDim.y, val.preferredClusterDim.z); break;
      case cudaLaunchAttributeClusterSchedulingPolicyPreference:
        if (unsigned(val.clusterSchedulingPolicyPreference) > cudaClusterSchedulingPolicyLoadBalancing) stop("a cluster scheduling policy the emulator does not have");
        break;
      case cudaLaunchAttributePortableClusterSizeMode:
        stop("cudaLaunchAttributePortableClusterSizeMode, which driver 580 of a GB10 refuses with cudaErrorInvalidValue: allow the size for the kernel");
      default: stop("a launch attribute the emulator does not have");
    }
  }
  dim3 declared{};
  if (declared_cluster_dims(kernel, declared)) {
    if (has_cluster_attr) {
      if (cluster.x != declared.x || cluster.y != declared.y || cluster.z != declared.z)
        stop("cluster dimension does not match the kernel's __cluster_dims__");
    } else {
      cluster = declared;
    }
  }
  if (!grid.x || !grid.y || !grid.z) stop("a launch of an empty grid");
  if (grid.x > 0x7FFFFFFFu || grid.y > 65535u || grid.z > 65535u) stop("a larger grid than a device takes");
  if (too_large(block)) stop("a larger block than a device takes");
  run_grid(grid, block, cluster, smem, std::move(body), non_portable_clusters(kernel), preferred); /* checks the clusters, the rest of the block, and the shared memory */
}

/* The answers of a GB10 to the two cluster occupancy queries (`active`: cudaOccupancyMaxActiveClusters), measured
 * over 5,120 shapes of tests/cluster_occupancy_runtime: a cluster launch has at most 2 blocks on each processor, 1
 * from 769 threads or when 2 blocks with 1,024 bytes reserved each do not fit in 102,400 bytes of shared memory. Its
 * 48 processors form 4 groups of 12, each with whole clusters, and a cluster has at most 12 blocks. */
inline cudaError_t cluster_occupancy(const void* kernel, const cudaLaunchConfig_t* config, int* out, bool active) {
  if (B.cur || launching()) stop("a cluster occupancy query from inside a kernel");
  if (!config) stop("a cluster occupancy query without a configuration, which the GB10 driver dereferences");
  const auto& [grid, block, smem, stream, attrs, count] = *config;
  (void)stream;
  const auto refuse = [](cudaError_t error) { return rt::record_error(error); };
  if (!out || (count && !attrs)) return refuse(cudaErrorInvalidValue);
  dim3 cluster(0, 0, 0);
  bool has_cluster = false, has_preferred = false;
  for (unsigned i = 0; i < count; i++) {
    switch (attrs[i].id) {
      case cudaLaunchAttributeProgrammaticStreamSerialization:
      case cudaLaunchAttributePriority: break;
      case cudaLaunchAttributeClusterDimension: /* the last one counts */
        cluster = dim3(attrs[i].val.clusterDim.x, attrs[i].val.clusterDim.y, attrs[i].val.clusterDim.z);
        has_cluster = true;
        break;
      case cudaLaunchAttributePreferredClusterDimension: has_preferred = true; break; /* it changes no answer */
      case cudaLaunchAttributeClusterSchedulingPolicyPreference:
        if (unsigned(attrs[i].val.clusterSchedulingPolicyPreference) > cudaClusterSchedulingPolicyLoadBalancing) stop("a cluster scheduling policy the emulator does not have");
        break;
      case cudaLaunchAttributePortableClusterSizeMode: return refuse(cudaErrorInvalidValue); /* for every value, as driver 580 */
      default: stop("a launch attribute the emulator does not have");
    }
  }
  if (!grid.x || !grid.y || !grid.z || !block.x || !block.y || !block.z) return refuse(cudaErrorInvalidValue);
  dim3 declared{};
  if (declared_cluster_dims(kernel, declared)) {
    if (!has_cluster) cluster = declared, has_cluster = true;
    else if (cluster.x != declared.x || cluster.y != declared.y || cluster.z != declared.z) return refuse(cudaErrorInvalidClusterSize);
  }
  if (has_preferred && !has_cluster) return refuse(cudaErrorInvalidClusterSize);
  const bool wide = non_portable_clusters(kernel);
  const uint64_t size = uint64_t(cluster.x) * cluster.y * cluster.z;
  if (has_cluster && (!size || grid.x % cluster.x || grid.y % cluster.y || grid.z % cluster.z || (!wide && size > 8)))
    return refuse(cudaErrorInvalidClusterSize);
  const uint64_t threads = uint64_t(block.x) * block.y * block.z;
  const bool fits = threads <= 1024 && smem <= size_t(occupancy::most_shared(kernel));
  if (!active) {
    *out = fits ? (wide ? 12 : 8) : 0;
  } else if (!fits || !has_cluster || size > 12) {
    *out = 0;
  } else {
    const int blocks = int(std::min<uint64_t>({2, 1536 / threads, 102400 / (uint64_t(smem) + 1024)}));
    *out = 4 * int(12 * blocks / size);
  }
  return cudaSuccess;
}

// Host code compiled as C++ can supply the types discarded by the C launch ABI.
class BasicLaunchBinding {
 public:
  using Invoke = cudaError_t (*)(const void*, dim3, dim3, size_t, void**);
  BasicLaunchBinding(const void* kernel, Invoke invoke);
  ~BasicLaunchBinding();
  BasicLaunchBinding(const BasicLaunchBinding&) = delete;
  BasicLaunchBinding& operator=(const BasicLaunchBinding&) = delete;
  static Invoke find(const void* kernel);

 private:
  const void* kernel_;
  Invoke invoke_;
  BasicLaunchBinding* previous_;
  static thread_local BasicLaunchBinding* current_;
};

template <class... K, size_t... I>
cudaError_t invoke_basic(const void* address, dim3 grid, dim3 block, size_t shared,
                         void** args, std::index_sequence<I...>, bool cooperative = false) {
  if constexpr (sizeof...(K) != 0) {
    if (!args || ((args[I] == nullptr) || ...)) return cudaErrorInvalidValue;
  }
  auto kernel = reinterpret_cast<void (*)(K...)>(const_cast<void*>(address));
  dim3 declared{};
  if (declared_cluster_dims(address, declared)) {
    /* The kernel's __cluster_dims__ give the cluster, as on a GB10 (tests/cluster_dims_basic_launch), which refuses a
       grid of partial clusters and more than 8 blocks without cudaFuncAttributeNonPortableClusterSizeAllowed. */
    const bool wide = non_portable_clusters(address);
    if (grid.x % declared.x || grid.y % declared.y || grid.z % declared.z || (!wide && declared.x * declared.y * declared.z > 8))
      return cudaErrorInvalidClusterSize;
    [&](K... values) {
      run_grid(grid, block, declared, shared, [=] { kernel(values...); }, wide, dim3(0, 0, 0));
    }(*static_cast<const K*>(args[I])...);
    return cudaSuccess;
  }
  [&](K... values) {
    if (cooperative)
      run_cooperative_grid(grid, block, shared, [=] { kernel(values...); });
    else
      run_grid(grid, block, shared, [=] { kernel(values...); });
  }(*static_cast<const K*>(args[I])...);
  return cudaSuccess;
}

template <class... K>
BasicLaunchBinding bind_basic_launch(void (*kernel)(K...)) {
  static_assert((std::is_trivially_copyable_v<K> && ...), "kernel parameters must be plain values");
  return {reinterpret_cast<const void*>(kernel),
          [](const void* address, dim3 grid, dim3 block, size_t shared, void** args) {
            return invoke_basic<K...>(address, grid, block, shared, args,
                                      std::index_sequence_for<K...>{});
          }};
}


// The same for cudaLaunchCooperativeKernel: the host entry and how to run all its blocks together (emu/launch_memory.cpp).
class CooperativeLaunchBinding {
 public:
  using Invoke = BasicLaunchBinding::Invoke;
  CooperativeLaunchBinding(const void* kernel, Invoke invoke);
  ~CooperativeLaunchBinding();
  CooperativeLaunchBinding(const CooperativeLaunchBinding&) = delete;
  CooperativeLaunchBinding& operator=(const CooperativeLaunchBinding&) = delete;
  static Invoke find(const void* kernel);

 private:
  const void* kernel_;
  Invoke invoke_;
  CooperativeLaunchBinding* previous_;
  static thread_local CooperativeLaunchBinding* current_;
};

template <class... K>
CooperativeLaunchBinding bind_cooperative_launch(void (*kernel)(K...)) {
  static_assert((std::is_trivially_copyable_v<K> && ...), "kernel parameters must be plain values");
  return {reinterpret_cast<const void*>(kernel),
          [](const void* address, dim3 grid, dim3 block, size_t shared, void** args) {
            return invoke_basic<K...>(address, grid, block, shared, args, std::index_sequence_for<K...>{}, true);
          }};
}

}  // namespace emu

template <class... K>
inline cudaError_t cudaLaunchKernel(void (*kernel)(K...), dim3 grid, dim3 block,
                                   void** args, size_t shared = 0, cudaStream_t stream = nullptr) {
  const auto binding = emu::bind_basic_launch(kernel);
  return ::cudaLaunchKernel(reinterpret_cast<const void*>(kernel), grid, block, args, shared, stream);
}

template <class... K>
inline cudaError_t cudaLaunchCooperativeKernel(void (*kernel)(K...), dim3 grid, dim3 block, void** args, size_t shared = 0,
                                               cudaStream_t stream = nullptr) {
  const auto binding = emu::bind_cooperative_launch(kernel);
  return ::cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(kernel), grid, block, args, shared, stream);
}

template <class... K, class... A>
inline int cudaLaunchKernelEx(const cudaLaunchConfig_t* config, void (*kernel)(K...), A&&... args) {
  static_assert(sizeof...(K) == sizeof...(A), "a launch passes one argument for each parameter");
  static_assert((std::is_trivially_copyable<K>::value && ...), "a kernel's parameters are plain values");
  if (const cudaError_t broken = emu::rt::device_assert_error()) return int(emu::rt::record_error(broken));  // after a failed assert
  [&](K... given) {
    emu::launch_config(config, reinterpret_cast<const void*>(kernel), [&] { kernel(given...); });
  }(std::forward<A>(args)...);
  return 0;
}

template <class T>
inline cudaError_t cudaOccupancyMaxPotentialClusterSize(int* clusterSize, T* func, const cudaLaunchConfig_t* config) {
  return emu::cluster_occupancy(reinterpret_cast<const void*>(func), config, clusterSize, false);
}
template <class T>
inline cudaError_t cudaOccupancyMaxActiveClusters(int* numClusters, T* func, const cudaLaunchConfig_t* config) {
  return emu::cluster_occupancy(reinterpret_cast<const void*>(func), config, numClusters, true);
}

#endif /* CUDA_EMU_LAUNCH_EX_H */
