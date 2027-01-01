# Virtual memory in the host

Spark A GB10 gate 1884 captured two identical 10,148-byte traces under CUDA 13.5.79. Allocations are 2 and 4 MiB. Bytes move only with calls
of the API, inside mappings that the device and the CPU may both write.

- `cuMemCreate` makes memory for HOST, with any id and no handle type, and for HOST_NUMA with node 0. Both come back as HOST_NUMA 0.
- Such a mapping has two accesses: one for the device, one for the CPU. HOST and HOST_NUMA entries of `cuMemSetAccess` both set the second.
  Each mapping of a range gets the whole list before the next one. Device memory in the range has no access for the CPU and ends the call
  with 801.
- `cuMemGetAccess` tells a NUMA node the access of the CPU. HOST is told the one that changed last, or the other one if that is none.
- Pointer queries say host memory. The host pointer is there when the CPU has access.

The emulator uses one address for both, so its pages allow what either of the two may do.

Not here: on a GB10 `cuMemsetD8` faults when the device may write and the CPU may only read. `cuMemGetAddressRange` gives a base that
is not the address of the mapping. The emulator gives the mapping.

Rechecked on main 01a03b07 (31 Dec), after #1128 merged in #1256: merged there together with #1254, #1289, #1300, #1313 and #1324, driver_vmm_host_memory_installed and all 86 driver_, runtime_ and cu_ tests passed in Release. This head reruns both hosted checks on that main.
