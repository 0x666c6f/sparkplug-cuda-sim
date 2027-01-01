# Driver graph instantiation lookup

This installed-package fixture checks the five-argument `cuGraphInstantiate`
lookup ABI and the separate three-argument `cuGraphInstantiateWithFlags`
lookup and linked entry point. The CUDA 13.5 SDK describes both old function
pointer types in `cudaTypedefs.h`. On GB10, versions 10000 and 11000 return
distinct pointers. A 13000 lookup still returns the 11000 form. The flags
name has a minimum version of 11040, and querying the literal legacy
`cuGraphInstantiate_v2` spelling returns symbol not found.

With a valid output and an empty graph, both legacy forms instantiate
successfully and the resulting executable can launch, synchronize and be
destroyed. A null graph or null executable output returns invalid value.
In each of these cases a supplied error-node slot is cleared and a
nonempty supplied log is terminated in its first byte. The next byte and
zero-sized logs retain their sentinel. Null diagnostic outputs are optional.
The flags route rejects an unknown high bit.

`gb10.txt` comes from GB10 gate 3302. The CUDA 13.5 nvcc build
(`-arch=sm_121a -std=c++17`) ran the unchanged test source twice with
identical output. Its SHA-256 is
`63eb67619342c345b09f9a74435d33686b85edc518b1d8232f00957658fa615c`.
There are no calls with multiple state-changing API arguments. The baseline
produces three mismatches in the ten safely comparable rows and refuses to
call the ambiguous pointers. The relocated fixture rejects live mutations
that collapse the legacy version boundary, substitute the flags ABI, or
preserve the first log byte.

These rows cover basic calls and diagnostic output boundaries. They do
not establish detailed diagnostic strings or per-node diagnostics for
graphs that cannot be instantiated.
