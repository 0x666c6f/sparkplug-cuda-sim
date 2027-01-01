# `cp.async` beside other data

- **[main.cu](main.cu):** 64 lanes copy 16, 8 or 4 bytes, some filled with zeros, each into its own row between two guards. One copy fills the last 8 bytes of a launch that ends in the middle of a `uint4`. Once in the memory of the launch, and once in a `__shared__` array with a size of its own. All 1,064 bytes are looked at.
- **[check.py](check.py)** works them out. A GB10 gave them in both memories (CUDA 13.5, `sm_121`), the same in two runs. The emulator does from an installed and moved package, in four orders of the lanes, with and without the race check.
- **Wrong ones stop, with the whole message:** a copy one row too far, into a guard that another lane reads, and copies of two lanes into one row. No device ran these.
- **Over the end:** 16 bytes where 8 are left, by `cp.async`, `ldmatrix` and `stmatrix`. All stop, and the last 8 bytes are as before. For an array the message has its name, its size and the place. Without that the copy went over what is behind the array, which could be the emulator's own memory.
- **Where the end comes from:** the symbol table of the program or shared library, also with `-no-pie`. In a stripped one such an instruction stops, and says so. The memory of the launch needs no table.
- **Five faults** must be noticed.
