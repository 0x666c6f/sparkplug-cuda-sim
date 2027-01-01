# A failed assert in a CCCL kernel, against a GB10

`probe/cassert_false.cu` is the GB10 reproducer of Emu Device Library & Templates (GPU gates 2403 and 2409). It is `tests/libcudacxx_cassert/cassert.cu` with one assert that does not hold, in thread 232 of block 3 under `-DFAULT_FALSE`, launched by `cuda::launch` on a `cuda::stream`. `gb10.stderr` is what that GB10 wrote:
- the message `probe/cassert_false.cu:26: void Kernel::operator()(const unsigned long *, unsigned long *) const: block: [3,0,0], thread: [232,0,0] Assertion `r != 1000` failed.`;
- then `the kernel: cudaErrorAssert`, from `cudaStreamSynchronize`, after which the program ends with 2, with empty stdout and an empty output file.

`device_assert_error_cccl` builds it with `-DFAULT_FALSE` as `tests/libcudacxx_cassert` builds its source, runs it on the same input, and compares all of that with the GB10. The check is byte for byte except for one span: the function, which the compiler of the host code writes. nvcc's front end spells `const unsigned long *`, and GCC keeps the typedef, `const uint64_t*`. That span must still be `void Kernel::operator()(...) const`.
The checker first rejects a run that keeps the host's abort, as the emulator did before.
