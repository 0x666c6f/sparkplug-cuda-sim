# Lanes that wait in libcu++

`cuda::atomic::wait`, `cuda::latch`, `cuda::counting_semaphore` and `cuda::barrier` at block scope. All lanes but the last wait for the last one, three rounds each, and the last one waits for their answers.

- **Expected:** a waiter reads what the publisher wrote before it released, `mix(block, round, last thread)`; the publisher reads the sum of the others' words; at the barrier each thread reads the word of the next one. No word depends on the order of the lanes. `check.py` works out all 9,984 words, and [gb10.json](gb10.json) has the digests of a GB10 (CUDA 13.5, `sm_121`), the same in three runs.
- **Orders:** 15 of `CUDA_EMU_WARP_ORDER`, one block at a time and three together, at -O0 and -O3. In ascending order somebody has to wait in each launch, or the check fails.
- **No publisher:** each kernel must stop with "what they wait for never comes", or with the limit of turns when blocks are side by side. Not for a device: it would not end there.
- **Other controls:** waiters that go on at once, the emulator without its header, and that header without the sleep. libcu++ sleeps instead of yielding once a wait has taken some 40 us, so with the yield alone a long wait stands still.
- **A publisher that releases before it writes** goes unseen in a plain run, as a lane runs until it waits. `libcu_wait_races` runs the launches under the race check: the twelve are exact, and with this mistake each stops with a data race.

The work is done by [one header](../../emu/include/cuda/std/__thread/threading_support.h) in front of libcu++. `libcu_wait` needs `CUDA_EMULATOR_LIBCUDACXX`, the `include/cccl` of a toolkit. `libcu_wait_header` tries the header with a stand-in and needs nothing.

`libcu_wait_installed` repeats the replay and its controls with the headers and simulator archive from a relocated package.
