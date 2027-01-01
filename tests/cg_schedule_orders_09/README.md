# Sparse pointer reductions under six scheduling orders

These 13 fixtures call `cooperative_groups::reduce_store_async` through a
pointer. Each runs with four blocks and sparse thread masks. The signed and
unsigned inputs cover sum, min, max and bitwise AND, OR and XOR. Each result
must match the retained GB10 capture in both the root build and a consumer
built with `find_package` against a relocated installation.

The block/warp order pairs are:

- default/default
- ascending/ascending
- descending/descending
- seeded:5/seeded:7
- seeded:11/interleaved:3
- descending/interleaved:1

Each fixture also runs its existing fault mode under every order and compares
it against its own `gb10-control.bin`. The faults change the destination, the lane rank or the reduction operator,
depending on the fixture.
The installed check also compares one fixture's output with a different
fixture's capture and requires a byte mismatch.

The ticket kernel assigns each tile a ticket from a single counter. The
ascending and descending runs must produce different ticket lists, so using
one order's result for the other is detected. In GB10 job 2858, the same
source gave 13 different lists over 20 runs (see `gb10-tickets-2858.txt`).
CUDA does not specify a particular ticket order.
