# DSMEM exchange in portable z-only 1x1x4 clusters, from a relocated install

`check.cpp` is the unchanged source of GB10 gpuq job 4851 (its header still calls it a probe), built by the
emulator's installed package. Clusters are 1x1x4, so a block's rank is its z position, on 2 grids: 3x1x8
(6 clusters) and 2x2x8 (8 clusters), 56 blocks in all.

Every block fills its 64 shared words with guards and 8 source words. Through `__cluster_map_shared_rank` it then
stores 8 words tagged with its block number into rank (r + 2) % 4, the block two z-planes away, and loads the 8
source words of rank (r + 1) % 4. Its 88-word record holds:
- its rank, coordinates and size;
- what `__cluster_query_shared_rank`, `__isClusterShared`, `__isCtaShared` and the map-back say of both peer
  addresses;
- `__clusterIdx`, the loaded words and its own 64 words afterwards, with the 48 guards.

The wrong-peer control uses rank (r + 3) % 4 for both the store and the load. 1,120 of the 4,928 words change, 20
in every block, and the program exits 1.

`gb10.txt` holds repetition 0 of both modes from job 4851; repetition 1 was identical. `installed.py` checks it
first: the 2 grids, 88 words per record, the same 20 changed words in every right/wrong pair, and all guards at
their fills. Then it builds `check.cpp` from a relocated install and requires both outputs byte for byte under 6
block and warp orders. One changed guard word and one changed payload word must be refused, and `gb10.txt` and
`check.cpp` keep their pinned SHA-256.

The placement of 1x1x4 clusters (no payload) is held separately by `tests/cluster/gb10.json` "place 3x1x8 by
1x1x4", in `cluster_peer_mapping` and `cluster_schedule_orders_09`. This folder adds the payload exchange.

Test: `cluster_dsmem_1x1x4_zroute_installed`.
