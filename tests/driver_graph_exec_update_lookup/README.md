# Driver executable graph update lookup

CUDA 13.5's `cudaTypedefs.h` defines a four-argument
`cuGraphExecUpdate` function pointer for version 10020 and a three-argument
one starting at 12000. The fourth argument in the old ABI is a result-code
output; its third argument is an optional error-node output. The new ABI
uses a single result-info structure. The literal `cuGraphExecUpdate_v2` is
a linked symbol, but GB10 does not resolve that spelling in the tested
entry-point query.

Gate 3312 ran the unchanged probe twice on GB10. The SHA-256 of the 22
matching rows is
`93a100ea2b54d3e0c0dbef8a516d1c1f04df7277059ccfd38f69616c8e93da00`.
The probe observes updated host-node data on replay and verifies that a
rejected update leaves the executable usable. It checks optional legacy
outputs, null graph and executable inputs, and differences between the
two diagnostic formats for node count and a single removed dependency.

The safe baseline stops before calling the collapsed pointer. The
relocated test deliberately reintroduces that routing defect and the
incorrect modern result code for a legacy node-count change. More
complex topology diagnostics are outside these parity rows.
