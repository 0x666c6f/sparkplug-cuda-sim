The Driver node type and clone lookup APIs preserve the caller's current
context, including an empty current-context stack. A live but unmapped
node or valid graph with no mapping returns INVALID_VALUE and clears the
clone output. A null node or graph fails before writing the output.
The type query preserves its sentinel on a null node.

The fixture uses only live handles, verifies clone membership and tests
a foreign current context. It replays the CUDA 13.5 GB10 capture from a
relocated emulator installation.
