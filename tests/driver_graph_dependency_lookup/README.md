# Versioned graph dependency lookup

GB10 gate 3289 compiled the unchanged consumer with CUDA 13.5 for sm_121a
and obtained two byte-identical captures. It calls both SDK-checked
signatures for graph edges, dependencies, dependents, addition and
removal. It exercises default and programmatic edges, count-only and
zero-capacity calls, and partially written outputs on a lossy query.

The legacy and current reads return CUDA_ERROR_LOSSY_QUERY when edge
metadata would be omitted. The count stays at the caller's capacity in
that case. Legacy removal can still remove a programmatic edge.

The baseline returned one address for each pair of signatures. The
consumer checks that condition before making an incompatible call.
The installed replay rejects a collapsed route and a mutation that
reports success for a lossy query.

The SHA-256 of `gb10.txt` is `2ef96932a0f099c83557c526728e8be57b9a7d055cb5fa163e57e1206e438b3f`.

Gate 3291 used the Runtime queries for the reads that omit edge metadata.
It produced the same 39 rows twice. The fixture also runs that variant to
check the shared Runtime query paths.
