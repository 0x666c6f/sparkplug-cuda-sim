The CUDA 13.5 Driver accepts executable flag queries after the source graph
is destroyed, with a different context current, and with no current context.
The query and executable destruction preserve the caller's current context.
Null arguments return INVALID_VALUE. A failed query with an output pointer
leaves its sentinel intact.

The same probe runs against CUDA and a relocated emulator install. It
compares flag values, status codes and context identity without printing
opaque handles. It does not use destroyed handles.
