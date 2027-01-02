Driver graph user-object retain and release preserve caller context.
A rejected count above INT_MAX leaves the graph-owned reference intact;
a subsequent valid final release invokes the destructor exactly once.
The probe waits for completion and does not compare timing or reuse an
object after its final release.
