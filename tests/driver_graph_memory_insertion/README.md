Driver allocation/free node insertion preserves caller context and
rejected output sentinels. Failed free insertion leaves the graph
eligible for subsequent valid insertion. Reserved addresses are checked
for identity and are never accessed; the graph is not launched.
