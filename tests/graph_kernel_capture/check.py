# SPDX-License-Identifier: Apache-2.0
"""Derives the result lines of gb10.txt (GPU gate 3073) from the rules of kernel nodes, independent of the emulator.

usage: check.py gb10.txt

The rules: a kernel node holds copies of the argument values it was given (at capture, cudaGraphKernelNodeSetParams,
cudaGraphExecKernelNodeSetParams); new parameters on the graph do not reach an executable graph made before; an
executable graph outlives its graph; a kernel that joins through events runs after what it waits for; a launch refused
for its configuration, or on the legacy stream while a blocking stream captures, ends that capture. Each wrong rule
below must disagree with the capture somewhere, or the oracle would be too weak to tell."""
import re
import sys

N = 64


def words(f):
    """first, last and sum of (i + 1) * f(i) over the 64 words, as show_words prints them."""
    return f(0), f(N - 1), sum((i + 1) * f(i) for i in range(N))


def expected(rule):
    """The lines the rules give, as {line prefix: rest of the line}."""
    held = {"v": 5, "seven": 7, "nine": 9, "two": 2}
    if rule == "node_keeps_pointers":  # a node reads the caller's variables when it runs
        held = {"v": 100, "seven": 70, "nine": 90, "two": 1000}
    m = 3
    graph_set_reaches_exec = rule == "graph_set_reaches_exec"
    exec_set_ignored = rule == "exec_set_ignored"
    out = {}
    h = list(range(N))
    for k in (1, 2):
        h = [(x + held["v"]) * m for x in h]
        out["replay %d:" % k] = (h[0], h[-1])
    out["kernel node 0:"] = held["v"]
    out["kernel node 1:"] = m
    out["set params:"] = held["seven"]
    after_graph_set = [((i + (held["seven"] if graph_set_reaches_exec else held["v"])) * m) for i in range(N)]
    out["replay after graph set:"] = (after_graph_set[0], after_graph_set[-1])
    exec_value = held["v"] if exec_set_ignored else held["nine"]
    after_exec_set = [(i + exec_value) * m for i in range(N)]
    out["replay after exec set:"] = (after_exec_set[0], after_exec_set[-1])
    out["replay after graph destroy:"] = (after_exec_set[0], after_exec_set[-1])
    out["clone result:"] = words(lambda i: (10 + i + held["two"]) * held["two"])
    out["clone scale node:"] = held["two"]
    if rule == "join_not_ordered":  # the kernel on t runs last
        out["fork join result:"] = words(lambda i: (i + 1 + 1) * 4)
    else:
        out["fork join result:"] = words(lambda i: (i + 1) * 4 + 1)
    out["struct argument result:"] = words(lambda i: i + 3 + 40 + 5)
    out["cooperative result:"] = words(lambda i: i + 1000)
    config_ends = rule != "config_keeps_capture"
    for what in ("block 1025", "block 0", "grid 0", "shared 49153"):
        out[what + ":"] = "begin 0 launch 1 capturing 0 %d end %d graph %d last %d" % (
            (2, 901, 0, 901) if config_ends else (1, 0, 1, 1))
    legacy_ends = rule != "legacy_allowed_relaxed"
    out["relaxed legacy launch ran:"] = words(lambda i: i if legacy_ends else i + 1)
    out["legacy stream:"] = "begin 0 launch 906 capturing 0 2 end 901 graph 0 last 901"
    return out


def agrees(lines, rule):
    want = expected(rule)
    for prefix, value in want.items():
        line = next((l for l in lines if l.startswith(prefix)), None)
        if line is None:
            raise SystemExit("gb10.txt has no line " + prefix)
        rest = line[len(prefix):].strip()
        if isinstance(value, str):
            ok = rest == value
        elif isinstance(value, int):
            ok = re.search(r"\bvalue %d\b" % value, rest) is not None
        elif len(value) == 2:
            ok = rest.endswith("host first %d last %d" % value)
        else:
            ok = rest.endswith("first %d last %d sum %d" % value)
        if not ok:
            return False, prefix
    return True, None


def main():
    lines = open(sys.argv[1]).read().splitlines()
    ok, where = agrees(lines, "gb10")
    if not ok:
        raise SystemExit("the rules disagree with the capture at " + where)
    wrong = ["node_keeps_pointers", "graph_set_reaches_exec", "exec_set_ignored", "join_not_ordered",
             "config_keeps_capture", "legacy_allowed_relaxed"]
    for rule in wrong:
        ok, _ = agrees(lines, rule)
        if ok:
            raise SystemExit("the wrong rule %s agrees with the capture" % rule)
    print("the rules give %d lines of the capture; %d wrong rules disagree" % (len(expected("gb10")), len(wrong)))


if __name__ == "__main__":
    main()
