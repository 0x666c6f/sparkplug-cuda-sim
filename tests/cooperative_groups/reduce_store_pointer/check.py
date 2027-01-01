# SPDX-License-Identifier: Apache-2.0
"""GB10 replay and independent oracle for CUDA 13.5's reduce_store_async(group, T* dst, value, op).

Each lane passes a pointer to its own word, so only the word of the thread of rank 0 of each group changes. The oracle
follows CUDA's reduce order: tiles and a full coalesced group combine by an xor butterfly, op(own, partner); a partial
coalesced group takes the inclusive scan of its last rank, op(own, earlier). Floats round to nearest even in binary32.

Usage: check.py EXECUTABLE GB10.bin
       check.py --installed GB10.bin CMAKE BUILD_DIR CXX CONFIG
The second form installs the package to a relocated prefix, builds this folder against it with find_package, replays it,
and then makes the relocated header store from rank 1 instead of rank 0, which the replay must refuse.
"""
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ORDERS = ("ascending", "descending", "seeded:17")
BLOCKS, THREADS, CASES = 12, 64, 15
WORDS = CASES * 32
MASKS = (0xFFFFFFFF, 0x81040102, 0x40000820, 0x00020000, 0xAAAAAAAA, 0x7FFFFFFE)
M = 0xFFFFFFFF
SIZE = BLOCKS * 2 * WORDS * 4


def mix(block, test, lane):
    h = (lane * 0x9E3779B1 + test * 0x85EBCA77 + block * 0xC2B2AE3D + 0x27D4EB2F) & M
    h ^= h >> 15
    h = h * 0x2C1B3C6D & M
    h ^= h >> 12
    h = h * 0x297A2D39 & M
    h ^= h >> 15
    return h


def sentinel(block, space, slot):
    return 0xA5000000 | block << 16 | space << 15 | slot


def word(block, test, lane):
    h = mix(block, test, lane)
    if test % 6 == 3 and test < 12:
        return (h | h << 1 | h >> 3 | 0x10000001) & M
    if test < 12:
        return h
    if h % 17 == 0:
        return h & 0x80000000
    return (h & 0x80000000) | (112 + (h >> 1) % 32) << 23 | (h >> 9 & 0x7FFFFF)


def signed(w):
    return w - (1 << 32) if w & 0x80000000 else w


def f32(w):
    return struct.unpack("<f", struct.pack("<I", w))[0]


def f32_word(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def pick(key, smaller):
    def op(a, b):
        if smaller:
            return b if key(b) < key(a) else a  # cg::less: (arg2 < arg1) ? arg2 : arg1
        return b if key(a) < key(b) else a  # cg::greater: (arg1 < arg2) ? arg2 : arg1
    return op


def operator(test):
    kind = test % 6 if test < 12 else test - 12
    if test >= 12:
        return (lambda a, b: f32_word(f32(a) + f32(b)), pick(f32, True), pick(f32, False))[kind]
    key = signed if test < 6 else (lambda w: w)
    return (lambda a, b: (a + b) & M, pick(key, True), pick(key, False),
            lambda a, b: a & b, lambda a, b: a | b, lambda a, b: a ^ b)[kind]


def butterfly(values, op):
    out = list(values)
    d = len(out) // 2
    while d:
        out = [op(out[r], out[r ^ d]) for r in range(len(out))]
        d //= 2
    return out[0]


def last_prefix(values, op):
    out = list(values)
    i = 1
    while i < len(out):
        out = [op(out[r], out[r - i]) if r >= i else out[r] for r in range(len(out))]
        i <<= 1
    return out[-1]


def groups(block):
    if block < 6:
        n = 1 << block
        return [list(range(k, k + n)) for k in range(0, 32, n)]
    return [[lane for lane in range(32) if MASKS[block - 6] >> lane & 1]]


def expected(early=False, rank=0):
    """The words of every block. rank != 0 models a wrong implementation whose thread of that rank stores."""
    out = []
    for block in range(BLOCKS):
        spaces = [[sentinel(block, 0, slot) for slot in range(WORDS)],
                  [sentinel(block, 1, slot) for slot in range(WORDS)]]
        for test in range(CASES):
            op = operator(test)
            for members in groups(block):
                values = [word(block, test, lane) for lane in members]
                full = block < 6 or len(members) == 32
                result = butterfly(values, op) if full else last_prefix(values, op)
                if rank < len(members):
                    for space in range(2):
                        if space == 0 or not early:
                            spaces[space][test * 32 + members[rank]] = result
        out += spaces[0] + spaces[1]
    return struct.pack(f"<{len(out)}I", *out)


def first_difference(raw, want):
    if len(raw) != len(want):
        return f"{len(raw)} bytes, expected {len(want)}"
    for i in range(0, len(raw), 4):
        if raw[i:i + 4] != want[i:i + 4]:
            slot = i // 4
            block, rest = divmod(slot, 2 * WORDS)
            space, rest = divmod(rest, WORDS)
            return (f"block {block} {'shared' if space else 'global'} case {rest // 32} lane {rest % 32}: "
                    f"{int.from_bytes(raw[i:i + 4], 'little'):#010x} != {int.from_bytes(want[i:i + 4], 'little'):#010x}")
    return None


def refuse(name, raw, want):
    if first_difference(raw, want) is None:
        raise SystemExit(f"{name}: the control was not detected")


def injected(normal):
    """Errors the comparison must find: a wrong bit in a stored word, a store from rank 1 and a store into a sentinel."""
    flipped = bytearray(normal)
    flipped[(5 * 2 * WORDS + 12 * 32) * 4] ^= 1  # tile 32, global, float plus, rank 0
    spilled = bytearray(normal)
    spilled[(8 * 2 * WORDS + WORDS + 3 * 32 + 3) * 4] ^= 0x40  # mask 0x00020000, shared, a lane outside the group
    return {"flipped bit": bytes(flipped), "extra store": bytes(spilled), "rank 1 stores": expected(rank=1)}


def replay(executable, hardware):
    want = expected()
    problem = first_difference(hardware, want)
    if problem:
        raise SystemExit(f"GB10 capture differs from the oracle: {problem}")
    early_want = expected(early=True)
    refuse("early read in the oracle", early_want, want)
    for name, raw in injected(want).items():
        refuse(name, raw, want)
    for order in ORDERS:
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
        normal = subprocess.run([executable], env=env, capture_output=True, timeout=60, check=True).stdout
        if normal != hardware:
            raise SystemExit(f"{order}: {first_difference(normal, hardware)}")
        early = subprocess.run([executable, "early"], env=env, capture_output=True, timeout=60, check=True).stdout
        if early != early_want:
            raise SystemExit(f"{order}: early read {first_difference(early, early_want)}")
        refuse(f"{order}: early read", early, hardware)
        print(f"{order}: {len(normal)} bytes equal GB10; the early read keeps every __shared__ sentinel")
    print(f"GB10 capture equals the oracle; {len(injected(want))} injected errors and the early read were refused")


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, **kw)
    if r.returncode:
        raise SystemExit(f"{cmd[0]} failed ({r.returncode}):\n{r.stdout.decode(errors='replace')[-2000:]}"
                         f"{r.stderr.decode(errors='replace')[-2000:]}")
    return r.stdout


def installed(hardware, cmake, build, cxx, config):
    env = dict(os.environ, LC_ALL="C")
    for key in ("CPATH", "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH"):
        env.pop(key, None)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        run([cmake, "--install", build, "--prefix", "/package"] + (["--config", config] if config else []),
            env=dict(env, DESTDIR=str(td / "stage")))
        prefix = td / "relocated"
        shutil.move(str(td / "stage" / "package"), str(prefix))
        source = td / "source"
        shutil.copytree(HERE, source, ignore=shutil.ignore_patterns("__pycache__"))
        exe = None

        def build_and_replay(tag):
            out = td / f"build-{tag}"
            run([cmake, "-S", str(source), "-B", str(out), f"-DCMAKE_CXX_COMPILER={cxx}",
                 f"-DCMAKE_PREFIX_PATH={prefix}", f"-DCMAKE_BUILD_TYPE={config or 'Release'}"], env=env)
            run([cmake, "--build", str(out), "--parallel", "--target", "cg_reduce_store_pointer"], env=env)
            return out / "cg_reduce_store_pointer"

        exe = build_and_replay("normal")
        replay(str(exe), hardware)

        headers = [p for p in prefix.rglob("reduce.h") if p.parent.name == "cooperative_groups"]
        if len(headers) != 1:
            raise SystemExit(f"expected one installed cooperative_groups/reduce.h, found {len(headers)}")
        text = headers[0].read_text()
        store = "if (group.thread_rank() == 0) *dst = result;"
        if text.count(store) != 1:
            raise SystemExit("the installed header has no single rank-0 store of reduce_store_async(T*)")
        headers[0].write_text(text.replace(store, "if (group.thread_rank() == 1) *dst = result;"))
        wrong = build_and_replay("rank1")
        for order in ORDERS:
            env_order = dict(env, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
            raw = run([str(wrong)], env=env_order, timeout=60)
            if raw != expected(rank=1):
                raise SystemExit(f"{order}: the rank-1 header did not store from rank 1")
            refuse(f"{order}: store from rank 1", raw, hardware)
        print("relocated install: replay passed; a header storing from rank 1 was refused in all three orders")


def main(argv):
    if argv[:1] == ["--installed"]:
        _, capture, cmake, build, cxx, config = argv
        installed(Path(capture).read_bytes(), cmake, build, cxx, config)
    else:
        executable, capture = argv
        replay(executable, Path(capture).read_bytes())


if __name__ == "__main__":
    main(sys.argv[1:])
