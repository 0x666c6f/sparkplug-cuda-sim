# SPDX-License-Identifier: Apache-2.0
"""The comparisons of __half and __nv_bfloat16 over all ordered pairs, against GB10. README.md says what is held.

    python3 -IB tests/fp16_bf16_compare_allpairs/check.py ctest CXX                 CTest: about 110 rows per type, and the four controls
    python3 -IB tests/fp16_bf16_compare_allpairs/check.py installed CXX BUILD CONFIG the control rows and the four controls, with the headers of
                                                                                 the package of BUILD, installed and then moved
    python3 -IB tests/fp16_bf16_compare_allpairs/check.py subset CXX                opt-in: 4,342 rows of __half and 765 of __nv_bfloat16
    python3 -IB tests/fp16_bf16_compare_allpairs/check.py full CXX                  opt-in: every row of all 144 results (about two hours)

allpairs.cu is unchanged CUDA source, built here as C++ with the emulator's headers; for one type, each listed first word a and each of its 72
results it writes the SHA-256 of the 65,536 result words for b = 0 .. 65535, so NaN and signed-zero pairs count exactly. Results: the 12 scalar
comparisons (__heq .. __hge, __hequ .. __hgeu), both lanes of the 12 x2 comparisons (__heq2 .. __hgeu2), the 12 bool x2 comparisons
(__hbeq2 .. __hbgeu2), and both 16-bit lanes of the 12 masks (__heq2_mask .. __hgeu2_mask). gb10.txt holds, for each result, the SHA-256 of the
row digests of each row set (GB10, gpuq gate jobs through gb10-probe, two per type with the same bytes). Row sets of a type: ctest (±0,
±infinity, the smallest and largest subnormal and 32 between, 4 NaN payloads: quiet and signalling of both signs, 0x3C00, the largest finite,
64 seeded rows); subset (every a whose exponent field is all zeros or all ones, 0x3C00, 256 seeded rows); control; all. Controls, each refused by
exactly the results it changes, on the control rows: one bit changed in every result (FAULT_FLIP), the unordered comparisons with the ordered
rule (FAULT_ORDERED), __heq as equality of the words, so -0 and +0 differ (FAULT_SIGNEDZERO), and mask lanes of 1 instead of 0xFFFF (FAULT_MASK)."""
import hashlib, pathlib, random, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
TYPES = ("half", "bf16")
OPS = ("eq", "ne", "lt", "le", "gt", "ge", "equ", "neu", "ltu", "leu", "gtu", "geu")
RESULTS = (tuple(f"h{o}" for o in OPS) + tuple(f"h{o}2_{lane}" for o in OPS for lane in ("lo", "hi")) + tuple(f"hb{o}2" for o in OPS)
           + tuple(f"h{o}2_mask_{lane}" for o in OPS for lane in ("lo", "hi")))  # the order of allpairs.cu
CONTROL_ROWS = {"half": (0x0000, 0x8000, 0x0001, 0x3C00, 0x7C00, 0x7E00, 0xFE00), "bf16": (0x0000, 0x8000, 0x0001, 0x3C00, 0x7F80, 0x7FC0, 0xFFC0)}
UNORDERED = tuple(r for r in RESULTS if any(r.startswith(f"{p}{o}") for p in ("h", "hb") for o in ("equ", "ltu", "leu", "gtu", "geu")))
CONTROLS = (("FAULT_FLIP", RESULTS), ("FAULT_ORDERED", UNORDERED), ("FAULT_SIGNEDZERO", ("heq",)), ("FAULT_MASK", tuple(r for r in RESULTS if "_mask_" in r)))
GOLDEN = {}
for line in (HERE / "gb10.txt").read_text().splitlines():
    if line and line[0] != "#":
        kind, name, digest = line.split()
        GOLDEN[kind, name] = digest


def subset(kind):
    exponent = (lambda a: (a >> 10) & 31, 31) if kind == "half" else (lambda a: (a >> 7) & 255, 255)
    special = [a for a in range(65536) if exponent[0](a) in (0, exponent[1])]
    rng = random.Random(f"compare-allpairs-{kind}")
    return sorted(set(special) | {0x3C00} | set(rng.sample(range(65536), 256)))


def ctest_rows(kind):
    top, inf, qnan, snan, largest = (0x3FF, 0x7C00, 0x7E00, 0x7C01, 0x7BFF) if kind == "half" else (0x7F, 0x7F80, 0x7FC0, 0x7F81, 0x7F7F)
    subnormal = [1 + (top - 1) * i // 33 for i in range(34)]  # the smallest, the largest and 32 between
    rng = random.Random(f"compare-allpairs-ctest-{kind}")
    rows = [0, 0x8000, inf, inf | 0x8000, *subnormal, qnan, snan, qnan | 0x8000, snan | 0x8000, 0x3C00, largest, *rng.sample(range(65536), 64)]
    return list(dict.fromkeys(rows))


ROWS = {"ctest": ctest_rows, "subset": subset, "control": lambda kind: CONTROL_ROWS[kind], "all": lambda kind: range(65536)}


def build(cxx, emu, work, name, *defines):
    exe = pathlib.Path(work, name)
    subprocess.run([cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", *defines, f"-I{emu}", f"-I{emu / 'include'}", "-x", "c++",
                    HERE / "allpairs.cu", "-x", "none", "-pthread", "-o", exe], check=True, timeout=600)
    return exe


def digests(exe, kind, rows, work):
    """For each result of `kind`, the SHA-256 of the row digests of `rows`, in that order."""
    listing, out = pathlib.Path(work, f"{exe.name}.{kind}.rows"), pathlib.Path(work, f"{exe.name}.{kind}.out")
    listing.write_text("".join(f"{a}\n" for a in rows))
    subprocess.run([exe, kind, listing, out], check=True, timeout=7200)
    data, step = out.read_bytes(), 32 * len(rows)
    assert len(data) == step * len(RESULTS), len(data)
    return {name: hashlib.sha256(data[i * step:(i + 1) * step]).hexdigest() for i, name in enumerate(RESULTS)}


def wrong(got, kind, rows):
    return [name for name in RESULTS if got[name] != GOLDEN[rows, f"{kind}_{name}"]]


def main():
    mode, cxx = sys.argv[1], sys.argv[2]
    if (mode, len(sys.argv)) not in (("ctest", 3), ("installed", 5), ("subset", 3), ("full", 3)):
        raise SystemExit(__doc__)
    with tempfile.TemporaryDirectory(prefix="compare-allpairs-") as work:
        emu = HERE.parents[1] / "emu"
        if mode == "installed":
            first, moved = pathlib.Path(work, "first"), pathlib.Path(work, "moved package")
            subprocess.run(["cmake", "--install", sys.argv[3], "--config", sys.argv[4], "--prefix", first], check=True, stdout=subprocess.DEVNULL)
            first.rename(moved)
            [header] = [h for h in moved.rglob("fp16_family.h")]
            emu = header.parent
            if moved.resolve() not in emu.resolve().parents:
                raise SystemExit("fp16_family.h resolved outside the moved package")
        controls = CONTROLS if mode in ("ctest", "installed") else ()
        with ThreadPoolExecutor(4) as pool:  # the five programs build at the same time
            built = dict(zip(["allpairs", *(d for d, _ in controls)],
                             pool.map(lambda d: build(cxx, emu, work, d, *([f"-D{d}"] if d != "allpairs" else [])), ["allpairs", *(d for d, _ in controls)])))
        exe = built["allpairs"]
        bad = False
        for kind in TYPES:
            name = {"installed": "control", "full": "all"}.get(mode, mode)
            rows = ROWS[name](kind)
            miss = wrong(digests(exe, kind, rows, work), kind, name)
            bad |= bool(miss)
            print(f"{kind}: {len(rows)} rows of 65,536 pairs: {len(RESULTS) - len(miss)} of {len(RESULTS)} results equal GB10" + (f", NOT {miss}" if miss else ""))
        if mode in ("ctest", "installed"):
            for define, due in CONTROLS:
                control = built[define]
                for kind in TYPES:
                    got = wrong(digests(control, kind, CONTROL_ROWS[kind], work), kind, "control")
                    ok = got == list(due)
                    bad |= not ok
                    print(f"{define} {kind}: " + (f"refused in the {len(got)} results it changes" if ok else f"NOT as due: {got}"))
        return bad


if __name__ == "__main__":
    sys.exit(main())
