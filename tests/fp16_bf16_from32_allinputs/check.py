# SPDX-License-Identifier: Apache-2.0
"""The conversions of every 32-bit FP32 and integer word to __half and __nv_bfloat16, against GB10. README.md says what is held.

    python3 -IB tests/fp16_bf16_from32_allinputs/check.py ctest CXX                 CTest: about 110 rows per type, and the four controls
    python3 -IB tests/fp16_bf16_from32_allinputs/check.py installed CXX BUILD CONFIG the control rows and the four controls, with the headers of
                                                                                   the package of BUILD, installed and then moved
    python3 -IB tests/fp16_bf16_from32_allinputs/check.py subset CXX                opt-in: every row whose FP32 exponent field is all zeros or all ones
    python3 -IB tests/fp16_bf16_from32_allinputs/check.py full CXX                  opt-in: all 4,294,967,296 words of all 38 results

allpairs.cu is unchanged CUDA source, built here as C++ with the emulator's headers. A row is the high 16 bits a of the source word; for one
type and each of its 19 results it writes the SHA-256 of the 65,536 result words for the low 16 bits b. Results: __float2half, _rn, _rz, _ru,
_rd; both lanes of __float2half2_rn, __floats2half2_rn and __float22half2_rn (second operand an odd affine permutation of the word);
__int2half_rn, _rz, _ru, _rd; __uint2half_rn, _rz, _ru, _rd; the same names of __nv_bfloat16. gb10.txt holds, for each result, the SHA-256 of
the row digests of each row set (GB10 through gb10-probe, two gpuq gate jobs per type with the same bytes). Controls, each refused by exactly
the results it changes, on the control rows: one bit changed in every result (FAULT_FLIP), __float2half_rn rounded toward zero (FAULT_RZ), ru
and rd exchanged from float and from the integers (FAULT_DIRECTION), and the lanes of the x2 forms exchanged (FAULT_LANES)."""
import hashlib, pathlib, random, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
TYPES = ("half", "bf16")
RESULTS = ("f2h", "f2h_rn", "f2h_rz", "f2h_ru", "f2h_rd", "f2h2_rn_lo", "f2h2_rn_hi", "fs2h2_rn_lo", "fs2h2_rn_hi", "f22h2_rn_lo", "f22h2_rn_hi",
           "i2h_rn", "i2h_rz", "i2h_ru", "i2h_rd", "u2h_rn", "u2h_rz", "u2h_ru", "u2h_rd")  # the order of allpairs.cu
CONTROL_ROWS = {"half": (0x0000, 0x8000, 0x3C00, 0x7FC0, 0xC8FF), "bf16": (0x0000, 0x8000, 0x3C00, 0x7FC0, 0xC8FF)}
CONTROLS = (("FAULT_FLIP", RESULTS), ("FAULT_RZ", ("f2h_rn",)), ("FAULT_DIRECTION", ("f2h_ru", "f2h_rd", "i2h_ru", "i2h_rd", "u2h_ru", "u2h_rd")),
            ("FAULT_LANES", ("fs2h2_rn_lo", "fs2h2_rn_hi", "f22h2_rn_lo", "f22h2_rn_hi")))
GOLDEN = {}
for line in (HERE / "gb10.txt").read_text().splitlines():
    if line and line[0] != "#":
        kind, name, digest = line.split()
        GOLDEN[kind, name] = digest


def subset(kind):
    """Every a whose FP32 exponent field is all zeros or all ones (zeros, subnormals, infinities, NaN), 0x3C00, and 256 seeded rows."""
    special = [a for a in range(65536) if (a >> 7) & 255 in (0, 255)]
    rng = random.Random(f"from32-allinputs-{kind}")
    return sorted(set(special) | {0x3C00} | set(rng.sample(range(65536), 256)))


def ctest_rows(kind):
    """±0, ±infinity, NaN payloads, the smallest and largest FP32 subnormal rows and 32 between, the rows at the type's overflow, subnormal and
    normal edges, at 2^23 and 2^31 (the integers' own edges are 0x7FFF, 0x8000 and 0xFFFF), 0x3C00, and 64 seeded rows."""
    subnormal = [1 + 126 * i // 33 for i in range(34)]
    edges = (0x477F, 0x4780, 0x3380, 0x3300, 0x387F, 0x3880) if kind == "half" else (0x7F7F, 0x0080, 0x007F, 0x3F80)
    rng = random.Random(f"from32-allinputs-ctest-{kind}")
    rows = [0, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0xFFC0, 0x7F81, 0xFF81, *subnormal, *edges, 0x4B00, 0x4F00, 0xCF00, 0x7FFF, 0xFFFF, 0x3C00,
            *rng.sample(range(65536), 64)]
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
    with tempfile.TemporaryDirectory(prefix="from32-allinputs-") as work:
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
