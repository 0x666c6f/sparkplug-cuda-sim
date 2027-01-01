# SPDX-License-Identifier: Apache-2.0
"""The conversions of every 32-bit FP32 word to CUDA's FP8, FP6, FP4, E8M0 and UE5M3, against GB10. README.md says what is held.

    python3 -IB tests/small_float_from32_allinputs/check.py ctest CXX                  CTest: about 110 rows, and the four controls
    python3 -IB tests/small_float_from32_allinputs/check.py installed CXX BUILD CONFIG the control rows and the four controls, with the headers
                                                                                     of the package of BUILD, installed and then moved
    python3 -IB tests/small_float_from32_allinputs/check.py subset CXX                 opt-in: every row whose FP32 exponent field is all zeros or
                                                                                     all ones, 0x3F80 and 256 seeded rows
    python3 -IB tests/small_float_from32_allinputs/check.py full CXX                   opt-in: all 4,294,967,296 words of all 64 results

allinputs.cu is unchanged CUDA source, built here as C++ with the emulator's headers. A row is the high 16 bits a of the source word; for each of
its 64 results it writes the SHA-256 of the 65,536 result words for the low 16 bits b. gb10.txt holds, for each result, the SHA-256 of the row
digests of each row set (GB10 through gb10-probe, two gpuq gate jobs with the same bytes). Controls, each refused by exactly the results it
changes, on the control rows: one bit changed in every result (FAULT_FLIP), SATFINITE asked as NOSAT (FAULT_SAT), toward zero and toward
+infinity exchanged (FAULT_ROUND), and the lanes of the float2 forms exchanged (FAULT_LANES)."""
import hashlib, pathlib, random, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
MODES = ("rn", "rz", "ru", "rd")
SCALAR = ("e4m3", "e4m3_sat", "e5m2", "e5m2_sat", *(f"e2m3_{m}" for m in MODES), *(f"e3m2_{m}" for m in MODES), *(f"e2m1_{m}" for m in MODES),
          *(f"e8m0_{m}" for m in MODES), *(f"e8m0_sat_{m}" for m in MODES), *(f"ue5m3_{m}" for m in MODES), *(f"ue5m3_sat_{m}" for m in MODES))
RESULTS = (*SCALAR, *(f"x2_{n}" for n in SCALAR))  # the order of allinputs.cu
SAT = tuple(n for n in RESULTS if "_sat" in n)
ROUND = tuple(n for n in RESULTS if n.endswith(("_rz", "_ru")))
LANES = tuple(n for n in RESULTS if n.startswith("x2_"))
# ±0, 1.0 (the FLIP word 0x3F804000), the fp8 and fp6/fp4 overflow and saturation edges, E8M0's top, ±infinity and NaN.
CONTROL_ROWS = (0x0000, 0x8000, 0x3F80, 0x43E0, 0xC3F0, 0x4760, 0x40E0, 0x7F00, 0x7F80, 0x7FC0)
CONTROLS = (("FAULT_FLIP", RESULTS), ("FAULT_SAT", SAT), ("FAULT_ROUND", ROUND), ("FAULT_LANES", LANES))
GOLDEN = {}
for line in (HERE / "gb10.txt").read_text().splitlines():
    if line and line[0] != "#":
        kind, name, digest = line.split()
        GOLDEN[kind, name] = digest


def subset():
    """Every a whose FP32 exponent field is all zeros or all ones (zeros, subnormals, infinities, NaN), 0x3F80, and 256 seeded rows."""
    special = [a for a in range(65536) if (a >> 7) & 255 in (0, 255)]
    rng = random.Random("small-from32-allinputs")
    return sorted(set(special) | {0x3F80} | set(rng.sample(range(65536), 256)))


def ctest_rows():
    """±0, ±infinity, NaN payloads, the smallest and largest FP32 subnormal rows and 16 between, the rows at each format's largest finite value,
    its overflow and its smallest subnormal, both signs of the fp8 edges, E8M0's lowest and highest scales, and 44 seeded rows."""
    subnormal = [1 + 126 * i // 17 for i in range(18)]
    edges = (0x43E0, 0x43E8, 0x43F0, 0x43F8, 0xC3E0, 0xC3F0, 0x3B00, 0x3A80,  # E4M3: 448, 464, 480, 496, the negatives, 2^-9, 2^-10
             0x4760, 0x4768, 0x4770, 0x4778, 0xC760, 0xC770, 0x3780, 0x3700,  # E5M2: 57344 .. 63488, the negatives, 2^-16, 2^-17
             0x40F0, 0x40F8, 0x3D80, 0x3D00, 0x41E0, 0x41F0, 0x3E00, 0x3D80,  # E2M3 7.5, 7.75, 2^-3, 2^-4; E3M2 28, 30, 2^-3
             0x40C0, 0x40E0, 0x3F00, 0x3E80,  # E2M1 6, 7, 0.5, 0.25
             0x0040, 0x00C0, 0x3F00, 0x7E80, 0x7EC0, 0x7F00, 0x7F40, 0x7F7F, 0xFF7F,  # E8M0's scales 2^-127 .. 2^127 and beyond
             0x4770, 0x4778, 0x3800, 0x3780, 0x3680, 0x3600)  # UE5M3's top and its smallest steps
    rng = random.Random("small-from32-allinputs-ctest")
    rows = [0, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0xFFC0, 0x7F81, 0xFF81, *subnormal, *edges, 0x3F80, 0xBF80, *rng.sample(range(65536), 44)]
    return list(dict.fromkeys(rows))


ROWS = {"ctest": ctest_rows, "subset": subset, "control": lambda: CONTROL_ROWS, "all": lambda: range(65536)}


def build(cxx, emu, work, name, *defines):
    exe = pathlib.Path(work, name)
    subprocess.run([cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", *defines, f"-I{emu}", f"-I{emu / 'include'}", "-x", "c++",
                    HERE / "allinputs.cu", "-x", "none", "-pthread", "-o", exe], check=True, timeout=600)
    return exe


def digests(exe, rows, work):
    """For each result, the SHA-256 of the row digests of `rows`, in that order."""
    listing, out = pathlib.Path(work, f"{exe.name}.rows"), pathlib.Path(work, f"{exe.name}.out")
    listing.write_text("".join(f"{a}\n" for a in rows))
    subprocess.run([exe, listing, out], check=True, timeout=14400)
    data, step = out.read_bytes(), 32 * len(rows)
    assert len(data) == step * len(RESULTS), len(data)
    return {name: hashlib.sha256(data[i * step:(i + 1) * step]).hexdigest() for i, name in enumerate(RESULTS)}


def wrong(got, rows):
    return [name for name in RESULTS if got[name] != GOLDEN[rows, name]]


def main():
    mode, cxx = sys.argv[1], sys.argv[2]
    if (mode, len(sys.argv)) not in (("ctest", 3), ("installed", 5), ("subset", 3), ("full", 3)):
        raise SystemExit(__doc__)
    with tempfile.TemporaryDirectory(prefix="small-from32-allinputs-") as work:
        emu = HERE.parents[1] / "emu"
        if mode == "installed":
            first, moved = pathlib.Path(work, "first"), pathlib.Path(work, "moved package")
            subprocess.run(["cmake", "--install", sys.argv[3], "--config", sys.argv[4], "--prefix", first], check=True, stdout=subprocess.DEVNULL)
            first.rename(moved)
            [header] = [h for h in moved.rglob("small_float.h")]
            emu = header.parent
            if moved.resolve() not in emu.resolve().parents:
                raise SystemExit("small_float.h resolved outside the moved package")
        controls = CONTROLS if mode in ("ctest", "installed") else ()
        names = ["allinputs", *(d for d, _ in controls)]
        with ThreadPoolExecutor(5) as pool:  # the five programs build at the same time
            built = dict(zip(names, pool.map(lambda d: build(cxx, emu, work, d, *([f"-D{d}"] if d != "allinputs" else [])), names)))
        name = {"installed": "control", "full": "all"}.get(mode, mode)
        rows = ROWS[name]()
        miss = wrong(digests(built["allinputs"], rows, work), name)
        bad = bool(miss)
        print(f"{len(rows)} rows of 65,536 words: {len(RESULTS) - len(miss)} of {len(RESULTS)} results equal GB10" + (f", NOT {miss}" if miss else ""))
        for define, due in controls:
            got = wrong(digests(built[define], CONTROL_ROWS, work), "control")
            ok = got == list(due)
            bad |= not ok
            print(f"{define}: " + (f"refused in the {len(got)} results it changes" if ok else f"NOT as due: {got}"))
        return bad


if __name__ == "__main__":
    sys.exit(main())
