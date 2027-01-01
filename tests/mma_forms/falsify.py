# SPDX-License-Identifier: Apache-2.0
"""Build check.cpp with copies of emu/mma_sync.cpp that have one fault each. The digests of a GB10 must notice every copy, in the types meant for it.

    python3 -IB tests/mma_forms/falsify.py"""
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
EMU = HERE.parents[1] / "emu"
FLAGS = "-std=c++17 -O2 -w -fno-strict-aliasing -U_FORTIFY_SOURCE -fno-extern-tls-init -ffp-contract=off -pthread".split()
FLOATS, NIBBLES = lambda n: ".f64." not in n and ".s32." not in n, lambda n: "::mxf4" in n
# The fault: the text and its replacement, and where some digest must differ: a rule for the name. No other name may have a wrong digest.
FAULTS = {
    "a cut one bit higher": ("constexpr int kCut = 25,", "constexpr int kCut = 24,", FLOATS),
    "a cut one bit lower": ("constexpr int kCut = 25,", "constexpr int kCut = 26,", FLOATS),
    "a cut of 4-bit sums one bit higher": ("constexpr int kCut = 35,", "constexpr int kCut = 34,", NIBBLES),
    "a cut of 4-bit sums one bit lower": ("constexpr int kCut = 35,", "constexpr int kCut = 36,", NIBBLES),
    "a floor one higher": ("kLeast = -133", "kLeast = -132", FLOATS),
    "a floor one lower": ("kLeast = -133", "kLeast = -134", FLOATS),
    "a floor of 4-bit sums one higher": ("kLeast = -139", "kLeast = -138", NIBBLES),
    "a floor of 4-bit sums one lower": ("kLeast = -139", "kLeast = -140", NIBBLES),
    "a sum that cancels does not count": ("if (some && x.m && y.m)", "if (sum[g])", NIBBLES),
    "a product of 0 counts": ("if (!m) x.e = kNothing;", "", FLOATS),
    "a result cut to 0 keeps its sign": ("<< 23) + kept) : 0u;", "<< 23) + kept) : sign;", FLOATS),
    "an FP16 result rounded to 0 keeps its sign": ("return code ? sign | std::min(code, 0x7C00u) : 0u;", "return sign | std::min(code, 0x7C00u);", FLOATS),
    "FP16 ties away from even": ("(rest == half && (kept & 1u))", "rest == half", FLOATS),
    "an FP32 result past the end is the largest number": ("if (last + 150 >= 255) return sign | 0x7F800000u;", "if (last + 150 >= 255) return sign | 0x7F7FFFFFu;", FLOATS),
    "e2m1 in a byte without the bits below it": ("Format{2, 3, 0};", "Format{2, 1, 2};", lambda n: "e2m1" in n and "::mxf4" not in n),
    "tf32 with all its bits": ("return {8, 10, 13};", "return {8, 23, 0};", lambda n: "tf32" in n),
    "e4m3 with an infinity": ("x.kind = low == 7u ? Factor::nan : Factor::finite;", "x.kind = low ? Factor::nan : Factor::infinite;", lambda n: "e4m3" in n),
    "0 times infinity is 0": ("|| !a.m || !b.m) nan = true;", ") nan = true;", FLOATS),
    "the highest bit of a ue4m3 scale is a sign": ("code & 127u);  //", "code);  //", lambda n: n.endswith("ue4m3")),
    "a scale of NaN over zeros is nothing": ("s.nan = scale_nan;", "", lambda n: "block_scale" in n),
    "the scales of A from one lane": ("out.a[l / 4 + 8 * (l % 2)]", "out.a[l / 4 + 8 * (1 - l % 2)]", lambda n: "block_scale" in n),
    "metadata of rows 8 to 15 in the low half": ("16 * high + 4 * (c % 4)", "16 * (1 - high) + 4 * (c % 4)", lambda n: "mma.sp" in n),
    "metadata out of order as the ISA has it": ("f.a == Type::f16 || f.d == Type::s32;", "true;", lambda n: n.startswith("mma.sp.")),
    "FP64 from the last product to the first": ("fma<rounding::F64, MODE>(a[row][k], b[column][k], s)", "fma<rounding::F64, MODE>(a[row][f.k - 1 - k], b[column][f.k - 1 - k], s)", lambda n: ".f64." in n),
    "a sum of whole numbers saturated late": ("if (f.saturate) sum = std::min<int64_t>(std::max<int64_t>(sum, INT32_MIN), INT32_MAX);", "", lambda n: "satfinite" in n),
    "s4 without a sign": ("t == Type::s4 ? int32_t(e ^ 8u) - 8 : ", "", lambda n: "s4" in n),
    "xor for and": ("f.exclusive ? a[row][k] ^ b[column][k] : a[row][k] & b[column][k]", "a[row][k] ^ b[column][k]", lambda n: n.endswith("and.popc")),
    "m8n8k4 with one sum of four for an FP16 result": ("add<F32, rn>(add<F32, rn>(c[row][column], low), up)", "add<F32, rn>(c[row][column], add<F32, rn>(low, up))", lambda n: "m8n8k4" in n),
    "m8n8k4 starts from the first product": ("fused(0, 0.0f)", "mul<F32, rn>(a[row][0], b[0][column])", lambda n: "m8n8k4" in n),
}


def fault(folder, common, name, old, new, meant):
    source = (EMU / "mma_sync.cpp").read_text().replace('#include "mma_sum.h"\n', (EMU / "mma_sum.h").read_text(), 1)  # both files are one here
    if source.count(old) != 1:
        sys.exit(f"FAIL mma_sync.cpp has not one place for: {old}")
    (folder / "mma_sync.cpp").write_text(source.replace(old, new))
    subprocess.run(["g++", *FLAGS, f"-I{EMU}", f"-I{EMU}/include", folder / "mma_sync.cpp", *common, "-o", folder / "check"], check=True)
    out = subprocess.run([sys.executable, "-IB", HERE / "check.py", folder / "check", "device"], capture_output=True, text=True)
    wrong = [line.split()[1] for line in out.stdout.splitlines() if ": a GB10 has " in line]
    other = [n for n in wrong if not meant(n)]
    if not wrong or other:
        return f"FAIL {name}: {len(wrong)} digests differ, not meant: {other[:3]}"
    return f"ok {name}: {len(wrong)} digests differ"


def main():
    with tempfile.TemporaryDirectory(prefix="mma-forms-") as temp, ThreadPoolExecutor(4) as pool:
        work = Path(temp)
        objects = [(EMU / "cuda_emu.cpp", work / "core.o"), (EMU / "api.cpp", work / "api.o"), (HERE / "check.cpp", work / "check.o")]
        list(pool.map(lambda x: subprocess.run(["g++", *FLAGS, f"-I{EMU}", f"-I{EMU}/include", "-c", x[0], "-o", x[1]], check=True), objects))
        jobs = []
        for i, (name, entry) in enumerate(FAULTS.items()):
            (work / str(i)).mkdir()
            jobs.append(pool.submit(fault, work / str(i), [o for _, o in objects], name, *entry))
        for job in jobs:
            print(job.result(), flush=True)
        print(f"{len(jobs)} faults noticed")


if __name__ == "__main__":
    main()
