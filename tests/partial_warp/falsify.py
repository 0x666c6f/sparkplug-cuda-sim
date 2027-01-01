# SPDX-License-Identifier: Apache-2.0
"""Build check.cpp with the race check, then with copies of the emulator that have one fault each. Every copy must be noticed by the cases that are meant for it.

    python3 -IB tests/partial_warp/falsify.py"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
EMU = HERE.parents[1] / "emu"
FLAGS = "-std=c++17 -O1 -w -fno-strict-aliasing -U_FORTIFY_SOURCE -fno-extern-tls-init -ffp-contract=off -fno-lto -pthread".split()
CHECKED = "-fsanitize=thread --param=tsan-distinguish-volatile=1 -fno-builtin-memcpy -fno-builtin-memmove -fno-builtin-memset -DCUDA_EMU_SHARED_RACES".split()
CORE = "cuda_emu.cpp"
# The fault: the file, its text with the replacement, and the cases that are wrong then in every warp order. "loops" and "histograms" stand for some of those.
FAULTS = {
    "two places are one": (CORE, " && f[j]->barrier == f[i]->barrier) lanes[j]", ") lanes[j]", {"two places"}),
    "the active lanes do not wait for the others": (CORE, "  if (met == Met::on || released || active_groups(f)) {", "  released |= active_groups(f);\n  if (met == Met::on || released) {", {"lanes that come later"}),
    "all lanes are active": (CORE, "mask |= uint32_t(l[i] != nullptr) << i;", "mask |= 1u << i;",
                             {"two places", "lanes that have ended", "lanes at the block barrier", "before a shuffle of the warp", "one lane", "the mask given to a match and a sum", "loops", "histograms"}),
    "the second matrix is the first": (CORE, "for (uint32_t r = 0; r < 2; r++) memcpy(&l[i]->out[r], row[i / 4 + 8 * r]", "for (uint32_t r = 0; r < 2; r++) memcpy(&l[i]->out[r], row[i / 4]",
                                       {"two matrices", "rows in another order", "addresses of the other lanes that are none"}),
    "the race check sees no rows of two matrices": (CORE, "races_rows(f, 16);", "(void)0;", {"a row stored by another lane, then read", "a row read, then stored by another lane"}),
    "it sees the rows of all lanes": (CORE, "races_rows(f, 16);", "races_rows(f, 32);", {"the row of a lane that gives none, stored"}),
    "the address of every lane is checked": ("cuda_emu.h", "  if (B.cur->tid.x % 32u < 16u) check_shared", "  check_shared", {"addresses of the other lanes that are none"}),
    "no address is checked": ("cuda_emu.h", '  if (B.cur->tid.x % 32u < 16u) check_block(p, 16, 16, "ldmatrix: a row is outside shared memory or not aligned");\n', "", {"a row that is not aligned", "a row outside"}),
}


def judged(work, i, name, file, old, new, wrong):
    folder = work / str(i)
    shutil.copytree(EMU, folder / "emu")
    if file:
        path = folder / "emu" / file
        text = path.read_text()
        if text.count(old) != 1:
            sys.exit(f"FAIL {file} has not one place for the fault: {name}")
        path.write_text(text.replace(old, new))
    build = ["g++", *FLAGS, "-I", folder / "emu", "-I", folder / "emu/include"]
    subprocess.run([*build, *CHECKED, "-c", HERE / "check.cpp", "-o", folder / "check.o"], check=True, timeout=300)
    subprocess.run([*build, folder / "check.o", folder / "emu/shared_races.cpp", folder / "emu/cuda_emu.cpp", "-o", folder / "check"], check=True, timeout=300)
    out = subprocess.run([folder / "check"], capture_output=True, text=True, timeout=300).stdout
    found = re.findall(r"(?m)^WRONG (.*?), (legacy|ascending|descending|interleaved:3): want", out)
    names = {"loops" if n.startswith("a loop of") else "histograms" if n.startswith("a histogram of") else n for n, _ in found}
    if names != wrong or any({o for n, o in found if n == case} != {"legacy", "ascending", "descending", "interleaved:3"} for case in names - {"loops", "histograms"}):
        sys.exit(f"FAIL {name}: want {wrong}, got {names}\n{out[-2000:]}")
    print(f"ok {name}: {len(found)} cases wrong", flush=True)


def arch():
    """The macro of a device compilation: with the kernel's names, not without them, and not in place of one that the build gives."""
    for text, options in (("#include \"cuda_builtins.h\"\n#if __CUDA_ARCH__ != 1210\n#error\n#endif\n", []),
                          ("#include \"cuda_builtins.h\"\n#if __CUDA_ARCH__ != 900\n#error\n#endif\n", ["-D__CUDA_ARCH__=900"]),
                          ("#include \"cuda_runtime.h\"\n#include \"api.h\"\n#include \"launch_ex.h\"\n#ifdef __CUDA_ARCH__\n#error\n#endif\n", [])):
        subprocess.run(["g++", *FLAGS, *options, "-I", EMU, "-I", EMU / "include", "-fsyntax-only", "-x", "c++", "-"], input=text, text=True, check=True, timeout=60)
    print("ok __CUDA_ARCH__ is 1210 for kernel code, or what the build gives, and absent for host code", flush=True)


def main():
    arch()
    with tempfile.TemporaryDirectory(prefix="partial-warp-") as temp, ThreadPoolExecutor(5) as pool:
        work = Path(temp)
        jobs = [("the emulator", None, None, None, set()), *((name, *entry) for name, entry in FAULTS.items())]
        for job in [pool.submit(judged, work, i, *entry) for i, entry in enumerate(jobs)]:
            job.result()


if __name__ == "__main__":
    main()
