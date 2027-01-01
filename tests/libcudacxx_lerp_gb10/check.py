# SPDX-License-Identifier: Apache-2.0
"""cuda::std::lerp of float, double, __half and __nv_bfloat16 against GB10, at each of nvcc's -O0 and -O3.

    python3 -IB tests/libcudacxx_lerp_gb10/check.py CXX LIBCUDACXX [BUILD CONFIG]

LIBCUDACXX is CCCL's include folder. With BUILD and CONFIG the package of that build is installed, moved, and its headers used; else this tree's.
rows.py makes the rows (their SHA-256 is in gb10.txt). check.cpp is built as Debug (-O0) and Release (-O3), with and without CUDA_EMU_FTZ (nvcc's -ftz=true),
for each type, and the answers of every build must have the bytes of GB10 gate job 3072 (gb10.cu, nvcc 13.0 and 13.5, sm_121a) at -O0 and at -O3, whose
digests gb10.txt holds by chunks of 4096 rows. Controls that have to be refused, in both builds: the emulator's lerp.h with its two fused steps made a
product and a sum, rounded each (no contraction), and libcu++'s lerp.h alone, in Debug, where g++ contracts nothing; its Release build is only reported,
as it depends on what the host's g++ fuses. A flipped bit of one answer has to be refused as well."""
import hashlib, pathlib, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rows  # noqa: E402

BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
TYPES = ["float", "double", "half", "bfloat16"]
CHUNK = 4096
# The control: each fused step of the GB10's sequence a product and a sum.
FUSED = {"return fma(t, b, mul(a, add(neg(t), F(1))));": "return add(mul(t, b), mul(a, add(neg(t), F(1))));",
         "const F x = fma(t, add(neg(a), b), a);": "const F x = add(mul(t, add(neg(a), b)), a);"}


def golden():
    want, row_sums = {}, {}
    for line in (HERE / "gb10.txt").read_text().splitlines():
        f = line.split()
        if f[0] == "rows":
            row_sums[f[1]] = f[2]
        else:
            want[(f[0], f[1] == "ftz=true", f[2])] = (f[3], int(f[4]), f[5:])
    return want, row_sums


def digest(answers):
    lines = answers.splitlines(keepends=True)
    return (hashlib.sha256(answers).hexdigest(), len(lines),
            [hashlib.sha256(b"".join(lines[i:i + CHUNK])).hexdigest()[:16] for i in range(0, len(lines), CHUNK)])


def compare(got, want):
    """'' when equal, else where they differ"""
    if got == want:
        return ""
    if got[1] != want[1]:
        return f"{got[1]} rows, not {want[1]}"
    bad = [i for i, (g, w) in enumerate(zip(got[2], want[2])) if g != w]
    return f"chunks {bad} of {CHUNK} rows differ"


def job(args):
    cxx, lib, emu, work, build, kind, ftz, variant = args
    exe = pathlib.Path(work, f"{variant}-{build}-{kind}-{'ftz' if ftz else 'noftz'}")
    root = pathlib.Path(work, variant) if variant != "emulator" else emu
    flags = BUILDS[build] + [f"-DLERP_TYPE={kind}"] + (["-DCUDA_EMU_FTZ"] if ftz else [])
    r = subprocess.run([cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", *flags, f"-I{root}", f"-I{root / 'include'}", "-isystem", lib, HERE / "check.cpp", "-o", exe],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
    if r.returncode:
        return args, None, r.stdout.decode()[-2000:]
    with open(pathlib.Path(work, f"rows-{kind}.txt"), "rb") as f:
        out = subprocess.run([exe], stdin=f, stdout=subprocess.PIPE, check=True, timeout=300).stdout
    return args, b"".join(line.split()[3] + b"\n" for line in out.splitlines()), ""


def main():
    cxx, lib = sys.argv[1], pathlib.Path(sys.argv[2]).resolve()
    want, row_sums = golden()
    bad = 0
    with tempfile.TemporaryDirectory(prefix="lerp-gb10-") as work:
        rows.write(work)
        for kind, name in enumerate(TYPES):
            ok = hashlib.sha256(pathlib.Path(work, f"rows-{kind}.txt").read_bytes()).hexdigest() == row_sums[name]
            print(f"rows of {name}: {'those of gb10.txt' if ok else 'NOT those of gb10.txt'}")
            bad += not ok
        emu = HERE.parents[1] / "emu"
        if len(sys.argv) > 3:
            first, moved = pathlib.Path(work, "first"), pathlib.Path(work, "moved package")
            subprocess.run(["cmake", "--install", sys.argv[3], "--config", sys.argv[4], "--prefix", first], check=True, stdout=subprocess.DEVNULL)
            first.rename(moved)
            [header] = [h for h in moved.rglob("lerp.h") if h.parent.name == "__cmath" and h.parents[3].name == "include"]
            emu = header.parents[4]
            if moved.resolve() not in emu.resolve().parents:
                raise SystemExit("lerp.h resolved outside the moved package")
        shim = emu / "include" / "cuda" / "std" / "__cmath" / "lerp.h"
        for variant in ("unfused", "libcudacxx"):
            shutil.copytree(emu, pathlib.Path(work, variant))  # whole, as lerp.h takes rounding.h by its path
        text = shim.read_text()
        for old, new in FUSED.items():
            if text.count(old) != 1:
                raise SystemExit(f"the control's step is not once in lerp.h: {old}")
            text = text.replace(old, new)
        pathlib.Path(work, "unfused", "include", "cuda", "std", "__cmath", "lerp.h").write_text(text)
        pathlib.Path(work, "libcudacxx", "include", "cuda", "std", "__cmath", "lerp.h").unlink()
        jobs = [(cxx, lib, emu, work, b, k, ftz, v) for v in ("emulator", "unfused", "libcudacxx") for b in BUILDS for k in range(4) for ftz in (False, True)]
        with ThreadPoolExecutor(4) as pool:
            done = list(pool.map(job, jobs))
    flipped_once = False
    for (_, _, _, _, build, kind, ftz, variant), answers, log in done:
        label = f"{variant} lerp.h, {build}, {TYPES[kind]}, {'-ftz=true' if ftz else '-ftz=false'}"
        if answers is None:
            print(f"{label}: does not compile, NOT as due:\n{log}")
            bad += 1
            continue
        got = digest(answers)
        diffs = {level: compare(got, want[(TYPES[kind], ftz, level)]) for level in ("-O0", "-O3")}
        if variant == "emulator":
            good = not any(diffs.values())
            print(f"{label}: {got[1]} answers, " + ", ".join(f"nvcc {lv}: {'equal to GB10' if not d else 'NOT equal to GB10, ' + d}" for lv, d in diffs.items()))
            bad += not good
            if good and not flipped_once:
                flipped_once = True
                i = answers.index(b"\n") - 1
                changed = answers[:i] + (b"1" if answers[i:i + 1] != b"1" else b"0") + answers[i + 1:]
                refused = compare(digest(changed), want[(TYPES[kind], ftz, "-O0")]) != ""
                print(f"  with one answer bit flipped: {'refused' if refused else 'NOT refused'}")
                bad += not refused
            continue
        missed = all(diffs.values())
        due = variant == "unfused" or build == "Debug"
        print(f"control, {label}: {'refused, ' + diffs['-O0'] if missed else 'equal to GB10'}" + ("" if not due else "" if missed else ", NOT as due"))
        bad += due and not missed
    print(f"{len(done)} builds, {bad} not as due")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
