# SPDX-License-Identifier: Apache-2.0
"""DSMEM exchange in portable z-only 1x1x4 clusters, from a relocated install, against GB10 gpuq job 4851.

    python3 -IB installed.py BUILD_DIR [BUILD_TYPE]

It installs the build, moves the package, checks it with tools/check_core.py --package, builds the unchanged
check.cpp (the source of job 4851) against that package alone, moves the binary and removes the trees. Then, under
6 block and warp orders of the emulator:
  - --capture has to print the 56 right records of gb10.txt and its summary line byte for byte, with exit 0 and an
    empty stderr;
  - --capture --wrong-peer has to print the 56 wrong-peer records byte for byte and exit 1 with the GB10's count.
gb10.txt itself is checked first: grids 3x1x8 and 2x2x8 (24 + 32 blocks), 88 words per record, every right/wrong
pair differing in the same 20 words, and the 48 guard words of every block at their 0xA5 fills in both runs.
The comparison must refuse a copy of the GB10 records with one guard word or one payload word changed, and
gb10.txt and check.cpp keep their pinned SHA-256."""

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PINNED = {"gb10.txt": "c6a8df92090b16283d81402be72b0304f2b1a638dd3f32aa965b456cd113505b",
          "check.cpp": "3c5f53495fb92806014800bd645caa8a6fe3be5314452ab525570f37b593718a"}
# (CUDA_EMU_BLOCK_ORDER, CUDA_EMU_WARP_ORDER); None: the variable is not set
ORDERS = [(None, None), ("ascending", "ascending"), ("descending", "descending"), ("seeded:5", "seeded:7"),
          ("seeded:11", "interleaved:3"), ("descending", "interleaved:1")]
GRIDS = {"3x1x8": 24, "2x2x8": 32}
RECORD, OWN, STORE, SRC, SLOT = 88, 24, 8, 16, 8
WRONG_COUNT = "FAIL: 1120 of 4928 words differ from the intended peers\n"


def build_type_of(build_dir, explicit):
    if explicit:
        return explicit
    cache = build_dir / "CMakeCache.txt"
    if cache.is_file():
        for line in cache.read_text().splitlines():
            if line.startswith("CMAKE_BUILD_TYPE:") and line.split("=", 1)[1].strip():
                return line.split("=", 1)[1].strip()
    return "Release"


def pinned():
    for name, want in PINNED.items():
        got = hashlib.sha256((HERE / name).read_bytes()).hexdigest()
        if got != want:
            sys.exit(f"FAIL {name} has SHA-256 {got}, not the pinned {want}")


def golden():
    lines = (HERE / "gb10.txt").read_text().splitlines(keepends=True)
    right = [l for l in lines if l.startswith("BLOCK zroute ")]
    wrong = [l for l in lines if l.startswith("BLOCK wrong-peer ")]
    summary = [l for l in lines if l.startswith("dsmem_1x1x4_zroute: ")]
    if len(right) != 56 or len(wrong) != 56 or len(summary) != 1:
        sys.exit("FAIL gb10.txt does not hold 56 right records, 56 wrong-peer records and one summary")
    seen = {}
    for r, w in zip(right, wrong):
        rf, wf = r.split(), w.split()
        if rf[2:4] != wf[2:4] or len(rf) != 4 + RECORD or len(wf) != 4 + RECORD:
            sys.exit(f"FAIL gb10.txt record shape: {r[:40]}")
        seen[rf[2]] = seen.get(rf[2], 0) + 1
        diff = [i for i in range(RECORD) if rf[4 + i] != wf[4 + i]]
        if diff != [5, 6, 10, 11] + list(range(16, 24)) + list(range(OWN + STORE, OWN + STORE + SLOT)):
            sys.exit(f"FAIL gb10.txt: the wrong-peer record of {rf[2]} block {rf[3]} differs in words {diff}")
        for f in (rf, wf):
            guards = [f[4 + OWN + i] for i in range(RECORD - OWN) if not STORE <= i < SRC + SLOT]
            if len(guards) != 48 or any(not g.startswith("a5") for g in guards):
                sys.exit(f"FAIL gb10.txt: a guard word of {rf[2]} block {rf[3]} is not its fill")
    if seen != GRIDS:
        sys.exit(f"FAIL gb10.txt grids {seen}, not {GRIDS}")
    return "".join(right + summary), "".join(wrong)


def run(binary, args, order):
    env = {k: v for k, v in os.environ.items() if k not in ("CUDA_EMU_BLOCK_ORDER", "CUDA_EMU_WARP_ORDER")}
    if order[0]:
        env["CUDA_EMU_BLOCK_ORDER"] = order[0]
    if order[1]:
        env["CUDA_EMU_WARP_ORDER"] = order[1]
    done = subprocess.run([str(binary), *args], capture_output=True, text=True, timeout=240, env=env)
    return done.returncode, done.stdout, done.stderr


def changed(text, prefix, index):
    """text with word `index` of the first record that starts with prefix flipped in its low bit"""
    lines = text.splitlines(keepends=True)
    at = next(i for i, l in enumerate(lines) if l.startswith(prefix))
    words = lines[at].split()
    words[4 + index] = f"{int(words[4 + index], 16) ^ 1:08x}"
    return "".join(lines[:at] + [" ".join(words) + "\n"] + lines[at + 1:])


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    build_dir = Path(sys.argv[1]).resolve()
    build_type = build_type_of(build_dir, sys.argv[2] if len(sys.argv) == 3 else "")
    pinned()
    right, wrong = golden()
    with tempfile.TemporaryDirectory(prefix="cluster-dsmem-1x1x4-zroute-installed-") as tmp:
        work = Path(tmp)
        stage, package, src, bld, run_dir = (work / n for n in ("stage", "package", "consumer", "consumer-build", "run"))
        src.mkdir()
        run_dir.mkdir()
        cmd = ["cmake", "--install", str(build_dir), "--prefix", str(stage)] + (["--config", build_type] if build_type else [])
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        shutil.move(str(stage), str(package))
        if stage.exists():
            sys.exit("FAIL the staging prefix still exists after the move")
        subprocess.run([sys.executable, str(ROOT / "tools" / "check_core.py"), "--package", str(package)], check=True)
        shutil.copy2(HERE / "check.cpp", src / "check.cpp")
        (src / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.16)\n"
            "project(cluster_dsmem_1x1x4_zroute_consumer LANGUAGES CXX)\n"
            "find_package(cuda_emulator 0.2 REQUIRED)\n"
            "add_executable(cluster_dsmem_1x1x4_zroute_consumer check.cpp)\n"
            "target_link_libraries(cluster_dsmem_1x1x4_zroute_consumer PRIVATE cuda_emulator::cuda_emulator)\n")
        subprocess.run(["cmake", "-S", str(src), "-B", str(bld), f"-DCMAKE_BUILD_TYPE={build_type}",
                        f"-DCMAKE_PREFIX_PATH={package}"], check=True, capture_output=True, text=True)
        subprocess.run(["cmake", "--build", str(bld), "--parallel", "2"], check=True, capture_output=True, text=True)
        binary = run_dir / "cluster_dsmem_1x1x4_zroute_consumer"
        shutil.move(str(bld / binary.name), str(binary))
        shutil.rmtree(bld)
        shutil.rmtree(src)
        for order in ORDERS:
            what = f"block order {order[0]} and warp order {order[1]}"
            code, out, err = run(binary, ["--capture"], order)
            if code or err or out != right:
                sys.exit(f"FAIL the right run under {what} ({build_type}) is not the GB10's: exit {code}\n{err[-2000:]}")
            code, out, err = run(binary, ["--capture", "--wrong-peer"], order)
            if code != 1 or err != WRONG_COUNT or out != wrong:
                sys.exit(f"FAIL the wrong-peer run under {what} ({build_type}) is not the GB10's: exit {code}\n{err[-2000:]}")
        # The comparison has to see one changed guard word (own word 0) and one changed payload word (loaded word 0).
        code, out, _ = run(binary, ["--capture"], ORDERS[0])
        for index, kind in ((OWN, "guard"), (16, "payload")):
            if changed(right, "BLOCK zroute 2x2x8 7 ", index) == out:
                sys.exit(f"FAIL a GB10 record with one changed {kind} word was accepted ({build_type})")
    pinned()
    print(f"cluster_dsmem_1x1x4_zroute_installed ({build_type}) PASS: the relocated consumer gave GB10 job 4851's 56 "
          f"right and 56 wrong-peer records of grids 3x1x8 and 2x2x8 under {len(ORDERS)} orders; a changed guard and "
          "a changed payload word were refused")


if __name__ == "__main__":
    main()
