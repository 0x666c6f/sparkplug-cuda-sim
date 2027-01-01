# SPDX-License-Identifier: Apache-2.0
"""Replay the sparse pointer stores and their fault controls against retained GB10 captures."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FOLDERS = ["sparse_async_store", "sparse_signed_pointer_and", "sparse_signed_pointer_max",
           "sparse_signed_pointer_min", "sparse_signed_pointer_or", "sparse_signed_pointer_store",
           "sparse_signed_pointer_sum", "sparse_signed_pointer_xor", "sparse_unsigned_pointer_and",
           "sparse_unsigned_pointer_max", "sparse_unsigned_pointer_min", "sparse_unsigned_pointer_or",
           "sparse_unsigned_pointer_xor"]

# (CUDA_EMU_BLOCK_ORDER, CUDA_EMU_WARP_ORDER); None: the variable is not set
ORDERS = [(None, None), ("ascending", "ascending"), ("descending", "descending"), ("seeded:5", "seeded:7"),
          ("seeded:11", "interleaved:3"), ("descending", "interleaved:1")]


def run(argv, blocks, warps):
    env = {k: v for k, v in os.environ.items() if k not in ("CUDA_EMU_BLOCK_ORDER", "CUDA_EMU_WARP_ORDER")}
    if blocks:
        env["CUDA_EMU_BLOCK_ORDER"] = blocks
    if warps:
        env["CUDA_EMU_WARP_ORDER"] = warps
    done = subprocess.run(argv, capture_output=True, timeout=300, env=env)
    return done.returncode, done.stdout, done.stderr


def fixture(binary, capture, name):
    want = capture.read_bytes()
    fault = capture.with_name("gb10-control.bin").read_bytes()
    if fault == want:
        sys.exit(f"FAIL {name}: the normal and fault GB10 captures are identical")

    for order in ORDERS:
        status, stdout, stderr = run([str(binary)], *order)
        if status != 0 or stderr:
            sys.exit(f"FAIL {name} under {order}: exit {status}, stderr {stderr[:2000]!r}")
        if stdout != want:
            return f"FAIL {name} under {order}: output differs from the GB10 capture"
        status, stdout, stderr = run([str(binary), "fault"], *order)
        if status != 0 or stderr or stdout != fault:
            sys.exit(f"FAIL {name} fault control under {order}: exit {status}, stderr {stderr[:2000]!r}, "
                     "expected the GB10 fault capture")
    return None


def control(binary):
    results = {order: run([str(binary)], *order) for order in ORDERS}
    distinct = {result[1] for result in results.values()}
    failed = [(order, result[0]) for order, result in results.items() if result[0] or result[2]]
    if failed:
        sys.exit(f"FAIL the control exited with an error: {failed}")
    if results[("ascending", "ascending")][1] == results[("descending", "descending")][1]:
        sys.exit("FAIL the ticket control accepted ascending tickets under descending order")
    return f"control PASS: {len(distinct)} different results under {len(ORDERS)} orders"


def capture_of(name):
    return ROOT / "tests" / "cooperative_groups" / name / "gb10.bin"


def installed(build_dir, build_type):
    with tempfile.TemporaryDirectory(prefix="cg-schedule-orders-installed-") as tmp:
        work = Path(tmp)
        stage, prefix = work / "stage-prefix", work / "relocated-package"
        src, bld = work / "consumer", work / "consumer-build"
        src.mkdir()
        install = subprocess.run(
            ["cmake", "--install", str(build_dir), "--prefix", str(stage), "--config", build_type],
            capture_output=True, text=True,
        )
        if install.returncode:
            sys.exit(f"FAIL installing CUDA emulator\n{install.stdout[-3000:]}{install.stderr[-3000:]}")
        shutil.move(str(stage), str(prefix))
        lists = ["cmake_minimum_required(VERSION 3.16)\n", "project(cg_schedule_orders_consumer LANGUAGES CXX)\n",
                 "find_package(cuda_emulator 0.2 CONFIG REQUIRED)\n"]
        for name in FOLDERS + ["tickets"]:
            folder = ROOT / "tests" / "cooperative_groups" / name
            source = HERE / "tickets.cu" if name == "tickets" else next(
                folder / f for f in ("fixture.cu", "fixture.cpp") if (folder / f).is_file())
            copy = f"{name}{source.suffix}"
            shutil.copy2(source, src / copy)
            if source.suffix == ".cu":
                lists.append(f'set_source_files_properties({copy} PROPERTIES LANGUAGE CXX COMPILE_FLAGS "-x c++")\n')
            lists.append(f"add_executable({name} {copy})\n"
                         f"target_link_libraries({name} PRIVATE cuda_emulator::cuda_emulator)\n")
        (src / "CMakeLists.txt").write_text("".join(lists))
        for step in (["cmake", "-S", str(src), "-B", str(bld), f"-DCMAKE_BUILD_TYPE={build_type}",
                      f"-DCMAKE_PREFIX_PATH={prefix}"], ["cmake", "--build", str(bld), "--parallel", "4"]):
            done = subprocess.run(step, capture_output=True, text=True)
            if done.returncode:
                sys.exit(f"FAIL {' '.join(step[:2])}\n{done.stdout[-3000:]}{done.stderr[-3000:]}")
        for name in FOLDERS:
            problem = fixture(bld / name, capture_of(name), name)
            if problem:
                sys.exit(f"relocated install: {problem}")
        # A mutant: the first fixture's output held to the second fixture's capture.
        if fixture(bld / FOLDERS[0], capture_of(FOLDERS[1]), FOLDERS[0]) is None:
            sys.exit(f"FAIL {FOLDERS[0]} passed against the capture of {FOLDERS[1]}")
        print(control(bld / "tickets"))
        print(f"relocated install ({build_type}) PASS: {len(FOLDERS)} fixtures gave their GB10 bytes under "
              f"{len(ORDERS)} orders")
        print("Fault controls matched and another fixture's capture was refused")


def main():
    args = sys.argv[1:]
    if len(args) == 2 and args[0] == "--control":
        print(control(args[1]))
    elif len(args) == 3 and args[0] == "--installed":
        installed(Path(args[1]).resolve(), args[2] or "Release")
    elif len(args) == 2:
        problem = fixture(args[0], Path(args[1]), Path(args[0]).name)
        if problem:
            sys.exit(problem)
        print(f"{os.path.basename(args[0])} PASS: {len(Path(args[1]).read_bytes())} GB10 bytes under {len(ORDERS)} "
              "block and warp orders, and the fault control matched its GB10 capture")
    else:
        sys.exit("usage: orders.py BINARY CAPTURE | --control BINARY | --installed BUILD CONFIG")


if __name__ == "__main__":
    main()
