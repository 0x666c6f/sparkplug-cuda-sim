# SPDX-License-Identifier: Apache-2.0
"""Replay Driver graph-node query checks from a relocated installation."""
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def expected(attach=False, clear_on_error=False, null_empty_view=False):
    context_kept = int(not attach)
    alloc_fields = f"1 4096 1 1 0 0 {int(null_empty_view)}"
    return [
        f"alloc-other 0 1 {alloc_fields}",
        "free-other 0 1 1 0",
        f"alloc-no-context 0 {context_kept} {alloc_fields}",
        f"free-no-context 0 {context_kept} 1 0",
        f"alloc-wrong-type 1 {context_kept} {int(not clear_on_error)}",
        f"free-wrong-type 1 {context_kept} 0 1",
        "alloc-null-node 1 1 1",
        "free-null-node 1 1 0 1",
        "alloc-null-output 1 1 1",
        "free-null-output 1 1 0 1",
        f"alloc-after-errors 0 {context_kept} {alloc_fields}",
        f"free-after-errors 0 {context_kept} 1 0",
    ]


def main(build, config, compiler):
    golden = (HERE / "gb10.txt").read_text().splitlines()
    assert golden == expected()
    for fault in ("attach", "clear_on_error", "null_empty_view"):
        assert golden != expected(**{fault: True}), fault
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        stage, package = work / "staging", work / "relocated package"
        subprocess.run(["cmake", "--install", build, "--config", config, "--prefix", stage],
                       check=True, stdout=subprocess.DEVNULL)
        stage.rename(package)
        archives = list(package.glob("lib*/libcuda_emulator_sim.a"))
        assert len(archives) == 1, archives
        executable = work / "probe"
        subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                        "-I", package / "include/cuda-emulator/include",
                        HERE / "probe.cpp", archives[0], "-pthread", "-o", executable], check=True)
        run = subprocess.run([executable], check=True, capture_output=True, text=True, timeout=30)
        assert not run.stderr, run.stderr
        assert run.stdout.splitlines() == golden, (run.stdout, golden)
    print(f"{config}: {len(golden)} GB10 rows; three wrong query rules rejected")


if __name__ == "__main__":
    main(*sys.argv[1:])
