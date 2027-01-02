# SPDX-License-Identifier: Apache-2.0
"""Replay Driver graph-node query checks from a relocated installation."""
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def expected(attach_context=False, keep_unmapped=False, clear_null=False):
    context_kept = int(not attach_context)
    unmapped_kept = int(keep_unmapped)
    null_input_kept = int(not clear_null)
    return [
        "clone-distinct 1",
        "type-other-context 0 1 0 1",
        "find-other-context 0 1 0 0 1",
        f"type-no-context 0 1 0 {context_kept}",
        f"find-no-context 0 1 0 0 {context_kept}",
        f"wrong-source 1 0 {unmapped_kept} {1 - unmapped_kept} {context_kept}",
        f"wrong-graph 1 0 {unmapped_kept} {1 - unmapped_kept} {context_kept}",
        f"null-source 1 0 {null_input_kept} {1 - null_input_kept} 1",
        f"null-graph 1 0 {null_input_kept} {1 - null_input_kept} 1",
        "null-node 1 0 1 1",
        "null-outputs 1 1 1",
    ]


def main(build, config, compiler):
    golden = (HERE / "gb10.txt").read_text().splitlines()
    assert golden == expected()
    for fault in ("attach_context", "keep_unmapped", "clear_null"):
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
