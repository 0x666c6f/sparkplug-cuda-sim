# SPDX-License-Identifier: Apache-2.0
"""Replay Driver graph executable lifecycle checks from a relocated installation."""
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def expected(query_attaches=False, clears_on_error=False, destroy_attaches=False):
    """Check executable metadata and caller context independently."""
    preserved_query = int(not query_attaches)
    return [
        "owner 0 1 0 1",
        "source-destroyed 0 1 0 1",
        "other-current 0 1 0 1",
        f"no-current 0 1 0 {preserved_query}",
        f"null-exec 1 0 {int(not clears_on_error)} 1",
        "null-output 1 1",
        "null-destroy 1",
        f"after-errors 0 1 0 {preserved_query}",
        f"destroy {int(not destroy_attaches)}",
    ]


def main(build, config, compiler):
    golden = (HERE / "gb10.txt").read_text().splitlines()
    assert golden == expected()
    for fault in ("query_attaches", "clears_on_error", "destroy_attaches"):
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
    print(f"{config}: {len(golden)} GB10 rows; three wrong lifecycle rules rejected")


if __name__ == "__main__":
    main(*sys.argv[1:])
