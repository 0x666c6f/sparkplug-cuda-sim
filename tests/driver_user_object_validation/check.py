# SPDX-License-Identifier: Apache-2.0
"""Replay Driver graph-node query checks from a relocated installation."""
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def expected(attach=False, clobber_invalid=False, lose_destructor=False):
    context_kept = int(not attach)
    sentinel_kept = int(not clobber_invalid)
    destructor_ran = int(not lose_destructor)
    return [
        f"no-destructor 1 1 {sentinel_kept} {1 - sentinel_kept}",
        f"zero-initial 1 1 {sentinel_kept} {1 - sentinel_kept}",
        f"missing-flags 1 1 {sentinel_kept} {1 - sentinel_kept}",
        f"create-no-context 0 {context_kept} 0 0",
        "retain-other 0 1",
        f"retain-no-context 0 {context_kept}",
        "retain-zero 1 1",
        "retain-oversize 1 1",
        "release-zero 1 1",
        "release-oversize 1 1",
        f"partial-release 0 {context_kept}",
        "before-final 0",
        f"release-final 0 {context_kept}",
        f"ordinary-destroyed {destructor_ran}",
        f"wide-initial 0 {context_kept} 0 0",
        f"release-int-max 0 {context_kept}",
        "boundary-before-final 0",
        f"boundary-final 0 {context_kept}",
        f"boundary-destroyed {destructor_ran}",
    ]


def main(build, config, compiler):
    golden = (HERE / "gb10.txt").read_text().splitlines()
    assert golden == expected()
    for fault in ("attach", "clobber_invalid", "lose_destructor"):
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
