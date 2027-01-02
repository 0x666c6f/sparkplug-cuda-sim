# SPDX-License-Identifier: Apache-2.0
"""Replay Driver memory pool access and selection from a relocated installation."""
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def expected(partial_write=False, managed_default_access=False, allow_own_revoke=False,
             allow_managed_selection=False):
    own = int(not allow_own_revoke) * 3
    return [
        "selection initial 0 1 0",
        "access default 0 3",
        "access device 0 3",
        f"set-access own-none {0 if allow_own_revoke else 101}",
        f"access after-none 0 {own}",
        "set-access own-read 801",
        f"access after-read 0 {own}",
        "set-access own-readwrite 0",
        "access after-readwrite 0 3",
        "access bad-id 1 7",
        "access host-location 0 0",
        "access host-id-ignored 0 0",
        "access bad-numa 0 0",
        "access none-type 1 7",
        "access numa-location 0 0",
        "set-access bad-id 101",
        "set-access host-location 801",
        "set-access numa-location 801",
        "set-access bad-id-read 801",
        "set-access host-readwrite 801",
        "set-access none-type 801",
        "set-access empty 1",
        "select device 0",
        "selection selected 0 0 1",
        "selection after-destroy 0 1 0",
        f"access managed-device 0 {3 if managed_default_access else 0}",
        "access managed-host 0 0",
        "access managed-numa 0 0",
        "set-access managed-late-bad-id 101",
        f"access managed-after-bad-id 0 {3 if partial_write or managed_default_access else 0}",
        "set-access managed-duplicate 0",
        "access managed-after-duplicate 0 0",
        "set-access managed-read 801",
        "set-access managed-device 0",
        "access managed-after-set 0 3",
        "set-access managed-revoke 0",
        "access managed-after-revoke 0 0",
        f"select managed {0 if allow_managed_selection else 1}",
        "selection after-managed-select 0 0 1" if allow_managed_selection else "selection after-managed-select 0 1 0",
        f"access managed-preferred-device 0 {3 if managed_default_access else 0}",
        "current 0",
    ]


def main(build, config, compiler):
    golden = (HERE / "gb10.txt").read_text().splitlines()
    assert golden == expected()
    for fault in ("partial_write", "managed_default_access", "allow_own_revoke", "allow_managed_selection"):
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
    print(f"{config}: {len(golden)} GB10 rows; four wrong pool rules rejected")


if __name__ == "__main__":
    main(*sys.argv[1:])
