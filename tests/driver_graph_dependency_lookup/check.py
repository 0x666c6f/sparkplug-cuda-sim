# SPDX-License-Identifier: Apache-2.0
"""Replay the Driver graph-dependency lookup probe on a relocated CPU install."""
import difflib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def replay(compiler, headers, archive, work, source, golden_name, mutations, config):
    golden = (HERE / golden_name).read_text()
    probe = work / "probe"
    compile_probe = [compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                     "-I", headers, HERE / source]
    subprocess.run([*compile_probe, archive, "-pthread", "-o", probe], check=True)
    observed = subprocess.check_output([probe], text=True, timeout=30)
    if golden != observed:
        raise AssertionError("".join(difflib.unified_diff(
            golden.splitlines(True), observed.splitlines(True), fromfile=golden_name, tofile=config)))

    wrapped = work / "wrapped"
    subprocess.run([*compile_probe, HERE / "mutations.cpp", archive,
                    "-Wl,--wrap=cuGetProcAddress_v2", "-pthread", "-o", wrapped], check=True)
    env = os.environ.copy()
    env.pop("GRAPH_DEPENDENCY_LOOKUP_MUTATION", None)
    assert subprocess.check_output([wrapped], text=True, timeout=30, env=env) == golden
    for mutation in mutations:
        env["GRAPH_DEPENDENCY_LOOKUP_MUTATION"] = mutation
        observed = subprocess.check_output([wrapped], text=True, timeout=30, env=env)
        assert golden != observed, f"missed mutation {mutation}"
        print(f"Rejected mutation {mutation}")

    runtime_probe = work / "runtime-probe"
    subprocess.run([*compile_probe, "-DGRAPH_DEPENDENCY_RUNTIME_READS", archive,
                    "-pthread", "-o", runtime_probe], check=True)
    observed = subprocess.check_output([runtime_probe], text=True, timeout=30)
    if golden != observed:
        raise AssertionError("".join(difflib.unified_diff(
            golden.splitlines(True), observed.splitlines(True), fromfile=golden_name,
            tofile=f"{config} Runtime routes")))
    print(f"{config} Runtime routes matched {len(golden.splitlines())} GB10 rows")

    print(f"{config} matched {len(golden.splitlines())} GB10 rows in {golden_name}")


def check(build, config, compiler):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        stage, package = work / "stage", work / "relocated package"
        subprocess.run(["cmake", "--install", build, "--config", config, "--prefix", stage],
                       check=True, stdout=subprocess.DEVNULL)
        stage.rename(package)
        archives = list(package.glob("lib*/libcuda_emulator_sim.a"))
        assert len(archives) == 1, archives
        headers = package / "include/cuda-emulator/include"
        replay(compiler, headers, archives[0], work, "probe.cpp", "gb10.txt",
               ("alias-old-to-new", "mask-lossy-edge-query"), config)


if __name__ == "__main__":
    check(*sys.argv[1:])
