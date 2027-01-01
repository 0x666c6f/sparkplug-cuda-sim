# SPDX-License-Identifier: Apache-2.0
"""python3 -IB falsify.py CXX LIBRARY   LIBRARY: that of cuda_emulator_sim

Faults put into the race check and into the headers. Each must make kernels of check.cpp end in another way than declared, of the kind that is named here."""
import concurrent.futures, os, pathlib, resource, shutil, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent; EMU = HERE.parents[1] / "emu"; CHECK = "shared_races.cpp"
FLAGS = ["-std=c++17", "-O1", "-w", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-fno-strict-aliasing", "-ffp-contract=off", "-pthread"]
RACES = ["-DCUDA_EMU_SHARED_RACES", "-fsanitize=thread", "--param=tsan-distinguish-volatile=1", "-fno-lto", "-fno-builtin-memcpy", "-fno-builtin-memmove", "-fno-builtin-memset", "-include", "nvcc.h"]
MISSED, FALSE = "want a data race", "want a run to the end"
FAULTS = {"no variable is looked at": (CHECK, "from - here.variables < here.variable_bytes", "false", MISSED), "not that of another block": (CHECK, "from - other->variables < other->variable_bytes", "false", MISSED),
          "one byte of each access": (CHECK, "end = std::min(first + n, holder->variable_bytes);", "end = first + 1;", MISSED),
          "the block before is still there": (CHECK, "Byte{}); // shared memory belongs to only this CTA\n  S.variable_pages.clear();\n", "Byte{});\n", None),
          "all variables are one page": (CHECK, "holder->variable_pages[i / kPageBytes]", "holder->variable_pages[0]", FALSE),
          "a vote is an access of the lane": ("cuda_builtins.h", "  ([](int p) CUDA_EMU_UNSEEN -> int {", "  ([](int p) -> int {", FALSE), "blockIdx is made by the first lane": (CHECK, "(*name)();", ";", FALSE)}


def main():
    cxx, library = sys.argv[1:3]; core = (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0); bad = []
    def make(*c):
        p = subprocess.run([cxx, *FLAGS, *map(str, c)], capture_output=True, text=True)
        if p.returncode: raise SystemExit(p.stderr[-1500:])
    with tempfile.TemporaryDirectory(prefix="race-variables-") as folder, concurrent.futures.ThreadPoolExecutor(3) as pool:
        work = pathlib.Path(folder)
        def built(name, emu, races): inside = [f"-I{emu}", f"-I{emu}/include"]; out = work / f"{name}.o"; make(*(RACES if races else []), *inside, "-c", HERE / "check.cpp" if races else emu / CHECK, "-o", out); return out
        kernels, check = pool.submit(built, "kernels", EMU, True), pool.submit(built, "check", EMU, False); concurrent.futures.wait([kernels, check])
        def fault(i, file=None, old="", new="", kind=None):
            objects = [kernels.result(), check.result()]
            if file:
                emu = work / f"emu{i}"; shutil.copytree(EMU, emu); text = (emu / file).read_text()
                if old not in text: raise SystemExit(f"no place for a fault: {old}")
                (emu / file).write_text(text.replace(old, new)); objects[file == CHECK] = built(f"fault{i}", emu, file != CHECK)
            make(*objects, "-Wl,--start-group", library, "-Wl,--end-group", "-o", work / f"p{i}")
            p = subprocess.run([work / f"p{i}"], capture_output=True, text=True, timeout=200, preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, core)); return p.stdout.splitlines()
        found = {"no fault": pool.submit(fault, "none"), **{n: pool.submit(fault, i, *f) for i, (n, f) in enumerate(FAULTS.items())}}
        for name, r in found.items():
            lines = r.result(); wrong = [l for l in lines if l.startswith("WRONG")]; kind = FAULTS[name][3] if name in FAULTS else None; ok = bool(wrong) == (name in FAULTS) and all(kind in l for l in wrong if kind)
            print(f"{name}: {lines[-1]}{', first: ' + wrong[0][6:110] if wrong else ''}{'' if ok else '   NOT AS EXPECTED'}"); bad += [] if ok else [name]
    sys.exit(bool(bad))


if __name__ == "__main__": main()
