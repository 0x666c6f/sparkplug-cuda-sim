# SPDX-License-Identifier: Apache-2.0
"""python3 -IB check.py COMPILER BUILD CONFIG   BUILD: a build of the emulator, which is installed to a place of its own and moved
python3 -IB check.py judge FILE              what a device gave for kinds 0 to 5 with HOW 0, one behind the other

Fixed-size __shared__ arrays under the race check of the installed package. Lanes that keep to elements of their own must run to the end without a barrier and give the words of a GB10.
One access more, to the element of a lane in the other warp, must stop with the whole message: the byte that nm gives for the element, both accesses, threads, warps and the block."""
import array, concurrent.futures, hashlib, os, pathlib, re, resource, signal, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent; EMU = HERE.parents[2] / "emu"; THREADS, LANE, OTHER = 64, 37, 22
GB10 = "977673b62ae8f042100700bb6f8764db2e715aa16a5f9a24c9a2dcbc4570329e"  # of the words of all kinds, on CUDA 13.5, sm_121
# name: the variable in nm -C, bytes from its start to the element of OTHER, mask of the value
KINDS = [("bytes", "bytes", OTHER, 0xFF), ("the second row of halves", "halves", 2 * (THREADS + OTHER), 0xFFFF), ("aligned words of 64 bits, in turned order", "inner::wide", 8 * ((OTHER * 29 + 11) % THREADS), 0xFFFFFFFF), ("an array of the other file", "of_the_other_file", 4 * OTHER, 0xFFFFFFFF),
         ("a field of float3", "arrays(int, int)::vectors", 12 * OTHER + 4, 0xFFFFFFFF), ("fields of one struct for two lanes", "arrays(int, int)::mixed", 8 * (OTHER // 2) + 4, 0)]
ORDERS = {"ascending": (LANE,), "descending": (OTHER,), "seeded:7": (LANE, OTHER), "interleaved:3": (LANE, OTHER)}  # which of the two comes second
FAULTS = {"every byte is one of its word": ("byte_access((*page)[i % kPageBytes]", "byte_access((*page)[i % kPageBytes & ~size_t(3)]"), "the byte behind it is named": ('"a __shared__ variable", i, now)', '"a __shared__ variable", i + 1, now)'),
          "variables are not looked at": ("    if (!holder || from", "    if (true || from")}


def rule(kind):
    mask = KINDS[kind][3] or 0xFFFFFFFF
    return array.array("I", [(t * 5 + 3 & (0xFF if kind == 5 and t % 2 else mask)) for t in range(THREADS)] * 3).tobytes()


def main():
    want = [rule(k) for k in range(6)]; known = hashlib.sha256(b"".join(want)).hexdigest(); bad = []
    if sys.argv[1] == "judge": sys.exit(None if pathlib.Path(sys.argv[2]).read_bytes() == b"".join(want) else "other words")
    cxx, build, config = sys.argv[1:4]
    def say(name, ok, text): print(f"{name}: {text}{'' if ok else '   NOT AS EXPECTED'}", flush=True); bad.extend([] if ok else [name])
    def run(*c):
        p = subprocess.run([str(x) for x in c], capture_output=True, text=True)
        if p.returncode: raise SystemExit(f"{' '.join(map(str, c))}\n{p.stdout[-1500:]}{p.stderr[-1500:]}")
        return p.stdout
    say("the rule", known == GB10, f"{sum(map(len, want)) // 4:,} words of the GB10")
    with tempfile.TemporaryDirectory(prefix="race-arrays-") as folder, concurrent.futures.ThreadPoolExecutor(4) as pool:
        work = pathlib.Path(folder); run("cmake", "--install", pathlib.Path(build).resolve(), "--config", config, "--prefix", work / "first"); moved = work / "moved"; (work / "first").rename(moved)
        inside = moved / "include/cuda-emulator"; lib = {k: next(moved.rglob(f"libcuda_emulator_{k}.a")) for k in ("sim", "races")}
        common = [cxx, "-std=c++17", "-w", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-fno-strict-aliasing", "-ffp-contract=off", "-pthread"]
        def program(name, *more, races=True, link=(), first=()):
            check = ["-DCUDA_EMU_SHARED_RACES", "-fsanitize=thread", "--param=tsan-distinguish-volatile=1", "-fno-lto", "-fno-builtin-memcpy", "-fno-builtin-memmove", "-fno-builtin-memset"] if races else []
            for f in ("main", "kernels"): run(*common, f"-I{inside}", f"-I{inside}/include", *check, *more, "-include", "nvcc.h", "-x", "c++", "-c", HERE / f"{f}.cu", "-o", work / f"{name}-{f}.o")
            run(*common, *(work / f"{name}-{f}.o" for f in ("main", "kernels")), *first, *link, "-Wl,--start-group", *([lib["races"]] if races else []), lib["sim"], "-Wl,--end-group", "-o", work / name); return work / name
        def faulty(number, old, new):
            text = (EMU / "shared_races.cpp").read_text()
            if text.count(old) != 1: raise SystemExit(f"{text.count(old)} places for a fault: {old}")
            (work / f"in{number}.cpp").write_text(text.replace(old, new)); run(*common, f"-I{EMU}", f"-I{EMU}/include", "-c", work / f"in{number}.cpp", "-o", work / f"in{number}.o"); return program(f"fault{number}", "-O2", first=[work / f"in{number}.o"])
        def go(path, kind, how, order):
            p = subprocess.run([path, str(kind), str(how)], capture_output=True, timeout=100, env={**os.environ, "CUDA_EMU_WARP_ORDER": order}, preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, (0, resource.getrlimit(resource.RLIMIT_CORE)[1]))); return p.returncode, p.stdout, p.stderr.decode()
        def judge(path, races=True):
            names = {n: int(a, 16) for a, n in re.findall(r"^([0-9a-f]+) [bBdD] (.*)$", run("nm", "-C", path), re.M)}; wrong = []; seen = 0
            for kind, (name, variable, at, _) in enumerate(KINDS):
                for order, seconds in ORDERS.items():
                    for how in (0, 1, 2):
                        end, out, err = go(path, kind, how, order); seen += 1
                        if not how: ok = (end, out, err) == (0, want[kind], "")
                        elif not races: ok = (end, err) == (0, "")  # it runs, and says nothing
                        else:
                            more = "read" if how == 1 else "write"; code = r" \(code 0x[0-9a-f]+\)"
                            say_ = lambda second: re.escape(f"cuda_emu: a data race in a __shared__ variable at byte {names[variable] + at}: no barrier orders this ") + (more if second == LANE else "write") + code + " and the " + ("write" if second == LANE else more) + code + re.escape(f" by thread {OTHER if second == LANE else LANE} (block 0.0.0) (block 0.0.0, thread {second}, warp {second // 32}, lane {second % 32})\n")
                            ok = end == -signal.SIGABRT and not out and any(re.fullmatch(say_(s), err) for s in seconds)
                        if not ok: wrong.append(f"{name}, {('alone', 'a read more', 'a write more')[how]}, {order}: {end} {err.strip()[:130]}")
            return wrong, seen
        real = {"-O2": pool.submit(program, "O2", "-O2"), "-O0": pool.submit(program, "O0", "-O0"), "-O2 -no-pie": pool.submit(program, "nopie", "-O2", "-fno-pie", link=["-no-pie"]), "without the race check": pool.submit(program, "plain", "-O2", races=False)}; faults = {n: pool.submit(faulty, i, *f) for i, (n, f) in enumerate(FAULTS.items())}
        real = {n: p.result() for n, p in real.items()}; faults = {n: p.result() for n, p in faults.items()}  # all compiled before any waits for a run
        for n, r in {n: pool.submit(judge, p, "without" not in n) for n, p in real.items()}.items(): wrong, seen = r.result(); say(n, not wrong, f"{seen - len(wrong)} of {seen} runs, each with its exact end{'' if not wrong else ', first ' + wrong[0]}")
        for n, r in {n: pool.submit(judge, p) for n, p in faults.items()}.items(): wrong, seen = r.result(); say(f"fault, {n}", bool(wrong), f"{len(wrong)} of {seen} runs unlike, first {wrong[0]}" if wrong else "not noticed")
    print(len(bad), "not as expected"); sys.exit(bool(bad))


if __name__ == "__main__": main()
