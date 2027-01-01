# SPDX-License-Identifier: Apache-2.0
"""python3 -IB check.py COMPILER BUILD CONFIG   BUILD: a build of the emulator, which is installed to a place of its own and moved
python3 -IB check.py judge FILE              what a device gave for forms 0 to 6 with EARLY 0, one behind the other

cp.async, ldmatrix, stmatrix and an mbarrier in __shared__ variables with a size of their own, against a rule and the digest of a GB10.
Control: the same places in the shared memory of the launch, which must give the same words and stop with the same messages but for the memory and the byte."""
import array, concurrent.futures, hashlib, os, pathlib, re, resource, shutil, signal, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parents[1]; TOOL = ROOT / "tools/inline_ptx.py"; THREADS, LANE = 64, 37
GB10 = "db13ec1271aae9a0bc9177a7cdcdd10950f75755a76d59f92c2aacfbd72193bf"  # CUDA 13.5, sm_121, the same for the control
FORMS = ["__nv_memcpy_async_shared_global_16", "memcpy_async of cuda_pipeline.h", "two bytes of four", "cp.async as inline PTX", "ldmatrix", "stmatrix", "an mbarrier that waits for copies"]
ORDERS = ("legacy", "ascending", "descending", "interleaved:3")
OUTSIDE = r"cuda_emu: cp\.async: the destination is outside shared memory or not aligned \(block 0\.0\.0, .*\)\n"
# name: the file, a text in it and its replacement
FAULTS = {"the pipeline copies at once": ("include/cuda_pipeline.h", "emu::in_block(dst)", "emu::in_shared(dst)"), "copies into variables are not watched": ("shared_races.cpp", "S.into_variables = true;", "S.into_variables = false;"),
          "another place of the variable": ("cuda_emu.cpp", "      return w.base + at;", "      return w.base + (at ^ 16u);"), "the byte behind it is named": ("shared_races.cpp", "(unsigned long long)e.at, (", "(unsigned long long)e.at + 1, ("),
          "global memory is taken": ("cuda_emu.h", "  if (at < B.sm_cap || !in_variable(uintptr_t(p), n) ||", "  if (at < B.sm_cap ||")}


def rule():
    x, words = 1, []
    for _ in range(4 * THREADS): x = (x * 1664525 + 1013904223) & 0xFFFFFFFF; words.append(x ^ x >> 15)
    row = [words[4 * t:4 * t + 4] for t in range(THREADS)]; out = []
    copied = [row[t ^ 33] for t in range(THREADS)]
    for form in range(7):
        if form == 2: now = [[r[0], row[t ^ 1][2] & 0xFFFF, r[2], r[3]] for t, r in enumerate(row)]; out += [now[t ^ 33] for t in range(THREADS)]
        elif form == 4: out += [[row[((t & 32) + 8 * r + t % 32 // 4) ^ 32][t % 4] for r in range(4)] for t in range(THREADS)]
        elif form == 5: now = [[row[(t & 32) + 4 * (t % 8) + q][t % 32 // 8] for q in range(4)] for t in range(THREADS)]; out += [now[t ^ 33] for t in range(THREADS)]
        else: out += copied
    return array.array("I", [w for r in out for w in r]).tobytes()


def main():
    want = rule(); bad = []
    if sys.argv[1] == "judge": sys.exit(None if pathlib.Path(sys.argv[2]).read_bytes() == want else "other words")
    cxx, build, config = sys.argv[1:4]
    def say(name, ok, text): print(f"{name}: {text}{'' if ok else '   NOT AS EXPECTED'}", flush=True); bad.extend([] if ok else [name])
    def run(*c):
        p = subprocess.run([str(x) for x in c], capture_output=True, text=True)
        if p.returncode: raise SystemExit(f"{' '.join(map(str, c))}\n{p.stdout[-1500:]}{p.stderr[-1500:]}")
        return p.stdout
    say("the rule", hashlib.sha256(want).hexdigest() == GB10, f"{len(want) // 4:,} words of the GB10")
    with tempfile.TemporaryDirectory(prefix="fixed-array-copies-") as folder, concurrent.futures.ThreadPoolExecutor(4) as pool:
        work = pathlib.Path(folder); run("cmake", "--install", pathlib.Path(build).resolve(), "--config", config, "--prefix", work / "first"); moved = work / "moved"; (work / "first").rename(moved)
        lib = {k: next(moved.rglob(f"libcuda_emulator_{k}.a")) for k in ("sim", "races")}; common = [cxx, "-std=c++17", "-w", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-fno-strict-aliasing", "-ffp-contract=off", "-pthread"]
        def program(name, *more, races=True, level="-O0" if config == "Debug" else "-O2", fault=None):
            inside, first, out = moved / "include/cuda-emulator", [], work / f"p{abs(hash(name))}"; out.mkdir()
            if fault:  # in a copy of the core, whose scheduler and race check go in front of those of the library
                file, old, new = fault; inside = out / "emu"; shutil.copytree(ROOT / "emu", inside); text = (inside / file).read_text()
                if text.count(old) != 1: raise SystemExit(f"{name}: {text.count(old)} places for a fault")
                (inside / file).write_text(text.replace(old, new))
                for s in ("cuda_emu", "shared_races"): run(*common, "-O0", f"-I{inside}", f"-I{inside}/include", "-c", inside / f"{s}.cpp", "-o", out / f"{s}.o"); first.append(out / f"{s}.o")
            check = ["-DCUDA_EMU_SHARED_RACES", "-fsanitize=thread", "--param=tsan-distinguish-volatile=1", "-fno-lto", "-fno-builtin-memcpy", "-fno-builtin-memmove", "-fno-builtin-memset"] if races else []
            flags = [*common, level, f"-I{inside}", f"-I{inside}/include", "-DCUDA_EMU_ENABLE_MEMCPY_ASYNC", *check, *more]
            run(*flags, "-include", "nvcc.h", "-DCUDA_EMULATOR_TRANSLATE_PTX", "-x", "c++", "-E", "-P", HERE / "main.cu", "-o", out / "raw.ii"); run(sys.executable, "-IB", TOOL, out / "raw.ii", "-o", out / "main.ii", "--strict")
            run(*flags, "-c", out / "main.ii", "-o", out / "main.o"); run(*common, out / "main.o", *first, "-Wl,--start-group", *([lib["races"]] if races else []), lib["sim"], "-Wl,--end-group", "-o", out / "program"); return out / "program"
        def go(path, form, early, order="ascending"):
            p = subprocess.run([path, str(form), str(early)], capture_output=True, timeout=100, env={**os.environ, "CUDA_EMU_WARP_ORDER": order}, preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, (0, resource.getrlimit(resource.RLIMIT_CORE)[1]))); return p.returncode, p.stdout, p.stderr.decode()
        def judge(path, races=True, memory="a __shared__ variable"):
            wrong = []; seen = 0; rows = 0
            if "variable" in memory: rows = next(int(a, 16) for a, n in re.findall(r"^([0-9a-f]+) [bBdD] (.*)$", run("nm", "-C", path), re.M) if n.endswith("::rows"))
            def note(ok, what, got): nonlocal seen; seen += 1; wrong.extend([] if ok else [f"{what}: {got[0]} {got[2].strip()[:200]}"])
            for form, name in enumerate(FORMS):
                for order in ORDERS: got = go(path, form, 0, order); note(got == (0, want[1024 * form:1024 * form + 1024], ""), f"{name}, {order}", got)
                if not races: continue
                got = go(path, form, 1); at, n = rows + 16 * LANE + (6 if form == 2 else 4), (2, 2) if form == 2 else (4, 16)
                if form in (4, 5): kind = "ldmatrix" if form == 4 else "(read|write)"; text = rf"cuda_emu: a data race in {memory} at byte (\d+): no barrier orders this .*{kind}.* by thread \d+ \(block 0\.0\.0\) \(block 0\.0\.0, .*\)\n"
                else: text = rf"cuda_emu: the read \(code 0x[0-9a-f]+\) by thread {LANE} was of the destination of a cp\.async in flight, in {memory} at byte {at}: {n[0]} of its {n[1]} bytes, group 0 of thread {LANE} \(block 0\.0\.0, thread \d+, .*\)\n"
                m = re.fullmatch(text, got[2]); note(got[0] == -signal.SIGABRT and not got[1] and m and (form not in (4, 5) or rows <= int(m[1]) < rows + 1024), f"{name}, too early", got)
            got = go(path, 0, 2); note(got[0] == -signal.SIGABRT and re.fullmatch(OUTSIDE, got[2]), "into global memory", got); return wrong, seen
        jobs = {"with the race check": pool.submit(program, "races"), "at the other level": pool.submit(program, "other", level="-O2" if config == "Debug" else "-O0"), "without the race check": pool.submit(program, "plain", races=False), "in the memory of the launch": pool.submit(program, "launch", "-DLAUNCH_MEMORY")}
        faults = {n: pool.submit(program, n, fault=f, level="-O0") for n, f in FAULTS.items()}; jobs = {n: j.result() for n, j in jobs.items()}; faults = {n: j.result() for n, j in faults.items()}
        for n, r in {n: pool.submit(judge, p, "without" not in n, "shared memory" if "launch" in n else "a __shared__ variable") for n, p in jobs.items()}.items(): wrong, seen = r.result(); say(n, not wrong, f"{seen - len(wrong)} of {seen} runs, each with its exact end{', first ' + wrong[0] if wrong else ''}")
        for n, r in {n: pool.submit(judge, p) for n, p in faults.items()}.items(): wrong, seen = r.result(); say(f"fault, {n}", bool(wrong), f"{len(wrong)} of {seen} runs unlike, first {wrong[0]}" if wrong else "not noticed")
    print(len(bad), "not as expected"); sys.exit(bool(bad))


if __name__ == "__main__": main()
