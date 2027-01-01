# SPDX-License-Identifier: Apache-2.0
"""python3 -IB check.py CXX LIBCUDACXX [NVCC]: the declarations and overloads of cuda::barrier, cuda::std::barrier and cuda::memcpy_async
(barrier and pipeline forms, implicit and explicit completion) of CUDA 13.5 compile behind the emulator's headers and the memcpy_async
overlay of tests/libcudacxx_memcpy_async_barrier, and with nvcc for sm_121a where nvcc is found; 7 wrong uses must not compile.

python3 -IB check.py --installed CXX BUILD CONFIG LIBCUDACXX: the same from the package of BUILD, installed and moved: its
include/cuda-emulator stands for emu/. Every header that the g++ builds read has to come from the package, LIBCUDACXX, the overlay or
this folder, none from the source tree's emu/; a control build with emu/ of the source tree has to be refused by that check."""
import concurrent.futures, os, pathlib, shutil, subprocess, sys, tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE = ROOT / "emu"  # the emulator's headers: this tree's, or the package's with --installed
INSTALLED = False
OVERLAY = HERE.parent / "libcudacxx_memcpy_async_barrier" / "overlay"
FLAGS = ["-std=c++17", "-ffp-contract=off", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-DCCCL_DISABLE_FP16_SUPPORT"]


def from_tree(deps):
    """The headers of this source tree's emu/ that a g++ build read, from its -MD list."""
    text = pathlib.Path(deps).read_text().replace("\\\n", " ")
    tree = str(ROOT / "emu") + "/"
    return sorted({w for w in text.split() if os.path.normpath(w).startswith(tree)})


def compile_inventory(cxx, root, core, tmp, name):
    subprocess.run(
        [cxx, *FLAGS, "-I", str(OVERLAY), "-I", str(core), "-I", str(core / "include"), "-isystem", str(root),
         "-c", str(HERE / "inventory.cpp"), "-MD", "-MF", str(tmp / f"{name}.d"), "-o", str(tmp / f"{name}.o")],
        check=True,
    )
    return from_tree(tmp / f"{name}.d")


def inventory(cxx, root, nvcc=None):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        # 1. Verify emulator host-C++ compilation of all public implicit & explicit completion forms
        read = compile_inventory(cxx, root, CORE, tmp, "inv_cxx")
        if INSTALLED:
            if read:
                sys.exit(f"the build from the package reads headers of the source tree: {read[:3]}")
            control = compile_inventory(cxx, root, ROOT / "emu", tmp, "source_tree")
            if not control:
                sys.exit("the control with the source tree's emu/ is not seen: the check of the package's headers proves nothing")
            print(f"control refused: a build with the source tree's emu/ reads {len(control)} of its headers")

        # 2. Verify real CUDA 13.5 device compilation (sm_121a) when nvcc is available
        if nvcc is None:
            cand = pathlib.Path(root).resolve().parents[1] / "bin/nvcc"
            nvcc = str(cand) if cand.is_file() else shutil.which("nvcc")
        nvcc_status = "skipped (nvcc not found)"
        if nvcc:
            subprocess.run(
                [nvcc, "-x", "cu", "-arch=sm_121a", "-std=c++17",
                 "-c", str(HERE / "inventory.cpp"), "-o", str(tmp / "inv_nvcc.o")],
                check=True,
            )
            nvcc_status = f"passed ({nvcc}, sm_121a)"

        # 3. Negative compile probes (wrong-overload / absent-member controls)
        head = (
            '#include "cuda_builtins.h"\n'
            '#include <cuda/barrier>\n'
            '#include <cuda/pipeline>\n'
            '#include <cuda/std/chrono>\n'
            'struct Comp { void operator()() const noexcept {} };\n'
            'struct NonTrivial { NonTrivial() {} NonTrivial(const NonTrivial&) {} };\n'
            'struct G { void sync() const {} size_t size() const { return 1; } size_t thread_rank() const { return 0; } };\n'
        )
        probes = [
            ("explicit_block_no_wait_parity", "no member named 'wait_parity'",
             "void f(cuda::barrier<cuda::thread_scope_block, Comp>& b) { b.wait_parity(false); }"),
            ("explicit_block_no_try_wait_for", "no member named 'try_wait_for'",
             "void f(cuda::barrier<cuda::thread_scope_block, Comp>& b) { (void)b.try_wait_for(b.arrive(), cuda::std::chrono::nanoseconds(0)); }"),
            ("implicit_thread_no_wait_parity", "is inaccessible",
             "void f(cuda::barrier<cuda::thread_scope_thread>& b) { b.wait_parity(false); }"),
            ("implicit_thread_private_token", "inaccessible",
             "using T = cuda::barrier<cuda::thread_scope_thread>::arrival_token;"),
            ("memcpy_async_align_lt_alignof", "alignment must be at least the alignof(T)",
             "void f(uint32_t* d, const uint32_t* s, cuda::barrier<cuda::thread_scope_block>& b) { cuda::memcpy_async(G{}, d, s, cuda::aligned_size_t<2>(4), b); }"),
            ("memcpy_async_non_trivially_copyable", "memcpy_async requires a trivially copyable type",
             "void f(NonTrivial* d, const NonTrivial* s, cuda::barrier<cuda::thread_scope_block>& b) { cuda::memcpy_async(d, s, sizeof(NonTrivial), b); }"),
            ("pipeline_commit_rejects_explicit_comp", "no matching function",
             "void f(cuda::pipeline<cuda::thread_scope_thread>& p, cuda::barrier<cuda::thread_scope_block, Comp>& b) { cuda::pipeline_producer_commit(p, b); }"),
        ]

        def check_probe(item):
            name, want, body = item
            p = subprocess.run(
                [cxx, *FLAGS, "-I", str(OVERLAY), "-I", str(CORE), "-I", str(CORE / "include"), "-isystem", str(root),
                 "-c", "-x", "c++", "-", "-o", "/dev/null", *(["-MD", "-MF", str(tmp / f"{name}.d")] if INSTALLED else [])],
                input=head + body + "\n",
                env=dict(os.environ, LC_ALL="C"),
                capture_output=True,
                text=True,
            )
            if p.returncode == 0 or want not in p.stderr:
                return f"{name}: expected failure containing {want!r}, got rc={p.returncode}\n{p.stderr[:1200]}"
            if INSTALLED and (tmp / f"{name}.d").exists() and from_tree(tmp / f"{name}.d"):
                return f"{name}: reads headers of the source tree"
            return None

        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            bad = [b for b in pool.map(check_probe, probes) if b]
        if bad:
            sys.exit("\n".join(bad))
        print(f"inventory: g++ emulator passed, nvcc {nvcc_status}, {len(probes)}/{len(probes)} negative controls caught")


def installed(cxx, build_dir, config, root):
    global CORE, INSTALLED
    with tempfile.TemporaryDirectory(prefix="barrier-inventory-package-") as work:
        work = pathlib.Path(work)
        subprocess.run(["cmake", "--install", build_dir, "--config", config, "--prefix", str(work / "first")], stdout=subprocess.DEVNULL, check=True)
        (work / "first").rename(work / "moved")
        CORE, INSTALLED = work / "moved/include/cuda-emulator", True
        if not (CORE / "cuda_emu.h").is_file():
            sys.exit("the package has no include/cuda-emulator/cuda_emu.h")
        inventory(cxx, root)
        print(f"from the package of a {config} build that was moved")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--installed"] and len(sys.argv) == 6:
        installed(*sys.argv[2:])
    elif len(sys.argv) in (3, 4):
        inventory(*sys.argv[1:])
    else:
        sys.exit(__doc__)
