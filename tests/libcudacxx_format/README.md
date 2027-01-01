# cuda/std/format (CUDA 13.5 `<cuda/std/__format_>`)

Isolated CPU compile probes and exact output fixtures for CUDA 13.5's libcu++ formatting subset.

## What CUDA 13.5 actually exposes

Measured against `/usr/local/cuda-13.5/include/cccl` and `/usr/local/cuda-13.5/bin/nvcc -std=c++17 -arch=sm_121a`:

- **Header:** CUDA 13.5 does **not** ship public `<cuda/std/format>`, `<cuda/format>`, or `<cuda/std/print>` yet. The implementation lives in internal `<cuda/std/__format_>`.
- **Confirmed supported APIs (compile on both `nvcc 13.5 -std=c++17 -arch=sm_121a` and `g++ -std=c++17`):**
  - `cuda::std::format_to`, `cuda::std::format_to_n` (`format_to_n_result`), `cuda::std::formatted_size`, `cuda::std::vformat_to`, `cuda::std::make_format_args`, `cuda::std::dynamic_format`
  - Built-in formatters: integers (`d`, `x`, `X`, `b`, `o`, `#`, `+`, width/fill/align/zero-pad, positional args, escaped braces), `bool`, `char`, `const char*` / `cuda::std::string_view`, pointers (`void*`, `nullptr_t`), and custom `cuda::std::formatter<T>`.

## Fixtures

```sh
cmake -S . -B build -DCUDA_EMULATOR_LIBCUDACXX=/usr/local/cuda-13.5/include/cccl && cmake --build build --target libcudacxx_format
ctest --test-dir build -R '^libcudacxx_format' --output-on-failure --no-tests=error
```

- `libcudacxx_format`: runs exact output and guard-byte checks across 4 warp orders (`legacy`, `ascending`, `descending`, `interleaved:3`).
- `libcudacxx_format_refused`: verifies 7 absent/unsupported forms fail to compile (`<cuda/std/format>`, `<cuda/format>`, `<cuda/std/print>`, `cuda::std::format`, `cuda::std::vformat`, `cuda::std::runtime_format`, and an unformattable user struct).
- `libcudacxx_format_fault`: compiles with `-DCUDA_EMU_FORMAT_FAULT_OUTPUT` and verifies the fixture catches the output mismatch.
- `libcudacxx_format_installed`: installs `cuda_emulator` into a clean temporary prefix, runs `tools/check_core.py --package`, builds a standalone `find_package(cuda_emulator REQUIRED CONFIG)` consumer without linking the source tree, verifies exact outputs across 4 warp schedules, replays all 8 compile probes against the installed prefix (the valid baseline must compile and each of the 7 absent or unsupported forms must fail with its own diagnostic, so a broken prefix cannot pass; a missing-prefix control is caught), rejects any source-tree `emu/` header in the baseline's `-MD` dependencies (a source-tree control is caught), and catches the faulty-format control. `libcudacxx_format_refused` also checks each diagnostic.

## Unsupported APIs and CUDA 13.5 gaps

| Item | Status in CUDA 13.5 |
|---|---|
| Public `<cuda/std/format>`, `<cuda/format>`, `<cuda/std/print>` | **Absent** — only internal `<cuda/std/__format_>` is shipped. |
| `cuda::std::format(...)` and `cuda::std::vformat(...)` | **Absent** — no `cuda::std::string` return type; buffer-oriented `format_to` / `format_to_n` / `vformat_to` / `formatted_size` only. |
| `cuda::std::runtime_format(...)` (C++26 name) | **Absent** — CUDA 13.5 ships `cuda::std::dynamic_format(...)` instead. |
| `formatter<float/double/long double>` | **Unimplemented stub in CUDA 13.5** — `formatters/fp.h` contains `_CCCL_ASSERT(false, "formatter</*floating-point-type*/>::format() is not implemented")` and emits zero bytes when assertions are off. |
| Locale overloads and `L` format specifier | **Absent** — no `<locale>` support in device formatting. |
| Range formatting (`range_formatter`) | **Absent** — not shipped in CUDA 13.5. |
| `nvcc 13.5 -std=c++20` with host libstdc++ 13 | **Fails to compile** — `/usr/include/c++/13/format` hits a `consteval` `_Buf_sink` error under `nvcc 13.5 -std=c++20`; `-std=c++17` compiles cleanly. |

## Standalone `main` dependency (pinned, independent of `#220`)

`<cuda/std/__format_>` compiles and passes all exact-output, absent-header, unsupported FP-formatter, and faulty-format checks on current `main` without `#220` when `-DCCCL_DISABLE_FP16_SUPPORT` is pinned (required because `emu/include/cuda_runtime_api.h` defines `CUDART_VERSION 13050`, enabling CCCL's extended FP16/BF16/FP8/FP6 probes in `<cuda/std/__cccl/extended_data_types.h>`).
