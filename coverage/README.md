# Coverage of CUDA 13.5.1

`python3 tools/coverage.py --write` measures this tree and writes [evidence.tsv](evidence.tsv) and the table in the
[README](../README.md#coverage-of-cuda-1351). `--check` fails if either is not what the tree gives, and is part of
`tests/test_tools.py`. Both need g++ and CMake, and take some seconds: the tree is configured once (Release, `CUDA_EMULATOR_FIXTURES=ON`) to read which tests CTest really has. Nobody edits the table or `evidence.tsv` by hand.

## The columns

| Column | What it takes |
|---|---|
| Compiles | A line of C++ with CUDA's types compiles against the emulator, with all of its headers and opt-in switches. A name counts if one of its overloads compiles. It says nothing about what a call does |
| Exercised | It also is used by a test that CTest runs: a registered test whose command, working folder, or the sources of the executable it starts lie in the folder. A word in a CMake file, or an executable that no test runs, is no test. For functions the name in the code of the test is enough. For classes, WMMA, Cooperative Groups and pipelines, whose names are common words, a file in [claims](claims) has to list it |
| Equal to a GB10 | It also belongs to answers that were recorded on a GB10 and that a registered test compares: a line of `golden*.txt` or `gb10*.txt` with its name and a digest, or the answers of a claim, each only through the tests that [bindings.tsv](bindings.tsv) names and that are still registered and still run its folder; or a program `gb10_parity_*` that a registered test runs. It holds for the inputs of that test |

A denominator is what CUDA's own headers declare, or a list of the statements that `ptxas` takes. The rows count different
things, so there is no total. Where nobody has a full list, as for the whole PTX instruction set, the table says unknown.

- FP64 functions of `<math.h>` count as absent: they go to the C library of the host, which is no evidence for a GPU.
- [limits.tsv](limits.tsv) has the functions that the driver of the test machine does not have. They never count as equal.
- For libcu++ only the headers are counted, not what is in them.

## The files

| File | What it is |
|---|---|
| `inventory.tsv` | One line per declaration of CUDA: family, name, declaration, header, and the line or type that is compiled |
| `toolkit.json` | The version of the toolkit and the SHA-256 of each header that was read |
| `libcudacxx.tsv` | Which headers of libcu++ compile, a record from a machine with the toolkit. `--check` cannot measure it again |
| `evidence.tsv` | Written by the tool. One line per entry: family, entry, overloads that compile, a test that uses it, a test that compares it with a GB10 or the reason why none can |
| `claims/*.txt` | Written by hand, one file per test. What a digest over a whole launch holds, where no line has the name |
| `bindings.tsv` | Measured by `python3 tools/coverage_bindings.py BUILD`: for each file of GB10 answers, the registered tests that pass as it is and fail with one digit of it changed, or `-` |

The first three change only with `python3 tools/coverage_inventory.py TOOLKIT --nvcc`, which also compiles each line against
CUDA's headers. `--check` compares names, tests and files. It cannot tell whether a claim is true: that is for the review.

## In a pull request

1. If a test compares something new with a GB10, give its golden file a line with the name and the digest, or add a file to `claims`; then measure its binding with `python3 tools/coverage_bindings.py BUILD` (a built tree) and commit `bindings.tsv`. A removed or renamed test loses the credit of what it compared.
2. Run `python3 tools/coverage.py --write` and commit what it changes. Most changes give none.
3. `tests/test_tools.py` checks the result on the last commit, also if nothing in it is about coverage.

After a merge with `main`, take neither side of the table: `--write` measures the merged tree, and resolves the
conflicts in the table and in `evidence.tsv`. Conflicts in other places have to be resolved before.
