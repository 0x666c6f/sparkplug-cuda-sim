# Needs libcu++ in CUDA_EMULATOR_LIBCUDACXX: a toolkit's include/cccl, or, with CUDA_EMULATOR_FIXTURES, the archive in tests/cccl_headers, as in hosted CI.
fixture_tests(NAMES libcudacxx_barrier_inventory libcudacxx_barrier_inventory_installed NEEDS CUDA_EMULATOR_LIBCUDACXX)
add_test(NAME libcudacxx_barrier_inventory COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_barrier_inventory/check.py" "${CMAKE_CXX_COMPILER}" "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME libcudacxx_barrier_inventory_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_barrier_inventory/check.py" --installed "${CMAKE_CXX_COMPILER}" "${CMAKE_BINARY_DIR}" "$<CONFIG>" "${CUDA_EMULATOR_LIBCUDACXX}")
set_tests_properties(libcudacxx_barrier_inventory libcudacxx_barrier_inventory_installed PROPERTIES TIMEOUT 300 PROCESSORS 2)
