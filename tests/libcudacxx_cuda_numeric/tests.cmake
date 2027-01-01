# Needs libcu++ in CUDA_EMULATOR_LIBCUDACXX: a toolkit's include/cccl, or, with CUDA_EMULATOR_FIXTURES, the archive in tests/cccl_headers, as in hosted CI.
fixture_tests(NAMES libcudacxx_cuda_numeric_replay libcudacxx_cuda_numeric_faults libcudacxx_cuda_numeric_installed NEEDS CUDA_EMULATOR_LIBCUDACXX)
set(libcudacxx_cuda_numeric_check python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_replay.py")
add_test(NAME libcudacxx_cuda_numeric_replay COMMAND ${libcudacxx_cuda_numeric_check} replay "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_cuda_numeric" numeric.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME libcudacxx_cuda_numeric_faults COMMAND ${libcudacxx_cuda_numeric_check} faults "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_cuda_numeric" numeric.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}" FAULT_STRICT)
add_test(NAME libcudacxx_cuda_numeric_installed COMMAND ${libcudacxx_cuda_numeric_check} installed "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_cuda_numeric" numeric.cu "${CMAKE_CXX_COMPILER}" 1 "${CMAKE_BINARY_DIR}" "$<CONFIG>" "${CUDA_EMULATOR_LIBCUDACXX}")
set_tests_properties(libcudacxx_cuda_numeric_replay libcudacxx_cuda_numeric_faults libcudacxx_cuda_numeric_installed PROPERTIES TIMEOUT 300 PROCESSORS 2)
