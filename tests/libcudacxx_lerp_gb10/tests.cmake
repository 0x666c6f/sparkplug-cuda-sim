fixture_tests(NAMES libcudacxx_lerp_gb10 libcudacxx_lerp_gb10_installed NEEDS CUDA_EMULATOR_LIBCUDACXX)
# cuda::std::lerp of float, double, __half and __nv_bfloat16 against GB10 at nvcc -O0 and -O3; it builds its own programs with g++, four at a time.
add_test(NAME libcudacxx_lerp_gb10 COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_lerp_gb10/check.py"
  "${CMAKE_CXX_COMPILER}" "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME libcudacxx_lerp_gb10_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_lerp_gb10/check.py"
  "${CMAKE_CXX_COMPILER}" "${CUDA_EMULATOR_LIBCUDACXX}" "${CMAKE_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(libcudacxx_lerp_gb10 libcudacxx_lerp_gb10_installed PROPERTIES TIMEOUT 300 PROCESSORS 4)
