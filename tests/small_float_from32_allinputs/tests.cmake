fixture_tests(NAMES small_float_from32_allinputs small_float_from32_allinputs_installed NEEDS CUDA_EMULATOR_FIXTURES)
# FP32 to CUDA's FP8, FP6, FP4, E8M0 and UE5M3 in every mode, scalar and float2 (64 results), against GB10: about 110 rows of all 65,536 low
# halves and four controls; the twin runs the control rows and the controls from the moved package. The subset and all 2^32 words are opt-in
# (README.md). TIMEOUT: 3x the time on 4 cores.
add_test(NAME small_float_from32_allinputs COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/small_float_from32_allinputs/check.py" ctest "${CMAKE_CXX_COMPILER}")
add_test(NAME small_float_from32_allinputs_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/small_float_from32_allinputs/check.py" installed
  "${CMAKE_CXX_COMPILER}" "${CMAKE_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(small_float_from32_allinputs PROPERTIES TIMEOUT 50 PROCESSORS 4)
set_tests_properties(small_float_from32_allinputs_installed PROPERTIES TIMEOUT 45 PROCESSORS 4)
