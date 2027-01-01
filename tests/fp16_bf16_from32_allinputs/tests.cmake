fixture_tests(NAMES fp16_bf16_from32_allinputs fp16_bf16_from32_allinputs_installed NEEDS CUDA_EMULATOR_FIXTURES)
# FP32 and 32-bit integers to __half and __nv_bfloat16 in every rounding mode (38 results) against GB10: about 115 rows per type of all 65,536 low
# halves and four controls; the twin runs the control rows and the controls from the moved package. The subset and all 2^32 words are opt-in
# (README.md). TIMEOUT: 3x the time on 4 cores.
add_test(NAME fp16_bf16_from32_allinputs COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp16_bf16_from32_allinputs/check.py" ctest "${CMAKE_CXX_COMPILER}")
add_test(NAME fp16_bf16_from32_allinputs_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp16_bf16_from32_allinputs/check.py" installed
  "${CMAKE_CXX_COMPILER}" "${CMAKE_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(fp16_bf16_from32_allinputs PROPERTIES TIMEOUT 70 PROCESSORS 4)
set_tests_properties(fp16_bf16_from32_allinputs_installed PROPERTIES TIMEOUT 45 PROCESSORS 4)
