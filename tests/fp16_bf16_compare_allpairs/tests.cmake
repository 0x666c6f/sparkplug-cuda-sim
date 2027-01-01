fixture_tests(NAMES fp16_bf16_compare_allpairs fp16_bf16_compare_allpairs_installed NEEDS CUDA_EMULATOR_FIXTURES)
# The comparisons of __half and __nv_bfloat16 (144 results) against GB10: 108 rows per type of all 65,536 second words and four
# controls; the twin runs the control rows and the controls from the moved package. The 5,104-row subset and all pairs are opt-in (README.md).
# TIMEOUT: 3x the time on 4 cores.
add_test(NAME fp16_bf16_compare_allpairs COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp16_bf16_compare_allpairs/check.py" ctest "${CMAKE_CXX_COMPILER}")
add_test(NAME fp16_bf16_compare_allpairs_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp16_bf16_compare_allpairs/check.py" installed
  "${CMAKE_CXX_COMPILER}" "${CMAKE_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(fp16_bf16_compare_allpairs PROPERTIES TIMEOUT 75 PROCESSORS 4)
set_tests_properties(fp16_bf16_compare_allpairs_installed PROPERTIES TIMEOUT 110 PROCESSORS 4)
