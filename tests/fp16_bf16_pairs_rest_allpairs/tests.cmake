fixture_tests(NAMES fp16_bf16_pairs_rest_allpairs fp16_bf16_pairs_rest_allpairs_installed NEEDS CUDA_EMULATOR_FIXTURES)
# __hadd and the x2 _rn and _sat forms of __half and __nv_bfloat16 (26 results) against GB10: 108 rows per type of all 65,536 second words and
# four controls; the twin runs the control rows and the controls from the moved package. The subset and all pairs are opt-in (README.md).
# TIMEOUT: 3x the time on 4 cores.
add_test(NAME fp16_bf16_pairs_rest_allpairs COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp16_bf16_pairs_rest_allpairs/check.py" ctest "${CMAKE_CXX_COMPILER}")
add_test(NAME fp16_bf16_pairs_rest_allpairs_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp16_bf16_pairs_rest_allpairs/check.py" installed
  "${CMAKE_CXX_COMPILER}" "${CMAKE_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(fp16_bf16_pairs_rest_allpairs PROPERTIES TIMEOUT 55 PROCESSORS 4)
set_tests_properties(fp16_bf16_pairs_rest_allpairs_installed PROPERTIES TIMEOUT 40 PROCESSORS 4)
