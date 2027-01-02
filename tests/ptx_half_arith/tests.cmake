fixture_tests(NAMES inline_ptx_half_arith_f16 inline_ptx_half_arith_f16x2 inline_ptx_half_arith_bf16 inline_ptx_half_arith_fma_f16 inline_ptx_half_arith_fma_bf16)
add_test(NAME inline_ptx_half_arith_f16 COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_half_arith/check.py" f16
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
add_test(NAME inline_ptx_half_arith_f16x2 COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_half_arith/check.py" f16x2
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
add_test(NAME inline_ptx_half_arith_bf16 COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_half_arith/check.py" bf16
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
add_test(NAME inline_ptx_half_arith_fma_f16 COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_half_arith/check.py" fma_f16
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
add_test(NAME inline_ptx_half_arith_fma_bf16 COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_half_arith/check.py" fma_bf16
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
set_tests_properties(inline_ptx_half_arith_f16 inline_ptx_half_arith_f16x2 inline_ptx_half_arith_bf16 inline_ptx_half_arith_fma_f16
  inline_ptx_half_arith_fma_bf16 PROPERTIES TIMEOUT 300)
