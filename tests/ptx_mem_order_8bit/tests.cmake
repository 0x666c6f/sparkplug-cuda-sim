fixture_tests(NAMES inline_ptx_mem_order_8bit inline_ptx_mem_order_8bit_spin inline_ptx_mem_order_8bit_hinted inline_ptx_mem_order_8bit_faults)
add_test(NAME inline_ptx_mem_order_8bit COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_mem_order_8bit/check.py" replay
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
add_test(NAME inline_ptx_mem_order_8bit_spin COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_mem_order_8bit/check.py" spin
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
add_test(NAME inline_ptx_mem_order_8bit_hinted COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_mem_order_8bit/check.py" hinted
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
add_test(NAME inline_ptx_mem_order_8bit_faults COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_mem_order_8bit/check.py" faults
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
set_tests_properties(inline_ptx_mem_order_8bit inline_ptx_mem_order_8bit_spin PROPERTIES TIMEOUT 300)
set_tests_properties(inline_ptx_mem_order_8bit_hinted PROPERTIES TIMEOUT 120)
set_tests_properties(inline_ptx_mem_order_8bit_faults PROPERTIES TIMEOUT 900 PROCESSORS 2)
