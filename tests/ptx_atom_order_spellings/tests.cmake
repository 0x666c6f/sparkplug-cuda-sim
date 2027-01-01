fixture_tests(NAMES inline_ptx_atom_order_spellings inline_ptx_atom_order_spellings_handoff inline_ptx_atom_order_spellings_faults)
add_test(NAME inline_ptx_atom_order_spellings COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_atom_order_spellings/check.py" replay
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
add_test(NAME inline_ptx_atom_order_spellings_handoff COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_atom_order_spellings/check.py" handoff
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
add_test(NAME inline_ptx_atom_order_spellings_faults COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_atom_order_spellings/check.py" faults
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
set_tests_properties(inline_ptx_atom_order_spellings inline_ptx_atom_order_spellings_handoff PROPERTIES TIMEOUT 600)
set_tests_properties(inline_ptx_atom_order_spellings_faults PROPERTIES TIMEOUT 1200 PROCESSORS 2)
