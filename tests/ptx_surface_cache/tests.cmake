fixture_tests(NAMES inline_ptx_surface_cache_replay inline_ptx_surface_cache_gb10 inline_ptx_surface_cache_statements inline_ptx_surface_cache_orders inline_ptx_surface_cache_faults)
foreach(part replay gb10 statements orders faults) # cache operators and orders of modifiers of suld.b and sust.b against a GB10
  add_test(NAME inline_ptx_surface_cache_${part} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_surface_cache/check.py" ${part}
    "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>")
  set_tests_properties(inline_ptx_surface_cache_${part} PROPERTIES TIMEOUT 900)
endforeach()
