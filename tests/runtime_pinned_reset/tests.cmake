fixture_tests(NAMES runtime_pinned_reset_installed)
add_test(NAME runtime_pinned_reset_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_pinned_reset/check.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}")
set_tests_properties(runtime_pinned_reset_installed PROPERTIES TIMEOUT 120)
