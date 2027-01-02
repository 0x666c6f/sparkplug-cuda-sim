fixture_tests(NAMES driver_atomic_capabilities_installed)
add_test(NAME driver_atomic_capabilities_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_atomic_capabilities/check.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}")
set_tests_properties(driver_atomic_capabilities_installed PROPERTIES TIMEOUT 120)
