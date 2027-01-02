fixture_tests(NAMES driver_mempool_access_installed)
add_test(NAME driver_mempool_access_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_mempool_access/check.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}")
set_tests_properties(driver_mempool_access_installed PROPERTIES TIMEOUT 120)
