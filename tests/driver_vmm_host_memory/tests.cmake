fixture_tests(NAMES driver_vmm_host_memory_installed)
add_test(NAME driver_vmm_host_memory_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_vmm_host_memory/check.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}")
set_tests_properties(driver_vmm_host_memory_installed PROPERTIES TIMEOUT 120)
