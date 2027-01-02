fixture_tests(NAMES driver_device_name_installed)
add_test(NAME driver_device_name_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_device_name/check.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}")
set_tests_properties(driver_device_name_installed PROPERTIES TIMEOUT 120)
