fixture_tests(NAMES surface_access_widths_loads_installed surface_access_widths_stores_installed surface_access_widths_faults_installed)
add_test(NAME surface_access_widths_loads_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_access_widths/check.py" loads "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
add_test(NAME surface_access_widths_stores_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_access_widths/check.py" stores "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
add_test(NAME surface_access_widths_faults_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_access_widths/check.py" faults "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(surface_access_widths_loads_installed surface_access_widths_stores_installed surface_access_widths_faults_installed PROPERTIES TIMEOUT 300 RUN_SERIAL TRUE)
