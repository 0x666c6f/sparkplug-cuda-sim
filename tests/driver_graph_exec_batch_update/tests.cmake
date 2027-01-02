fixture_tests(NAMES driver_graph_exec_batch_update_installed)
add_test(NAME driver_graph_exec_batch_update_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_graph_exec_batch_update/check.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}")
set_tests_properties(driver_graph_exec_batch_update_installed PROPERTIES TIMEOUT 120)
