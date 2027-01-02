fixture_tests(NAMES driver_graph_node_removal_context_installed)
add_test(NAME driver_graph_node_removal_context_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_graph_node_removal_context/check.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}")
set_tests_properties(driver_graph_node_removal_context_installed PROPERTIES TIMEOUT 120)
