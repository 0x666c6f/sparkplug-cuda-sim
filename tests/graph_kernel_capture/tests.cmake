# Kernel launches into a captured graph on the installed runtime against GPU gate 3073 (README.md).
fixture_tests(NAMES graph_kernel_capture_installed)
add_test(NAME graph_kernel_capture_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/graph_kernel_capture/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(graph_kernel_capture_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180)
