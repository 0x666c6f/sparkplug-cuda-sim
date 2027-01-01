fixture_tests(NAMES cluster_multicast_bounds cluster_multicast_bounds_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_executable(cluster_multicast_bounds tests/cluster_multicast_bounds/check.cpp)
target_link_libraries(cluster_multicast_bounds PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME cluster_multicast_bounds COMMAND cluster_multicast_bounds)
add_test(NAME cluster_multicast_bounds_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_multicast_bounds/installed.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(cluster_multicast_bounds cluster_multicast_bounds_installed
  PROPERTIES LABELS standalone_fixture TIMEOUT 90)
