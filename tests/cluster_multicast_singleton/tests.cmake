fixture_tests(NAMES cluster_multicast_singleton cluster_multicast_singleton_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_executable(cluster_multicast_singleton tests/cluster_multicast_singleton/check.cpp)
target_link_libraries(cluster_multicast_singleton PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME cluster_multicast_singleton COMMAND cluster_multicast_singleton
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_multicast_singleton/gb10-4032.txt")
add_test(NAME cluster_multicast_singleton_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_multicast_singleton/installed.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(cluster_multicast_singleton cluster_multicast_singleton_installed
  PROPERTIES LABELS standalone_fixture TIMEOUT 90)
