fixture_tests(NAMES cluster_dsmem_1x1x4_zroute_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME cluster_dsmem_1x1x4_zroute_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_1x1x4_zroute_installed/installed.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(cluster_dsmem_1x1x4_zroute_installed PROPERTIES LABELS standalone_fixture TIMEOUT 300)
