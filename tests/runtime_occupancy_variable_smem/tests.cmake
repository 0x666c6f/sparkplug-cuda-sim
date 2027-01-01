# SPDX-License-Identifier: Apache-2.0
fixture_tests(NAMES runtime_occupancy_variable_smem_installed)
add_test(NAME runtime_occupancy_variable_smem_installed
  COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed_replay.py"
  "${CMAKE_COMMAND}" "${CMAKE_CTEST_COMMAND}" "${CMAKE_CXX_COMPILER}" "${CMAKE_BINARY_DIR}" "$<CONFIG>"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_occupancy_variable_smem" --only=runtime_occupancy_variable_smem_installed)
