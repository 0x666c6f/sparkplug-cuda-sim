# Runtime device management on the installed runtime against GB10 gates 2405 and 2410: one test for each part of the records.
fixture_tests(NAMES device_ordinal_edges_installed device_limit_defaults_installed device_limit_roundtrip_installed device_cache_config_installed device_reset_installed device_priority_range_nulls_installed device_limit_bounds_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME device_ordinal_edges_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/device_management_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" ordinals)
add_test(NAME device_limit_defaults_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/device_management_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" defaults)
add_test(NAME device_limit_roundtrip_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/device_management_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" roundtrip)
add_test(NAME device_cache_config_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/device_management_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" cache)
add_test(NAME device_reset_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/device_management_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" reset)
add_test(NAME device_priority_range_nulls_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/device_management_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" priority)
add_test(NAME device_limit_bounds_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/device_management_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" bounds)
set_tests_properties(device_ordinal_edges_installed device_limit_defaults_installed device_limit_roundtrip_installed device_cache_config_installed device_reset_installed device_priority_range_nulls_installed device_limit_bounds_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
