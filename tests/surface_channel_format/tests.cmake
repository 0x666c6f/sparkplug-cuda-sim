fixture_tests(NAMES surface_channel_format_accepted_installed surface_channel_format_rejected_installed surface_channel_format_legacy_installed)
add_test(NAME surface_channel_format_accepted_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_channel_format/check.py" accepted "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
add_test(NAME surface_channel_format_rejected_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_channel_format/check.py" rejected "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
add_test(NAME surface_channel_format_legacy_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_channel_format/check.py" legacy "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(surface_channel_format_accepted_installed surface_channel_format_rejected_installed surface_channel_format_legacy_installed PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
