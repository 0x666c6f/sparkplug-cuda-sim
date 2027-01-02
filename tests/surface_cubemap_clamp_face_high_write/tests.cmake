fixture_tests(NAMES surface_cubemap_clamp_face_high_write_installed)
add_test(NAME surface_cubemap_clamp_face_high_write_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_cubemap_clamp_face_high_write/check.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(surface_cubemap_clamp_face_high_write_installed PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
