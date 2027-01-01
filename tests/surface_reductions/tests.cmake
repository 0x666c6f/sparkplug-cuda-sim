fixture_tests(NAMES surface_reduce_add_u32_installed surface_reduce_add_s32_installed surface_reduce_add_u64_installed surface_reduce_min_u32_installed surface_reduce_min_s32_installed surface_reduce_min_u64_installed surface_reduce_min_s64_installed surface_reduce_max_u32_installed surface_reduce_max_s32_installed surface_reduce_max_u64_installed surface_reduce_max_s64_installed surface_reduce_and_b32_installed surface_reduce_or_b32_installed)
add_test(NAME surface_reduce_add_u32_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_reductions/check.py" add_u32 "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
add_test(NAME surface_reduce_add_s32_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_reductions/check.py" add_s32 "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
add_test(NAME surface_reduce_add_u64_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_reductions/check.py" add_u64 "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
add_test(NAME surface_reduce_min_u32_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_reductions/check.py" min_u32 "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
add_test(NAME surface_reduce_min_s32_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_reductions/check.py" min_s32 "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
add_test(NAME surface_reduce_min_u64_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_reductions/check.py" min_u64 "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
add_test(NAME surface_reduce_min_s64_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_reductions/check.py" min_s64 "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
add_test(NAME surface_reduce_max_u32_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_reductions/check.py" max_u32 "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
add_test(NAME surface_reduce_max_s32_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_reductions/check.py" max_s32 "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
add_test(NAME surface_reduce_max_u64_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_reductions/check.py" max_u64 "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
add_test(NAME surface_reduce_max_s64_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_reductions/check.py" max_s64 "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
add_test(NAME surface_reduce_and_b32_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_reductions/check.py" and_b32 "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
add_test(NAME surface_reduce_or_b32_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_reductions/check.py" or_b32 "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(surface_reduce_add_u32_installed surface_reduce_add_s32_installed surface_reduce_add_u64_installed surface_reduce_min_u32_installed surface_reduce_min_s32_installed surface_reduce_min_u64_installed surface_reduce_min_s64_installed surface_reduce_max_u32_installed surface_reduce_max_s32_installed surface_reduce_max_u64_installed surface_reduce_max_s64_installed surface_reduce_and_b32_installed surface_reduce_or_b32_installed PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
