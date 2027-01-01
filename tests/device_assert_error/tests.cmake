# Device assertions print the GB10 diagnostic and leave sticky cudaErrorAssert.
fixture_tests(NAMES device_assert_error_replay device_assert_error_faults device_assert_error_installed NEEDS CUDA_EMULATOR_FIXTURES)
set(device_assert_error_check python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/device_assert_error/check.py")
add_test(NAME device_assert_error_replay COMMAND ${device_assert_error_check} replay "${CMAKE_CURRENT_SOURCE_DIR}/tests/device_assert_error" "${CMAKE_CXX_COMPILER}" "$<TARGET_FILE:cuda_emulator_sim>")
add_test(NAME device_assert_error_faults COMMAND ${device_assert_error_check} faults "${CMAKE_CURRENT_SOURCE_DIR}/tests/device_assert_error" "${CMAKE_CXX_COMPILER}" "$<TARGET_FILE:cuda_emulator_sim>")
add_test(NAME device_assert_error_installed COMMAND ${device_assert_error_check} installed "${CMAKE_CURRENT_SOURCE_DIR}/tests/device_assert_error" "${CMAKE_CXX_COMPILER}" "${CMAKE_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(device_assert_error_replay device_assert_error_faults device_assert_error_installed PROPERTIES LABELS standalone_fixture TIMEOUT 300 PROCESSORS 2)
