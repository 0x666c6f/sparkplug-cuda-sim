# A failed assert in a CCCL kernel (cuda::launch) against GB10 gates 2403 and 2409.
fixture_tests(NAMES device_assert_error_cccl NEEDS CUDA_EMULATOR_FIXTURES CUDA_EMULATOR_LIBCUDACXX)
add_test(NAME device_assert_error_cccl COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/device_assert_error_cccl/check.py"
  "${CMAKE_CXX_COMPILER}" "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}")
set_tests_properties(device_assert_error_cccl PROPERTIES LABELS standalone_fixture TIMEOUT 300 PROCESSORS 2)
