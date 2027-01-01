# cudaDeviceProp and cudaGetDeviceProperties through cuda_runtime.h alone (-include nvcc.h), against the GB10 record of tests/device_queries.
fixture_tests(NAMES runtime_device_properties_nvcc_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME runtime_device_properties_nvcc_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/device_properties_nvcc_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(runtime_device_properties_nvcc_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
