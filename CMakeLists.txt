cmake_minimum_required(VERSION 3.16)
project(cuda_emulator VERSION 0.2.0 HOMEPAGE_URL https://github.com/0x666c6f/cuda-emulator LANGUAGES CXX)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  message(FATAL_ERROR "The fiber implementation requires Linux and GNU C++.")
endif()

# cuda_emulator::sim is the library. cuda_emulator::cuda_emulator is the one to link, here and from the installed package.
add_library(cuda_emulator_sim STATIC emu/api.cpp emu/cuda_emu.cpp emu/surface.cpp emu/runtime_core.cpp emu/texture.cpp emu/cooperative_groups_fp64.cpp emu/launch_memory.cpp)
add_library(cuda_emulator::sim ALIAS cuda_emulator_sim)
add_library(cuda_emulator INTERFACE)
target_link_libraries(cuda_emulator INTERFACE cuda_emulator_sim)
add_library(cuda_emulator::cuda_emulator ALIAS cuda_emulator)
target_link_libraries(cuda_emulator_sim PUBLIC -pthread) # blocks side by side have a host thread each
target_compile_features(cuda_emulator_sim PUBLIC cxx_std_17)
target_compile_options(cuda_emulator_sim PUBLIC
  -fno-strict-aliasing
  -U_FORTIFY_SOURCE
  -fno-extern-tls-init
  -ffp-contract=off
)
target_sources(cuda_emulator_sim PRIVATE emu/mma_sync.cpp)
target_sources(cuda_emulator_sim PRIVATE emu/function_parameters.cpp)
target_sources(cuda_emulator_sim PRIVATE emu/block_occupancy.cpp)
target_sources(cuda_emulator_sim PRIVATE emu/device_runtime.cpp)
target_sources(cuda_emulator_sim PRIVATE emu/last_error.cpp emu/device_queries.cpp)
# Opt-in: who links this one gets the race check for shared and registered global memory (docs/CUDA_SCOPE.md). It replaces memcpy, memmove and
# memset in the program, so it is no part of the library above.
add_library(cuda_emulator_races STATIC emu/shared_races.cpp)
add_library(cuda_emulator::races ALIAS cuda_emulator_races)
target_link_libraries(cuda_emulator_races PUBLIC cuda_emulator_sim)
target_compile_options(cuda_emulator_races
  PUBLIC -fno-lto # with it the compiler leaves its calls to the link, which makes none
  PRIVATE -fno-sanitize=thread $<$<CONFIG:Debug>:-O1> # it runs at each access of a kernel, and without this most of the time of a Debug test is spent there
  INTERFACE -fsanitize=thread --param=tsan-distinguish-volatile=1 -fno-builtin-memcpy -fno-builtin-memmove -fno-builtin-memset)
target_compile_definitions(cuda_emulator_races INTERFACE CUDA_EMU_SHARED_RACES)

include(GNUInstallDirs)
set(package_include "${CMAKE_INSTALL_INCLUDEDIR}/cuda-emulator")
target_include_directories(cuda_emulator_sim PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/emu>"
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/emu/include>"
  "$<INSTALL_INTERFACE:${package_include}>"
  "$<INSTALL_INTERFACE:${package_include}/include>"
)

# Standalone opt-in device error-text support for synchronous emulator lanes.
add_library(cuda_emulator_device_error_text STATIC emu/device_error_text.cpp)
add_library(cuda_emulator::device_error_text ALIAS cuda_emulator_device_error_text)
target_link_libraries(cuda_emulator_device_error_text PUBLIC cuda_emulator_sim)
target_link_options(cuda_emulator_device_error_text INTERFACE
  -Wl,--wrap=cudaGetErrorName,--wrap=cudaGetErrorString)
set_target_properties(cuda_emulator_device_error_text PROPERTIES EXPORT_NAME device_error_text)

# The package is the core alone: headers, archives, CMake files and licenses.
include(CMakePackageConfigHelpers)
set(package_cmake "${CMAKE_INSTALL_LIBDIR}/cmake/cuda_emulator")
set_target_properties(cuda_emulator_sim PROPERTIES EXPORT_NAME sim)
set_target_properties(cuda_emulator_races PROPERTIES EXPORT_NAME races)
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/cuda_emulator-config-version.cmake"
  COMPATIBILITY SameMinorVersion)
install(TARGETS cuda_emulator cuda_emulator_sim cuda_emulator_races cuda_emulator_device_error_text EXPORT cuda_emulator ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(EXPORT cuda_emulator NAMESPACE cuda_emulator:: FILE cuda_emulator-targets.cmake
  DESTINATION "${package_cmake}")
install(FILES cmake/cuda_emulator-config.cmake
  "${CMAKE_CURRENT_BINARY_DIR}/cuda_emulator-config-version.cmake" DESTINATION "${package_cmake}")
install(DIRECTORY emu/ DESTINATION "${package_include}" FILES_MATCHING PATTERN "*.h")
install(FILES emu/include/nv/target DESTINATION "${package_include}/include/nv")
install(FILES emu/include/cuda/ptx DESTINATION "${package_include}/include/cuda")
install(FILES LICENSE NOTICE LICENSES/BSD-3-Clause-CUTLASS.txt
  DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/cuda-emulator")

include(CTest)
if(BUILD_TESTING)
  # The test installed_runtime_stream_callback_signature runs the consumer project in tests/installed_runtime_stream_callback_signature/.
  add_library(device_error_text_seeded STATIC emu/device_error_text.cpp)
  target_link_libraries(device_error_text_seeded PUBLIC cuda_emulator::sim)
  target_link_options(device_error_text_seeded INTERFACE -Wl,--wrap=cudaGetErrorName,--wrap=cudaGetErrorString)
  target_compile_definitions(device_error_text_seeded PRIVATE SEED_WRONG_DEVICE_STRING)

  foreach(mode IN ITEMS baseline legacy per_thread wrong)
    set(probe "device_error_text_${mode}")
    add_executable(${probe} tests/device_error_text/replay.cpp)
    target_compile_options(${probe} PRIVATE -Wall -Wextra -Werror -pedantic)
    if(mode STREQUAL baseline)
      target_link_libraries(${probe} PRIVATE cuda_emulator::sim)
    elseif(mode STREQUAL wrong)
      target_link_libraries(${probe} PRIVATE device_error_text_seeded)
    else()
      target_link_libraries(${probe} PRIVATE cuda_emulator::device_error_text)
    endif()
  endforeach()
  target_compile_definitions(device_error_text_per_thread PRIVATE CUDA_API_PER_THREAD_DEFAULT_STREAM=1)
  add_test(NAME device_error_text COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/device_error_text/check.py"
    "$<TARGET_FILE:device_error_text_baseline>" "$<TARGET_FILE:device_error_text_legacy>"
    "$<TARGET_FILE:device_error_text_per_thread>" "$<TARGET_FILE:device_error_text_wrong>")

  # The test installed_driver_external_semaphore_signal_abi runs the probes in tests/installed_driver_external_semaphore_signal_abi/.
  add_executable(approx_ftz tests/approx_ftz/check.cpp)
  target_link_libraries(approx_ftz PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME approx_ftz_values COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/approx_ftz/check.py" "$<TARGET_FILE:approx_ftz>")
  add_executable(approx_replay tests/approx_ftz/replay.cpp)
  target_link_libraries(approx_replay PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME approx_ftz_replay COMMAND approx_replay)
  set_tests_properties(approx_ftz_values approx_ftz_replay PROPERTIES TIMEOUT 90)

  # Visit every input encoding even in Debug builds.
  add_executable(approx_gb10 tests/approx_ftz/gb10.cpp)
  target_link_libraries(approx_gb10 PRIVATE cuda_emulator::cuda_emulator)
  target_compile_options(approx_gb10 PRIVATE -O3)
  add_test(NAME approx_ftz_gb10 COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/approx_ftz/gb10.py" "$<TARGET_FILE:approx_gb10>")
  set_tests_properties(approx_ftz_gb10 PROPERTIES TIMEOUT 240)

  add_executable(gb10_cycles tests/cycles/check.cpp)
  target_link_libraries(gb10_cycles PRIVATE cuda_emulator::cuda_emulator)
  target_compile_options(gb10_cycles PRIVATE -O3)
  add_test(NAME gb10_cycles COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/cycles/check.py" "$<TARGET_FILE:gb10_cycles>")
  set_tests_properties(gb10_cycles PROPERTIES TIMEOUT 240)

  foreach(part IN ITEMS finite pairs expand narrow specials)
    add_executable(small_${part} tests/small_float/${part}.cpp)
    target_link_libraries(small_${part} PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME small_${part} COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/small_float/check.py" ${part} "$<TARGET_FILE:small_${part}>")
    set_tests_properties(small_${part} PROPERTIES TIMEOUT 90)
  endforeach()
  # This exhaustive sweep alone makes over two billion conversion calls.
  # Keep the regular conversion probes at the selected build optimization.
  target_compile_options(small_specials PRIVATE $<$<CONFIG:Debug>:-O2>)

  add_test(NAME small_float_nan_conversions_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/small_float_nan_conversions_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(small_float_nan_conversions_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_test(NAME e4m3x2_cross_tu_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/e4m3x2_cross_tu_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(e4m3x2_cross_tu_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_executable(fp8_e8m0_scalar tests/fp8_e8m0_scalar/scalar.cpp)
  target_link_libraries(fp8_e8m0_scalar PRIVATE cuda_emulator::cuda_emulator)
  add_executable(fp8_e8m0_scalar_specials tests/fp8_e8m0_scalar/specials.cpp)
  target_link_libraries(fp8_e8m0_scalar_specials PRIVATE cuda_emulator::cuda_emulator)
  target_compile_options(fp8_e8m0_scalar_specials PRIVATE $<$<CONFIG:Debug>:-O2>)
  add_test(NAME fp8_e8m0_scalar COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp8_e8m0_scalar/check.py" "$<TARGET_FILE:fp8_e8m0_scalar>" "$<TARGET_FILE:fp8_e8m0_scalar_specials>"
    "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_SOURCE_DIR}/emu")
  set_tests_properties(fp8_e8m0_scalar PROPERTIES TIMEOUT 90)

  add_test(NAME fp8_e8m0_scalar_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp8_e8m0_scalar_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(fp8_e8m0_scalar_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_test(NAME e8m0_scalar_boundaries_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/e8m0_scalar_boundaries_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(e8m0_scalar_boundaries_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_executable(fp8_ue5m3_scalar tests/fp8_ue5m3_scalar/scalar.cpp)
  target_link_libraries(fp8_ue5m3_scalar PRIVATE cuda_emulator::cuda_emulator)
  add_executable(fp8_ue5m3_scalar_specials tests/fp8_ue5m3_scalar/specials.cpp)
  target_link_libraries(fp8_ue5m3_scalar_specials PRIVATE cuda_emulator::cuda_emulator)
  target_compile_options(fp8_ue5m3_scalar_specials PRIVATE $<$<CONFIG:Debug>:-O2>)
  add_test(NAME fp8_ue5m3_scalar COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp8_ue5m3_scalar/check.py" "$<TARGET_FILE:fp8_ue5m3_scalar>" "$<TARGET_FILE:fp8_ue5m3_scalar_specials>"
    "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_SOURCE_DIR}/emu")
  set_tests_properties(fp8_ue5m3_scalar PROPERTIES TIMEOUT 90)

  add_test(NAME fp8_ue5m3_scalar_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp8_ue5m3_scalar/check.py" --installed
    "${CMAKE_CXX_COMPILER}" "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(fp8_ue5m3_scalar_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_test(NAME ue5m3_scalar_boundaries_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/ue5m3_scalar_boundaries_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(ue5m3_scalar_boundaries_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_test(NAME fp16x2_negation_zero_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp16x2_negation_zero_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(fp16x2_negation_zero_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_executable(e2m1x2_values tests/e2m1x2/check.cpp)
  target_link_libraries(e2m1x2_values PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME e2m1x2_values COMMAND e2m1x2_values)
  set_tests_properties(e2m1x2_values PROPERTIES TIMEOUT 20)

  add_executable(fp4_scalar tests/fp4_scalar/scalar.cpp)
  target_link_libraries(fp4_scalar PRIVATE cuda_emulator::cuda_emulator)
  add_executable(fp4_scalar_specials tests/fp4_scalar/specials.cpp)
  target_link_libraries(fp4_scalar_specials PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME fp4_scalar COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp4_scalar/check.py" "$<TARGET_FILE:fp4_scalar>" "$<TARGET_FILE:fp4_scalar_specials>"
    "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_SOURCE_DIR}/emu")
  set_tests_properties(fp4_scalar PROPERTIES TIMEOUT 90)

  add_test(NAME small_float_scalar_abi_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/small_float_scalar_abi_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(small_float_scalar_abi_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_test(NAME e3m2x2_cross_tu_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/e3m2x2_cross_tu_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(e3m2x2_cross_tu_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_executable(fp4x2_packed tests/fp4x2_packed/packed.cpp)
  target_link_libraries(fp4x2_packed PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME fp4x2_packed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp4x2_packed/check.py" "$<TARGET_FILE:fp4x2_packed>"
    "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_SOURCE_DIR}/emu")
  set_tests_properties(fp4x2_packed PROPERTIES TIMEOUT 90)

  add_executable(fp4x4_packed tests/fp4x4_packed/packed.cpp)
  target_link_libraries(fp4x4_packed PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME fp4x4_packed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp4x4_packed/check.py" "$<TARGET_FILE:fp4x4_packed>"
    "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_SOURCE_DIR}/emu")
  set_tests_properties(fp4x4_packed PROPERTIES TIMEOUT 90)

  add_test(NAME fp4x2_packed_specials_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp4x2_packed_specials_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(fp4x2_packed_specials_installed PROPERTIES TIMEOUT 180)

  add_test(NAME fp4x4_packed_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp4x4_packed_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(fp4x4_packed_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_executable(fp8_e4m3_scalar tests/fp8_e4m3_scalar/scalar.cpp)
  target_link_libraries(fp8_e4m3_scalar PRIVATE cuda_emulator::cuda_emulator)
  add_executable(fp8_e4m3_scalar_specials tests/fp8_e4m3_scalar/specials.cpp)
  target_link_libraries(fp8_e4m3_scalar_specials PRIVATE cuda_emulator::cuda_emulator)
  target_compile_options(fp8_e4m3_scalar_specials PRIVATE $<$<CONFIG:Debug>:-O2>)
  add_test(NAME fp8_e4m3_scalar COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp8_e4m3_scalar/check.py" "$<TARGET_FILE:fp8_e4m3_scalar>" "$<TARGET_FILE:fp8_e4m3_scalar_specials>"
    "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_SOURCE_DIR}/emu")
  set_tests_properties(fp8_e4m3_scalar PROPERTIES TIMEOUT 90)

  add_test(NAME fp8_e4m3_scalar_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp8_e4m3_scalar_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(fp8_e4m3_scalar_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_test(NAME e4m3_scalar_boundaries_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/e4m3_scalar_boundaries_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(e4m3_scalar_boundaries_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_executable(fp8_e5m2_scalar tests/fp8_e5m2_scalar/scalar.cpp)
  target_link_libraries(fp8_e5m2_scalar PRIVATE cuda_emulator::cuda_emulator)
  add_executable(fp8_e5m2_scalar_specials tests/fp8_e5m2_scalar/specials.cpp)
  target_link_libraries(fp8_e5m2_scalar_specials PRIVATE cuda_emulator::cuda_emulator)
  target_compile_options(fp8_e5m2_scalar_specials PRIVATE $<$<CONFIG:Debug>:-O2>)
  add_test(NAME fp8_e5m2_scalar COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp8_e5m2_scalar/check.py" "$<TARGET_FILE:fp8_e5m2_scalar>" "$<TARGET_FILE:fp8_e5m2_scalar_specials>"
    "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_SOURCE_DIR}/emu")
  set_tests_properties(fp8_e5m2_scalar PROPERTIES TIMEOUT 90)

  add_executable(fp8x2_e5m2_packed tests/fp8x2_e5m2_packed/packed.cpp)
  target_link_libraries(fp8x2_e5m2_packed PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME fp8x2_e5m2_packed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp8x2_e5m2_packed/check.py" "$<TARGET_FILE:fp8x2_e5m2_packed>"
    "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_SOURCE_DIR}/emu")
  set_tests_properties(fp8x2_e5m2_packed PROPERTIES TIMEOUT 90)

  add_executable(fp8x2_e4m3_packed tests/fp8x2_e4m3_packed/packed.cpp)
  target_link_libraries(fp8x2_e4m3_packed PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME fp8x2_e4m3_packed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp8x2_e4m3_packed/check.py" "$<TARGET_FILE:fp8x2_e4m3_packed>"
    "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_SOURCE_DIR}/emu")
  set_tests_properties(fp8x2_e4m3_packed PROPERTIES TIMEOUT 90)

  add_test(NAME fp8x2_e4m3_packed_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp8x2_e4m3_packed_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(fp8x2_e4m3_packed_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_test(NAME e4m3x2_packed_boundaries_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/e4m3x2_packed_boundaries_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(e4m3x2_packed_boundaries_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_executable(fp8x2_e8m0_packed tests/fp8x2_e8m0_packed/packed.cpp)
  target_link_libraries(fp8x2_e8m0_packed PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME fp8x2_e8m0_packed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp8x2_e8m0_packed/check.py" "$<TARGET_FILE:fp8x2_e8m0_packed>"
    "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_SOURCE_DIR}/emu")
  set_tests_properties(fp8x2_e8m0_packed PROPERTIES TIMEOUT 90)

  add_test(NAME fp8x2_e8m0_packed_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp8x2_e8m0_packed_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(fp8x2_e8m0_packed_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_test(NAME e8m0x2_packed_boundaries_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/e8m0x2_packed_boundaries_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(e8m0x2_packed_boundaries_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_executable(fp8x2_ue5m3_packed tests/fp8x2_ue5m3_packed/packed.cpp)
  target_link_libraries(fp8x2_ue5m3_packed PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME fp8x2_ue5m3_packed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp8x2_ue5m3_packed/check.py" "$<TARGET_FILE:fp8x2_ue5m3_packed>"
    "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_SOURCE_DIR}/emu")
  set_tests_properties(fp8x2_ue5m3_packed PROPERTIES TIMEOUT 90)

  add_test(NAME fp8x2_ue5m3_packed_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp8x2_ue5m3_packed_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(fp8x2_ue5m3_packed_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_test(NAME ue5m3x2_packed_boundaries_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/ue5m3x2_packed_boundaries_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(ue5m3x2_packed_boundaries_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_executable(fp8x4_e4m3_packed tests/fp8x4_e4m3_packed/packed.cpp)
  target_link_libraries(fp8x4_e4m3_packed PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME fp8x4_e4m3_packed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp8x4_e4m3_packed/check.py" "$<TARGET_FILE:fp8x4_e4m3_packed>"
    "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_SOURCE_DIR}/emu")
  set_tests_properties(fp8x4_e4m3_packed PROPERTIES TIMEOUT 90)

  add_test(NAME fp8x4_e4m3_packed_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp8x4_e4m3_packed_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(fp8x4_e4m3_packed_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_executable(fp8x4_e8m0_packed tests/fp8x4_e8m0_packed/packed.cpp)
  target_link_libraries(fp8x4_e8m0_packed PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME fp8x4_e8m0_packed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp8x4_e8m0_packed/check.py" "$<TARGET_FILE:fp8x4_e8m0_packed>"
    "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_SOURCE_DIR}/emu")
  set_tests_properties(fp8x4_e8m0_packed PROPERTIES TIMEOUT 90)

  add_test(NAME fp8x4_e8m0_packed_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp8x4_e8m0_packed_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(fp8x4_e8m0_packed_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_executable(fp8x4_e5m2_packed tests/fp8x4_e5m2_packed/packed.cpp)
  target_link_libraries(fp8x4_e5m2_packed PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME fp8x4_e5m2_packed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp8x4_e5m2_packed/check.py" "$<TARGET_FILE:fp8x4_e5m2_packed>"
    "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_SOURCE_DIR}/emu")
  set_tests_properties(fp8x4_e5m2_packed PROPERTIES TIMEOUT 90)

  add_test(NAME fp8x4_e5m2_packed_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp8x4_e5m2_packed_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(fp8x4_e5m2_packed_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_test(NAME e5m2x2_packed_boundaries_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/e5m2x2_packed_boundaries_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(e5m2x2_packed_boundaries_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_executable(fp8x4_ue5m3_packed tests/fp8x4_ue5m3_packed/packed.cpp)
  target_link_libraries(fp8x4_ue5m3_packed PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME fp8x4_ue5m3_packed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp8x4_ue5m3_packed/check.py" "$<TARGET_FILE:fp8x4_ue5m3_packed>"
    "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_SOURCE_DIR}/emu")
  set_tests_properties(fp8x4_ue5m3_packed PROPERTIES TIMEOUT 90)

  add_test(NAME fp8x4_ue5m3_packed_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp8x4_ue5m3_packed_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(fp8x4_ue5m3_packed_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_test(NAME fp8_classes_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp8_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(fp8_classes_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_test(NAME e5m2_scalar_boundaries_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/e5m2_scalar_boundaries_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(e5m2_scalar_boundaries_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_executable(fp6_e2m3_scalar tests/fp6_e2m3_scalar/scalar.cpp)
  target_link_libraries(fp6_e2m3_scalar PRIVATE cuda_emulator::cuda_emulator)
  add_executable(fp6_e2m3_scalar_specials tests/fp6_e2m3_scalar/specials.cpp)
  target_link_libraries(fp6_e2m3_scalar_specials PRIVATE cuda_emulator::cuda_emulator)
  target_compile_options(fp6_e2m3_scalar_specials PRIVATE $<$<CONFIG:Debug>:-O2>)
  add_test(NAME fp6_e2m3_scalar COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp6_e2m3_scalar/check.py" "$<TARGET_FILE:fp6_e2m3_scalar>" "$<TARGET_FILE:fp6_e2m3_scalar_specials>"
    "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_SOURCE_DIR}/emu")
  set_tests_properties(fp6_e2m3_scalar PROPERTIES TIMEOUT 90)

  add_executable(fp6_e3m2_scalar tests/fp6_e3m2_scalar/scalar.cpp)
  target_link_libraries(fp6_e3m2_scalar PRIVATE cuda_emulator::cuda_emulator)
  add_executable(fp6_e3m2_scalar_specials tests/fp6_e3m2_scalar/specials.cpp)
  target_link_libraries(fp6_e3m2_scalar_specials PRIVATE cuda_emulator::cuda_emulator)
  target_compile_options(fp6_e3m2_scalar_specials PRIVATE $<$<CONFIG:Debug>:-O2>)
  add_test(NAME fp6_e3m2_scalar COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp6_e3m2_scalar/check.py" "$<TARGET_FILE:fp6_e3m2_scalar>" "$<TARGET_FILE:fp6_e3m2_scalar_specials>"
    "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_SOURCE_DIR}/emu")
  set_tests_properties(fp6_e3m2_scalar PROPERTIES TIMEOUT 90)

  add_test(NAME fp6_e3m2_scalar_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp6_e3m2_scalar_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(fp6_e3m2_scalar_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_test(NAME fp6_scalar_specials_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp6_scalar_specials_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(fp6_scalar_specials_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_test(NAME e3m2_scalar_boundaries_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/e3m2_scalar_boundaries_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(e3m2_scalar_boundaries_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_executable(fp6x2_e3m2_packed tests/fp6x2_e3m2_packed/packed.cpp)
  target_link_libraries(fp6x2_e3m2_packed PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME fp6x2_e3m2_packed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp6x2_e3m2_packed/check.py" "$<TARGET_FILE:fp6x2_e3m2_packed>"
    "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_SOURCE_DIR}/emu")
  set_tests_properties(fp6x2_e3m2_packed PROPERTIES TIMEOUT 90)

  add_executable(fp6x2_e2m3_packed tests/fp6x2_e2m3_packed/packed.cpp)
  target_link_libraries(fp6x2_e2m3_packed PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME fp6x2_e2m3_packed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp6x2_e2m3_packed/check.py" "$<TARGET_FILE:fp6x2_e2m3_packed>"
    "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_SOURCE_DIR}/emu")
  set_tests_properties(fp6x2_e2m3_packed PROPERTIES TIMEOUT 90)

  add_test(NAME fp6x2_e2m3_packed_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp6x2_e2m3_packed_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(fp6x2_e2m3_packed_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_test(NAME fp6x2_packed_specials_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp6x2_packed_specials_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(fp6x2_packed_specials_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_test(NAME e2m3x2_packed_boundaries_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/e2m3x2_packed_boundaries_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(e2m3x2_packed_boundaries_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_executable(fp6x4_packed tests/fp6x4_packed/packed.cpp)
  target_link_libraries(fp6x4_packed PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME fp6x4_packed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp6x4_packed/check.py" "$<TARGET_FILE:fp6x4_packed>"
    "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_SOURCE_DIR}/emu")
  set_tests_properties(fp6x4_packed PROPERTIES TIMEOUT 90)

  add_test(NAME fp6x4_packed_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp6x4_packed_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(fp6x4_packed_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_test(NAME e3m2x2_packed_boundaries_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/e3m2x2_packed_boundaries_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(e3m2x2_packed_boundaries_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_test(NAME fp6_classes_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp6_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(fp6_classes_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_test(NAME e2m3_scalar_boundaries_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/e2m3_scalar_boundaries_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(e2m3_scalar_boundaries_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_executable(e2m1x2_f32 tests/e2m1x2/f32.cpp)
  target_link_libraries(e2m1x2_f32 PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME e2m1x2_f32 COMMAND e2m1x2_f32)
  set_tests_properties(e2m1x2_f32 PROPERTIES TIMEOUT 20)

  add_executable(e2m1x2_mxf4 tests/e2m1x2/warp.cpp)
  target_link_libraries(e2m1x2_mxf4 PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME e2m1x2_mxf4 COMMAND e2m1x2_mxf4)
  set_tests_properties(e2m1x2_mxf4 PROPERTIES TIMEOUT 20)

  add_executable(add_bf16x2 tests/add_bf16x2/check.cpp)
  target_link_libraries(add_bf16x2 PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME add_bf16x2_values COMMAND add_bf16x2)
  set_tests_properties(add_bf16x2_values PROPERTIES TIMEOUT 60)

  add_executable(hosttest_smoke tests/hosttest_smoke.cpp)
  target_link_libraries(hosttest_smoke PRIVATE cuda_emulator_sim)
  add_test(NAME scalar_arithmetic COMMAND hosttest_smoke scalar)
  add_test(NAME warp_block_and_async COMMAND hosttest_smoke grid)
  add_test(NAME common_barriers COMMAND hosttest_smoke barriers)
  add_test(NAME tensor_fragments COMMAND hosttest_smoke tensor)

  add_executable(mxf4_selectors tests/mxf4_selectors/warp.cpp)
  target_link_libraries(mxf4_selectors PRIVATE cuda_emulator::cuda_emulator)
  foreach(part modes selectors)
    add_test(NAME mxf4_${part} COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/mxf4_selectors/check.py" "$<TARGET_FILE:mxf4_selectors>" ${part})
    set_tests_properties(mxf4_${part} PROPERTIES TIMEOUT 90)
  endforeach()

  add_test(NAME mxf4_rounding COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/mxf4_selectors/rounding.py" "$<TARGET_FILE:mxf4_selectors>")
  set_tests_properties(mxf4_rounding PROPERTIES TIMEOUT 60)
  add_test(NAME mxf4_grouped COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/mxf4_selectors/grouped.py" "$<TARGET_FILE:mxf4_selectors>")
  set_tests_properties(mxf4_grouped PROPERTIES TIMEOUT 60)
  add_test(NAME mxf4_boundaries COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/mxf4_selectors/boundary.py" finite "$<TARGET_FILE:mxf4_selectors>")
  set_tests_properties(mxf4_boundaries PROPERTIES TIMEOUT 60)

  add_executable(mxf4_context tests/mxf4_context/values.cpp tests/mxf4_context/refuse.cpp)
  target_link_libraries(mxf4_context PRIVATE cuda_emulator::cuda_emulator -pthread)
  target_link_options(mxf4_context PRIVATE "LINKER:--wrap=abort")
  add_test(NAME mxf4_mode_lifetime COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/mxf4_context/check.py" "$<TARGET_FILE:mxf4_context>" modes)
  add_test(NAME mxf4_running_lane COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/mxf4_context/check.py" "$<TARGET_FILE:mxf4_context>" context)
  set_tests_properties(mxf4_mode_lifetime mxf4_running_lane PROPERTIES TIMEOUT 60 FIXTURES_REQUIRED vote_lane)

  add_executable(cg_sparse_partition tests/cooperative_groups/sparse_partition/fixture.cpp)
  target_link_libraries(cg_sparse_partition PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME cg_sparse_partition COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/cooperative_groups/sparse_partition/check.py"
    "$<TARGET_FILE:cg_sparse_partition>")
  set_tests_properties(cg_sparse_partition PROPERTIES TIMEOUT 90)

  add_test(NAME surface_types_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_types/check.py"
    --build-dir "${CMAKE_CURRENT_BINARY_DIR}" --config "$<CONFIG>")
  set_tests_properties(surface_types_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_executable(surface_replay tests/surface/run.cpp)
  target_link_libraries(surface_replay PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME surface_gb10 COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface/check.py" "$<TARGET_FILE:surface_replay>")
  # Keep the vector layout consistent across every translation unit in this executable.
  add_executable(surface_vector_replay tests/surface/run.cpp $<TARGET_PROPERTY:cuda_emulator_sim,SOURCES>)
  target_compile_definitions(surface_vector_replay PRIVATE CUDA_EMU_ENABLE_VECTORS)
  add_test(NAME surface_cubemap_layered_trap_interior_face_layer_isolation_read_uint4_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_cubemap_layered_trap_interior_face_layer_isolation_read_uint4/check.py"
    "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(surface_cubemap_layered_trap_interior_face_layer_isolation_read_uint4_installed PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
  target_compile_features(surface_vector_replay PRIVATE cxx_std_17)
  target_compile_options(surface_vector_replay PRIVATE $<TARGET_PROPERTY:cuda_emulator_sim,INTERFACE_COMPILE_OPTIONS>)
  target_include_directories(surface_vector_replay PRIVATE $<TARGET_PROPERTY:cuda_emulator_sim,INCLUDE_DIRECTORIES>)
  target_link_libraries(surface_vector_replay PRIVATE -pthread)
  add_test(NAME surface_vectors_gb10 COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface/check.py" "$<TARGET_FILE:surface_vector_replay>" --vectors)
  add_test(NAME surface_array_interop_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_array_interop/check.py" "${CMAKE_CURRENT_BINARY_DIR}")
  add_test(NAME surface_array_flags_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_array_flags/check.py"
    "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  add_test(NAME surface_array_readback_invalid_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_array_readback_invalid/check.py"
    "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(surface_array_readback_invalid_installed PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
  add_test(NAME surface_2d_layered_clamp_y_low_write_uint4_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_2d_layered_clamp_y_low_write_uint4/check.py"
    "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(surface_2d_layered_clamp_y_low_write_uint4_installed PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
  add_test(NAME surface_cubemap_layered_clamp_y_low_face_isolation_write_uint4_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_cubemap_layered_clamp_y_low_face_isolation_write_uint4/check.py"
    "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(surface_cubemap_layered_clamp_y_low_face_isolation_write_uint4_installed PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
  set_tests_properties(surface_gb10 surface_vectors_gb10 PROPERTIES TIMEOUT 60)
  set_tests_properties(surface_array_interop_installed surface_array_flags_installed PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)

  include(tests/cooperative_groups/async_copy/replay.cmake)

  add_executable(cg_multiwarp_tiles tests/cooperative_groups/multiwarp_tiles/metadata.cpp)
  target_link_libraries(cg_multiwarp_tiles PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME cg_multiwarp_tile_metadata COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/cooperative_groups/multiwarp_tiles/check.py"
    "$<TARGET_FILE:cg_multiwarp_tiles>")
  set_tests_properties(cg_multiwarp_tile_metadata PROPERTIES TIMEOUT 90)

  include(tests/cooperative_groups/cluster/replay.cmake)

  add_executable(cooperative_groups_test tests/cooperative_groups/groups.cpp)
  target_link_libraries(cooperative_groups_test PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME cooperative_groups_gb10 COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/cooperative_groups/check.py" "$<TARGET_FILE:cooperative_groups_test>")
  set_tests_properties(cooperative_groups_gb10 PROPERTIES TIMEOUT 90)

  add_test(NAME surface_3d_trap_z_high_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_3d_trap_z_high/check.py"
    "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(surface_3d_trap_z_high_installed PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
  include(tests/cooperative_groups/collectives/replay.cmake)
  include(tests/cooperative_groups/sparse_signed_wide_exclusive_or/replay.cmake)
  include(tests/cooperative_groups/tile_unsigned_wide_inclusive_min_tie/replay.cmake)
  include(tests/cooperative_groups/replays.cmake)
  include(tests/cooperative_groups/grid_query/replay.cmake)

  set(cg_invoke_header_dir "${CMAKE_CURRENT_SOURCE_DIR}/emu/include")
  include(tests/cooperative_groups/invoke/replay.cmake)

  add_test(NAME surface_3d_trap_z_low_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_3d_trap_z_low/check.py"
    "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(surface_3d_trap_z_low_installed PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)

  add_executable(quickstart examples/quickstart/main.cpp)
  target_link_libraries(quickstart PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME quickstart COMMAND quickstart)

  add_test(NAME surface_2d_layered_zero_y_low_read_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_2d_layered_zero_y_low_read/check.py"
    "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(surface_2d_layered_zero_y_low_read_installed PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)

  add_test(NAME surface_2d_layered_trap_y_high_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_2d_layered_trap_y_high/check.py"
    "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(surface_2d_layered_trap_y_high_installed PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)

  add_test(NAME surface_2d_layered_clamp_y_low_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_2d_layered_clamp_y_low/check.py"
    "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(surface_2d_layered_clamp_y_low_installed PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)

  add_test(NAME surface_2d_layered_zero_layer_high_read_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_2d_layered_zero_layer_high_read/check.py"
    "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(surface_2d_layered_zero_layer_high_read_installed PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)

  add_test(NAME surface_3d_trap_x_misaligned_inbounds_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_3d_trap_x_misaligned_inbounds/check.py"
    "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(surface_3d_trap_x_misaligned_inbounds_installed PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)

  add_test(NAME surface_3d_trap_y_low_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_3d_trap_y_low/check.py"
    "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(surface_3d_trap_y_low_installed PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)

  foreach(type half bf16)
    add_executable(${type}_functions tests/half/check.cpp)
    target_link_libraries(${type}_functions PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME ${type}_functions COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/half/check.py" "$<TARGET_FILE:${type}_functions>" ${type})
    set_tests_properties(${type}_functions PROPERTIES TIMEOUT 90)
  endforeach()
  target_compile_definitions(bf16_functions PRIVATE TEST_BF16)

  # The same functions behind CUDA's classes, and the members of those classes.
  foreach(type half bf16)
    add_executable(${type}_functions_classes tests/half/check.cpp)
    add_test(NAME ${type}_functions_classes COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/half/check.py" "$<TARGET_FILE:${type}_functions_classes>" ${type})
    add_executable(${type}_classes tests/half_classes/check.cpp)
    add_test(NAME ${type}_classes COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/half_classes/check.py" "$<TARGET_FILE:${type}_classes>" ${type})
    foreach(target ${type}_functions_classes ${type}_classes)
      target_link_libraries(${target} PRIVATE cuda_emulator::cuda_emulator)
      target_compile_definitions(${target} PRIVATE CUDA_EMU_ENABLE_HALF_CLASSES)
      if(type STREQUAL "bf16")
        target_compile_definitions(${target} PRIVATE TEST_BF16)
      endif()
      set_tests_properties(${target} PROPERTIES TIMEOUT 120)
    endforeach()
  endforeach()
  add_test(NAME half_classes_switches COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/half_classes/check.py" --switches "${CMAKE_CXX_COMPILER}")
  set_tests_properties(half_classes_switches PROPERTIES TIMEOUT 150)

  add_test(NAME half_member_name_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/half_member_name/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(half_member_name_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  # The FP32 functions as nvcc compiles them by default, and as with -ftz=true: the fast ones, and those of <math.h>
  # with one operand and with several. The Bessel functions are there for two CUDA toolkits,
  # and accurate-13.5 has the functions that CUDA 13.5 computes in another way. The names are 13.5's; accurate and bessel-13.0 set CUDA_EMU_MATH_TOOLKIT=13000.
  foreach(kind fast accurate several accurate-13.5 bessel-13.0 bessel-13.5)
    foreach(mode keep ftz)
      set(test ${kind}_math_${mode})
      add_executable(${test} tests/fast_math/check.cpp)
      target_link_libraries(${test} PRIVATE cuda_emulator::cuda_emulator)
      target_compile_options(${test} PRIVATE -Werror)
      target_compile_definitions(${test} PRIVATE
        $<$<STREQUAL:${kind},accurate>:ACCURATE> $<$<STREQUAL:${kind},several>:SEVERAL>
        $<$<STREQUAL:${kind},accurate-13.5>:ACCURATE_13_5>
        $<$<STREQUAL:${kind},bessel-13.0>:BESSEL=13000> $<$<STREQUAL:${kind},bessel-13.5>:BESSEL=13050>
        $<$<IN_LIST:${kind},accurate;bessel-13.0>:CUDA_EMU_MATH_TOOLKIT=13000>
        $<$<STREQUAL:${mode},ftz>:CUDA_EMU_FTZ>)
      add_test(NAME ${test} COMMAND python3 -IB
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/fast_math/check.py" "$<TARGET_FILE:${test}>" ${kind} ${mode})
      set_tests_properties(${test} PROPERTIES TIMEOUT 180)
    endforeach()
  endforeach()

  # The functions of <math.h> with an operand that is no float, or a result that is none, for two CUDA toolkits.
  foreach(toolkit 13.0 13.5)
    foreach(mode keep ftz)
      set(test device_math_${toolkit}_${mode})
      add_executable(${test} tests/device_math/check.cpp)
      target_link_libraries(${test} PRIVATE cuda_emulator::cuda_emulator)
      target_compile_options(${test} PRIVATE -Werror)
      target_compile_definitions(${test} PRIVATE
        TOOLKIT=$<IF:$<STREQUAL:${toolkit},13.0>,13000,13050> $<$<STREQUAL:${toolkit},13.0>:CUDA_EMU_MATH_TOOLKIT=13000> $<$<STREQUAL:${mode},ftz>:CUDA_EMU_FTZ>)
      add_test(NAME ${test} COMMAND python3 -IB
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/device_math/check.py" "$<TARGET_FILE:${test}>" ${toolkit} ${mode})
      set_tests_properties(${test} PROPERTIES TIMEOUT 180)
    endforeach()
  endforeach()

  # powf and __powf on both sides of the constants at which they go over to another method, and the same with each expected word made wrong.
  foreach(mode keep ftz)
    add_executable(pow_edges_${mode} tests/pow_edges/check.cpp)
    target_link_libraries(pow_edges_${mode} PRIVATE cuda_emulator::cuda_emulator)
    target_compile_options(pow_edges_${mode} PRIVATE -Werror)
    target_compile_definitions(pow_edges_${mode} PRIVATE $<$<STREQUAL:${mode},ftz>:CUDA_EMU_FTZ>)
    add_test(NAME pow_edges_${mode} COMMAND pow_edges_${mode} "${CMAKE_CURRENT_SOURCE_DIR}/tests/pow_edges/pairs.txt")
    add_test(NAME pow_edges_${mode}_wrong_words COMMAND pow_edges_${mode} "${CMAKE_CURRENT_SOURCE_DIR}/tests/pow_edges/pairs.txt" wrong)
  endforeach()

  add_executable(rounding_functions tests/rounding/check.cpp)
  target_link_libraries(rounding_functions PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME rounding_functions COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/rounding/check.py" "$<TARGET_FILE:rounding_functions>")
  set_tests_properties(rounding_functions PROPERTIES TIMEOUT 90)

  add_test(NAME small_float_array_abi_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/small_float_array_abi_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(small_float_array_abi_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  # Without a CUDA toolkit it compares the package with a record of CUDA 13.5, and with one also the record with the headers.
  add_test(NAME installed_driver_pci_bus_id_abi COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed_driver_pci_bus_id_abi/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_NM}" "${CMAKE_COMMAND}" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(installed_driver_pci_bus_id_abi PROPERTIES TIMEOUT 90)

  add_test(NAME e2m3x2_cross_tu_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/e2m3x2_cross_tu_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(e2m3x2_cross_tu_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_executable(double_modes tests/double_modes/check.cpp)
  target_link_libraries(double_modes PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME double_modes COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/double_modes/check.py" "$<TARGET_FILE:double_modes>")
  set_tests_properties(double_modes PROPERTIES TIMEOUT 120)
  add_executable(double_modes_device_math tests/double_modes/check_device_math.cpp)
  target_link_libraries(double_modes_device_math PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME double_modes_device_math COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/double_modes/check.py" "$<TARGET_FILE:double_modes_device_math>")
  set_tests_properties(double_modes_device_math PROPERTIES TIMEOUT 120)

  add_executable(api tests/api.cpp)
  target_link_libraries(api PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME api_and_abi COMMAND api)

  add_test(NAME small_float_cross_tu_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/small_float_cross_tu_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(small_float_cross_tu_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_test(NAME small_includes_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/small_float/installed.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(small_includes_installed PROPERTIES TIMEOUT 90 RUN_SERIAL TRUE)

  add_test(NAME fp4_fp6_raw_rounding_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp4_fp6_raw_rounding_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(fp4_fp6_raw_rounding_installed PROPERTIES TIMEOUT 90 RUN_SERIAL TRUE)

  add_test(NAME fp4_classes_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp4_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(fp4_classes_installed PROPERTIES TIMEOUT 150 RUN_SERIAL TRUE)

  add_test(NAME fp4_scalar_specials_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp4_scalar_specials_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(fp4_scalar_specials_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_test(NAME e2m1x2_opposite_sign_underflow_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/e2m1x2_opposite_sign_underflow_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(e2m1x2_opposite_sign_underflow_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_test(NAME small_float_composition_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/small_float_composition_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(small_float_composition_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_test(NAME e5m2x2_cross_tu_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/e5m2x2_cross_tu_installed/check.py" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
  set_tests_properties(e5m2x2_cross_tu_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)

  add_executable(ldg_vectors tests/ldg_vectors/check.cpp)
  target_link_libraries(ldg_vectors PRIVATE cuda_emulator::cuda_emulator -pthread)
  add_executable(ldg_caller tests/ldg_vectors/caller.cpp)  # with the race check, which counts the reads
  target_link_libraries(ldg_caller PRIVATE cuda_emulator::races)
  set(ldg_check "${CMAKE_CURRENT_SOURCE_DIR}/tests/ldg_vectors/check.py")
  add_test(NAME ldg_vectors COMMAND python3 -IB "${ldg_check}" "${CMAKE_CXX_COMPILER}"
    "${CMAKE_CURRENT_SOURCE_DIR}/emu" "$<TARGET_FILE:ldg_vectors>" "$<TARGET_FILE:ldg_caller>")
  add_test(NAME ldg_vectors_installed COMMAND python3 -IB "${ldg_check}" "${CMAKE_CXX_COMPILER}"
    --installed "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(ldg_vectors PROPERTIES TIMEOUT 90)
  set_tests_properties(ldg_vectors_installed PROPERTIES TIMEOUT 150 RUN_SERIAL TRUE)

  add_executable(async_pending tests/async_pending/check.cpp)
  target_link_libraries(async_pending PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME async_pending COMMAND async_pending)

  add_executable(generator tests/generator/check.cpp)
  target_link_libraries(generator PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME generator_default COMMAND generator default)
  add_test(NAME generator_seed COMMAND generator seed)

  add_executable(block_occupancy_probe tests/block_occupancy/probe.cpp)
  target_compile_features(block_occupancy_probe PRIVATE cxx_std_17)
  add_test(NAME block_occupancy_replay COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/block_occupancy/check.py" "$<TARGET_FILE:block_occupancy_probe>")
  set_tests_properties(block_occupancy_replay PROPERTIES TIMEOUT 30)

  add_executable(async_groups tests/async_groups/check.cpp)
  target_link_libraries(async_groups PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME async_groups COMMAND async_groups)
  add_test(NAME async_groups_depths COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/async_groups/depths/check.py" "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(async_groups_depths PROPERTIES TIMEOUT 300 PROCESSORS 3)

  add_executable(async_legal tests/async_source/legal.cpp)
  target_link_libraries(async_legal PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME async_legal COMMAND async_legal)
  add_executable(async_fibers tests/async_source/fibers.cpp)
  target_link_libraries(async_fibers PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME async_fibers COMMAND async_fibers)

  add_executable(router_ties tests/router_ties/check.cpp)
  target_link_libraries(router_ties PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME router_ties COMMAND router_ties)

  add_executable(gb10_device_queries tests/device_queries/probe.cpp)
  target_link_libraries(gb10_device_queries PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME gb10_device_queries COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/device_queries/check.py" "$<TARGET_FILE:gb10_device_queries>")
  foreach(part replay faults) # the same answers under CUDA's own names
    add_test(NAME device_names_${part} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/device_names/check.py" ${part}
      "${CMAKE_CXX_COMPILER}" "$<TARGET_FILE:cuda_emulator_sim>")
    set_tests_properties(device_names_${part} PROPERTIES TIMEOUT 300)
  endforeach()

  add_executable(launch_ex tests/launch_ex/check.cpp)
  target_link_libraries(launch_ex PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME launch_ex_values COMMAND launch_ex values)

  add_executable(launch_count tests/launch_count/check.cpp tests/launch_count/at_abort.cpp)
  add_executable(launch_count_early tests/shared_races/start.cpp tests/launch_count/at_abort.cpp)
  target_link_libraries(launch_count_early PRIVATE cuda_emulator::races)
  foreach(target launch_count launch_count_early)
    target_link_options(${target} PRIVATE "LINKER:--wrap=abort")
  endforeach()
  add_test(NAME launch_count_refusals COMMAND "${CMAKE_COMMAND}" "-DPROGRAM=$<TARGET_FILE:launch_count>"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/launch_count/refusal.cmake")
  add_test(NAME launch_count_early COMMAND "${CMAKE_COMMAND}" "-DEARLY=$<TARGET_FILE:launch_count_early>"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/launch_count/refusal.cmake")
  target_link_libraries(launch_count PRIVATE cuda_emulator::cuda_emulator -pthread)
  add_test(NAME launch_count COMMAND launch_count)
  # A launch inside another one is refused first. Without that it has no defined end, so this reads the text of the launcher.
  add_test(NAME launch_inside_source COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/launch_inside/source.py" "${CMAKE_CURRENT_SOURCE_DIR}")
  set_tests_properties(launch_inside_source PROPERTIES TIMEOUT 30 FIXTURES_SETUP launch_inside)
  add_executable(launch_inside tests/launch_inside/check.cpp)
  target_link_libraries(launch_inside PRIVATE cuda_emulator::cuda_emulator -pthread)
  add_test(NAME launch_inside COMMAND launch_inside)
  set_tests_properties(launch_inside PROPERTIES TIMEOUT 60 FIXTURES_REQUIRED launch_inside)
  # The size of a grid and a block. It tries sizes over the limits from a lane too, so it is behind the same check.
  add_executable(launch_limits tests/launch_limits/check.cpp)
  target_link_libraries(launch_limits PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME launch_limits COMMAND launch_limits)
  set_tests_properties(launch_limits PROPERTIES TIMEOUT 120 FIXTURES_REQUIRED launch_inside)

  add_executable(w25_groups tests/w25/check.cpp)
  target_link_libraries(w25_groups PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME w25_groups COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/w25/check.py" $<TARGET_FILE:w25_groups>)
  set_tests_properties(w25_groups PROPERTIES TIMEOUT 30)
  add_executable(w25_replay tests/w25/replay.cpp)
  target_link_libraries(w25_replay PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME w25_replay COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/w25/replay.py" $<TARGET_FILE:w25_replay>)
  set_tests_properties(w25_replay PROPERTIES TIMEOUT 150)

  # Private CPU validation only. The public launcher continues to use its existing checks.
  add_executable(launch_error_probe tests/launch_errors/probe.cpp)
  add_executable(launch_error_state tests/launch_errors/state.cpp)
  foreach(target launch_error_probe launch_error_state)
    target_compile_features(${target} PRIVATE cxx_std_17)
    target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/emu/include")
  endforeach()
  add_test(NAME launch_error_state COMMAND launch_error_state)
  add_test(NAME launch_error_replay COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/launch_errors/check.py" "$<TARGET_FILE:launch_error_probe>")

  # Two rows of a slot reduction as a GB10 wrote them.
  add_executable(slot_reduce_gb10 tests/slot_reduce_gb10/check.cpp)
  target_link_libraries(slot_reduce_gb10 PRIVATE cuda_emulator::cuda_emulator)
  foreach(way once twice)
    add_test(NAME slot_reduce_gb10_${way} COMMAND slot_reduce_gb10 "${CMAKE_CURRENT_SOURCE_DIR}/tests/slot_reduce_gb10/rows.txt" ${way})
  endforeach()

  # The sum inside a tensor instruction, against the words of a GB10.
  # Read the public wrappers before ever attempting a call in a suspended context.
  set(exact_test_dir "${CMAKE_CURRENT_SOURCE_DIR}/tests/mma_exact")
  add_test(NAME mma_exact_running_source COMMAND python3 -IB "${exact_test_dir}/running_source.py" "${CMAKE_CURRENT_SOURCE_DIR}")
  set_tests_properties(mma_exact_running_source PROPERTIES TIMEOUT 15 FIXTURES_SETUP exact_running)
  foreach(level 0 3)
    set(name mma_exact_running_O${level})
    add_executable(${name} tests/mma_exact/running.cpp)
    target_link_libraries(${name} PRIVATE cuda_emulator::cuda_emulator)
    target_compile_options(${name} PRIVATE -O${level} -fno-fast-math)
    target_link_options(${name} PRIVATE "LINKER:--wrap=abort")
    add_test(NAME ${name} COMMAND python3 -IB "${exact_test_dir}/running.py"
      "${CMAKE_CURRENT_SOURCE_DIR}" "$<TARGET_FILE:${name}>")
    set_tests_properties(${name} PROPERTIES TIMEOUT 90 FIXTURES_REQUIRED exact_running)
  endforeach()

  add_executable(mma_gb10 tests/mma_gb10/check.cpp)
  target_link_libraries(mma_gb10 PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME mma_gb10_device COMMAND mma_gb10 device "${CMAKE_CURRENT_SOURCE_DIR}/tests/mma_gb10/gb10.txt")
  foreach(part rule places kept underflow)
    add_test(NAME mma_gb10_${part} COMMAND mma_gb10 ${part})
  endforeach()

  add_executable(mma_forms tests/mma_forms/check.cpp)
  target_link_libraries(mma_forms PRIVATE cuda_emulator::cuda_emulator)
  target_compile_options(mma_forms PRIVATE -O2) # the operands are most of the work in Debug builds
  foreach(part names device oracle stops)
    add_test(NAME mma_forms_${part} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/mma_forms/check.py" "$<TARGET_FILE:mma_forms>" ${part})
    set_tests_properties(mma_forms_${part} PROPERTIES TIMEOUT 180)
  endforeach()

  add_executable(wmma tests/wmma/check.cpp)
  target_link_libraries(wmma PRIVATE cuda_emulator::cuda_emulator)
  foreach(part device stops)
    add_test(NAME wmma_${part} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/wmma/check.py" "$<TARGET_FILE:wmma>" ${part})
    set_tests_properties(wmma_${part} PROPERTIES TIMEOUT 120)
  endforeach()
  add_executable(wmma_addresses tests/wmma/addresses.cu)
  set_source_files_properties(tests/wmma/addresses.cu PROPERTIES LANGUAGE CXX)
  target_compile_options(wmma_addresses PRIVATE -x c++)
  target_compile_definitions(wmma_addresses PRIVATE CUDA_EMU_ENABLE_HALF_CLASSES)
  target_link_libraries(wmma_addresses PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME wmma_addresses COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/wmma/check.py" "$<TARGET_FILE:wmma_addresses>" addresses)
  set_tests_properties(wmma_addresses PROPERTIES TIMEOUT 300)
  foreach(level 0 3)
    add_executable(wmma_races_O${level} tests/wmma/races.cpp)
    target_link_libraries(wmma_races_O${level} PRIVATE cuda_emulator::races)
    target_compile_options(wmma_races_O${level} PRIVATE -O${level})
    add_test(NAME wmma_races_O${level} COMMAND wmma_races_O${level})
  endforeach()

  add_executable(mma_rows tests/mma_rows/check.cpp)
  target_link_libraries(mma_rows PRIVATE cuda_emulator::cuda_emulator)
  foreach(part names device model stops idle)
    add_test(NAME mma_rows_${part} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/mma_rows/check.py" "$<TARGET_FILE:mma_rows>" ${part})
    set_tests_properties(mma_rows_${part} PROPERTIES TIMEOUT 120)
  endforeach()
  foreach(level 0 3)
    add_executable(mma_rows_races_O${level} tests/mma_rows/races.cpp)
    target_link_libraries(mma_rows_races_O${level} PRIVATE cuda_emulator::races)
    target_compile_options(mma_rows_races_O${level} PRIVATE -O${level})
    add_test(NAME mma_rows_races_O${level} COMMAND mma_rows_races_O${level})
  endforeach()

  # Runs hosttest_smoke in this mode, or the program given behind the diagnostic.
  function(add_abort_test mode diagnostic)
    set(program hosttest_smoke)
    if(ARGC GREATER 2)
      set(program "${ARGV2}")
    endif()
    add_test(NAME "reject_${mode}"
      COMMAND "${CMAKE_COMMAND}"
        "-DTEST_BINARY=$<TARGET_FILE:${program}>"
        "-DMODE=${mode}"
        "-DDIAGNOSTIC=${diagnostic}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/expect_abort.cmake")
  endfunction()

  add_executable(syncthreads_or tests/syncthreads_or/check.cpp)
  target_link_libraries(syncthreads_or PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME syncthreads_or_values COMMAND syncthreads_or values)
  foreach(mode syncthreads_or_host syncthreads_or_callback)
    add_abort_test(${mode} "__syncthreads_or outside a running block" syncthreads_or)
  endforeach()
  add_abort_test(syncthreads_or_partial "some threads left the kernel, others wait at a barrier" syncthreads_or)
  foreach(mode syncthreads_or_split syncthreads_or_mixed)
    add_abort_test(${mode} "threads of a block are at different barriers" syncthreads_or)
  endforeach()

  add_executable(block_votes tests/block_votes/check.cpp)
  target_link_libraries(block_votes PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME block_votes_values COMMAND block_votes values)
  add_test(NAME block_votes_sites COMMAND block_votes sites)
  set_tests_properties(block_votes_values block_votes_sites PROPERTIES TIMEOUT 120)
  # The same votes on two host threads that take turns inside them, and predicates that are no int.
  add_executable(block_vote_hosts tests/block_votes/hosts.cpp)
  target_link_libraries(block_vote_hosts PRIVATE cuda_emulator::cuda_emulator -pthread)
  foreach(mode hosts types)
    add_test(NAME block_vote_${mode} COMMAND block_vote_hosts ${mode})
    set_tests_properties(block_vote_${mode} PROPERTIES TIMEOUT 120)
  endforeach()
  foreach(op count and)
    foreach(how host callback)
      add_abort_test(syncthreads_${op}_${how} "__syncthreads_${op} outside a running block" block_votes)
    endforeach()
    foreach(how partial early)
      add_abort_test(syncthreads_${op}_${how} "some threads left the kernel, others wait at a barrier" block_votes)
    endforeach()
    foreach(how split plain other or)
      add_abort_test(syncthreads_${op}_${how} "threads of a block are at different barriers" block_votes)
    endforeach()
  endforeach()

  # The any and the all of a warp. With the race check the same kernels show that a vote is no fence.
  foreach(kind plain O0 O3)
    add_executable(warp_votes_${kind} tests/warp_votes/check.cpp)
    add_test(NAME warp_votes_${kind} COMMAND warp_votes_${kind})
    set_tests_properties(warp_votes_${kind} PROPERTIES TIMEOUT 120)
  endforeach()
  target_link_libraries(warp_votes_plain PRIVATE cuda_emulator::cuda_emulator)
  foreach(level 0 3)
    target_link_libraries(warp_votes_O${level} PRIVATE cuda_emulator::races)
    target_compile_options(warp_votes_O${level} PRIVATE -O${level})
  endforeach()

  # The reductions and matches of a warp, or of some of its lanes: against words worked out in Python, and what must stop.
  foreach(test warp_reductions warp_match)
    foreach(kind plain O0 O3)
      add_executable(${test}_${kind} tests/${test}/check.cpp)
      add_test(NAME ${test}_${kind} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/${test}/check.py" "$<TARGET_FILE:${test}_${kind}>")
      set_tests_properties(${test}_${kind} PROPERTIES TIMEOUT 120)
    endforeach()
    target_link_libraries(${test}_plain PRIVATE cuda_emulator::cuda_emulator)
    foreach(level 0 3)
      target_link_libraries(${test}_O${level} PRIVATE cuda_emulator::races)
      target_compile_options(${test}_O${level} PRIVATE -O${level})
    endforeach()
  endforeach()

  # `extern __shared__ T s[];` in unchanged kernels, with the linker flags of tools/shared_memory.py, against a GB10.
  add_test(NAME extern_shared COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/extern_shared/check.py"
    "${CMAKE_CXX_COMPILER}" $<TARGET_FILE:cuda_emulator_sim> $<TARGET_FILE:cuda_emulator_races>)
  set_tests_properties(extern_shared PROPERTIES TIMEOUT 240)

  # __barrier_sync and __barrier_sync_count: the words of a GB10, what must stop, and what the race check says. The reference has a host thread for each thread.
  foreach(kind plain O0 O3 reference)
    add_executable(named_barriers_${kind} tests/named_barriers/check.cpp)
    foreach(order legacy descending interleaved:5)
      if(kind STREQUAL "reference" AND NOT order STREQUAL "legacy")
        continue()
      endif()
      string(REPLACE ":" "_" name "named_barriers_${kind}_${order}")
      add_test(NAME ${name} COMMAND named_barriers_${kind})
      set_tests_properties(${name} PROPERTIES TIMEOUT 120 ENVIRONMENT "CUDA_EMU_WARP_ORDER=${order}")
    endforeach()
  endforeach()
  target_link_libraries(named_barriers_plain PRIVATE cuda_emulator::cuda_emulator)
  target_compile_definitions(named_barriers_reference PRIVATE REFERENCE)
  target_link_libraries(named_barriers_reference PRIVATE -pthread)
  foreach(level 0 3)
    target_link_libraries(named_barriers_O${level} PRIVATE cuda_emulator::races)
    target_compile_options(named_barriers_O${level} PRIVATE -O${level})
  endforeach()

  # Groups of a warp at different votes at the same time, from an installed package.
  add_test(NAME vote_groups_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/vote_groups/check.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  add_test(NAME vote_groups_faults COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/vote_groups/check.py" --faults "${CMAKE_CXX_COMPILER}" "$<TARGET_FILE:cuda_emulator_sim>")
  set_tests_properties(vote_groups_installed vote_groups_faults PROPERTIES TIMEOUT 240 PROCESSORS 3)

  # Votes and matches over a part of a warp and with lanes that have ended, against a count in Python that a GB10 confirmed. The reference has a host thread for each lane.
  foreach(part replay races faults) # blocks of any shape
    set(libraries "$<TARGET_FILE:cuda_emulator_sim>")
    if(part STREQUAL "races")
      set(libraries "$<TARGET_FILE:cuda_emulator_races>" ${libraries})
    endif()
    add_test(NAME block_shapes_${part} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/block_shapes/check.py" ${part} "${CMAKE_CXX_COMPILER}" 1 ${libraries})
    set_tests_properties(block_shapes_${part} PROPERTIES TIMEOUT 420)
  endforeach()
  foreach(kind plain O0 O3 reference)
    add_executable(partial_votes_${kind} tests/partial_votes/host.cpp)
    add_test(NAME partial_votes_${kind} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/partial_votes/check.py" "$<TARGET_FILE:partial_votes_${kind}>")
    set_tests_properties(partial_votes_${kind} PROPERTIES TIMEOUT 120)
  endforeach()
  target_link_libraries(partial_votes_plain PRIVATE cuda_emulator::cuda_emulator)
  target_compile_definitions(partial_votes_reference PRIVATE REFERENCE)
  target_link_libraries(partial_votes_reference PRIVATE -pthread)
  foreach(level 0 3)
    target_link_libraries(partial_votes_O${level} PRIVATE cuda_emulator::races)
    target_compile_options(partial_votes_O${level} PRIVATE -O${level})
  endforeach()

  # Reductions with lanes that have ended, against the answers of a GB10. In the control those lanes take part, which must be told.
  foreach(kind plain O0 O3 reference control)
    add_executable(ended_reductions_${kind} tests/ended_reductions/host.cpp)
    add_test(NAME ended_reductions_${kind} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ended_reductions/check.py" "$<TARGET_FILE:ended_reductions_${kind}>"
      $<$<STREQUAL:${kind},control>:--control>)
    set_tests_properties(ended_reductions_${kind} PROPERTIES TIMEOUT 120)
  endforeach()
  target_link_libraries(ended_reductions_plain PRIVATE cuda_emulator::cuda_emulator)
  target_link_libraries(ended_reductions_control PRIVATE cuda_emulator::cuda_emulator)
  target_compile_definitions(ended_reductions_control PRIVATE ENDED_TAKE_PART)
  target_compile_definitions(ended_reductions_reference PRIVATE REFERENCE)
  target_link_libraries(ended_reductions_reference PRIVATE -pthread)
  foreach(level 0 3)
    target_link_libraries(ended_reductions_O${level} PRIVATE cuda_emulator::races)
    target_compile_options(ended_reductions_O${level} PRIVATE -O${level})
  endforeach()

  # Shuffles over a part of a warp, with a width and an operand of its own for each lane. The reference has a host thread for each lane.
  foreach(kind plain O0 O3 reference wrong_lane)
    add_executable(partial_shuffles_${kind} tests/partial_shuffles/host.cpp)
    add_test(NAME partial_shuffles_${kind} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/partial_shuffles/check.py" "$<TARGET_FILE:partial_shuffles_${kind}>"
      $<$<STREQUAL:${kind},wrong_lane>:--wrong>)
    set_tests_properties(partial_shuffles_${kind} PROPERTIES TIMEOUT 120)
  endforeach()
  target_link_libraries(partial_shuffles_plain PRIVATE cuda_emulator::cuda_emulator)
  target_link_libraries(partial_shuffles_wrong_lane PRIVATE cuda_emulator::cuda_emulator)
  target_compile_definitions(partial_shuffles_wrong_lane PRIVATE WRONG_LANE)
  target_compile_definitions(partial_shuffles_reference PRIVATE REFERENCE)
  target_link_libraries(partial_shuffles_reference PRIVATE -pthread)
  foreach(level 0 3)
    target_link_libraries(partial_shuffles_O${level} PRIVATE cuda_emulator::races)
    target_compile_options(partial_shuffles_O${level} PRIVATE -O${level})
  endforeach()

  # The same four for every type and any operand, from an installed package.
  add_test(NAME shuffle_widths_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/shuffle_widths/check.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  add_test(NAME shuffle_widths_scattered COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/shuffle_widths/scattered/check.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(shuffle_widths_installed shuffle_widths_scattered PROPERTIES TIMEOUT 300 PROCESSORS 4)

  # Votes, matches, shuffles and reductions over masks that name lanes which have ended, from an installed package.
  add_test(NAME ended_lanes_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ended_lanes/check.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  add_test(NAME ended_lanes_faults COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ended_lanes/check.py" --faults "${CMAKE_CXX_COMPILER}" "$<TARGET_FILE:cuda_emulator_sim>")
  set_tests_properties(ended_lanes_installed ended_lanes_faults PROPERTIES TIMEOUT 300 PROCESSORS 3)

  # __activemask, the histogram that a kernel makes with it and a match, and ldmatrix with two matrices.
  foreach(library cuda_emulator races)
    add_executable(partial_warp_${library} tests/partial_warp/check.cpp)
    target_link_libraries(partial_warp_${library} PRIVATE cuda_emulator::${library})
    add_test(NAME partial_warp_${library} COMMAND partial_warp_${library})
    set_tests_properties(partial_warp_${library} PROPERTIES TIMEOUT 120)
  endforeach()

  # The votes where no lane runs. Without the check in the emulator such a call has no defined end, so its text is read first.
  add_test(NAME vote_lane_source COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/vote_lane/source.py")
  set_tests_properties(vote_lane_source PROPERTIES TIMEOUT 60 FIXTURES_SETUP vote_lane)
  foreach(kind plain O0 O3)
    add_executable(vote_lane_${kind} tests/vote_lane/check.cpp tests/vote_lane/default.cpp)
    add_test(NAME vote_lane_${kind} COMMAND vote_lane_${kind})
    set_tests_properties(vote_lane_${kind} PROPERTIES TIMEOUT 120 FIXTURES_REQUIRED vote_lane)
  endforeach()
  target_link_libraries(vote_lane_plain PRIVATE cuda_emulator::cuda_emulator -pthread)
  foreach(level 0 3)
    target_link_libraries(vote_lane_O${level} PRIVATE cuda_emulator::races -pthread)
    target_compile_options(vote_lane_O${level} PRIVATE -O${level})
  endforeach()

  # A warp at the votes and shuffles of a program and of its shared library, with the installed package. It calls some where no lane runs.
  # One package, and then its programs without the race check and with it at the same time. The first test fails if the shards do not have each program once.
  set(ballot_library_shards cuda_emulator races)
  set(ballot_library_check python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ballot_library/check.py" --package "${CMAKE_CURRENT_BINARY_DIR}/ballot_library_package")
  if(CMAKE_CXX_COMPILER_LAUNCHER)
    list(APPEND ballot_library_check "--launcher=${CMAKE_CXX_COMPILER_LAUNCHER}")
  endif()
  add_test(NAME ballot_library_package COMMAND ${ballot_library_check} ${ballot_library_shards})
  set_tests_properties(ballot_library_package PROPERTIES TIMEOUT 600 FIXTURES_REQUIRED vote_lane FIXTURES_SETUP ballot_library)
  foreach(shard ${ballot_library_shards})
    add_test(NAME ballot_library_${shard} COMMAND ${ballot_library_check} --shard ${shard})
    set_tests_properties(ballot_library_${shard} PROPERTIES TIMEOUT 600 FIXTURES_REQUIRED "vote_lane;ballot_library")
  endforeach()

  # The integer products against a dense one, and every matrix product where no lane runs.
  add_test(NAME int_mma COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/int_mma/check.py")
  add_test(NAME mma_s8 COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/mma_s8/check.py")
  set_tests_properties(int_mma mma_s8 PROPERTIES TIMEOUT 300 FIXTURES_REQUIRED vote_lane)

  # The ballot with CUDA's int, and in the same program the one of API 1.
  add_executable(ballot_int tests/ballot_int/check.cpp tests/ballot_int/default.cpp)
  target_link_libraries(ballot_int PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME ballot_int COMMAND ballot_int)
  set_tests_properties(ballot_int PROPERTIES TIMEOUT 120)

  add_executable(syncwarp tests/syncwarp/check.cpp)
  target_compile_options(syncwarp PRIVATE -fsanitize=nonnull-attribute -fno-sanitize-recover=nonnull-attribute)
  target_link_libraries(syncwarp PRIVATE cuda_emulator::cuda_emulator -fsanitize=undefined)
  add_test(NAME syncwarp COMMAND syncwarp)

  add_executable(warp_scratch tests/warp_scratch/check.cpp)
  target_link_libraries(warp_scratch PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME warp_scratch_values COMMAND warp_scratch values)
  add_abort_test(scratch_host "warp scratch outside a running lane" warp_scratch)
  add_abort_test(scratch_bounds "invalid warp scratch access" warp_scratch)
  add_abort_test(scratch_unwritten "uninitialized warp scratch" warp_scratch)
  add_abort_test(scratch_writers "unordered warp scratch writer" warp_scratch)
  add_abort_test(scratch_owner "warp scratch used by another warp" warp_scratch)
  add_abort_test(scratch_publish "unordered warp scratch writer" warp_scratch)
  add_abort_test(scratch_reuse "warp scratch reused before peer reads complete" warp_scratch)
  foreach(level 0 2 3) # what the compiler inlines must not get past the check
    add_executable(shared_races_O${level} tests/shared_races/check.cpp)
    target_link_libraries(shared_races_O${level} PRIVATE cuda_emulator::races)
    target_compile_options(shared_races_O${level} PRIVATE -O${level})
    add_test(NAME shared_races_O${level} COMMAND shared_races_O${level})
    add_executable(global_races_O${level} tests/global_races/check.cpp)
    target_link_libraries(global_races_O${level} PRIVATE cuda_emulator::races)
    target_compile_options(global_races_O${level} PRIVATE -O${level})
    add_test(NAME global_races_O${level} COMMAND global_races_O${level})
  endforeach()
  add_test(NAME global_races_interleaved COMMAND ${CMAKE_COMMAND} -E env CUDA_EMU_WARP_ORDER=interleaved:17 "$<TARGET_FILE:global_races_O2>")
  add_test(NAME global_races_reverse COMMAND ${CMAKE_COMMAND} -E env CUDA_EMU_WARP_ORDER=descending "$<TARGET_FILE:global_races_O2>")
  # `__shared__` variables with a size of their own: kernels with a race and their twins without one, and faults in the check.
  foreach(level 0 1 3)
    add_executable(race_variables_O${level} tests/race_variables/check.cpp)
    target_link_libraries(race_variables_O${level} PRIVATE cuda_emulator::races)
    target_compile_options(race_variables_O${level} PRIVATE -O${level} "SHELL:-include nvcc.h")
    add_test(NAME race_variables_O${level} COMMAND race_variables_O${level})
  endforeach()
  add_test(NAME race_variables_faults COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/race_variables/falsify.py" "${CMAKE_CXX_COMPILER}" $<TARGET_FILE:cuda_emulator_sim>)
  set_tests_properties(race_variables_faults PROPERTIES TIMEOUT 300 PROCESSORS 3)
  add_test(NAME race_variables_arrays COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/race_variables/arrays/check.py" "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(race_variables_arrays PROPERTIES TIMEOUT 420 PROCESSORS 3)
  add_test(NAME fixed_array_copies COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixed_array_copies/check.py" "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(fixed_array_copies PROPERTIES TIMEOUT 420 PROCESSORS 3)
  add_test(NAME copy_neighbors COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/copy_neighbors/check.py" "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(copy_neighbors PROPERTIES TIMEOUT 420 PROCESSORS 3)
  foreach(level 0 3)
    add_executable(atomics_fence_races_O${level} tests/atomics_fence/races.cpp)
    target_link_libraries(atomics_fence_races_O${level} PRIVATE cuda_emulator::races)
    target_compile_options(atomics_fence_races_O${level} PRIVATE -O${level})
    add_test(NAME atomics_fence_races_O${level} COMMAND atomics_fence_races_O${level})
    add_executable(race_fence_O${level} tests/race_fence/check.cpp)
    target_link_libraries(race_fence_O${level} PRIVATE cuda_emulator::races)
    target_compile_options(race_fence_O${level} PRIVATE -O${level})
    add_test(NAME race_fence_O${level} COMMAND race_fence_O${level})
    add_executable(race_order_O${level} tests/race_order/check.cpp)
    target_link_libraries(race_order_O${level} PRIVATE cuda_emulator::races)
    target_compile_options(race_order_O${level} PRIVATE -O${level})
    add_test(NAME race_order_O${level} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/race_order/check.py" $<TARGET_FILE:race_order_O${level}>)
    add_executable(atomic_functions_races_O${level} tests/atomics/races.cpp)
    target_link_libraries(atomic_functions_races_O${level} PRIVATE cuda_emulator::races)
    target_compile_options(atomic_functions_races_O${level} PRIVATE -O${level})
    add_test(NAME atomic_functions_races_O${level} COMMAND atomic_functions_races_O${level})
    add_executable(atomics_wide_races_O${level} tests/atomics_wide/races.cpp)
    target_link_libraries(atomics_wide_races_O${level} PRIVATE cuda_emulator::races)
    target_compile_options(atomics_wide_races_O${level} PRIVATE -O${level})
    add_test(NAME atomics_wide_races_O${level} COMMAND atomics_wide_races_O${level})
    add_executable(async_pipeline_races_O${level} tests/async_pipeline/races.cpp)
    target_link_libraries(async_pipeline_races_O${level} PRIVATE cuda_emulator::races)
    target_compile_options(async_pipeline_races_O${level} PRIVATE -O${level})
    add_test(NAME async_pipeline_races_O${level} COMMAND async_pipeline_races_O${level})
    set_tests_properties(async_pipeline_races_O${level} PROPERTIES TIMEOUT 120)
  endforeach()
  add_test(NAME race_order_faults COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/race_order/check.py" --faults "${CMAKE_CXX_COMPILER}" $<TARGET_FILE:cuda_emulator_sim>)
  set_tests_properties(race_order_faults PROPERTIES TIMEOUT 240)
  # cuda_pipeline.h and cuda_awbarrier.h, with the race check and without it.
  set(without_checked states)
  foreach(kind plain checked)
    add_executable(async_pipeline_${kind} tests/async_pipeline/check.cpp)
    add_test(NAME async_pipeline_${kind} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/async_pipeline/check.py" "$<TARGET_FILE:async_pipeline_${kind}>" ${without_${kind}})
    # check.py runs three programs at a time, twice, and stops each after 80 seconds: its own limit has to come first, as it says which one.
    set_tests_properties(async_pipeline_${kind} PROPERTIES TIMEOUT 240 PROCESSORS 3)
  endforeach()
  target_link_libraries(async_pipeline_plain PRIVATE cuda_emulator::cuda_emulator)
  target_link_libraries(async_pipeline_checked PRIVATE cuda_emulator::races)
  # From an address in one memory back to a pointer, and syncthreads_count, _and and _or, against a GB10.
  # Constant memory and __grid_constant__ parameters in unchanged kernels, with the marks of tools/constant_memory.py, against a GB10.
  add_test(NAME constant_address COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/constant_address/check.py" "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(constant_address PROPERTIES TIMEOUT 420 PROCESSORS 3)
  add_test(NAME address_lanes COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/address_lanes/check.py" "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(address_lanes PROPERTIES TIMEOUT 420 PROCESSORS 3)
  add_test(NAME address_back COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/address_back/check.py"
    "${CMAKE_CXX_COMPILER}" $<TARGET_FILE:cuda_emulator_sim> $<TARGET_FILE:cuda_emulator_races>)
  set_tests_properties(address_back PROPERTIES TIMEOUT 240)

  # The barrier of all blocks of a cooperative launch, against a GB10 with CUDA's this_grid().
  add_test(NAME grid_barrier COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/grid_barrier/check.py"
    "${CMAKE_CXX_COMPILER}" $<TARGET_FILE:cuda_emulator_sim> $<TARGET_FILE:cuda_emulator_races>)
  set_tests_properties(grid_barrier PROPERTIES TIMEOUT 240)

  # The block votes and the plain barrier as an order of memory. Without the race check nothing stops.
  foreach(kind O0 O3 off)
    add_executable(block_vote_races_${kind} tests/block_votes/races.cpp)
    add_test(NAME block_vote_races_${kind} COMMAND block_vote_races_${kind})
    set_tests_properties(block_vote_races_${kind} PROPERTIES TIMEOUT 120)
  endforeach()
  foreach(level 0 3)
    target_link_libraries(block_vote_races_O${level} PRIVATE cuda_emulator::races)
    target_compile_options(block_vote_races_O${level} PRIVATE -O${level})
  endforeach()
  target_link_libraries(block_vote_races_off PRIVATE cuda_emulator::cuda_emulator)
  add_executable(shared_races_off tests/shared_races/check.cpp)
  target_link_libraries(shared_races_off PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME shared_races_off COMMAND shared_races_off)
  add_executable(async_fibers_checked tests/async_source/fibers.cpp)
  target_link_libraries(async_fibers_checked PRIVATE cuda_emulator::races)
  add_test(NAME async_fibers_checked COMMAND async_fibers_checked)
  add_executable(async_first_report tests/async_source/first_report.cpp)
  target_link_libraries(async_first_report PRIVATE cuda_emulator::races)
  add_test(NAME async_first_report COMMAND async_first_report)
  foreach(level 0 3)
    add_executable(async_pending_O${level} tests/async_pending/check.cpp)
    target_link_libraries(async_pending_O${level} PRIVATE cuda_emulator::races)
    target_compile_options(async_pending_O${level} PRIVATE -O${level})
    add_test(NAME async_pending_O${level} COMMAND async_pending_O${level})
  endforeach()
  add_executable(async_source_plain tests/async_source/check.cpp)
  target_link_libraries(async_source_plain PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME async_source_plain COMMAND async_source_plain unreported)
  # The race check with one of its two looks at copies in flight switched off: `races_removed` has no look at a store, and
  # `races_unissued` none before a barrier. Each is linked in front of the race check, whose object is then not taken.
  file(READ "${CMAKE_CURRENT_SOURCE_DIR}/emu/shared_races.cpp" races_text)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/emu/shared_races.cpp")
  function(add_races_without name from to)
    string(REPLACE "${from}" "${to}" changed "${races_text}")
    if("${changed}" STREQUAL "${races_text}")
      message(FATAL_ERROR "emu/shared_races.cpp does not have the text that ${name} switches off: ${from}")
    endif()
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/${name}.cpp" "${changed}")
    add_library(${name} STATIC "${CMAKE_CURRENT_BINARY_DIR}/${name}.cpp")
    target_link_libraries(${name} PUBLIC cuda_emulator_sim)
    target_compile_options(${name} PRIVATE -fno-lto -fno-sanitize=thread)
  endfunction()
  add_races_without(races_removed "if (writes(kind)) check_sources(" "if (false) check_sources(")
  add_races_without(races_unissued "if (S.in_check || S.copying.empty()) return" "if (true) return")
  foreach(level 0 2 3)
    add_library(async_source_object_O${level} OBJECT tests/async_source/check.cpp)
    target_link_libraries(async_source_object_O${level} PRIVATE cuda_emulator::races)
    target_compile_options(async_source_object_O${level} PRIVATE -O${level})
    add_executable(async_source_O${level} $<TARGET_OBJECTS:async_source_object_O${level}>)
    target_link_libraries(async_source_O${level} PRIVATE cuda_emulator::races)
    add_executable(async_source_removed_O${level} $<TARGET_OBJECTS:async_source_object_O${level}>)
    target_link_libraries(async_source_removed_O${level} PRIVATE races_removed cuda_emulator::races)
    set_target_properties(async_source_O${level} async_source_removed_O${level} PROPERTIES LINKER_LANGUAGE CXX)
    add_test(NAME async_source_O${level} COMMAND async_source_O${level} stops)
    add_test(NAME async_source_removed_O${level} COMMAND async_source_removed_O${level} reported)
    add_library(async_barriers_object_O${level} OBJECT tests/async_barriers/check.cpp)
    target_link_libraries(async_barriers_object_O${level} PRIVATE cuda_emulator::races)
    target_compile_options(async_barriers_object_O${level} PRIVATE -O${level})
    add_executable(async_barriers_O${level} $<TARGET_OBJECTS:async_barriers_object_O${level}>)
    target_link_libraries(async_barriers_O${level} PRIVATE cuda_emulator::races)
    add_executable(async_barriers_unissued_O${level} $<TARGET_OBJECTS:async_barriers_object_O${level}>)
    target_link_libraries(async_barriers_unissued_O${level} PRIVATE races_unissued cuda_emulator::races)
    set_target_properties(async_barriers_O${level} async_barriers_unissued_O${level} PROPERTIES LINKER_LANGUAGE CXX)
    add_test(NAME async_barriers_O${level} COMMAND async_barriers_O${level})
    add_test(NAME async_barriers_unissued_O${level} COMMAND async_barriers_unissued_O${level} unissued)
  endforeach()
  # One source, linked with and without the check, with link-time optimization asked for, and with the check but one file
  # without it, or with one whose accesses the compiler does not report because -flto came last.
  add_executable(cp_async_plain tests/shared_races/cp_async.cpp)
  target_link_libraries(cp_async_plain PRIVATE cuda_emulator::cuda_emulator)
  add_executable(cp_async_checked tests/shared_races/cp_async.cpp)
  target_link_libraries(cp_async_checked PRIVATE cuda_emulator::races)
  add_library(cp_async_object OBJECT tests/shared_races/cp_async.cpp)
  target_link_libraries(cp_async_object PRIVATE cuda_emulator::cuda_emulator)
  target_compile_definitions(cp_async_object PRIVATE main=other_main)
  add_executable(cp_async_partly tests/shared_races/cp_async.cpp $<TARGET_OBJECTS:cp_async_object>)
  target_link_libraries(cp_async_partly PRIVATE cuda_emulator::races)
  add_executable(cp_async_lto tests/shared_races/cp_async.cpp)
  target_link_libraries(cp_async_lto PRIVATE cuda_emulator::races)
  set_target_properties(cp_async_lto PROPERTIES INTERPROCEDURAL_OPTIMIZATION ON)
  add_library(cp_async_silent_object OBJECT tests/shared_races/cp_async.cpp)
  target_link_libraries(cp_async_silent_object PRIVATE cuda_emulator::cuda_emulator)
  target_compile_options(cp_async_silent_object PRIVATE
    $<TARGET_PROPERTY:cuda_emulator_races,INTERFACE_COMPILE_OPTIONS> -flto)
  target_compile_definitions(cp_async_silent_object PRIVATE CUDA_EMU_SHARED_RACES main=other_main)
  add_executable(cp_async_silent tests/shared_races/cp_async.cpp $<TARGET_OBJECTS:cp_async_silent_object>)
  target_link_libraries(cp_async_silent PRIVATE cuda_emulator::races)
  foreach(kind plain checked lto partly silent)
    add_test(NAME shared_races_${kind} COMMAND "${CMAKE_COMMAND}" -DKIND=${kind} "-DPROGRAM=$<TARGET_FILE:cp_async_${kind}>"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/shared_races/cp_async.cmake")
  endforeach()
  # Launches in main, in constructors and before them. In the last program -flto came last.
  foreach(kind plain checked silent)
    add_executable(races_start_${kind} tests/shared_races/start.cpp)
    add_test(NAME shared_races_start_${kind} COMMAND "${CMAKE_COMMAND}" -DKIND=${kind} "-DPROGRAM=$<TARGET_FILE:races_start_${kind}>"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/shared_races/start.cmake")
  endforeach()
  target_link_libraries(races_start_plain PRIVATE cuda_emulator::cuda_emulator)
  target_link_libraries(races_start_checked PRIVATE cuda_emulator::races)
  add_library(races_lto_last INTERFACE)
  target_compile_options(races_lto_last INTERFACE -flto)
  target_link_libraries(races_start_silent PRIVATE cuda_emulator::races races_lto_last)
  # Another project uses the installed package, in Release with link-time optimization.
  add_test(NAME shared_races_package COMMAND "${CMAKE_COMMAND}" "-DEMULATOR_BUILD=${CMAKE_BINARY_DIR}"
    "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/shared_races_package" "-DCXX=${CMAKE_CXX_COMPILER}" "-DNM=${CMAKE_NM}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/shared_races/package.cmake")

  # Warps of a block at different __syncthreads() of the source.
  foreach(library cuda_emulator races)
    add_executable(barrier_sites_${library} tests/barrier_sites/check.cpp)
    target_link_libraries(barrier_sites_${library} PRIVATE cuda_emulator::${library})
    add_test(NAME barrier_sites_${library} COMMAND barrier_sites_${library})
    set_tests_properties(barrier_sites_${library} PROPERTIES TIMEOUT 120 FIXTURES_REQUIRED launch_inside)
  endforeach()

  add_executable(barrier_guard tests/barrier_guard/check.cpp)
  target_link_libraries(barrier_guard PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME barrier_guard_values COMMAND barrier_guard values)
  add_abort_test(warp_host "__syncwarp outside a running warp" barrier_guard)
  add_abort_test(guard_block_host "__syncthreads outside a running block" barrier_guard)
  add_abort_test(warp_generation "__syncwarp rendezvous generation mismatch" barrier_guard)
  add_abort_test(block_generation "block barrier rendezvous generation mismatch" barrier_guard)
  set_tests_properties(reject_guard_block_host reject_warp_generation reject_block_generation PROPERTIES TIMEOUT 5)
  foreach(mode warp_nonmember warp_zero)
    add_abort_test(${mode} "__syncwarp mask does not include the calling lane" barrier_guard)
  endforeach()
  foreach(mode warp_missing warp_loop warp_block)
    add_abort_test(${mode} "__syncwarp named lane did not reach the barrier" barrier_guard)
  endforeach()
  add_abort_test(warp_split "__syncwarp named lanes wait at different sites" barrier_guard)
  add_abort_test(warp_masks "__syncwarp named lanes disagree on the mask" barrier_guard)
  add_abort_test(warp_exchange "__syncwarp named lanes wait at different instructions" barrier_guard)
  add_abort_test(legacy_block "block barrier rendezvous missing arrivals; rebuild with the current emulator headers" barrier_guard)
  add_abort_test(legacy_warp "unlabelled __syncwarp; rebuild with the current emulator headers" barrier_guard)
  add_abort_test(block_split "threads of a block are at different barriers" barrier_guard)
  foreach(mode block_missing block_loop)
    add_abort_test(${mode} "some threads left the kernel, others wait at a barrier" barrier_guard)
  endforeach()
  foreach(mode scratch_before scratch_after)
    add_abort_test(${mode} "warp scratch does not support partial-mask __syncwarp" barrier_guard)
  endforeach()

  add_executable(adversarial_schedules tests/adversarial_schedules/check.cpp)
  target_link_libraries(adversarial_schedules PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME adversarial_schedules COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/adversarial_schedules/check.py" "$<TARGET_FILE:adversarial_schedules>")

  add_executable(block_order tests/block_order.cpp)
  target_link_libraries(block_order PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME block_order_values COMMAND block_order)
  add_abort_test(block_order_name "invalid block order" block_order)
  add_abort_test(block_order_seed "invalid block order" block_order)
  add_abort_test(block_order_size "too many blocks for seeded order" block_order)

  foreach(mode block_host block_callback)
    add_abort_test(${mode} "__syncthreads outside a running block")
    set_tests_properties(reject_${mode} PROPERTIES TIMEOUT 5)
  endforeach()
  add_abort_test(partial_barrier "some threads left the kernel, others wait at a barrier")
  foreach(mode split_barrier split_warp one_lane_barrier skipped_barrier called_barrier)
    add_abort_test(${mode} "threads of a block are at different barriers")
  endforeach()
  add_abort_test(divergent_warp "the lanes of a warp are at different instructions")
  add_abort_test(unwaited_copy "a thread ends with a cp.async it never waited for")
  add_abort_test(shared_overrun "a write past the block's shared memory")
  # With ccache in the build, what the inline PTX tests compile goes through it too. The programs always run.
  set(test_compiler "${CMAKE_CXX_COMPILER}")
  if(CMAKE_CXX_COMPILER_LAUNCHER MATCHES "ccache$")
    set(test_compiler "${CMAKE_CURRENT_BINARY_DIR}/cached_cxx/c++")
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/cached_cxx/text/c++"
      "#!/bin/sh\nexec python3 -IB \"${CMAKE_CURRENT_SOURCE_DIR}/tools/cached_cxx.py\" \"${CMAKE_CXX_COMPILER_LAUNCHER}\" \"${CMAKE_CXX_COMPILER}\" \"$@\"\n")
    file(COPY "${CMAKE_CURRENT_BINARY_DIR}/cached_cxx/text/c++" DESTINATION "${CMAKE_CURRENT_BINARY_DIR}/cached_cxx"
      FILE_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
  endif()
  add_test(NAME inline_ptx_atomic COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_atomic/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_atomic PROPERTIES TIMEOUT 420)
  add_test(NAME inline_ptx_atomic_add COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_atomic_add/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_atomic_add PROPERTIES TIMEOUT 420)
  add_test(NAME inline_ptx_relaxed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_relaxed/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>" "$<TARGET_FILE:cuda_emulator_races>")
  set_tests_properties(inline_ptx_relaxed PROPERTIES TIMEOUT 600)

  add_test(NAME inline_ptx_atom_f64 COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_atom_f64/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_atom_f64 PROPERTIES TIMEOUT 240)
  add_test(NAME inline_ptx_atom_generic COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_atom_generic/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_atom_generic PROPERTIES TIMEOUT 240)
  add_abort_test(plain_ptx "an instruction the emulator does not have")
  add_test(NAME inline_ptx_entry_param_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_entry_param/check.py"
    "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}")
  set_tests_properties(inline_ptx_entry_param_installed PROPERTIES TIMEOUT 250 RUN_SERIAL TRUE)
  add_test(NAME inline_ptx_local_displacement COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_local_displacement/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_local_displacement PROPERTIES TIMEOUT 180)
  add_test(NAME inline_ptx_address COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_address/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_address PROPERTIES TIMEOUT 420)
  add_test(NAME inline_ptx_generic_ldst COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_generic_ldst/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_generic_ldst PROPERTIES TIMEOUT 240)
  add_test(NAME inline_ptx_const_ld COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_const_ld/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_const_ld PROPERTIES TIMEOUT 240)
  add_test(NAME inline_ptx_cvt_int COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_cvt_int/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_cvt_int PROPERTIES TIMEOUT 240)
  add_test(NAME inline_ptx_mbarrier_neighbor COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_mbarrier/neighbor/check.py"
    "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  add_test(NAME inline_ptx_mbarrier_beside COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_mbarrier/beside/check.py"
    "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(inline_ptx_mbarrier_neighbor inline_ptx_mbarrier_beside PROPERTIES TIMEOUT 300 PROCESSORS 3)
  add_test(NAME inline_ptx_direct_copy COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_units/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_direct_copy PROPERTIES TIMEOUT 180)
  add_test(NAME inline_ptx_sreg COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_sreg/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_sreg PROPERTIES TIMEOUT 240)
  add_test(NAME inline_ptx_mbarrier COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_mbarrier/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_mbarrier PROPERTIES TIMEOUT 420)
  add_test(NAME inline_ptx_mbarrier_spellings COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_mbarrier/spellings/check.py"
    "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(inline_ptx_mbarrier_spellings PROPERTIES TIMEOUT 300 PROCESSORS 3)
  add_test(NAME inline_ptx_int_carry COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_int_carry/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_int_carry PROPERTIES TIMEOUT 240)
  add_test(NAME inline_ptx_mbarrier_late COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_mbarrier/late/check.py"
    "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(inline_ptx_mbarrier_late PROPERTIES TIMEOUT 300 PROCESSORS 3)
  add_test(NAME inline_ptx_bits COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_bits/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_bits PROPERTIES TIMEOUT 420)
  add_test(NAME inline_ptx_ue8m0_scales COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_ue8m0_scales/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_ue8m0_scales PROPERTIES TIMEOUT 240)
  add_test(NAME inline_ptx_int_arith COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_int_arith/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_int_arith PROPERTIES TIMEOUT 240)
  add_abort_test(volatile_ptx "an instruction the emulator does not have")
  add_test(NAME inline_ptx_extrema COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_extrema/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_extrema PROPERTIES TIMEOUT 240)
  add_test(NAME inline_ptx_isspacep_provenance COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_isspacep_provenance/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_isspacep_provenance PROPERTIES TIMEOUT 120)
  add_test(NAME inline_ptx_mov_pack COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_mov_pack/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_mov_pack PROPERTIES TIMEOUT 240)
  add_test(NAME inline_ptx_local_ldst COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_local_ldst/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_local_ldst PROPERTIES TIMEOUT 240)
  add_test(NAME inline_ptx_atom_scalar COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_atom_scalar/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_atom_scalar PROPERTIES TIMEOUT 240)
  add_test(NAME inline_ptx_mem_order COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_mem_order/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_mem_order PROPERTIES TIMEOUT 240)
  add_test(NAME inline_ptx_mem_order_cluster COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_mem_order_cluster/check.py" replay
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_mem_order_cluster PROPERTIES TIMEOUT 240)
  add_test(NAME inline_ptx_mem_order_cluster_handoff COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_mem_order_cluster/check.py" handoff
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_mem_order_cluster_handoff PROPERTIES TIMEOUT 240)
  add_test(NAME inline_ptx_mem_order_cluster_hinted COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_mem_order_cluster/check.py" hinted
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_mem_order_cluster_hinted PROPERTIES TIMEOUT 480)
  add_test(NAME inline_ptx_mem_order_cluster_faults COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_mem_order_cluster/check.py" faults
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_mem_order_cluster_faults PROPERTIES TIMEOUT 600)
  add_test(NAME inline_ptx_shared_ldst COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_shared_ldst/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_shared_ldst PROPERTIES TIMEOUT 240)
  add_test(NAME inline_ptx_shared_displacement COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_shared_displacement/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_shared_displacement PROPERTIES TIMEOUT 240)
  set(inline_ptx_test python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/inline_ptx/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  add_test(NAME inline_ptx_gb10 COMMAND ${inline_ptx_test})
  add_test(NAME inline_ptx_fail_closed COMMAND ${inline_ptx_test} --controls)
  add_test(NAME inline_ptx_underflow COMMAND ${inline_ptx_test} --tiny)
  set_tests_properties(inline_ptx_gb10 inline_ptx_fail_closed inline_ptx_underflow PROPERTIES TIMEOUT 180)
  add_test(NAME inline_ptx_approx COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_approx/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_approx PROPERTIES TIMEOUT 420)
  add_test(NAME inline_ptx_global_no_allocate_displacement COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_global_no_allocate_displacement/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_global_no_allocate_displacement PROPERTIES TIMEOUT 180)
  add_test(NAME inline_ptx_convert COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_convert/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_convert PROPERTIES TIMEOUT 300)
  add_test(NAME inline_ptx_global_nc_displacement COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_global_nc_displacement/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_global_nc_displacement PROPERTIES TIMEOUT 180)
  add_test(NAME inline_ptx_global_nc_cccl COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_global_nc_cccl/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_global_nc_cccl PROPERTIES TIMEOUT 240)
  add_test(NAME inline_ptx_global_ldst COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_global_ldst/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_global_ldst PROPERTIES TIMEOUT 240)
  add_test(NAME inline_ptx_atom_order COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_atom_order/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_atom_order PROPERTIES TIMEOUT 240)
  add_test(NAME inline_ptx_cache COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_cache/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_cache PROPERTIES TIMEOUT 240)
  add_test(NAME inline_ptx_generic_displacement COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_generic_displacement/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_generic_displacement PROPERTIES TIMEOUT 180)
  add_test(NAME inline_ptx_arithmetic COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_arithmetic/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_arithmetic PROPERTIES TIMEOUT 420)
  add_test(NAME inline_ptx_const_displacement COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_const_displacement/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_const_displacement PROPERTIES TIMEOUT 180)
  add_test(NAME inline_ptx_control_repeated COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_control/repeated/check.py"
    "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  add_test(NAME inline_ptx_int16_to_short COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_int16_to_short/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_int16_to_short PROPERTIES TIMEOUT 240)
  add_test(NAME inline_ptx_control_repeated_votes COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_control/repeated/check.py"
    "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" votes)
  set_tests_properties(inline_ptx_control_repeated inline_ptx_control_repeated_votes PROPERTIES TIMEOUT 300 PROCESSORS 3)
  add_test(NAME inline_ptx_default_rounding COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_default_rounding/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_default_rounding PROPERTIES TIMEOUT 420)
  add_test(NAME inline_ptx_control COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_control/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_control PROPERTIES TIMEOUT 420)
  # Experimental tools only. No instrumentation is linked into the library.
  set(ptx_trace_source "${CMAKE_CURRENT_SOURCE_DIR}/tools/ptx_trace")
  set(ptx_trace_binary "${CMAKE_CURRENT_BINARY_DIR}/ptx_trace")
  file(MAKE_DIRECTORY "${ptx_trace_binary}")
  function(ptx_observer target source)
    add_executable(ptx_trace_${target} "${ptx_trace_source}/${source}")
    target_link_libraries(ptx_trace_${target} PRIVATE cuda_emulator::sim)
    target_compile_options(ptx_trace_${target} PRIVATE -Wall -Wextra -Werror)
    if(NOT "${target}" STREQUAL "plain")
      target_compile_definitions(ptx_trace_${target} PRIVATE CUDA_EMULATOR_PTX_TRACE=1)
    endif()
  endfunction()

  ptx_observer(probe tests/probe.cpp)
  add_test(NAME inline_ptx_trace_counters COMMAND ptx_trace_probe)
  set_source_files_properties("${ptx_trace_source}/tests/flow.cu" PROPERTIES LANGUAGE CXX COMPILE_FLAGS "-x c++")
  foreach(mode IN ITEMS plain flow)
    ptx_observer(${mode} tests/flow.cu)
    target_compile_definitions(ptx_trace_${mode} PRIVATE CUDA_EMU_ATOMIC_ADD_U32)
    target_link_libraries(ptx_trace_${mode} PRIVATE atomic)
  endforeach()
  target_compile_definitions(ptx_trace_flow PRIVATE FLOW_REGS=14 FLOW_SMEM=512)
  add_test(NAME inline_ptx_trace_flow COMMAND python3 -IB "${ptx_trace_source}/tests/check.py"
           "$<TARGET_FILE:ptx_trace_flow>" "$<TARGET_FILE:ptx_trace_plain>")

  foreach(entry IN ITEMS transfer sweep)
    set(input "${ptx_trace_source}/tests/${entry}.ptx")
    set(output "${ptx_trace_binary}/${entry}.inc")
    add_custom_command(OUTPUT "${output}"
      COMMAND python3 -IB "${ptx_trace_source}/decode.py" "${input}" --entry "${entry}" -o "${output}"
      DEPENDS "${ptx_trace_source}/decode.py" "${input}" VERBATIM)
    ptx_observer(${entry} tests/driver.cpp)
    target_sources(ptx_trace_${entry} PRIVATE "${output}")
    target_include_directories(ptx_trace_${entry} PRIVATE "${ptx_trace_binary}")
  endforeach()
  target_compile_definitions(ptx_trace_transfer PRIVATE TRACE_REGS=18 TRACE_STATIC=2048)
  target_compile_definitions(ptx_trace_sweep PRIVATE SWEEP TRACE_REGS=40 TRACE_STATIC=0)
  add_test(NAME inline_ptx_trace_replay COMMAND python3 -IB "${ptx_trace_source}/tests/replay.py"
           "$<TARGET_FILE:ptx_trace_transfer>" "$<TARGET_FILE:ptx_trace_sweep>")
  set_tests_properties(inline_ptx_trace_flow inline_ptx_trace_replay PROPERTIES TIMEOUT 300)

  set(CUDA_EMULATOR_PTX_FIXTURE "" CACHE PATH "Optional pinned crate for the inline PTX production replay")
  if(CUDA_EMULATOR_PTX_FIXTURE)
    add_test(NAME inline_ptx_production COMMAND ${inline_ptx_test} --fixture "${CUDA_EMULATOR_PTX_FIXTURE}")
    set_tests_properties(inline_ptx_production PROPERTIES TIMEOUT 180)
    add_test(NAME inline_ptx_kernels COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_kernels/check.py"
      "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>"
      "${CUDA_EMULATOR_PTX_FIXTURE}")
    set_tests_properties(inline_ptx_kernels PROPERTIES TIMEOUT 300)
    add_test(NAME inline_ptx_router COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_units/check.py"
      "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>"
      "${CUDA_EMULATOR_PTX_FIXTURE}")
    set_tests_properties(inline_ptx_router PROPERTIES TIMEOUT 420)
  endif()

  add_test(NAME inline_ptx_warp_scattered COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_warp/scattered/check.py"
    "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(inline_ptx_warp_scattered PROPERTIES TIMEOUT 300 PROCESSORS 3)
  add_test(NAME inline_ptx_warp COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_warp/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
  set_tests_properties(inline_ptx_warp PROPERTIES TIMEOUT 420)
  foreach(part states copies reductions cluster loads stores maps tiles_cluster faults names stops races) # bulk copies and reductions, also of tensors, and the transactions of an mbarrier
    set(libraries "$<TARGET_FILE:cuda_emulator_sim>")
    if(part STREQUAL "races")
      set(libraries "$<TARGET_FILE:cuda_emulator_races>" "$<TARGET_FILE:cuda_emulator_sim>")
    endif()
    add_test(NAME inline_ptx_bulk_${part} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_bulk/check.py" ${part}
      "${test_compiler}" 1 ${libraries})
    set_tests_properties(inline_ptx_bulk_${part} PROPERTIES TIMEOUT 420)
  endforeach()
  foreach(part replay faults stops) # copies, barriers and rows in `__shared__` variables with a size of their own
    add_test(NAME shared_variables_${part} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/shared_variables/check.py" ${part}
      "${test_compiler}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "$<TARGET_FILE:cuda_emulator_races>")
    set_tests_properties(shared_variables_${part} PROPERTIES TIMEOUT 300)
  endforeach()
  foreach(part replay faults stops) # atomics, loads and stores at generic addresses from inline PTX
    add_test(NAME inline_ptx_generic_${part} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_generic/check.py" ${part}
      "${test_compiler}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "$<TARGET_FILE:cuda_emulator_races>")
    set_tests_properties(inline_ptx_generic_${part} PROPERTIES TIMEOUT 300)
  endforeach()
  foreach(part real whole casts shapes types stops faults refused) # CUDA Tile C++, which needs C++20
    add_test(NAME tile_cxx_${part} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/tile_cxx/check.py" ${part}
      "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>")
    set_tests_properties(tile_cxx_${part} PROPERTIES TIMEOUT 420)
  endforeach()
  foreach(part wmma memory faults names stops races) # wmma.load, wmma.store and wmma.mma, and small instructions of memory
    set(libraries "$<TARGET_FILE:cuda_emulator_sim>")
    if(part STREQUAL "races")
      set(libraries "$<TARGET_FILE:cuda_emulator_races>" "$<TARGET_FILE:cuda_emulator_sim>")
    endif()
    add_test(NAME inline_ptx_wmma_${part} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_wmma/check.py" ${part}
      "${CMAKE_CXX_COMPILER}" 1 ${libraries})
    set_tests_properties(inline_ptx_wmma_${part} PROPERTIES TIMEOUT 420)
  endforeach()
  foreach(part replay faults stops statements) # suld.b and sust.b, over the cases of the C++ surface test
    add_test(NAME inline_ptx_surface_${part} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_surface/check.py" ${part}
      "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>")
    set_tests_properties(inline_ptx_surface_${part} PROPERTIES TIMEOUT 420)
  endforeach()
  foreach(part reads faults stops statements) # tex and tld4, over the cases of the C++ texture test
    add_test(NAME inline_ptx_texture_${part} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_texture/check.py" ${part}
      "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>")
    set_tests_properties(inline_ptx_texture_${part} PROPERTIES TIMEOUT 420)
  endforeach()
  foreach(part plain clusters layouts faults statements) # the statements of <cuda/ptx>, without that header
    add_test(NAME cuda_ptx_${part} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda_ptx/check.py" ${part}
      "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>")
    set_tests_properties(cuda_ptx_${part} PROPERTIES TIMEOUT 420)
  endforeach()
  foreach(part products rows pipeline races loads operands names) # matrix products, row instructions and copies as nvcc's source has them
    set(libraries "$<TARGET_FILE:cuda_emulator_sim>")
    if(part MATCHES "^(races|loads)$")
      set(libraries "$<TARGET_FILE:cuda_emulator_races>" "$<TARGET_FILE:cuda_emulator_sim>")
    endif()
    add_test(NAME inline_ptx_tensor_${part} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_tensor/check.py" ${part}
      "${test_compiler}" "$<IF:$<CONFIG:Debug>,1,2>" ${libraries})
    set_tests_properties(inline_ptx_tensor_${part} PROPERTIES TIMEOUT 420)
  endforeach()
  add_abort_test(null_config "a launch without a configuration" launch_ex)
  add_abort_test(null_kernel "a launch without a kernel" launch_ex)
  add_abort_test(null_attributes "launch attributes are counted and not given" launch_ex)
  add_abort_test(unknown_attribute "a launch attribute the emulator does not have" launch_ex)
  foreach(mode empty_x empty_y empty_z empty_x_first empty_y_first empty_z_first)
    add_abort_test(${mode} "a launch of an empty grid" launch_ex)
  endforeach()
  foreach(mode grid_x grid_y grid_z grid_x_first grid_y_first grid_z_first)
    add_abort_test(${mode} "a larger grid than a device takes" launch_ex)
  endforeach()
  foreach(mode block_x block_y block_z block_product block_x_first)
    add_abort_test(${mode} "a larger block than a device takes" launch_ex)
  endforeach()
  foreach(mode block_x_0 block_y_0 block_z_0)
    add_abort_test(${mode} "a launch of empty blocks" launch_ex)
  endforeach()
  add_abort_test(smem_device "more shared memory than a block of the device may have" launch_ex)
  add_abort_test(smem_region "the test's shared region is too small" launch_ex)
  add_abort_test(nested "a launch from inside a kernel" launch_ex)
  add_abort_test(nested_null "a launch from inside a kernel" launch_ex)

  add_executable(dsub_rn tests/dsub_rn/check.cpp)
  target_link_libraries(dsub_rn PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME dsub_rn_edges COMMAND dsub_rn edges)

  # Replay measured words on the CPU. The capture kernel is manual only.
  add_executable(fp8_gb10 tests/fp8_gb10/check.cpp)
  target_link_libraries(fp8_gb10 PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME fp8_gb10_words COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp8_gb10/check.py" "$<TARGET_FILE:fp8_gb10>")
  set_tests_properties(fp8_gb10_words PROPERTIES TIMEOUT 60)

  foreach(format e4m3x2 e5m2x2 ue8m0x2)
    add_executable(${format}_values tests/${format}/check.cpp)
    target_link_libraries(${format}_values PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME ${format}_values COMMAND ${format}_values)
    set_tests_properties(${format}_values PROPERTIES TIMEOUT 60)
  endforeach()
  add_executable(e4m3x2_warp tests/e4m3x2/warp.cpp)
  target_link_libraries(e4m3x2_warp PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME e4m3x2_warp COMMAND e4m3x2_warp "${CMAKE_CURRENT_SOURCE_DIR}/tests/e4m3x2/gb10.txt")
  add_test(NAME ue8m0x2_gb10 COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/ue8m0x2/replay.py" "$<TARGET_FILE:ue8m0x2_values>")
  set_tests_properties(e4m3x2_warp ue8m0x2_gb10 PROPERTIES TIMEOUT 60)

  add_executable(tanh_approx tests/tanh_approx/check.cpp)
  target_link_libraries(tanh_approx PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME tanh_approx COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/tanh_approx/check.py" "$<TARGET_FILE:tanh_approx>")
  set_tests_properties(tanh_approx PROPERTIES TIMEOUT 60)

  add_executable(sqrt_bf16_rn tests/sqrt_bf16_rn/check.cpp)
  target_link_libraries(sqrt_bf16_rn PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME sqrt_bf16_rn_values COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/sqrt_bf16_rn/vectors.py" "$<TARGET_FILE:sqrt_bf16_rn>")
  add_executable(sqrt_bf16_probe tests/sqrt_bf16_rn/probe.cpp)
  target_link_libraries(sqrt_bf16_probe PRIVATE cuda_emulator::cuda_emulator)

  add_executable(tensor_inputs tests/tensor_inputs/check.cpp)
  target_link_libraries(tensor_inputs PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME tensor_input_values COMMAND tensor_inputs values)
  add_test(NAME tensor_input_nan_keys COMMAND tensor_inputs nan_keys)
  foreach(mode bf16_nan_lo bf16_nan_hi)
    add_abort_test(${mode} "NaN in finite E4M3 pair" tensor_inputs)
  endforeach()
  foreach(mode gather_null gather_unaligned)
    add_abort_test(${mode} "gather16 needs a nonnull aligned address" tensor_inputs)
  endforeach()
  foreach(mode gather_no_base gather_before gather_short gather_tail gather_wrap)
    add_abort_test(${mode} "gather16 outside allocation" tensor_inputs)
  endforeach()

  add_executable(bf16_gemm tests/bf16_gemm/kernel.cpp)
  target_link_libraries(bf16_gemm PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME bf16_gemm_values COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/bf16_gemm/check.py" "$<TARGET_FILE:bf16_gemm>")

  add_executable(bf16_strided tests/bf16_strided/kernel.cpp)
  target_link_libraries(bf16_strided PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME bf16_strided_values COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/bf16_strided/check.py" "$<TARGET_FILE:bf16_strided>")

  add_executable(tensor_cutoff tests/tensor_cutoff/kernel.cpp)
  target_link_libraries(tensor_cutoff PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME tensor_cutoff_frames COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/tensor_cutoff/check.py" "$<TARGET_FILE:tensor_cutoff>")

  add_executable(indexed_core tests/indexed_core/check.cpp)
  target_link_libraries(indexed_core PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME indexed_core_values COMMAND indexed_core values)
  add_abort_test(mask "the lanes in the mask of a vote, shuffle, reduction or match are at different instructions" indexed_core)
  add_abort_test(width "the width of a shuffle is no power of two up to 32" indexed_core)
  add_abort_test(caller "the mask of a shuffle does not have the calling lane" indexed_core)

  add_executable(atomic_add_u32 tests/atomic_add/check.cpp)
  target_link_libraries(atomic_add_u32 PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME atomic_add_values COMMAND atomic_add_u32 values)
  add_abort_test(atomic_host "atomicAdd outside a running fiber" atomic_add_u32)
  add_abort_test(atomic_null "atomicAdd needs an aligned word" atomic_add_u32)
  add_abort_test(atomic_unaligned "atomicAdd needs an aligned word" atomic_add_u32)
  add_abort_test(atomic_guard "atomicAdd outside launch shared memory" atomic_add_u32)
  add_abort_test(atomic_weights "atomicAdd to read-only weights" atomic_add_u32)

  add_executable(atomic_or_u32 tests/atomic_or/check.cpp)
  target_link_libraries(atomic_or_u32 PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME atomic_or_scalar COMMAND atomic_or_u32 scalar)
  add_test(NAME atomic_or_values COMMAND atomic_or_u32 values)
  add_abort_test(atomic_or_host "atomicOr outside a running fiber" atomic_or_u32)
  add_abort_test(atomic_or_null "atomicOr needs an aligned word" atomic_or_u32)
  add_abort_test(atomic_or_unaligned "atomicOr needs an aligned word" atomic_or_u32)
  add_abort_test(atomic_or_guard "atomicOr outside launch shared memory" atomic_or_u32)
  add_abort_test(atomic_or_weights "atomicOr to read-only weights" atomic_or_u32)

  add_executable(atomic_and_u32 tests/atomic_and/check.cpp)
  target_link_libraries(atomic_and_u32 PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME atomic_and_scalar COMMAND atomic_and_u32 scalar)
  add_test(NAME atomic_and_values COMMAND atomic_and_u32 values)
  add_abort_test(atomic_and_host "atomicAnd outside a running fiber" atomic_and_u32)
  add_abort_test(atomic_and_null "atomicAnd needs an aligned word" atomic_and_u32)
  add_abort_test(atomic_and_unaligned "atomicAnd needs an aligned word" atomic_and_u32)
  add_abort_test(atomic_and_guard "atomicAnd outside launch shared memory" atomic_and_u32)
  add_abort_test(atomic_and_weights "atomicAnd to read-only weights" atomic_and_u32)
  add_abort_test(atomic_and_overlap "atomicAnd to read-only weights" atomic_and_u32)

  add_executable(atomic_max_u32 tests/atomic_max/check.cpp)
  target_link_libraries(atomic_max_u32 PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME atomic_max_values COMMAND atomic_max_u32 values)
  add_abort_test(atomic_max_host "atomicMax outside a running fiber" atomic_max_u32)
  add_abort_test(atomic_max_null "atomicMax needs an aligned word" atomic_max_u32)
  add_abort_test(atomic_max_unaligned "atomicMax needs an aligned word" atomic_max_u32)
  add_abort_test(atomic_max_guard "atomicMax outside launch shared memory" atomic_max_u32)
  add_abort_test(atomic_max_weights "atomicMax to read-only weights" atomic_max_u32)
  add_abort_test(atomic_max_overlap "atomicMax to read-only weights" atomic_max_u32)

  # Blocks of a launch side by side, which wait for each other.
  add_executable(blocks_together tests/blocks_together/check.cpp)
  target_link_libraries(blocks_together PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME blocks_together COMMAND blocks_together)
  add_executable(blocks_together_races tests/blocks_together/races.cpp)
  target_link_libraries(blocks_together_races PRIVATE cuda_emulator::races)
  add_test(NAME blocks_together_races COMMAND blocks_together_races)
  set_tests_properties(blocks_together blocks_together_races PROPERTIES TIMEOUT 120 FIXTURES_REQUIRED launch_inside)

  # The number of a place in shared memory as a GB10 has it, with emu::device_shared_addresses.
  get_target_property(shared_base_sources cuda_emulator_sim SOURCES)
  add_test(NAME shared_base COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/shared_base/check.py" replay
    "${CMAKE_CXX_COMPILER}" $<TARGET_FILE:cuda_emulator_sim> ${shared_base_sources} WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  set_tests_properties(shared_base PROPERTIES TIMEOUT 240)

  # Clusters of blocks: the words of a GB10, all orders of small launches with the refusals, and the race check.
  add_executable(cluster_replay tests/cluster/replay.cpp)
  add_executable(cluster_check tests/cluster/check.cpp)
  add_executable(cluster_races tests/cluster/races.cpp)
  add_executable(cluster_launches tests/cluster/launches.cpp)
  add_executable(cluster_preferred tests/cluster/preferred.cpp)
  target_link_libraries(cluster_replay PRIVATE cuda_emulator::cuda_emulator)
  target_link_libraries(cluster_check PRIVATE cuda_emulator::cuda_emulator)
  target_link_libraries(cluster_races PRIVATE cuda_emulator::races)
  target_link_libraries(cluster_launches PRIVATE cuda_emulator::cuda_emulator)
  target_link_libraries(cluster_preferred PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME cluster_gb10 COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster/check.py" "$<TARGET_FILE:cluster_replay>")
  add_test(NAME cluster_check COMMAND cluster_check)
  add_test(NAME cluster_races COMMAND cluster_races)
  add_test(NAME cluster_launches COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster/launches.py" "$<TARGET_FILE:cluster_launches>")
  add_test(NAME cluster_preferred COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster/preferred.py" "$<TARGET_FILE:cluster_preferred>")
  # Standalone GB10 model, deliberately independent of the runtime.
  add_executable(cluster_occupancy_probe tests/cluster_occupancy/probe.cpp)
  target_compile_features(cluster_occupancy_probe PRIVATE cxx_std_17)
  add_test(NAME cluster_occupancy_replay COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_occupancy/check.py" "$<TARGET_FILE:cluster_occupancy_probe>")
  set_tests_properties(cluster_occupancy_replay PROPERTIES TIMEOUT 30)

  add_executable(thread_last_error_probe tests/thread_last_error/probe.cpp)
  target_compile_features(thread_last_error_probe PRIVATE cxx_std_17)
  target_link_libraries(thread_last_error_probe PRIVATE -pthread)
  add_test(NAME thread_last_error COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/thread_last_error/check.py" "$<TARGET_FILE:thread_last_error_probe>")
  set_tests_properties(thread_last_error PROPERTIES TIMEOUT 30)

  add_executable(cluster_dims tests/cluster_dims/check.cpp tests/cluster_dims/tu_a.cpp tests/cluster_dims/tu_b.cpp tests/cluster_dims/tu_c.cpp tests/cluster_dims/tu_control.cpp)
  target_link_libraries(cluster_dims PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME cluster_dims COMMAND cluster_dims "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_occupancy/gb10.txt")
  add_test(NAME cluster_dims_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dims/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_occupancy/gb10.txt")
  set_tests_properties(cluster_dims PROPERTIES TIMEOUT 120)
  set_tests_properties(cluster_dims_installed PROPERTIES TIMEOUT 150 RUN_SERIAL TRUE)
  add_executable(cluster_geometry_fixed tests/cluster_geometry_fixed/check.cpp)
  target_link_libraries(cluster_geometry_fixed PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME cluster_geometry_fixed COMMAND cluster_geometry_fixed "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_geometry_fixed/gb10.txt" "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_occupancy/gb10.txt")
  set_tests_properties(cluster_geometry_fixed PROPERTIES TIMEOUT 60)
  add_test(NAME cluster_nvcc_replay COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_nvcc_replay/check.py" "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties(cluster_gb10 cluster_check cluster_races cluster_launches cluster_preferred PROPERTIES TIMEOUT 120)
  set_tests_properties(cluster_nvcc_replay PROPERTIES TIMEOUT 150 RUN_SERIAL TRUE)

  # Atomic XOR, the add of 64 bits and the memory fences.
  add_executable(atomics_fence tests/atomics_fence/check.cpp)
  target_link_libraries(atomics_fence PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME atomics_fence COMMAND atomics_fence)

  set(CUDA_EMULATOR_LIBCUDACXX "" CACHE PATH "Path to CCCL / libcu++ include directory (e.g. /usr/local/cuda-13.5/include/cccl)")
  if(CUDA_EMULATOR_FIXTURES AND NOT CUDA_EMULATOR_LIBCUDACXX)
    # NVIDIA's open-source headers, so that these tests run on a machine without a toolkit too. See tests/cccl_headers.
    set(cccl_archive "${CMAKE_CURRENT_SOURCE_DIR}/tests/cccl_headers/cccl-3.5.0.tar.xz")
    set(cccl_sha256 90dd0ff461ec64a207be8e404686746f529488de2c26f393fb7886a7176799bb)
    file(SHA256 "${cccl_archive}" cccl_found)
    if(NOT cccl_found STREQUAL cccl_sha256)
      message(FATAL_ERROR "${cccl_archive} is not the expected file: ${cccl_found}")
    endif()
    # Outside the source tree, also if the build folder is in it: the tests of the installed package refuse each header from there.
    set(cccl_folder "${CMAKE_CURRENT_BINARY_DIR}")
    string(FIND "${CMAKE_CURRENT_BINARY_DIR}/" "${CMAKE_CURRENT_SOURCE_DIR}/" cccl_inside)
    if(cccl_inside EQUAL 0)
      set(cccl_folder "$ENV{TMPDIR}")
      if(NOT cccl_folder)
        set(cccl_folder /tmp)
      endif()
    endif()
    string(SHA256 cccl_build "${CMAKE_CURRENT_BINARY_DIR}") # a folder for each build
    string(SUBSTRING "${cccl_build}" 0 16 cccl_build)
    string(APPEND cccl_folder "/cuda-emulator-cccl-${cccl_build}")
    file(REMOVE_RECURSE "${cccl_folder}")
    if(EXISTS "${cccl_folder}")
      message(FATAL_ERROR "${cccl_folder} belongs to somebody else")
    endif()
    file(MAKE_DIRECTORY "${cccl_folder}")
    execute_process(COMMAND "${CMAKE_COMMAND}" -E tar xf "${cccl_archive}" WORKING_DIRECTORY "${cccl_folder}" RESULT_VARIABLE cccl_result)
    if(NOT cccl_result EQUAL 0)
      message(FATAL_ERROR "${cccl_archive} cannot be unpacked")
    endif()
    set(CUDA_EMULATOR_LIBCUDACXX "${cccl_folder}/cccl-3.5.0/include")
    # CUB and Thrust are in the bundle too: what needs them builds in hosted CI, and fails here if they are gone.
    add_test(NAME cccl_bundle COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cccl_headers/check.py" "${CMAKE_CXX_COMPILER}" "${CUDA_EMULATOR_LIBCUDACXX}")
    set_tests_properties(cccl_bundle PROPERTIES TIMEOUT 300)
  endif()
  # Lanes that wait in libcu++ for a later one. The first test needs no libcu++.
  add_test(NAME libcu_wait_header COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcu_wait/check.py" header "${CMAKE_CXX_COMPILER}" $<TARGET_FILE:cuda_emulator_sim>)
  set_tests_properties(libcu_wait_header PROPERTIES TIMEOUT 120)
  if(CUDA_EMULATOR_LIBCUDACXX)
    add_test(NAME libcu_wait COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcu_wait/check.py" replay "${CMAKE_CXX_COMPILER}" $<TARGET_FILE:cuda_emulator_sim> "${CUDA_EMULATOR_LIBCUDACXX}")
    add_test(NAME libcu_wait_races COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcu_wait/check.py" races "${CMAKE_CXX_COMPILER}" $<TARGET_FILE:cuda_emulator_sim> $<TARGET_FILE:cuda_emulator_races>
      "${CUDA_EMULATOR_LIBCUDACXX}")
    set_tests_properties(libcu_wait libcu_wait_races PROPERTIES TIMEOUT 420)

    set(libcudacxx_pcg_discard_check python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_pcg_discard/check.py")
    foreach(target libcudacxx_pcg_discard libcudacxx_pcg_discard_wrong_state)
      add_executable(${target} tests/libcudacxx_pcg_discard/check.cpp)
      target_link_libraries(${target} PRIVATE cuda_emulator::cuda_emulator)
      target_compile_definitions(${target} PRIVATE CCCL_DISABLE_FP16_SUPPORT)
      target_include_directories(${target} SYSTEM PRIVATE "${CUDA_EMULATOR_LIBCUDACXX}")
    endforeach()
    target_compile_definitions(libcudacxx_pcg_discard_wrong_state PRIVATE CUDA_EMU_PCG_DISCARD_FAULT_WRONG_STATE)
    add_test(NAME libcudacxx_pcg_discard_replay COMMAND ${libcudacxx_pcg_discard_check} "$<TARGET_FILE:libcudacxx_pcg_discard>")
    add_test(NAME libcudacxx_pcg_discard_wrong_state COMMAND ${libcudacxx_pcg_discard_check} --wrong-state "$<TARGET_FILE:libcudacxx_pcg_discard_wrong_state>")
    add_test(NAME libcudacxx_pcg_discard_installed COMMAND ${libcudacxx_pcg_discard_check} --installed "${CMAKE_BINARY_DIR}" "${CUDA_EMULATOR_LIBCUDACXX}")
    set_tests_properties(libcudacxx_pcg_discard_replay libcudacxx_pcg_discard_wrong_state libcudacxx_pcg_discard_installed PROPERTIES TIMEOUT 180)

    add_executable(libcudacxx_pcg tests/libcudacxx_pcg/check.cpp)
    target_link_libraries(libcudacxx_pcg PRIVATE cuda_emulator::cuda_emulator)
    target_compile_definitions(libcudacxx_pcg PRIVATE CCCL_DISABLE_FP16_SUPPORT)
    target_include_directories(libcudacxx_pcg SYSTEM PRIVATE "${CUDA_EMULATOR_LIBCUDACXX}")
    add_test(NAME libcudacxx_pcg COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_pcg/check.py" "$<TARGET_FILE:libcudacxx_pcg>" legacy ascending descending interleaved:3)
    add_test(NAME libcudacxx_pcg_refused COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_pcg/check.py" --refused "${CMAKE_CXX_COMPILER}" "${CUDA_EMULATOR_LIBCUDACXX}")
    add_test(NAME libcudacxx_pcg_changed_seed COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_pcg/check.py" --changed-seed "${CMAKE_CXX_COMPILER}" "${CUDA_EMULATOR_LIBCUDACXX}")
    add_test(NAME libcudacxx_pcg_installed COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_pcg/check.py" --installed "${CMAKE_BINARY_DIR}" "${CUDA_EMULATOR_LIBCUDACXX}")
    add_test(NAME cuda_ptx_header COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda_ptx/check.py" header
      "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}") # the functions of the header itself
    set_tests_properties(cuda_ptx_header PROPERTIES TIMEOUT 420)
    foreach(part replay faults stops) # CUB and Thrust, their own kernels
      if(EXISTS "${CUDA_EMULATOR_LIBCUDACXX}/cub/cub.cuh")
        add_test(NAME cccl_${part} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cccl/check.py" ${part}
          "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}")
        set_tests_properties(cccl_${part} PROPERTIES TIMEOUT 600)
      else()
        message(STATUS "cccl_${part} is left out: ${CUDA_EMULATOR_LIBCUDACXX} has no CUB")
      endif()
      if(part STREQUAL "stops" OR EXISTS "${CUDA_EMULATOR_LIBCUDACXX}/cub/cub.cuh") # <cuda/buffer> of the two others takes a header of CUB
        add_test(NAME cuda_cxx_${part} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda_cxx/check.py" ${part} # CUDA's C++ runtime
          "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}")
        set_tests_properties(cuda_cxx_${part} PROPERTIES TIMEOUT 600)
      else()
        message(STATUS "cuda_cxx_${part} is left out: ${CUDA_EMULATOR_LIBCUDACXX} has no CUB")
      endif()
    endforeach()
    add_test(NAME nvcc_libcu_matrix COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/nvcc_libcu_matrix/check.py" "${CMAKE_BINARY_DIR}" "${CUDA_EMULATOR_LIBCUDACXX}" "${CMAKE_CXX_COMPILER}")
    set_tests_properties(libcudacxx_pcg libcudacxx_pcg_refused libcudacxx_pcg_changed_seed libcudacxx_pcg_installed nvcc_libcu_matrix PROPERTIES TIMEOUT 120)

    add_executable(libcudacxx_format tests/libcudacxx_format/check.cpp)
    target_link_libraries(libcudacxx_format PRIVATE cuda_emulator::cuda_emulator)
    target_compile_definitions(libcudacxx_format PRIVATE CCCL_DISABLE_FP16_SUPPORT)
    target_include_directories(libcudacxx_format SYSTEM PRIVATE "${CUDA_EMULATOR_LIBCUDACXX}")
    add_test(NAME libcudacxx_format COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_format/check.py" "$<TARGET_FILE:libcudacxx_format>" legacy ascending descending interleaved:3)
    add_test(NAME libcudacxx_format_refused COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_format/check.py" --refused "${CMAKE_CXX_COMPILER}" "${CUDA_EMULATOR_LIBCUDACXX}")
    add_test(NAME libcudacxx_format_fault COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_format/check.py" --fault "${CMAKE_CXX_COMPILER}" "${CUDA_EMULATOR_LIBCUDACXX}")
    add_test(NAME libcudacxx_format_installed COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_format/check.py" --installed "${CMAKE_BINARY_DIR}" "${CUDA_EMULATOR_LIBCUDACXX}")
    set_tests_properties(libcudacxx_format libcudacxx_format_refused libcudacxx_format_fault libcudacxx_format_installed PROPERTIES TIMEOUT 120)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME libcudacxx_fpclass COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_fpclass/check.py" "${CUDA_EMULATOR_LIBCUDACXX}")
    add_test(NAME libcudacxx_fpclass_installed COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_fpclass/check.py" "${CUDA_EMULATOR_LIBCUDACXX}" "${CMAKE_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(libcudacxx_fpclass libcudacxx_fpclass_installed PROPERTIES TIMEOUT 180 PROCESSORS 4)
    # libcu++ with CCCL's FP16 and BF16 support on, behind nvcc.h: limits, classes and bit casts of __half and __nv_bfloat16, four builds at a time.
    add_test(NAME libcudacxx_extended_float COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_extended_float/check.py"
      "${CMAKE_CXX_COMPILER}" $<TARGET_FILE:cuda_emulator_sim> "${CUDA_EMULATOR_LIBCUDACXX}")
    set_tests_properties(libcudacxx_extended_float PROPERTIES TIMEOUT 180 PROCESSORS 4)

    set(libcudacxx_bit_check python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_bit/check.py")
    foreach(target libcudacxx_bit libcudacxx_bit_wrong_value)
      add_executable(${target} tests/libcudacxx_bit/check.cpp)
      target_link_libraries(${target} PRIVATE cuda_emulator::cuda_emulator)
      target_compile_definitions(${target} PRIVATE CCCL_DISABLE_FP16_SUPPORT CUDA_EMU_ENABLE_VECTORS)
      target_include_directories(${target} SYSTEM PRIVATE "${CUDA_EMULATOR_LIBCUDACXX}")
    endforeach()
    target_compile_definitions(libcudacxx_bit_wrong_value PRIVATE CUDA_EMU_BIT_FAULT_WRONG_VALUE)
    add_test(NAME libcudacxx_bit_replay COMMAND ${libcudacxx_bit_check} "$<TARGET_FILE:libcudacxx_bit>")
    add_test(NAME libcudacxx_bit_wrong_value COMMAND ${libcudacxx_bit_check} --wrong-value "$<TARGET_FILE:libcudacxx_bit_wrong_value>")
    add_test(NAME libcudacxx_bit_wrong_signatures COMMAND ${libcudacxx_bit_check} --wrong-signatures "${CMAKE_CXX_COMPILER}" "${CUDA_EMULATOR_LIBCUDACXX}")
    add_test(NAME libcudacxx_bit_installed COMMAND ${libcudacxx_bit_check} --installed "${CMAKE_BINARY_DIR}" "${CUDA_EMULATOR_LIBCUDACXX}" "${CMAKE_CXX_COMPILER}")
    set_tests_properties(libcudacxx_bit_replay libcudacxx_bit_wrong_value libcudacxx_bit_wrong_signatures libcudacxx_bit_installed PROPERTIES TIMEOUT 180)

    set(libcudacxx_tuple_check python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_tuple/check.py")
    foreach(target libcudacxx_tuple libcudacxx_tuple_wrong_overload)
      add_executable(${target} tests/libcudacxx_tuple/check.cpp)
      target_link_libraries(${target} PRIVATE cuda_emulator::cuda_emulator)
      target_compile_definitions(${target} PRIVATE CCCL_DISABLE_FP16_SUPPORT CUDA_EMU_ENABLE_VECTORS)
      target_include_directories(${target} SYSTEM PRIVATE "${CUDA_EMULATOR_LIBCUDACXX}")
    endforeach()
    target_compile_definitions(libcudacxx_tuple_wrong_overload PRIVATE CUDA_EMU_TUPLE_FAULT_WRONG_OVERLOAD)
    add_test(NAME libcudacxx_tuple_replay COMMAND ${libcudacxx_tuple_check} "$<TARGET_FILE:libcudacxx_tuple>")
    add_test(NAME libcudacxx_tuple_wrong_overload COMMAND ${libcudacxx_tuple_check} --wrong-overload "$<TARGET_FILE:libcudacxx_tuple_wrong_overload>")
    add_test(NAME libcudacxx_tuple_wrong_signatures COMMAND ${libcudacxx_tuple_check} --wrong-signatures "${CMAKE_CXX_COMPILER}" "${CUDA_EMULATOR_LIBCUDACXX}")
    add_test(NAME libcudacxx_tuple_installed COMMAND ${libcudacxx_tuple_check} --installed "${CMAKE_BINARY_DIR}" "${CUDA_EMULATOR_LIBCUDACXX}" "${CMAKE_CXX_COMPILER}")
    set_tests_properties(libcudacxx_tuple_replay libcudacxx_tuple_wrong_overload libcudacxx_tuple_wrong_signatures libcudacxx_tuple_installed PROPERTIES TIMEOUT 180)

    set(libcudacxx_span_check python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_span/check.py")
    foreach(target libcudacxx_span libcudacxx_span_wrong_offset)
      add_executable(${target} tests/libcudacxx_span/check.cpp)
      target_link_libraries(${target} PRIVATE cuda_emulator::cuda_emulator)
      target_compile_definitions(${target} PRIVATE CCCL_DISABLE_FP16_SUPPORT CUDA_EMU_ENABLE_VECTORS)
      target_include_directories(${target} SYSTEM PRIVATE "${CUDA_EMULATOR_LIBCUDACXX}")
    endforeach()
    target_compile_definitions(libcudacxx_span_wrong_offset PRIVATE CUDA_EMU_SPAN_FAULT_WRONG_OFFSET)
    add_test(NAME libcudacxx_span_replay COMMAND ${libcudacxx_span_check} "$<TARGET_FILE:libcudacxx_span>")
    add_test(NAME libcudacxx_span_wrong_offset COMMAND ${libcudacxx_span_check} --wrong-offset "$<TARGET_FILE:libcudacxx_span_wrong_offset>")
    add_test(NAME libcudacxx_span_invalid_conversions COMMAND ${libcudacxx_span_check} --invalid-conversions "${CMAKE_CXX_COMPILER}" "${CUDA_EMULATOR_LIBCUDACXX}")
    add_test(NAME libcudacxx_span_installed COMMAND ${libcudacxx_span_check} --installed "${CMAKE_BINARY_DIR}" "${CUDA_EMULATOR_LIBCUDACXX}" "${CMAKE_CXX_COMPILER}")
    set_tests_properties(libcudacxx_span_replay libcudacxx_span_wrong_offset libcudacxx_span_invalid_conversions libcudacxx_span_installed PROPERTIES TIMEOUT 180)

    set(libcudacxx_pair_check python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_pair/check.py")
    foreach(target libcudacxx_pair libcudacxx_pair_swapped)
      add_executable(${target} tests/libcudacxx_pair/check.cpp)
      target_link_libraries(${target} PRIVATE cuda_emulator::cuda_emulator)
      target_compile_definitions(${target} PRIVATE CCCL_DISABLE_FP16_SUPPORT CUDA_EMU_ENABLE_VECTORS)
      target_include_directories(${target} SYSTEM PRIVATE "${CUDA_EMULATOR_LIBCUDACXX}")
    endforeach()
    target_compile_definitions(libcudacxx_pair_swapped PRIVATE CUDA_EMU_PAIR_FAULT_SWAPPED_ELEMENT)
    add_test(NAME libcudacxx_pair_replay COMMAND ${libcudacxx_pair_check} "$<TARGET_FILE:libcudacxx_pair>")
    add_test(NAME libcudacxx_pair_swapped COMMAND ${libcudacxx_pair_check} --swapped "$<TARGET_FILE:libcudacxx_pair_swapped>")
    add_test(NAME libcudacxx_pair_wrong_signatures COMMAND ${libcudacxx_pair_check} --wrong-signatures "${CMAKE_CXX_COMPILER}" "${CUDA_EMULATOR_LIBCUDACXX}")
    add_test(NAME libcudacxx_pair_installed COMMAND ${libcudacxx_pair_check} --installed "${CMAKE_BINARY_DIR}" "${CUDA_EMULATOR_LIBCUDACXX}" "${CMAKE_CXX_COMPILER}")
    set_tests_properties(libcudacxx_pair_replay libcudacxx_pair_swapped libcudacxx_pair_wrong_signatures libcudacxx_pair_installed PROPERTIES TIMEOUT 180)

    set(libcudacxx_chrono_duration_check python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_chrono_duration/check.py")
    foreach(target libcudacxx_chrono_duration libcudacxx_chrono_duration_wrong_ratio)
      add_executable(${target} tests/libcudacxx_chrono_duration/check.cpp)
      target_link_libraries(${target} PRIVATE cuda_emulator::cuda_emulator)
      target_compile_definitions(${target} PRIVATE CCCL_DISABLE_FP16_SUPPORT CUDA_EMU_ENABLE_VECTORS)
      target_include_directories(${target} SYSTEM PRIVATE "${CUDA_EMULATOR_LIBCUDACXX}")
    endforeach()
    target_compile_definitions(libcudacxx_chrono_duration_wrong_ratio PRIVATE CUDA_EMU_CHRONO_FAULT_WRONG_RATIO)
    add_test(NAME libcudacxx_chrono_duration_replay COMMAND ${libcudacxx_chrono_duration_check} "$<TARGET_FILE:libcudacxx_chrono_duration>")
    add_test(NAME libcudacxx_chrono_duration_wrong_ratio COMMAND ${libcudacxx_chrono_duration_check} --wrong-ratio "$<TARGET_FILE:libcudacxx_chrono_duration_wrong_ratio>")
    add_test(NAME libcudacxx_chrono_duration_wrong_signatures COMMAND ${libcudacxx_chrono_duration_check} --wrong-signatures "${CMAKE_CXX_COMPILER}" "${CUDA_EMULATOR_LIBCUDACXX}")
    add_test(NAME libcudacxx_chrono_duration_installed COMMAND ${libcudacxx_chrono_duration_check} --installed "${CMAKE_BINARY_DIR}" "${CUDA_EMULATOR_LIBCUDACXX}" "${CMAKE_CXX_COMPILER}")
    set_tests_properties(libcudacxx_chrono_duration_replay libcudacxx_chrono_duration_wrong_ratio libcudacxx_chrono_duration_wrong_signatures libcudacxx_chrono_duration_installed PROPERTIES TIMEOUT 180)

    set(libcudacxx_span_as_bytes_check python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_span_as_bytes/check.py")
    foreach(target libcudacxx_span_as_bytes libcudacxx_span_as_bytes_wrong_extent)
      add_executable(${target} tests/libcudacxx_span_as_bytes/check.cpp)
      target_link_libraries(${target} PRIVATE cuda_emulator::cuda_emulator)
      target_compile_definitions(${target} PRIVATE CCCL_DISABLE_FP16_SUPPORT CUDA_EMU_ENABLE_VECTORS)
      target_include_directories(${target} SYSTEM PRIVATE "${CUDA_EMULATOR_LIBCUDACXX}")
    endforeach()
    target_compile_definitions(libcudacxx_span_as_bytes_wrong_extent PRIVATE CUDA_EMU_SPANAB_FAULT_WRONG_EXTENT)
    add_test(NAME libcudacxx_span_as_bytes_replay COMMAND ${libcudacxx_span_as_bytes_check} "$<TARGET_FILE:libcudacxx_span_as_bytes>")
    add_test(NAME libcudacxx_span_as_bytes_wrong_extent COMMAND ${libcudacxx_span_as_bytes_check} --wrong-extent "$<TARGET_FILE:libcudacxx_span_as_bytes_wrong_extent>")
    add_test(NAME libcudacxx_span_as_bytes_wrong_signatures COMMAND ${libcudacxx_span_as_bytes_check} --wrong-signatures "${CMAKE_CXX_COMPILER}" "${CUDA_EMULATOR_LIBCUDACXX}")
    add_test(NAME libcudacxx_span_as_bytes_installed COMMAND ${libcudacxx_span_as_bytes_check} --installed "${CMAKE_BINARY_DIR}" "${CUDA_EMULATOR_LIBCUDACXX}" "${CMAKE_CXX_COMPILER}")
    set_tests_properties(libcudacxx_span_as_bytes_replay libcudacxx_span_as_bytes_wrong_extent libcudacxx_span_as_bytes_wrong_signatures libcudacxx_span_as_bytes_installed PROPERTIES TIMEOUT 180)

    set(libcudacxx_bit_cast_constexpr_array_check python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_bit_cast_constexpr_array/check.py")
    foreach(target libcudacxx_bit_cast_constexpr_array libcudacxx_bit_cast_constexpr_array_sign_flip)
      add_executable(${target} tests/libcudacxx_bit_cast_constexpr_array/check.cpp)
      target_link_libraries(${target} PRIVATE cuda_emulator::cuda_emulator)
      set_target_properties(${target} PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
      target_compile_definitions(${target} PRIVATE CCCL_DISABLE_FP16_SUPPORT CUDA_EMU_ENABLE_VECTORS)
      target_include_directories(${target} SYSTEM PRIVATE "${CUDA_EMULATOR_LIBCUDACXX}")
    endforeach()
    target_compile_definitions(libcudacxx_bit_cast_constexpr_array_sign_flip PRIVATE CUDA_EMU_BCCE_FAULT_SIGN_FLIP)
    add_test(NAME libcudacxx_bit_cast_constexpr_array_replay COMMAND ${libcudacxx_bit_cast_constexpr_array_check} "$<TARGET_FILE:libcudacxx_bit_cast_constexpr_array>")
    add_test(NAME libcudacxx_bit_cast_constexpr_array_sign_flip COMMAND ${libcudacxx_bit_cast_constexpr_array_check} --sign-flip "$<TARGET_FILE:libcudacxx_bit_cast_constexpr_array_sign_flip>")
    add_test(NAME libcudacxx_bit_cast_constexpr_array_wrong_signatures COMMAND ${libcudacxx_bit_cast_constexpr_array_check} --wrong-signatures "${CMAKE_CXX_COMPILER}" "${CUDA_EMULATOR_LIBCUDACXX}")
    add_test(NAME libcudacxx_bit_cast_constexpr_array_installed COMMAND ${libcudacxx_bit_cast_constexpr_array_check} --installed "${CMAKE_BINARY_DIR}" "${CUDA_EMULATOR_LIBCUDACXX}" "${CMAKE_CXX_COMPILER}")
    set_tests_properties(libcudacxx_bit_cast_constexpr_array_replay libcudacxx_bit_cast_constexpr_array_sign_flip libcudacxx_bit_cast_constexpr_array_wrong_signatures libcudacxx_bit_cast_constexpr_array_installed PROPERTIES TIMEOUT 180)
  endif()

  add_executable(vector_types tests/vector_types/check.cpp)
  target_link_libraries(vector_types PRIVATE cuda_emulator::cuda_emulator)
  target_compile_definitions(vector_types PRIVATE CUDA_EMU_ENABLE_VECTORS)
  add_test(NAME vector_types COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/vector_types/check.py" "$<TARGET_FILE:vector_types>")
  add_test(NAME vector_types_switches COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/vector_types/check.py" --switches "${CMAKE_CXX_COMPILER}")
  set_tests_properties(vector_types vector_types_switches PROPERTIES TIMEOUT 120)

  add_executable(kernel_names tests/kernel_names/check.cpp)
  target_link_libraries(kernel_names PRIVATE cuda_emulator::cuda_emulator)
  target_compile_definitions(kernel_names PRIVATE CUDA_EMU_MAKE_FLOAT4 CUDA_EMU_NOINLINE)
  add_test(NAME kernel_names COMMAND kernel_names)
  add_test(NAME kernel_names_switches COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/kernel_names/verify.py" "${CMAKE_CXX_COMPILER}")
  set_tests_properties(kernel_names_switches PROPERTIES TIMEOUT 90)

  # Source with CUDA's own names and headers alone, behind `-include nvcc.h`.
  add_test(NAME nvcc_names COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/nvcc_names/check.py" names "${CMAKE_CXX_COMPILER}")
  add_test(NAME nvcc_kernel COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/nvcc_names/check.py" values "${CMAKE_CXX_COMPILER}" "$<TARGET_FILE:cuda_emulator_sim>")
  add_test(NAME nvcc_optin_matrix COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/nvcc_optin_matrix/check.py" "${CMAKE_BINARY_DIR}" "${CMAKE_CXX_COMPILER}")
  set_tests_properties(nvcc_names nvcc_kernel nvcc_optin_matrix PROPERTIES TIMEOUT 180)

  # Kernels that nvcc and this compiler both take, against what a GB10 gave.
  foreach(fixture source ldg cvta warp_reduce warp_match)
    add_test(NAME gb10_replay_${fixture} COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/gb10_replay/replay.py" ${fixture} "${CMAKE_CXX_COMPILER}" "$<TARGET_FILE:cuda_emulator_sim>")
    set_tests_properties(gb10_replay_${fixture} PROPERTIES TIMEOUT 300)
  endforeach()

  add_executable(float_bits tests/float_bits/check.cpp)
  target_link_libraries(float_bits PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME float_bits COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/float_bits/check.py" "$<TARGET_FILE:float_bits>")
  set_tests_properties(float_bits PROPERTIES TIMEOUT 30)

  add_executable(cast_and_trap tests/cast_and_trap/check.cpp)
  target_link_libraries(cast_and_trap PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME int_as_float COMMAND cast_and_trap int_as_float)
  add_abort_test(trap_kernel "the kernel called __trap" cast_and_trap)
  add_abort_test(trap_host "the kernel called __trap" cast_and_trap)

  # What a GB10 does at __brkpt and each event of __prof_trigger, and what the switch of these names declares.
  add_executable(debug_names tests/debug_names/check.cpp)
  target_link_libraries(debug_names PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME debug_names COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/debug_names/verify.py" "${CMAKE_CXX_COMPILER}" "$<TARGET_FILE:debug_names>")
  set_tests_properties(debug_names PROPERTIES TIMEOUT 120)

  add_executable(double_rn tests/double_rn/check.cpp)
  target_link_libraries(double_rn PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME double_rn_edges COMMAND double_rn edges)

  add_executable(ddiv_rn tests/ddiv_rn/check.cpp)
  target_compile_definitions(ddiv_rn PRIVATE CUDA_EMU_ENABLE_DDIV_RN)
  target_link_libraries(ddiv_rn PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME ddiv_rn_edges COMMAND ddiv_rn)

  # Callers that are not built like the library.
  function(add_build_test mode diagnostic option)
    set(source "${CMAKE_CURRENT_BINARY_DIR}/${mode}.cpp")
    configure_file(tests/api.cpp "${source}" COPYONLY)
    add_executable("${mode}" "${source}")
    set_source_files_properties("${source}" PROPERTIES COMPILE_OPTIONS "${option}") # behind the library's own
    target_link_libraries("${mode}" PRIVATE cuda_emulator::cuda_emulator)
    add_abort_test("${mode}" "${diagnostic}" "${mode}")
  endfunction()

  add_build_test(other_layout "the library was built with other headers or another C++ library layout than its caller"
    -D_GLIBCXX_DEBUG)
  file(READ emu/api.h next_abi)
  string(REPLACE "EMULATOR_ABI 2" "EMULATOR_ABI 3" next_abi "${next_abi}")
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/next_abi/api.h" "${next_abi}")
  add_build_test(other_abi_number "the library was built with other headers or another C++ library layout than its caller"
    "")
  target_include_directories(other_abi_number BEFORE PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/next_abi")
  if(CMAKE_SYSTEM_PROCESSOR STREQUAL "aarch64") # its base instructions have a fused one; those of x86-64 do not
    add_build_test(fused_sums "the caller is built without -ffp-contract=off" "-O2;-ffp-contract=fast")
  endif()

  add_executable(align tests/align/check.cpp)
  target_link_libraries(align PRIVATE cuda_emulator::cuda_emulator)
  target_compile_options(align PRIVATE -Werror)
  add_test(NAME align COMMAND align)

  add_executable(integer_functions tests/integer/check.cpp)
  target_link_libraries(integer_functions PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME integer_functions COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/integer/check.py" "$<TARGET_FILE:integer_functions>")
  set_tests_properties(integer_functions PROPERTIES TIMEOUT 90)
  add_abort_test(integer_base "__fns needs a base from 0 to 31" integer_functions)

  add_executable(vector_dot tests/vector_dot/cpu.cpp)
  target_link_libraries(vector_dot PRIVATE cuda_emulator::cuda_emulator)
  target_compile_definitions(vector_dot PRIVATE CUDA_EMU_ENABLE_VECTORS)
  add_test(NAME vector_dot COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/vector_dot/check.py" "$<TARGET_FILE:vector_dot>")
  set_tests_properties(vector_dot PROPERTIES TIMEOUT 30)

  add_executable(atomic_functions tests/atomics/check.cpp)
  target_link_libraries(atomic_functions PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME atomic_functions COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/atomics/check.py" "$<TARGET_FILE:atomic_functions>")
  set_tests_properties(atomic_functions PROPERTIES TIMEOUT 90)
  add_abort_test(atomics_host "atomicMin outside a running fiber" atomic_functions)
  add_abort_test(atomics_null "atomicInc needs an aligned word" atomic_functions)
  add_abort_test(atomics_unaligned "atomicCAS_block needs an aligned word" atomic_functions)
  add_abort_test(atomics_guard "atomicAdd_system outside launch shared memory" atomic_functions)
  add_abort_test(atomics_weights "atomicExch to read-only weights" atomic_functions)
  add_executable(atomics_wide tests/atomics_wide/check.cpp)
  target_link_libraries(atomics_wide PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME atomics_wide COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/atomics_wide/check.py" "$<TARGET_FILE:atomics_wide>")
  add_abort_test(atomics_wide_host "atomicAdd outside a running fiber" atomics_wide)
  add_abort_test(atomics_wide_unaligned "atomicAdd needs an aligned word" atomics_wide)
  add_abort_test(atomics_wide_unaligned128 "atomicCAS needs an aligned word" atomics_wide)
  add_abort_test(atomics_wide_float2 "atomicAdd on float2 or float4 in shared memory, where a device has none" atomics_wide)
  add_abort_test(atomics_wide_guard "atomicExch_block outside launch shared memory" atomics_wide)
  add_abort_test(atomics_wide_weights "atomicAdd to read-only weights" atomics_wide)
  # The same functions, and those of tests/atomics, on the shared memory of another block of the cluster.
  add_executable(atomics_cluster tests/atomics_wide/cluster.cpp)
  add_executable(atomics_cluster_narrow tests/atomics_wide/cluster.cpp)
  target_compile_definitions(atomics_cluster_narrow PRIVATE NARROW)
  foreach(program atomics_cluster atomics_cluster_narrow)
    target_link_libraries(${program} PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME ${program} COMMAND ${program})
  endforeach()
  add_abort_test(atomics_cluster_fp16 "atomicAdd on a pair of 16-bit numbers in the shared memory of another block, where a GB10 adds the two words as integers" atomics_cluster)
  add_abort_test(atomics_cluster_bf16 "atomicAdd on a pair of 16-bit numbers in the shared memory of another block, where a GB10 adds the two words as integers" atomics_cluster)

  # The atomics of 128 bits: the types that they take, the functions on void*, which half is which, and what is beside the word.
  add_test(NAME atomics_128 COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/atomics_128/check.py" run "${CMAKE_CXX_COMPILER}" $<TARGET_FILE:cuda_emulator_sim>)
  set_tests_properties(atomics_128 PROPERTIES TIMEOUT 240)

  # The __nv_atomic functions, which nvcc knows without a header: values and memory of a GB10, then the orders and scopes under the race check.
  add_executable(nv_atomics tests/nv_atomics/main.cpp)
  add_executable(nv_atomics_checked tests/nv_atomics/main.cpp)
  add_executable(nv_atomics_races tests/nv_atomics/races.cpp)
  target_link_libraries(nv_atomics PRIVATE cuda_emulator::cuda_emulator)
  target_link_libraries(nv_atomics_checked PRIVATE cuda_emulator::races)
  target_link_libraries(nv_atomics_races PRIVATE cuda_emulator::races)
  foreach(program nv_atomics nv_atomics_checked nv_atomics_races)
    target_compile_options(${program} PRIVATE "SHELL:-include nvcc.h")
  endforeach()
  add_test(NAME nv_atomics COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/nv_atomics/check.py" run $<TARGET_FILE:nv_atomics> $<TARGET_FILE:nv_atomics_checked>)
  add_test(NAME nv_atomics_races COMMAND nv_atomics_races)
  add_test(NAME nv_atomics_faults COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/nv_atomics/check.py" falsify "${CMAKE_CXX_COMPILER}" $<TARGET_FILE:cuda_emulator_sim>)
  add_test(NAME nv_atomics_expected COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/nv_atomics/expected/check.py" "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(nv_atomics nv_atomics_races PROPERTIES TIMEOUT 240)
  set_tests_properties(nv_atomics_expected PROPERTIES TIMEOUT 300 PROCESSORS 3)
  set_tests_properties(nv_atomics_faults PROPERTIES TIMEOUT 600 PROCESSORS 4)
  add_test(NAME nv_atomics_waits COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/nv_atomics/check.py" waits "${CMAKE_CXX_COMPILER}" $<TARGET_FILE:cuda_emulator_sim>)
  set_tests_properties(nv_atomics_waits PROPERTIES TIMEOUT 240 PROCESSORS 3)

  # Loads and stores with a cache hint.
  add_executable(cache_hints tests/cache_hints/check.cpp)
  target_link_libraries(cache_hints PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME cache_hints COMMAND cache_hints)
  add_executable(cache_hints_cleared tests/cache_hints/check.cpp)
  target_link_libraries(cache_hints_cleared PRIVATE cuda_emulator::cuda_emulator)
  target_compile_definitions(cache_hints_cleared PRIVATE CLEARED)
  add_test(NAME cache_hints_cleared COMMAND cache_hints_cleared)
  set_tests_properties(cache_hints_cleared PROPERTIES PASS_REGULAR_EXPRESSION " 400 bytes unlike a plain copy")  # -0 of the four 16-bit types, 20 of each, by five loads
  add_test(NAME cache_hints_permissive COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cache_hints/permissive.py" "${CMAKE_CXX_COMPILER}")
  add_test(NAME cache_store_guards_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cache_hints/guards/check.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(cache_store_guards_installed PROPERTIES TIMEOUT 240 PROCESSORS 4)
  # Both once more with CUDA's classes of FP16 and BF16.
  foreach(test atomics_wide cache_hints)
    add_executable(${test}_classes tests/${test}/check.cpp)
    target_link_libraries(${test}_classes PRIVATE cuda_emulator::cuda_emulator)
    target_compile_definitions(${test}_classes PRIVATE CUDA_EMU_ENABLE_HALF_CLASSES)
  endforeach()
  add_test(NAME atomics_wide_classes COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/atomics_wide/check.py" "$<TARGET_FILE:atomics_wide_classes>")
  add_test(NAME cache_hints_classes COMMAND cache_hints_classes)
  add_abort_test(cache_hint_host "__stcg needs a running lane and an aligned address" cache_hints)
  add_abort_test(cache_hint_unaligned "__ldca needs a running lane and an aligned address" cache_hints)
  add_abort_test(cache_hint_null "__ldcv needs a running lane and an aligned address" cache_hints)
  add_abort_test(cache_hint_shared "__ldcg of an address that is not in global memory" cache_hints)
  add_abort_test(cache_hint_local "__stwb to an address that is not in global memory" cache_hints)
  add_abort_test(cache_hint_weights "__stwt to read-only weights" cache_hints)

  # A linear filter in volumes with one slice on smaller mipmap levels, also from an installed emulator that was moved.
  add_executable(texture_mip_sides_replay tests/texture_mip_sides/replay.cpp)
  target_link_libraries(texture_mip_sides_replay PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME texture_mip_sides COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_mip_sides/check.py" "$<TARGET_FILE:texture_mip_sides_replay>")
  add_test(NAME texture_mip_sides_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_mip_sides/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(texture_mip_sides PROPERTIES TIMEOUT 120)
  set_tests_properties(texture_mip_sides_installed PROPERTIES TIMEOUT 200 RUN_SERIAL TRUE)
  # Texture objects: every read against the digests of a GB10, and what is not there.
  add_executable(texture_reads tests/texture/emulator.cpp)
  add_executable(texture_aniso tests/texture/emulator.cpp)
  target_compile_definitions(texture_aniso PRIVATE TEXTURE_ANISO)
  add_executable(texture_views tests/texture/emulator.cpp)
  target_compile_definitions(texture_views PRIVATE TEXTURE_VIEWS)
  add_executable(texture_view_gradients tests/texture/emulator.cpp)
  target_compile_definitions(texture_view_gradients PRIVATE TEXTURE_VIEW_GRADIENTS)
  add_executable(texture_views_mixed tests/texture/emulator.cpp)
  target_compile_definitions(texture_views_mixed PRIVATE TEXTURE_VIEWS_MIXED)
  add_executable(texture_point_aniso tests/texture/emulator.cpp)
  target_compile_definitions(texture_point_aniso PRIVATE TEXTURE_POINT_ANISO)
  add_executable(texture_copies tests/texture/emulator.cpp)
  target_compile_definitions(texture_copies PRIVATE TEXTURE_COPIES)
  add_executable(texture_refuse tests/texture/refuse.cpp)
  foreach(program texture_reads texture_aniso texture_copies texture_views texture_view_gradients texture_views_mixed texture_point_aniso texture_refuse)
    target_link_libraries(${program} PRIVATE cuda_emulator::cuda_emulator)
  endforeach()
  # tex1Dfetch, also from an installed emulator that was moved.
  add_executable(texture_fetch_replay tests/texture_fetch/replay.cpp)
  target_link_libraries(texture_fetch_replay PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME texture_fetch COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_fetch/check.py" "$<TARGET_FILE:texture_fetch_replay>")
  add_test(NAME texture_fetch_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_fetch/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(texture_fetch PROPERTIES TIMEOUT 120)
  set_tests_properties(texture_fetch_installed PROPERTIES TIMEOUT 200 RUN_SERIAL TRUE)
  # The corners of seamless cubemaps, by the words of a GB10.
  add_executable(texture_corner_replay tests/texture_corner/replay.cpp)
  target_link_libraries(texture_corner_replay PRIVATE cuda_emulator::cuda_emulator)
  add_executable(texture_corner_reference tests/texture_corner/reference.cpp)
  target_compile_options(texture_corner_reference PRIVATE -ffp-contract=off)
  add_test(NAME texture_corner COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_corner/check.py" "$<TARGET_FILE:texture_corner_replay>" "$<TARGET_FILE:texture_corner_reference>")
  add_test(NAME texture_corner_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_corner/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(texture_corner PROPERTIES TIMEOUT 60)
  set_tests_properties(texture_corner_installed PROPERTIES TIMEOUT 150 RUN_SERIAL TRUE)
  # Over the edges of seamless cubemaps on smaller mipmap levels, also from an installed emulator that was moved.
  add_executable(texture_seamless_levels_replay tests/texture_seamless_levels/replay.cpp)
  target_link_libraries(texture_seamless_levels_replay PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME texture_seamless_levels COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_seamless_levels/check.py" "$<TARGET_FILE:texture_seamless_levels_replay>")
  add_test(NAME texture_seamless_levels_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_seamless_levels/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(texture_seamless_levels PROPERTIES TIMEOUT 120)
  set_tests_properties(texture_seamless_levels_installed PROPERTIES TIMEOUT 200 RUN_SERIAL TRUE)
  # The border of texels with one and two channels, without a filter, also from an installed emulator that was moved.
  add_executable(texture_border_point_replay tests/texture_border_point/replay.cpp)
  target_link_libraries(texture_border_point_replay PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME texture_border_point COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_border_point/check.py" "$<TARGET_FILE:texture_border_point_replay>")
  add_test(NAME texture_border_point_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_border_point/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(texture_border_point PROPERTIES TIMEOUT 60)
  set_tests_properties(texture_border_point_installed PROPERTIES TIMEOUT 150 RUN_SERIAL TRUE)
  add_test(NAME texture_reads COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture/check.py" "$<TARGET_FILE:texture_reads>")
  add_test(NAME texture_aniso COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture/check.py" "$<TARGET_FILE:texture_aniso>" aniso)
  add_test(NAME texture_views COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture/check.py" "$<TARGET_FILE:texture_views>" views)
  add_test(NAME texture_view_gradients COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture/check.py" "$<TARGET_FILE:texture_view_gradients>" view_gradients)
  add_test(NAME texture_views_mixed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture/check.py" "$<TARGET_FILE:texture_views_mixed>" views_mixed)
  add_test(NAME texture_point_aniso COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture/check.py" "$<TARGET_FILE:texture_point_aniso>" point_aniso)
  add_test(NAME texture_filter_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_filter_installed/check.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(texture_filter_installed PROPERTIES TIMEOUT 240 RUN_SERIAL TRUE)
  # Mirroring on smaller mipmap levels, without a filter, also from an installed emulator that was moved.
  add_executable(texture_mip_mirror_replay tests/texture_mip_mirror/replay.cpp)
  target_link_libraries(texture_mip_mirror_replay PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME texture_mip_mirror COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_mip_mirror/check.py" "$<TARGET_FILE:texture_mip_mirror_replay>")
  add_test(NAME texture_mip_mirror_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_mip_mirror/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(texture_mip_mirror PROPERTIES TIMEOUT 60)
  set_tests_properties(texture_mip_mirror_installed PROPERTIES TIMEOUT 150 RUN_SERIAL TRUE)
  add_test(NAME texture_copies COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture/check.py" "$<TARGET_FILE:texture_copies>" copies)
  set_tests_properties(texture_reads texture_aniso texture_copies texture_views texture_view_gradients texture_views_mixed texture_point_aniso PROPERTIES TIMEOUT 300)
  # The channel of tex2Dgather, also from an installed emulator that was moved.
  add_executable(texture_gather_replay tests/texture_gather/replay.cpp)
  target_link_libraries(texture_gather_replay PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME texture_gather COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_gather/check.py" "$<TARGET_FILE:texture_gather_replay>")
  add_test(NAME texture_gather_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_gather/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(texture_gather PROPERTIES TIMEOUT 60)
  set_tests_properties(texture_gather_installed PROPERTIES TIMEOUT 150 RUN_SERIAL TRUE)
  # Reads with several samples: the captures of a GB10 through the texture calls, and what must still stop.
  add_executable(texture_mixed tests/texture/emulator.cpp)
  target_compile_definitions(texture_mixed PRIVATE TEXTURE_MIXED)
  add_test(NAME texture_mixed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture/check.py" "$<TARGET_FILE:texture_mixed>" aniso_mixed)
  # Between two mipmap levels of one face, also from an installed emulator that was moved.
  add_executable(texture_face_blend_replay tests/texture_face_blend/replay.cpp)
  target_link_libraries(texture_face_blend_replay PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME texture_face_blend COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_face_blend/check.py" "$<TARGET_FILE:texture_face_blend_replay>")
  add_test(NAME texture_face_blend_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_face_blend/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(texture_face_blend PROPERTIES TIMEOUT 60)
  set_tests_properties(texture_face_blend_installed PROPERTIES TIMEOUT 150 RUN_SERIAL TRUE)
  add_executable(texture_cube tests/texture/emulator.cpp)
  target_compile_definitions(texture_cube PRIVATE TEXTURE_CUBE)
  add_test(NAME texture_cube COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture/check.py" "$<TARGET_FILE:texture_cube>" aniso_cube)
  # Levels at exactly one half without a filter between them, also from an installed emulator that was moved.
  add_executable(texture_mip_half_replay tests/texture_mip_half/replay.cpp)
  target_link_libraries(texture_mip_half_replay PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME texture_mip_half COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_mip_half/check.py" "$<TARGET_FILE:texture_mip_half_replay>")
  add_test(NAME texture_mip_half_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_mip_half/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(texture_mip_half PROPERTIES TIMEOUT 60)
  set_tests_properties(texture_mip_half_installed PROPERTIES TIMEOUT 150 RUN_SERIAL TRUE)
  add_executable(texture_mixed_cube tests/texture/emulator.cpp)
  target_compile_definitions(texture_mixed_cube PRIVATE TEXTURE_MIXED_CUBE)
  add_test(NAME texture_mixed_cube COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture/check.py" "$<TARGET_FILE:texture_mixed_cube>" aniso_mixed_cube)
  # Between two mipmap levels of one layer, also from an installed emulator that was moved.
  add_executable(texture_layer_blend_replay tests/texture_layer_blend/replay.cpp)
  target_link_libraries(texture_layer_blend_replay PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME texture_layer_blend COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_layer_blend/check.py" "$<TARGET_FILE:texture_layer_blend_replay>")
  add_test(NAME texture_layer_blend_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_layer_blend/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(texture_layer_blend PROPERTIES TIMEOUT 60)
  set_tests_properties(texture_layer_blend_installed PROPERTIES TIMEOUT 150 RUN_SERIAL TRUE)
  # Texels with a weight that is rounded to zero, also in reads with one sample.
  add_executable(texture_zero_weight tests/texture/emulator.cpp)
  target_compile_definitions(texture_zero_weight PRIVATE TEXTURE_ZERO)
  add_test(NAME texture_zero_weight COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture/check.py" "$<TARGET_FILE:texture_zero_weight>" zero_weight)
  # Clamping in layers on smaller mipmap levels, also from an installed emulator that was moved.
  add_executable(texture_mip_layers_replay tests/texture_mip_layers/replay.cpp)
  target_link_libraries(texture_mip_layers_replay PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME texture_mip_layers COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_mip_layers/check.py" "$<TARGET_FILE:texture_mip_layers_replay>")
  add_test(NAME texture_mip_layers_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_mip_layers/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(texture_mip_layers PROPERTIES TIMEOUT 60)
  set_tests_properties(texture_mip_layers_installed PROPERTIES TIMEOUT 150 RUN_SERIAL TRUE)
  set(blend_flags)
  set(blend_diagonal_flags ANISO_DIAGONAL)
  set(between_flags ANISO_LEVELS)
  set(between_diagonal_flags ANISO_LEVELS ANISO_DIAGONAL)
  set(edges_flags ANISO_EDGES)
  set(edges_diagonal_flags ANISO_EDGES ANISO_DIAGONAL)
  foreach(kind blend blend_diagonal between between_diagonal edges edges_diagonal)
    add_executable(texture_${kind} tests/texture/emulator.cpp)
    target_compile_definitions(texture_${kind} PRIVATE TEXTURE_BLEND ${${kind}_flags})
    target_link_libraries(texture_${kind} PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME texture_${kind} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture/check.py" "$<TARGET_FILE:texture_${kind}>" aniso_${kind})
    set_tests_properties(texture_${kind} PROPERTIES TIMEOUT 300)
  endforeach()
  # Clamping in depth on smaller mipmap levels, also from an installed emulator that was moved.
  add_executable(texture_mip_depth_replay tests/texture_mip_depth/replay.cpp)
  target_link_libraries(texture_mip_depth_replay PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME texture_mip_depth COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_mip_depth/check.py" "$<TARGET_FILE:texture_mip_depth_replay>")
  add_test(NAME texture_mip_depth_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_mip_depth/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(texture_mip_depth PROPERTIES TIMEOUT 60)
  set_tests_properties(texture_mip_depth_installed PROPERTIES TIMEOUT 150 RUN_SERIAL TRUE)
  add_executable(texture_bounds tests/texture/aniso_bounds.cpp)
  foreach(program texture_mixed texture_cube texture_mixed_cube texture_zero_weight texture_bounds)
    target_link_libraries(${program} PRIVATE cuda_emulator::cuda_emulator)
  endforeach()
  add_test(NAME texture_bounds COMMAND texture_bounds)
  # A level bias and limits of the levels in every kind of read, also from an installed emulator that was moved.
  add_executable(texture_aniso_level_replay tests/texture_aniso_level/replay.cpp)
  target_link_libraries(texture_aniso_level_replay PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME texture_level_limits COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_aniso_level/check.py" "$<TARGET_FILE:texture_aniso_level_replay>")
  add_test(NAME texture_level_limits_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_aniso_level/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(texture_level_limits PROPERTIES TIMEOUT 300)
  set_tests_properties(texture_level_limits_installed PROPERTIES TIMEOUT 300 RUN_SERIAL TRUE)
  set_tests_properties(texture_mixed texture_cube texture_mixed_cube texture_zero_weight texture_bounds PROPERTIES TIMEOUT 300)
  # A linear filter at the ends in depth of smaller mipmap levels, also from an installed emulator that was moved.
  add_executable(texture_mip_slices_replay tests/texture_mip_slices/replay.cpp)
  target_link_libraries(texture_mip_slices_replay PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME texture_mip_slices COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_mip_slices/check.py" "$<TARGET_FILE:texture_mip_slices_replay>")
  add_test(NAME texture_mip_slices_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_mip_slices/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(texture_mip_slices PROPERTIES TIMEOUT 60)
  set_tests_properties(texture_mip_slices_installed PROPERTIES TIMEOUT 150 RUN_SERIAL TRUE)
  # The rules by themselves, with emu/texture.cpp inside, and with faults that must be noticed. They also have tex1DGrad, which the emulator rejects.
  add_executable(texture_aniso_level tests/texture/aniso_level.cpp)
  target_link_libraries(texture_aniso_level PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME texture_aniso_level COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture/aniso_level.py" "$<TARGET_FILE:texture_aniso_level>")
  # A linear filter in one layer of smaller mipmap levels, also from an installed emulator that was moved.
  add_executable(texture_mip_planes_replay tests/texture_mip_planes/replay.cpp)
  target_link_libraries(texture_mip_planes_replay PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME texture_mip_planes COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_mip_planes/check.py" "$<TARGET_FILE:texture_mip_planes_replay>")
  add_test(NAME texture_mip_planes_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_mip_planes/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(texture_mip_planes PROPERTIES TIMEOUT 60)
  set_tests_properties(texture_mip_planes_installed PROPERTIES TIMEOUT 150 RUN_SERIAL TRUE)
  add_executable(texture_aniso_samples tests/texture/aniso_samples.cpp)
  target_link_libraries(texture_aniso_samples PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME texture_aniso_samples COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture/aniso_level.py" "$<TARGET_FILE:texture_aniso_samples>" samples)
  # Mipmap levels without normalized coordinates, also from an installed emulator that was moved.
  add_executable(texture_mip_unnormalized_replay tests/texture_mip_unnormalized/replay.cpp)
  target_link_libraries(texture_mip_unnormalized_replay PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME texture_mip_unnormalized COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_mip_unnormalized/check.py" "$<TARGET_FILE:texture_mip_unnormalized_replay>")
  add_test(NAME texture_mip_unnormalized_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_mip_unnormalized/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(texture_mip_unnormalized PROPERTIES TIMEOUT 60)
  set_tests_properties(texture_mip_unnormalized_installed PROPERTIES TIMEOUT 150 RUN_SERIAL TRUE)
  add_executable(texture_aniso_diagonal tests/texture/aniso_samples.cpp)
  target_compile_definitions(texture_aniso_diagonal PRIVATE ANISO_DIAGONAL)
  # tex2Dgather from several mipmap levels without normalized coordinates, also from an installed emulator that was moved.
  add_executable(texture_gather_unnormalized_replay tests/texture_gather_unnormalized/replay.cpp)
  target_link_libraries(texture_gather_unnormalized_replay PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME texture_gather_unnormalized COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_gather_unnormalized/check.py" "$<TARGET_FILE:texture_gather_unnormalized_replay>")
  add_test(NAME texture_gather_unnormalized_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_gather_unnormalized/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(texture_gather_unnormalized PROPERTIES TIMEOUT 60)
  set_tests_properties(texture_gather_unnormalized_installed PROPERTIES TIMEOUT 150 RUN_SERIAL TRUE)
  add_executable(texture_aniso_leaning tests/texture/aniso_samples.cpp)
  target_compile_definitions(texture_aniso_leaning PRIVATE ANISO_DIAGONAL ANISO_LEANING ANISO_SEED=90210u)
  foreach(kind diagonal leaning)
    target_link_libraries(texture_aniso_${kind} PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME texture_aniso_${kind} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture/aniso_level.py" "$<TARGET_FILE:texture_aniso_${kind}>" ${kind})
  endforeach()
  foreach(kind blend blend_diagonal between between_diagonal edges edges_diagonal)
    add_executable(texture_aniso_${kind} tests/texture/aniso_blend.cpp)
    target_compile_definitions(texture_aniso_${kind} PRIVATE ${${kind}_flags})
    target_link_libraries(texture_aniso_${kind} PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME texture_aniso_${kind} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture/aniso_level.py" "$<TARGET_FILE:texture_aniso_${kind}>" ${kind})
  endforeach()
  set_tests_properties(texture_aniso_blend texture_aniso_blend_diagonal texture_aniso_between texture_aniso_between_diagonal texture_aniso_edges texture_aniso_edges_diagonal PROPERTIES TIMEOUT 300)
  # Several samples without normalized coordinates, also from an installed emulator that was moved.
  add_executable(texture_aniso_texels_replay tests/texture_aniso_texels/replay.cpp)
  target_link_libraries(texture_aniso_texels_replay PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME texture_aniso_texels COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_aniso_texels/check.py" "$<TARGET_FILE:texture_aniso_texels_replay>")
  add_test(NAME texture_aniso_texels_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_aniso_texels/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(texture_aniso_texels PROPERTIES TIMEOUT 300)
  set_tests_properties(texture_aniso_texels_installed PROPERTIES TIMEOUT 200 RUN_SERIAL TRUE)
  add_executable(texture_aniso_cube tests/texture/aniso_cube.cpp)
  target_link_libraries(texture_aniso_cube PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME texture_aniso_cube COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture/aniso_level.py" "$<TARGET_FILE:texture_aniso_cube>" cube)
  set_tests_properties(texture_aniso_cube PROPERTIES TIMEOUT 300)
  set_tests_properties(texture_aniso_level texture_aniso_samples texture_aniso_diagonal texture_aniso_leaning PROPERTIES TIMEOUT 120)
  add_test(NAME texture_calls COMMAND texture_refuse calls)
  # Filtered reads with a border at NaN and at infinities, also from an installed emulator that was moved.
  add_executable(texture_border_nan_replay tests/texture_border_nan/replay.cpp)
  target_link_libraries(texture_border_nan_replay PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME texture_border_nan COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_border_nan/check.py" "$<TARGET_FILE:texture_border_nan_replay>")
  add_test(NAME texture_border_nan_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_border_nan/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(texture_border_nan PROPERTIES TIMEOUT 120)
  set_tests_properties(texture_border_nan_installed PROPERTIES TIMEOUT 200 RUN_SERIAL TRUE)
  # Sides around 16,384 and at CUDA's limits: which textures are made and bound, and reads of them, also with a filter. The first is a reference without the
  # emulator.
  add_executable(texture_long_sides tests/texture/long_sides.cpp)
  target_compile_options(texture_long_sides PRIVATE -ffp-contract=off)
  add_test(NAME texture_long_sides COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture/long_sides.py" "$<TARGET_FILE:texture_long_sides>")
  set_tests_properties(texture_long_sides PROPERTIES TIMEOUT 60)
  set(long_reads_flag TEXTURE_LONG)
  set(side_limits_flag TEXTURE_LIMITS)
  set(long_filter_flag TEXTURE_LONG_FILTER)
  foreach(kind long_reads side_limits long_filter)
    add_executable(texture_${kind} tests/texture/emulator.cpp)
    target_compile_definitions(texture_${kind} PRIVATE ${${kind}_flag})
    target_link_libraries(texture_${kind} PRIVATE cuda_emulator::cuda_emulator)
  endforeach()
  # tex2Dgather of mipmapped arrays, also from an installed emulator that was moved.
  add_executable(texture_mip_gather_replay tests/texture_mip_gather/replay.cpp)
  target_link_libraries(texture_mip_gather_replay PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME texture_mip_gather COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_mip_gather/check.py" "$<TARGET_FILE:texture_mip_gather_replay>")
  add_test(NAME texture_mip_gather_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_mip_gather/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(texture_mip_gather PROPERTIES TIMEOUT 60)
  set_tests_properties(texture_mip_gather_installed PROPERTIES TIMEOUT 150 RUN_SERIAL TRUE)
  add_test(NAME texture_long_reads COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture/check.py" "$<TARGET_FILE:texture_long_reads>" long_sides)
  add_test(NAME texture_side_limits COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture/check.py" "$<TARGET_FILE:texture_side_limits>" side_limits)
  add_test(NAME texture_long_filter COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture/check.py" "$<TARGET_FILE:texture_long_filter>" long_filter)
  set_tests_properties(texture_long_reads texture_side_limits texture_long_filter PROPERTIES TIMEOUT 120)
  # A few steps around the edges of smaller mipmap levels, also from an installed emulator that was moved.
  add_executable(texture_mip_edges_replay tests/texture_mip_edges/replay.cpp)
  target_link_libraries(texture_mip_edges_replay PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME texture_mip_edges COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_mip_edges/check.py" "$<TARGET_FILE:texture_mip_edges_replay>")
  add_test(NAME texture_mip_edges_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_mip_edges/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(texture_mip_edges PROPERTIES TIMEOUT 60)
  set_tests_properties(texture_mip_edges_installed PROPERTIES TIMEOUT 150 RUN_SERIAL TRUE)
  # Filtered reads at the longest sides of a GB10, and its refusals one texel over them: a reference without the emulator.
  add_executable(texture_limit_filter tests/texture/limit_filter.cpp)
  target_compile_options(texture_limit_filter PRIVATE -ffp-contract=off)
  # Several samples on cubemaps, also from an installed emulator that was moved.
  add_executable(texture_cube_samples_replay tests/texture_cube_samples/replay.cpp)
  target_link_libraries(texture_cube_samples_replay PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME texture_cube_samples COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_cube_samples/check.py" "$<TARGET_FILE:texture_cube_samples_replay>")
  add_test(NAME texture_cube_samples_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_cube_samples/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(texture_cube_samples PROPERTIES TIMEOUT 300)
  set_tests_properties(texture_cube_samples_installed PROPERTIES TIMEOUT 300 RUN_SERIAL TRUE)
  # Derivatives on cubemaps up to the largest side, also from an installed emulator that was moved.
  add_executable(texture_cube_gradient_replay tests/texture_cube_gradient/replay.cpp)
  target_link_libraries(texture_cube_gradient_replay PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME texture_cube_gradient COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_cube_gradient/check.py" "$<TARGET_FILE:texture_cube_gradient_replay>")
  add_test(NAME texture_cube_gradient_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_cube_gradient/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(texture_cube_gradient PROPERTIES TIMEOUT 60)
  set_tests_properties(texture_cube_gradient_installed PROPERTIES TIMEOUT 150 RUN_SERIAL TRUE)
  # Several samples from texels of one and two channels, also from an installed emulator that was moved.
  add_executable(texture_aniso_channels_replay tests/texture_aniso_channels/replay.cpp)
  target_link_libraries(texture_aniso_channels_replay PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME texture_aniso_channels COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_aniso_channels/check.py" "$<TARGET_FILE:texture_aniso_channels_replay>")
  add_test(NAME texture_aniso_channels_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_aniso_channels/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(texture_aniso_channels PROPERTIES TIMEOUT 200)
  set_tests_properties(texture_aniso_channels_installed PROPERTIES TIMEOUT 240 RUN_SERIAL TRUE)
  add_test(NAME texture_limit_filter COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture/limit_filter.py" "$<TARGET_FILE:texture_limit_filter>")
  set_tests_properties(texture_limit_filter PROPERTIES TIMEOUT 60)
  # Wrapping on smaller mipmap levels, without a filter, also from an installed emulator that was moved.
  add_executable(texture_mip_wrap_replay tests/texture_mip_wrap/replay.cpp)
  target_link_libraries(texture_mip_wrap_replay PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME texture_mip_wrap COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_mip_wrap/check.py" "$<TARGET_FILE:texture_mip_wrap_replay>")
  add_test(NAME texture_mip_wrap_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_mip_wrap/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(texture_mip_wrap PROPERTIES TIMEOUT 60)
  set_tests_properties(texture_mip_wrap_installed PROPERTIES TIMEOUT 150 RUN_SERIAL TRUE)
  add_test(NAME texture_limit_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_limit_installed/check.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(texture_limit_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)
  # The border on smaller mipmap levels, without a filter, also from an installed emulator that was moved.
  add_executable(texture_mip_border_replay tests/texture_mip_border/replay.cpp)
  target_link_libraries(texture_mip_border_replay PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME texture_mip_border COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_mip_border/check.py" "$<TARGET_FILE:texture_mip_border_replay>")
  add_test(NAME texture_mip_border_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_mip_border/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(texture_mip_border PROPERTIES TIMEOUT 60)
  set_tests_properties(texture_mip_border_installed PROPERTIES TIMEOUT 150 RUN_SERIAL TRUE)
  # Offsets and whole coordinates, which only PTX has: every digest of a GB10, also from an installed emulator that was moved.
  add_executable(texture_modes_replay tests/texture_modes/replay.cpp)
  target_link_libraries(texture_modes_replay PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME texture_modes COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_modes/check.py" "$<TARGET_FILE:texture_modes_replay>")
  add_test(NAME texture_modes_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_modes/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(texture_modes PROPERTIES TIMEOUT 120)
  set_tests_properties(texture_modes_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)
  # Derivatives on cubemaps with several channels and levels, also from an installed emulator that was moved.
  add_executable(texture_cube_levels_replay tests/texture_cube_levels/replay.cpp)
  target_link_libraries(texture_cube_levels_replay PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME texture_cube_levels COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_cube_levels/check.py" "$<TARGET_FILE:texture_cube_levels_replay>")
  add_test(NAME texture_cube_levels_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/texture_cube_levels/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(texture_cube_levels PROPERTIES TIMEOUT 60)
  set_tests_properties(texture_cube_levels_installed PROPERTIES TIMEOUT 150 RUN_SERIAL TRUE)
  add_abort_test(dead "a read of a texture object that does not live" texture_refuse)
  add_abort_test(shape "a texture read with another number of dimensions than its array" texture_refuse)
  add_abort_test(layers "a texture read with another number of dimensions than its array" texture_refuse)
  add_abort_test(cube "a texture read with another number of dimensions than its array" texture_refuse)
  add_abort_test(view_layers "a resource view of layers that the array does not have" texture_refuse)
  add_abort_test(view_wide "a gradient read with maxAnisotropy over 1 is not there" texture_refuse)
  add_abort_test(view_blocks "a resource view of compressed blocks is not there" texture_refuse)
  add_abort_test(aniso "a gradient read with maxAnisotropy over 1 is not there" texture_refuse)
  add_abort_test(aniso_line "a gradient read with maxAnisotropy over 1 is not there" texture_refuse)
  add_abort_test(aniso_cube "a gradient read with maxAnisotropy over 1 is not there" texture_refuse)

  # Host CUDA Runtime API core (74 names) and Driver API (98 canonical names), plus GB10 bit-exact parity.
  add_test(NAME runtime_event_rerecord_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_event_rerecord/check.py"
    "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}")
  set_tests_properties(runtime_event_rerecord_installed PROPERTIES TIMEOUT 150 RUN_SERIAL TRUE)
  add_executable(runtime_api_check tests/runtime_api/check_runtime.cpp)
  target_link_libraries(runtime_api_check PRIVATE cuda_emulator::cuda_emulator -pthread)
  add_test(NAME runtime_api_check COMMAND runtime_api_check)
  set_tests_properties(runtime_api_check PROPERTIES TIMEOUT 60)

  add_executable(runtime_api_check_races tests/runtime_api/check_runtime.cpp)
  target_link_libraries(runtime_api_check_races PRIVATE cuda_emulator::races -pthread)
  add_test(NAME runtime_api_check_races COMMAND runtime_api_check_races)
  set_tests_properties(runtime_api_check_races PROPERTIES TIMEOUT 60)

  add_test(NAME driver_context_stack_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_context_stack/check.py"
    "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}")
  set_tests_properties(driver_context_stack_installed PROPERTIES TIMEOUT 90 RUN_SERIAL TRUE)

  add_test(NAME driver_current_context_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_current_context/check.py"
    "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}")
  set_tests_properties(driver_current_context_installed PROPERTIES TIMEOUT 90 RUN_SERIAL TRUE)

  add_executable(driver_api_check tests/runtime_api/check_driver.cpp)
  target_link_libraries(driver_api_check PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME driver_api_check COMMAND driver_api_check)
  set_tests_properties(driver_api_check PROPERTIES TIMEOUT 60)

  set_source_files_properties(tests/runtime_api/gb10_parity_sample.cu PROPERTIES
    LANGUAGE CXX
    COMPILE_OPTIONS "-x;c++;-include;launch_ex.h;-include;cuda_builtins.h")
  add_executable(runtime_gb10_parity tests/runtime_api/gb10_parity_sample.cu tests/runtime_api/cpu_shared_init.cpp)
  target_link_libraries(runtime_gb10_parity PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME runtime_driver_gb10_parity COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/check_parity.py"
    "$<TARGET_FILE:runtime_gb10_parity>"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/gb10_golden.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/emu/include")
  set_tests_properties(runtime_driver_gb10_parity PROPERTIES TIMEOUT 60)

  # Runtime & Driver API extensions (MemPools, Driver VMM, Symbols, Stream MemOps/Attrs, ProcAddr, Peer).
  add_executable(runtime_api_ext_check tests/runtime_api/check_runtime_ext.cpp)
  target_link_libraries(runtime_api_ext_check PRIVATE cuda_emulator::cuda_emulator -pthread)
  add_test(NAME runtime_api_ext_check COMMAND runtime_api_ext_check)
  set_tests_properties(runtime_api_ext_check PROPERTIES TIMEOUT 60)

  add_executable(runtime_api_ext_check_races tests/runtime_api/check_runtime_ext.cpp)
  target_link_libraries(runtime_api_ext_check_races PRIVATE cuda_emulator::races -pthread)
  add_test(NAME runtime_api_ext_check_races COMMAND runtime_api_ext_check_races)
  set_tests_properties(runtime_api_ext_check_races PROPERTIES TIMEOUT 60)

  add_test(NAME driver_address_range_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_address_range/check.py"
    "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}")
  set_tests_properties(driver_address_range_installed PROPERTIES TIMEOUT 90 RUN_SERIAL TRUE)

  add_executable(driver_api_ext_check tests/runtime_api/check_driver_ext.cpp)
  target_link_libraries(driver_api_ext_check PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME driver_api_ext_check COMMAND driver_api_ext_check)
  set_tests_properties(driver_api_ext_check PROPERTIES TIMEOUT 60)

  set_source_files_properties(tests/runtime_api/gb10_parity_ext.cu PROPERTIES
    LANGUAGE CXX
    COMPILE_OPTIONS "-x;c++;-include;launch_ex.h;-include;cuda_builtins.h")
  add_executable(runtime_gb10_parity_ext tests/runtime_api/gb10_parity_ext.cu tests/runtime_api/cpu_shared_init.cpp)
  target_link_libraries(runtime_gb10_parity_ext PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME runtime_driver_gb10_parity_ext COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/check_parity_ext.py"
    "$<TARGET_FILE:runtime_gb10_parity_ext>"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/gb10_golden_ext.json")
  set_tests_properties(runtime_driver_gb10_parity_ext PROPERTIES TIMEOUT 60)

  add_test(NAME driver_vmm_mapping_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_vmm_mapping/check.py"
    "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}")
  set_tests_properties(driver_vmm_mapping_installed PROPERTIES TIMEOUT 90 RUN_SERIAL TRUE)

  # CUDA Graphs, Stream Capture, Batch Memcpy, Atomic Capabilities, and Context Affinity (PR 3).
  add_executable(runtime_api_graphs_check tests/runtime_api/check_runtime_graphs.cpp)
  target_link_libraries(runtime_api_graphs_check PRIVATE cuda_emulator::cuda_emulator -pthread)
  add_test(NAME runtime_api_graphs_check COMMAND runtime_api_graphs_check)
  set_tests_properties(runtime_api_graphs_check PROPERTIES TIMEOUT 60)

  add_executable(runtime_api_graphs_check_races tests/runtime_api/check_runtime_graphs.cpp)
  target_link_libraries(runtime_api_graphs_check_races PRIVATE cuda_emulator::races -pthread)
  add_test(NAME runtime_api_graphs_check_races COMMAND runtime_api_graphs_check_races)
  set_tests_properties(runtime_api_graphs_check_races PROPERTIES TIMEOUT 60)

  add_executable(driver_api_graphs_check tests/runtime_api/check_driver_graphs.cpp)
  target_link_libraries(driver_api_graphs_check PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME driver_api_graphs_check COMMAND driver_api_graphs_check)
  set_tests_properties(driver_api_graphs_check PROPERTIES TIMEOUT 60)

  set_source_files_properties(tests/runtime_api/gb10_parity_graphs.cu PROPERTIES
    LANGUAGE CXX
    COMPILE_OPTIONS "-x;c++;-include;launch_ex.h;-include;cuda_builtins.h")
  add_executable(runtime_gb10_parity_graphs tests/runtime_api/gb10_parity_graphs.cu tests/runtime_api/cpu_shared_init.cpp)
  target_link_libraries(runtime_gb10_parity_graphs PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME runtime_driver_gb10_parity_graphs COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/check_parity_graphs.py"
    "$<TARGET_FILE:runtime_gb10_parity_graphs>"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/gb10_golden_graphs.json")
  set_tests_properties(runtime_driver_gb10_parity_graphs PROPERTIES TIMEOUT 60)

  add_executable(runtime_api_ipc_green_check tests/runtime_api/check_runtime_ipc_green.cpp)
  target_link_libraries(runtime_api_ipc_green_check PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME runtime_api_ipc_green_check COMMAND runtime_api_ipc_green_check)
  set_tests_properties(runtime_api_ipc_green_check PROPERTIES TIMEOUT 60)

  add_executable(runtime_api_ipc_green_check_races tests/runtime_api/check_runtime_ipc_green.cpp)
  target_link_libraries(runtime_api_ipc_green_check_races PRIVATE cuda_emulator::cuda_emulator cuda_emulator::races)
  add_test(NAME runtime_api_ipc_green_check_races COMMAND runtime_api_ipc_green_check_races)
  set_tests_properties(runtime_api_ipc_green_check_races PROPERTIES TIMEOUT 60)

  add_test(NAME driver_vmm_offset_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_vmm_offset/check.py"
    "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}")
  set_tests_properties(driver_vmm_offset_installed PROPERTIES TIMEOUT 90 RUN_SERIAL TRUE)

  add_executable(driver_api_ipc_green_check tests/runtime_api/check_driver_ipc_green.cpp)
  target_link_libraries(driver_api_ipc_green_check PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME driver_api_ipc_green_check COMMAND driver_api_ipc_green_check)
  set_tests_properties(driver_api_ipc_green_check PROPERTIES TIMEOUT 60)

  set_source_files_properties(tests/runtime_api/gb10_parity_ipc_green.cu PROPERTIES
    LANGUAGE CXX
    COMPILE_OPTIONS "-x;c++;-include;launch_ex.h;-include;cuda_builtins.h")
  add_executable(runtime_gb10_parity_ipc_green tests/runtime_api/gb10_parity_ipc_green.cu tests/runtime_api/cpu_shared_init.cpp)
  target_link_libraries(runtime_gb10_parity_ipc_green PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME runtime_driver_gb10_parity_ipc_green COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/check_parity_ipc_green.py"
    "$<TARGET_FILE:runtime_gb10_parity_ipc_green>"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/gb10_golden_ipc_green.json")
  set_tests_properties(runtime_driver_gb10_parity_ipc_green PROPERTIES TIMEOUT 60)

  add_executable(driver_api_tensormap_check tests/runtime_api/check_driver_tensormap.cpp)
  target_link_libraries(driver_api_tensormap_check PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME driver_api_tensormap_check COMMAND driver_api_tensormap_check)
  set_tests_properties(driver_api_tensormap_check PROPERTIES TIMEOUT 60)

  set_source_files_properties(tests/runtime_api/gb10_parity_tensormap.cu PROPERTIES
    LANGUAGE CXX
    COMPILE_OPTIONS "-x;c++")
  add_executable(runtime_gb10_parity_tensormap tests/runtime_api/gb10_parity_tensormap.cu)
  target_link_libraries(runtime_gb10_parity_tensormap PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME runtime_driver_gb10_parity_tensormap COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/check_parity_tensormap.py"
    "$<TARGET_FILE:runtime_gb10_parity_tensormap>"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/gb10_golden_tensormap.json")
  set_tests_properties(runtime_driver_gb10_parity_tensormap PROPERTIES TIMEOUT 60)

  add_executable(runtime_graphics_endpoints_check tests/runtime_api/check_graphics_endpoints.cpp)
  target_link_libraries(runtime_graphics_endpoints_check PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME runtime_graphics_endpoints_check COMMAND runtime_graphics_endpoints_check)
  set_tests_properties(runtime_graphics_endpoints_check PROPERTIES TIMEOUT 60)

  add_executable(runtime_graphics_endpoints_check_races tests/runtime_api/check_graphics_endpoints.cpp)
  target_link_libraries(runtime_graphics_endpoints_check_races PRIVATE cuda_emulator::cuda_emulator cuda_emulator::races)
  add_test(NAME runtime_graphics_endpoints_check_races COMMAND runtime_graphics_endpoints_check_races)
  set_tests_properties(runtime_graphics_endpoints_check_races PROPERTIES TIMEOUT 60)

  set_source_files_properties(tests/runtime_api/gb10_parity_graphics_endpoints.cu PROPERTIES
    LANGUAGE CXX
    COMPILE_OPTIONS "-x;c++")
  add_executable(runtime_gb10_parity_graphics_endpoints tests/runtime_api/gb10_parity_graphics_endpoints.cu)
  target_link_libraries(runtime_gb10_parity_graphics_endpoints PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME runtime_driver_gb10_parity_graphics_endpoints COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/check_parity_graphics_endpoints.py"
    "$<TARGET_FILE:runtime_gb10_parity_graphics_endpoints>"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/gb10_golden_graphics_endpoints.json")
  set_tests_properties(runtime_driver_gb10_parity_graphics_endpoints PROPERTIES TIMEOUT 60)

  add_executable(runtime_cxx_wrappers_check tests/runtime_api/check_cxx_wrappers.cpp)
  target_link_libraries(runtime_cxx_wrappers_check PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME runtime_cxx_wrappers_check COMMAND runtime_cxx_wrappers_check)
  set_tests_properties(runtime_cxx_wrappers_check PROPERTIES TIMEOUT 60)

  add_executable(runtime_cxx_wrappers_check_races tests/runtime_api/check_cxx_wrappers.cpp)
  target_link_libraries(runtime_cxx_wrappers_check_races PRIVATE cuda_emulator::cuda_emulator cuda_emulator::races)
  add_test(NAME runtime_cxx_wrappers_check_races COMMAND runtime_cxx_wrappers_check_races)
  set_tests_properties(runtime_cxx_wrappers_check_races PROPERTIES TIMEOUT 60)

  set_source_files_properties(tests/runtime_api/gb10_parity_cxx_wrappers.cu PROPERTIES
    LANGUAGE CXX
    COMPILE_OPTIONS "-x;c++;-include;launch_ex.h;-include;cuda_builtins.h")
  add_executable(runtime_gb10_parity_cxx_wrappers tests/runtime_api/gb10_parity_cxx_wrappers.cu tests/runtime_api/cpu_shared_init.cpp)
  target_link_libraries(runtime_gb10_parity_cxx_wrappers PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME runtime_driver_gb10_parity_cxx_wrappers COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/check_parity_cxx_wrappers.py"
    "$<TARGET_FILE:runtime_gb10_parity_cxx_wrappers>"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/gb10_golden_cxx_wrappers.json")
  set_tests_properties(runtime_driver_gb10_parity_cxx_wrappers PROPERTIES TIMEOUT 60)

  add_executable(runtime_library_module_check tests/runtime_api/check_library_module.cpp)
  target_link_libraries(runtime_library_module_check PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME runtime_library_module_check COMMAND runtime_library_module_check)
  set_tests_properties(runtime_library_module_check PROPERTIES TIMEOUT 60)

  add_executable(runtime_library_module_check_races tests/runtime_api/check_library_module.cpp)
  target_link_libraries(runtime_library_module_check_races PRIVATE cuda_emulator::cuda_emulator cuda_emulator::races)
  add_test(NAME runtime_library_module_check_races COMMAND runtime_library_module_check_races)
  set_tests_properties(runtime_library_module_check_races PROPERTIES TIMEOUT 60)

  set_source_files_properties(tests/runtime_api/gb10_parity_library_module.cu PROPERTIES
    LANGUAGE CXX
    COMPILE_OPTIONS "-x;c++;-include;launch_ex.h;-include;cuda_builtins.h")
  add_executable(runtime_gb10_parity_library_module tests/runtime_api/gb10_parity_library_module.cu tests/runtime_api/cpu_shared_init.cpp)
  target_link_libraries(runtime_gb10_parity_library_module PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME runtime_driver_gb10_parity_library_module COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/check_parity_library_module.py"
    "$<TARGET_FILE:runtime_gb10_parity_library_module>"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/gb10_golden_library_module.json")
  set_tests_properties(runtime_driver_gb10_parity_library_module PROPERTIES TIMEOUT 60)

  add_executable(runtime_func_link_occ_check tests/runtime_api/check_func_link_occ.cpp)
  target_link_libraries(runtime_func_link_occ_check PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME runtime_func_link_occ_check COMMAND runtime_func_link_occ_check)
  set_tests_properties(runtime_func_link_occ_check PROPERTIES TIMEOUT 60)

  add_executable(runtime_func_link_occ_check_races tests/runtime_api/check_func_link_occ.cpp)
  target_link_libraries(runtime_func_link_occ_check_races PRIVATE cuda_emulator::cuda_emulator cuda_emulator::races)
  add_test(NAME runtime_func_link_occ_check_races COMMAND runtime_func_link_occ_check_races)
  set_tests_properties(runtime_func_link_occ_check_races PROPERTIES TIMEOUT 60)

  set_source_files_properties(tests/runtime_api/gb10_parity_func_link_occ.cu PROPERTIES
    LANGUAGE CXX
    COMPILE_OPTIONS "-x;c++")
  add_executable(runtime_gb10_parity_func_link_occ tests/runtime_api/gb10_parity_func_link_occ.cu)
  target_link_libraries(runtime_gb10_parity_func_link_occ PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME runtime_driver_gb10_parity_func_link_occ COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/check_parity_func_link_occ.py"
    "$<TARGET_FILE:runtime_gb10_parity_func_link_occ>"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/gb10_golden_func_link_occ.json")
  set_tests_properties(runtime_driver_gb10_parity_func_link_occ PROPERTIES TIMEOUT 60)

  add_executable(runtime_copy_side_check tests/runtime_api/check_runtime_copy_side.cpp)
  target_link_libraries(runtime_copy_side_check PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME runtime_copy_side_check COMMAND runtime_copy_side_check)
  set_tests_properties(runtime_copy_side_check PROPERTIES TIMEOUT 60)

  add_executable(runtime_copy_side_check_races tests/runtime_api/check_runtime_copy_side.cpp)
  target_link_libraries(runtime_copy_side_check_races PRIVATE cuda_emulator::cuda_emulator cuda_emulator::races)
  add_test(NAME runtime_copy_side_check_races COMMAND runtime_copy_side_check_races)
  set_tests_properties(runtime_copy_side_check_races PROPERTIES TIMEOUT 60)

  add_executable(driver_launch_check tests/runtime_api/check_driver_launch.cpp)
  target_link_libraries(driver_launch_check PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME driver_launch_check COMMAND driver_launch_check)
  set_tests_properties(driver_launch_check PROPERTIES TIMEOUT 60)

  add_executable(driver_launch_check_races tests/runtime_api/check_driver_launch.cpp)
  target_link_libraries(driver_launch_check_races PRIVATE cuda_emulator::cuda_emulator cuda_emulator::races)
  add_test(NAME driver_launch_check_races COMMAND driver_launch_check_races)
  set_tests_properties(driver_launch_check_races PROPERTIES TIMEOUT 60)

  set_source_files_properties(tests/runtime_api/gb10_parity_driver_launch.cu PROPERTIES
    LANGUAGE CXX
    COMPILE_OPTIONS "-x;c++")
  add_executable(runtime_gb10_parity_driver_launch tests/runtime_api/gb10_parity_driver_launch.cu)
  target_link_libraries(runtime_gb10_parity_driver_launch PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME runtime_driver_gb10_parity_driver_launch COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/check_parity_driver_launch.py"
    "$<TARGET_FILE:runtime_gb10_parity_driver_launch>"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/gb10_golden_driver_launch.json")
  set_tests_properties(runtime_driver_gb10_parity_driver_launch PROPERTIES TIMEOUT 60)

  add_executable(runtime_gb10_parity_mem_advice_ptr_pool tests/runtime_api/gb10_parity_mem_advice_ptr_pool.cpp)
  target_link_libraries(runtime_gb10_parity_mem_advice_ptr_pool PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME runtime_driver_gb10_parity_mem_advice_ptr_pool COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/check_parity_mem_advice_ptr_pool.py"
    "$<TARGET_FILE:runtime_gb10_parity_mem_advice_ptr_pool>"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/gb10_golden_mem_advice_ptr_pool.txt")
  set_tests_properties(runtime_driver_gb10_parity_mem_advice_ptr_pool PROPERTIES TIMEOUT 60)

  add_executable(runtime_gb10_parity_module_lifetime tests/runtime_api/gb10_parity_module_lifetime.cpp)
  target_link_libraries(runtime_gb10_parity_module_lifetime PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME runtime_driver_gb10_parity_module_lifetime COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/check_parity_module_lifetime.py"
    "$<TARGET_FILE:runtime_gb10_parity_module_lifetime>"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/gb10_golden_module_lifetime.txt")
  set_tests_properties(runtime_driver_gb10_parity_module_lifetime PROPERTIES TIMEOUT 60)

  add_executable(runtime_gb10_parity_library_context tests/runtime_api/gb10_parity_library_context.cpp)
  target_link_libraries(runtime_gb10_parity_library_context PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME runtime_driver_gb10_parity_library_context COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/check_parity_library_context.py"
    "$<TARGET_FILE:runtime_gb10_parity_library_context>"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/gb10_golden_library_context.txt")
  set_tests_properties(runtime_driver_gb10_parity_library_context PROPERTIES TIMEOUT 60)

  add_executable(runtime_gb10_parity_library_managed tests/runtime_api/gb10_parity_library_managed.cpp)
  target_link_libraries(runtime_gb10_parity_library_managed PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME runtime_driver_gb10_parity_library_managed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/check_parity_library_managed.py"
    "$<TARGET_FILE:runtime_gb10_parity_library_managed>"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/gb10_golden_library_managed.txt")
  set_tests_properties(runtime_driver_gb10_parity_library_managed PROPERTIES TIMEOUT 60)

  add_executable(runtime_gb10_parity_mem_ipc_peer_batch tests/runtime_api/gb10_parity_mem_ipc_peer_batch.cpp)
  target_link_libraries(runtime_gb10_parity_mem_ipc_peer_batch PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME runtime_driver_gb10_parity_mem_ipc_peer_batch COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/check_parity_mem_ipc_peer_batch.py"
    "$<TARGET_FILE:runtime_gb10_parity_mem_ipc_peer_batch>"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/gb10_golden_mem_ipc_peer_batch.txt")
  set_tests_properties(runtime_driver_gb10_parity_mem_ipc_peer_batch PROPERTIES TIMEOUT 60)
  set_source_files_properties(tests/runtime_api/gb10_parity_mem_ext_multicast_sym.cu PROPERTIES
    LANGUAGE CXX
    COMPILE_OPTIONS "-x;c++;-include;launch_ex.h;-include;cuda_builtins.h")
  add_executable(runtime_gb10_parity_mem_ext_multicast_sym
    tests/runtime_api/gb10_parity_mem_ext_multicast_sym.cu tests/runtime_api/cpu_shared_init.cpp)
  target_link_libraries(runtime_gb10_parity_mem_ext_multicast_sym PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME driver_vmm_access_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_vmm_access/check.py"
    "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}")
  set_tests_properties(driver_vmm_access_installed PROPERTIES TIMEOUT 90 RUN_SERIAL TRUE)

  add_test(NAME runtime_driver_gb10_parity_mem_ext_multicast_sym COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/check_parity_mem_ext_multicast_sym.py"
    "$<TARGET_FILE:runtime_gb10_parity_mem_ext_multicast_sym>"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/gb10_golden_mem_ext_multicast_sym.txt")
  set_tests_properties(runtime_driver_gb10_parity_mem_ext_multicast_sym PROPERTIES TIMEOUT 60)

  add_executable(runtime_gb10_parity_ptsz_jit tests/runtime_api/gb10_parity_ptsz_jit.cpp)
  target_link_libraries(runtime_gb10_parity_ptsz_jit PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME runtime_driver_gb10_parity_ptsz_jit COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/check_parity_ptsz_jit.py"
    "$<TARGET_FILE:runtime_gb10_parity_ptsz_jit>"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/gb10_golden_ptsz_jit.txt")
  set_tests_properties(runtime_driver_gb10_parity_ptsz_jit PROPERTIES TIMEOUT 60)

  set_source_files_properties(tests/runtime_api/gb10_parity_jit_link.cu PROPERTIES
    LANGUAGE CXX
    COMPILE_OPTIONS "-x;c++;-include;launch_ex.h;-include;cuda_builtins.h")
  add_executable(runtime_gb10_parity_jit_link
    tests/runtime_api/gb10_parity_jit_link.cu tests/runtime_api/cpu_shared_init.cpp)
  target_link_libraries(runtime_gb10_parity_jit_link PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME runtime_driver_gb10_parity_jit_link COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/check_parity_jit_link.py"
    "$<TARGET_FILE:runtime_gb10_parity_jit_link>"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/gb10_golden_jit_link.txt")
  set_tests_properties(runtime_driver_gb10_parity_jit_link PROPERTIES TIMEOUT 60)

  add_executable(runtime_gb10_parity_streams_events tests/runtime_api/gb10_parity_streams_events.cpp)
  target_link_libraries(runtime_gb10_parity_streams_events PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME runtime_driver_gb10_parity_streams_events COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/check_parity_streams_events.py"
    "$<TARGET_FILE:runtime_gb10_parity_streams_events>"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/gb10_golden_streams_events.txt")
  set_tests_properties(runtime_driver_gb10_parity_streams_events PROPERTIES TIMEOUT 60)

  add_executable(runtime_gb10_parity_ctx_lifetime tests/runtime_api/gb10_parity_ctx_lifetime.cpp)
  target_link_libraries(runtime_gb10_parity_ctx_lifetime PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME runtime_driver_gb10_parity_ctx_lifetime COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/check_parity_ctx_lifetime.py"
    "$<TARGET_FILE:runtime_gb10_parity_ctx_lifetime>"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/gb10_golden_ctx_lifetime.txt")
  set_tests_properties(runtime_driver_gb10_parity_ctx_lifetime PROPERTIES TIMEOUT 60)

  add_executable(runtime_gb10_parity_mem_vmm_pool_2d3d tests/runtime_api/gb10_parity_mem_vmm_pool_2d3d.cpp)
  target_link_libraries(runtime_gb10_parity_mem_vmm_pool_2d3d PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME runtime_driver_gb10_parity_mem_vmm_pool_2d3d COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/check_parity_mem_vmm_pool_2d3d.py"
    "$<TARGET_FILE:runtime_gb10_parity_mem_vmm_pool_2d3d>"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/gb10_golden_mem_vmm_pool_2d3d.txt")
  set_tests_properties(runtime_driver_gb10_parity_mem_vmm_pool_2d3d PROPERTIES TIMEOUT 60)

  add_executable(runtime_gb10_parity_errors_other tests/runtime_api/gb10_parity_errors_other.cpp)
  target_link_libraries(runtime_gb10_parity_errors_other PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME runtime_driver_gb10_parity_errors_other COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/check_parity_errors_other.py"
    "$<TARGET_FILE:runtime_gb10_parity_errors_other>"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/gb10_golden_errors_other.txt")
  set_tests_properties(runtime_driver_gb10_parity_errors_other PROPERTIES TIMEOUT 60)

  add_executable(runtime_gb10_parity_graphs_update tests/runtime_api/gb10_parity_graphs_update.cpp)
  target_link_libraries(runtime_gb10_parity_graphs_update PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME runtime_driver_gb10_parity_graphs_update COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/check_parity_graphs_update.py"
    "$<TARGET_FILE:runtime_gb10_parity_graphs_update>"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_api/gb10_golden_graphs_update.txt")
  set_tests_properties(runtime_driver_gb10_parity_graphs_update PROPERTIES TIMEOUT 60)

  option(CUDA_EMULATOR_FIXTURES "Run additional standalone CPU fixtures in CTest" OFF)
  if(CUDA_EMULATOR_FIXTURES)
    add_test(NAME w25_contraction_installed COMMAND bash
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/w25/check-package.sh"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(w25_contraction_installed PROPERTIES
      LABELS standalone_fixture TIMEOUT 240 RUN_SERIAL TRUE FIXTURES_SETUP w25_package)
    # The three checks of tests/w25/CMakeLists.txt, on the consumer that w25_contraction_installed built from the package of this mode.
    add_test(NAME w25_integer_reference COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/w25/check.py"
      "${CMAKE_CURRENT_BINARY_DIR}/w25_installed/consumer-$<CONFIG>/w25_groups")
    add_test(NAME w25_retained_gb10 COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/w25/replay.py"
      "${CMAKE_CURRENT_BINARY_DIR}/w25_installed/consumer-$<CONFIG>/w25_replay")
    add_test(NAME w25_split_rounding_control COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/w25/replay.py"
      "${CMAKE_CURRENT_BINARY_DIR}/w25_installed/consumer-$<CONFIG>/w25_replay" --separate-default)
    set_tests_properties(w25_integer_reference w25_retained_gb10 w25_split_rounding_control PROPERTIES
      LABELS standalone_fixture TIMEOUT 150 FIXTURES_REQUIRED w25_package)

    add_test(NAME float2ll_job1251_installed COMMAND bash
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/float2ll_job1251_installed/run.sh"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(float2ll_job1251_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME order_steps COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/order_steps/check.py")
    add_test(NAME order_steps_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/order_steps/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(order_steps order_steps_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    add_test(NAME double2ull_job1133_installed COMMAND bash
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/double2ull_job1133_installed/run.sh"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(double2ull_job1133_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME exp2_integers COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/exp2_integers/check.py")
    add_test(NAME exp2_integers_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/exp2_integers/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(exp2_integers exp2_integers_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME itself_steps COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/itself_steps/check.py")
    add_test(NAME itself_steps_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/itself_steps/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(itself_steps itself_steps_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    add_test(NAME ull2float_job1027_installed COMMAND bash
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/ull2float_job1027_installed/run.sh"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(ull2float_job1027_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME min_max COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/min_max/check.py")
    add_test(NAME min_max_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/min_max/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(min_max min_max_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    add_test(NAME int2double_job972_installed COMMAND bash
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/int2double_job972_installed/run.sh"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(int2double_job972_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME pow_parity COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/pow_parity/check.py")
    add_test(NAME pow_parity_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/pow_parity/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(pow_parity pow_parity_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    add_test(NAME double2int_job946_installed COMMAND bash
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/double2int_job946_installed/run.sh"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(double2int_job946_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME expm1_steps COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/expm1_steps/check.py")
    add_test(NAME expm1_steps_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/expm1_steps/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(expm1_steps expm1_steps_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    add_test(NAME drcp_job905_installed COMMAND bash
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/drcp_job905_installed/run.sh"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(drcp_job905_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME range_steps COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/range_steps/check.py")
    add_test(NAME range_steps_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/range_steps/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(range_steps range_steps_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    add_test(NAME dsub_job869_installed COMMAND bash
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/dsub_job869_installed/run.sh"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(dsub_job869_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME sincospif_halves COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/sincospif_halves/check.py")
    add_test(NAME sincospif_halves_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/sincospif_halves/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(sincospif_halves sincospif_halves_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    add_test(NAME dmul_job845_installed COMMAND bash
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/dmul_job845_installed/run.sh"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(dmul_job845_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME fast_steps COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/fast_steps/check.py")
    add_test(NAME fast_steps_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/fast_steps/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(fast_steps fast_steps_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    add_test(NAME ddiv_job409_installed COMMAND bash
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/ddiv_job409_installed/run.sh"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(ddiv_job409_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME bessel_overflow COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/bessel_overflow/check.py")
    add_test(NAME bessel_overflow_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/bessel_overflow/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(bessel_overflow bessel_overflow_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    add_test(NAME e4m3_key_installed COMMAND bash
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/e4m3_key_installed/check-package.sh"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(e4m3_key_installed PROPERTIES
      LABELS standalone_fixture TIMEOUT 120 RUN_SERIAL TRUE)

    add_test(NAME job210_portable_occupancy_installed COMMAND bash
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/job210_portable_occupancy/installed.sh"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(job210_portable_occupancy_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME min_max_narrow COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/min_max_narrow/check.py")
    add_test(NAME min_max_narrow_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/min_max_narrow/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(min_max_narrow min_max_narrow_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    add_test(NAME basic_launch_public_installed COMMAND bash
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/basic_launch_public/installed.sh"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(basic_launch_public_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME limit_steps COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/limit_steps/check.py")
    add_test(NAME limit_steps_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/limit_steps/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(limit_steps limit_steps_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    add_test(NAME device_selection_invalid_installed COMMAND bash
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/device_selection_invalid_installed/installed.sh"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(device_selection_invalid_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    add_test(NAME stream_priority_clamp_installed COMMAND bash
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/stream_priority_clamp_installed/installed.sh"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(stream_priority_clamp_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME expm1_itself COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/expm1_itself/check.py")
    add_test(NAME expm1_itself_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/expm1_itself/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(expm1_itself expm1_itself_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME parts_double COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/parts_double/check.py")
    add_test(NAME parts_double_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/parts_double/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(parts_double parts_double_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME asinh_itself COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/asinh_itself/check.py")
    add_test(NAME asinh_itself_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/asinh_itself/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(asinh_itself asinh_itself_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    # It builds its own programs with g++, as Debug and Release.
    add_test(NAME rnorm3d_edges COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/rnorm3d_edges/check.py")
    set_tests_properties(rnorm3d_edges PROPERTIES LABELS standalone_fixture TIMEOUT 180)

    # The installed consumer requires scratch space outside the source tree.
    add_test(NAME installed_runtime_copy_boundaries COMMAND bash -c
      "work=$(mktemp -d) && trap 'rm -rf \"$work\"' EXIT && python3 -IB \"$0\" \"$work/run\" && cat \"$work/run/logs/nominal-run.log\" \"$work/run/logs/one-byte-overcopy-run.log\""
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed_runtime_copy_boundaries/check.py")
    set_tests_properties(installed_runtime_copy_boundaries PROPERTIES LABELS standalone_fixture TIMEOUT 300 PROCESSORS 2)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME atanh_itself COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/atanh_itself/check.py")
    add_test(NAME atanh_itself_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/atanh_itself/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(atanh_itself atanh_itself_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME sincosf_quadrants COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/sincosf_quadrants/check.py")
    add_test(NAME sincosf_quadrants_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/sincosf_quadrants/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(sincosf_quadrants sincosf_quadrants_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME bessel_i1_half COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/bessel_i1_half/check.py")
    add_test(NAME bessel_i1_half_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/bessel_i1_half/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(bessel_i1_half bessel_i1_half_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    add_test(NAME call_configuration_installed COMMAND bash
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/call_configuration/installed.sh"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(call_configuration_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME remainder_double COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/remainder_double/check.py")
    add_test(NAME remainder_double_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/remainder_double/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(remainder_double remainder_double_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME fdim_edges COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/fdim_edges/check.py")
    add_test(NAME fdim_edges_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/fdim_edges/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(fdim_edges fdim_edges_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME fast_one COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/fast_one/check.py")
    add_test(NAME fast_one_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/fast_one/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(fast_one fast_one_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    add_test(NAME installed_device_runtime_version COMMAND bash
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed_device_runtime_version/installed.sh"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(installed_device_runtime_version PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    # It runs the check in tests/installed_runtime_copy_kind_enum/.
    add_test(NAME installed_runtime_copy_kind_enum COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_copy_kind_enum_hosted/replay.py"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(installed_runtime_copy_kind_enum PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME fast_exp_whole COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/fast_exp_whole/check.py")
    add_test(NAME fast_exp_whole_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/fast_exp_whole/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(fast_exp_whole fast_exp_whole_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME whole_edges COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/whole_edges/check.py")
    add_test(NAME whole_edges_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/whole_edges/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(whole_edges whole_edges_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME fast_pow_whole COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/fast_pow_whole/check.py")
    add_test(NAME fast_pow_whole_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/fast_pow_whole/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(fast_pow_whole fast_pow_whole_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    # It builds and installs the library itself, in a new folder that must not be inside the source tree, where a build folder can be.
    add_test(NAME installed_channel_descriptor COMMAND bash -c
      "work=$(mktemp -d) && trap 'rm -rf \"$work\"' EXIT && python3 -IB \"$0\" \"$work/run\" \"$1\""
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed_channel_descriptor/check.py" "$<IF:$<CONFIG:Debug>,Debug,Release>")
    set_tests_properties(installed_channel_descriptor PROPERTIES LABELS standalone_fixture TIMEOUT 300 PROCESSORS 2)

    # It builds its own programs with g++, as Debug and Release.
    add_test(NAME norm3d_edges COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/norm3d_edges/check.py")
    set_tests_properties(norm3d_edges PROPERTIES LABELS standalone_fixture TIMEOUT 180)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME bessel_i1_steps COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/bessel_i1_steps/check.py")
    add_test(NAME bessel_i1_steps_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/bessel_i1_steps/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(bessel_i1_steps bessel_i1_steps_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME tanf_half_pi COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/tanf_half_pi/check.py")
    add_test(NAME tanf_half_pi_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/tanf_half_pi/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(tanf_half_pi tanf_half_pi_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME bessel_i1_toolkits COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/bessel_i1_toolkits/check.py")
    add_test(NAME bessel_i1_toolkits_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/bessel_i1_toolkits/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(bessel_i1_toolkits bessel_i1_toolkits_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    add_executable(device_ordinal_job526_probe tests/device_ordinal_job526/replay.cpp)
    target_compile_features(device_ordinal_job526_probe PRIVATE cxx_std_17)
    target_compile_options(device_ordinal_job526_probe PRIVATE -Wall -Wextra -Werror -pedantic)
    add_test(NAME device_ordinal_job526 COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/device_ordinal_job526/check.py"
      "$<TARGET_FILE:device_ordinal_job526_probe>")
    set_tests_properties(device_ordinal_job526 PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME fmax_edges COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/fmax_edges/check.py")
    add_test(NAME fmax_edges_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/fmax_edges/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(fmax_edges fmax_edges_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    # It builds its own programs with g++, as Debug and Release.
    add_test(NAME remquo_edges COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/remquo_edges/check.py")
    set_tests_properties(remquo_edges PROPERTIES LABELS standalone_fixture TIMEOUT 240)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME exp2_edges COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/exp2_edges/check.py")
    add_test(NAME exp2_edges_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/exp2_edges/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(exp2_edges exp2_edges_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME scalbn_double COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/scalbn_double/check.py")
    add_test(NAME scalbn_double_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/scalbn_double/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(scalbn_double scalbn_double_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    add_executable(layout_prefix tests/layout_prefix/check.cpp)
    target_link_libraries(layout_prefix PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME layout_prefix COMMAND layout_prefix)

    add_test(NAME cluster_preferred_installed COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster/preferred_installed.py"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(cluster_preferred_installed PROPERTIES LABELS standalone_fixture TIMEOUT 240 RUN_SERIAL TRUE)

    # It builds its own programs with g++, as Debug and Release.
    add_test(NAME norm4d_edges COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/norm4d_edges/check.py")
    set_tests_properties(norm4d_edges PROPERTIES LABELS standalone_fixture TIMEOUT 180)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME log_split COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/log_split/check.py")
    add_test(NAME log_split_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/log_split/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(log_split log_split_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    add_executable(vision_norms tests/vision_norms/launch.cpp)
    target_link_libraries(vision_norms PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME vision_norms COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/vision_norms/check.py" "$<TARGET_FILE:vision_norms>")

    # The router checker builds its own temporary launcher with g++.
    add_test(NAME batch_router COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/batch_router/check.py")

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME modf_edges COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/modf_edges/check.py")
    add_test(NAME modf_edges_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/modf_edges/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(modf_edges modf_edges_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    # It builds its own programs with g++, as Debug and Release.
    add_test(NAME hypot_edges COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/hypot_edges/check.py")
    set_tests_properties(hypot_edges PROPERTIES LABELS standalone_fixture TIMEOUT 180)

    add_test(NAME e4m3_pack COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/e4m3_pack/check.py")

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME logb_edges COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/logb_edges/check.py")
    add_test(NAME logb_edges_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/logb_edges/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(logb_edges logb_edges_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    # It builds its own programs with g++, as Debug and Release.
    add_test(NAME norm_edges COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/norm_edges/check.py")
    set_tests_properties(norm_edges PROPERTIES LABELS standalone_fixture TIMEOUT 180)

    # It builds its own programs with g++, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME yn_large_order COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/yn_large_order/check.py")
    add_test(NAME yn_large_order_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/yn_large_order/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(yn_large_order yn_large_order_installed PROPERTIES LABELS standalone_fixture TIMEOUT 240 PROCESSORS 4)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME ilogb_edges COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ilogb_edges/check.py")
    add_test(NAME ilogb_edges_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/ilogb_edges/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(ilogb_edges ilogb_edges_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME fmod_multiples COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/fmod_multiples/check.py")
    add_test(NAME fmod_multiples_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/fmod_multiples/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(fmod_multiples fmod_multiples_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)
    add_test(NAME nextafter_edges COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/nextafter_edges/check.py")
    add_test(NAME nextafter_edges_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/nextafter_edges/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(nextafter_edges nextafter_edges_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME cbrt_cubes COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cbrt_cubes/check.py")
    add_test(NAME cbrt_cubes_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/cbrt_cubes/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(cbrt_cubes cbrt_cubes_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)
    add_test(NAME jn_rescale COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/jn_rescale/check.py")
    set_tests_properties(jn_rescale PROPERTIES LABELS standalone_fixture TIMEOUT 180)

    # It builds its own programs with g++, four at a time, so CTest counts each of the two as four tests. The largest orders take a second or more for each answer.
    add_test(NAME jn_large_order COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/jn_large_order/check.py")
    add_test(NAME jn_large_order_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/jn_large_order/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(jn_large_order jn_large_order_installed PROPERTIES LABELS standalone_fixture TIMEOUT 300 PROCESSORS 4)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME sign_class COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/sign_class/check.py")
    add_test(NAME sign_class_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/sign_class/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(sign_class sign_class_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    add_test(NAME bf16_activation_installed COMMAND bash
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/bf16_activation_installed/check-package.sh"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(bf16_activation_installed PROPERTIES
      LABELS standalone_fixture TIMEOUT 180 RUN_SERIAL TRUE)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME frexp_edges COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/frexp_edges/check.py")
    add_test(NAME frexp_edges_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/frexp_edges/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(frexp_edges frexp_edges_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME lgamma_zeros COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/lgamma_zeros/check.py")
    add_test(NAME lgamma_zeros_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/lgamma_zeros/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(lgamma_zeros lgamma_zeros_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    # It builds its own programs with g++, as Debug and Release.
    add_test(NAME atan2_edges COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/atan2_edges/check.py")
    set_tests_properties(atan2_edges PROPERTIES LABELS standalone_fixture TIMEOUT 180)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME pairs_double COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/pairs_double/check.py")
    add_test(NAME pairs_double_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/pairs_double/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(pairs_double pairs_double_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    add_test(NAME cluster_mode_installed COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_mode_installed/check.py"
      "${CMAKE_CURRENT_BINARY_DIR}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster/launches.txt"
      "$<CONFIG>")
    set_tests_properties(cluster_mode_installed PROPERTIES LABELS standalone_fixture TIMEOUT 150 RUN_SERIAL TRUE)

    add_executable(cluster_mode_job170 tests/cluster_mode_job170_installed/check.cpp)
    target_link_libraries(cluster_mode_job170 PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME cluster_mode_job170 COMMAND cluster_mode_job170
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_occupancy/gb10.txt")
    add_test(NAME cluster_mode_job170_installed COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_mode_job170_installed/installed.py"
      "${CMAKE_CURRENT_BINARY_DIR}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_occupancy/gb10.txt"
      "$<CONFIG>")
    set_tests_properties(cluster_mode_job170 cluster_mode_job170_installed
      PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME whole_double COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/whole_double/check.py")
    add_test(NAME whole_double_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/whole_double/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(whole_double whole_double_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    add_test(NAME driver_stream_attribute_launch_value_installed COMMAND bash
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_stream_attribute_launch_value_installed/installed.sh"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_INSTALL_INCLUDEDIR}" "${CMAKE_INSTALL_LIBDIR}")
    set_tests_properties(driver_stream_attribute_launch_value_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    # It builds its own programs with g++, as Debug and Release.
    add_test(NAME rnorm4d_edges COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/rnorm4d_edges/check.py")
    add_test(NAME rnorm4d_edges_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/rnorm4d_edges/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(rnorm4d_edges rnorm4d_edges_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180)

    add_executable(mxfp8_group_reduce tests/mxfp8_group_reduce/kernel.cpp)
    target_link_libraries(mxfp8_group_reduce PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME mxfp8_group_reduce COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/mxfp8_group_reduce/check.py" "$<TARGET_FILE:mxfp8_group_reduce>")

    add_executable(cluster_geometry_reject tests/cluster_geometry_reject/check.cpp)
    target_link_libraries(cluster_geometry_reject PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME cluster_geometry_reject COMMAND cluster_geometry_reject
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster/preferred.json"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_occupancy/gb10.txt")
    add_test(NAME cluster_geometry_reject_installed COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_geometry_reject/installed.py"
      "${CMAKE_CURRENT_BINARY_DIR}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster/preferred.json"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_occupancy/gb10.txt"
      "$<CONFIG>")
    set_tests_properties(cluster_geometry_reject cluster_geometry_reject_installed
      PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    add_test(NAME driver_cluster_zero_width_installed COMMAND bash
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_cluster_zero_width_installed/installed.sh"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_INSTALL_LIBDIR}")
    set_tests_properties(driver_cluster_zero_width_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    add_executable(cluster_launch_attribute_order tests/cluster_launch_attribute_order/check.cpp)
    target_link_libraries(cluster_launch_attribute_order PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME cluster_launch_attribute_order COMMAND cluster_launch_attribute_order)
    add_test(NAME cluster_launch_attribute_order_installed COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_launch_attribute_order/installed.py"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(cluster_launch_attribute_order cluster_launch_attribute_order_installed
      PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    add_executable(cluster_dsmem_rank_remap_vector_store_alignment tests/cluster_dsmem_rank_remap_vector_store_alignment/check.cpp)
    target_link_libraries(cluster_dsmem_rank_remap_vector_store_alignment PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME cluster_dsmem_rank_remap_vector_store_alignment COMMAND cluster_dsmem_rank_remap_vector_store_alignment)
    add_test(NAME cluster_dsmem_rank_remap_vector_store_alignment_installed COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_rank_remap_vector_store_alignment/installed.py"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(cluster_dsmem_rank_remap_vector_store_alignment cluster_dsmem_rank_remap_vector_store_alignment_installed
      PROPERTIES LABELS standalone_fixture TIMEOUT 90)
    set_tests_properties(cluster_dsmem_rank_remap_vector_store_alignment_installed PROPERTIES RUN_SERIAL TRUE)

    add_executable(cluster_launch_preferred_policy_order tests/cluster_launch_preferred_policy_order/check.cpp)
    target_link_libraries(cluster_launch_preferred_policy_order PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME cluster_launch_preferred_policy_order COMMAND cluster_launch_preferred_policy_order)
    add_test(NAME cluster_launch_preferred_policy_order_installed COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_launch_preferred_policy_order/installed.py"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(cluster_launch_preferred_policy_order cluster_launch_preferred_policy_order_installed
      PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    add_executable(cluster_launch_duplicate_preferred tests/cluster_launch_duplicate_preferred/check.cpp)
    target_link_libraries(cluster_launch_duplicate_preferred PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME cluster_launch_duplicate_preferred COMMAND cluster_launch_duplicate_preferred)
    add_test(NAME cluster_launch_duplicate_preferred_installed COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_launch_duplicate_preferred/installed.py"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(cluster_launch_duplicate_preferred cluster_launch_duplicate_preferred_installed
      PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    add_executable(cluster_map_shared_rank_endpoints
      tests/cluster_map_shared_rank_endpoints/check.cpp)
    target_link_libraries(cluster_map_shared_rank_endpoints PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME cluster_map_shared_rank_endpoints
      COMMAND cluster_map_shared_rank_endpoints)
    add_test(NAME cluster_map_shared_rank_endpoints_installed COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_map_shared_rank_endpoints/installed.py"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(cluster_map_shared_rank_endpoints
      cluster_map_shared_rank_endpoints_installed
      PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    add_executable(cluster_launch_grid_attribute_three_axis
      tests/cluster_launch_grid_attribute_three_axis/check.cpp)
    target_link_libraries(cluster_launch_grid_attribute_three_axis PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME cluster_launch_grid_attribute_three_axis
      COMMAND cluster_launch_grid_attribute_three_axis)
    add_test(NAME cluster_launch_grid_attribute_three_axis_installed COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_launch_grid_attribute_three_axis/installed.py"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(cluster_launch_grid_attribute_three_axis
      cluster_launch_grid_attribute_three_axis_installed
      PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    add_executable(cluster_launch_duplicate_policy tests/cluster_launch_duplicate_policy/check.cpp)
    target_link_libraries(cluster_launch_duplicate_policy PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME cluster_launch_duplicate_policy COMMAND cluster_launch_duplicate_policy)
    add_test(NAME cluster_launch_duplicate_policy_installed COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_launch_duplicate_policy/installed.py"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(cluster_launch_duplicate_policy cluster_launch_duplicate_policy_installed
      PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    add_executable(cluster_launch_regular_preferred_order tests/cluster_launch_regular_preferred_order/check.cpp)
    target_link_libraries(cluster_launch_regular_preferred_order PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME cluster_launch_regular_preferred_order COMMAND cluster_launch_regular_preferred_order)
    add_test(NAME cluster_launch_regular_preferred_order_installed COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_launch_regular_preferred_order/installed.py"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(cluster_launch_regular_preferred_order cluster_launch_regular_preferred_order_installed
      PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    add_executable(cluster_launch_grid_attribute_boundary
      tests/cluster_launch_grid_attribute_boundary/check.cpp)
    target_link_libraries(cluster_launch_grid_attribute_boundary PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME cluster_launch_grid_attribute_boundary
      COMMAND cluster_launch_grid_attribute_boundary)
    add_test(NAME cluster_launch_grid_attribute_boundary_installed COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_launch_grid_attribute_boundary/installed.py"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(cluster_launch_grid_attribute_boundary
      cluster_launch_grid_attribute_boundary_installed
      PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME logb_double COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/logb_double/check.py")
    add_test(NAME logb_double_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/logb_double/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(logb_double logb_double_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    # It builds its own programs with g++, as Debug and Release.
    add_test(NAME rhypot_edges COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/rhypot_edges/check.py")
    set_tests_properties(rhypot_edges PROPERTIES LABELS standalone_fixture TIMEOUT 180)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME pow_tail COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/pow_tail/check.py")
    add_test(NAME pow_tail_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/pow_tail/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(pow_tail pow_tail_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    add_test(NAME fma_edges COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/fma_edges/check.py")
    add_test(NAME fma_edges_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/fma_edges/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(fma_edges fma_edges_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    add_executable(cluster_dsmem_range tests/cluster_dsmem_range/check.cpp)
    target_link_libraries(cluster_dsmem_range PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME cluster_dsmem_range COMMAND cluster_dsmem_range)
    add_test(NAME cluster_dsmem_range_installed COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_range/installed.py"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")

    add_executable(cluster_dsmem_static_interior_load tests/cluster_dsmem_static_interior_load/check.cpp)
    target_link_libraries(cluster_dsmem_static_interior_load PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME cluster_dsmem_static_interior_load COMMAND cluster_dsmem_static_interior_load)
    add_test(NAME cluster_dsmem_static_interior_load_installed COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_static_interior_load/installed.py"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(cluster_dsmem_static_interior_load cluster_dsmem_static_interior_load_installed
      PROPERTIES LABELS standalone_fixture TIMEOUT 90)
    set_tests_properties(cluster_dsmem_static_interior_load_installed PROPERTIES RUN_SERIAL TRUE)

    add_executable(cluster_async_peer tests/cluster_async_peer/check.cpp)
    target_link_libraries(cluster_async_peer PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME cluster_async_peer COMMAND cluster_async_peer)
    add_executable(cluster_async_peer_races tests/cluster_async_peer/check.cpp)
    target_link_libraries(cluster_async_peer_races PRIVATE cuda_emulator::races)
    add_test(NAME cluster_async_peer_races COMMAND cluster_async_peer_races)
    set_tests_properties(cluster_async_peer cluster_async_peer_races PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    # The layout of the Runtime's array descriptors against the numbers of CUDA 13.5, which is not needed here.
    add_test(NAME runtime_array_descriptor_installed COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_array_descriptor_hosted/check.py" "${CMAKE_CXX_COMPILER}" "${CMAKE_COMMAND}"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(runtime_array_descriptor_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90 PROCESSORS 2)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME copysign_edges COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/copysign_edges/check.py")
    add_test(NAME driver_stream_copy_self_installed COMMAND bash
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_stream_copy_self_installed/installed.sh"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_INSTALL_INCLUDEDIR}" "${CMAKE_INSTALL_LIBDIR}")
    set_tests_properties(driver_stream_copy_self_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    add_test(NAME copysign_edges_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/copysign_edges/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(copysign_edges copysign_edges_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME tgamma_steps COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/tgamma_steps/check.py")
    add_test(NAME tgamma_steps_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/tgamma_steps/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(tgamma_steps tgamma_steps_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    # It builds its own programs with g++, as Debug and Release.
    add_test(NAME fmod_edges COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/fmod_edges/check.py")
    set_tests_properties(fmod_edges PROPERTIES LABELS standalone_fixture TIMEOUT 180)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME fma_cancel COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/fma_cancel/check.py")
    add_test(NAME fma_cancel_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/fma_cancel/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(fma_cancel fma_cancel_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME hypot_scale COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/hypot_scale/check.py")
    add_test(NAME driver_stream_policy_priority_independence_installed COMMAND bash
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_stream_policy_priority_independence_installed/installed.sh"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_INSTALL_INCLUDEDIR}" "${CMAKE_INSTALL_LIBDIR}")
    set_tests_properties(driver_stream_policy_priority_independence_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    add_test(NAME hypot_scale_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/hypot_scale/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(hypot_scale hypot_scale_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME hypot_steps COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/hypot_steps/check.py")
    add_test(NAME hypot_steps_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/hypot_steps/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(hypot_steps hypot_steps_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    add_executable(cluster_peer_mapping tests/cluster_peer_mapping/check.cpp)
    target_link_libraries(cluster_peer_mapping PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME cluster_peer_mapping COMMAND cluster_peer_mapping
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster/gb10.json"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_peer_mapping/extra_gb10.txt")
    add_test(NAME cluster_peer_mapping_installed COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_peer_mapping/installed.py"
      "${CMAKE_CURRENT_BINARY_DIR}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster/gb10.json"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_peer_mapping/extra_gb10.txt"
      "$<CONFIG>")
    set_tests_properties(cluster_peer_mapping_installed
      PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    add_executable(cluster_dsmem_bounds tests/cluster_dsmem_bounds/check.cpp)
    target_link_libraries(cluster_dsmem_bounds PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME cluster_dsmem_bounds COMMAND cluster_dsmem_bounds)
    set_tests_properties(cluster_dsmem_bounds PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    add_test(NAME driver_stream_access_policy_window_reset_installed COMMAND bash
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_stream_access_policy_window_reset_installed/installed.sh"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_INSTALL_INCLUDEDIR}" "${CMAKE_INSTALL_LIBDIR}")
    set_tests_properties(driver_stream_access_policy_window_reset_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME ldexp_edges COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ldexp_edges/check.py")
    add_test(NAME driver_stream_attribute_copy_isolation_installed COMMAND bash
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_stream_attribute_copy_isolation_installed/installed.sh"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_INSTALL_INCLUDEDIR}" "${CMAKE_INSTALL_LIBDIR}")
    set_tests_properties(driver_stream_attribute_copy_isolation_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    add_test(NAME ldexp_edges_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/ldexp_edges/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(ldexp_edges ldexp_edges_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME gamma_poles COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/gamma_poles/check.py")
    add_test(NAME gamma_poles_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/gamma_poles/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(gamma_poles gamma_poles_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    # It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
    add_test(NAME log2_edges COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/log2_edges/check.py")
    add_test(NAME driver_stream_policy_priority_copy_installed COMMAND bash
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_stream_policy_priority_copy_installed/installed.sh"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_INSTALL_INCLUDEDIR}" "${CMAKE_INSTALL_LIBDIR}")
    set_tests_properties(driver_stream_policy_priority_copy_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    add_test(NAME log2_edges_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/log2_edges/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(log2_edges log2_edges_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)

    add_test(NAME driver_stream_access_policy_window_copy_installed COMMAND bash
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_stream_access_policy_window_copy_installed/installed.sh"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_INSTALL_INCLUDEDIR}" "${CMAKE_INSTALL_LIBDIR}")
    set_tests_properties(driver_stream_access_policy_window_copy_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    # It builds its own programs with g++, as Debug and Release.
    add_test(NAME remainder_edges COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/remainder_edges/check.py")
    set_tests_properties(remainder_edges PROPERTIES LABELS standalone_fixture TIMEOUT 180)

    add_executable(cluster_dsmem_rank_remap_yz_load tests/cluster_dsmem_rank_remap_yz_load/check.cpp)
    target_link_libraries(cluster_dsmem_rank_remap_yz_load PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME cluster_dsmem_rank_remap_yz_load COMMAND cluster_dsmem_rank_remap_yz_load)
    add_test(NAME cluster_dsmem_rank_remap_yz_load_installed COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_rank_remap_yz_load/installed.py"
      "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
    set_tests_properties(cluster_dsmem_rank_remap_yz_load cluster_dsmem_rank_remap_yz_load_installed
      PROPERTIES LABELS standalone_fixture TIMEOUT 90)
    set_tests_properties(cluster_dsmem_rank_remap_yz_load_installed PROPERTIES RUN_SERIAL TRUE)

    add_executable(cluster_dsmem_1x3x2_zpeer tests/cluster_dsmem_1x3x2_zpeer/check.cpp)
    target_link_libraries(cluster_dsmem_1x3x2_zpeer PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME cluster_dsmem_1x3x2_zpeer COMMAND cluster_dsmem_1x3x2_zpeer
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_1x3x2_zpeer/gb10.txt")
    add_test(NAME cluster_dsmem_1x3x2_zpeer_installed COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_1x3x2_zpeer/installed.py"
      "${CMAKE_CURRENT_BINARY_DIR}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_1x3x2_zpeer/gb10.txt"
      "$<CONFIG>")
    set_tests_properties(cluster_dsmem_1x3x2_zpeer cluster_dsmem_1x3x2_zpeer_installed
      PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    add_executable(cluster_dsmem_1x2x3_z3peer tests/cluster_dsmem_1x2x3_z3peer/check.cpp)
    target_link_libraries(cluster_dsmem_1x2x3_z3peer PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME cluster_dsmem_1x2x3_z3peer COMMAND cluster_dsmem_1x2x3_z3peer
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_1x2x3_z3peer/gb10.txt")
    add_test(NAME cluster_dsmem_1x2x3_z3peer_installed COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_1x2x3_z3peer/installed.py"
      "${CMAKE_CURRENT_BINARY_DIR}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_1x2x3_z3peer/gb10.txt"
      "$<CONFIG>")
    set_tests_properties(cluster_dsmem_1x2x3_z3peer cluster_dsmem_1x2x3_z3peer_installed
      PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    add_executable(cluster_dsmem_2x1x4_z4 tests/cluster_dsmem_2x1x4_z4/check.cpp)
    target_link_libraries(cluster_dsmem_2x1x4_z4 PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME cluster_dsmem_2x1x4_z4 COMMAND cluster_dsmem_2x1x4_z4
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_2x1x4_z4/gb10.txt")
    add_test(NAME cluster_dsmem_2x1x4_z4_installed COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_2x1x4_z4/installed.py"
      "${CMAKE_CURRENT_BINARY_DIR}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_2x1x4_z4/gb10.txt"
      "$<CONFIG>")
    set_tests_properties(cluster_dsmem_2x1x4_z4 cluster_dsmem_2x1x4_z4_installed
      PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    add_executable(cluster_dsmem_1x2x4_yz4 tests/cluster_dsmem_1x2x4_yz4/check.cpp)
    target_link_libraries(cluster_dsmem_1x2x4_yz4 PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME cluster_dsmem_1x2x4_yz4 COMMAND cluster_dsmem_1x2x4_yz4
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_1x2x4_yz4/gb10.txt")
    add_test(NAME cluster_dsmem_1x2x4_yz4_installed COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_1x2x4_yz4/installed.py"
      "${CMAKE_CURRENT_BINARY_DIR}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_1x2x4_yz4/gb10.txt"
      "$<CONFIG>")
    set_tests_properties(cluster_dsmem_1x2x4_yz4 cluster_dsmem_1x2x4_yz4_installed
      PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    add_executable(cluster_dsmem_2x4x1_xy4 tests/cluster_dsmem_2x4x1_xy4/check.cpp)
    target_link_libraries(cluster_dsmem_2x4x1_xy4 PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME cluster_dsmem_2x4x1_xy4 COMMAND cluster_dsmem_2x4x1_xy4
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_2x4x1_xy4/gb10.txt")
    add_test(NAME cluster_dsmem_2x4x1_xy4_installed COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_2x4x1_xy4/installed.py"
      "${CMAKE_CURRENT_BINARY_DIR}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_2x4x1_xy4/gb10.txt"
      "$<CONFIG>")
    set_tests_properties(cluster_dsmem_2x4x1_xy4 cluster_dsmem_2x4x1_xy4_installed
      PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    add_executable(cluster_dsmem_1x1x6_z6 tests/cluster_dsmem_1x1x6_z6/check.cpp)
    target_link_libraries(cluster_dsmem_1x1x6_z6 PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME cluster_dsmem_1x1x6_z6 COMMAND cluster_dsmem_1x1x6_z6
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_1x1x6_z6/gb10.txt")
    add_test(NAME cluster_dsmem_1x1x6_z6_installed COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_1x1x6_z6/installed.py"
      "${CMAKE_CURRENT_BINARY_DIR}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_1x1x6_z6/gb10.txt"
      "$<CONFIG>")
    set_tests_properties(cluster_dsmem_1x1x6_z6 cluster_dsmem_1x1x6_z6_installed
      PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    add_executable(cluster_dsmem_1x7x1_y7 tests/cluster_dsmem_1x7x1_y7/check.cpp)
    target_link_libraries(cluster_dsmem_1x7x1_y7 PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME cluster_dsmem_1x7x1_y7 COMMAND cluster_dsmem_1x7x1_y7
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_1x7x1_y7/gb10.txt")
    add_test(NAME cluster_dsmem_1x7x1_y7_installed COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_1x7x1_y7/installed.py"
      "${CMAKE_CURRENT_BINARY_DIR}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_1x7x1_y7/gb10.txt"
      "$<CONFIG>")
    set_tests_properties(cluster_dsmem_1x7x1_y7 cluster_dsmem_1x7x1_y7_installed
      PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    add_executable(cluster_dsmem_2x1x2_xz2 tests/cluster_dsmem_2x1x2_xz2/check.cpp)
    target_link_libraries(cluster_dsmem_2x1x2_xz2 PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME cluster_dsmem_2x1x2_xz2 COMMAND cluster_dsmem_2x1x2_xz2
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_2x1x2_xz2/gb10.txt")
    add_test(NAME cluster_dsmem_2x1x2_xz2_installed COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_2x1x2_xz2/installed.py"
      "${CMAKE_CURRENT_BINARY_DIR}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_2x1x2_xz2/gb10.txt"
      "$<CONFIG>")
    set_tests_properties(cluster_dsmem_2x1x2_xz2 cluster_dsmem_2x1x2_xz2_installed
      PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    add_executable(cluster_dsmem_4x1x2_xz2 tests/cluster_dsmem_4x1x2_xz2/check.cpp)
    target_link_libraries(cluster_dsmem_4x1x2_xz2 PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME cluster_dsmem_4x1x2_xz2 COMMAND cluster_dsmem_4x1x2_xz2
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_4x1x2_xz2/gb10.txt")
    add_test(NAME cluster_dsmem_4x1x2_xz2_installed COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_4x1x2_xz2/installed.py"
      "${CMAKE_CURRENT_BINARY_DIR}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_4x1x2_xz2/gb10.txt"
      "$<CONFIG>")
    set_tests_properties(cluster_dsmem_4x1x2_xz2 cluster_dsmem_4x1x2_xz2_installed
      PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    add_executable(cluster_dsmem_packed64_first_2x2x2 tests/cluster_dsmem_packed64_first_2x2x2/check.cpp)
    target_link_libraries(cluster_dsmem_packed64_first_2x2x2 PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME cluster_dsmem_packed64_first_2x2x2 COMMAND cluster_dsmem_packed64_first_2x2x2
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_packed64_first_2x2x2/gb10.txt")
    add_test(NAME cluster_dsmem_packed64_first_2x2x2_installed COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_packed64_first_2x2x2/installed.py"
      "${CMAKE_CURRENT_BINARY_DIR}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_packed64_first_2x2x2/gb10.txt"
      "$<CONFIG>")
    set_tests_properties(cluster_dsmem_packed64_first_2x2x2 cluster_dsmem_packed64_first_2x2x2_installed
      PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    add_executable(cluster_multicast_2x2x1_probe tests/cluster_multicast_2x2x1_probe/check.cpp)
    target_link_libraries(cluster_multicast_2x2x1_probe PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME cluster_multicast_2x2x1_probe COMMAND cluster_multicast_2x2x1_probe
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_multicast_2x2x1_probe/gb10.txt")
    add_test(NAME cluster_multicast_2x2x1_probe_installed COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_multicast_2x2x1_probe/installed.py"
      "${CMAKE_CURRENT_BINARY_DIR}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_multicast_2x2x1_probe/gb10.txt"
      "$<CONFIG>")
    set_tests_properties(cluster_multicast_2x2x1_probe cluster_multicast_2x2x1_probe_installed
      PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    add_executable(cluster_multicast_mask tests/cluster_multicast_mask_installed/check.cpp)
    target_link_libraries(cluster_multicast_mask PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME cluster_multicast_mask COMMAND cluster_multicast_mask
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster/gb10.json")
    add_test(NAME cluster_multicast_mask_installed COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_multicast_mask_installed/installed.py"
      "${CMAKE_CURRENT_BINARY_DIR}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster/gb10.json"
      "$<CONFIG>")
    set_tests_properties(cluster_multicast_mask cluster_multicast_mask_installed
      PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    add_executable(cluster_fence tests/cluster_fence/check.cpp)
    target_link_libraries(cluster_fence PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME cluster_fence COMMAND cluster_fence
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_fence/gb10.txt")
    add_test(NAME cluster_fence_installed COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_fence/installed.py"
      "${CMAKE_CURRENT_BINARY_DIR}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_fence/gb10.txt"
      "$<CONFIG>")
    set_tests_properties(cluster_fence_installed
      PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    add_executable(cluster_fence_ordering_installed tests/cluster_fence_ordering_installed/check.cpp)
    target_link_libraries(cluster_fence_ordering_installed PRIVATE cuda_emulator::cuda_emulator)
    add_test(NAME cluster_fence_ordering_installed COMMAND cluster_fence_ordering_installed
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_fence_ordering_installed/gb10.txt")
    add_test(NAME cluster_fence_ordering_installed_pkg COMMAND python3 -IB
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_fence_ordering_installed/installed.py"
      "${CMAKE_CURRENT_BINARY_DIR}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_fence_ordering_installed/gb10.txt"
      "$<CONFIG>")
    set_tests_properties(cluster_fence_ordering_installed cluster_fence_ordering_installed_pkg
      PROPERTIES LABELS standalone_fixture TIMEOUT 90)

    set_tests_properties(layout_prefix vision_norms batch_router e4m3_pack mxfp8_group_reduce cluster_dsmem_range cluster_peer_mapping cluster_fence
      PROPERTIES LABELS standalone_fixture TIMEOUT 90)
    set_tests_properties(cluster_dsmem_range_installed
      PROPERTIES LABELS standalone_fixture TIMEOUT 150 RUN_SERIAL TRUE)
  endif()

  # The folders that register their own tests. New ones do it there, not here.
  include("${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures.cmake")

  # No program has a part of the race check unless it links it. launch_limits has a function of its own in the place of one, to count the calls.
  get_property(targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
  list(REMOVE_ITEM targets launch_limits)
  set(plain "")
  foreach(target IN LISTS targets)
    get_target_property(type ${target} TYPE)
    get_target_property(libraries ${target} LINK_LIBRARIES)
    if(type STREQUAL "EXECUTABLE" AND NOT "cuda_emulator::races" IN_LIST libraries)
      string(APPEND plain "$<TARGET_FILE:${target}>\n")
    endif()
  endforeach()
  file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/plain_programs.txt" CONTENT "${plain}")
  add_test(NAME shared_races_absent COMMAND "${CMAKE_COMMAND}" "-DNM=${CMAKE_NM}"
    "-DPLAIN=${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/plain_programs.txt" "-DCHECKED=$<TARGET_FILE:cp_async_checked>"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/shared_races/absent.cmake")

  # A program that does not include cuda_runtime.h itself does not read the host's runtime API, so that a new function there does not compile
  # it again. tests/api.cpp takes the API from the emulator's own headers, as a user can.
  add_test(NAME core_types COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/core_types/check.py" "${CMAKE_CXX_COMPILER}")
  get_property(targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
  list(REMOVE_ITEM targets api other_layout other_abi_number fused_sums libcudacxx_format libcudacxx_warp libcudacxx_warp_races)  # libcu++ brings the runtime API into libcudacxx_format and libcudacxx_warp
  foreach(target IN LISTS targets)
    get_target_property(type ${target} TYPE)
    if(type MATCHES "^(EXECUTABLE|STATIC_LIBRARY)$")
      target_compile_definitions(${target} PRIVATE CUDA_EMU_CORE_TYPES_ONLY)
    endif()
  endforeach()

  # A test of the installed package installs into a temporary folder of its own and compiles a file or two there, so it runs beside others.
  # RUN_SERIAL would leave all other processors idle meanwhile, for more than 60 tests in a row.
  get_property(tests DIRECTORY PROPERTY TESTS)
  list(FILTER tests INCLUDE REGEX "_installed$|^cluster_nvcc_replay$")
  set_tests_properties(${tests} PROPERTIES RUN_SERIAL FALSE)
endif()
