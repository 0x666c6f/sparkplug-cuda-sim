# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.16)
project(runtime_occupancy_variable_smem LANGUAGES CXX)
find_package(cuda_emulator CONFIG REQUIRED)
enable_testing()
add_executable(runtime_occupancy_variable_smem replay.cpp)
target_link_libraries(runtime_occupancy_variable_smem PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME runtime_occupancy_variable_smem_installed
  COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/check.py" "$<TARGET_FILE:runtime_occupancy_variable_smem>")
