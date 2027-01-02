cmake_minimum_required(VERSION 3.18)
project(texture_read_shapes_linear_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(read_shapes_linear_replay ../replay.cpp)
target_compile_features(read_shapes_linear_replay PRIVATE cxx_std_17)
target_link_libraries(read_shapes_linear_replay PRIVATE cuda_emulator::cuda_emulator)
