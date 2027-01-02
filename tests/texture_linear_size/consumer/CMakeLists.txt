cmake_minimum_required(VERSION 3.18)
project(texture_linear_size_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(linear_size_replay ../replay.cpp)
target_compile_features(linear_size_replay PRIVATE cxx_std_17)
target_link_libraries(linear_size_replay PRIVATE cuda_emulator::cuda_emulator)
