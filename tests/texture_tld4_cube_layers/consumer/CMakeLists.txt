cmake_minimum_required(VERSION 3.18)
project(texture_tld4_cube_layers_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(tld4_cube_layers_replay ../replay.cpp)
target_compile_features(tld4_cube_layers_replay PRIVATE cxx_std_17)
target_link_libraries(tld4_cube_layers_replay PRIVATE cuda_emulator::cuda_emulator)
