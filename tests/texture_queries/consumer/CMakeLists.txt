cmake_minimum_required(VERSION 3.18)
project(texture_queries_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(queries_replay ../replay.cpp)
target_compile_features(queries_replay PRIVATE cxx_std_17)
target_link_libraries(queries_replay PRIVATE cuda_emulator::cuda_emulator)
