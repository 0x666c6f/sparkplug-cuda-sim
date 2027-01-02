cmake_minimum_required(VERSION 3.18)
project(texture_pitch_edges_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(pitch_edges_replay ../replay.cpp)
target_compile_features(pitch_edges_replay PRIVATE cxx_std_17)
target_link_libraries(pitch_edges_replay PRIVATE cuda_emulator::cuda_emulator)
