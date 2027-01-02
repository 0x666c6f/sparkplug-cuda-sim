cmake_minimum_required(VERSION 3.18)
project(texture_txq_width_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(txq_width_replay ../replay.cpp)
target_compile_features(txq_width_replay PRIVATE cxx_std_17)
target_link_libraries(txq_width_replay PRIVATE cuda_emulator::cuda_emulator)
